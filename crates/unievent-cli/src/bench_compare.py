"""Private offline comparison helper; every adapter materializes its documented whole-file result.

Timing and verification run in different fresh processes. Child JSON uses dedicated files so even
native extension stdout cannot corrupt the report. No installer, shell command, or network is used.
"""
import gc
import hashlib
import heapq
import importlib
import itertools
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack

# Calls below were checked against the installed primary sources linked here. Unsupported formats
# are conservative: a new library release may add readers without this adapter advertising them.
ADAPTERS = [
    # https://github.com/prophesee-ai/openeb/tree/main/sdk/modules/core/python/pypkg/metavision_core/event_io
    dict(id="metavision", module="metavision_core.event_io", pip="unavailable (OpenEB installs Python bindings via vendor build/OS packages)",
         formats=("raw", "dat", "hdf5"), source="https://github.com/prophesee-ai/openeb/tree/main/sdk/modules/core/python/pypkg/metavision_core/event_io",
         call="EventsIterator(path, delta_t=100000); concatenate all CD batches (RAW); EventDatReader.load_n_events(event_count()) (DAT); HDF5EventsReader.load_n_events(total_num_events_CD) (HDF5)"),
    # https://github.com/EventLAB-Team/eventcv/blob/main/eventcv/load.py
    # Wheel entry_points.txt: [console_scripts] eventcv = eventcv.__main__:main.
    dict(id="eventcv", module="eventcv", pip="eventcv", console_script="eventcv", formats=("raw", "dat", "hdf5", "aedat4"),
         source="https://github.com/EventLAB-Team/eventcv", call="load(path).numpy(); open(path).slice_count(0, reader.n_events).numpy() (AEDAT4)"),
    # https://github.com/tallamjr/evlib (load_events docstring: full Rust decode, sort optional).
    dict(id="evlib", module="evlib", pip="evlib", formats=("raw", "dat", "hdf5", "aedat4"),
         source="https://github.com/tallamjr/evlib", call="load_events(path, sort=False).collect()"),
    # https://github.com/open-neuromorphic/expelliarmus (wizard/wizard.py: Wizard.read).
    dict(id="expelliarmus", module="expelliarmus", pip="expelliarmus", formats=("raw", "dat"),
         source="https://github.com/open-neuromorphic/expelliarmus", call="Wizard(encoding='evt2'|'evt3'|'dat').read(path)"),
    # https://github.com/aestream/aestream (aestream/_input.py: FileInput.load -> load_all).
    # Upstream src/README.md also documents the standalone aestream executable; no export/timing call is assumed.
    dict(id="aestream", module="aestream", pip="aestream", path_executable="aestream", formats=("raw", "dat", "aedat4"),
         source="https://github.com/aestream/aestream", call="FileInput(path, shape).load()"),
    # https://github.com/neuromorphs/tonic/blob/develop/tonic/io.py (read_aedat4).
    dict(id="tonic", module="tonic.io", pip="tonic aedat", formats=("aedat4",),
         source="https://github.com/neuromorphs/tonic", call="read_aedat4(path)"),
    # https://github.com/mandulaj/evutils (io/_event_reader.py: read_all bypasses the ring buffer).
    dict(id="evutils", module="evutils.io", pip="evutils", formats=("raw", "dat", "hdf5", "aedat4"),
         source="https://github.com/mandulaj/evutils", call="EventReader(path).read_all()"),
    # https://github.com/aestream/faery (events_input.py, events_stream.py: to_array).
    # Wheel entry_points.txt: [console_scripts] faery = faery:__main__.main.
    dict(id="faery", module="faery", pip="faery", console_script="faery", formats=("raw", "dat", "aedat4"),
         source="https://github.com/aestream/faery", call="events_stream_from_file(path).to_array()"),
    # https://gitlab.com/inivation/dv/dv-processing (io/mono_camera_recording.hpp).
    dict(id="dv_processing", module="dv_processing", pip="dv-processing", formats=("aedat4",),
         source="https://gitlab.com/inivation/dv/dv-processing", call="io.MonoCameraRecording(path).getNextEventBatch().numpy(); concatenate all batches"),
]


def probe(adapter, kind):
    result = {"reader": adapter["id"], "call": adapter["call"], "source": adapter["source"]}
    try:
        importlib.import_module(adapter["module"])
    except (ImportError, ModuleNotFoundError) as error:
        result.update(status="not installed", pip=install_line(adapter), detail=str(error))
        return result
    except Exception as error:
        result.update(status="unavailable", detail=str(error))
        return result
    result["module_importable"] = True
    if kind not in adapter["formats"]:
        result.update(status="unsupported format", detail="No documented adapter for " + kind)
    else:
        result["status"] = "ok"
    return result


def install_line(adapter):
    if adapter["id"] == "metavision":
        return "pip: " + adapter["pip"] + "; https://github.com/prophesee-ai/openeb#installation"
    return "python -m pip install " + adapter["pip"]


def path_python(adapter):
    """Follow only verified Python console entry points; never invent a standalone reader CLI."""
    name = adapter.get("console_script") or adapter.get("path_executable")
    executable = shutil.which(name) if name else None
    if executable is None:
        return None
    result = dict(status="unavailable", path_executable=executable)
    try:
        with open(executable, "rb") as source:
            line = source.readline(4096)
        if not line.startswith(b"#!"):
            raise ValueError("no verifiable Python shebang (native/Windows launcher)")
        command = shlex.split(line[2:].decode("utf8").strip())
        if command and os.path.basename(command[0]) == "env":
            command = command[1:]
            if command[:1] == ["-S"]:
                command = command[1:]
        if not command or not re.fullmatch(r"python(?:[0-9]+(?:\.[0-9]+)*)?(?:\.exe)?", os.path.basename(command[0]), re.IGNORECASE):
            raise ValueError("the console shebang does not name a Python interpreter")
        if any(arg not in ("-s", "-S", "-E", "-I", "-B", "-u", "-O", "-OO") for arg in command[1:]):
            raise ValueError("the Python shebang uses unsupported interpreter arguments")
        interpreter = command[0]
        if os.path.isabs(interpreter):
            if not os.path.isfile(interpreter) or not os.access(interpreter, os.X_OK):
                raise ValueError("the shebang Python interpreter is unavailable")
        else:
            interpreter = shutil.which(interpreter)
            if interpreter is None:
                raise ValueError("the shebang Python interpreter is not on PATH")
        result.update(status="path python", python_command=[interpreter] + command[1:])
    except (OSError, UnicodeError, ValueError) as error:
        result["detail"] = "Found on PATH at %s; %s; no verified Python/API bridge; standalone CLI benchmark unavailable" % (executable, error)
    return result


RECORD = struct.Struct("<HHh2xq")
SORT_CHUNK_BYTES = 1 << 20
SORT_FAN_IN = 64


def compare_records(reference, records):
    """Small stdlib reference implementation, also used when NumPy is absent."""
    a = [RECORD.pack(*row) for row in reference]
    b = [RECORD.pack(*row) for row in records]
    digest = lambda rows: hashlib.sha256(b"".join(sorted(rows))).hexdigest()
    first = next((i for i, pair in enumerate(zip(a, b)) if pair[0] != pair[1]), None)
    if first is None and len(a) != len(b):
        first = min(len(a), len(b))
    da, db = digest(a), digest(b)
    return dict(events=len(b), digest=db, reference_digest=da,
                same_output="same" if len(a) == len(b) and da == db else "differs",
                order_same=first is None, first_differing_event_index=first)


def file_kind(path):
    with open(path, "rb") as source:
        header = source.read(4096)
    if header.startswith(b"#!AER-DAT4.0"):
        return "aedat4"
    if header.startswith(b"\x89HDF\r\n\x1a\n"):
        return "hdf5"
    if header.startswith(b"\x89MCAP0\r\n"):
        return "mcap"
    return "dat" if str(path).lower().endswith(".dat") else "raw"


def raw_encoding(path):
    with open(path, "rb") as source:
        header = source.read(1 << 20).decode("ascii", errors="ignore")
    if "EVT21" in header or "% evt 2.1" in header:
        return "evt21"
    if "EVT3" in header or "% evt 3.0" in header:
        return "evt3"
    if "EVT2" in header or "% evt 2.0" in header:
        return "evt2"
    return None


def prepare(adapter, path, kind):
    """Import dependencies before timing; return a callable whose work includes reader construction."""
    module = importlib.import_module(adapter["module"])
    np = importlib.import_module("numpy")
    name = adapter["id"]
    empty_dtype = [("x", "<u2"), ("y", "<u2"), ("p", "<i2"), ("t", "<i8")]

    def concat(chunks):
        return np.concatenate(chunks) if chunks else np.empty(0, dtype=empty_dtype)

    if name == "metavision":
        if kind == "dat":
            cls = module.EventDatReader
            def read_dat():
                reader = cls(path)
                count = reader.event_count()
                return reader.load_n_events(count) if count else np.empty(0, dtype=empty_dtype)
            return read_dat
        if kind == "hdf5":
            cls = importlib.import_module("metavision_core.event_io.h5_io").HDF5EventsReader
            def read_hdf5():
                reader = cls(path)
                count = reader.total_num_events_CD
                return reader.load_n_events(count) if count else np.empty(0, dtype=empty_dtype)
            return read_hdf5
        return lambda: concat([events.copy() for events in module.EventsIterator(input_path=path, delta_t=100000)])
    if name == "eventcv":
        if kind == "aedat4":
            def read_lazy():
                reader = module.open(path)
                return reader.slice_count(0, reader.n_events).numpy()
            return read_lazy
        return lambda: module.load(path).numpy()
    if name == "evlib":
        return lambda: module.load_events(path, sort=False).collect()
    if name == "expelliarmus":
        encoding = "dat" if kind == "dat" else raw_encoding(path)
        if encoding not in ("dat", "evt2", "evt3"):
            raise NotImplementedError("Wizard documents EVT2, EVT3 and DAT encodings")
        return lambda: module.Wizard(encoding=encoding).read(path)
    if name == "aestream":
        return lambda: module.FileInput(path, (1280, 720)).load()
    if name == "tonic":
        importlib.import_module("aedat")
        return lambda: module.read_aedat4(path)
    if name == "evutils":
        return lambda: module.EventReader(path).read_all()
    if name == "faery":
        return lambda: module.events_stream_from_file(path).to_array()
    if name == "dv_processing":
        def read_dv():
            reader = module.io.MonoCameraRecording(path)
            chunks = []
            while True:
                batch = reader.getNextEventBatch()
                if batch is None:
                    break
                chunks.append(batch.numpy())
            return concat(chunks)
        return read_dv
    raise ValueError("unknown adapter " + name)


def peak_rss():
    try:
        import resource
        amount = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(amount if sys.platform == "darwin" else amount * 1024)
    except ImportError:
        return None


def canonical(data, adapter):
    """Normalize representation only; timestamp origins and event multiplicities stay intact."""
    np = importlib.import_module("numpy")
    name = adapter["id"]
    if name == "eventcv":
        x, y, t, p = data[:, 0], data[:, 1], data[:, 2], data[:, 3]
    elif name == "evlib":
        x, y = data["x"].to_numpy(), data["y"].to_numpy()
        p, t = data["polarity"].to_numpy(), data["t"].dt.total_microseconds().to_numpy()
    elif name in ("aestream", "dv_processing") and data.dtype.names and "timestamp" in data.dtype.names:
        x, y, p, t = data["x"], data["y"], data["polarity"], data["timestamp"]
    elif name == "faery":
        x, y, p, t = data["x"], data["y"], data["on"], data["t"]
    elif name == "evutils":
        if isinstance(data, tuple):
            data = data[0]
        x, y, p, t = np.asarray(data.x), np.asarray(data.y), np.asarray(data.p), np.asarray(data.t)
    else:
        x, y, p, t = data["x"], data["y"], data["p"], data["t"]
    for values, low, high in ((x, 0, 65535), (y, 0, 65535), (t, -(1 << 63), (1 << 63) - 1)):
        if not np.all(np.isfinite(values)) or np.any(values < low) or np.any(values > high) or np.any(values != np.floor(values)):
            raise ValueError("event coordinate or timestamp is outside the canonical integer range")
    if np.any(~np.isin(p, (-1, 0, 1))):
        raise ValueError("event polarity is outside -1, 0, 1")
    output = np.zeros(len(x), dtype=canonical_dtype(np))
    output["x"], output["y"], output["p"], output["t"] = x, y, p > 0, t
    return output


def canonical_dtype(np):
    return np.dtype(dict(names=["x", "y", "p", "t"], formats=["<u2", "<u2", "<i2", "<i8"], offsets=[0, 2, 4, 8], itemsize=16))


def digest_file(path, reference=None):
    try:
        np = importlib.import_module("numpy")
    except ImportError:
        return digest_file_stdlib(path, reference)
    count = os.path.getsize(path) // 16
    data = np.memmap(path, dtype="V16", mode="r", shape=(count,)) if count else np.empty(0, dtype="V16")
    sorted_data = np.sort(data)
    digest = hashlib.sha256(memoryview(sorted_data).cast("B")).hexdigest()
    del sorted_data
    first = None
    if reference:
        nref = os.path.getsize(reference) // 16
        ref = np.memmap(reference, dtype="V16", mode="r", shape=(nref,)) if nref else np.empty(0, dtype="V16")
        # Bounded comparison scratch, even for recordings with hundreds of millions of events.
        for start in range(0, min(count, nref), 1 << 20):
            stop = min(start + (1 << 20), count, nref)
            unequal = np.flatnonzero(data[start:stop] != ref[start:stop])
            if len(unequal):
                first = start + int(unequal[0])
                break
        if first is None and count != nref:
            first = min(count, nref)
    return dict(events=count, digest=digest, order_same=first is None, first_differing_event_index=first)


def digest_file_stdlib(path, reference=None):
    """External merge sort: at most 1 MiB input, one sorted run and 64 open inputs per merge."""
    def merged_blocks(paths):
        with ExitStack() as stack:
            streams = [stack.enter_context(open(p, "rb")) for p in paths]
            merged = heapq.merge(*(iter(lambda s=s: s.read(16), b"") for s in streams))
            while True:
                block = b"".join(itertools.islice(merged, 1 << 16))
                if not block:
                    break
                yield block

    digest = hashlib.sha256()
    with tempfile.TemporaryDirectory(prefix="event-vision-sdk-compare-sort-") as scratch:
        runs = []
        serial = 0
        with open(path, "rb") as source:
            while True:
                block = source.read(SORT_CHUNK_BYTES)
                if not block:
                    break
                records = sorted(block[i:i + 16] for i in range(0, len(block), 16))
                run = Path(scratch) / str(serial)
                serial += 1
                run.write_bytes(b"".join(records))
                runs.append(run)
        while len(runs) > SORT_FAN_IN:
            next_runs = []
            for start in range(0, len(runs), SORT_FAN_IN):
                group = runs[start:start + SORT_FAN_IN]
                out = Path(scratch) / str(serial)
                serial += 1
                with open(out, "wb") as target:
                    for block in merged_blocks(group):
                        target.write(block)
                for old in group:
                    old.unlink()
                next_runs.append(out)
            runs = next_runs
        for block in merged_blocks(runs):
            digest.update(block)
    first = None
    if reference:
        with open(path, "rb") as output, open(reference, "rb") as original:
            offset = 0
            while True:
                a, b = output.read(1 << 20), original.read(1 << 20)
                if a != b:
                    common = min(len(a), len(b))
                    first = offset + next((i // 16 for i in range(0, common, 16) if a[i:i + 16] != b[i:i + 16]), common // 16)
                    break
                if not a:
                    break
                offset += len(a) // 16
    return dict(events=os.path.getsize(path) // 16, digest=digest.hexdigest(),
                order_same=first is None, first_differing_event_index=first)


def worker(config):
    adapter = next(a for a in ADAPTERS if a["id"] == config["reader"])
    result = probe(adapter, config["kind"])
    if result["status"] != "ok":
        return result
    try:
        read = prepare(adapter, config["path"], config["kind"])
        if config["mode"] == "time":
            warmup = read()
            del warmup
            gc.collect()
            start = time.perf_counter()
            data = read()
            seconds = time.perf_counter() - start
            result.update(events=event_count(adapter, data), seconds=seconds, peak_rss_bytes=peak_rss())
        else:
            data = canonical(read(), adapter)
            data.tofile(config["export"])
            del data
            result.update(digest_file(config["export"], config["reference"]))
    except (ImportError, ModuleNotFoundError) as error:
        result.update(status="not installed", pip=install_line(adapter), detail=str(error))
    except NotImplementedError as error:
        result.update(status="unsupported format", detail=str(error))
    except Exception as error:
        result.update(status="read error", detail=type(error).__name__ + ": " + str(error))
    return result


def event_count(adapter, data):
    if adapter["id"] == "evutils":
        if isinstance(data, tuple):
            data = data[0]
        return len(data.x)
    return len(data)


def child(command, result):
    # stdout/stderr go to temporary files, so chatty extension modules cannot exhaust a PIPE buffer.
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        process = subprocess.run(command, stdout=out, stderr=err, check=False)
        if process.returncode != 0 or not Path(result).is_file():
            err.seek(0)
            detail = err.read(4096).decode("utf8", errors="replace").strip()
            return dict(status="worker error", detail="worker exit %s: %s" % (process.returncode, detail))
    with open(result, encoding="utf8") as source:
        value = json.load(source)
    if not isinstance(value, dict) or "status" not in value:
        raise ValueError("invalid worker JSON protocol")
    return value


def run(cli, path, reps):
    kind = file_kind(path)
    rows = []
    with tempfile.TemporaryDirectory(prefix="event-vision-sdk-compare-workers-") as scratch:
        scratch = Path(scratch)
        serial = 0
        python_commands = {}
        discoveries = {}
        def invoke(reader, mode, reference=None):
            nonlocal serial
            serial += 1
            result = scratch / (str(serial) + ".json")
            export = scratch / (str(serial) + ".evcd")
            if reader == "event-vision-sdk":
                value = child(cli + ["__bench-compare-worker", mode, path, str(result), str(export)], result)
            else:
                config = dict(reader=reader, mode=mode, path=path, kind=kind, export=str(export), reference=str(reference))
                config_file = scratch / (str(serial) + "-config.json")
                config_file.write_text(json.dumps(config), encoding="utf8")
                suffix = ["-B", __file__, "worker", str(config_file), str(result)]
                value = child(python_commands.get(reader, [sys.executable]) + suffix, result)
                if value["status"] in ("not installed", "unavailable") and not value.get("module_importable") and reader not in python_commands:
                    adapter = next(a for a in ADAPTERS if a["id"] == reader)
                    bridge = path_python(adapter)
                    if bridge is not None:
                        if bridge["status"] == "path python":
                            python_commands[reader] = bridge["python_command"]
                            discoveries[reader] = dict(path_executable=bridge["path_executable"], python_command=bridge["python_command"], discovery="PATH Python console script")
                            value = child(python_commands[reader] + suffix, result)
                            if value["status"] in ("not installed", "unavailable"):
                                value.update(status="unavailable", detail="Found on PATH at %s; its shebang Python could not import the reader or a dependency: %s" % (bridge["path_executable"], value.get("detail", "unknown import error")))
                        else:
                            value.update(bridge)
                value.update(discoveries.get(reader, {}))
            return value, export

        native, reference = invoke("event-vision-sdk", "verify")
        if native["status"] != "ok":
            raise RuntimeError("native whole-file read failed: " + native.get("detail", "unknown error"))
        reference_digest = digest_file(reference)["digest"]
        for reader in ["event-vision-sdk"] + [a["id"] for a in ADAPTERS]:
            samples = []
            peaks = []
            row = {"reader": reader}
            for _ in range(reps):
                sample, _ = invoke(reader, "time")
                row.update(sample)
                if sample["status"] != "ok":
                    break
                samples.append(sample["seconds"])
                if sample.get("peak_rss_bytes") is not None:
                    peaks.append(sample["peak_rss_bytes"])
            if row["status"] == "ok":
                row.update(warm_samples_s=samples, warm_median_s=statistics.median(samples),
                           peak_rss_bytes=max(peaks) if peaks else None)
                row["events_per_s"] = row["events"] / row["warm_median_s"]
                if reader == "event-vision-sdk":
                    row.update(same_output="same", digest=reference_digest, order_same=True,
                               first_differing_event_index=None, measurement="whole file to EventBatch")
                else:
                    verified, export = invoke(reader, "verify", reference)
                    if verified["status"] == "ok":
                        row.update(verified)
                        row["same_output"] = "same" if row["events"] == native["events"] and row["digest"] == reference_digest else "differs"
                        row["reference_digest"] = reference_digest
                    else:
                        row.update(same_output="not checked", detail=verified.get("detail", "verification failed"), verification_status=verified["status"])
                    if export.exists():
                        export.unlink()
            rows.append(row)
    return dict(schema="event_vision_sdk.bench-compare.v1", file=path, format=kind, reps=reps, readers=rows,
                cold="cold: not measured; a cold OS cache was not established (shared cache is left intact)",
                normalization="x/y unsigned integers; p=-1/0 -> 0, p=1 -> 1; t integer microseconds; timestamp origins retained",
                digest="SHA-256 of lexicographically sorted 16-byte little-endian x:u16,y:u16,p:i16,pad:zero16,t:i64 records, duplicates retained",
                memory="maximum fresh timing-worker high-water RSS including imports and warmup; verification excluded")


if __name__ == "__main__":
    if sys.argv[1] == "worker":
        with open(sys.argv[2], encoding="utf8") as source:
            answer = worker(json.load(source))
        Path(sys.argv[3]).write_text(json.dumps(answer, allow_nan=False), encoding="utf8")
    elif sys.argv[1] == "run":
        answer = run(sys.argv[5:], sys.argv[2], int(sys.argv[3]))
        Path(sys.argv[4]).write_text(json.dumps(answer, allow_nan=False), encoding="utf8")
    else:
        raise ValueError("unknown helper operation")
