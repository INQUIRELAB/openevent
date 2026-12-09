import hashlib
import json
import os

import numpy as np

SCHEMA = "event_vision_sdk.receipt"
VERSION = 1
NOT_COMPUTED = "not computed"
EVENT_COLUMNS = ("x", "y", "p", "t")
EVENT_DTYPES = ("<u2", "<u2", "|u1", "<i8")
WINDOW_RULE = "t_start <= t < t_end"

__all__ = ["SCHEMA", "VERSION", "NOT_COMPUTED", "is_receipt", "tensor_digest", "events_digest", "file_sha256",
           "verify", "reproduce", "dumps", "loads"]


def is_receipt(value):
    """True if value is a receipt dict (schema "event_vision_sdk.receipt")."""
    return isinstance(value, dict) and value.get("schema") == SCHEMA


def dumps(receipt):
    """Write a receipt as compact JSON with sorted keys."""
    return json.dumps(receipt, sort_keys=True, separators=(",", ":"))


def loads(text):
    """Read a receipt from its JSON form; raises ValueError if the text is not a receipt."""
    receipt = json.loads(text)
    if not is_receipt(receipt):
        raise ValueError(f"not a {SCHEMA} object")
    return receipt


def _numpy(value):
    if type(value).__name__ == "SparseTensor" and type(value).__module__.startswith("event_vision_sdk"):
        return np.asarray(value.to_dense()), "sparse"
    if hasattr(value, "detach") and hasattr(value, "cpu"):
        return value.detach().cpu().resolve_conj().resolve_neg().numpy(), "dense"
    return np.asarray(value), "dense"


def _le(array):
    array = np.ascontiguousarray(array)
    if array.dtype.byteorder == ">":
        array = array.astype(array.dtype.newbyteorder("<"))
    return array


def _sha(arrays):
    h = hashlib.sha256()
    for a in arrays:
        a = _le(a)
        if a.size:
            h.update(memoryview(a).cast("B"))
    return h.hexdigest()


def tensor_digest(tensor):
    """Hash a dense, sparse or events tensor: layout, shape, dtype and SHA-256 of its little-endian C-order bytes."""
    array, layout = _numpy(tensor)
    array = _le(array)
    return {"layout": layout, "shape": list(array.shape), "dtype": array.dtype.str, "sha256": _sha([array])}


def _event_columns(events):
    if isinstance(events, tuple):
        return [_numpy(c)[0] for c in events]
    if isinstance(events, np.ndarray) and events.dtype.names:
        return [events[c] for c in EVENT_COLUMNS]
    if isinstance(events, dict):
        return [_numpy(events[c])[0] for c in EVENT_COLUMNS]
    return [_numpy(getattr(events, c))[0] for c in EVENT_COLUMNS]


def _canonical(column, dtype):
    out = np.ascontiguousarray(column, dtype=dtype)
    if out.dtype != column.dtype and not np.array_equal(out, column):
        raise ValueError(f"event column of dtype {column.dtype} does not fit {dtype}")
    return out


def events_digest(events):
    """Hash event columns x, y, p, t (uint16, uint16, uint8, int64 little-endian) with SHA-256."""
    cols = [_canonical(np.asarray(c), d) for c, d in zip(_event_columns(events), EVENT_DTYPES)]
    return {"layout": "events", "count": int(len(cols[3])), "columns": list(EVENT_COLUMNS),
            "dtypes": list(EVENT_DTYPES), "sha256": _sha(cols)}


def file_sha256(path, block=1 << 22):
    """SHA-256 of every byte of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(block)
            if not chunk:
                return h.hexdigest()
            h.update(chunk)


def _digest(value, layout):
    return events_digest(value) if layout == "events" else tensor_digest(value)


def _compare(expected, got, keys):
    return {k: expected.get(k) == got.get(k) for k in keys}


def _verify_one(tensor, receipt):
    checks = {"schema": receipt.get("schema") == SCHEMA and receipt.get("version") == VERSION}
    want = receipt.get("tensor") or {}
    layout = want.get("layout", "dense")
    try:
        got = _digest(tensor, layout)
    except Exception as error:
        return {"ok": False, "checks": {**checks, "readable": False}, "failed": ["readable"], "error": repr(error)}
    keys = ("layout", "count", "dtypes", "sha256") if layout == "events" else ("layout", "shape", "dtype", "sha256")
    checks.update(_compare(want, got, keys))
    failed = [k for k, v in checks.items() if not v]
    return {"ok": not failed, "checks": checks, "failed": failed, "expected": want, "got": got}


def _rows(tensor, n):
    if isinstance(tensor, dict) and set(EVENT_COLUMNS) <= set(tensor):
        cols = {c: _numpy(tensor[c])[0] for c in EVENT_COLUMNS}
        if "offsets" in tensor:
            off = _numpy(tensor["offsets"])[0]
            return [{c: cols[c][off[i]:off[i + 1]] for c in EVENT_COLUMNS} for i in range(n)]
        if "lengths" in tensor:
            lengths = _numpy(tensor["lengths"])[0]
            return [{c: cols[c][i, :lengths[i]] for c in EVENT_COLUMNS} for i in range(n)]
        raise ValueError("batched event columns need 'lengths' (padded) or 'offsets' (packed)")
    array, _ = _numpy(tensor)
    if array.shape[:1] != (n,):
        raise ValueError(f"batch holds {array.shape[:1]} rows, receipts {n}")
    return [array[i] for i in range(n)]


def verify(tensor, receipt):
    """Check a tensor (or a batch, against a list of receipts) against its receipt using NumPy and SHA-256 only.
    Returns {"ok", "checks", "failed", "expected", "got"}; a batch returns {"ok", "failed", "rows"}."""
    if isinstance(receipt, (list, tuple)):
        rows = [_verify_one(row, r) for row, r in zip(_rows(tensor, len(receipt)), receipt)]
        failed = [i for i, r in enumerate(rows) if not r["ok"]]
        return {"ok": not failed, "failed": failed, "rows": rows}
    if not is_receipt(receipt):
        return {"ok": False, "checks": {"schema": False}, "failed": ["schema"]}
    return _verify_one(tensor, receipt)


def _plain(value):
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return repr(value)


def _mode(mode):
    if mode is True or mode == "fast":
        return "fast"
    if mode == "full":
        return "full"
    raise ValueError(f"receipt must be True, 'fast' or 'full', not {mode!r}")


def _sdk():
    import event_vision_sdk
    return {"name": "event_vision_sdk", "version": event_vision_sdk.__version__}


def _ledger(ledger):
    if ledger is None:
        return None
    if isinstance(ledger, str):
        import event_vision_sdk
        text, ledger = ledger, event_vision_sdk.Ledger.from_json(ledger)
    else:
        text = ledger.to_json()
    lost = ledger.events_lost
    return {"state": ledger.state, "clean": bool(ledger.is_clean),
            "events_lost": {"lo": lost.lo, "hi": lost.hi, "certainty": str(lost.certainty)},
            "sha256": hashlib.sha256(text.encode()).hexdigest()}


def _source(recording, mode):
    if recording is None:
        return None, None
    path = os.path.abspath(recording.path)
    source = {"path": path, "name": os.path.basename(path), "size": int(recording.file_size),
              "sha256": file_sha256(path) if mode == "full" else NOT_COMPUTED}
    reader = {"format": recording.format, "open": _plain(dict(recording.open_options)),
              "time_base": recording.time_base, "time_unit": recording.time_unit,
              "convention": dict(recording.header).get("aedat2.convention")}
    return source, reader


def _ledger_of(recording):
    try:
        return recording.ledger()
    except RuntimeError:
        return None


def _window(edges, unit):
    if edges is None:
        return None
    return {"t_start": int(edges[0]), "t_end": int(edges[1]), "unit": unit, "rule": WINDOW_RULE}


def _counts(read, report):
    report = report or {}
    return {"read": None if read is None else int(read), "used": report.get("used"),
            "outside_window": report.get("outside_window"), "out_of_geometry": report.get("out_of_geometry")}


def _times(events):
    return _event_columns(events)[3]


def _events_info(events, mode):
    if events is None:
        return None
    t = np.asarray(_times(events))
    info = {"count": int(len(t)), "t_first": int(t[0]) if len(t) else None, "t_last": int(t[-1]) if len(t) else None}
    info["sha256"] = events_digest(events)["sha256"] if mode == "full" else NOT_COMPUTED
    return info


def _build(*, mode, tensor, layout="dense", function, kind, preset, params, geometry, selection, window, counts,
           recording=None, ledger=None, events=None, extra=None, head=None):
    mode = _mode(mode)
    source, reader = head if head is not None else _source(recording, mode)
    r = {"schema": SCHEMA, "version": VERSION, "sdk": _sdk(), "source": source, "reader": reader,
         "selection": selection, "window": window,
         "representation": {"function": function, "kind": kind, "preset": preset, "params": _plain(params or {}),
                            "geometry": None if geometry is None else [int(geometry[0]), int(geometry[1])]},
         "counts": counts, "events": _events_info(events, mode),
         "ledger": _ledger(ledger),
         "tensor": events_digest(tensor) if layout == "events" else tensor_digest(tensor)}
    if extra:
        r.update(_plain(extra))
    return r


def _geometry(events, given):
    g = getattr(events, "geometry", None)
    return g if g is not None else given


def _selection(source, stream, offset, n):
    if source is None:
        return {"by": "none"}
    if offset is None and stream is not None:
        offset = int(stream.stats["events"]) - n
    if offset is None:
        return {"by": "whole", "count": n}
    return {"by": "event_index", "offset": int(offset), "count": n}


def _recording(source):
    if source is None or hasattr(source, "open_options"):
        return source
    import event_vision_sdk
    return event_vision_sdk.open(os.fspath(source))


def _unit(events, recording):
    u = getattr(events, "time_unit", None)
    return u or (recording.time_unit if recording is not None else "us")


def _for_represent(events, kind, kwargs, out, report_wanted, mode, source, stream, offset):
    recording = _recording(source)
    params = {k: v for k, v in kwargs.items() if k not in ("preset", "ledger", "geometry")}
    preset = kwargs.get("preset")
    tensor, rep = (out if isinstance(out, tuple) else (out, None))
    n = len(_times(events))
    edges = params.get("window")
    if edges is None and stream is not None:
        edges = stream.window
    ledger = getattr(events, "ledger", None)
    if ledger is None and stream is not None:
        try:
            ledger = stream.ledger()
        except RuntimeError:
            ledger = None
    r = _build(mode=mode, tensor=tensor, function="represent", kind=kind, preset=preset, params=params,
               geometry=_geometry(events, kwargs.get("geometry")), selection=_selection(recording, stream, offset, n),
               window=_window(edges, _unit(events, recording)), counts=_counts(n, rep), recording=recording,
               ledger=ledger, events=events, extra={"geometry_given": kwargs.get("geometry")})
    return (tensor, rep, r) if report_wanted else (tensor, r)


def _recording_represent(recording, kind, preset, params, out, report_wanted, mode):
    tensor, rep = out
    params = dict(params or {})
    read = sum(rep.get(k) or 0 for k in ("used", "outside_window", "out_of_geometry"))
    r = _build(mode=mode, tensor=tensor, function="Recording.represent", kind=kind, preset=preset, params=params,
               geometry=recording.geometry, selection={"by": "whole", "count": read},
               window=_window(params.get("window"), recording.time_unit), counts=_counts(read, rep),
               recording=recording, ledger=_ledger_of(recording), events=None)
    return (tensor, rep, r) if report_wanted else (tensor, r)


def _for_stacked(tensor, *, call, mode, preset, geometry, params, report, recording, offset, pushed, first, windows,
                 ledger):
    return _build(mode=mode, tensor=tensor, function="StackedHistogram." + call, kind="stacked_histogram",
                  preset=preset, params=params, geometry=geometry,
                  selection=None if recording is None and offset is None else
                  {"by": "event_index", "offset": int(offset or 0), "count": int(pushed)},
                  window=None, counts=_counts(pushed, report), recording=recording, ledger=ledger, events=None,
                  extra={"windows": {"first": int(first), "count": int(windows)}})


def _for_dataset_sample(*, mode, function, tensor, layout, head, geometry, offset, count, edges, unit, ledger_json,
                        events, representation=None, params=None, transform=None):
    selection = {"by": "whole", "count": int(count)} if offset is None else {"by": "event_index", "offset": int(offset), "count": int(count)}
    extra = {"transform": None if transform is None else getattr(transform, "__qualname__", repr(transform))}
    return _build(mode=mode, tensor=tensor, layout=layout, function=function, kind=representation, preset=None,
                  params=params or {}, geometry=geometry, selection=selection, window=_window(edges, unit),
                  counts=_counts(count, None), head=head, ledger=ledger_json, events=events, extra=extra)


def _open_kwargs(options, convention=None):
    options = dict(options)
    dataset = options.pop("dataset", None)
    fmt = options.pop("format")
    kw = {k: v for k, v in options.items() if v is not None}
    if fmt == "dataset":
        for k, v in json.loads(dataset).items():
            if v is not None and k != "max_events":
                kw[k] = tuple(v) if k == "geometry" else v
    else:
        kw["format"] = fmt
    if "geometry" in kw:
        kw["geometry"] = tuple(kw["geometry"])
    if convention is not None:
        kw["convention"] = convention
    return kw


def _select(recording, selection):
    events = recording.read(layout="soa")
    if selection.get("by") == "event_index":
        o = selection["offset"]
        events = events[o:o + selection["count"]]
    return events


def _recompute(receipt, recording):
    import event_vision_sdk
    rep = receipt["representation"]
    fn, kind, preset, params = rep["function"], rep["kind"], rep["preset"], dict(rep["params"])
    for k, v in params.items():
        if k == "window" and v is not None:
            params[k] = tuple(v)
    if fn == "Recording.represent" or (fn == "FileDataset" and receipt.get("fused")):
        if kind == "hats":
            return recording.represent(kind, preset=preset, **params), None
        return recording.represent(kind, preset=preset, report=True, **params)
    events = _select(recording, receipt["selection"])
    if fn in ("represent", "FileDataset") and kind is not None:
        geometry = receipt.get("geometry_given")
        extra = {} if geometry is None else {"geometry": tuple(geometry)}
        if kind == "hats":
            return event_vision_sdk._native.represent(events, kind, preset=preset, **extra, **params), None
        return event_vision_sdk._native.represent(events, kind, preset=preset, report=True, **extra, **params)
    if fn.startswith("StackedHistogram."):
        h = event_vision_sdk._native.StackedHistogram(preset, geometry=tuple(rep["geometry"]), **params)
        parts = [h.push(events)]
        if fn.endswith("finish"):
            parts.append(h.finish())
        allw = np.concatenate(parts, axis=0)
        w = receipt["windows"]
        return allw[w["first"]:w["first"] + w["count"]], dict(h.report)
    return events, None


def reproduce(receipt, *, path=None):
    """Reopen the receipt's source file, rerun its representation and compare with the receipt.
    path= reads a moved copy. Returns {"ok", "checks", "failed", "tensor", "verify"}."""
    if not is_receipt(receipt):
        raise ValueError(f"not a {SCHEMA} object")
    source = receipt.get("source")
    if source is None or (receipt.get("selection") or {}).get("by") == "none":
        return {"ok": False, "failed": ["source"], "checks": {"source": False}, "reason": "events came from memory, not a file"}
    if receipt.get("transform"):
        return {"ok": False, "failed": ["transform"], "checks": {"transform": False}, "reason": "a transform ran after the SDK; its code is not in the receipt"}
    import event_vision_sdk
    path = os.fspath(path) if path is not None else source["path"]
    checks = {"size": os.path.getsize(path) == source["size"]}
    if source.get("sha256", NOT_COMPUTED) != NOT_COMPUTED:
        checks["source_sha256"] = file_sha256(path) == source["sha256"]
    recording = event_vision_sdk.open(path, **_open_kwargs(receipt["reader"]["open"], receipt["reader"].get("convention")))
    tensor, report = _recompute(receipt, recording)
    v = verify(tensor, receipt)
    checks.update({"tensor_" + k: ok for k, ok in v["checks"].items()})
    if report is not None:
        counts = receipt.get("counts") or {}
        for k in ("used", "outside_window", "out_of_geometry"):
            if counts.get(k) is not None:
                checks["count_" + k] = counts[k] == report.get(k)
    failed = [k for k, ok in checks.items() if not ok]
    return {"ok": not failed, "checks": checks, "failed": failed, "tensor": tensor, "verify": v}
