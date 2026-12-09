import hashlib as _hashlib
import json as _json
import os as _os
import queue as _queue
import shutil as _shutil
import struct as _struct
import subprocess as _subprocess
import sys as _sys
import tempfile as _tempfile
import threading as _threading
import time as _time

import numpy as _np

from . import _native as _n

__all__ = ["live", "Live", "engine_key"]

_BUILD = """
import sys
import tensorrt as trt
onnx_path, out, pool = sys.argv[1], sys.argv[2], int(sys.argv[3])
log = trt.Logger(trt.Logger.WARNING)
b = trt.Builder(log)
net = b.create_network()
try:
    p = trt.OnnxParser(net, log)
except TypeError:
    p = trt.OnnxParser(net)
if not p.parse_from_file(onnx_path):
    sys.exit(p.get_error(0))
c = b.create_builder_config()
c.set_flag(trt.BuilderFlag.FP16)
c.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, pool)
e = b.build_serialized_network(net, c)
if e is None:
    sys.exit("the engine did not build")
open(out, "wb").write(e)
"""


def _say(message):
    print(f"live: {message}", file=_sys.stderr, flush=True)


def _clean_env():
    env = dict(_os.environ)
    for name in ("LD_LIBRARY_PATH", "PYTHONPATH", "PYTHONHOME"):
        env.pop(name, None)
    return env


def _root():
    root = _os.environ.get("EVENT_VISION_SDK_CACHE") or _os.path.join(_os.path.expanduser("~"), ".cache", "event-vision-sdk", "tensors")
    return _os.path.join(_os.path.dirname(root.rstrip("/\\")), "engines")


def _trt_python():
    for py in dict.fromkeys((_sys.executable, "/usr/bin/python3")):
        try:
            got = _subprocess.run([py, "-c", "import tensorrt;print(tensorrt.__version__)"], env=_clean_env(), capture_output=True, text=True, timeout=120)
        except (OSError, _subprocess.TimeoutExpired):
            continue
        if got.returncode == 0:
            return py, got.stdout.strip()
    return None, None


def _no_engine_reason():
    if not _sys.platform.startswith("linux"):
        return "the engine route runs on Linux"
    if _shutil.which("g++") is None:
        return "no g++ to build the engine shim"
    if _trt_python()[0] is None:
        return "no TensorRT on this machine"
    return None


def _sha256(path):
    h = _hashlib.sha256()
    with open(path, "rb") as f:
        for part in iter(lambda: f.read(1 << 24), b""):
            h.update(part)
    return h.hexdigest()


def _shim_source():
    return _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "_trtshim.cpp")


def engine_key(model, version):
    settings = dict(checkpoint=_sha256(model.checkpoint), input=model.input.to_dict(), variant=model.variant, geometry=list(model.geometry),
                    classes=list(model.classes), in_res=list(model.in_res), precision="fp16", tensorrt=version, shim=_sha256(_shim_source()))
    return _hashlib.sha256(_json.dumps(settings, sort_keys=True).encode()).hexdigest()[:24], settings


def _export_onnx(model, out):
    import torch
    F = torch.nn.functional
    mdl = model.model
    cell = next(m for m in mdl.modules() if type(m).__name__ == "DWSConvLSTM2d")
    kind = type(cell)

    def lstm_forward(self, x, h_and_c_previous=None):
        if h_and_c_previous is None:
            h_and_c_previous = (torch.zeros_like(x), torch.zeros_like(x))
        h_tm1, c_tm1 = h_and_c_previous
        if self.conv_only_hidden:
            h_tm1 = self.conv3x3_dws(h_tm1)
        xh = torch.cat((x, h_tm1), dim=1)
        if not self.conv_only_hidden:
            xh = self.conv3x3_dws(xh)
        mix = self.conv1x1(xh)
        d = self.dim
        gates = torch.sigmoid(mix[:, :3 * d])
        cell_input = torch.tanh(mix[:, 3 * d:])
        c_t = gates[:, :d] * c_tm1 + gates[:, d:2 * d] * cell_input
        h_t = gates[:, 2 * d:3 * d] * torch.tanh(c_t)
        return h_t, c_t

    class Wrapped(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.mdl = m

        def forward(self, x, *s):
            states = [(s[2 * i], s[2 * i + 1]) for i in range(len(s) // 2)]
            feats, st = self.mdl.forward_backbone(x=x, previous_states=states)
            preds, _ = self.mdl.forward_detect(backbone_features=feats)
            flat = []
            for h, c in st:
                flat += [h, c]
            return (preds, *flat)

    h, w = model.in_res
    channels = model.input.channels
    ww = Wrapped(mdl).eval()
    xs = [torch.rand(1, channels, h, w) for _ in range(2)]
    upsample, forward = mdl.fpn.upsample, kind.forward
    try:
        mdl.fpn.upsample = lambda z: F.interpolate(z, scale_factor=2, mode="nearest")
        with torch.inference_mode():
            _, first = mdl.forward_backbone(x=xs[0], previous_states=None)
            st = [v for a, b in first for v in (a, b)]

            def roll():
                s, o = [torch.zeros_like(v) for v in st], []
                for xi in xs:
                    r = ww(xi, *s)
                    o.append(r[0])
                    s = list(r[1:])
                return o

            ref = roll()
            kind.forward = lstm_forward
            if not all(torch.equal(a, b) for a, b in zip(ref, roll())):
                raise RuntimeError("the exportable LSTM differs from the model's own")
        names = [f"{k}{i + 1}" for i in range(len(first)) for k in ("h", "c")]
        with torch.no_grad():
            torch.onnx.export(ww, (torch.zeros(1, channels, h, w), *[torch.zeros_like(v) for v in st]), out, input_names=["x"] + names,
                              output_names=["preds"] + [n + "_out" for n in names], opset_version=17, dynamo=False, do_constant_folding=True)
    finally:
        mdl.fpn.upsample, kind.forward = upsample, forward


def _compile_shim(out):
    machine = _subprocess.run(["g++", "-dumpmachine"], capture_output=True, text=True).stdout.strip()
    cuda = "/usr/local/cuda"
    got = _subprocess.run(["g++", "-O3", "-std=c++17", "-fPIC", "-shared", _shim_source(), "-o", out, f"-I/usr/include/{machine}", f"-I{cuda}/include",
                           f"-L{cuda}/lib64", "-lnvinfer", "-lcudart", f"-Wl,-rpath,{cuda}/lib64"], capture_output=True, text=True, env=_clean_env())
    if got.returncode:
        raise RuntimeError(f"building the engine shim failed: {got.stderr[-400:]}")


def _build_engine(model, py, version, folder, key, settings):
    root = _os.path.dirname(folder)
    _os.makedirs(root, exist_ok=True)
    tmp = _tempfile.mkdtemp(prefix=key + ".", dir=root)
    try:
        t0 = _time.time()
        _say(f"exporting {_os.path.basename(model.checkpoint)} for TensorRT {version}, first use of this checkpoint and these settings")
        onnx = _os.path.join(tmp, "model.onnx")
        _export_onnx(model, onnx)
        t1 = _time.time()
        _say(f"exported in {t1 - t0:.0f} s, building the engine")
        got = _subprocess.run([py, "-c", _BUILD, onnx, _os.path.join(tmp, "engine"), str(3 << 30)], capture_output=True, text=True, env=_clean_env())
        if got.returncode:
            raise RuntimeError(f"the engine build failed: {got.stderr[-800:]}")
        _os.remove(onnx)
        t2 = _time.time()
        _compile_shim(_os.path.join(tmp, "libtrtshim.so"))
        t3 = _time.time()
        with open(_os.path.join(tmp, "meta.json"), "w") as f:
            _json.dump(dict(settings=settings, export_s=t1 - t0, build_s=t2 - t1, shim_s=t3 - t2), f, indent=1)
        _os.replace(tmp, folder)
    except BaseException:
        _shutil.rmtree(tmp, ignore_errors=True)
        raise
    _say(f"engine ready in {t3 - t0:.0f} s: {folder}")
    return t3 - t0


def _engine(model):
    py, version = _trt_python()
    key, settings = engine_key(model, version)
    folder = _os.path.join(_root(), key)
    meta = _os.path.join(folder, "meta.json")
    first_use = 0.0
    if _os.path.isfile(meta):
        with open(meta) as f:
            if _json.load(f)["settings"] != settings:
                raise RuntimeError(f"{folder}: its saved settings differ from its key; delete this folder")
    else:
        device = _to_cpu(model)
        try:
            first_use = _build_engine(model, py, version, folder, key, settings)
        finally:
            _back(model, device)
    return _os.path.join(folder, "engine"), _os.path.join(folder, "libtrtshim.so"), first_use


def _to_cpu(model):
    import torch
    device = model.device
    if device.type != "cpu":
        model.model.to("cpu")
        torch.cuda.empty_cache()
    return device


def _back(model, device):
    if device.type != "cpu":
        model.model.to(device)


def _check_settings(model):
    from .input import read_settings
    path = getattr(model, "checkpoint", None)
    if path is None or not getattr(model, "settings_from_file", False):
        return
    saved = read_settings(path)[0]
    if saved.to_dict() != model.input.to_dict():
        saved.require(model.input, context=f"{path}.input.json now says {saved}, this model was loaded with {model.input}; load the checkpoint again")


def _stem(path):
    from ._bundles import _EVENTS
    for suffix in _EVENTS:
        if path.endswith(suffix):
            return path[:-len(suffix)]
    return _os.path.splitext(path)[0]


def _time_base(path):
    return "absolute" if str(_n.open(path).format).lower().replace(".", "").startswith("evt3") else "first"


def _first_time(path):
    from .input import _fields
    for block in _n.open(path, time_base=_time_base(path)).stream(layout="soa", coalesce=False):
        t = _fields(block)[3]
        if len(t):
            return int(t[0])
    raise ValueError(f"{path}: no events")


def _window_ends(model, path, labels):
    settings = model.input
    if settings.anchor == "grid":
        return None
    found = _os.path.expanduser(_os.fspath(labels)) if labels is not None else _stem(path) + "_bbox.npy"
    if not _os.path.isfile(found):
        _say(f"anchor {settings.anchor!r} needs label times and {found} is not there, so windows run on a {settings.window_us} us grid")
        return None
    if hasattr(model, "bundle"):
        from ._bundles import _schedule
        plan = _schedule(model, found)
        if plan is None:
            raise ValueError(f"{found}: no labels pass the {model.bundle['name']} filter")
        ends = _np.asarray(plan[2], _np.int64)
    else:
        times = _np.unique(_np.load(found)["t"].astype(_np.int64))
        ends = _np.asarray([e for e, _ in settings.plan(times)], _np.int64)
    ends = ends[ends - settings.window_us >= _first_time(path)]
    if not len(ends):
        raise ValueError(f"{found}: no window of its plan falls inside {path}; its label times must be in the file's own clock")
    return ends


def _evt3_copy(path):
    rec = _n.open(path)
    if str(rec.format).lower().replace(".", "").startswith("evt3"):
        return path
    from .input import _replay_cache
    st = _os.stat(path)
    key = _hashlib.sha256(f"{_os.path.abspath(path)}|{st.st_size}|{st.st_mtime_ns}".encode()).hexdigest()[:16]
    out = _os.path.join(_replay_cache(), f"{_os.path.basename(path)}_{key}_evt3.raw")
    if not _os.path.exists(out):
        _say(f"{_os.path.basename(path)} is {rec.format}; the live reader takes EVT3, writing a copy")
        _os.makedirs(_os.path.dirname(out), exist_ok=True)
        tmp = f"{out}.{_os.getpid()}.tmp.raw"
        _n.write(tmp, _n._read(path), format="evt3")
        _os.replace(tmp, out)
    return out


def _native_gap(model, source):
    reason = None
    if not hasattr(model, "in_res"):
        reason = "this model type has no engine export"
    elif not model.input.native or model.downsample != 2 or model.input.downsample != 1 or tuple(model.geometry) != (1280, 720) or tuple(model.in_res) != (384, 640):
        reason = f"the live tensor path takes 1280x720 sensors at RVT's half resolution and this model has {model.geometry}, {model.input}"
    elif source != "camera" and not source.lower().endswith(".raw"):
        reason = "the live reader takes a .raw recording or the camera"
    return reason or _no_engine_reason()


class Live:
    def __init__(self, model, source, *, speed=1.0, labels=None, record=None, tensors=None, deadline_ms=50.0):
        _check_settings(model)
        self.model, self.speed, self.record, self.tensors = model, float(speed), record, tensors
        if self.speed <= 0:
            raise ValueError(f"speed must be positive, not {speed}")
        self.deadline_ms = None if deadline_ms is None else float(deadline_ms)
        if self.deadline_ms is not None and self.deadline_ms <= 10:
            raise ValueError(f"deadline_ms must be above 10 or None, not {deadline_ms}")
        self.source = source if source == "camera" else _os.path.abspath(_os.path.expanduser(_os.fspath(source)))
        self.report = {}
        gap = _native_gap(model, self.source)
        self.backend = "pytorch" if gap else "tensorrt"
        self.first_use_s = 0.0
        if self.source == "camera" and gap:
            raise ValueError(f"the camera route needs the engine: {gap}")
        self.ends = None if self.source == "camera" else _window_ends(model, self.source, labels)
        if gap:
            if tensors is not None:
                raise ValueError(f"tensors= needs the engine: {gap}")
            _say(f"running PyTorch, not an engine: {gap}")
            self.report.update(backend="pytorch", reason=gap)
        else:
            self.engine, self.shim, self.first_use_s = _engine(model)
            self.report.update(backend="tensorrt", engine=self.engine, first_use_s=self.first_use_s)

    def __iter__(self):
        return self._pytorch() if self.backend == "pytorch" else self._tensorrt()

    def _arguments(self, out):
        model, settings = self.model, self.model.input
        cores = sorted(_os.sched_getaffinity(0))
        replay = self.source != "camera"
        work, env = cores, _clean_env()
        env.update(TRTSHIM_MAPPED="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
        conf = model.bundle["confidence"] if hasattr(model, "bundle") else model.score_thresh
        args = ["live-detect", "--out", out, "--ds2", "--classes", str(len(model.classes)), "--engine", self.engine, "--shim", self.shim, "--buffers", "4",
                "--window-ms", str(settings.window_us / 1000), "--bins", str(settings.params["bins"]), "--nms-conf", str(conf)]
        closed = settings.params.get("preset") == "rvt_2024"
        if closed:
            args.append("--closed")
        if replay:
            path = _evt3_copy(self.source)
            if len(cores) >= 3:
                work = cores[:-1]
                env["REPLAY_SRC_CPU"] = str(cores[-1])
            env.update(REPLAY_SPIN="1", REPLAY_SRC_QUEUE="256")
            args += ["--replay", path, "--speed", str(self.speed), "--replay-secs", "1"]
        else:
            args += ["--secs", "1000000000"]
        args += ["--decode-workers", str(max(1, min(4, len(work) - 1)))]
        if self.ends is None:
            args.append("--grid")
        else:
            listed = _os.path.join(out, "window_ends.txt")
            _np.savetxt(listed, self.ends if closed else self.ends - 1, fmt="%d")
            args += ["--window-ends", listed]
        if self.record is not None:
            args += ["--preds", _os.path.join(out, "preds.bin")]
        if self.deadline_ms is not None:
            args += ["--deadline-ms", str(self.deadline_ms)]
        if self.tensors is not None:
            args += ["--persist", _os.path.expanduser(_os.fspath(self.tensors))]
        return args, env, work, closed

    def _tensorrt(self):
        model = self.model
        out = _os.path.abspath(_os.path.expanduser(_os.fspath(self.record))) if self.record is not None else _tempfile.mkdtemp(prefix="evs_live_")
        _os.makedirs(out, exist_ok=True)
        device = _to_cpu(model)
        args, env, work, closed = self._arguments(out)
        rfd, wfd = _os.pipe()
        args += ["--detections-fd", str(wfd)]
        own = _os.sched_getaffinity(0)
        _os.sched_setaffinity(0, work)
        got = _queue.SimpleQueue()

        def read():
            with _os.fdopen(rfd, "rb") as f:
                while True:
                    head = f.read(20)
                    if len(head) < 20:
                        break
                    end, late, n = _struct.unpack("<qqI", head)
                    got.put((end, late, _np.frombuffer(f.read(28 * n), "<f4").reshape(n, 7)))
            got.put(None)

        with open(_os.path.join(out, "stdout.txt"), "wb") as stdout, open(_os.path.join(out, "stderr.txt"), "wb") as stderr:
            proc = _subprocess.Popen([_sys.executable, "-m", "event_vision_sdk", *args], env=env, stdout=stdout, stderr=stderr, pass_fds=(wfd,),
                                     preexec_fn=lambda: _os.sched_setaffinity(0, work))
        _os.close(wfd)
        reader = _threading.Thread(target=read, daemon=True)
        reader.start()
        try:
            while True:
                item = got.get()
                if item is None:
                    break
                yield self._detections(*item, closed)
            code = proc.wait()
            with open(_os.path.join(out, "stderr.txt"), "rb") as f:
                tail = f.read()[-800:].decode(errors="replace")
            if code:
                raise RuntimeError(f"the live pipeline stopped with code {code}: {tail}")
            stats = _os.path.join(out, "replay.json")
            if _os.path.isfile(stats):
                with open(stats) as f:
                    self.report["run"] = _json.load(f)
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait()
            reader.join(5)
            _os.sched_setaffinity(0, own)
            _back(model, device)
            if self.record is None:
                _shutil.rmtree(out, ignore_errors=True)

    def _detections(self, end, late, rows, closed):
        model = self.model
        rows = rows[rows[:, 4] * rows[:, 5] >= model.score_thresh]
        labels = rows[:, 6].astype(_np.int64)
        if model.labels is not None:
            mapped = model.labels[labels]
            rows, labels = rows[mapped >= 0], mapped[mapped >= 0]
        return {"boxes": rows[:, :4] * model.downsample, "labels": labels, "scores": rows[:, 5].copy(), "objectness": rows[:, 4].copy(),
                "t": int(end) - int(closed), "latency_ms": None if late < 0 else late / 1e6}

    def _pytorch(self):
        model, settings = self.model, self.model.input
        rec = _n.open(self.source, time_base=_time_base(self.source))
        geometry = tuple(getattr(model, "geometry", None) or rec.geometry)
        if hasattr(model, "_fits"):
            model._fits(settings.output(tuple(rec.geometry or geometry)))
        if hasattr(model, "reset"):
            model.reset()
        t0, first = None, None
        for w in settings.windows(rec.stream(layout="soa", coalesce=True), geometry, ends=self.ends, in_order=True):
            if t0 is None:
                t0, first = _time.perf_counter(), w.end
            due = (w.end - first) / 1e6 / self.speed
            wait = due - (_time.perf_counter() - t0)
            if wait > 0:
                _time.sleep(wait)
            det = _pytorch_step(model, w.tensor)
            det["t"] = w.end
            det["latency_ms"] = (_time.perf_counter() - t0 - due) * 1e3
            yield det
        if hasattr(model, "reset"):
            model.reset()


def _pytorch_step(model, tensor):
    if hasattr(model, "step"):
        return model.step(tensor)[0]
    import torch
    with torch.inference_mode():
        got = model([tensor.float().to(next(model.parameters()).device)])[0]
    return {k: v.detach().cpu().numpy() for k, v in got.items()}


def live(model, source, *, speed=1.0, labels=None, record=None, tensors=None, deadline_ms=50.0):
    return Live(model, source, speed=speed, labels=labels, record=record, tensors=tensors, deadline_ms=deadline_ms)
