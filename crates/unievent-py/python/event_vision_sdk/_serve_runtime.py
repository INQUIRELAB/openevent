import ctypes
import glob
import json
import os
import shutil
import subprocess
import threading
import time

import numpy as np

from . import _native
from .stream import EVENT_DTYPE, EventStreamHandle, EventWindow, source_kind as _source_kind, stream as _stream

__all__ = ["PowerTelemetry", "TensorRTBackend", "OnnxBackend", "CallableBackend", "ServeResult", "serve",
           "build_trt_library", "POLICIES"]

POLICIES = ("bit-deficit", "uniform", "full-batch", "event-count")
_HERE = os.path.dirname(os.path.abspath(__file__))
_GPU_DEVFREQ = ("/sys/devices/platform/bus@0/17000000.gpu/devfreq/17000000.gpu", "/sys/devices/gpu.0/devfreq/17000000.gpu")


def _read_int(path):
    try:
        with open(path) as f:
            return int(f.read().strip())
    except (OSError, ValueError):
        return None


def _gpu_devfreq():
    for d in _GPU_DEVFREQ + tuple(sorted(glob.glob("/sys/class/devfreq/*gpu*"))):
        if os.path.exists(os.path.join(d, "cur_freq")):
            return d
    return None


def _thermal_zone(names=("gpu-thermal", "GPU-therm")):
    for z in sorted(glob.glob("/sys/class/thermal/thermal_zone*")):
        try:
            with open(os.path.join(z, "type")) as f:
                if f.read().strip() in names:
                    return os.path.join(z, "temp")
        except OSError:
            pass
    return "/sys/class/thermal/thermal_zone0/temp" if os.path.exists("/sys/class/thermal/thermal_zone0/temp") else None


class PowerTelemetry:
    def __init__(self, period_s=0.05):
        self.period_s = float(period_s)
        self.rails = self._ina3221()
        self.source = "ina3221" if self.rails else "unavailable"
        self._nvml = None
        if not self.rails:
            try:
                import pynvml
                pynvml.nvmlInit()
                self._nvml = (pynvml, [pynvml.nvmlDeviceGetHandleByIndex(i) for i in range(pynvml.nvmlDeviceGetCount())])
                self.source = "nvml"
            except Exception:
                self._nvml = None
        self.gpu_dir = _gpu_devfreq()
        self.temp_path = _thermal_zone()
        self.samples = []
        self._stop = threading.Event()
        self._thread = None

    @staticmethod
    def _ina3221():
        rails = {}
        for d in sorted(glob.glob("/sys/bus/i2c/drivers/ina3221/*/hwmon/hwmon*")):
            for lab in sorted(glob.glob(os.path.join(d, "in*_label"))):
                n = os.path.basename(lab)[2:].split("_")[0]
                volt, cur = os.path.join(d, f"in{n}_input"), os.path.join(d, f"curr{n}_input")
                if os.path.exists(volt) and os.path.exists(cur):
                    with open(lab) as f:
                        rails[f.read().strip()] = (volt, cur)
        return rails

    def read(self):
        if self.rails:
            out = {}
            for name, (volt, cur) in self.rails.items():
                v, i = _read_int(volt), _read_int(cur)
                if v is not None and i is not None:
                    out[name] = v * i / 1e6
            return out
        if self._nvml is not None:
            nv, hs = self._nvml
            return {f"gpu{i}": nv.nvmlDeviceGetPowerUsage(h) / 1000.0 for i, h in enumerate(hs)}
        return {}

    def gpu_state(self):
        d = self.gpu_dir
        s = {k: _read_int(os.path.join(d, f"{k}_freq")) if d else None for k in ("cur", "min", "max")}
        t = _read_int(self.temp_path) if self.temp_path else None
        s["temp_c"] = t / 1000.0 if t is not None else None
        return s

    def sample(self):
        g = self.gpu_state()
        self.samples.append((time.monotonic_ns(), self.read(), g["cur"], g["temp_c"]))

    def _run(self):
        while not self._stop.is_set():
            self.sample()
            self._stop.wait(self.period_s)

    def start(self):
        if self._thread is None:
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, name="openevent-power", daemon=True)
            self._thread.start()
        return self

    def stop(self):
        if self._thread is not None:
            self._stop.set()
            self._thread.join(timeout=2.0)
            self._thread = None
            self.sample()
        return self.summary()

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()
        return False

    def summary(self):
        s = {"source": self.source, "samples": len(self.samples), "rails": {}}
        if len(self.samples) >= 2:
            t = np.array([x[0] for x in self.samples], np.float64) / 1e9
            s["duration_s"] = round(float(t[-1] - t[0]), 3)
            for name in self.samples[-1][1]:
                w = np.array([x[1].get(name, np.nan) for x in self.samples], np.float64)
                ok = np.isfinite(w)
                if ok.sum() >= 2:
                    e = float(np.sum(0.5 * (w[ok][1:] + w[ok][:-1]) * np.diff(t[ok])))
                    s["rails"][name] = {"mean_w": round(float(w[ok].mean()), 3), "max_w": round(float(w[ok].max()), 3), "energy_j": round(e, 3)}
        f = [x[2] for x in self.samples if x[2] is not None]
        c = [x[3] for x in self.samples if x[3] is not None]
        s["gpu_freq_hz"] = {"min": min(f), "max": max(f)} if f else None
        s["temp_c"] = {"min": min(c), "max": max(c)} if c else None
        return s


def _vox_of(w):
    v = w.rvt_voxels
    if v is None:
        raise ValueError("this backend reads RVT voxels; open the camera with rvt_voxels=True")
    return v


def build_trt_library(out_dir=None, *, nvcc=None, arch=None, force=False):
    src = os.path.join(_HERE, "_trt_serve.cu")
    out_dir = out_dir or os.path.join(os.path.expanduser("~"), ".cache", "openevent", "trt")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "liboe_trt_serve.so")
    if os.path.exists(out) and not force and os.path.getmtime(out) >= os.path.getmtime(src):
        return out
    nvcc = nvcc or shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
    tmp = out + f".{os.getpid()}.tmp"
    cmd = [nvcc, "-O3", "-std=c++17", "-shared", "-Xcompiler", "-fPIC"] + ([f"-arch={arch}"] if arch else []) + ["-o", tmp, src, "-lnvinfer", "-lcudart"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"nvcc failed ({r.returncode}): {r.stderr.strip()[-2000:]}")
    os.replace(tmp, out)
    return out


class TensorRTBackend:
    needs_rvt = True
    needs_events = False

    def __init__(self, engine, n_cameras, *, library=None, cap=1 << 21):
        lib = library or os.environ.get("OPENEVENT_TRT_LIBRARY") or build_trt_library()
        L = ctypes.CDLL(os.fspath(lib))
        L.oe_trt_open.restype = ctypes.c_void_p
        L.oe_trt_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int64, ctypes.c_char_p, ctypes.c_int]
        L.oe_trt_close.argtypes = [ctypes.c_void_p]
        L.oe_trt_run.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_void_p),
                                 ctypes.POINTER(ctypes.c_int64), ctypes.c_void_p, ctypes.POINTER(ctypes.c_double)]
        L.oe_trt_reset.argtypes = [ctypes.c_void_p, ctypes.c_int]
        for f in ("oe_trt_maxb", "oe_trt_pred_cols"):
            getattr(L, f).argtypes = [ctypes.c_void_p]
        for f in ("oe_trt_npred", "oe_trt_nx", "oe_trt_cap"):
            getattr(L, f).argtypes = [ctypes.c_void_p]
            getattr(L, f).restype = ctypes.c_int64
        L.oe_trt_dump_x.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
        err = ctypes.create_string_buffer(512)
        self.engine, self.library = os.fspath(engine), os.fspath(lib)
        self.h = L.oe_trt_open(self.engine.encode(), int(n_cameras), int(cap), err, 512)
        if not self.h:
            raise RuntimeError(f"{self.engine}: {err.value.decode(errors='replace')}")
        self.L = L
        self.n_cameras = int(n_cameras)
        self.max_batch = int(L.oe_trt_maxb(self.h))
        self.npred = int(L.oe_trt_npred(self.h))
        self.cols = int(L.oe_trt_pred_cols(self.h))
        self.cap = int(L.oe_trt_cap(self.h))
        self.out = np.zeros((self.max_batch, self.npred), np.float32)
        self.tms = (ctypes.c_double * 4)()
        self.truncated = 0

    def infer(self, cams, windows):
        q = len(cams)
        vox = []
        for w in windows:
            v = np.ascontiguousarray(_vox_of(w), np.uint32)
            if len(v) > self.cap:
                self.truncated += 1
                v = v[:self.cap]
            vox.append(v)
        c = (ctypes.c_int * q)(*[int(k) for k in cams])
        p = (ctypes.c_void_p * q)(*[v.ctypes.data for v in vox])
        n = (ctypes.c_int64 * q)(*[len(v) for v in vox])
        rc = self.L.oe_trt_run(self.h, q, c, p, n, self.out.ctypes.data, self.tms)
        if rc != 0:
            raise RuntimeError(f"TensorRT run failed with code {rc}")
        preds = self.out[:q].reshape(q, -1, self.cols)
        return list(preds), {"upload_ms": self.tms[0], "gpu_ms": self.tms[1], "d2h_ms": self.tms[2], "lib_ms": self.tms[3]}

    def dense_input(self, slot=0):
        x = np.zeros(int(self.L.oe_trt_nx(self.h)), np.float32)
        if self.L.oe_trt_dump_x(self.h, int(slot), x.ctypes.data) != 0:
            raise RuntimeError("cannot read the network input back")
        return x

    def reset(self, cam=None):
        for k in range(self.n_cameras) if cam is None else [cam]:
            if self.L.oe_trt_reset(self.h, int(k)) != 0:
                raise RuntimeError(f"cannot reset camera {k}")

    def close(self):
        if getattr(self, "h", None):
            self.L.oe_trt_close(self.h)
            self.h = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


class OnnxBackend:
    needs_events = False

    def __init__(self, model, n_cameras, *, providers=None, representation="auto"):
        import onnxruntime as ort
        self.session = ort.InferenceSession(os.fspath(model), providers=providers or ort.get_available_providers())
        ins = {i.name: i for i in self.session.get_inputs()}
        outs = [o.name for o in self.session.get_outputs()]
        self.x = "x" if "x" in ins else next(iter(ins))
        self.preds = "preds" if "preds" in outs else outs[0]
        self.states = [(n, n + "_out") for n in ins if n != self.x and n + "_out" in outs]
        shape = ins[self.x].shape
        self.x_shape = tuple(int(d) for d in shape[1:])
        size = int(np.prod(self.x_shape))
        if representation == "auto":
            representation = "rvt" if size == 20 * 384 * 640 else "tiles"
        if representation not in ("rvt", "tiles"):
            raise ValueError("representation must be 'rvt', 'tiles' or 'auto'")
        self.representation = representation
        self.needs_rvt = representation == "rvt"
        b = shape[0]
        self.max_batch = int(b) if isinstance(b, int) and b > 0 else int(n_cameras)
        self.n_cameras = int(n_cameras)
        self.state_shapes = {n: tuple(int(d) for d in ins[n].shape[1:]) for n, _ in self.states}
        self.reset()

    def reset(self, cam=None):
        if cam is None:
            self.state = [{n: np.zeros(s, np.float32) for n, s in self.state_shapes.items()} for _ in range(self.n_cameras)]
        else:
            self.state[cam] = {n: np.zeros(s, np.float32) for n, s in self.state_shapes.items()}

    def _input(self, windows):
        x = np.zeros((len(windows),) + self.x_shape, np.float32)
        for i, w in enumerate(windows):
            if self.representation == "rvt":
                v = _vox_of(w)
                x[i].reshape(-1)[(v & 0xFFFFFF).astype(np.int64)] = (v >> 24).astype(np.float32)
            else:
                x[i].reshape(-1)[:] = np.asarray(w.tiles, np.float32).reshape(-1)
        return x

    def infer(self, cams, windows):
        t0 = time.perf_counter_ns()
        feed = {self.x: self._input(windows)}
        for n, _ in self.states:
            feed[n] = np.stack([self.state[k][n] for k in cams])
        names = [self.preds] + [o for _, o in self.states]
        t1 = time.perf_counter_ns()
        res = self.session.run(names, feed)
        t2 = time.perf_counter_ns()
        for j, (n, _) in enumerate(self.states):
            for i, k in enumerate(cams):
                self.state[k][n] = res[1 + j][i]
        p = res[0]
        p = p.reshape(len(cams), -1, p.shape[-1])
        return list(p.astype(np.float32, copy=False)), {"upload_ms": (t1 - t0) / 1e6, "gpu_ms": (t2 - t1) / 1e6, "d2h_ms": 0.0, "lib_ms": (t2 - t0) / 1e6}

    def close(self):
        self.session = None


def _box_frame(be, wh):
    f = getattr(be, "box_wh", None)
    if f:
        return (float(f[0]), float(f[1]))
    if getattr(be, "outputs", "preds") == "boxes":
        w, h = wh or DEFAULT_WH
        return (float(w), float(h))
    return (640.0, 360.0)


def _box_rows(o):
    if hasattr(o, "boxes_xyxy") and hasattr(o, "scores"):
        b = np.asarray(o.boxes_xyxy, np.float32).reshape(-1, 4)
        s = np.asarray(o.scores, np.float32).reshape(-1)
        c = np.asarray(getattr(o, "class_ids", np.zeros(len(s))), np.float32).reshape(-1)
        return np.column_stack([b, np.ones_like(s), s, c]).astype(np.float32, copy=False)
    a = np.asarray(o, np.float32)
    if a.shape == (0,):
        return np.zeros((0, 7), np.float32)
    if a.ndim != 2 or a.shape[1] != 7:
        got = f"rows of {a.shape[1]} columns, shape {a.shape}" if a.ndim == 2 else f"a {a.ndim}-D array of shape {a.shape}"
        raise ValueError("outputs='boxes' takes an (N, 7) array of rows (x1, y1, x2, y2, objectness, class score, class id), "
                         f"an empty list or openevent.models Detections; got {got}")
    return a


class CallableBackend:
    def __init__(self, fn, *, rvt_voxels=False, max_batch=None, outputs="preds", reset=None, lut_ms=None, needs_events=True):
        if outputs not in ("preds", "boxes"):
            raise ValueError("outputs must be 'preds' or 'boxes'")
        self.fn, self.needs_rvt, self.outputs, self._reset, self.lut_ms = fn, bool(rvt_voxels), outputs, reset, lut_ms
        self.needs_events = bool(needs_events)
        self.max_batch = max_batch

    def infer(self, cams, windows):
        t0 = time.perf_counter_ns()
        out = list(self.fn(list(cams), list(windows)))
        dt = (time.perf_counter_ns() - t0) / 1e6
        if len(out) != len(cams):
            raise ValueError(f"the model returned {len(out)} results for {len(cams)} windows")
        rows = _box_rows if self.outputs == "boxes" else (lambda o: np.asarray(o, np.float32))
        return [rows(o) for o in out], {"upload_ms": 0.0, "gpu_ms": dt, "d2h_ms": 0.0, "lib_ms": dt}

    def reset(self, cam=None):
        if self._reset is not None:
            self._reset(cam)

    def close(self):
        pass


def _backend(model, n):
    if hasattr(model, "infer") and hasattr(model, "reset"):
        return model, False
    if callable(model):
        return CallableBackend(model), True
    p = os.fspath(model)
    if p.endswith((".engine", ".plan", ".trt")):
        return TensorRTBackend(p, n), True
    if p.endswith(".onnx"):
        return OnnxBackend(p, n), True
    raise ValueError(f"{p}: give a TensorRT engine (.engine), an ONNX model (.onnx), a callable or a backend")


def _dummy(w, h, rvt):
    return EventWindow(np.zeros(0, EVENT_DTYPE), w, h, 0, 0, 0, 0, 0.0, 0, np.zeros((8, 8), np.uint32),
                       np.zeros(0, np.uint32) if rvt else None, "lut")


def _boxes(be, pred, conf, nms):
    if getattr(be, "outputs", "preds") == "boxes":
        return np.asarray(pred, np.float32).reshape(-1, 7)
    return _native.yolox_nms(np.ascontiguousarray(pred, np.float32).reshape(-1, pred.shape[-1]), conf, nms)


DEFAULT_WH = (1280, 720)
_FILE_KINDS = ("raw", "h5", "aedat4", "dat", "file")


def _camera_wh(c):
    if isinstance(c, EventStreamHandle):
        return (int(c.width), int(c.height)) if c.width and c.height else None
    src = c.get("source") if isinstance(c, dict) else c
    try:
        src = src if isinstance(src, str) else os.fspath(src)
        if _source_kind(src) not in _FILE_KINDS:
            return None
        from . import open as _open
        rec = _open(src)
        g = rec.geometry
        close = getattr(rec, "close", None)
        if close is not None:
            close()
    except Exception:
        return None
    return (int(g[0]), int(g[1])) if g and g[0] and g[1] else None


def _lut_geometry(sensor_wh, q_max):
    if sensor_wh is None:
        return [DEFAULT_WH] * q_max
    if len(sensor_wh) == 2 and all(isinstance(v, (int, np.integer)) for v in sensor_wh):
        return [tuple(int(v) for v in sensor_wh)] * q_max
    whs = [tuple(int(v) for v in wh) if wh else DEFAULT_WH for wh in sensor_wh]
    return [whs[i % len(whs)] for i in range(max(q_max, len(whs)))] if whs else [DEFAULT_WH] * q_max


def _lut_batches(whs, q):
    first = list({wh: k for k, wh in reversed(list(enumerate(whs)))}.values())
    first.sort()
    groups = [first[i:i + q] for i in range(0, len(first), q)]
    batches = []
    for g in groups:
        b = g + [k for k in range(len(whs)) if k not in g][:q - len(g)]
        batches.append(sorted(b))
    worst = sorted(sorted(range(len(whs)), key=lambda k: -whs[k][0] * whs[k][1])[:q])
    if worst not in batches:
        batches.append(worst)
    return batches


def measure_lut(be, q_max, *, reps=20, warm=5, conf=0.05, nms=0.45, sensor_wh=None):
    """Time one served batch of each size ``q`` in ``1..q_max`` on empty windows.

    ``sensor_wh`` is one ``(width, height)`` or one per camera; with several, every distinct camera geometry is warmed up
    and timed for each ``q`` (in as many batches as needed, plus the batch of the ``q`` largest sensors) and the slowest
    batch is kept, so the table never relies on the cameras that happen to come first.
    """
    if getattr(be, "lut_ms", None):
        return {int(q): float(v) for q, v in be.lut_ms.items()}
    whs = _lut_geometry(sensor_wh, q_max)
    lut = {}
    for q in range(1, q_max + 1):
        worst = 0.0
        for cams in _lut_batches(whs, q):
            wins = [_dummy(*whs[k], be.needs_rvt) for k in cams]
            ts = []
            for r in range(warm + reps):
                t0 = time.perf_counter_ns()
                preds, _ = be.infer(list(cams), wins)
                [_boxes(be, p, conf, nms) for p in preds]
                if r >= warm:
                    ts.append((time.perf_counter_ns() - t0) / 1e6)
            worst = max(worst, float(np.median(ts)))
        lut[q] = round(worst, 3)
    be.reset()
    return lut


def auto_q_cap(lut, n_cameras, policy, deadline_ms):
    if policy == "full-batch":
        return min(n_cameras, max(lut))
    fit = [q for q in sorted(lut) if q <= n_cameras and lut[q] <= 0.5 * deadline_ms]
    return fit[-1] if fit else 1


class ServeResult:
    def __init__(self, summary, served, boxes, batches):
        self.summary, self.served, self.boxes, self.batches = summary, served, boxes, batches

    def __getitem__(self, k):
        return self.summary[k]

    def __repr__(self):
        s = self.summary
        return (f"ServeResult({s['policy']}, {s['n_cameras']} cameras, served {s['served']} of {s['windows_closed']} windows, "
                f"on time {s['ontime_frac_of_closed']:.3f}, p50 {s['lat_p50_ms']} ms, scheduler p50 {s['select_us_p50']} us)")

    def to_json(self, path=None, *, batches=True):
        d = {"summary": self.summary, "served": self.served}
        if batches:
            d["batches"] = self.batches
        if path is None:
            return json.dumps(d)
        with open(path, "w") as f:
            json.dump(d, f)
        return path


SERVED_FIELDS = ("camera", "window", "t_start_us", "t_end_us", "n_events", "close_ns", "decide_ns", "finish_ns", "batch", "n_boxes", "prev_window")


def _pct(a, p):
    return round(float(np.percentile(a, p)), 3) if len(a) else None


def serve(model, cameras, policy="bit-deficit", deadline_ms=50.0, q_cap=None, window_ms=50.0, pace=1.0, duration_s=None,
          max_windows=None, telemetry=True, on_batch=None, conf_thresh=0.05, nms_thresh=0.45):
    """Serve one detector over several event cameras under a per-window deadline.

    ``cameras`` holds sources :func:`openevent.stream` accepts (live ring, ROS 2 topic or bag, event file), dicts
    ``{"source": ..., **stream_options}`` or open handles. The model is calibrated before any camera is opened, and
    live handles passed in open are moved to their newest event, so no event backs up during warm-up. Each camera is
    read by its own thread; the scheduler only sees windows that have closed. Returns a :class:`ServeResult` whose
    ``summary`` holds the on-time fraction, latency percentiles, scheduler overhead and power. Bit-Deficit maps boxes
    onto each camera's 8x8 tile grid in the frame they are reported in: the camera's sensor size for ``outputs='boxes'``
    models, the 640x360 RVT input frame for raw YOLOX predictions, or ``backend.box_wh`` when the backend sets it.
    """
    if isinstance(cameras, (str, os.PathLike, EventStreamHandle, dict)):
        cameras = [cameras]
    cameras = list(cameras)
    K = len(cameras)
    if K == 0:
        raise ValueError("serve needs at least one camera")
    policy = str(policy).replace("_", "-")
    if policy not in POLICIES:
        raise ValueError(f"unknown policy {policy!r}; use one of {POLICIES}")
    be, owned = _backend(model, K)
    handles = []
    power = None
    try:
        q_max = min(K, int(be.max_batch or K))
        whs = [_camera_wh(c) for c in cameras]
        lut = measure_lut(be, q_max, conf=conf_thresh, nms=nms_thresh, sensor_wh=whs)
        q_req = q_cap
        q_cap = auto_q_cap(lut, K, policy, deadline_ms) if q_cap is None else min(int(q_cap), q_max)
        sched = _native.ServeScheduler(K, policy, float(deadline_ms))
        for k, wh in enumerate(whs):
            sched.set_frame(k, *_box_frame(be, wh))
        be.reset()
        keep = bool(getattr(be, "needs_events", True))
        for c in cameras:
            if isinstance(c, EventStreamHandle):
                c.drain_to_latest()
                handles.append(c)
                continue
            opts = dict(window_ms=window_ms, pace=pace, grid=8, rvt_voxels=be.needs_rvt, max_windows=max_windows, keep_events=keep)
            if isinstance(c, dict):
                c = dict(c)
                src = c.pop("source")
                opts.update(c)
            else:
                src = c
            handles.append(_stream(src, **opts))
        period_ms = np.array([h.window_us / 1000.0 / (float(pace) if pace and h.source_kind not in ("shm", "ros2_topic") else 1.0)
                              for h in handles], np.float64)
        if telemetry:
            power = PowerTelemetry().start()
        gpu0 = power.gpu_state() if power else None
        return _run(be, handles, sched, policy, float(deadline_ms), q_cap, q_req, lut, period_ms, duration_s, on_batch,
                    conf_thresh, nms_thresh, power, gpu0)
    finally:
        for h in handles:
            h.close()
        if power is not None:
            power.stop()
        if owned:
            be.close()


def _run(be, handles, sched, policy, deadline_ms, q_cap, q_req, lut, period_ms, duration_s, on_batch, conf, nms, power, gpu0):
    K = len(handles)
    cv = threading.Condition()
    slot = [None] * K
    done = [False] * K
    errors = [None] * K
    arrivals, superseded, expired, partial, unserved = [0] * K, [0] * K, [0] * K, [0] * K, [0] * K
    handoff = [[] for _ in range(K)]
    first_end = [None] * K
    stop = threading.Event()

    def ingest(k):
        try:
            for w in handles[k]:
                if stop.is_set():
                    break
                if w.partial:
                    with cv:
                        partial[k] += 1
                    continue
                with cv:
                    if first_end[k] is None:
                        first_end[k] = w.t_end_us
                    if slot[k] is not None:
                        superseded[k] += 1
                    slot[k] = (w, (w.t_end_us - first_end[k]) // handles[k].window_us)
                    arrivals[k] += 1
                    handoff[k].append(w.handoff_us)
                    cv.notify()
        except Exception as e:
            errors[k] = repr(e)
        finally:
            with cv:
                done[k] = True
                cv.notify()

    threads = [threading.Thread(target=ingest, args=(k,), name=f"openevent-cam{k}", daemon=True) for k in range(K)]
    t_start = time.monotonic_ns()
    for t in threads:
        t.start()
    try:
        return _loop(be, handles, sched, policy, deadline_ms, q_cap, q_req, lut, period_ms, duration_s, on_batch, conf, nms, power,
                     gpu0, cv, slot, done, errors, arrivals, superseded, expired, partial, unserved, handoff, t_start, threads, stop)
    finally:
        stop.set()
        for h in handles:
            h.close()
        for t in threads:
            t.join(timeout=5.0)


def _loop(be, handles, sched, policy, deadline_ms, q_cap, q_req, lut, period_ms, duration_s, on_batch, conf, nms, power, gpu0,
          cv, slot, done, errors, arrivals, superseded, expired, partial, unserved, handoff, t_start, threads, stop):
    K = len(handles)
    end_ns = t_start + int(duration_s * 1e9) if duration_s else None
    dl_ns = int(deadline_ms * 1e6)
    served, boxes_out, batches = [], [], []
    last_w = [-1] * K
    select_us, sched_us = [], []
    causal_bad = order_bad = rewinds = 0
    last_now = t_start
    tiles_buf = np.zeros((K, 64), np.float32)
    while True:
        with cv:
            while True:
                now = time.monotonic_ns()
                if now < last_now:
                    rewinds += 1
                last_now = now
                for k in range(K):
                    s = slot[k]
                    if s is not None and now - s[0].close_mono_ns > dl_ns:
                        expired[k] += 1
                        slot[k] = None
                ready = [k for k in range(K) if slot[k] is not None]
                if ready or all(done) or (end_ns and now >= end_ns):
                    break
                cv.wait(0.002 if end_ns is None else max(0.0, min(0.002, (end_ns - now) / 1e9)))
            take = [(k, slot[k]) for k in ready]
        if end_ns and now >= end_ns:
            break
        if not take:
            break
        t_s0 = time.perf_counter_ns()
        n = len(take)
        cams = np.fromiter((k for k, _ in take), np.int64, n)
        widx = np.fromiter((s[1] for _, s in take), np.int64, n)
        age = np.fromiter(((now - s[0].close_mono_ns) / 1e6 for _, s in take), np.float64, n)
        tl = tiles_buf[:n]
        for i, (_, s) in enumerate(take):
            tl[i] = s[0].tiles.reshape(-1)
        q_eff = min(n, q_cap)
        t_b = lut.get(q_eff, lut[max(lut)])
        t_sel = time.perf_counter_ns()
        pick = sched.select(cams, widx, age, period_ms[cams], tl, t_b, q_eff)
        t_s1 = time.perf_counter_ns()
        select_us.append((t_s1 - t_sel) / 1e3)
        sched_us.append((t_s1 - t_s0) / 1e3)
        chosen = [take[i] for i in pick]
        with cv:
            chosen = [(k, s) for k, s in chosen if slot[k] is s]
            for k, _ in chosen:
                slot[k] = None
        if not chosen:
            continue
        t_dec = time.monotonic_ns()
        ck = [k for k, _ in chosen]
        cw = [s[0] for _, s in chosen]
        preds, tm = be.infer(ck, cw)
        tp0 = time.perf_counter_ns()
        dets = [_boxes(be, p, conf, nms) for p in preds]
        post_ms = (time.perf_counter_ns() - tp0) / 1e6
        fin = time.monotonic_ns()
        bi = len(batches)
        for (k, (w, wi)), d in zip(chosen, dets):
            if w.close_mono_ns > t_dec:
                causal_bad += 1
            if wi <= last_w[k]:
                order_bad += 1
            sched.commit(k, wi, d)
            served.append((k, wi, w.t_start_us, w.t_end_us, w.n_events, w.close_mono_ns, t_dec, fin, bi, len(d), last_w[k]))
            last_w[k] = wi
            boxes_out.append(d)
        batches.append({"decide_ms": round((t_dec - t_start) / 1e6, 4), "finish_ms": round((fin - t_start) / 1e6, 4), "q": len(chosen),
                        "n_ready": n, "select_us": round(select_us[-1], 2), "sched_us": round(sched_us[-1], 2), "post_ms": round(post_ms, 3),
                        **{a: round(float(b), 4) for a, b in tm.items()}})
        if on_batch is not None:
            on_batch({"batch": bi, "cameras": ck, "windows": cw, "boxes": dets, **batches[-1]})
    stop.set()
    for h in handles:
        h.close()
    for t in threads:
        t.join(timeout=5.0)
    with cv:
        for k in range(K):
            if slot[k] is not None:
                slot[k] = None
                unserved[k] += 1
    joined = all(not t.is_alive() for t in threads)
    return ServeResult(_summary(handles, policy, deadline_ms, q_cap, q_req, lut, period_ms, served, batches, select_us, sched_us,
                                arrivals, superseded, expired, partial, unserved, errors, causal_bad, order_bad, rewinds, t_start, be, power, gpu0,
                                handoff, joined),
                       served, boxes_out, batches)


def _summary(handles, policy, deadline_ms, q_cap, q_req, lut, period_ms, served, batches, select_us, sched_us, arrivals, superseded,
             expired, partial, unserved, errors, causal_bad, order_bad, rewinds, t_start, be, power, gpu0, handoff, joined):
    K = len(handles)
    srv = np.array(served, np.float64).reshape(-1, len(SERVED_FIELDS))
    lat = (srv[:, 7] - srv[:, 5]) / 1e6 if len(srv) else np.zeros(0)
    closed = int(sum(arrivals))
    ontime = int((lat <= deadline_ms).sum())
    fin = np.array([b["finish_ms"] for b in batches])
    qs = sorted({b["q"] for b in batches})
    per_cam = []
    for k, h in enumerate(handles):
        st = h.stats()
        m = srv[:, 0] == k if len(srv) else np.zeros(0, bool)
        per_cam.append({"source_kind": h.source_kind, "windows_closed": arrivals[k], "served": int(m.sum()),
                        "ontime": int((lat[m] <= deadline_ms).sum()) if len(srv) else 0, "superseded": superseded[k],
                        "expired": expired[k], "unserved_at_shutdown": unserved[k], "partial_skipped": partial[k], "dropped_events": int(st.get("dropped_events", 0)),
                        "events_total": int(st.get("events_total", 0)), "period_ms": float(period_ms[k]), "error": errors[k],
                        "keep_events": st.get("keep_events"), "drained_events": int(st.get("drained_events", 0)),
                        "handoff_us_p50": _pct(handoff[k], 50), "handoff_us_p99": _pct(handoff[k], 99),
                        "source": st.get("source")})
    hall = [v for h in handoff for v in h]
    for c in per_cam:
        c["conserved"] = c["served"] + c["superseded"] + c["expired"] + c["unserved_at_shutdown"] == c["windows_closed"]
    s = {"policy": policy, "n_cameras": K, "deadline_ms": deadline_ms, "q_cap": q_cap, "q_cap_requested": q_req,
         "q_cap_rule": "requested" if q_req is not None else ("all cameras" if policy == "full-batch" else "largest q with lut[q] <= deadline/2"),
         "lut_ms": {int(a): b for a, b in lut.items()}, "wall_s": round((time.monotonic_ns() - t_start) / 1e9, 3),
         "windows_closed": closed, "served": int(len(srv)), "superseded": int(sum(superseded)), "expired": int(sum(expired)),
         "unserved_at_shutdown": int(sum(unserved)), "window_conservation": all(c["conserved"] for c in per_cam),
         "batches": len(batches), "ontime": ontime,
         "ontime_frac_of_closed": round(ontime / closed, 5) if closed else 0.0,
         "ontime_frac_of_served": round(ontime / len(srv), 5) if len(srv) else 0.0,
         "lat_p50_ms": _pct(lat, 50), "lat_p95_ms": _pct(lat, 95), "lat_p99_ms": _pct(lat, 99),
         "lat_max_ms": round(float(lat.max()), 3) if len(lat) else None,
         "select_us_p50": _pct(select_us, 50), "select_us_p99": _pct(select_us, 99),
         "sched_us_p50": _pct(sched_us, 50), "sched_us_p99": _pct(sched_us, 99),
         "post_ms_p50": _pct([b["post_ms"] for b in batches], 50),
         "gpu_ms_p50_by_q": {q: _pct([b["gpu_ms"] for b in batches if b["q"] == q], 50) for q in qs},
         "batch_service_ms_p50_by_q": {q: _pct([b["finish_ms"] - b["decide_ms"] for b in batches if b["q"] == q], 50) for q in qs},
         "q_hist": {q: sum(1 for b in batches if b["q"] == q) for q in qs},
         "camera_inferences": [int(v) for v in np.bincount(srv[:, 0].astype(np.int64), minlength=K)] if len(srv) else [0] * K,
         "causal_violations": causal_bad, "window_order_violations": order_bad, "clock_rewinds": rewinds,
         "finish_strictly_increasing": bool(np.all(np.diff(fin) > 0)) if len(fin) > 1 else True,
         "dropped_events": sum(c["dropped_events"] for c in per_cam), "voxels_truncated": int(getattr(be, "truncated", 0)),
         "handoff_us_p50": _pct(hall, 50), "handoff_us_p95": _pct(hall, 95), "handoff_us_p99": _pct(hall, 99),
         "keep_events": bool(getattr(be, "needs_events", True)), "threads_joined": joined, "cameras": per_cam}
    if power is not None:
        s["telemetry"] = power.stop()
        s["gpu_before"] = gpu0
        s["gpu_after"] = power.gpu_state()
    return s
