import contextlib
import hashlib
import io
import math
import os
import threading
import time
from dataclasses import dataclass

import numpy as np

from . import _isolate

_RELEASED = {(304, 240): "gen1", (1280, 720): "gen4"}
_INT_KINDS = "iu"
_TRAIN_DT = (10_000, 200_000)


@dataclass(frozen=True)
class Detections:
    boxes_xyxy: np.ndarray
    scores: np.ndarray
    class_ids: np.ndarray
    class_names: tuple
    t_end_us: int
    dt_us: int
    window_us: int
    latency_ms: float
    state_norm: object = None

    def __len__(self):
        return int(self.scores.shape[0])


@dataclass(frozen=True)
class SpectralReport:
    n_modes: int
    n_rhp: int
    n_nonfinite: int
    training_rho_max: object
    rho_zoh: float
    rho_discrete_nominal: float
    rho_discrete_step: object
    discretizer: str
    streaming: str
    last_dt_us: object = None


def empty_detections(classes, end, dt, window, latency=0.0, state_norm=None):
    return Detections(np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, np.int32), tuple(classes), int(end), int(dt),
                      int(window), float(latency), state_norm)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for part in iter(lambda: f.read(1 << 24), b""):
            h.update(part)
    return h.hexdigest()


def _whole(v, name):
    if isinstance(v, bool) or not isinstance(v, (int, np.integer)):
        if isinstance(v, (float, np.floating)) and float(v).is_integer():
            v = int(v)
        else:
            raise ValueError(f"{name} must be an integer number of microseconds, not {v!r}")
    v = int(v)
    if v <= 0:
        raise ValueError(f"{name} must be positive, not {v}")
    return v


def _is_torch(v):
    return type(v).__module__.split(".")[0] == "torch"


def _host(v, name, copy):
    if isinstance(v, np.ndarray):
        return v
    if type(v).__name__ == "PyCapsule":
        raise TypeError(f"{name}: a raw DLPack capsule has no owner or device; pass the producing array or tensor")
    if _is_torch(v):
        if v.device.type != "cpu":
            if not copy:
                raise ValueError(f"{name} lives on {v.device}; pass copy=True to move it to the host")
            v = v.detach().cpu()
        return v.detach().numpy()
    if hasattr(v, "__dlpack__"):
        dev = v.__dlpack_device__() if hasattr(v, "__dlpack_device__") else (1, 0)
        if int(dev[0]) not in (1, 3):
            if not copy:
                raise ValueError(f"{name} lives on DLPack device {tuple(dev)}; pass copy=True to move it to the host")
            import torch
            return torch.from_dlpack(v).cpu().numpy()
        return np.from_dlpack(v)
    if isinstance(v, (list, tuple)):
        return np.asarray(v)
    raise TypeError(f"{name}: cannot read a {type(v).__name__}")


def _devices(cols):
    found = set()
    for c in cols:
        if _is_torch(c):
            found.add(str(c.device))
        elif hasattr(c, "__dlpack_device__") and not isinstance(c, np.ndarray):
            found.add(str(tuple(int(v) for v in c.__dlpack_device__())))
        else:
            found.add("cpu")
    found = {"cpu" if d in ("(1, 0)", "(3, 0)") else d for d in found}
    if len(found) > 1:
        raise ValueError(f"event columns live on mixed devices {sorted(found)}")


def _columns(events, copy):
    from event_vision_sdk import Events
    from event_vision_sdk._native import DLPackEvents
    if isinstance(events, Events):
        unit = getattr(events, "time_unit", "us")
        if unit != "us":
            raise ValueError(f"Events carry time_unit={unit!r}; the model clock takes microseconds")
        return (events.x, events.y, events.p, events.t), getattr(events, "geometry", None)
    if isinstance(events, DLPackEvents):
        cols = tuple(events[k] for k in ("x", "y", "p", "t"))
        return tuple(_host(c, k, copy) for c, k in zip(cols, "xypt")), None
    if hasattr(events, "t_end_us") and hasattr(events, "events") and hasattr(events, "width"):
        events, geometry = events.events, (events.width, events.height)
        if events is None:
            raise ValueError("this stream window holds no events; open the stream with keep_events=True")
        (x, y, p, t), _ = _columns(events, copy)
        return (x, y, p, t), (geometry if all(geometry) else None)
    if isinstance(events, np.ndarray) and events.dtype.names and set("xypt") <= set(events.dtype.names):
        events = {k: events[k] for k in "xypt"}
    if isinstance(events, dict):
        missing = [k for k in "xypt" if k not in events]
        if missing:
            raise ValueError(f"event dict misses columns {missing}; it takes x, y, p and t")
        cols = tuple(events[k] for k in "xypt")
        _devices(cols)
        return tuple(_host(c, k, copy) for c, k in zip(cols, "xypt")), None
    if type(events).__name__ == "PyCapsule":
        raise TypeError("a raw DLPack capsule has no owner or device; pass the producing array or tensor")
    if isinstance(events, np.ndarray) or _is_torch(events) or hasattr(events, "__dlpack__"):
        a = _host(events, "events", copy)
        if a.ndim != 2 or a.shape[1] != 4:
            raise ValueError(f"an event array must be [N, 4] ordered x, y, p, t, not shape {tuple(a.shape)}")
        if a.dtype != np.int64:
            raise ValueError(f"an event array must be int64 [N, 4] ordered x, y, p, t, not {a.dtype}")
        return (a[:, 0], a[:, 1], a[:, 2], a[:, 3]), None
    raise TypeError(f"step takes Events, DLPackEvents, a dict of x, y, p, t columns or an int64 [N, 4] array, not {type(events).__name__}")


def normalize(events, sensor_wh, copy=False):
    (x, y, p, t), geometry = _columns(events, copy)
    w, h = sensor_wh
    if geometry is not None and tuple(int(v) for v in geometry) != (w, h):
        raise ValueError(f"events come from a {geometry[0]}x{geometry[1]} sensor; this model takes {w}x{h}")
    out = []
    for name, c in zip("xypt", (x, y, p, t)):
        c = np.asarray(c)
        if c.ndim != 1:
            raise ValueError(f"column {name} must be one-dimensional, not shape {c.shape}")
        if c.dtype == np.bool_ and name == "p":
            c = c.astype(np.int64)
        if c.dtype.kind not in _INT_KINDS:
            raise ValueError(f"column {name} must hold integers, not {c.dtype}")
        if c.dtype == np.uint64 and len(c) and int(c.max()) > np.iinfo(np.int64).max:
            raise ValueError(f"column {name} holds values past int64")
        out.append(c)
    n = len(out[3])
    if any(len(c) != n for c in out):
        raise ValueError(f"event columns differ in length: {[len(c) for c in out]}")
    x, y, p, t = (c.astype(np.int64, copy=False) for c in out)
    if n:
        if int(x.min()) < 0 or int(x.max()) >= w or int(y.min()) < 0 or int(y.max()) >= h:
            raise ValueError(f"events fall outside the {w}x{h} sensor")
        vals = np.unique(p)
        if set(vals.tolist()) <= {0, 1}:
            pass
        elif set(vals.tolist()) <= {-1, 1}:
            p = (p > 0).astype(np.int64)
        else:
            raise ValueError(f"polarity must be binary (0/1 or -1/1), found {vals[:8].tolist()}")
    return x, y, p, t


def _state_norm(states):
    best = None
    stack = [states]
    while stack:
        s = stack.pop()
        if s is None:
            continue
        if isinstance(s, (list, tuple)):
            stack.extend(s)
        elif isinstance(s, dict):
            stack.extend(s.values())
        elif hasattr(s, "abs") and hasattr(s, "numel"):
            if s.numel():
                v = float(s.detach().abs().max())
                best = v if best is None else max(best, v)
    return best


class _Backend:
    states = None

    def reset(self):
        self.states = None

    def norm(self):
        return _state_norm(self.states)


def _autocast(device, precision):
    import torch
    if device.type != "cuda" or precision != "float16":
        return contextlib.nullcontext()
    return torch.autocast("cuda", dtype=torch.float16)


def _load_state(path, base, sha):
    import torch
    with open(path, "rb") as f:
        data = f.read()
    got = hashlib.sha256(data).hexdigest()
    if got != sha:
        raise ValueError(f"{path}: sha256 {got} does not match its pin {sha}; refusing to deserialize")
    buf = io.BytesIO(data)
    try:
        return torch.load(buf, map_location="cpu", weights_only=True)
    except Exception:
        buf.seek(0)
        return torch.load(buf, map_location="cpu", weights_only=False, pickle_module=base.unpickler())


def verify_before_load(path, sha):
    got = sha256_file(path)
    if got != sha:
        raise ValueError(f"{path}: sha256 {got} does not match its pin {sha}; refusing to deserialize")


class _RVTCode:
    def __init__(self, base, cfg):
        self.cfg = cfg
        self.detector = base.import_module("models.detection.yolox_extension.models.detector").YoloXDetector
        self.postprocess = base.import_module("models.detection.yolox.utils.boxes").postprocess
        self.padder = base.import_module("utils.padding").InputPadderFromShape


def _rvt_code(base, root, card, n_classes):
    from omegaconf import open_dict
    name = _RELEASED[tuple(card.sensor_wh)]
    with base.lock:
        cfg = _isolate.hydra_compose(base, os.path.join(root, "config"), "val",
                                     [f"dataset={name}", f"+experiment/{name}={card.variant}.yaml", "dataset.path=.", "checkpoint=."] + list(card.overrides))
        with contextlib.redirect_stdout(io.StringIO()):
            base.import_module("config.modifier").dynamically_modify_train_config(cfg)
        with open_dict(cfg):
            cfg.model.head.num_classes = n_classes
        return _RVTCode(base, cfg)


def _s5_forward(self, signal, prev_state, step_scale=1.0):
    import torch
    p = self._lr.shape[0]
    xr, xi = prev_state[:, :p], prev_state[:, p:]
    ys = []
    for t in range(signal.shape[1]):
        u = signal[:, t, :]
        xr, xi = self._lr * xr - self._li * xi + u @ self._br.T, self._li * xr + self._lr * xi + u @ self._bi.T
        ys.append(xr @ self._cr.T - xi @ self._ci.T + self.seq.D * u)
    return torch.stack(ys, dim=1), torch.cat((xr, xi), dim=1)


def _s5_initial(self, batch_size=None):
    import torch
    return torch.zeros((batch_size, 2 * self._lr.shape[0]), device=self._lr.device)


def _s5_stateful(inner):
    import types
    import torch
    for m in inner.modules():
        if type(m).__name__ != "S5":
            continue
        ssm = m.seq
        if ssm.liquid or ssm.bidir or ssm.degree != 1:
            raise ValueError("only a plain S5 layer can be stepped one window at a time")
        with torch.no_grad():
            b_tilde, c_tilde = ssm.get_BC_tilde()
            lam, b_bar = ssm.discretize(ssm.Lambda, b_tilde, torch.exp(ssm.log_step))
            lam, b_bar = torch.view_as_complex(lam), torch.view_as_complex(b_bar)
            c = torch.complex(c_tilde[..., 0], c_tilde[..., 1])
        for k, v in zip(("lr", "li", "br", "bi", "cr", "ci"), (lam.real, lam.imag, b_bar.real, b_bar.imag, c.real, c.imag)):
            m.register_buffer("_" + k, v.detach().float().contiguous(), persistent=False)
        m.forward = types.MethodType(_s5_forward, m)
        m.initial_state = types.MethodType(_s5_initial, m)


def s5_layers(model):
    return [m for m in model.modules() if type(m).__name__ == "S5"]


def spectral(model, streaming, training_rho_max=None, step_scale=1.0, last_dt_us=None):
    import torch
    from . import _anytime_v3 as v3
    noms, zohs, rhp_count, nonfin_count, total_modes, kinds = [], [], 0, 0, 0, set()
    for m in s5_layers(model):
        with torch.no_grad():
            if getattr(m, "_oe_radial_capped", False) and hasattr(m, "_lr") and hasattr(m, "_li"):
                a = torch.complex(m._lr.detach().double(), m._li.detach().double()).cpu().numpy().reshape(-1)
                fin = np.isfinite(a.real) & np.isfinite(a.imag)
                mag = np.abs(a[fin])
                total_modes += int(a.size)
                nonfin_count += int((~fin).sum())
                rhp_count += int((mag >= 1.0).sum())
                noms.append(mag)
                zohs.append(mag)
                kinds.add("radial_cap")
                continue
            ssm = m.seq
            if hasattr(ssm, "oe_lam_logneg"):
                lam = v3.lambda_complex(ssm).to(torch.complex128)
            else:
                lam = torch.view_as_complex(ssm.Lambda.detach().double().contiguous())
            dt = torch.exp(ssm.log_step.detach().double()).reshape(-1)
            if dt.numel() == 1:
                dt = dt.expand(lam.shape[0])
            lam_np = lam.detach().cpu().numpy().astype(np.complex128).reshape(-1)
            dt_np = dt.detach().cpu().numpy().astype(np.float64).reshape(-1)
            fin = np.isfinite(lam_np.real) & np.isfinite(lam_np.imag) & np.isfinite(dt_np)
            z = dt_np[fin] * lam_np[fin]
            zoh_m = np.abs(np.exp(z))
            is_z = v3.is_zoh(ssm)
            nom_m = zoh_m if is_z else np.abs((1 + z / 2) / (1 - z / 2))
            total_modes += int(lam_np.size)
            nonfin_count += int((~fin).sum())
            rhp_count += int((lam_np.real[fin] > 0).sum())
            noms.append(nom_m)
            zohs.append(zoh_m)
            kinds.add("zoh" if is_z else "bilinear")
    if total_modes == 0:
        raise ValueError("this model has no S5 layer")
    nominal = np.concatenate(noms) if noms else np.empty(0, dtype=np.float64)
    zoh = np.concatenate(zohs) if zohs else np.empty(0, dtype=np.float64)
    step = None if step_scale is None else nominal ** float(step_scale)
    return SpectralReport(n_modes=total_modes, n_rhp=rhp_count, n_nonfinite=nonfin_count,
                          training_rho_max=training_rho_max, rho_zoh=float(zoh.max()) if zoh.size else float("nan"),
                          rho_discrete_nominal=float(nominal.max()) if nominal.size else float("nan"),
                          rho_discrete_step=None if step is None else float(step.max()) if step.size else float("nan"),
                          discretizer="+".join(sorted(kinds)), streaming=streaming, last_dt_us=last_dt_us)


class RVTBackend(_Backend):
    def __init__(self, card, root, device, streaming):
        import torch
        code_root = os.path.join(root, card.code_id)
        base = _isolate.codebase(card.code_id, [code_root])
        self.card, self.device, self.streaming = card, device, streaming
        weights = os.path.join(root, card.bundle, card.weights_file)
        verify_before_load(weights, card.weights_sha256)
        code = _rvt_code(base, code_root, card, len(card.classes))
        cfg = code.cfg
        state = _load_state(weights, base, card.weights_sha256)
        state = {k[4:] if k.startswith("mdl.") else k: v for k, v in state.get("state_dict", state).items()}
        with base.lock:
            model = code.detector(cfg.model)
        model.load_state_dict(state, strict=True)
        if card.layout == "sequence_first":
            _s5_stateful(model)
        self.model = model.to(device).eval()
        self.downsample = 2 if cfg.dataset.downsample_by_factor_2 else 1
        self.nms = float(cfg.model.postprocess.nms_threshold)
        self.post = code.postprocess
        self.padder = code.padder(desired_hw=tuple(cfg.model.backbone.in_res_hw))
        self.chunk = card.chunk if (card.layout == "sequence_first" and streaming == "published") else None
        self.count = 0
        self.preset = card.input["preset"]

    def reset(self):
        self.states = None
        self.count = 0

    def tensor(self, x, y, p, t, end, window):
        from event_vision_sdk import _native as n
        w, h = self.card.sensor_wh
        native_end = end - 1 if self.preset == "rvt_2024" else end
        hist = n.StackedHistogram(self.preset, geometry=(w, h), dt_us=window, ends=np.array([native_end], np.int64), bins=10, cutoff=10)
        parts = [hist.push((x.astype(np.uint16), y.astype(np.uint16), p.astype(np.uint8), t))] if len(t) else []
        parts.append(hist.finish())
        out = np.concatenate([a for a in parts if len(a)])
        return out[0]

    def _backbone(self, x):
        if self.card.layout == "sequence_first":
            prev = self.states
            if prev is None:
                self.count = 0
            if self.chunk and self.count % self.chunk == 0:
                prev = None
            self.count += 1
            feats, states = self.model.forward_backbone(x=x[None], previous_states=prev, train_step=False)
            return {k: v[0] for k, v in feats.items()}, states
        out = self.model.forward_backbone(x=x, previous_states=self.states)
        return out[0], out[1]

    def detect(self, window):
        import torch
        x = torch.as_tensor(np.ascontiguousarray(window)).to(self.device)[None]
        if self.downsample == 2:
            x = x[..., 1::2, 1::2]
        with torch.inference_mode(), _autocast(self.device, self.card.precision):
            feats, self.states = self._backbone(self.padder.pad_tensor_ev_repr(x.float()))
            pred = self.model.forward_detect(backbone_features=feats)
            pred = pred[0] if isinstance(pred, tuple) else pred
            det = self.post(prediction=pred, num_classes=len(self.card.classes), conf_thre=self.card.confidence, nms_thre=self.nms)[0]
        if det is None:
            return np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, np.int32)
        det = det.float().cpu().numpy()
        return (det[:, :4] * self.downsample).astype(np.float32), (det[:, 4] * det[:, 5]).astype(np.float32), det[:, 6].astype(np.int32)

    def step(self, x, y, p, t, end, dt, window):
        if getattr(self, "_oe_allow_offgrid", False):
            from ._radial_and_rolling import _cap_stepped_s5_for_dt
            _cap_stepped_s5_for_dt(self, dt)
        return self.detect(self.tensor(x, y, p, t, end, window))

    def spectral_report(self):
        return spectral(self.model, self.streaming)


class AnytimeBackend(RVTBackend):
    def __init__(self, card, root, device, streaming, base_card):
        import torch
        from . import _anytime_v3 as v3
        self.v3 = v3
        code_root = os.path.join(root, base_card.code_id)
        base = _isolate.codebase(base_card.code_id, [code_root])
        self.card, self.device, self.streaming = card, device, streaming
        weights = os.path.join(root, card.bundle, card.weights_file)
        verify_before_load(weights, card.weights_sha256)
        code = _rvt_code(base, code_root, base_card, len(base_card.classes))
        cfg = code.cfg
        with open(weights, "rb") as f:
            blob = f.read()
        if hashlib.sha256(blob).hexdigest() != card.weights_sha256:
            raise ValueError(f"{weights}: bytes changed after verification")
        with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
            ck = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True)
        meta = ck.get("oe_v2", {})
        self.meta = meta
        sd = {k[4:] if k.startswith("mdl.") else k: v for k, v in ck["state_dict"].items()}
        with base.lock:
            model = code.detector(cfg.model)
        self.is_s5 = card.arch == "anytime_s5"
        if not self.is_s5 and meta.get("dt_gate", "off") != "off":
            v3.patch_lstm(model, meta["dt_gate"])
        if "film" in meta.get("stem", "plain"):
            v3.patch_stem_film(model)
        model.load_state_dict(sd, strict=True)
        self.rho_max = float(meta.get("s5_rho_max", 1.0))
        if self.is_s5:
            v3.patch_s5(model, lhp=bool(meta.get("s5_lhp", False)), eps=float(meta.get("lhp_eps", 1e-3)), rho_max=self.rho_max)
        self.model = model.to(device).eval()
        self.lstm_on = not self.is_s5 and meta.get("dt_gate", "off") != "off"
        self.stem_on = "film" in meta.get("stem", "plain")
        self.downsample = 2 if cfg.dataset.downsample_by_factor_2 else 1
        self.nms = float(cfg.model.postprocess.nms_threshold)
        self.post = code.postprocess
        self.padder = code.padder(desired_hw=tuple(cfg.model.backbone.in_res_hw))
        self.chunk = card.chunk if (self.is_s5 and streaming == "published") else None
        self.count = 0
        self.last_scale = None
        self.last_dt_us = None
        self.card_base = base_card

    def reset(self):
        super().reset()
        self.last_scale = None
        self.last_dt_us = None

    def tensor(self, x, y, p, t, end, window):
        w, h = self.card.sensor_wh
        return self.v3.rate_histogram(x, y, p, t, end, window, h, w, bins=10, cap=10.0, rate_bin_us=5000)

    def _backbone(self, x):
        if self.is_s5:
            prev = self.states
            if prev is None:
                self.count = 0
            if self.chunk and self.count % self.chunk == 0:
                prev = None
            self.count += 1
            feats, states = self.model.forward_backbone(x=x[None], previous_states=prev, train_step=False)
            return {k: v[0] for k, v in feats.items()}, states
        out = self.model.forward_backbone(x=x, previous_states=self.states)
        return out[0], out[1]

    def step(self, x, y, p, t, end, dt, window):
        import torch
        wt = torch.tensor([window / 50_000.0], dtype=torch.float32, device=self.device)
        dtt = torch.tensor([dt / 50_000.0], dtype=torch.float32, device=self.device)
        if self.lstm_on:
            self.v3.set_lstm_cond(self.model, self.v3.lstm_cond(wt, dtt))
        if self.stem_on:
            self.v3.set_stem_cond(self.model, self.v3.stem_cond(wt, dtt))
        if self.is_s5:
            self.v3.set_step_scales(self.model, dtt[:, None])
        self.last_scale = dt / 50_000.0
        self.last_dt_us = int(dt)
        return self.detect(self.tensor(x, y, p, t, end, window))

    def spectral_report(self):
        return spectral(self.model, self.streaming, training_rho_max=self.rho_max if self.is_s5 else None, step_scale=self.last_scale,
                        last_dt_us=self.last_dt_us)


class EvrtBackend(_Backend):
    def __init__(self, card, root, device, streaming):
        import tempfile
        import torch
        code_root = os.path.join(root, card.code_id)
        base = _isolate.codebase(card.code_id, [code_root, os.path.join(code_root, "psee_adt")])
        self.card, self.device, self.streaming = card, device, streaming
        weights = os.path.join(root, card.bundle, card.weights_file)
        verify_before_load(weights, card.weights_sha256)
        pack = _load_state(weights, base, card.weights_sha256)
        with base.lock:
            Args = base.import_module("evlearn.config").Args
            construct = base.import_module("evlearn.models").construct_model
            select = base.import_module("evlearn.bundled.leanbase.torch.transforms").select_transform
            with tempfile.TemporaryDirectory() as tmp:
                for name, blob in pack["files"].items():
                    with open(os.path.join(tmp, name), "wb") as f:
                        f.write(blob)
                args = Args.load(tmp)
                base.torch_load_overrides = {"weights_only": False, "pickle_module": base.unpickler()}
                model = construct(args.config, str(device), torch.float32, init_train=False, savedir=args.savedir)
                model.load(None)
                model.eval()
        nets = model._nets
        self.backbone, self.encoder, self.decoder = nets.backbone, nets.encoder, nets.decoder
        self.temp_enc = nets.ema_temp_enc if model._ema_mom else nets.temp_enc
        for m in (self.backbone, self.encoder, self.decoder, self.temp_enc):
            m.eval()
        self.post = model.postprocessor
        self.frame_shape = tuple(model._frame_shape)
        self.transform = select(args.config.data.eval["video"]["transform_video"])
        self.wrapped = model

    def tensor(self, x, y, p, t, end, window, bins=10):
        w, h = self.card.sensor_wh
        out = np.zeros(2 * bins * h * w, np.int64)
        if len(t):
            lo, hi = int(t.min()), int(t.max()) + 1
            step = (hi - lo) / bins
            inner, cur = [], lo
            for _ in range(bins - 1):
                cur = cur + step
                inner.append(cur)
            k = np.searchsorted(np.asarray(inner, np.float64), t.astype(np.float64), side="right")
            idx = (((1 - p) * bins + k) * h + y) * w + x
            out = np.bincount(idx, minlength=2 * bins * h * w)
        return out.reshape(2 * bins, h, w).astype(np.int32)

    def step(self, x, y, p, t, end, dt, window):
        import torch
        frame = self.tensor(x, y, p, t, end, window)
        with torch.inference_mode():
            v = torch.as_tensor(np.ascontiguousarray(frame)).to(self.device, torch.float32).reshape(1, -1, *frame.shape[-2:])
            if self.transform is not None:
                v = self.transform(v)
            enc = self.encoder(self.backbone(v))
            if self.states is None:
                self.states = self.temp_enc.init_mem(enc)
            out, self.states = self.temp_enc(enc, self.states)
            hh, ww = self.frame_shape[1:]
            res = self.post(self.decoder(out), torch.as_tensor([[ww, hh]], device=self.device))[0]
        boxes = res["boxes"].float().cpu().numpy().astype(np.float32)
        scores = res["scores"].float().cpu().numpy().astype(np.float32)
        labels = res["labels"].cpu().numpy().astype(np.int32)
        keep = scores >= self.card.confidence
        return boxes[keep], scores[keep], labels[keep]


class ReyoloBackend(_Backend):
    def __init__(self, card, root, device, streaming):
        import torch
        code_root = os.path.join(root, card.code_id)
        base = _isolate.codebase(card.code_id, [code_root])
        self.card, self.device, self.streaming = card, device, streaming
        weights = os.path.join(root, card.bundle, card.weights_file)
        verify_before_load(weights, card.weights_sha256)
        if not hasattr(np, "trapz"):
            np.trapz = np.trapezoid
        with base.lock:
            tasks = base.import_module("ultralytics.nn.tasks")
            self.ops = base.import_module("ultralytics.yolo.utils.ops")
        ck = _load_state(weights, base, card.weights_sha256)
        model = (ck.get("ema") or ck["model"]).float()
        model.args = {**tasks.DEFAULT_CFG_DICT, **ck["train_args"]}
        if not hasattr(model, "stride"):
            model.stride = torch.tensor([32.0])
        model = model.fuse() if hasattr(model, "fuse") else model
        for m in model.modules():
            if type(m) in (torch.nn.Hardswish, torch.nn.LeakyReLU, torch.nn.ReLU, torch.nn.ReLU6, torch.nn.SiLU, tasks.Detect, tasks.Segment):
                m.inplace = True
            elif type(m) is torch.nn.Upsample and not hasattr(m, "recompute_scale_factor"):
                m.recompute_scale_factor = None
        self.model = model.to(device).eval()
        w, h = card.sensor_wh
        self.in_res = (-(-h // 32) * 32, -(-w // 32) * 32)
        self.reset()

    def reset(self):
        self.states = {k: None for k in ("0", "1", "2", "3")}

    def norm(self):
        return _state_norm(list(self.states.values()))

    def tensor(self, x, y, p, t, end, window, bins=5):
        import torch
        w, h = self.card.sensor_wh
        out = torch.zeros((bins, h, w), dtype=torch.int8)
        if not len(t):
            return out
        tt = torch.from_numpy(t)
        t0, t1 = tt[0], tt[-1]
        tnorm = (tt - t0) / max((t1 - t0), 1) * bins
        idx = torch.clamp(tnorm.floor(), max=bins - 1)
        flat = torch.from_numpy(x) + w * torch.from_numpy(y) + h * w * idx.long()
        out.put_(flat, torch.asarray(2 * torch.from_numpy(p) - 1, dtype=torch.int8), accumulate=False)
        return out

    def step(self, x, y, p, t, end, dt, window):
        import torch
        import torch.nn.functional as F
        r = self.card.recipe
        win = self.tensor(x, y, p, t, end, window)
        with torch.inference_mode():
            v = win[None].to(self.device).float()
            hh, ww = v.shape[2:]
            v = F.interpolate(v, scale_factor=(self.in_res[0] / hh, self.in_res[1] / ww), mode="bilinear")
            preds, self.states = self.model(v, self.states)
            det = self.ops.non_max_suppression(preds, r["confidence"], r["iou"], labels=[], multi_label=True, agnostic=False, max_det=r["max_det"])[0]
        det = det.float().cpu().numpy()
        w, h = self.card.sensor_wh
        boxes = det[:, :4] * np.array([w / self.in_res[1], h / self.in_res[0]] * 2, np.float32)
        return boxes.astype(np.float32), det[:, 4].astype(np.float32), det[:, 5].astype(np.int32)


class SateBackend(RVTBackend):
    def __init__(self, card, root, device, streaming):
        import torch
        code_root = os.path.join(root, card.code_id)
        base = _isolate.codebase(card.code_id, [code_root])
        self.card, self.device, self.streaming = card, device, streaming
        weights = os.path.join(root, card.bundle, card.weights_file)
        verify_before_load(weights, card.weights_sha256)
        ds = card.recipe["config_dataset"]
        with base.lock:
            cfg = _isolate.hydra_compose(base, os.path.join(code_root, "config"), "val",
                                         [f"dataset={ds}", "model=SATE", f"+experiment/{ds}=base.yaml", "dataset.path=.", "checkpoint=."])
            with contextlib.redirect_stdout(io.StringIO()):
                base.import_module("config.modifier").dynamically_modify_train_config(cfg)
            det_cls = base.import_module("models.detection.yolox_extension.models.detector").e2vid_Yolov6Detector
            self.post = base.import_module("models.detection.yolox.utils.boxes").postprocess
            padder = base.import_module("utils.padding").InputPadderFromShape
            if int(cfg.model.head.num_classes) != len(card.classes):
                raise ValueError(f"{card.name}: config has {cfg.model.head.num_classes} classes, card {len(card.classes)}")
            net = det_cls(cfg.model, dataset_name=cfg.dataset.name)
        state = _load_state(weights, base, card.weights_sha256)
        state = {k[4:]: v for k, v in state["state_dict"].items() if k.startswith("mdl.")}
        net.load_state_dict(state, strict=True)
        self.model = net.to(device).eval()
        self.downsample = 2 if cfg.dataset.downsample_by_factor_2 else 1
        self.nms = float(cfg.model.postprocess.nms_threshold)
        self.padder = padder(desired_hw=tuple(cfg.model.backbone.in_res_hw))
        self.chunk, self.count, self.preset = None, 0, None

    def tensor(self, x, y, p, t, end, window, bins=5):
        import torch
        w, h = self.card.sensor_wh
        grid = torch.zeros(bins, h, w, dtype=torch.float32).flatten()
        if not len(t):
            return grid.view(bins, h, w).numpy()
        tt = torch.from_numpy(t)
        delta = tt[-1] - tt[0]
        if delta == 0:
            delta = 1.0
        ts = (bins - 1) * (tt - tt[0]) / delta
        xs, ys = torch.from_numpy(x), torch.from_numpy(y)
        pols = torch.from_numpy(p).float()
        pols[pols == 0] = -1
        tis = torch.floor(ts)
        til = tis.long()
        dts = ts - tis
        left, right = pols * (1.0 - dts.float()), pols * dts.float()
        ok = (tis < bins) & (tis >= 0)
        grid.index_add_(0, xs[ok] + ys[ok] * w + til[ok] * w * h, left[ok])
        ok = ((tis + 1) < bins) & (tis >= 0)
        grid.index_add_(0, xs[ok] + ys[ok] * w + (til[ok] + 1) * w * h, right[ok])
        return grid.view(bins, h, w).numpy()

    def _backbone(self, x):
        out = self.model.forward_backbone(x=x, previous_states=self.states)
        return out[0], out[1]

    def spectral_report(self):
        raise ValueError(f"{self.card.name} has no S5 layer")


BACKENDS = {"rvt": RVTBackend, "evrt": EvrtBackend, "reyolo": ReyoloBackend, "sate": SateBackend}


def clip_boxes(boxes, sensor_wh):
    b = np.array(boxes, np.float32, copy=True).reshape(-1, 4)
    w, h = float(sensor_wh[0]), float(sensor_wh[1])
    np.clip(b[:, 0::2], 0.0, w, out=b[:, 0::2])
    np.clip(b[:, 1::2], 0.0, h, out=b[:, 1::2])
    b[:, 2] = np.maximum(b[:, 2], b[:, 0])
    b[:, 3] = np.maximum(b[:, 3], b[:, 1])
    return np.ascontiguousarray(b)


class CausalModel:
    def __init__(self, card, backend, device, streaming, bundle_root):
        self.card, self.device, self.streaming, self.bundle_root = card, device, streaming, bundle_root
        self._backend = backend
        self._lock = threading.RLock()
        self._end = None
        self._broken = None
        self._steps = 0
        self.out_of_range = []

    def __repr__(self):
        return f"CausalModel({self.card.name!r}, device={self.device}, clock={self.card.clock})"

    @property
    def classes(self):
        return self.card.classes

    @property
    def t_end_us(self):
        return self._end

    def reset(self, *, start_us=None):
        with self._lock:
            if start_us is not None:
                if isinstance(start_us, bool) or not isinstance(start_us, (int, np.integer)):
                    raise ValueError(f"start_us must be an integer microsecond, not {start_us!r}")
                start_us = int(start_us)
            self._backend.reset()
            self._end = start_us
            self._broken = None
            self._steps = 0
            self.out_of_range = []

    def _clock(self, dt_us, t_end_us, window_us):
        dt = _whole(dt_us, "dt_us")
        if self._end is None:
            if t_end_us is None:
                raise ValueError("the first step needs t_end_us, or call reset(start_us=...) to anchor the clock")
            end = int(t_end_us) if not isinstance(t_end_us, bool) and isinstance(t_end_us, (int, np.integer)) else None
            if end is None:
                raise ValueError(f"t_end_us must be an integer microsecond, not {t_end_us!r}")
        else:
            end = self._end + dt
            if t_end_us is not None and (isinstance(t_end_us, bool) or not isinstance(t_end_us, (int, np.integer)) or int(t_end_us) != end):
                raise ValueError(f"t_end_us {t_end_us} breaks the clock: the previous end {self._end} plus dt_us {dt} is {end}")
        c = self.card
        offgrid = bool(getattr(self._backend, "_oe_allow_offgrid", False))
        if c.clock == "fixed" and not offgrid:
            window = c.nominal_window_us if window_us is None else _whole(window_us, "window_us")
            if dt != c.nominal_dt_us or window != c.nominal_window_us:
                raise ValueError(f"{c.name} runs on a fixed {c.nominal_dt_us} us clock with a {c.nominal_window_us} us window; got dt_us={dt}, window_us={window}")
        elif offgrid:
            window = min(dt, c.nominal_window_us) if window_us is None else _whole(window_us, "window_us")
            if window > dt:
                raise ValueError(f"window_us {window} exceeds dt_us {dt}; a causal step looks back at most one tick")
        else:
            window = dt if window_us is None else _whole(window_us, "window_us")
            if window > dt:
                raise ValueError(f"window_us {window} exceeds dt_us {dt}; an anytime model looks back at most one tick")
        return dt, end, window

    def step(self, events, dt_us, *, t_end_us=None, window_us=None, copy=False):
        with self._lock:
            if self._broken is not None:
                raise RuntimeError(f"{self.card.name}: the stream failed ({self._broken}); call reset() before stepping again")
            dt, end, window = self._clock(dt_us, t_end_us, window_us)
            x, y, p, t = normalize(events, self.card.sensor_wh, copy)
            if len(t):
                if bool(np.any(t[1:] < t[:-1])):
                    raise ValueError("event timestamps go backwards inside the step")
                lo = end - window
                t_min, t_max = int(t.min()), int(t.max())
                if t_min < lo or t_max >= end:
                    raise ValueError(f"events at [{t_min}, {t_max}] fall outside the causal window [{lo}, {end})")
            if self.card.clock == "anytime":
                lo_dt, hi_dt = self.card.recipe.get("train_dt_us", _TRAIN_DT)
                if not lo_dt <= dt <= hi_dt or not lo_dt <= window <= hi_dt:
                    self.out_of_range.append({"t_end_us": end, "dt_us": dt, "window_us": window})
            t0 = time.perf_counter()
            try:
                boxes, scores, labels = self._backend.step(x, y, p, t, end, dt, window)
            except BaseException as e:
                self._broken = f"{type(e).__name__}: {e}"
                raise
            latency = (time.perf_counter() - t0) * 1000.0
            self._end = end
            self._steps += 1
            norm = self._backend.norm()
            if norm is not None and not math.isfinite(norm):
                self._broken = "non-finite recurrent state"
            return Detections(clip_boxes(boxes, self.card.sensor_wh), np.ascontiguousarray(scores, np.float32).reshape(-1),
                              np.ascontiguousarray(labels, np.int32).reshape(-1), tuple(self.card.classes), end, dt, window, latency, norm)

    def spectral_report(self):
        with self._lock:
            if not hasattr(self._backend, "spectral_report"):
                raise ValueError(f"{self.card.name} has no S5 layer")
            return self._backend.spectral_report()

    def metadata(self):
        return {"card": self.card.name, "clock": self.card.clock, "device": str(self.device), "streaming": self.streaming,
                "steps": self._steps, "t_end_us": self._end, "out_of_training_range": list(self.out_of_range),
                "weights_sha256": self.card.weights_sha256}
