import contextlib as _contextlib
import importlib as _importlib
import io as _io
import os as _os
import sys as _sys

import numpy as _np

__all__ = ["RVT", "RVT_COMMIT", "RVT_REPOSITORY", "CHECKPOINTS", "CLASSES"]

RVT_REPOSITORY = "https://github.com/uzh-rpg/RVT"
RVT_COMMIT = "b80f5683a6e2d5de65d4bde8105d796ccb50dbb1"
CHECKPOINTS = {(d, v): f"https://download.ifi.uzh.ch/rpg/RVT/checkpoints/{d}/rvt-{v[0]}.ckpt"
               for d in ("gen1", "1mpx") for v in ("base", "small", "tiny")}
CLASSES = {"gen1": ("car", "pedestrian"), "1mpx": ("pedestrian", "two-wheeler", "car"),
           "dsec-det": ("pedestrian", "rider", "car", "bus", "truck", "bicycle", "motorcycle", "train"), "pedro": ("person",),
           "etram": ("pedestrian", "car", "bicycle", "bus", "motorbike", "truck", "tram", "wheelchair")}
_GEOMETRY = {"gen1": (304, 240), "1mpx": (1280, 720), "dsec-det": (640, 480), "pedro": (346, 260), "etram": (1280, 720)}
_RELEASED = {(304, 240): "gen1", (1280, 720): "gen4"}
_TOP = ("config", "data", "models", "modules", "utils")


def _root(root):
    root = root or _os.environ.get("EVENT_VISION_SDK_RVT_ROOT")
    if not root:
        raise ImportError(f"openevent.models.rvt runs the official RVT code: git clone {RVT_REPOSITORY} && git -C RVT checkout {RVT_COMMIT}, "
                          "then pass rvt_root='RVT' or set EVENT_VISION_SDK_RVT_ROOT")
    root = _os.path.abspath(_os.path.expanduser(_os.fspath(root)))
    if not _os.path.isfile(_os.path.join(root, "models", "detection", "yolox_extension", "models", "detector.py")):
        raise FileNotFoundError(f"{root} is not an RVT checkout (no models/detection/yolox_extension/models/detector.py)")
    return root


def _contract(dataset, geometry, classes):
    from .input import _DATASETS
    spec = _DATASETS.get(dataset)
    if geometry is None:
        geometry = _GEOMETRY.get(dataset) or (spec.geometry if spec is not None else None)
    if classes is None:
        classes = CLASSES.get(dataset)
        if classes is None and spec is not None and spec.num_classes:
            classes = tuple(str(c) for c in range(spec.num_classes))
    if geometry is None or classes is None:
        raise ValueError(f"dataset {dataset!r} has no released checkpoint and no registered geometry and num_classes; pass geometry= and classes=, or register it")
    return tuple(int(v) for v in geometry), tuple(classes)


def _donor(geometry):
    return "1mpx" if max(geometry) >= 640 else "gen1"


def _rvt_code(root, geometry, n_classes, variant):
    saved = {k: _sys.modules.pop(k) for k in list(_sys.modules) if k.split(".")[0] in _TOP}
    _sys.path.insert(0, root)
    try:
        from hydra import compose, initialize_config_dir
        from omegaconf import open_dict
        released = geometry in _RELEASED
        name = _RELEASED[geometry] if released else "gen4" if max(geometry) >= 640 else "gen1"
        extra = [] if released else [f"dataset.resolution_hw=[{geometry[1]},{geometry[0]}]", "dataset.downsample_by_factor_2=false"]
        with initialize_config_dir(version_base=None, config_dir=_os.path.join(root, "config")):
            cfg = compose(config_name="val", overrides=[f"dataset={name}", f"+experiment/{name}={variant}.yaml", "dataset.path=.", "checkpoint=."] + extra)
        with _contextlib.redirect_stdout(_io.StringIO()):
            _importlib.import_module("config.modifier").dynamically_modify_train_config(cfg)
        with open_dict(cfg):
            cfg.model.head.num_classes = n_classes
            if not released:
                unit = 32 * cfg.model.backbone.partition_split_32
                hw = [-(-v // unit) * unit for v in (geometry[1], geometry[0])]
                cfg.model.backbone.in_res_hw = hw
                cfg.model.backbone.stage.attention.partition_size = [v // unit for v in hw]
        code = dict(cfg=cfg,
                    detector=_importlib.import_module("models.detection.yolox_extension.models.detector").YoloXDetector,
                    postprocess=_importlib.import_module("models.detection.yolox.utils.boxes").postprocess,
                    padder=_importlib.import_module("utils.padding").InputPadderFromShape)
    finally:
        _sys.path.remove(root)
        for k in [k for k in _sys.modules if k.split(".")[0] in _TOP]:
            del _sys.modules[k]
        _sys.modules.update(saved)
    return code


def _recipe(checkpoint, dataset):
    from .input import Input, read_settings
    if checkpoint is not None and _os.path.isfile(_os.path.expanduser(_os.fspath(checkpoint)) + ".input.json"):
        return read_settings(checkpoint)[0]
    if dataset == "gen1":
        return Input(preset="rvt", anchor="grid")
    return Input(preset="rvt" if dataset == "1mpx" else "rvt_2024", anchor="rvt")


def _local_checkpoint(checkpoint, dataset, variant):
    import torch
    if checkpoint is None:
        if (dataset, variant) not in CHECKPOINTS:
            raise ValueError(f"no released RVT checkpoint for dataset {dataset!r}; pass checkpoint=")
        checkpoint = CHECKPOINTS[(dataset, variant)]
    checkpoint = _os.fspath(checkpoint)
    if checkpoint.startswith(("http://", "https://")):
        from ._datasets_torch import cache_dir
        path = _os.path.join(_os.path.dirname(cache_dir()), "rvt", checkpoint.split("/")[-2] + "_" + checkpoint.split("/")[-1])
        if not _os.path.exists(path):
            _os.makedirs(_os.path.dirname(path), exist_ok=True)
            torch.hub.download_url_to_file(checkpoint, path)
        if not _os.path.isfile(path + ".input.json"):
            geometry, classes = _contract(dataset, None, None)
            _recipe(None, dataset).save(path, model="rvt", dataset=dataset, variant=variant, geometry=list(geometry), classes=list(classes))
        checkpoint = path
    return _os.path.expanduser(checkpoint)


def _checkpoint(checkpoint, dataset, variant):
    import torch
    state = torch.load(_local_checkpoint(checkpoint, dataset, variant), map_location="cpu", weights_only=False)
    return {k.removeprefix("mdl."): v for k, v in state.get("state_dict", state).items()}


class RVT:
    def __init__(self, checkpoint=None, *, variant="base", dataset="gen1", rvt_root=None, device=None, half=None,
                 score_thresh=0.1, nms_thresh=None, preset=None, dt_us=None, labels=None, input=None, geometry=None, classes=None):
        import torch
        from .input import settings
        self.geometry, self.classes = _contract(dataset, geometry, classes)
        if variant not in ("base", "small", "tiny"):
            raise ValueError(f"variant must be 'base', 'small' or 'tiny', not {variant!r}")
        code = _rvt_code(_root(rvt_root), self.geometry, len(self.classes), variant)
        cfg = code["cfg"]
        chosen = input is not None or dt_us is not None or preset is not None
        self.input = settings(input, dt_us, preset=preset, anchor=_recipe(None, dataset).anchor) if chosen else _recipe(checkpoint, dataset)
        if self.input.channels != 20:
            raise ValueError(f"the RVT checkpoints take 20 channels; {self.input} builds {self.input.channels}")
        self.dataset, self.variant, self.preset, self.dt_us = dataset, variant, self.input.params.get("preset"), self.input.window_us
        unknown = set(labels or ()) - set(self.classes)
        if unknown:
            raise ValueError(f"labels names {sorted(unknown)}, which the {dataset} checkpoint does not detect; its classes are {list(self.classes)}")
        self.labels = None if labels is None else _np.array([int(labels.get(c, -1)) for c in self.classes], _np.int64)
        self.downsample = 2 if cfg.dataset.downsample_by_factor_2 else 1
        self.bins = 10
        self.score_thresh = float(score_thresh)
        self.nms_thresh = float(cfg.model.postprocess.nms_threshold if nms_thresh is None else nms_thresh)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.half = self.device.type == "cuda" if half is None else bool(half)
        self.model = code["detector"](cfg.model)
        self.checkpoint = _local_checkpoint(checkpoint, dataset, variant)
        self.settings_from_file = not chosen
        self.in_res = tuple(int(v) for v in cfg.model.backbone.in_res_hw)
        self.model.load_state_dict(_checkpoint(self.checkpoint, dataset, variant), strict=True)
        self.model = self.model.to(self.device).eval()
        self._postprocess = code["postprocess"]
        self._padder = code["padder"](desired_hw=tuple(cfg.model.backbone.in_res_hw))
        self.reset()

    def reset(self):
        self._states = None

    def live(self, source, *, speed=1.0, labels=None, record=None, tensors=None, deadline_ms=50.0):
        from ._live import live
        return live(self, source, speed=speed, labels=labels, record=record, tensors=tensors, deadline_ms=deadline_ms)

    def step(self, windows, detect=True):
        import torch
        x = (windows if torch.is_tensor(windows) else torch.as_tensor(_np.ascontiguousarray(windows))).to(self.device)
        if x.ndim == 3:
            x = x[None]
        if self.downsample == 2:
            x = x[..., 1::2, 1::2]
        out = []
        with torch.inference_mode(), torch.autocast(self.device.type, dtype=torch.float16, enabled=self.half):
            for i in range(len(x)):
                feats, self._states = self.model.forward_backbone(x=self._padder.pad_tensor_ev_repr(x[i:i + 1].float()), previous_states=self._states)
                if not (detect if isinstance(detect, bool) else detect[i]):
                    out.append(None)
                    continue
                det, _ = self.model.forward_detect(backbone_features=feats)
                det = self._postprocess(prediction=det, num_classes=len(self.classes), conf_thre=self.score_thresh, nms_thre=self.nms_thresh)[0]
                det = _np.zeros((0, 7), _np.float32) if det is None else det.float().cpu().numpy()
                if self.labels is not None:
                    det = det[self.labels[det[:, 6].astype(_np.int64)] >= 0]
                    det[:, 6] = self.labels[det[:, 6].astype(_np.int64)]
                out.append({"boxes": det[:, :4] * self.downsample, "labels": det[:, 6].astype(_np.int64),
                            "scores": det[:, 5].copy(), "objectness": det[:, 4].copy()})
        return out

    def _fits(self, geometry):
        top = self.input.output(self.geometry)
        if geometry[0] > top[0] or geometry[1] > top[1]:
            raise ValueError(f"recording is {geometry[0]}x{geometry[1]}; the {self.dataset} checkpoint takes at most {top[0]}x{top[1]}")

    def __call__(self, source, *, ends=None, at=None, origin=None, open_kwargs=None):
        from . import _native as _n
        at = None if at is None else _np.unique(_np.asarray(at, _np.int64))
        if hasattr(source, "windows"):
            if ends is not None or origin is not None:
                raise ValueError("a dataset sets its own windows; ends= and origin= apply to a path or to events")
            return self._grouped(source, at)
        if isinstance(source, (str, bytes, _os.PathLike)):
            rec = _n.open(_os.path.expanduser(_os.fspath(source)), **dict(open_kwargs or {}))
            geometry, blocks = rec.geometry, rec.stream(layout="soa", coalesce=True)
        else:
            geometry, blocks = getattr(source, "geometry", None), [source]
        self._fits(self.input.output(tuple(geometry or self.geometry)))
        if ends is None and at is not None and self.input.anchor != "grid":
            ends = [e for e, _ in self.input.plan(at)]
        stream = self.input.windows(blocks, self.geometry, ends=None if ends is None else _np.asarray(ends, _np.int64), origin=origin, in_order=True)
        results = []
        self.reset()
        for w in stream:
            det = self.step(w.tensor, detect=at is None or bool(self.input.holds(w.end, at)))[0]
            if det is not None:
                det["t"] = w.end
                results.append(det)
        self.reset()
        return results

    def _grouped(self, source, at):
        results = {}
        for w in source.windows(input=self.input):
            if w.reset:
                self.reset()
            found = results.setdefault(w.sequence, [])
            if w.tensor is None:
                continue
            self._fits(w.geometry)
            det = self.step(w.tensor, detect=at is None or bool(self.input.holds(w.end, at)))[0]
            if det is not None:
                det["t"] = w.end
                found.append(det)
        self.reset()
        return results

    def predictions(self, stream):
        none = {"boxes": _np.zeros((0, 4), _np.float32), "scores": _np.zeros(0, _np.float32), "labels": _np.zeros(0, _np.int64)}
        det = none
        for w in stream.windows(input=self.input):
            if w.reset:
                self.reset()
                det = none
            if w.tensor is not None:
                self._fits(w.geometry)
                det = self.step(w.tensor, detect=bool(w.targets))[0] or det
            for target in w.targets:
                if self.labels is None and len(target["labels"]) and int(_np.max(_np.asarray(target["labels"]))) >= len(self.classes):
                    raise ValueError(f"{w.sequence}: a label is class {int(_np.max(_np.asarray(target['labels'])))}, past the {len(self.classes)} classes of the {self.dataset} checkpoint; pass labels= to renumber them")
                yield {"boxes": det["boxes"] / stream.input.downsample, "scores": det["scores"], "labels": det["labels"]}, target
        self.reset()
