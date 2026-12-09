import contextlib as _contextlib
import hashlib as _hashlib
import importlib as _importlib
import io as _io
import os as _os
import sys as _sys
import time as _time

import numpy as _np

__all__ = ["pretrained", "score", "recordings", "predict", "evaluate"]

_ENV = "EVENT_VISION_SDK_BUNDLES"
_EVENTS = ("_td.dat.h5", "_td.h5", ".dat.h5", ".h5", ".hdf5", "_td.dat", ".dat", ".raw")
_LABELS = "_bbox.npy"
_BATCH = 8


def _root(path):
    if path is None:
        path = _os.environ.get(_ENV)
    if path is None:
        from ._datasets_torch import cache_dir
        path = _os.path.join(_os.path.dirname(cache_dir()), "bundles")
    return _os.path.abspath(_os.path.expanduser(_os.fspath(path)))


def _sha256(path):
    h = _hashlib.sha256()
    with open(path, "rb") as f:
        for part in iter(lambda: f.read(1 << 24), b""):
            h.update(part)
    return h.hexdigest()


def pretrained(name, *, path=None, device=None):
    from .input import read_settings
    from .rvt import RVT
    root = _root(path)
    weights = _os.path.join(root, name, "weights.pt")
    if not _os.path.isfile(weights):
        found = sorted(d for d in _os.listdir(root) if _os.path.isfile(_os.path.join(root, d, "weights.pt"))) if _os.path.isdir(root) else []
        raise FileNotFoundError(f"{weights}: no {name!r} bundle under {root}; found {found}. Pass path= or set {_ENV}")
    _, card = read_settings(weights)
    digest = _sha256(weights)
    if digest != card["weights"]["sha256"]:
        raise ValueError(f"{weights}: sha256 {digest} does not match its card {card['weights']['sha256']}")
    model = RVT(weights, variant=card["variant"], dataset=card["dataset"], rvt_root=_os.path.join(root, "rvt_code"), device=device)
    model.bundle = card
    model.bundle_root = root
    return model


def _eval_code(root):
    from .rvt import _TOP
    saved = {k: _sys.modules.pop(k) for k in list(_sys.modules) if k.split(".")[0] in _TOP}
    _sys.path.insert(0, root)
    try:
        with _contextlib.redirect_stdout(_io.StringIO()):
            code = dict(factory=_importlib.import_module("data.genx_utils.labels").ObjectLabelFactory,
                        to_prophesee=_importlib.import_module("utils.evaluation.prophesee.io.box_loading").to_prophesee,
                        evaluate_list=_importlib.import_module("utils.evaluation.prophesee.evaluation").evaluate_list,
                        filter_boxes=_importlib.import_module("utils.evaluation.prophesee.io.box_filtering").filter_boxes,
                        coco=_importlib.import_module("utils.evaluation.prophesee.metrics.coco_eval"))
    finally:
        _sys.path.remove(root)
        for k in [k for k in _sys.modules if k.split(".")[0] in _TOP]:
            del _sys.modules[k]
        _sys.modules.update(saved)
    return code


def recordings(card, folder, limit=None):
    folder = _os.path.abspath(_os.path.expanduser(_os.fspath(folder)))
    skip = set(card["schedule"].get("exclude", ()))
    stems = sorted(n[:-len(_LABELS)] for n in _os.listdir(folder) if n.endswith(_LABELS))
    stems = [s for s in stems if s not in skip]
    if isinstance(limit, int):
        stems = stems[:limit]
    elif limit is not None:
        unknown = set(limit) - set(stems)
        if unknown:
            raise ValueError(f"{folder}: no recordings named {sorted(unknown)}")
        stems = [s for s in stems if s in set(limit)]
    pairs = []
    for stem in stems:
        found = next((_os.path.join(folder, stem + s) for s in _EVENTS if _os.path.isfile(_os.path.join(folder, stem + s))), None)
        if found is None:
            raise FileNotFoundError(f"{folder}: {stem}{_LABELS} has no events file; looked for {list(_EVENTS)}")
        pairs.append((stem, found, _os.path.join(folder, stem + _LABELS)))
    if not pairs:
        raise FileNotFoundError(f"{folder}: no *{_LABELS} recordings")
    return pairs


_pairs = recordings


def _grid(path, window_us):
    labels = _np.load(path)
    stamps, index = _np.unique(labels["t"].astype(_np.int64), return_index=True)
    ends = _np.arange(window_us, int(labels["t"][-1]) + 2, window_us, dtype=_np.int64)
    return labels, index, ends, _np.searchsorted(ends, stamps + 1, side="left")


def _crop(labels, height, width):
    left, top = labels["x"], labels["y"]
    right, bottom = left + labels["w"], top + labels["h"]
    x0, y0 = _np.clip(left, 0, width - 1), _np.clip(top, 0, height - 1)
    x1, y1 = _np.clip(right, 0, width - 1), _np.clip(bottom, 0, height - 1)
    labels["x"], labels["y"], labels["w"], labels["h"] = x0, y0, x1 - x0, y1 - y0
    return labels[(labels["w"] > 0) & (labels["h"] > 0)]


def _official(path, height, width, window_us, top_class, min_side):
    labels = _np.load(path)
    if top_class is not None:
        labels = labels[labels["class_id"] <= top_class]
    labels = _crop(labels, height, width)
    labels = labels[(labels["w"] >= min_side) & (labels["h"] >= min_side)]
    if not len(labels):
        return None
    unique = _np.unique(_np.asarray(labels["t"], dtype=_np.int64))
    median = _np.median(_np.diff(unique))
    hz = int(_np.rint(1e6 / median))
    if hz not in (30, 60):
        raise ValueError(f"{path}: labels at {hz} Hz; the schedule takes 30 or 60")
    base = int(6 * median if hz == 60 else 3 * median)
    first = int(_np.searchsorted(unique, 100_000, side="left"))
    frames, between = [unique[first]], []
    for ts in unique[first + 1:]:
        gap = ts - frames[-1]
        count = round(gap / base)
        if abs(gap - count * base) <= 2000:
            frames.append(ts)
            between.append(count * (100_000 // window_us))
    frames = _np.asarray(frames, dtype=_np.int64)
    a, b = _np.searchsorted(labels["t"], frames, side="left"), _np.searchsorted(labels["t"], frames, side="right")
    kept = _np.concatenate([labels[i:j] for i, j in zip(a, b)])
    index = _np.r_[0, _np.cumsum(b - a)[:-1]]
    ends = list(reversed(range(int(frames[0]), 0, -window_us)))[1:-1]
    for k, (n, s, e) in enumerate(zip(between, frames[:-1], frames[1:])):
        edges = _np.asarray(_np.linspace(s, e, n + 1), dtype=_np.int64).tolist()
        ends.extend(edges if k == len(between) - 1 else edges[:-1])
    if len(frames) == 1:
        ends.append(int(frames[0]))
    ends = _np.asarray(ends, dtype=_np.int64)
    return kept, index, ends, _np.searchsorted(ends, frames, side="left")


def _schedule(model, path):
    s = model.bundle["schedule"]
    if model.input.anchor == "grid":
        return _grid(path, model.input.window_us)
    return _official(path, s["height"], s["width"], model.input.window_us, s.get("top_class"), s["min_side"])


def _infer(model, window, dtype, detect, confidence):
    import torch
    x = torch.as_tensor(_np.ascontiguousarray(window)).to(model.device)[None]
    if model.downsample == 2:
        x = x[..., 1::2, 1::2]
    with torch.inference_mode(), torch.autocast(model.device.type, dtype=dtype, enabled=model.device.type == "cuda"):
        feats, model._states = model.model.forward_backbone(x=model._padder.pad_tensor_ev_repr(x.float()), previous_states=model._states)
        if not detect:
            return None
        det, _ = model.model.forward_detect(backbone_features=feats)
        return model._postprocess(prediction=det, num_classes=len(model.classes), conf_thre=confidence, nms_thre=model.nms_thresh)[0]


def predict(model, events, labels, code):
    import torch
    from . import _native as n
    from ._profiles import _hdf5_from_h5py
    card = model.bundle
    s = card["schedule"]
    if events.endswith((".h5", ".hdf5")):
        _hdf5_from_h5py()
    found = _schedule(model, labels)
    if found is None:
        return [], [], 0
    boxes, index, ends, f2r = found
    r2f = dict(zip(f2r.tolist(), range(len(f2r))))
    factory = code["factory"].from_structured_array(object_labels=boxes, objframe_idx_2_label_idx=index, input_size_hw=(s["height"], s["width"]),
                                                    downsample_factor=2 if model.downsample == 2 else None)
    start = max(int(f2r[0]) - int(s["sequence_length"]) + 1, 0)
    reader = model.input.reader(n.open(events), ends[start:])
    buffer = _np.empty((_BATCH, 20, s["height"], s["width"]), _np.uint8)
    dtype = getattr(torch, card["precision"])
    model.reset()
    gt, pred, at = [], [], start
    while at < len(ends):
        got = reader.fill(buffer[:min(_BATCH, len(ends) - at)])
        if got <= 0:
            raise RuntimeError(f"{events}: {at - start} windows of {len(ends) - start}")
        for j in range(got):
            frame = r2f.get(at + j)
            det = _infer(model, buffer[j], dtype, frame is not None, card["confidence"])
            if frame is not None:
                a, b = code["to_prophesee"]([factory[frame]], [det])
                gt.extend(a)
                pred.extend(b)
        at += got
    model.reset()
    return gt, pred, len(ends) - start


def _coco(code, gt, pred, metric, use_categories):
    ce = code["coco"]
    names = metric["class_count"]
    categories = [dict(id=i + 1, name=f"class_{i}", supercategory="none") for i in range(names)]
    ground, detected = [], []
    for g, d in zip(gt, pred):
        g, d = code["filter_boxes"](g, *metric["filter"]), code["filter_boxes"](d, *metric["filter"])
        a, b = ce._match_times(_np.unique(g["t"]), g, d, metric["time_tol_us"])
        ground.extend(a)
        detected.extend(b)
    with _contextlib.redirect_stdout(_io.StringIO()):
        dataset, results = ce._to_coco_format(ground, detected, categories, height=metric["height"], width=metric["width"])
        coco_gt = ce.COCO()
        coco_gt.dataset = dataset
        coco_gt.createIndex()
        run = ce.COCOeval(coco_gt, coco_gt.loadRes(results), "bbox")
        run.params.imgIds = _np.arange(1, len(ground) + 1, dtype=int)
        run.params.catIds = list(range(1, names + 1))
        run.params.useCats = int(use_categories)
        run.evaluate()
        run.accumulate()
        run.summarize()
    return {k: float(run.stats[i]) for i, k in enumerate(("AP", "AP_50", "AP_75", "AP_S", "AP_M", "AP_L"))}


def evaluate(card, gt, pred, code):
    m = card["metric"]
    if m["kind"] == "evaluate_list":
        with _contextlib.redirect_stdout(_io.StringIO()):
            out = code["evaluate_list"](pred, gt, height=m["height"], width=m["width"], camera=m["camera"], apply_bbox_filters=True,
                                        downsampled_by_2=m["downsampled_by_2"], return_aps=True)
        return {k: float(v) for k, v in out.items()}
    out = _coco(code, gt, pred, m, True)
    out["AP_class_blind"] = _coco(code, gt, pred, m, False)["AP"]
    return out


def score(model, dataset=None, *, recordings=None, log=None):
    import torch
    card = model.bundle
    folder = dataset if dataset is not None else card.get("test_data")
    if folder is None:
        raise ValueError(f"{card['name']}: pass the test folder holding the raw files and *{_LABELS}")
    log = log or (lambda msg: print(msg, file=_sys.stderr, flush=True))
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    code = _eval_code(_os.path.join(model.bundle_root, "rvt_code"))
    pairs = _pairs(card, folder, recordings)
    gt, pred, windows, t0 = [], [], 0, _time.time()
    for k, (stem, events, labels) in enumerate(pairs):
        a, b, n = predict(model, events, labels, code)
        gt.extend(a)
        pred.extend(b)
        windows += n
        log(f"{card['name']}: {k + 1}/{len(pairs)} {stem}, {n} windows, {_time.time() - t0:.0f}s")
    result = dict(bundle=card["name"], metric=card["metric"]["name"], primary=card["metric"]["primary"], metrics=evaluate(card, gt, pred, code),
                  split="test", recordings=len(pairs), windows=windows, label_frames=len(gt), checkpoint_sha256=card["weights"]["sha256"])
    result["measured"] = result["metrics"][card["metric"]["primary"]]
    if len(pairs) == card["metric"]["test_recordings"]:
        result["expected"] = card["metric"]["expected"]
    return result
