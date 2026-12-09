import types as _types
import os as _os
import sys as _sys
import time as _time

try:
    import torch as _torch
    from torch import nn as _nn
except ImportError as error:
    raise ImportError("event_vision_sdk.models needs PyTorch, which is not installed. Install it with: pip install 'event-vision-sdk[train]' (on a machine without a GPU, first run: pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu)") from error

__all__ = ["classifier", "detector", "experiment", "fit", "load", "pretrained", "rvt", "score", "score_live"]


def _resnet(name, pretrained):
    import torchvision
    if not name.startswith("resnet"):
        raise ValueError(f"backbone must be a torchvision ResNet (resnet18, resnet34, resnet50, ...), not {name!r}")
    return getattr(torchvision.models, name)(weights="DEFAULT" if pretrained else None)


def _stem(conv, in_channels, pretrained, kernel=None, stride=None):
    kernel = kernel or conv.kernel_size[0]
    stride = stride or conv.stride[0]
    new = _nn.Conv2d(in_channels, conv.out_channels, kernel, stride, kernel // 2, bias=False)
    if pretrained and kernel == conv.kernel_size[0]:
        with _torch.no_grad():
            new.weight.copy_(conv.weight.mean(1, keepdim=True).expand(-1, in_channels, -1, -1) * (3.0 / in_channels))
    return _nn.Sequential(_nn.BatchNorm2d(in_channels), new)


def classifier(num_classes, in_channels, *, backbone="resnet18", pretrained=False, small=False):
    net = _resnet(backbone, pretrained)
    if small:
        net.conv1 = _stem(net.conv1, in_channels, pretrained, kernel=3, stride=1)
        net.maxpool = _nn.Identity()
    else:
        net.conv1 = _stem(net.conv1, in_channels, pretrained)
    net.fc = _nn.Linear(net.fc.in_features, num_classes)
    return net


def _no_resize():
    from torchvision.models.detection.transform import GeneralizedRCNNTransform

    class EventTransform(GeneralizedRCNNTransform):
        def resize(self, image, target=None):
            return image, target

        def normalize(self, image):
            return super().normalize(image.float())

    return EventTransform


def detector(num_classes, in_channels, *, backbone="resnet34", pretrained=True, weights=None, score_thresh=0.05, **kwargs):
    from torchvision.models.detection import FCOS
    from torchvision.models.detection.backbone_utils import _resnet_fpn_extractor
    from torchvision.ops.feature_pyramid_network import LastLevelP6P7
    pretrained = pretrained and weights is None
    net = _resnet(backbone, pretrained)
    net.conv1 = _stem(net.conv1, in_channels, pretrained)
    out = 256
    body = _resnet_fpn_extractor(net, 5, returned_layers=[2, 3, 4], extra_blocks=LastLevelP6P7(out, out))
    model = FCOS(body, num_classes, score_thresh=score_thresh, image_mean=[0.0] * in_channels, image_std=[1.0] * in_channels, **kwargs)
    model.transform = _no_resize()(1, 1, [0.0] * in_channels, [1.0] * in_channels, size_divisible=32)
    if weights is not None:
        model.load_state_dict(_torch.load(_os.path.expanduser(_os.fspath(weights)), map_location="cpu", weights_only=True))
    return model


def _device(device):
    return _torch.device(device if device is not None else ("cuda" if _torch.cuda.is_available() else "cpu"))


def _move(target, device):
    return {k: v.to(device, non_blocking=True) for k, v in target.items()}


def _default_workers():
    if _sys.platform == "win32":
        return 0
    try:
        usable = len(_os.sched_getaffinity(0))
    except AttributeError:
        usable = _os.cpu_count() or 1
    return min(8, usable)


def fit(model, dataset, *, epochs=10, batch_size=32, lr=1e-3, weight_decay=1e-4, workers=None, device=None, amp=True, clip=10.0, log=None):
    from .torch import collate_detection
    device = _device(device)
    workers = _default_workers() if workers is None else workers
    detection = getattr(dataset, "detection", None)
    detection = isinstance(dataset[0][1], dict) if detection is None else detection
    loader = _torch.utils.data.DataLoader(dataset, batch_size, shuffle=not isinstance(dataset, _torch.utils.data.IterableDataset), drop_last=len(dataset) > batch_size, num_workers=workers,
                                          collate_fn=collate_detection if detection else None, pin_memory=device.type == "cuda",
                                          persistent_workers=workers > 0)
    model.to(device).train()
    opt = _torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = _torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * len(loader), pct_start=0.1)
    log = log or (lambda msg: print(msg, file=_sys.stderr, flush=True))
    name = _torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    settings = getattr(dataset, "input", None)
    if settings is not None:
        model.input = settings
    log(f"fit: {len(dataset)} samples on {device} ({name}), {workers} loader workers, amp={amp and device.type == 'cuda'}" + (f", {settings}" if settings is not None else ""))
    t0 = _time.time()
    for epoch in range(epochs):
        total, steps = 0.0, 0
        for x, y in loader:
            with _torch.autocast(device.type, dtype=_torch.bfloat16, enabled=amp and device.type == "cuda"):
                if detection:
                    loss = sum(model([i.to(device, non_blocking=True) for i in x], [_move(t, device) for t in y]).values())
                else:
                    loss = _nn.functional.cross_entropy(model(x.to(device, non_blocking=True)), y.to(device, non_blocking=True))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            _nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()
            sched.step()
            total += float(loss.detach())
            steps += 1
        log(f"epoch {epoch + 1}/{epochs}: loss {total / max(steps, 1):.4f}, {_time.time() - t0:.0f}s")
    return model.eval()


def _auto_downsample(source, longest=640):
    from . import _native
    from ._datasets_torch import _DATASETS, _fred, _prophesee
    from ._profiles import _hdf5_from_h5py
    _hdf5_from_h5py()
    spec = _DATASETS.get(source)
    found = spec.pairs("train") if spec is not None else _prophesee(source)[0] or _fred(source)[0]
    if not found:
        return 1
    w, h = (spec.geometry if spec is not None else None) or _native.open(found[0][0]).geometry
    return max(1, -(-max(int(w), int(h)) // longest))


def _public(name, cache, parts):
    from . import datasets
    from ._datasets_torch import _DATASETS
    folders = {}
    for split, registered in zip(("train", "test"), _DATASETS[name].remote):
        got = datasets.fetch_all(name, registered, cache, download=True, limit=parts)
        if len(got) == 1 and _os.path.isdir(got[0]["path"]):
            folders[split] = _os.fspath(got[0]["path"])
            continue
        folders[split] = _os.path.join(datasets._root(cache), name, split)
        for g in got:
            datasets._unpack(_os.fspath(g["path"]), g["sha256"], folders[split])
    return folders


class _Live(_torch.utils.data.IterableDataset):
    detection = True

    def __init__(self, uri, labels=None, *, geometry=None, window_us=None, bins=None, preset=None, downsample=None, every=1, delta_t=10_000,
                 input=None, layout="prophesee", split="train", filter="rvt", speed=None):
        from types import SimpleNamespace
        from . import _native as _n
        from ._datasets_torch import _DATASETS, Detection
        from .input import settings
        scheme, target = uri.split(":", 1)
        target = _os.path.expanduser(target)
        uri = f"{scheme}:{target}"
        if labels is None:
            stem = next((target[:-len(s)] for s in (".raw", ".dat", ".h5", ".hdf5") if target.endswith(s)), None)
            labels = stem + "_bbox.npy" if stem and _os.path.isfile(stem + "_bbox.npy") else None
        if labels is None:
            raise ValueError(f"{uri}: a live source needs labels=<path to a _bbox.npy>; a replay finds <stem>_bbox.npy beside its file")
        if geometry is None:
            geometry = tuple(int(v) for v in _n.open(target).geometry)
        self.input = settings(input, window_us, bins, preset, downsample or (None if input is not None else max(1, -(-max(geometry) // 640))))
        self.uri, self.window_us, self.delta_t, self.speed = uri, self.input.window_us, int(delta_t), speed
        self.source_geometry, self.downsample = tuple(geometry), self.input.downsample
        rule = SimpleNamespace(every=every, filter=filter, split=split, downsample=self.downsample)
        self.ends, self.targets = Detection._labels(rule, _DATASETS[layout].labels(_os.path.expanduser(_os.fspath(labels))), geometry)
        self.geometry = self.input.output(geometry)
        self.in_channels = self.input.channels
        self.num_classes = int(max([int(c.max()) for _, c in self.targets if len(c)], default=0)) + 1

    def __len__(self):
        return self.input.scored(self.ends)

    def windows(self, input=None):
        import numpy as np
        from . import open as _open
        use = self.input if input is None else input
        targets = [{"boxes": _torch.from_numpy(np.array(b, np.float32)), "labels": _torch.from_numpy(np.array(c, np.int64))} for b, c in self.targets]
        cam = _open(self.uri, **({} if self.speed is None else {"speed": self.speed}))

        def blocks():
            for blk in cam.stream(delta_t=self.delta_t):
                ev = np.asarray(blk)
                if len(ev):
                    yield ev

        try:
            yield from use.labelled(blocks(), self.source_geometry, self.ends, targets, sequence=self.uri)
        finally:
            cam.stop()

    def __iter__(self):
        self.input._per_label()
        for w in self.windows():
            if w.targets:
                yield w.tensor, w.targets[0]


class _Streams(_torch.utils.data.IterableDataset):
    detection = True

    def __init__(self, streams):
        self.streams = list(streams)
        self.input = self.streams[0].input

    def __len__(self):
        return sum(len(s) for s in self.streams)

    def windows(self, input=None):
        for s in self.streams:
            yield from s.windows(input)

    def __iter__(self):
        for s in self.streams:
            yield from s


def _settings(input, representation, window_us, downsample):
    from .input import NATIVE, Input
    if input is not None:
        if representation is not None or window_us is not None or downsample is not None:
            raise ValueError("pass input= or representation=/window_us=/downsample=, not both")
        return input
    return Input(representation or NATIVE, window_us or 50_000, downsample or 1)


def _save(model, out, settings, backbone, num_classes, dataset):
    out = _os.path.abspath(_os.path.expanduser(_os.fspath(out)))
    _os.makedirs(out, exist_ok=True)
    checkpoint = _os.path.join(out, "detector.pt")
    _torch.save(model.state_dict(), checkpoint)
    settings.save(checkpoint, backbone=backbone, num_classes=num_classes, dataset=dataset)
    return checkpoint


def load(checkpoint, *, device=None, rvt_root=None):
    from .input import read_settings
    checkpoint = _os.path.expanduser(_os.fspath(checkpoint))
    settings, meta = read_settings(checkpoint)
    if meta.get("model") == "rvt":
        return rvt(checkpoint, variant=meta["variant"], dataset=meta["dataset"], geometry=meta["geometry"], classes=meta["classes"], input=settings, rvt_root=rvt_root, device=device)
    model = detector(meta["num_classes"], settings.channels, backbone=meta["backbone"], weights=checkpoint)
    model.input, model.packages = settings, meta.get("packages", {})
    model.checkpoint, model.settings_from_file = checkpoint, True
    model = model.to(_device(device)).eval()
    from ._live import live
    model.live = _types.MethodType(live, model)
    return model


def _loaded(model, device):
    return model if isinstance(model, _nn.Module) or hasattr(model, "predictions") else load(model, device=device)


def _sample_based(name):
    from .datasets import profile as _profile, profiles
    return name.lower() in profiles() and (_profile(name.lower(), "v1").get("detection") or {}).get("layout") == "yolo_frames"


def score(model, dataset=None, *, split="test", every=1, batch_size=32, workers=None, device=None, recordings=None):
    from . import metrics
    from ._datasets_torch import Detection
    from ._profiles import load as _load
    from .input import _DATASETS, _missing
    model = _loaded(model, device)
    if getattr(model, "bundle", None) is not None:
        from ._bundles import score as _score_bundle
        return _score_bundle(model, dataset, recordings=recordings)
    if isinstance(dataset, (str, _os.PathLike)):
        name = _os.fspath(dataset)
        need = getattr(model, "packages", {}).get("dataset")
        if need and need["name"] == name.lower() and name.lower() not in _DATASETS and not _os.path.exists(_os.path.expanduser(name)):
            raise ValueError(f"dataset {name!r}: {_missing('dataset', need)}")
        build = _load if _sample_based(name) else Detection
        ds = build(name, split=split, input=model.input, every=every)
    else:
        ds = dataset
    result = metrics.detection_map(model, ds, batch_size=batch_size, workers=workers, device=device)
    result.update(split=split, windows=len(ds), input=model.input.to_dict())
    return result


def score_live(model, source, *, labels=None, layout="prophesee", split="test", every=1, speed=0.0, batch_size=8, device=None, log=None):
    from . import metrics
    from ._datasets_torch import Detection
    model = _loaded(model, device)
    settings = model.input
    log = log or (lambda msg: print(msg, file=_sys.stderr, flush=True))
    name = source if isinstance(source, Detection) else _os.fspath(source)
    if isinstance(name, str) and name.startswith(("replay:", "camera:")):
        streams = [_Live(name, labels, input=settings, layout=layout, every=every, split=split, filter=None, speed=speed)]
    else:
        ds = name if isinstance(name, Detection) else Detection(name, split=split, input=settings, every=every)
        streams = [_Live("replay:" + e, l, input=settings, layout=ds.layout, geometry=ds.source_geometry, every=ds.every, split=split, filter=ds.filter, speed=speed) for e, l in ds.pairs]
    stream = _Streams(streams)
    windows = len(stream)
    log(f"live: {windows} labelled windows from {[s.uri for s in streams]} at speed {speed}, {settings}")
    result = metrics.detection_map(model, stream, batch_size=batch_size, workers=0, device=device)
    result.update(split=split, windows=windows, speed=speed, input=settings.to_dict())
    return result


def experiment(root, *, epochs=None, batch_size=32, every=5, test_every=1, downsample=None, backbone="resnet34", out=None,
               workers=None, device=None, log=None, cache=None, parts=None, labels=None, test=None, input=None, representation=None, window_us=None, live=False, model="fcos", **fit_kwargs):
    import json
    from . import metrics
    from ._datasets_torch import _DATASETS, Detection
    from ._profiles import load as _load
    from .input import Input
    name = _os.fspath(root)
    settings = _settings(input, representation, window_us, downsample)
    if model == "rvt":
        from ._rvt_finetune import finetune
        chosen = any(v is not None for v in (input, representation, window_us, downsample))
        return finetune(name.lower(), input=settings if chosen else None, batch_size=batch_size, out=out, workers=6 if workers is None else workers, device=device, log=log, **fit_kwargs)
    if name.startswith(("replay:", "camera:")):
        return _experiment_live(name, epochs=epochs or 1, batch_size=batch_size, every=every, test_every=test_every, downsample=downsample if input is None else settings.downsample,
                                backbone=backbone, out=out, device=device, log=log, labels=labels, test=test, settings=settings, **fit_kwargs)
    epochs = epochs or 6
    root = _os.path.expanduser(name)
    known = _DATASETS.get(name.lower())
    samples = not _os.path.exists(root) and known is None and _sample_based(name)
    if samples and live:
        raise ValueError(f"{name}: one events file per label, so there is no recording to replay; live=True does not apply")
    if samples:
        folders = {}
    elif not _os.path.exists(root) and known is not None and known.splits:
        folders = {"train": name.lower(), "test": name.lower()}
    elif not _os.path.exists(root) and known is not None and known.remote:
        folders = _public(name.lower(), cache, parts)
    elif not _os.path.exists(root) and _os.sep not in name and "/" not in name:
        names = sorted(k for k, v in _DATASETS.items() if v.splits or v.remote)
        raise ValueError(f"{name!r} is neither a folder nor a detection dataset name; names: {names}")
    else:
        folders = {s: _os.path.join(root, s) for s in ("train", "test")}
    missing = [s for s, p in folders.items() if not _os.path.isdir(p) and p not in _DATASETS]
    if missing:
        raise FileNotFoundError(f"{root}: experiment needs the dataset's train/ and test/ split folders; missing {missing}")
    if downsample is None and input is None and not samples:
        settings = Input.from_dict({**settings.to_dict(), "downsample": _auto_downsample(folders["train"])})
    if samples:
        train, test = _load(name, "train", input=settings, every=every, cache=cache), _load(name, "test", input=settings, every=test_every, cache=cache)
    else:
        train = Detection(folders["train"], input=settings, every=every)
        test = Detection(folders["test"], split="test", num_classes=train.num_classes, input=settings, every=test_every)
    model = detector(train.num_classes, train.in_channels, backbone=backbone)
    fit(model, train, epochs=epochs, batch_size=batch_size, workers=workers, device=device, log=log, **fit_kwargs)
    checkpoint = _save(model, out or f"experiment_{_os.path.basename(_os.path.normpath(name))}", settings, backbone, train.num_classes, name)
    result = metrics.detection_map(model, test, batch_size=batch_size, workers=workers, device=device)
    result.update(split="test", checkpoint=checkpoint, num_classes=train.num_classes, downsample=settings.downsample,
                  train_windows=len(train), test_windows=len(test), epochs=epochs, input=settings.to_dict())
    if live:
        result["live"] = score_live(model, test, device=device, log=log)
    with open(_os.path.join(_os.path.dirname(checkpoint), "result.json"), "w") as f:
        json.dump(result, f, indent=1)
    return result


def _experiment_live(uri, *, epochs, batch_size, every, test_every, downsample, backbone, out, device, log, labels, test, settings, **fit_kwargs):
    import json
    from . import metrics
    from ._datasets_torch import Detection
    from .input import Input
    if downsample is None:
        geometry = _Live(uri, labels, every=every, input=settings).source_geometry
        settings = Input.from_dict({**settings.to_dict(), "downsample": max(1, -(-max(geometry) // 640))})
    train = _Live(uri, labels, input=settings, every=every)
    tests = None
    if test is not None:
        tests = Detection(_os.path.expanduser(_os.fspath(test)), split="test", num_classes=train.num_classes, input=settings, every=test_every)
    model = detector(train.num_classes, train.in_channels, backbone=backbone)
    fit(model, train, epochs=epochs, batch_size=batch_size, workers=0, device=device, log=log, **fit_kwargs)
    checkpoint = _save(model, out or "experiment_live", settings, backbone, train.num_classes, uri)
    result = metrics.detection_map(model, tests, batch_size=batch_size, workers=0, device=device) if tests is not None else {}
    result.update(source=uri, split="test" if tests is not None else None, checkpoint=checkpoint, num_classes=train.num_classes,
                  downsample=train.downsample, train_windows=len(train), test_windows=len(tests) if tests is not None else 0, epochs=epochs, input=settings.to_dict())
    with open(_os.path.join(_os.path.dirname(checkpoint), "result.json"), "w") as f:
        json.dump(result, f, indent=1)
    return result


def pretrained(name, *, path=None, device=None):
    from ._bundles import pretrained as _pretrained
    return _pretrained(name, path=path, device=device)


def rvt(checkpoint=None, *, variant="base", dataset="gen1", **kwargs):
    from .rvt import RVT
    return RVT(checkpoint, variant=variant, dataset=dataset, **kwargs)
