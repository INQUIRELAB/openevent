import glob as _glob
import hashlib as _hashlib
import json as _json
import os as _os
import sys as _sys
import time as _time
import zipfile as _zipfile

import numpy as _np
try:
    import torch as _torch
except ImportError as error:
    raise ImportError("event_vision_sdk.datasets.Detection and NMNIST needs PyTorch, which is not installed. Install it with: pip install 'event-vision-sdk[train]' (on a machine without a GPU, first run: pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu)") from error

from . import _native as _n
from . import read as _read
from .input import _DATASETS, Window, settings
from .input import register as _register
from .datasets import _root
from .datasets import fetch as _fetch

_EVENT_SUFFIXES = ("_td.dat.h5", "_td.h5", "_td.dat", ".raw", ".dat", ".h5", ".hdf5")


def cache_dir(cache=None):
    if cache is not None:
        return _os.path.expanduser(_os.fspath(cache))
    return _os.environ.get("EVENT_VISION_SDK_CACHE") or _os.path.join(_os.path.expanduser("~"), ".cache", "event-vision-sdk", "tensors")


def _key(*parts):
    return _hashlib.sha256(_json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:20]


def _stamp(path):
    st = _os.stat(path)
    return [_os.path.abspath(path), st.st_size, st.st_mtime_ns]


def _commit(tmp, path):
    _os.replace(tmp, path)
    return _np.load(path, mmap_mode="r")


def _log(msg):
    print(f"event_vision_sdk: {msg}", file=_sys.stderr, flush=True)


def _verified_zip(root, split, download, cache):
    marker = _os.path.join(cache, "n-mnist", f"{split}.verified.json")
    try:
        with open(marker) as f:
            known = _json.load(f)
        if known["root"] == root and _stamp(known["path"]) == known["stamp"]:
            return known["path"]
    except (OSError, ValueError, KeyError, TypeError):
        pass
    try:
        path = _os.fspath(_fetch("n-mnist", split, root, download=download)["path"])
    except ValueError as err:
        expected = _os.path.join(_root(root), "n-mnist", f"{split}.zip")
        if _os.path.exists(expected):
            raise
        raise ValueError(f"{err}. Expected layout: <root>/n-mnist/train.zip and <root>/n-mnist/test.zip, with the folder named exactly 'n-mnist' (looked for {expected})") from None
    _os.makedirs(_os.path.dirname(marker), exist_ok=True)
    tmp = f"{marker}.{_os.getpid()}.tmp"
    with open(tmp, "w") as f:
        _json.dump({"root": root, "path": path, "stamp": _stamp(path)}, f)
    _os.replace(tmp, marker)
    return path


class NMNIST(_torch.utils.data.Dataset):
    geometry = (34, 34)
    num_classes = 10

    def __init__(self, root=None, split="train", download=False, representation=None, *, transform=None, cache=None, **params):
        if split not in ("train", "test"):
            raise ValueError(f"split must be 'train' or 'test', not {split!r}")
        if transform is not None and (representation is not None or params):
            raise ValueError("NMNIST takes representation= or transform=, not both")
        representation = "count_image" if representation is None and transform is None else representation
        root = _os.path.expanduser(_os.fspath(root)) if root is not None else None
        cache = cache_dir(cache)
        self.zip = _verified_zip(root, split, download, cache)
        self.split = split
        self.representation = representation
        self.params = params
        self.files, self.labels = self._extract(_os.path.join(cache, "n-mnist", split))
        self.transform = transform
        if transform is not None:
            self.tensors, self.in_channels = None, None
            return
        name = representation if isinstance(representation, str) else f"{representation.kind}:{sorted(representation.params.items())}"
        key = _key("nmnist", _stamp(self.zip), name, sorted(params.items()))
        path = _os.path.join(cache, f"nmnist_{split}_{key}.npy")
        self.tensors = _np.load(path, mmap_mode="r") if _os.path.exists(path) else self._build(path)
        self.in_channels = int(self.tensors.shape[1])

    def _extract(self, out):
        done = _os.path.join(out, ".complete")
        if not _os.path.exists(done):
            t0 = _time.time()
            with _zipfile.ZipFile(self.zip) as z:
                z.extractall(out)
            with open(done, "w") as f:
                f.write(self.zip)
            _log(f"extracted {self.zip} to {out} in {_time.time() - t0:.1f}s")
        files = sorted(_glob.glob(_os.path.join(out, "*", "[0-9]", "*.bin")))
        if not files:
            raise FileNotFoundError(f"{out}: no <digit>/*.bin files after extracting {self.zip}")
        return files, _np.array([int(_os.path.basename(_os.path.dirname(f))) for f in files], _np.int64)

    def _one(self, path):
        events = _read(path, format="nmnist")
        if isinstance(self.representation, str):
            return _n.represent(events, self.representation, geometry=self.geometry, **self.params)
        return _np.asarray(self.representation(events))

    def _build(self, path):
        t0 = _time.time()
        first = _np.asarray(self._one(self.files[0]), _np.float32)
        _os.makedirs(_os.path.dirname(path), exist_ok=True)
        tmp = f"{path}.{_os.getpid()}.tmp.npy"
        out = _np.lib.format.open_memmap(tmp, "w+", _np.float32, (len(self.files),) + first.shape)
        out[0] = first
        for i in range(1, len(self.files)):
            out[i] = self._one(self.files[i])
        out.flush()
        del out
        _log(f"built {len(self.files)} N-MNIST {self.split} tensors in {_time.time() - t0:.1f}s: {path}")
        return _commit(tmp, path)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        if self.transform is not None:
            return self.transform(_read(self.files[index], format="nmnist")), int(self.labels[index])
        return _torch.from_numpy(_np.array(self.tensors[index])), int(self.labels[index])


def _prophesee(root):
    found, skipped = [], []
    for labels in sorted(_glob.glob(_os.path.join(root, "*_bbox.npy"))):
        stem = labels[:-len("_bbox.npy")]
        events = next((stem + s for s in _EVENT_SUFFIXES if _os.path.isfile(stem + s)), None)
        (found if events else skipped).append((events, labels) if events else labels)
    return found, skipped


def _fred(root):
    found, skipped = [], []
    for coords in sorted(_glob.glob(_os.path.join(root, "*", "coordinates.txt")), key=lambda p: (len(p), p)):
        events = _os.path.join(_os.path.dirname(coords), "Event", "events.hdf5")
        (found if _os.path.isfile(events) else skipped).append((events, coords) if _os.path.isfile(events) else coords)
    return found, skipped


def _dsec(root):
    found, skipped = [], []
    for labels in sorted(_glob.glob(_os.path.join(root, "*", "object_detections", "left", "tracks.npy"))):
        events = _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.dirname(labels))), "events", "left", "events.h5")
        (found if _os.path.isfile(events) else skipped).append((events, labels) if _os.path.isfile(events) else labels)
    return found, skipped


def _load_prophesee(path):
    b = _np.load(path)
    boxes = _np.stack([b["x"], b["y"], b["x"] + b["w"], b["y"] + b["h"]], 1).astype(_np.float32)
    return b["t" if "t" in b.dtype.names else "ts"].astype(_np.int64), boxes, b["class_id"].astype(_np.int64)


def _load_fred(path):
    t, boxes = [], []
    with open(path) as f:
        for line in f:
            if line.strip():
                stamp, rest = line.split(":", 1)
                t.append(round(float(stamp) * 1e6))
                boxes.append([float(v) for v in rest.split(",")[:4]])
    boxes = _np.asarray(boxes, _np.float32).reshape(-1, 4)
    boxes = _np.concatenate([_np.minimum(boxes[:, :2], boxes[:, 2:]), _np.maximum(boxes[:, :2], boxes[:, 2:])], 1)
    return _np.asarray(t, _np.int64), boxes, _np.zeros(len(t), _np.int64)


def _load_ebbinnot(path):
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                rows.append([int(v) for v in line.rstrip(",").split(",")[:7]])
    a = _np.asarray(rows, _np.int64).reshape(-1, 7)
    c = a[:, 1:5].astype(_np.float32)
    boxes = _np.stack([c[:, 0] - c[:, 2] / 2, c[:, 1] - c[:, 3] / 2, c[:, 0] + c[:, 2] / 2, c[:, 1] + c[:, 3] / 2], 1)
    return a[:, 0] - 1_000_000, boxes, a[:, 6] - 1


_register("prophesee", labels=_load_prophesee, filter="rvt")
_register("ebbinnot", labels=_load_ebbinnot, filter="rvt")
_register("fred", labels=_load_fred, filter="rvt", remote=("train", "test"))
_register("gen1", labels=_load_prophesee, filter="rvt", remote=("train", "test"))
_register("1mpx", labels=_load_prophesee, filter="rvt", remote=("train", "test"))
_register("etram", labels=_load_prophesee, filter="rvt", remote=("raw-train", "raw-test"))


def rvt_filter(boxes, labels, geometry, train):
    w, h = geometry
    b = boxes.copy()
    b[:, [0, 2]] = b[:, [0, 2]].clip(0, w - 1)
    b[:, [1, 3]] = b[:, [1, 3]].clip(0, h - 1)
    bw, bh = b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]
    keep = (bw > 0) & (bh > 0)
    if w < 640:
        keep &= (bw ** 2 + bh ** 2 >= 30 ** 2) & (bw >= 10) & (bh >= 10)
    else:
        keep &= (bw >= 5) & (bh >= 5)
    if train:
        keep &= bw <= (9 * w) // 10
    return b[keep], labels[keep]


class Detection(_torch.utils.data.Dataset):
    def __new__(cls, *args, **kwargs):
        if cls is Detection and (args or kwargs.get("root") is not None or kwargs.get("pairs") is not None) and kwargs.get("cache") in (None, False):
            cls = StreamedDetection
        return super().__new__(cls)

    def __init__(self, root=None, *, split="train", window_us=None, bins=None, preset=None, downsample=None, every=1,
                 filter="rvt", num_classes=None, cache=None, open_kwargs=None, shuffle=None, shuffle_buffer=64, pairs=None, layout=None, input=None, geometry=None):
        name = _os.fspath(root).lower() if root is not None else None
        if pairs is None and name in _DATASETS and _DATASETS[name].splits and not _os.path.exists(_os.path.expanduser(_os.fspath(root))):
            spec = _DATASETS[name]
            pairs, layout, root = spec.pairs(split), name, None
            filter = spec.filter if filter == "rvt" else filter
            num_classes = spec.num_classes if num_classes is None else num_classes
            geometry = spec.geometry if geometry is None else geometry
            open_kwargs = spec.open_kwargs if open_kwargs is None else open_kwargs
        if (root is None) == (pairs is None):
            raise ValueError("pass root (a folder to scan) or pairs (a list of (recording, labels) paths), not both")
        from ._profiles import _hdf5_from_h5py
        _hdf5_from_h5py()
        self.root = _os.path.expanduser(_os.fspath(root)) if root is not None else None
        if (downsample is not None and downsample < 1) or every < 1:
            raise ValueError("downsample and every must be positive integers")
        self.input = settings(input, window_us, bins, preset, downsample)
        self.split, self.window_us, self.bins, self.preset = split, self.input.window_us, self.input.params.get("bins"), self.input.params.get("preset")
        self.downsample, self.every, self.filter = self.input.downsample, int(every), filter
        self.source_geometry = None if geometry is None else tuple(geometry)
        self.open_kwargs = dict(open_kwargs or {})
        self.shuffle = split == "train" if shuffle is None else bool(shuffle)
        self.shuffle_buffer = max(1, int(shuffle_buffer))
        if pairs is not None:
            if layout not in _DATASETS:
                raise ValueError(f"layout must be one of {sorted(_DATASETS)}, not {layout!r}")
            found, skipped, loader = [tuple(map(_os.fspath, p)) for p in pairs], [], _DATASETS[layout].labels
            if not found:
                raise FileNotFoundError("pairs is empty: pass at least one (recording, labels) pair")
        else:
            found, skipped = _prophesee(self.root)
            loader = _load_prophesee
        if not found:
            found, skipped = _fred(self.root)
            loader = _load_fred
        if not found:
            found, skipped = _dsec(self.root)
            loader = _load_prophesee
        if not found:
            subs = sorted(d for d in _os.listdir(self.root) if _glob.glob(_os.path.join(self.root, d, "*_bbox.npy"))) if _os.path.isdir(self.root) else []
            hint = f"; labelled recordings are in subfolders {subs}: pass one of them as root, for example {_os.path.join(self.root, subs[0])!r}" if subs else ""
            raise FileNotFoundError(f"{self.root}: no <name>_bbox.npy beside a .raw/.dat/_td.dat/_td.h5 recording, and no <sequence>/Event/events.hdf5 with <sequence>/coordinates.txt{hint}")
        self.layout = layout if pairs is not None else "prophesee" if loader is _load_prophesee else "fred"
        self.skipped, self.pairs = skipped, []
        self.cache = None if cache is None or cache is False else cache_dir(None if cache is True else cache)
        if self.cache is not None:
            _os.makedirs(self.cache, exist_ok=True)
        self.recordings, self.targets, self.ends, self.tensors, self._pending, offsets = [], [], [], [], [], [0]
        highest, output = -1, None
        for events, labels in found:
            rec = _n.open(events, **self.open_kwargs)
            loaded = loader(labels)
            if loader is _load_ebbinnot:
                t0 = int(_np.asarray(next(iter(rec.stream(n_events=1))))["t"][0])
                keep = (loaded[0] >= 0) & (loaded[0] <= int(rec.duration))
                if keep.mean() < 0.9:
                    _log(f"skipped {labels}: {int((~keep).sum())} of {len(keep)} label times lie outside the recording's {int(rec.duration)} us")
                    self.skipped.append(labels)
                    continue
                loaded = (loaded[0][keep] + t0, loaded[1][keep], loaded[2][keep])
            source = self.source_geometry or rec.geometry
            ends, targets = self._labels(loaded, source)
            if not len(ends):
                self.skipped.append(labels)
                continue
            highest = max([highest] + [int(t[1].max()) for t in targets if len(t[1])])
            if self.cache is not None:
                key = _key("detection", _stamp(events), _stamp(labels), *self.input.cache_key(), ends.tolist())
                path = _os.path.join(self.cache, f"det_{_os.path.basename(events)}_{key}.npy")
                self.tensors.append(_np.load(path, mmap_mode="r") if _os.path.exists(path) else None)
                self._pending.append(path)
            output = output or self.input.output(source)
            self.pairs.append((events, labels))
            self.recordings.append(events)
            self.targets.append(targets)
            self.ends.append(ends)
            offsets.append(offsets[-1] + len(ends))
        if not self.recordings:
            raise ValueError(f"{self.root}: every recording lost all its labels to the filter")
        self.offsets = _np.asarray(offsets, _np.int64)
        self.num_classes = int(num_classes) if num_classes is not None else highest + 1
        self.in_channels, self.geometry = self.input.channels, output

    def _labels(self, loaded, geometry):
        t, boxes, labels = loaded
        order = _np.argsort(t, kind="stable")
        t, boxes, labels = t[order], boxes[order], labels[order]
        times, starts = _np.unique(t, return_index=True)
        bounds = list(starts) + [len(t)]
        ends, targets = [], []
        for i in range(0, len(times), self.every):
            b, c = boxes[bounds[i]:bounds[i + 1]], labels[bounds[i]:bounds[i + 1]]
            if self.filter == "rvt":
                b, c = rvt_filter(b, c, geometry, self.split == "train")
            if len(b):
                ends.append(times[i])
                targets.append((b / self.downsample, c))
        return _np.asarray(ends, _np.int64), targets

    def _build(self, rec, ends, path):
        t0 = _time.time()
        source = self.source_geometry or rec.geometry
        g = self.input.output(source)
        hist = self.input.builder(source, ends)
        _os.makedirs(_os.path.dirname(path), exist_ok=True)
        tmp = f"{path}.{_os.getpid()}.tmp.npy"
        out = _np.lib.format.open_memmap(tmp, "w+", self.input.dtype, (len(ends), self.in_channels, g[1], g[0]))
        k = 0
        for blk in rec.stream(layout="soa", coalesce=True):
            part = hist.push(blk)
            out[k:k + len(part)] = part
            k += len(part)
            if k == len(ends):
                break
        part = hist.finish() if k < len(ends) else part[:0]
        out[k:k + len(part)] = part
        k += len(part)
        if k != len(ends):
            raise RuntimeError(f"{rec.path}: {k} windows built for {len(ends)} label times")
        out.flush()
        del out
        _log(f"built {len(ends)} windows from {rec.path} in {_time.time() - t0:.1f}s")
        return _commit(tmp, path)

    def _reader(self, r, ends):
        return self.input.reader(_n.open(self.recordings[r], **self.open_kwargs), ends, self.source_geometry)

    def _target(self, r, k):
        boxes, labels = self.targets[r][k]
        return {"boxes": _torch.from_numpy(_np.array(boxes, _np.float32)), "labels": _torch.from_numpy(_np.array(labels, _np.int64))}

    def _sample(self, window, r, k):
        return window, self._target(r, k)

    def _built(self, r):
        for i in range(int(self.offsets[r]), int(self.offsets[r + 1])):
            yield self[i][0]

    def windows(self, input=None):
        use = self.input if input is None else input
        for r, path in enumerate(self.recordings):
            ends, targets = self.ends[r], [self._target(r, k) for k in range(len(self.ends[r]))]
            if use.anchor == "label" and use.matches(self.input) and len(use.plan(ends)) == len(ends):
                for k, tensor in enumerate(self._built(r)):
                    yield Window(tensor, int(ends[k]) - use.window_us, int(ends[k]), self.geometry, k == 0, path, (targets[k],))
                continue
            rec = _n.open(path, **self.open_kwargs)
            yield from use.labelled(rec.stream(layout="soa", coalesce=True), self.source_geometry or rec.geometry, ends, targets, sequence=path)

    def __len__(self):
        return int(self.offsets[-1]) if self.input.anchor != "rvt" else sum(self.input.scored(e) for e in self.ends)

    def __getitem__(self, index):
        self.input._per_label()
        if index < 0:
            index += len(self)
        r = int(_np.searchsorted(self.offsets, index, side="right")) - 1
        k = index - int(self.offsets[r])
        if self.cache is not None:
            if self.tensors[r] is None:
                path = self._pending[r]
                self.tensors[r] = _np.load(path, mmap_mode="r") if _os.path.exists(path) else self._build(_n.open(self.recordings[r], **self.open_kwargs), self.ends[r], path)
            return self._sample(_torch.from_numpy(_np.array(self.tensors[r][k])), r, k)
        out = _np.empty((1, self.in_channels, self.geometry[1], self.geometry[0]), self.input.dtype)
        self._fill(self._reader(r, self.ends[r][k:k + 1]), out, r)
        return self._sample(_torch.from_numpy(out[0]), r, k)

    def _fill(self, reader, out, r):
        got = reader.fill(out)
        if got != len(out):
            raise RuntimeError(f"{self.recordings[r]}: {got} windows built for {len(out)} label times")


class StreamedDetection(Detection, _torch.utils.data.IterableDataset):
    _epoch = 0

    def _plan(self):
        info = _torch.utils.data.get_worker_info()
        workers, me = (1, 0) if info is None else (info.num_workers, info.id)
        base = info.seed - info.id if info is not None else int(_torch.randint(0, 2 ** 62, ()))
        self._epoch += 1
        rng = _np.random.default_rng([base % 2 ** 62, self._epoch])
        sizes = _np.diff(self.offsets)
        order = rng.permutation(len(sizes)) if self.shuffle else _np.arange(len(sizes))
        load, mine = _np.zeros(workers, _np.int64), []
        for r in sorted(order, key=lambda r: -sizes[r]) if workers > 1 else order:
            w = int(_np.argmin(load))
            load[w] += sizes[r]
            if w == me:
                mine.append(int(r))
        return (mine if self.shuffle else sorted(mine)), rng

    def _built(self, r, buf=None):
        buf = _np.empty((16, self.in_channels, self.geometry[1], self.geometry[0]), self.input.dtype) if buf is None else buf
        reader, n = self._reader(r, self.ends[r]), len(self.ends[r])
        for a in range(0, n, len(buf)):
            part = buf[:min(len(buf), n - a)]
            self._fill(reader, part, r)
            for j in range(len(part)):
                yield _torch.from_numpy(part[j].copy())

    def __iter__(self):
        self.input._per_label()
        mine, rng = self._plan()
        if not self.shuffle:
            for r in mine:
                for k, tensor in enumerate(self._built(r)):
                    yield self._sample(tensor, r, k)
            return
        readers, left, done = {}, {r: len(self.ends[r]) for r in mine}, {r: 0 for r in mine}
        spare = _np.empty((1, self.in_channels, self.geometry[1], self.geometry[0]), self.input.dtype)
        pool = [None] * min(self.shuffle_buffer, sum(left.values()) or 1)

        def put(slot):
            live = [r for r in mine if left[r]]
            if not live:
                return False
            weights = _np.asarray([left[r] for r in live], _np.float64)
            r = live[int(rng.choice(len(live), p=weights / weights.sum()))]
            if r not in readers:
                readers[r] = self._built(r, spare)
            pool[slot] = next(readers[r]), r, done[r]
            done[r] += 1
            left[r] -= 1
            if not left[r]:
                del readers[r]
            return True

        full = [s for s in range(len(pool)) if put(s)]
        while full:
            i = int(rng.integers(len(full)))
            slot = full[i]
            sample = self._sample(*pool[slot])
            if not put(slot):
                full[i] = full[-1]
                full.pop()
            yield sample
