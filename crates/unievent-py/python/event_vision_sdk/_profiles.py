import copy as _copy
import glob as _glob
import importlib.util as _imputil
import io as _io
import json as _json
import os as _os
import re as _re
import shutil as _shutil
import struct as _struct
import tarfile as _tarfile
import zipfile as _zipfile

import numpy as _np
import torch as _torch

from . import _native as _n
from . import read as _read
from ._datasets_torch import NMNIST, Detection, _key, _log, _stamp, cache_dir
from .datasets import _root
from .input import _DATASETS, _REPRESENTATIONS, Input
from .datasets import profile as _profile
from .datasets import fetch_all as _fetch_all
from .torch import collate as _collate_events
from .torch import collate_detection as _collate_detection

_CALL = ("root", "download", "cache")


class DatasetUnavailable(LookupError):
    pass


def _merge(base, over, where=""):
    out = _copy.deepcopy(base)
    for k, v in over.items():
        if k not in out:
            raise TypeError(f"unknown override {where}{k!r}; profile keys: {sorted(out)}")
        out[k] = _merge(out[k], v, f"{where}{k}.") if isinstance(out[k], dict) and isinstance(v, dict) else v
    return out


def _natural(s):
    return [int(t) if t.isdigit() else t for t in _re.split(r"(\d+)", s)]


class _Archive:
    def __init__(self, path, out):
        self.path = _os.fspath(path)
        if _os.path.isdir(self.path):
            self.kind = "dir"
        elif _zipfile.is_zipfile(self.path):
            self.kind = "zip"
        elif self.path.endswith(".7z"):
            self.kind = "7z"
        elif self.path.endswith((".tar", ".tar.gz", ".tgz")) and _tarfile.is_tarfile(self.path):
            self.kind = "tar"
        else:
            self.kind = "file"
        self.out = _os.path.join(out, f"{_os.path.basename(self.path)}_{_key(_stamp(self.path))}")
        self._zip, self._pid, self._names = None, None, None

    def _z(self):
        if self._zip is None or self._pid != _os.getpid():
            self._zip, self._pid = _zipfile.ZipFile(self.path), _os.getpid()
        return self._zip

    def _untar(self):
        done = _os.path.join(self.out, ".complete")
        if not _os.path.exists(done):
            tmp = f"{self.out}.{_os.getpid()}.tmp"
            if self.kind == "7z":
                try:
                    import py7zr
                except ImportError as e:
                    raise ImportError(f"{self.path} is a 7z archive; reading it needs py7zr: pip install py7zr") from e
                with py7zr.SevenZipFile(self.path) as z:
                    z.extractall(tmp)
            else:
                with _tarfile.open(self.path) as t:
                    kw = {"filter": "data"} if hasattr(_tarfile, "data_filter") else {}
                    t.extractall(tmp, **kw)
            _os.makedirs(_os.path.dirname(self.out), exist_ok=True)
            if not _os.path.exists(done):
                if _os.path.isdir(self.out):
                    import shutil
                    shutil.rmtree(self.out)
                _os.replace(tmp, self.out)
                with open(done, "w") as f:
                    f.write(self.path)
            _log(f"extracted {self.path} to {self.out}")

    def members(self):
        if self._names is None:
            if self.kind == "zip":
                self._names = [n for n in self._z().namelist() if not n.endswith("/")]
            elif self.kind in ("tar", "7z"):
                self._untar()
                self._names = sorted(_os.path.relpath(_os.path.join(d, f), self.out).replace(_os.sep, "/")
                                     for d, _, fs in _os.walk(self.out) for f in fs if f != ".complete")
            elif self.kind == "dir":
                self._names = sorted(_os.path.relpath(_os.path.join(d, f), self.path).replace(_os.sep, "/")
                                     for d, _, fs in _os.walk(self.path, followlinks=True) for f in fs)
            else:
                self._names = [_os.path.basename(self.path)]
        return self._names

    def get(self, member):
        if self.kind == "file":
            return self.path
        if self.kind == "dir":
            return _os.path.join(self.path, *member.split("/"))
        dst = _os.path.join(self.out, *member.split("/"))
        if self.kind in ("tar", "7z"):
            self._untar()
            return dst
        if not _os.path.exists(dst):
            tmp = f"{self.out}.{_os.getpid()}.part"
            try:
                self._z().extract(member, tmp)
                _os.makedirs(_os.path.dirname(dst), exist_ok=True)
                _os.replace(_os.path.join(tmp, *member.split("/")), dst)
            finally:
                _shutil.rmtree(tmp, ignore_errors=True)
        return dst


def _verified(prof, rs, root, download, cache):
    rec = _os.path.join(cache_dir(cache), "verified", f"{prof['registry']}_{rs}_{_key(root)}.json")
    try:
        with open(rec, encoding="utf-8") as f:
            saved = _json.load(f)
        if saved and all(_stamp(s[0]) == s for s in saved):
            return [s[0] for s in saved]
    except (OSError, ValueError, TypeError, IndexError):
        pass
    paths = [f["path"] for f in _fetch_all(prof["registry"], rs, root, download=download)]
    _os.makedirs(_os.path.dirname(rec), exist_ok=True)
    tmp = f"{rec}.{_os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        _json.dump([_stamp(p) for p in paths], f)
    _os.replace(tmp, rec)
    return paths


def _archives(prof, regs, root, download, cache):
    out = _os.path.join(cache_dir(cache), "extracted", prof["name"])
    return [_Archive(p, out) for rs in regs for p in _verified(prof, rs, root, download, cache)]


def _decode(prof):
    return {k: tuple(v) if isinstance(v, list) else v for k, v in prof["decode"].items()}


def _read_events(path, decode):
    if "columns" in decode and str(path).endswith(".npy"):
        a = _np.load(path)
        if a.dtype.kind in "iu":
            c = {k: a[:, i] for i, k in enumerate(decode["columns"])}
            return _n.Events.from_arrays(c["x"], c["y"], c["p"], c["t"], geometry=decode.get("geometry"), time_unit=decode.get("time_unit", "us"))
        return _read(path, **decode)
    if "columns" in decode and str(path).endswith((".h5", ".hdf5")):
        import h5py
        with h5py.File(path, "r") as f:
            a = f[decode.get("stream", "events")][...]
        c = {k: a[:, i] for i, k in enumerate(decode["columns"])}
        return _n.Events.from_arrays(c["x"], c["y"], c["p"], c["t"], geometry=decode.get("geometry"), time_unit=decode.get("time_unit", "us"))
    return _read(path, **decode)


def _split(prof, split):
    if split not in prof["splits"]:
        raise ValueError(f"{prof['name']}: split must be one of {sorted(prof['splits'])}, not {split!r}")
    return prof["splits"][split]


def _matches(prof, sp):
    pat = _re.compile(sp.get("member", prof["labels"].get("member", ".*")))
    where = sp.get("where") or {}

    def ok(m):
        g = pat.fullmatch(m)
        if g is None:
            return None
        for name, (lo, hi) in where.items():
            v = int(g.group(name))
            if v < lo or v > hi:
                return None
        return g
    return ok


def _representation(rep, prof):
    if rep is None:
        rep = prof["representation"]
    if rep in ("events", False) or rep == {"kind": "events"}:
        return None
    if isinstance(rep, str):
        return {"kind": rep, "params": {}}
    if isinstance(rep, dict):
        return {"kind": rep["kind"], "params": dict(rep.get("params", {}))}
    return {"kind": rep, "params": {}}


_UNDECLARED = {(1 << 14, 1 << 14), (1 << 15, 1 << 15), (2048, 2048)}


def _fit(events, geometry):
    g = tuple(events.geometry)
    if geometry is None or g == tuple(geometry) or g not in _UNDECLARED:
        return events
    w, h = geometry
    if len(events) and (int(events.x.max()) >= w or int(events.y.max()) >= h):
        raise ValueError(f"events reach x {int(events.x.max())}, y {int(events.y.max())}, outside the profile geometry {tuple(geometry)}")
    return _n.Events.from_records(events.records, geometry=tuple(geometry), time_unit=events.time_unit)


def _tensor(events, rep, geometry):
    kind = rep["kind"]
    if callable(kind):
        return _torch.as_tensor(_np.asarray(kind(events)))
    events = _fit(events, geometry)
    g = tuple(geometry) if geometry else tuple(events.geometry)
    if kind in _REPRESENTATIONS:
        t = _np.asarray(events.t)
        span = int(t.max()) - int(t.min()) + 1 if len(t) else 1
        return Input(kind, **{"window_us": span, **rep["params"]}).whole(events, g)
    return _torch.from_numpy(_np.asarray(_n.represent(events, kind, geometry=g, **rep["params"]), _np.float32))


def collate(batch):
    if not batch:
        raise ValueError("collate: empty batch")
    x, y = batch[0]
    if isinstance(y, dict) and "boxes" in y:
        return _collate_detection(batch)
    xs, ys = [b[0] for b in batch], [b[1] for b in batch]
    if isinstance(x, _torch.Tensor) and all(i.shape == x.shape for i in xs):
        xs = _torch.stack(xs)
    else:
        xs = _collate_events(xs)
    try:
        ys = _torch.utils.data.default_collate(ys)
    except (TypeError, RuntimeError):
        pass
    return xs, ys


class _Base(_torch.utils.data.Dataset):
    collate_fn = staticmethod(collate)

    def _setup(self, prof, split):
        self.profile, self.split, self.name = prof, split, prof["name"]
        self.geometry = tuple(prof["geometry"]["value"]) if prof["geometry"].get("value") else None
        self.classes = list(prof["labels"].get("classes") or [])
        self.decode = _decode(prof)


def _listing(prof, sp, archives, root, download, cache):
    lst = sp.get("list")
    if not lst:
        return None
    if lst.get("registry"):
        path = next(p for p in _verified(prof, lst["registry"], root, download, cache) if _os.fspath(p).endswith(lst["file"]))
    else:
        path = next(arc.get(lst["member"]) for arc in archives if lst["member"] in arc.members())
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            name, label = line.rsplit(None, 1) if lst.get("label_column") else (line, None)
            out[_list_key(lst, name.replace("\\", "/").rsplit("/", 1)[-1])] = label
    return out


def _list_key(lst, base):
    if not lst.get("key"):
        return base
    g = _re.search(lst["key"], base)
    if g is None:
        raise ValueError(f"list key {lst['key']!r} does not match {base!r}")
    return g.group(1)


class Classification(_Base):
    def __init__(self, prof, split, representation, root, download, cache):
        self._setup(prof, split)
        sp = _split(prof, split)
        self.representation = representation
        self.archives = _archives(prof, sp["registry"], root, download, cache)
        index = {c: i for i, c in enumerate(self.classes)}
        ok = _matches(prof, sp)
        listed = _listing(prof, sp, self.archives, root, download, cache)
        samples = []
        for a, arc in enumerate(self.archives):
            for m in arc.members():
                g = ok(m)
                if g is not None:
                    if listed is not None:
                        key = _list_key(sp["list"], m.rsplit("/", 1)[-1])
                        if key not in listed:
                            continue
                        label = listed[key] if listed[key] is not None else g.group("label")
                    else:
                        label = g.group("label")
                    if label not in index:
                        raise ValueError(f"{self.name}: {m}: label {label!r} is not in the profile's {len(index)} classes")
                    samples.append((a, m, index[label]))
        samples.sort(key=lambda s: (s[0], _natural(s[1])))
        if not samples:
            raise FileNotFoundError(f"{self.name} {split}: no archive member matches the profile pattern in {[a.path for a in self.archives]}")
        if listed is not None and len(samples) != len(listed):
            raise FileNotFoundError(f"{self.name} {split}: {len(listed) - len(samples)} of the {len(listed)} files its list names are not in {[a.path for a in self.archives]}")
        self.samples = samples
        self.targets = [s[2] for s in samples]

    def __len__(self):
        return len(self.samples)

    def path(self, index):
        a, m, _ = self.samples[index]
        return self.archives[a].get(m)

    def events(self, index):
        return _fit(_read_events(self.path(index), self.decode), self.geometry)

    def __getitem__(self, index):
        ev = self.events(index)
        x = ev if self.representation is None else _tensor(ev, self.representation, self.geometry)
        return x, self.samples[index][2]


class _NMNIST(NMNIST):
    collate_fn = staticmethod(collate)


class FrameDetection(_Base):
    def __init__(self, prof, split, representation, root, download, cache, input=None, every=1):
        self._setup(prof, split)
        sp = _split(prof, split)
        det = prof["detection"]
        self.representation, self.input, self.every = representation, input, int(every)
        pats = {role: _re.compile(sp.get(role, det[role])) for role in ("events_member", "labels_member")}
        found = {role: {} for role in pats}
        for arc in _archives(prof, sp["registry"], root, download, cache):
            for m in arc.members():
                for role, pat in pats.items():
                    g = pat.fullmatch(m)
                    if g is not None:
                        found[role][g.group("rec")] = (arc, m)
        ev, lab = found["events_member"], found["labels_member"]
        self.samples = [(ev[k], lab[k]) for k in sorted(ev, key=_natural) if k in lab]
        if not self.samples:
            raise FileNotFoundError(f"{self.name} {split}: no sample with its label file ({len(ev)} event files, {len(lab)} label files)")
        if len(self.samples) != len(ev):
            raise FileNotFoundError(f"{self.name} {split}: {len(ev) - len(self.samples)} of {len(ev)} event files have no label file")
        self.samples = self.samples[::self.every]
        self.recordings = [s[0][1] for s in self.samples]
        if input is not None:
            self.in_channels, self.num_classes = input.channels, len(self.classes)

    def __len__(self):
        return len(self.samples)

    def events(self, index):
        arc, m = self.samples[index][0]
        return _fit(_read_events(arc.get(m), self.decode), self.geometry)

    def target(self, index):
        arc, m = self.samples[index][1]
        path = arc.get(m)
        a = _np.loadtxt(path, ndmin=2, dtype=_np.float64) if _os.path.getsize(path) else _np.zeros((0, 5))
        w, h = self.geometry
        cx, cy, bw, bh = a[:, 1] * w, a[:, 2] * h, a[:, 3] * w, a[:, 4] * h
        boxes = _np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1).astype(_np.float32)
        return {"boxes": _torch.from_numpy(boxes), "labels": _torch.from_numpy(a[:, 0].astype(_np.int64))}

    def windows(self, input=None):
        use = self.input if input is None else input
        if use is None:
            raise ValueError(f"{self.name}: build it with input= or pass input= here")
        for i in range(len(self)):
            yield use.sample(self.events(i), self.geometry, sequence=i, target=self.target(i))

    def __getitem__(self, index):
        ev = self.events(index)
        if self.input is not None:
            return self.input.whole(ev, self.geometry), self.target(index)
        x = ev if self.representation is None else _tensor(ev, self.representation, self.geometry)
        return x, self.target(index)


class TrackDetection(_Base):
    def __init__(self, prof, split, representation, root, download, cache):
        import h5py
        self._setup(prof, split)
        sp = _split(prof, split)
        det = prof["detection"]
        self.representation = representation
        self.path = _verified(prof, sp["registry"][0], root, download, cache)[0]
        self.half, self.window = det["box_px"] / 2, int(det["window_us"])
        self.recordings, self.tracks, self.samples, self._h5 = [], [], [], None
        with h5py.File(self.path, "r") as f:
            for name in sorted(f, key=_natural):
                if "Obj" not in f[name]:
                    continue
                o = f[name]["Obj"]
                ot = o["ts"][...].ravel().astype(_np.int64)
                if not len(ot):
                    continue
                t = _np.maximum.accumulate(f[name]["TD"]["ts"][...].ravel())
                order = _np.argsort(ot, kind="stable")
                r = len(self.recordings)
                self.recordings.append(name)
                self.tracks.append({"t": ot[order], **{k: o[k][...].ravel()[order] for k in ("id", "x", "y")}})
                start = int(t[0])
                for w in _np.unique((ot[ot >= start] - start) // self.window):
                    lo = start + int(w) * self.window
                    a, b = _np.searchsorted(t, [lo, lo + self.window])
                    if a < b:
                        self.samples.append((r, int(a), int(b), lo))
        if not self.samples:
            raise FileNotFoundError(f"{self.name} {split}: no window holds both events and a track")

    def __getstate__(self):
        return {**self.__dict__, "_h5": None}

    def __len__(self):
        return len(self.samples)

    def events(self, index):
        r, a, b, lo = self.samples[index]
        if self._h5 is None or self._h5[0] != _os.getpid():
            import h5py
            self._h5 = (_os.getpid(), h5py.File(self.path, "r"))
        td = self._h5[1][self.recordings[r]]["TD"]
        t, x, y, p = (td[k][0, a:b] for k in ("ts", "x", "y", "p"))
        keep = (t >= lo) & (t < lo + self.window) & ((p == 1) | (p == -1))
        order = _np.argsort(t[keep], kind="stable")
        return _n.Events.from_arrays((x[keep] - 1)[order].astype(_np.uint16), (y[keep] - 1)[order].astype(_np.uint16), (p[keep] > 0)[order].astype(_np.uint8),
                                     t[keep][order].astype(_np.int64), geometry=self.geometry, time_unit="us")

    def target(self, index):
        r, _, _, lo = self.samples[index]
        tr = self.tracks[r]
        a, b = _np.searchsorted(tr["t"], [lo, lo + self.window])
        ids, last = _np.unique(tr["id"][a:b][::-1], return_index=True)
        i = b - 1 - last
        w, h = self.geometry
        x, y = tr["x"][i] - 1, tr["y"][i] - 1
        boxes = _np.stack([_np.clip(x - self.half, 0, w - 1), _np.clip(y - self.half, 0, h - 1), _np.clip(x + self.half, 1, w), _np.clip(y + self.half, 1, h)], 1).astype(_np.float32)
        return {"boxes": _torch.from_numpy(boxes), "labels": _torch.zeros(len(ids), dtype=_torch.int64)}

    def __getitem__(self, index):
        ev = self.events(index)
        x = ev if self.representation is None else _tensor(ev, self.representation, self.geometry)
        return x, self.target(index)


def _detection(prof, split, root, download, cache, representation=None, input=None, every=1):
    sp = _split(prof, split)
    det = prof["detection"]
    if det["layout"] == "yolo_frames":
        return FrameDetection(prof, split, _representation(representation, prof), root, download, cache, input, every)
    if input is not None:
        raise ValueError(f"{prof['name']}: the {det['layout']} layout has no input= route; use ue.datasets.Detection")
    if det["layout"] == "point_tracks":
        return TrackDetection(prof, split, _representation(representation, prof), root, download, cache)
    pats = {role: _re.compile(sp.get(role, det[role])) for role in ("events_member", "labels_member")}
    found = {"events_member": {}, "labels_member": {}}
    archives = _archives(prof, sp["registry"], root, download, cache)
    if det.get("nested"):
        nest, out = _re.compile(det["nested"]), _os.path.join(cache_dir(cache), "extracted", prof["name"])
        archives += [_Archive(arc.get(m), out) for arc in list(archives) for m in arc.members() if nest.fullmatch(m)]
    keyed = det.get("key") == "archive"
    for arc in archives:
        for m in arc.members():
            name = f"{_os.path.basename(arc.path)}/{m}" if keyed else m
            for role, pat in pats.items():
                g = pat.fullmatch(name)
                if g is not None:
                    found[role][g.group("rec")] = (arc, m)
    events, labels = found["events_member"], found["labels_member"]
    pairs = [(events[k][0].get(events[k][1]), labels[k][0].get(labels[k][1])) for k in sorted(events, key=_natural) if k in labels]
    if not pairs:
        raise FileNotFoundError(f"{prof['name']} {split}: no recording with its label file ({len(events)} recordings, {len(labels)} label files)")
    ds = Detection(pairs=pairs, layout=det["layout"], split="train" if split == "train" else split, window_us=det["window_us"], bins=det["bins"],
                   preset=det["preset"], downsample=det["downsample"], every=det["every"], filter=det["filter"],
                   num_classes=len(prof["labels"]["classes"]), cache=cache, open_kwargs=_decode(prof))
    ds.profile, ds.name, ds.classes, ds.collate_fn = prof, prof["name"], list(prof["labels"]["classes"]), collate
    return ds


class Poses(_Base):
    def __init__(self, prof, split, representation, root, download, cache):
        self._setup(prof, split)
        sp = _split(prof, split)
        self.representation = representation
        lab = prof["labels"]
        self.recording = _verified(prof, sp["registry"][0], root, download, cache)[0]
        label_file = _verified(prof, sp["labels_registry"], root, download, cache)[0] if sp.get("labels_registry") else self.recording
        if lab.get("member"):
            label_file = _Archive(label_file, _os.path.join(cache_dir(cache), "extracted", prof["name"])).get(lab["member"])
        fmt = lab.get("format")
        self.t, self.fields = _h5_poses(label_file, lab) if fmt == "hdf5" else _text_poses(label_file, lab) if fmt == "text" else _ros_poses(label_file, lab["topic"])
        self.window = int(prof["window"]["value"])
        self._events = None
        first = self._load().t[0] if len(self._load()) else 0
        keep = self.t >= int(first) + self.window
        self.t, self.fields = self.t[keep], {k: v[keep] for k, v in self.fields.items()}

    def _load(self):
        if self._events is None:
            self._events = _read(self.recording, **self.decode)
            self._ts = _np.asarray(self._events.t)
        return self._events

    def __len__(self):
        return len(self.t)

    def events(self, index):
        ev = self._load()
        end = int(self.t[index])
        a, b = _np.searchsorted(self._ts, [end - self.window, end], side="right")
        return ev[int(a):int(b)]

    def __getitem__(self, index):
        ev = self.events(index)
        x = ev if self.representation is None else _tensor(ev, self.representation, self.geometry)
        return x, {"t": int(self.t[index]), **{k: _torch.from_numpy(v[index].copy()) for k, v in self.fields.items()}}


def _ros_poses(path, topic):
    from pathlib import Path

    from rosbags.highlevel import AnyReader
    t, pos, ori = [], [], []
    with AnyReader([Path(path)]) as r:
        conns = [c for c in r.connections if c.topic == topic]
        if not conns:
            raise ValueError(f"{path}: no topic {topic!r}; topics: {sorted({c.topic for c in r.connections})}")
        for c, _, raw in r.messages(connections=conns):
            m = r.deserialize(raw, c.msgtype)
            s = m.header.stamp
            t.append(int(s.sec) * 1_000_000_000 + int(s.nanosec))
            p, q = m.pose.position, m.pose.orientation
            pos.append((p.x, p.y, p.z))
            ori.append((q.x, q.y, q.z, q.w))
    order = _np.argsort(_np.asarray(t, _np.int64), kind="stable")
    return _np.asarray(t, _np.int64)[order], {"position": _np.asarray(pos, _np.float64)[order], "orientation": _np.asarray(ori, _np.float64)[order]}


def _text_poses(path, lab):
    a = _np.loadtxt(path, dtype=_np.float64, comments="#", ndmin=2)
    t = _np.floor(a[:, lab["t_column"]] * lab.get("t_scale", 1)).astype(_np.int64)
    order = _np.argsort(t, kind="stable")
    return t[order], {k: _np.ascontiguousarray(a[order][:, c]) for k, c in lab["fields"].items()}


def _h5_poses(path, lab):
    import h5py
    with h5py.File(path, "r") as f:
        t = f[lab["t"]][...].astype(_np.int64)
        fields = {k: _np.asarray(f[k][...], _np.float64) for k in lab["fields"]}
    order = _np.argsort(t, kind="stable")
    return t[order], {k: v[order] for k, v in fields.items()}


class Disparity(_Base):
    def __init__(self, prof, split, representation, root, download, cache):
        import h5py
        self._setup(prof, split)
        sp = _split(prof, split)
        self.representation = representation
        lab = prof["labels"]
        out = _os.path.join(cache_dir(cache), "extracted", prof["name"])
        rec = _Archive(_verified(prof, sp["registry"][0], root, download, cache)[0], out)
        self.recording = rec.get(lab["events_member"])
        with h5py.File(rec.get(lab["rectify_member"]), "r") as f:
            self.rectify_map = f["rectify_map"][...]
        maps = _Archive(_verified(prof, sp["labels_registry"], root, download, cache)[0], out)
        self.frames = [(maps, m) for m in sorted(maps.members(), key=_natural)]
        self.t = _np.loadtxt(_verified(prof, sp["timestamps_registry"], root, download, cache)[0], dtype=_np.int64, comments="#", ndmin=1)
        if len(self.t) != len(self.frames):
            raise ValueError(f"{prof['name']}/{split}: {len(self.frames)} disparity maps but {len(self.t)} timestamps")
        self.window = int(prof["window"]["value"])
        self.scale = float(lab["scale"])
        self.rectify = bool(prof["rectify"]["value"])
        self._events = None
        first = int(self._load().t[0]) if len(self._load()) else 0
        keep = self.t >= first + self.window
        self.t, self.frames = self.t[keep], [f for f, k in zip(self.frames, keep) if k]

    def _load(self):
        if self._events is None:
            self._events = _read(self.recording, **self.decode)
            self._ts = _np.asarray(self._events.t)
        return self._events

    def __len__(self):
        return len(self.t)

    def events(self, index):
        ev = self._load()
        end = int(self.t[index])
        a, b = _np.searchsorted(self._ts, [end - self.window, end], side="right")
        ev = ev[int(a):int(b)]
        if not self.rectify:
            return ev
        e = _np.asarray(ev)
        xy = self.rectify_map[e["y"].astype(_np.intp), e["x"].astype(_np.intp)]
        x, y = _np.rint(xy[:, 0]), _np.rint(xy[:, 1])
        w, h = self.geometry
        k = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        return _n.Events.from_arrays(x[k].astype(_np.uint16), y[k].astype(_np.uint16), e["p"][k], e["t"][k], geometry=(w, h), time_unit="us")

    def target(self, index):
        from PIL import Image
        arch, member = self.frames[index]
        with Image.open(arch.get(member)) as im:
            d = _np.asarray(im).astype(_np.float32)
        return d / self.scale, d > 0

    def __getitem__(self, index):
        ev = self.events(index)
        x = ev if self.representation is None else _tensor(ev, self.representation, self.geometry)
        d, valid = self.target(index)
        return x, {"t": int(self.t[index]), "disparity": _torch.from_numpy(d), "valid": _torch.from_numpy(valid)}


class Segmentation(_Base):
    def __init__(self, prof, split, representation, root, download, cache):
        self._setup(prof, split)
        sp = _split(prof, split)
        self.representation = representation
        ok = _matches(prof, sp)
        arc = _archives(prof, sp["registry"], root, download, cache)[0]
        self.sequences = [arc.get(m) for m in sorted(arc.members(), key=_natural) if ok(m) is not None]
        if not self.sequences:
            raise FileNotFoundError(f"{prof['name']} {split}: no archive member matches the profile pattern in {arc.path}")
        self.window = int(prof["window"]["value"])
        self.samples = []
        for s, path in enumerate(self.sequences):
            with _np.load(path, allow_pickle=True) as z:
                frames = z["meta"].item()["frames"]
                e = z["events"]
                first = int(_np.rint(_np.float64(e[0, 0]) * 1e6)) if len(e) else 0
            for i, f in enumerate(frames):
                t = int(_np.rint(float(f["ts"]) * 1e6))
                if t >= first + self.window:
                    self.samples.append((s, i, t))
        self._seq, self._z = None, None

    def _open(self, s):
        if self._seq != s:
            z = _np.load(self.sequences[s], allow_pickle=True)
            e = z["events"]
            sec = e[:, 0].astype(_np.float64)
            t = _np.rint(sec * 1e6).astype(_np.int64)
            if _np.count_nonzero(_np.diff(sec) > 0) != _np.count_nonzero(_np.diff(t) > 0):
                raise ValueError(f"{self.sequences[s]}: rounding the stored float seconds to whole microseconds merges distinct event times")
            self._ev = _n.Events.from_arrays(e[:, 1].astype(_np.uint16), e[:, 2].astype(_np.uint16), e[:, 3].astype(_np.int16), t, geometry=self.geometry, time_unit="us")
            self._ts, self._z, self._seq = t, z, s
        return self._z

    def __len__(self):
        return len(self.samples)

    def events(self, index):
        s, _, end = self.samples[index]
        self._open(s)
        a, b = _np.searchsorted(self._ts, [end - self.window, end], side="right")
        return self._ev[int(a):int(b)]

    def __getitem__(self, index):
        ev = self.events(index)
        s, i, end = self.samples[index]
        z = self._open(s)
        x = ev if self.representation is None else _tensor(ev, self.representation, self.geometry)
        return x, {"t": end, "mask": _torch.from_numpy(z["mask"][i]), "depth": _torch.from_numpy(z["depth"][i])}


class Steering(_Base):
    def __init__(self, prof, split, representation, root, download, cache):
        import h5py
        self._setup(prof, split)
        sp = _split(prof, split)
        self.representation = representation
        lab = prof["labels"]
        arc = _archives(prof, sp["registry"], root, download, cache)[0]
        self.recording = arc.get(sp["member"])
        self._f = None
        with h5py.File(self.recording, "r") as f:
            host = f["dvs/timestamp"][...]
            self._n = int(_np.count_nonzero(host))
            self._host = host[:self._n]
            st, sv = f[lab["stream"] + "/timestamp"][...], f[lab["stream"] + "/data"][...]
        k = st > 0
        st, sv = st[k], sv[k, 1]
        self.window = int(prof["window"]["value"])
        keep = (st >= self._host[0] + self.window) & (st <= self._host[-1])
        self.t, self.angle = st[keep].astype(_np.int64), sv[keep]

    def __len__(self):
        return len(self.t)

    def events(self, index):
        import h5py
        if self._f is None or self._pid != _os.getpid():
            self._f, self._pid = h5py.File(self.recording, "r"), _os.getpid()
        end = int(self.t[index])
        a, b = _np.searchsorted(self._host, [end - self.window, end], side="right")
        rows = self._f["dvs/data"][int(a):int(b)]
        parts = []
        for r in rows:
            h = _np.frombuffer(r[1].tobytes(), "<i4")
            if h[0] & 0xFFFF == 1:
                e = _np.frombuffer(r[2].tobytes(), "<u4").reshape(-1, 2)
                parts.append((e[:, 0], e[:, 1].astype(_np.int64) + (int(h[3]) << 31)))
        d = _np.concatenate([p[0] for p in parts]) if parts else _np.zeros(0, _np.uint32)
        t = _np.concatenate([p[1] for p in parts]) if parts else _np.zeros(0, _np.int64)
        return _n.Events.from_arrays((d >> 17).astype(_np.uint16), ((d >> 2) & 0x7FFF).astype(_np.uint16), ((d >> 1) & 1).astype(_np.int16), t, geometry=self.geometry, time_unit="us")

    def __getitem__(self, index):
        ev = self.events(index)
        x = ev if self.representation is None else _tensor(ev, self.representation, self.geometry)
        return x, {"t": int(self.t[index]), "steering_wheel_angle": float(self.angle[index])}


def _nmea_degrees(dm, sign, pos, neg):
    m = _re.match(r"^(\d+)(\d\d\.\d+)$", dm) if dm and dm != "0" else None
    v = float(m.group(1)) + float(m.group(2)) / 60 if m else 0.0
    return v if sign == pos else -v if sign == neg else 0.0


def _nmea_fixes(path):
    cols = {"RMC": (1, 3), "GGA": (1, 2), "GLL": (5, 1)}
    first, prev, out = None, (0.0, 0.0), []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            m = _re.match(r"^\$(\w\w)(\w{3}),(.*)\*([0-9A-Fa-f]{2})$", line)
            if not m or m.group(2) not in cols:
                continue
            x = 0
            for ch in line[1:line.index("*")]:
                x ^= ord(ch)
            if x != int(m.group(4), 16):
                continue
            fl = [""] + m.group(3).split(",")
            ti, li = cols[m.group(2)]
            hms = fl[ti]
            sec = int(hms[0:2]) * 3600 + int(hms[2:4]) * 60 + int(hms[4:6])
            if first is None:
                first = sec
            lat = _nmea_degrees(fl[li], fl[li + 1], "N", "S")
            lon = _nmea_degrees(fl[li + 2], fl[li + 3], "E", "W")
            if lat != 0 and lon != 0 and lat != prev[0] and lon != prev[1] and _np.linalg.norm(_np.array([lat, lon]) - _np.array(prev)) > 0.0001:
                out.append((lat, lon, sec - first))
                prev = (lat, lon)
    return out


_ROS_EVENT = _np.dtype([("x", "<u2"), ("y", "<u2"), ("s", "<u4"), ("ns", "<u4"), ("p", "u1")])
_BAG_INDEX = _np.dtype([("conn", "<i8"), ("offset", "<i8"), ("count", "<i8"), ("lo", "<i8"), ("hi", "<i8"), ("ordered", "?")])


def _bag_fields(b):
    out, i = {}, 0
    while i < len(b):
        n = int.from_bytes(b[i:i + 4], "little")
        k, _, v = bytes(b[i + 4:i + 4 + n]).partition(b"=")
        out[k.decode()] = v
        i += 4 + n
    return out


def _bag_records(f, end):
    while f.tell() < end:
        h = _bag_fields(f.read(int.from_bytes(f.read(4), "little")))
        n = int.from_bytes(f.read(4), "little")
        yield h, f.tell(), n


def _bag_scan(path):
    topics, rows, geometry = {}, [], []
    with open(path, "rb") as f:
        if f.read(13) != b"#ROSBAG V2.0\n":
            raise ValueError(f"{path}: ROS bag v2 magic mismatch")
        for h, pos, n in _bag_records(f, _os.fstat(f.fileno()).st_size):
            op = h["op"][0]
            if op == 5:
                if h["compression"] != b"none":
                    raise ValueError(f"{path}: windowed reads need uncompressed chunks, found {h['compression'].decode()}")
                chunk = _io.BytesIO(f.read(n))
                for ih, at, m in _bag_records(chunk, n):
                    body = chunk.read(m)
                    conn = int.from_bytes(ih["conn"], "little") if "conn" in ih else -1
                    if ih["op"][0] == 7:
                        topics[conn] = (ih["topic"].decode(), _bag_fields(body)["type"].decode())
                    elif ih["op"][0] == 2 and topics.get(conn, ("", ""))[1] == "dvs_msgs/EventArray":
                        skip = 16 + int.from_bytes(body[12:16], "little")
                        height, width, count = _struct.unpack_from("<III", body, skip)
                        geometry.append((conn, (width, height)))
                        if count:
                            ev = _np.frombuffer(body, _ROS_EVENT, count, skip + 12)
                            t = ev["s"].astype(_np.int64) * 1_000_000_000 + ev["ns"]
                            rows.append((conn, pos + at + skip + 12, count, t[0], t[-1], (t[1:] >= t[:-1]).all()))
            elif op == 7:
                topics[int.from_bytes(h["conn"], "little")] = (h["topic"].decode(), _bag_fields(f.read(n))["type"].decode())
            else:
                f.seek(n, 1)
    names = sorted({name for name, ty in topics.values() if ty == "dvs_msgs/EventArray"})
    if len(names) != 1:
        raise ValueError(f"{path}: event topic absent or ambiguous; found {names}")
    conns = {c for c, (name, _) in topics.items() if name == names[0]}
    index = _np.array([r for r in rows if r[0] in conns], _BAG_INDEX)
    if not (index["ordered"].all() and (index["lo"][1:] >= index["hi"][:-1]).all()):
        raise ValueError(f"{path}: {names[0]} event time is not ordered; windowed reads need ordered events")
    return index, next(g for c, g in geometry if c in conns)


def _bag_index(path, cache):
    out = _os.path.join(cache_dir(cache), "index", f"{_os.path.basename(path)}_{_key(_stamp(path))}.npz")
    try:
        with _np.load(out) as z:
            return z["index"], tuple(int(v) for v in z["geometry"])
    except (OSError, ValueError, KeyError):
        pass
    index, geometry = _bag_scan(path)
    _os.makedirs(_os.path.dirname(out), exist_ok=True)
    tmp = f"{out}.{_os.getpid()}.tmp.npz"
    _np.savez(tmp, index=index, geometry=_np.array(geometry, _np.int64))
    _os.replace(tmp, out)
    return index, geometry


class Places(_Base):
    def __init__(self, prof, split, representation, root, download, cache):
        self._setup(prof, split)
        sp = _split(prof, split)
        self.representation = representation
        paths = [_os.fspath(p) for p in _verified(prof, sp["registry"][0], root, download, cache)]
        self.recording = next(p for p in paths if p.endswith(sp["events"]))
        fixes = _nmea_fixes(next(p for p in paths if p.endswith(sp["gps"])))
        self.window = int(prof["window"]["value"])
        self._index, self._geometry = _bag_index(self.recording, cache)
        self._span = (int(self._index["lo"][0]), int(self._index["hi"][-1]))
        t = _np.array([int(f[2]) * 1_000_000_000 + int(sp["gps_offset_ns"]) for f in fixes], _np.int64)
        keep = (t - self.window >= self._span[0]) & (t <= self._span[1])
        self.t = t[keep]
        self.latitude = _np.array([f[0] for f in fixes], _np.float64)[keep]
        self.longitude = _np.array([f[1] for f in fixes], _np.float64)[keep]
        self.gps_seconds = _np.array([f[2] for f in fixes], _np.int64)[keep]

    def __len__(self):
        return len(self.t)

    def events(self, index):
        end = int(self.t[index])
        start = end - self.window
        m = self._index
        a, b = int(_np.searchsorted(m["hi"], start, side="right")), int(_np.searchsorted(m["lo"], end, side="right"))
        with open(self.recording, "rb") as f:
            parts = []
            for off, n in zip(m["offset"][a:b].tolist(), m["count"][a:b].tolist()):
                f.seek(off)
                parts.append(f.read(13 * n))
        ev = _np.frombuffer(b"".join(parts), _ROS_EVENT)
        t = ev["s"].astype(_np.int64) * 1_000_000_000 + ev["ns"]
        i, j = _np.searchsorted(t, [start, end], side="right")
        out = _np.zeros(int(j - i), _n.EVENT_DTYPE)
        out["x"], out["y"], out["p"], out["t"] = ev["x"][i:j], ev["y"][i:j], ev["p"][i:j], t[i:j]
        return _n.Events.from_records(out, geometry=self._geometry, time_unit="ns")

    def __getitem__(self, index):
        ev = self.events(index)
        x = ev if self.representation is None else _tensor(ev, self.representation, self.geometry)
        return x, {"t": int(self.t[index]), "latitude": float(self.latitude[index]), "longitude": float(self.longitude[index]), "gps_seconds": int(self.gps_seconds[index])}


def _bag_images(path, topic):
    rows, conns = [], {}
    with open(path, "rb") as f:
        if f.read(13) != b"#ROSBAG V2.0\n":
            raise ValueError(f"{path}: ROS bag v2 magic mismatch")
        for h, pos, n in _bag_records(f, _os.fstat(f.fileno()).st_size):
            op = h["op"][0]
            if op != 5:
                f.seek(n, 1)
                continue
            if h["compression"] != b"none":
                raise ValueError(f"{path}: image reads need uncompressed chunks, found {h['compression'].decode()}")
            chunk = _io.BytesIO(f.read(n))
            for ih, at, m in _bag_records(chunk, n):
                body = chunk.read(m)
                conn = int.from_bytes(ih["conn"], "little") if "conn" in ih else -1
                if ih["op"][0] == 7:
                    conns[conn] = ih["topic"].decode()
                elif ih["op"][0] == 2 and conns.get(conn) == topic:
                    sec, nsec, frame = _struct.unpack_from("<III", body, 4)
                    i = 16 + frame
                    height, width, enc = _struct.unpack_from("<III", body, i)
                    i += 12 + enc
                    encoding = body[i - enc:i].decode()
                    step, size = _struct.unpack_from("<II", body, i + 1)
                    if height and width:
                        rows.append((sec * 1_000_000_000 + nsec, pos + at + i + 9, size, height, width, step // width, encoding))
    if not rows:
        raise ValueError(f"{path}: no image on {topic}")
    rows.sort(key=lambda r: r[0])
    return rows


class ImageFrames(Places):
    def __init__(self, prof, split, representation, root, download, cache):
        self._setup(prof, split)
        sp = _split(prof, split)
        self.representation = representation
        self.recording = _archives(prof, sp["registry"], root, download, cache)[0].get(sp["member"])
        self.window = int(prof["window"]["value"])
        self._index, self._geometry = _bag_index(self.recording, cache)
        lo, hi = int(self._index["lo"][0]), int(self._index["hi"][-1])
        self.images = [r for r in _bag_images(self.recording, prof["labels"]["topic"]) if r[0] - self.window >= lo and r[0] <= hi]
        self.t = _np.array([r[0] for r in self.images], _np.int64)

    def target(self, index):
        t, off, size, height, width, depth, encoding = self.images[index]
        with open(self.recording, "rb") as f:
            f.seek(off)
            a = _np.frombuffer(f.read(size), _np.uint8).reshape(height, width, depth)
        return {"t": t, "image": _torch.from_numpy(a.copy()), "encoding": encoding}

    def __getitem__(self, index):
        ev = self.events(index)
        x = ev if self.representation is None else _tensor(ev, self.representation, self.geometry)
        return x, self.target(index)


class Gaze(_Base):
    def __init__(self, prof, split, representation, root, download, cache):
        self._setup(prof, split)
        sp = _split(prof, split)
        self.representation = representation
        arc = _archives(prof, sp["registry"], root, download, cache)[0]
        names = set(arc.members())
        with open(arc.get(sp["list"]), encoding="utf-8") as f:
            stems = [s.strip() for s in f if s.strip()]
        lab = prof["labels"]
        self.recordings = [(lab["events"].format(stem=s), lab["targets"].format(stem=s)) for s in stems]
        missing = [p for r in self.recordings for p in r if p not in names]
        if missing:
            raise FileNotFoundError(f"{self.name} {split}: {len(missing)} listed files are not in {arc.path}, first {missing[0]}")
        self.archive = arc

    def __len__(self):
        return len(self.recordings)

    def events(self, index):
        return _read_events(self.archive.get(self.recordings[index][0]), self.decode)

    def __getitem__(self, index):
        ev = self.events(index)
        x = ev if self.representation is None else _tensor(ev, self.representation, self.geometry)
        target = _np.loadtxt(self.archive.get(self.recordings[index][1]), dtype=_np.float64, ndmin=2)
        return x, {"gaze": _torch.from_numpy(target)}


_LOADERS = {"classification": Classification, "poses": Poses, "gaze": Gaze, "disparity": Disparity, "segmentation": Segmentation, "steering": Steering, "places": Places, "frames": ImageFrames}


def _hdf5_plugins():
    spec = None if _os.environ.get("HDF5_PLUGIN_PATH") else _imputil.find_spec("hdf5plugin")
    if spec is None or not spec.submodule_search_locations:
        return
    path = _os.path.join(list(spec.submodule_search_locations)[0], "plugins")
    if _os.path.isdir(path):
        _os.environ["HDF5_PLUGIN_PATH"] = path


def _hdf5_from_h5py():
    _hdf5_plugins()
    if _os.environ.get("EVENT_VISION_SDK_HDF5_LIBRARY"):
        return
    spec = _imputil.find_spec("h5py")
    if spec is None or not spec.submodule_search_locations:
        return
    base = list(spec.submodule_search_locations)[0]
    for pat in (_os.path.join(base, "..", "h5py.libs", "libhdf5-*.so*"), _os.path.join(base, ".dylibs", "libhdf5.*.dylib"), _os.path.join(base, "hdf5.dll")):
        hits = sorted(h for h in _glob.glob(pat) if "_hl" not in _os.path.basename(h))
        if hits:
            _os.environ["EVENT_VISION_SDK_HDF5_LIBRARY"] = _os.path.abspath(hits[0])
            import h5py
            return


def load(name, split="train", *, profile="v1", representation=None, input=None, **overrides):
    spec = _DATASETS.get(str(name).lower())
    if spec is not None and spec.splits:
        return Detection(spec.name, split=split, input=input, **overrides)
    call = {k: overrides.pop(k) for k in _CALL if k in overrides}
    every = overrides.pop("every", 1)
    prof = _merge(_profile(name, profile), overrides)
    if prof.get("status") == "blocked":
        raise DatasetUnavailable(f"{prof['name']} profile {prof['version']}: {prof['blocker']}")
    root = _root(call.get("root"))
    _hdf5_from_h5py()
    download, cache = bool(call.get("download", False)), call.get("cache")
    kind = prof["loader"]
    if kind == "detection":
        return _detection(prof, split, root, download, cache, representation, input, every)
    rep = _representation(representation, prof)
    if kind == "nmnist" and rep is not None and not callable(rep["kind"]):
        _split(prof, split)
        ds = _NMNIST(root, split, download, rep["kind"], cache=cache, **rep["params"])
        ds.profile, ds.name, ds.classes = prof, prof["name"], list(prof["labels"]["classes"])
        return ds
    return _LOADERS["classification" if kind == "nmnist" else kind](prof, split, rep, root, download, cache)
