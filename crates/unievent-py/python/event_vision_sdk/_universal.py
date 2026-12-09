"""``openevent.open``: one call for a recording file, a ROS 2 bag folder, a publisher archive or a dataset folder."""
import builtins
import hashlib
import os
import re
import shutil
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

LAYOUTS = ("gen1", "1mpx", "dsec", "m3ed", "fred", "n-caltech101", "n-mnist", "ros2")

_SPLITS = {"train", "val", "valid", "validation", "test", "mini-val", "training", "testing"}
_PROPHESEE = re.compile(r"(.+)_td(\.dat|\.dat\.h5|\.h5|\.hdf5|\.raw)$")
_TOPIC = re.compile(r'name: "([^"]+)"')


@dataclass(frozen=True)
class Sample:
    events: str
    labels: Optional[str] = None
    split: Optional[str] = None
    target: Optional[str] = None
    member: Optional[str] = None
    labels_member: Optional[str] = None

    @property
    def path(self):
        return self.events if self.member is None else self.events + "/" + self.member


def _cache_root():
    return os.environ.get("OPENEVENT_CACHE") or os.path.join(os.path.expanduser("~"), ".cache", "openevent", "members")


def member_path(archive, member):
    """The path of ``member`` of the zip ``archive`` on disk, extracted once into ``$OPENEVENT_CACHE`` (default
    ``~/.cache/openevent/members``) under a key of the archive's path, size and modification time."""
    archive = os.path.abspath(os.fspath(archive))
    parts = member.replace("\\", "/").split("/")
    if member.startswith("/") or ".." in parts or not parts[-1]:
        raise ValueError(f"{archive}: member {member!r} is not a plain relative file name")
    st = os.stat(archive)
    key = hashlib.sha1(f"{archive}\0{st.st_size}\0{st.st_mtime_ns}".encode()).hexdigest()[:16]
    out = os.path.join(_cache_root(), key, *parts)
    if os.path.isfile(out):
        return out
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = f"{out}.{os.getpid()}.part"
    with zipfile.ZipFile(archive) as z, z.open(member) as src, builtins.open(tmp, "wb") as dst:
        shutil.copyfileobj(src, dst, 1 << 20)
    os.replace(tmp, out)
    return out


def _profile(profile):
    if profile is None or isinstance(profile, dict):
        return profile
    from .datasets import profile as load
    return load(profile)


def _try_profile(name):
    try:
        return _profile(name)
    except KeyError:
        return None


def _decode_options(prof):
    if not prof:
        return {}
    decode = dict(prof.get("decode") or {})
    out = {k: decode[k] for k in ("format", "stream", "time_base", "columns", "convention", "timestamp_unit") if k in decode}
    if "geometry" in decode:
        out["geometry"] = tuple(decode["geometry"])
    return out


def _split_of(root, path):
    head = Path(path).relative_to(root).parts
    return next((p.lower() for p in head[:-1] if p.lower() in _SPLITS), None)


def _member_split(name):
    return next((p.lower() for p in name.split("/")[:-1] if p.lower() in _SPLITS), None)


def _walk(root, limit=6):
    base = len(Path(root).parts)
    for path, dirs, files in os.walk(root):
        dirs.sort()
        if len(Path(path).parts) - base >= limit:
            dirs[:] = []
        yield path, dirs, sorted(files)


def _dsec(root, files):
    out = []
    for f in files:
        p = Path(f)
        if p.name == "events.h5" and p.parent.name == "left" and p.parent.parent.name == "events":
            seq = p.parents[2]
            tracks = seq / "object_detections" / "left" / "tracks.npy"
            out.append(Sample(f, str(tracks) if tracks.is_file() else None, _split_of(root, f), seq.name))
        elif p.name.endswith("_events_left.zip"):
            out.append(Sample(f, None, _split_of(root, f), p.name[: -len("_events_left.zip")], "events.h5"))
    return out


def _zip_fred(archive, split=None):
    out = []
    if not zipfile.is_zipfile(archive):
        return out
    with zipfile.ZipFile(archive) as z:
        names = [n for n in sorted(z.namelist()) if not n.endswith("/")]
    name_set = set(names)
    for n in names:
        parts = n.split("/")
        if len(parts) >= 2 and parts[-1] == "events.hdf5" and parts[-2] == "Event":
            prefix = "/".join(parts[:-2])
            coords = f"{prefix}/coordinates.txt" if prefix else "coordinates.txt"
            target = parts[-3] if len(parts) >= 3 else Path(archive).stem
            out.append(Sample(archive, archive if coords in name_set else None, split or _member_split(n), target, n, coords if coords in name_set else None))
    return out


def _fred(root, files):
    out = []
    for f in files:
        p = Path(f)
        if p.name == "events.hdf5" and p.parent.name == "Event":
            coords = p.parent.parent / "coordinates.txt"
            out.append(Sample(f, str(coords) if coords.is_file() else None, _split_of(root, f), p.parent.parent.name))
    if not out:
        for f in files:
            if f.lower().endswith(".zip"):
                out.extend(_zip_fred(f, _split_of(root, f)))
    return out


def _m3ed(root, files):
    out = []
    for f in files:
        if f.endswith("_data.h5"):
            pose = f[: -len("_data.h5")] + "_pose_gt.h5"
            out.append(Sample(f, pose if os.path.isfile(pose) else None, _split_of(root, f), os.path.basename(f)[: -len("_data.h5")]))
    return out


def _prophesee(root, files):
    out = []
    for f in files:
        m = _PROPHESEE.match(f)
        if m:
            labels = m.group(1) + "_bbox.npy"
            out.append(Sample(f, labels if os.path.isfile(labels) else None, _split_of(root, f), os.path.basename(m.group(1))))
    return out


def _bins(root, files):
    return [Sample(f, None, _split_of(root, f), os.path.basename(os.path.dirname(f))) for f in files if f.endswith(".bin")]


def _zip_bins(archive, root=None):
    if "annotation" in os.path.basename(archive).lower():
        return []
    try:
        with zipfile.ZipFile(archive) as z:
            names = [i.filename for i in z.infolist() if not i.is_dir() and i.filename.endswith(".bin")]
    except (zipfile.BadZipFile, OSError):
        return []
    outer = _split_of(root, archive) if root else None
    return [Sample(archive, None, _member_split(n) or outer, n.rsplit("/", 2)[-2] if "/" in n else None, n) for n in sorted(names)]


def _class_layout(found):
    digits = all(len(s.target or "") == 1 and (s.target or "").isdigit() for s in found)
    return "n-mnist" if digits else "n-caltech101"


def _ros2_bag(root):
    if not os.path.isfile(os.path.join(root, "metadata.yaml")):
        return []
    return sorted(os.path.join(root, f) for f in os.listdir(root) if f.endswith((".db3", ".mcap")))


def _geometry(path):
    from . import open as _open
    try:
        return _open(path).geometry
    except Exception:
        return None


def detect(root):
    """The layout of a dataset folder and its samples: ``(layout, [Sample, ...])``, or ``(None, [])``. Archives the
    publisher ships (DSEC ``*_events_left.zip``, ``Caltech101.zip``, N-MNIST ``Train.zip``) count as unpacked."""
    root = os.fspath(root)
    bag = _ros2_bag(root)
    if bag:
        return "ros2", [Sample(f, None, None, os.path.basename(root)) for f in bag]
    files = [os.path.join(p, f) for p, _, fs in _walk(root) for f in fs]
    for layout, find in (("dsec", _dsec), ("fred", _fred), ("m3ed", _m3ed)):
        found = find(root, files)
        if found:
            return layout, found
    found = _prophesee(root, files)
    if found:
        geometry = _geometry(found[0].events)
        return ("1mpx" if geometry and geometry[0] > 304 else "gen1"), found
    found = _bins(root, files) or [s for f in files if f.endswith(".zip") for s in _zip_bins(f, root)]
    if found:
        return _class_layout(found), found
    return None, []


class DatasetView(Sequence):
    """A dataset folder or archive as a sequence of recordings. ``view[i]`` (or ``view.open(i)``) opens sample ``i``
    with its profile's decode options, ``view.read(i)`` reads it, ``view.to_dlpack(i)`` hands its columns to any
    DLPack consumer with no copy, ``view.labels(i)`` loads its labels (boxes, tracks, poses path or class name) and
    ``view.split(name)`` narrows it."""

    def __init__(self, root, layout, samples, profile=None, open_kwargs=None):
        self.root = os.fspath(root)
        self.layout = layout
        self.samples = tuple(samples)
        self.profile = profile
        self.open_kwargs = dict(open_kwargs or {})

    @property
    def dataset(self):
        return self.layout

    @property
    def files(self):
        return [s.path for s in self.samples]

    @property
    def classes(self):
        if self.layout in ("n-caltech101", "n-mnist"):
            return sorted({s.target for s in self.samples if s.target is not None})
        names = (self.profile or {}).get("classes")
        if isinstance(names, dict):
            names = names.get("value") or names.get("names")
        return list(names) if names else None

    @property
    def splits(self):
        return sorted({s.split for s in self.samples if s.split})

    @property
    def geometry(self):
        g = (self.profile or {}).get("geometry") or {}
        return tuple(g["value"]) if isinstance(g, dict) and g.get("value") else None

    def split(self, name):
        picked = [s for s in self.samples if s.split == name]
        if not picked:
            raise KeyError(f"{self.layout} at {self.root} has no split {name!r}; splits: {self.splits}")
        return DatasetView(self.root, self.layout, picked, self.profile, self.open_kwargs)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return DatasetView(self.root, self.layout, self.samples[index], self.profile, self.open_kwargs)
        s = self.samples[index]
        path = s.events if s.member is None else member_path(s.events, s.member)
        return _open_file(path, {**_decode_options(self.profile), **self.open_kwargs})

    def open(self, index):
        return self[index]

    def read(self, index, **kwargs):
        return self[index].read(**kwargs)

    def to_dlpack(self, index, field=None, *, copy=False):
        return self.read(index, layout="soa").to_dlpack(field, copy=copy)

    def paths(self, index):
        return self.samples[index]

    def labels(self, index):
        s = self.samples[index]
        if self.layout in ("n-caltech101", "n-mnist"):
            return int(s.target) if self.layout == "n-mnist" else s.target
        if s.labels is None:
            return None
        if s.labels.endswith(".npy"):
            return np.load(s.labels)
        labels_path = member_path(s.labels, s.labels_member) if s.labels_member else s.labels
        if labels_path.endswith("coordinates.txt"):
            rows = []
            with builtins.open(labels_path, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        stamp, rest = line.split(":", 1)
                        rows.append([round(float(stamp) * 1e6), *[float(v) for v in rest.split(",")[:4]]])
            a = np.asarray(rows, np.float64).reshape(-1, 5)
            return {"t": a[:, 0].astype(np.int64), "boxes": a[:, 1:].astype(np.float32)}
        return s.labels

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]

    def __repr__(self):
        splits = f", splits={self.splits}" if self.splits else ""
        return f"DatasetView({self.layout!r}, {self.root!r}, {len(self)} recordings{splits})"


def _open_file(path, options):
    from . import ReadError
    from . import open as _open
    try:
        return _open(path, **options)
    except ReadError as e:
        text = str(e)
        if 'timestamp_unit="ns"' in text and "timestamp_unit" not in options:
            return _open(path, **{**options, "timestamp_unit": "ns"})
        if "select stream" in text and "stream" not in options:
            topics = [t for t in _TOPIC.findall(text) if not t.endswith(("/recorder", "/control", "/imu", "/image_raw"))]
            topics.sort(key=lambda t: (not t.endswith("/events"), "event" not in t, t))
            for topic in topics:
                try:
                    return _open(path, **{**options, "stream": topic})
                except ReadError:
                    continue
        raise


class StoreRecording:
    """An ``.oes`` event store opened like a recording: ``geometry``, ``read()`` and ``window(t0, t1)`` give SDK
    ``Events`` (``layout="soa"`` for DLPack columns); ``store`` is the underlying block reader."""
    format = "OES"

    def __init__(self, path):
        from . import store
        self.path = os.fspath(path)
        self.store = store.open(self.path)

    @property
    def geometry(self):
        return tuple(int(v) for v in self.store.sensor_size)

    def __len__(self):
        return len(self.store)

    def _events(self, records, layout):
        from . import Events
        ev = Events.from_records(records, self.geometry)
        return ev.as_soa() if layout == "soa" else ev

    def read(self, layout="aos"):
        return self._events(self.store.read(), layout)

    def window(self, t0, t1, layout="aos"):
        return self._events(self.store.window(t0, t1), layout)

    def __repr__(self):
        return f"StoreRecording({self.path!r}, n={len(self)}, geometry={self.geometry})"


def _is_store(path):
    if path.lower().endswith(".oes"):
        return True
    try:
        with builtins.open(path, "rb") as f:
            return f.read(7) == b"OESTORE"
    except OSError:
        return False


def _view(path, layout, samples, profile, kwargs):
    prof = profile if isinstance(profile, dict) else _try_profile(profile if isinstance(profile, str) else layout)
    return DatasetView(path, layout, samples, prof, kwargs)


def open(path, *, format=None, profile=None, **kwargs):
    """Open anything: a recording file in any registered format (detected from its bytes), an ``.oes`` store, a ROS 2 bag folder, a
    publisher archive (DSEC ``*_events_left.zip``, ``Caltech101.zip``, N-MNIST zips) or a dataset folder in its
    publisher layout (Gen1, 1Mpx, DSEC, M3ED, FRED, N-Caltech101, N-MNIST), which returns a :class:`DatasetView`.
    ``profile`` names a dataset profile (``event_vision_sdk.datasets.profiles()``) whose decode options apply.
    A ROS 1 bag with nanosecond stamps is opened with ``timestamp_unit="ns"``, and an MCAP file with several topics
    on its event topic, when no ``stream`` is given."""
    path = os.fspath(path)
    prof = _profile(profile)
    if format is not None:
        kwargs["format"] = format
    if os.path.isdir(path):
        layout, samples = detect(path)
        if layout == "ros2" and len(samples) == 1:
            return _open_file(samples[0].events, {**_decode_options(prof), **kwargs})
        if layout is not None:
            return _view(path, layout, samples, prof if prof is not None else profile, kwargs)
    elif path.lower().endswith(".zip") and zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            names = set(z.namelist())
        if "events.h5" in names:
            return _open_file(member_path(path, "events.h5"), {**_decode_options(prof or _try_profile("dsec")), **kwargs})
        fred = _zip_fred(path)
        if fred:
            return _view(path, "fred", fred, prof if prof is not None else (profile or "fred"), kwargs)
        found = _zip_bins(path)
        if found:
            layout = _class_layout(found)
            return _view(path, layout, found, prof if prof is not None else profile, kwargs)
    elif "format" not in kwargs and os.path.isfile(path) and _is_store(path):
        return StoreRecording(path)
    return _open_file(path, {**_decode_options(prof), **kwargs})
