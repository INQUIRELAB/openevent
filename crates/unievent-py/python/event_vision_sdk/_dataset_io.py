import io
import os
import zipfile

import numpy as np

DVSCLEAN_GEOMETRY = {"simulated": (1280, 720), "real": (1280, 800)}
_DVS_FIELDS = ("x", "y", "polarity", "timestamp")


def dvsclean_group(path):
    parts = os.fspath(path).replace("\\", "/").split("/")
    return "real" if "real_data" in parts else "simulated"


class DVSCleanRecording:
    format = "HDF5/DVSCLEAN"

    def __init__(self, path):
        import h5py
        self.path = os.fspath(path)
        with h5py.File(self.path, "r") as h:
            if "events" not in h or not isinstance(h["events"], h5py.Group):
                raise ValueError(f"{self.path}: a DVSCLEAN file holds an events group")
            e = h["events"]
            missing = [k for k in _DVS_FIELDS if k not in e]
            if missing:
                raise ValueError(f"{self.path}: events misses {missing}")
            self.n = int(e["timestamp"].shape[0])
            self.has_labels = "label" in e
            self.timestamp_dtype = str(e["timestamp"].dtype)
        self.geometry = DVSCLEAN_GEOMETRY[dvsclean_group(self.path)]

    def __len__(self):
        return self.n

    def __repr__(self):
        return f"DVSCleanRecording({self.path!r}, n={self.n}, labels={self.has_labels})"

    def columns(self, start=0, stop=None):
        import h5py
        stop = self.n if stop is None else min(int(stop), self.n)
        sl = slice(int(start), stop)
        with h5py.File(self.path, "r") as h:
            e = h["events"]
            raw_t = e["timestamp"][sl]
            t = np.rint(np.asarray(raw_t, np.float64) * 1e6).astype(np.int64) if raw_t.dtype.kind == "f" else np.asarray(raw_t, np.int64)
            return {"x": np.asarray(e["x"][sl], np.int64), "y": np.asarray(e["y"][sl], np.int64), "polarity": np.asarray(e["polarity"][sl]),
                    "t": t, "label": np.asarray(e["label"][sl]) if self.has_labels else None}

    def _events(self, c, layout):
        from . import Events
        rec = np.zeros(len(c["t"]), dtype=[("x", "<u2"), ("y", "<u2"), ("p", "u1"), ("t", "<i8")])
        rec["x"], rec["y"], rec["p"], rec["t"] = c["x"], c["y"], c["polarity"] > 0, c["t"]
        ev = Events.from_records(rec, self.geometry)
        return ev.as_soa() if layout == "soa" else ev

    def read(self, layout="aos"):
        return self._events(self.columns(), layout)

    def labels(self):
        return self.columns()["label"] if self.has_labels else None

    def stream(self, delta_t=None, n_events=None, start_ts=None, skip_empty=True, layout="aos"):
        if (delta_t is None) == (n_events is None):
            raise ValueError("stream takes delta_t or n_events")
        c = self.columns()
        t = c["t"]
        if n_events is not None:
            for a in range(0, len(t), int(n_events)):
                yield self._events({k: (v[a:a + int(n_events)] if v is not None else None) for k, v in c.items()}, layout)
            return
        if not len(t):
            return
        dt = int(delta_t)
        t0 = int(t[0]) if start_ts is None else int(start_ts)
        end = t0 + dt
        last = int(t[-1])
        while end - dt <= last:
            a, b = np.searchsorted(t, [end - dt, end], side="left")
            if b > a or not skip_empty:
                yield self._events({k: (v[a:b] if v is not None else None) for k, v in c.items()}, layout)
            end += dt


def _zip_member(archive, suffix):
    with zipfile.ZipFile(archive) as z:
        names = [n for n in z.namelist() if not n.endswith("/") and n.split("/")[-1] == suffix]
    return names


def open_events(dataset, path):
    path = os.fspath(path)
    if dataset == "dvsclean":
        return DVSCleanRecording(path)
    if path.lower().endswith(".zip"):
        from . import _universal as U
        if dataset == "fred":
            v = U.open(path)
            if not isinstance(v, U.DatasetView) or len(v) != 1:
                raise ValueError(f"{path}: a FRED archive holds one Event/events.hdf5, found {getattr(v, 'samples', None)}")
            return v[0]
        if dataset in ("dsec", "dsec-det"):
            if not _zip_member(path, "events.h5"):
                raise ValueError(f"{path}: a DSEC events archive holds events.h5")
            return U.open(path)
        return U.open(path)
    from . import open as _open
    return _open(path)


def _dsec_det_tracks(archive, sequence, split=None):
    order = [s for s in (split, "train", "test") if s in ("train", "test")]
    with zipfile.ZipFile(archive) as outer:
        inner_names = set(outer.namelist())
        for s in dict.fromkeys(order):
            name = f"{s}_object_detections.zip"
            if name not in inner_names:
                continue
            with zipfile.ZipFile(io.BytesIO(outer.read(name))) as inner:
                want = f"{s}/{sequence}/object_detections/left/tracks.npy"
                if want in inner.namelist():
                    return np.load(io.BytesIO(inner.read(want)))
    raise ValueError(f"{archive}: no tracks.npy for {sequence}")


def read_labels(dataset, ref, clip_id=None, split=None):
    if ref is None:
        return None
    if dataset == "dsec-det":
        archive, sequence = ref
        return _dsec_det_tracks(archive, sequence, split)
    ref = os.fspath(ref)
    if dataset == "m3ed":
        import h5py
        with h5py.File(ref, "r") as h:
            return {"ts": np.asarray(h["ts"][()], np.int64).ravel(), "Cn_T_C0": np.asarray(h["Cn_T_C0"][()], np.float64)}
    if dataset == "dsec":
        return np.loadtxt(ref, dtype=np.int64, ndmin=1)
    if dataset == "fred":
        from . import _universal as U
        return U.open(ref).labels(0)
    if dataset == "dvsclean":
        return DVSCleanRecording(ref).labels()
    return np.load(ref)
