import math
import os

import numpy as np
import torch as _torch

import event_vision_sdk as _ue
from . import _native


def _bbox_for(spec, path):
    if spec is None:
        return None
    if callable(spec):
        return spec(path)
    if isinstance(spec, dict):
        return spec.get(path, spec.get(os.fspath(path)))
    if spec is True:
        stem = os.path.splitext(os.fspath(path))[0]
        for cand in (stem + "_bbox.npy", stem.removesuffix("_td") + "_bbox.npy"):
            if os.path.exists(cand):
                return cand
        return None
    return spec


class AnytimeRawDataset(_torch.utils.data.IterableDataset):
    def __init__(self, files, *, window_us_range=(10_000, 150_000), sampling="log_uniform", random_phase=True,
                 dt_us_range=(10_000, 150_000), bins=10, counter_mode="saturate", cutoff=10, labels_fn=None,
                 bbox_npy=None, device=None, dtype=None, seed=0, open_kwargs=None):
        self.files = [os.fspath(f) for f in ([files] if isinstance(files, (str, os.PathLike)) else files)]
        if not self.files:
            raise ValueError("AnytimeRawDataset needs at least one recording")
        for name, (lo, hi) in (("window_us_range", window_us_range), ("dt_us_range", dt_us_range)):
            if not 0 < lo <= hi:
                raise ValueError(f"{name} must be (lo, hi) with 0 < lo <= hi, got {(lo, hi)}")
        if sampling not in ("log_uniform", "uniform"):
            raise ValueError("sampling must be 'log_uniform' or 'uniform'")
        if counter_mode not in ("saturate", "wrap_mod_256"):
            raise ValueError("counter_mode must be 'saturate' or 'wrap_mod_256'")
        if not 1 <= bins <= 255 or not 0 <= cutoff <= 255:
            raise ValueError("bins must lie in [1, 255] and cutoff in [0, 255]")
        self.window_us_range, self.dt_us_range = tuple(map(int, window_us_range)), tuple(map(int, dt_us_range))
        self.sampling, self.random_phase = sampling, bool(random_phase)
        self.bins, self.cutoff, self.counter_mode = int(bins), int(cutoff), counter_mode
        self.labels_fn, self.bbox_npy = labels_fn, bbox_npy
        self.device, self.dtype = device, dtype if dtype is not None else _torch.float32
        self.seed, self.epoch = int(seed), 0
        self.open_kwargs = dict(open_kwargs or {})

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def _draw(self, rng, lo, hi):
        if lo == hi:
            return lo
        if self.sampling == "uniform":
            return int(rng.integers(lo, hi + 1))
        return int(round(math.exp(rng.uniform(math.log(lo), math.log(hi)))))

    def _labels(self, path, boxes, t0, t1):
        if self.labels_fn is not None:
            return self.labels_fn(path, t0, t1)
        if boxes is None:
            return None
        t = boxes["t"] if "t" in boxes.dtype.names else boxes["ts"]
        return boxes[(t >= t0) & (t < t1)]

    def _recording(self, path, rng):
        rec = _ue.open(path, **self.open_kwargs)
        g = rec.geometry
        if g is None:
            raise ValueError(f"{path}: the recording does not state its sensor geometry")
        width, height = int(g[0]), int(g[1])
        win = _ue.EventWindows(rec)
        first, last = win.t_first, win.t_last
        if first is None or last is None:
            return
        bbox = _bbox_for(self.bbox_npy, path)
        boxes = np.load(bbox) if bbox is not None else None
        end = first + (self._draw(rng, *self.window_us_range) if self.random_phase else self.window_us_range[0])
        if self.random_phase:
            end += int(rng.integers(0, self.dt_us_range[0] + 1))
        reset, dt = True, 0
        while end <= last + 1:
            window = self._draw(rng, *self.window_us_range)
            t0 = max(first, end - window)
            x, y, p, t = win.arrays(t0, end)
            hist = _native.stacked_histogram(np.ascontiguousarray(x, np.uint16), np.ascontiguousarray(y, np.uint16), np.ascontiguousarray(p, np.uint8),
                                             np.ascontiguousarray(t, np.int64), np.zeros(1, np.int64), np.array([len(t)], np.int64),
                                             bins=self.bins, cutoff=self.cutoff, geometry=(width, height), wrap=self.counter_mode == "wrap_mod_256")
            tensor = _torch.from_numpy(hist[0])
            if self.device is not None:
                tensor = tensor.to(self.device, non_blocking=True)
            sample = {"tensor": tensor.to(self.dtype), "window_us": end - t0, "dt_us": dt, "end_us": int(end), "recording": path, "seq_reset": reset}
            labels = self._labels(path, boxes, t0, end)
            if labels is not None:
                sample["labels"] = labels
            yield sample
            reset = False
            dt = self._draw(rng, *self.dt_us_range)
            end += dt

    def __iter__(self):
        info = _torch.utils.data.get_worker_info()
        wid, nw = (info.id, info.num_workers) if info is not None else (0, 1)
        for k in range(wid, len(self.files), nw):
            rng = np.random.default_rng([self.seed, self.epoch, k])
            yield from self._recording(self.files[k], rng)
