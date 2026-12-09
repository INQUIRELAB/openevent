from __future__ import annotations

import mmap
import os
import threading
import time
import weakref
from collections import deque
from functools import partial

import numpy as np
import torch as _torch
import torch.multiprocessing as _mp
from torch.utils.data import DataLoader as _DataLoader
from torch.utils.data import get_worker_info as _worker_info

from . import _native as _ue

__all__ = ["DataLoader", "worker_threads"]

_ALIGN = 64
_MIN_BYTES = 1 << 16
_POPULATE = getattr(mmap, "MAP_POPULATE", 0)


def _cores():
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def worker_threads():
    info = _worker_info()
    if info is not None and _ue.get_threads() * info.num_workers > _cores():
        _ue.set_threads(max(1, _cores() // info.num_workers))


class _Ref:
    __slots__ = ("worker", "offset", "nbytes", "dtype", "shape", "end", "array")

    def __init__(self, worker, offset, nbytes, dtype, shape, end, array):
        self.worker, self.offset, self.nbytes, self.dtype = worker, offset, nbytes, dtype
        self.shape, self.end, self.array = shape, end, array


class _Ring:
    def __init__(self, workers, capacity):
        self.capacity = capacity
        self.data = mmap.mmap(-1, workers * capacity)
        self.meta = mmap.mmap(-1, max(mmap.PAGESIZE, workers * 8))
        self.tail = np.frombuffer(self.meta, np.int64)[:workers]
        self.held = [deque() for _ in range(workers)]
        self.freed = [set() for _ in range(workers)]
        self.lock = threading.RLock()

    def hold(self, worker, end):
        with self.lock:
            self.held[worker].append(end)

    def release(self, worker, end):
        with self.lock:
            held, freed = self.held[worker], self.freed[worker]
            freed.add(end)
            while held and held[0] in freed:
                e = held.popleft()
                freed.discard(e)
                self.tail[worker] = e


def _large(v):
    if isinstance(v, _torch.Tensor):
        return v.device.type == "cpu" and v.layout == _torch.strided and not v.is_quantized and v.numel() * v.element_size() >= _MIN_BYTES
    return isinstance(v, np.ndarray) and v.dtype.kind in "biufcmM" and v.nbytes >= _MIN_BYTES


def _walk(v, leaf):
    if isinstance(v, dict):
        return {k: _walk(x, leaf) for k, x in v.items()}
    if isinstance(v, list):
        return [_walk(x, leaf) for x in v]
    if isinstance(v, tuple):
        items = [_walk(x, leaf) for x in v]
        return type(v)(*items) if hasattr(v, "_fields") else tuple(items)
    return leaf(v)


class _Producer:
    def __init__(self, collate_fn, prefetch, slack):
        self.collate_fn, self.prefetch, self.slack, self.ring = collate_fn, prefetch, slack, None
        self._pid = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state["ring"] = None
        state["_pid"] = None
        return state

    def _fit(self, n):
        if not self.live:
            return 0
        start, end = self.live[0][1], self.live[-1][2]
        if end > start:
            return end if end + n <= self.eff else (0 if n <= start else None)
        return end if end + n <= start else None

    def _alloc(self, n):
        ring, cap = self.ring, self.ring.capacity
        self.eff = min(cap, max(self.eff, (self.prefetch + self.slack) * n))
        if n > cap:
            return None
        deadline = None
        while True:
            consumed = int(ring.tail[self.worker])
            while self.live and self.live[0][0] <= consumed:
                self.live.popleft()
            pos = self._fit(n)
            while pos is None and self.eff < cap:
                self.eff = min(cap, 2 * self.eff)
                pos = self._fit(n)
            if pos is not None:
                self.stalled = False
                self.head += n + _ALIGN
                self.live.append((self.head, pos, pos + n))
                return pos, self.head
            if self.stalled:
                return None
            if deadline is None:
                deadline = time.monotonic() + 1.0
            elif time.monotonic() > deadline:
                self.stalled = True
                return None
            time.sleep(0.0002)

    def __call__(self, batch):
        out = self.collate_fn(batch)
        info = _worker_info()
        if self.ring is None or info is None:
            return out
        if self._pid != os.getpid():
            self._pid, self.worker, self.head, self.live, self.eff, self.stalled = os.getpid(), info.id, 0, deque(), 0, False
        items = []
        _walk(out, lambda v: items.append(v) if _large(v) else None)
        if not items:
            return out
        sizes = [(v.numel() * v.element_size() if isinstance(v, _torch.Tensor) else v.nbytes) for v in items]
        total = sum(-(-s // _ALIGN) * _ALIGN for s in sizes)
        got = self._alloc(total)
        if got is None:
            return out
        pos, end = got
        base = self.worker * self.ring.capacity + pos
        refs = {}
        for v, s in zip(items, sizes):
            if isinstance(v, _torch.Tensor):
                _torch.frombuffer(self.ring.data, dtype=_torch.uint8, count=s, offset=base).copy_(v.detach().contiguous().view(-1).view(_torch.uint8))
                refs[id(v)] = _Ref(self.worker, base, s, v.dtype, tuple(v.shape), end, False)
            else:
                np.frombuffer(self.ring.data, np.uint8, s, base)[:] = np.ascontiguousarray(v).reshape(-1).view(np.uint8)
                refs[id(v)] = _Ref(self.worker, base, s, v.dtype.str, v.shape, end, True)
            base += -(-s // _ALIGN) * _ALIGN
        return _walk(out, lambda v: refs.get(id(v), v))


def _view(a, r):
    a = a.view(np.dtype(r.dtype)) if r.array else _torch.from_numpy(a).view(r.dtype)
    return a.reshape(r.shape)


class _Iter:
    def __init__(self, it, ring, pin, copy):
        self._it, self._ring, self._pin, self._copy = it, ring, pin, copy

    def __iter__(self):
        return self

    def __len__(self):
        return len(self._it)

    def _views(self, batch, refs):
        ring, w, end = self._ring, refs[0].worker, refs[0].end
        lo = min(r.offset for r in refs)
        base = np.frombuffer(ring.data, np.uint8, max(r.offset + r.nbytes for r in refs) - lo, lo)
        ring.hold(w, end)
        weakref.finalize(base, ring.release, w, end)
        taken = {id(r): _view(base[r.offset - lo:r.offset - lo + r.nbytes], r) for r in refs}
        return _walk(batch, lambda v: taken[id(v)] if isinstance(v, _Ref) else v)

    def __next__(self):
        batch = next(self._it)
        refs = []
        _walk(batch, lambda v: refs.append(v) if isinstance(v, _Ref) else None)
        if not refs:
            return batch
        if not (self._copy or self._pin):
            return self._views(batch, refs)
        out = None
        if not self._pin:
            total = sum(-(-r.nbytes // _ALIGN) * _ALIGN for r in refs)
            out = mmap.mmap(-1, max(total, 1), flags=mmap.MAP_PRIVATE | _POPULATE)
        pos, done, taken = 0, {}, {}
        for r in refs:
            src = np.frombuffer(self._ring.data, np.uint8, r.nbytes, r.offset)
            if out is None:
                dst = _torch.empty(r.nbytes, dtype=_torch.uint8, pin_memory=True)
                dst.numpy()[:] = src
                taken[id(r)] = dst.numpy().view(np.dtype(r.dtype)).reshape(r.shape) if r.array else dst.view(r.dtype).reshape(r.shape)
            else:
                a = np.frombuffer(out, np.uint8, r.nbytes, pos)
                a[:] = src
                pos += -(-r.nbytes // _ALIGN) * _ALIGN
                taken[id(r)] = _view(a, r)
            done[r.worker] = max(done.get(r.worker, 0), r.end)
        batch = _walk(batch, lambda v: taken[id(v)] if isinstance(v, _Ref) else v)
        for w, end in done.items():
            self._ring.tail[w] = end
        return batch


def _init_worker(user, worker_id):
    worker_threads()
    if user is not None:
        user(worker_id)


class DataLoader(_DataLoader):
    def __init__(self, dataset, *args, shared_memory_mb=512, copy=False, worker_init_fn=None, **kwargs):
        super().__init__(dataset, *args, worker_init_fn=partial(_init_worker, worker_init_fn), **kwargs)
        ctx = self.multiprocessing_context
        method = ctx.get_start_method() if ctx is not None else _mp.get_start_method()
        self._ring_bytes = (int(shared_memory_mb) << 20) // _ALIGN * _ALIGN
        self._ring_on = self.num_workers > 0 and method == "fork" and self._ring_bytes > 0
        self._ring = None
        self._copy = bool(copy)
        if self._ring_on:
            self.collate_fn = _Producer(self.collate_fn, self.prefetch_factor or 2, 1 if self._copy or self.pin_memory else 3)

    def __iter__(self):
        if not self._ring_on:
            return super().__iter__()
        if self._ring is None or not (self.persistent_workers and self._iterator is not None):
            try:
                self._ring = _Ring(self.num_workers, self._ring_bytes)
            except (OSError, ValueError, OverflowError):
                self._ring = None
            self.collate_fn.ring = self._ring
        if self._ring is None:
            return super().__iter__()
        return _Iter(super().__iter__(), self._ring, self.pin_memory, self._copy)
