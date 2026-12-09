import math
import os

import numpy as np

_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_esim_gpu.cu")
_BLOCK = 256
_LIM = 24
_BIG_CAP = 2048
_MAX_T = 1024


def lin_log_lut(threshold=20.0):
    x = np.arange(256, dtype=np.float64)
    f = (1.0 / threshold) * math.log(threshold)
    y = np.where(x <= threshold, x * f, np.log(np.maximum(x, 1e-300)))
    return (np.round(y * 1e8) / 1e8).astype(np.float32)


def log_lut(eps=1e-3):
    x = np.arange(256, dtype=np.float32) / np.float32(255.0)
    return np.log(x + np.float32(eps)).astype(np.float32)


class EsimGpu:
    def __init__(self, width, height, ct_pos=0.2, ct_neg=0.2, refractory_ns=0, lut=None, events_per_bucket=8):
        import cupy as cp
        self.cp = cp
        self.w, self.h, self.n = int(width), int(height), int(width) * int(height)
        if self.w <= 0 or self.h <= 0 or self.w > 65535 or self.h > 65535:
            raise ValueError(f"geometry {width}x{height}")
        if not (ct_pos > 0 and ct_neg > 0):
            raise ValueError("contrast thresholds must be positive")
        self.ct_pos, self.ct_neg, self.t_ref = np.float32(ct_pos), np.float32(ct_neg), np.int64(refractory_ns)
        lut = lin_log_lut() if lut is None else np.asarray(lut, np.float32)
        if lut.shape != (256,):
            raise ValueError("lut must hold 256 values")
        self.lut = cp.asarray(lut)
        self.per_bucket = int(events_per_bucket)
        mod = cp.RawModule(code=open(_SRC).read(), options=("-std=c++17",))
        self.k = {name: mod.get_function(name) for name in ("k_count", "k_emit", "k_tensor", "k_scatter", "k_sort_small", "k_sort_big", "k_scan", "k_scan_sums", "k_scan_add")}
        self.ref = cp.zeros(self.n, cp.float32)
        self.tlast = cp.zeros(self.n, cp.int64)
        self.prev = cp.zeros(self.n, cp.uint8)
        self.pcount = cp.zeros(self.n, cp.uint32)
        self.poff = cp.zeros(self.n, cp.uint32)
        self.psums = cp.zeros((self.n + 1023) // 1024, cp.uint32)
        self.prev_t = None
        self.nbig = cp.zeros(1, cp.uint32)
        self.total = cp.zeros(1, cp.uint32)
        self._nb_cap = 0

    def _buffers(self, nb):
        cp = self.cp
        if nb > self._nb_cap:
            self.hist = cp.zeros(nb, cp.uint32)
            self.off = cp.zeros(nb, cp.uint32)
            self.big = cp.zeros(nb, cp.uint32)
            self.cur = cp.zeros(nb, cp.uint32)
            self.sums = cp.zeros((nb + 1023) // 1024, cp.uint32)
            self._nb_cap = nb
        self.hist[:nb] = 0

    def reset(self):
        self.prev_t = None
        self.tlast[:] = 0

    def _take(self, frames, timestamps_ns):
        cp = self.cp
        fr = cp.asarray(frames)
        if fr.dtype != cp.uint8:
            raise TypeError("frames must be uint8")
        fr = cp.ascontiguousarray(fr.reshape(-1, self.n))
        ts = np.asarray(timestamps_ns, np.int64).reshape(-1)
        if len(ts) != fr.shape[0]:
            raise ValueError("one timestamp per frame")
        if len(ts) and self.prev_t is None:
            self.ref[:] = self.lut[fr[0]]
            self.prev[:] = fr[0]
            self.prev_t = int(ts[0])
            fr, ts = fr[1:], ts[1:]
        if len(ts) and (np.any(np.diff(ts) <= 0) or ts[0] <= self.prev_t):
            raise ValueError("timestamps must increase")
        return fr, ts

    def _commit(self, fr, ts):
        self.prev[:] = fr[len(ts) - 1]
        self.prev_t = int(ts[-1])

    def _smem(self, T):
        return 1024 + 16 * (T + 1)

    def fill(self, frames, timestamps_ns, out, t_begin, bin_ns):
        cp = self.cp
        if out.dtype != cp.uint32 or out.ndim != 4 or out.shape[1:] != (2, self.h, self.w) or not out.flags.c_contiguous:
            raise ValueError("out must be a contiguous uint32 array of shape (bins, 2, height, width)")
        fr, ts = self._take(frames, timestamps_ns)
        grid = ((self.n + _BLOCK - 1) // _BLOCK,)
        for a in range(0, len(ts), _MAX_T):
            f, t = fr[a:a + _MAX_T], ts[a:a + _MAX_T]
            T = len(t)
            tsd = cp.asarray(np.concatenate([[self.prev_t], t]).astype(np.int64))
            self.k["k_tensor"](grid, (_BLOCK,), (self.prev, f, np.int32(T), np.int32(self.n), np.int32(self.w), self.lut, self.ref, self.tlast, tsd,
                                                self.ct_neg, self.ct_pos, self.t_ref, np.int64(t_begin), np.int32(out.shape[0]), np.int64(bin_ns), out),
                               shared_mem=self._smem(T))
            self._commit(f, t)

    def push(self, frames, timestamps_ns):
        cp = self.cp
        fr, ts = self._take(frames, timestamps_ns)
        parts = [self._push(fr[a:a + _MAX_T], ts[a:a + _MAX_T]) for a in range(0, len(ts), _MAX_T)]
        parts = [p for p in parts if p is not None]
        if not parts:
            return None
        return Events(parts[0] if len(parts) == 1 else cp.concatenate(parts))

    def _push(self, fr, ts):
        cp = self.cp
        T = len(ts)
        tsd_h = np.concatenate([[self.prev_t], ts]).astype(np.int64)
        tsd = cp.asarray(tsd_h)
        grid = ((self.n + _BLOCK - 1) // _BLOCK,)
        sm = self._smem(T)
        icount = cp.zeros(T + 1, cp.uint32)
        self.k["k_count"](grid, (_BLOCK,), (self.prev, fr, np.int32(T), np.int32(self.n), np.int32(self.w), self.lut, self.ref, self.tlast, tsd,
                                           self.ct_neg, self.ct_pos, self.t_ref, self.pcount, icount), shared_mem=sm)
        nps = len(self.psums)
        self.k["k_scan"]((nps,), (1024,), (self.pcount, self.poff, self.psums, np.int32(self.n)))
        self.k["k_scan_sums"]((1,), (1024,), (self.psums, np.int32(nps), icount[T:]))
        self.k["k_scan_add"]((nps,), (1024,), (self.poff, self.psums, np.int32(self.n)))
        h = icount.get().astype(np.int64)
        total = int(h[T])
        if total == 0:
            self.k["k_emit"](grid, (_BLOCK,), (self.prev, fr, np.int32(T), np.int32(self.n), np.int32(self.w), self.lut, self.ref, self.tlast, tsd,
                                              tsd, tsd, self.ct_neg, self.ct_pos, self.t_ref, self.poff, self.pcount, self.pcount), shared_mem=sm)
            self._commit(fr, ts)
            return None
        k = h[:T] // self.per_bucket + 1
        base_h = np.zeros(T + 1, np.uint32)
        base_h[1:] = np.cumsum(k)
        scale_h = np.zeros(T + 1, np.float32)
        scale_h[:T] = (k / np.diff(tsd_h)).astype(np.float32)
        nb = int(base_h[-1])
        base, scale = cp.asarray(base_h), cp.asarray(scale_h)
        self._buffers(nb)
        raw = cp.empty((total, 8), cp.uint16)
        self.k["k_emit"](grid, (_BLOCK,), (self.prev, fr, np.int32(T), np.int32(self.n), np.int32(self.w), self.lut, self.ref, self.tlast, tsd,
                                          base, scale, self.ct_neg, self.ct_pos, self.t_ref, self.poff, self.hist, raw), shared_mem=sm)
        nsb = (nb + 1023) // 1024
        self.k["k_scan"]((nsb,), (1024,), (self.hist, self.off, self.sums, np.int32(nb)))
        self.k["k_scan_sums"]((1,), (1024,), (self.sums, np.int32(nsb), self.total))
        self.k["k_scan_add"]((nsb,), (1024,), (self.off, self.sums, np.int32(nb)))
        self.cur[:nb] = self.off[:nb]
        ev = cp.empty_like(raw)
        self.k["k_scatter"](((total + 255) // 256,), (256,), (raw, np.uint32(total), tsd, base, scale, np.int32(T), self.cur, ev), shared_mem=16 * (T + 1))
        self.nbig[:] = 0
        self.k["k_sort_small"](((nb + 255) // 256,), (256,), (self.off, self.hist, np.int32(nb), ev, self.big, self.nbig, np.int32(_LIM)))
        self.k["k_sort_big"]((256,), (512,), (self.off, self.hist, self.big, self.nbig, ev))
        nbig = int(self.nbig.get()[0])
        if nbig:
            big = self.big[:nbig]
            huge = big[self.hist[big] > _BIG_CAP]
            if huge.size:
                self._sort_huge(ev, huge)
        self._commit(fr, ts)
        return ev


    def _sort_huge(self, ev, huge):
        cp = self.cp
        st = self.off[huge].astype(cp.int64)
        ln = self.hist[huge].astype(cp.int64)
        tot = int(ln.sum())
        first = cp.cumsum(ln) - ln
        idx = cp.repeat(st - first, ln) + cp.arange(tot, dtype=cp.int64)
        sub = ev[idx]
        seg = cp.repeat(cp.arange(len(huge), dtype=cp.int64), ln)
        keys = cp.stack([sub.view(cp.int16)[:, 2].astype(cp.int64), sub[:, 0].astype(cp.int64), sub[:, 1].astype(cp.int64), sub.view(cp.int64)[:, 1], seg])
        ev[idx] = sub[cp.lexsort(keys)]


class Events:
    def __init__(self, raw):
        self.raw = raw

    def __len__(self):
        return int(self.raw.shape[0])

    @property
    def x(self):
        return self.raw[:, 0]

    @property
    def y(self):
        return self.raw[:, 1]

    @property
    def p(self):
        return self.raw.view("int16")[:, 2]

    @property
    def t(self):
        return self.raw.view("int64")[:, 1]
