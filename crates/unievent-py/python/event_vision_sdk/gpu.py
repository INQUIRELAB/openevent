import glob
import os
import queue
import threading

import numpy as np
import torch

from . import EVENT_DTYPE
from . import open as _open
from .input import settings
from .cuda import _packed_kind

_REC = EVENT_DTYPE.itemsize


def _estimate(path):
    size = os.path.getsize(path)
    if path.endswith(".dat"):
        return size // 8 + 1
    return size // 2 + 1


def _rec_columns(rec):
    n = rec.numel() // _REC
    v16 = rec.view(torch.int16).view(n, 8)
    return v16[:, 0].to(torch.int32) & 0xFFFF, v16[:, 1].to(torch.int32) & 0xFFFF, v16[:, 2], rec.view(torch.int64).view(n, 2)[:, 1].contiguous()


class _Rvt:
    def __init__(self, height, width, batch, window_us, device, common, bins=10, downsample=1, cutoff=10, closed=False, nearest=False):
        self.h, self.w, self.b, self.L, self.dev, self.common = height, width, batch, window_us, device, common
        self.bins, self.f, self.cutoff, self.closed = bins, downsample, cutoff, closed
        self.nearest = bool(nearest) and downsample > 1
        self.plane = height * width
        self.cell = 2 * bins * self.plane
        self.acc = None
        self.out = None
        self.ones = None
        self.last = [None, None]
        self.slot = 0

    def _init_bufs(self):
        if self.acc is None:
            self.acc = [torch.zeros(self.b * self.cell, dtype=torch.int32, device=self.dev) for _ in range(2)]
            self.out = [torch.empty(self.b, 2 * self.bins, self.h, self.w, dtype=torch.uint8, device=self.dev) for _ in range(2)]
            self.ones = torch.ones(1, dtype=torch.int32, device=self.dev)

    def _accumulate(self, idx, nwin):
        self._init_bufs()
        s = self.slot
        self.slot ^= 1
        acc = self.acc[s]
        if self.last[s] is not None:
            acc.index_fill_(0, self.last[s], 0)
        acc.index_add_(0, idx, self.ones.expand(idx.numel()))
        self.last[s] = idx
        out = self.out[s][:nwin]
        used = acc[: nwin * self.cell]
        out.view(-1).copy_(used.bitwise_and(255).clamp_(max=self.cutoff) if self.closed else used.clamp(max=self.cutoff))
        return out

    def _runmax(self, t):
        if not bool((t[1:] < t[:-1]).any()):
            return t
        n = t.numel()
        k = 4096
        m = -(-n // k)
        pad = torch.full((m * k - n,), torch.iinfo(torch.int64).min, dtype=t.dtype, device=self.dev)
        b = torch.cat([t, pad]).view(m, k).cummax(1).values
        carry = b[:, -1].cummax(0).values
        b[1:] = torch.maximum(b[1:], carry[:-1, None])
        return b.view(-1)[:n]

    def windows(self, rec):
        if rec.numel() // _REC == 0:
            return
        yield from self.columns(*_rec_columns(rec))

    def columns(self, x, y, p, t):
        if t.numel() == 0:
            return
        if self.closed:
            t = self._runmax(t)
        if int(t[0]) < 0 or (not self.closed and bool((t[1:] < t[:-1]).any())):
            yield from self.common.columns(x, y, p, t)
            return
        H, W, L, B, P, C, bins = self.h, self.w, self.L, self.b, self.plane, self.cell, self.bins
        sel = None
        if self.nearest:
            sel = ((x % self.f) == self.f // 2) & ((y % self.f) == self.f // 2)
        if self.f > 1:
            x, y = x // self.f, y // self.f
        keep = (x >= 0) & (x < W) & (y >= 0) & (y < H)
        if not bool(keep.all()):
            i = int(torch.nonzero(~keep)[0])
            name, value = ("x", x[i]) if not 0 <= int(x[i]) < W else ("y", y[i])
            raise ValueError(f"event {i}: {name} = {int(value)} outside the geometry")
        nw = -(-(int(t.max()) + 1) // L)
        pix = (p > 0).to(torch.int64) * (bins * P) + y.to(torch.int64) * W + x.to(torch.int64)
        if self.closed:
            w = torch.div(t + 1, L, rounding_mode="floor")
            sec = ((t + 1) % L == 0) & (w >= 1)
            w2, t2, pix2 = w[sec] - 1, t[sec], pix[sec]
            sel2 = sel[sec] if sel is not None else None
        else:
            w = torch.div(t, L, rounding_mode="floor")
            w2, t2, pix2 = w[:0], t[:0], pix[:0]
        ar = torch.arange(nw, device=self.dev)
        s = torch.searchsorted(w, ar)
        e = torch.searchsorted(w, ar, right=True)
        has = e > s
        big = torch.iinfo(torch.int64).max
        lo = torch.where(has, t[s.clamp(max=max(t.numel() - 1, 0))], big)
        hi = torch.where(has, t[(e - 1).clamp(min=0)], -1)
        if w2.numel():
            m2 = w2 < nw
            lo = lo.scatter_reduce(0, w2[m2], t2[m2], "amin")
            hi = hi.scatter_reduce(0, w2[m2], t2[m2], "amax")
        lo = torch.cat([lo, lo.new_zeros(1)])
        span = torch.cat([(hi - lo[:nw]).clamp_(min=1), lo.new_ones(1)])

        def cellidx(ww, tt, pp):
            wc = ww.clamp(max=nw)
            b = torch.div((tt - lo[wc]) * bins, span[wc], rounding_mode="floor").clamp_(max=bins - 1)
            return ww * C + b * P + pp

        i1, i2 = cellidx(w, t, pix), cellidx(w2, t2, pix2)
        edges = torch.arange(0, nw + B, B, device=self.dev).clamp_(max=nw)
        c1 = torch.searchsorted(w, edges).tolist()
        c2 = torch.searchsorted(w2, edges).tolist()
        for j in range(len(c1) - 1):
            j0 = j * B
            k = min(B, nw - j0)
            if k <= 0:
                break
            idx = torch.cat([i1[c1[j]:c1[j + 1]], i2[c2[j]:c2[j + 1]]]) - j0 * C
            if sel is not None:
                m = torch.cat([sel[c1[j]:c1[j + 1]], sel2[c2[j]:c2[j + 1]] if sel2 is not None else sel[:0]])
                idx = idx[m]
            yield j0, self._accumulate(idx, k)


def _nvrtc_paths():
    root = os.path.join(os.path.dirname(torch.__file__), "..", "nvidia", "cuda_nvrtc")
    return sorted(glob.glob(os.path.join(root, "lib", "libnvrtc.so*"))) + sorted(glob.glob(os.path.join(root, "bin", "nvrtc64_*.dll")))


class _Native:
    def __init__(self, rvt, height, width, fill="auto"):
        from ._native import RvtGpu
        dev = rvt.dev
        self.r, self.h, self.w = rvt, height, width
        self.k = RvtGpu(dev.index if dev.index is not None else torch.cuda.current_device(), _nvrtc_paths())
        self.k.set_fast(fill != "base")
        self.events = 0
        self.reason = None
        self.kernel = None

    @classmethod
    def make(cls, rvt, height, width, fill="auto"):
        try:
            return cls(rvt, height, width, fill), None
        except Exception as e:
            return None, f"native GPU path unavailable: {type(e).__name__}: {e}"

    def plan(self, g, kind, ends=None):
        r = self.r
        st = torch.cuda.current_stream(r.dev).cuda_stream
        got, self.reason = self.k.plan(g.data_ptr(), g.numel(), kind, self.h, self.w, r.h, r.w, r.f | (NEAREST if r.nearest else 0), r.bins, r.cutoff, r.closed, r.L, st, ends)
        self.kernel = None if got is None else self.k.kernel()
        if got is None:
            return None
        nw, self.events = got
        return nw

    def take(self, nw):
        r = self.r
        out = torch.empty(nw, 2 * r.bins, r.h, r.w, dtype=torch.uint8, device=r.dev)
        self.k.fill(out.data_ptr(), 0, nw, torch.cuda.current_stream(r.dev).cuda_stream)
        return out

    def __call__(self, g, kind, ends=None):
        nw = self.plan(g, kind, ends)
        if nw is None:
            return None
        b = self.r.b
        if nw * 2 * self.r.bins * self.r.h * self.r.w > take_bytes():
            return self.chunks(nw, b)
        out = self.take(nw)
        return ((j0, out[j0:j0 + b]) for j0 in range(0, nw, b))

    def chunks(self, nw, b=None):
        r = self.r
        st = torch.cuda.current_stream(r.dev).cuda_stream
        if b is None:
            b = r.b
        for j0 in range(0, nw, b):
            n = min(b, nw - j0)
            out = torch.empty(n, 2 * r.bins, r.h, r.w, dtype=torch.uint8, device=r.dev)
            self.k.fill(out.data_ptr(), j0, n, st)
            yield j0, out


NEAREST = 0x100
RESIZE = ("sum", "nearest")


def take_bytes():
    return int(os.environ.get("EVS_GPU_TAKE_BYTES", 4 << 30))


def _inside(x, y, p, t, height, width):
    keep = (x < width) & (y < height)
    return (x, y, p, t) if bool(keep.all()) else (x[keep], y[keep], p[keep], t[keep])


class _CommonStream:
    def __init__(self, input, height, width, batch, device):
        self.input, self.h, self.w, self.b, self.dev = input, height, width, batch, device

    def windows(self, rec):
        if rec.numel() // _REC == 0:
            return
        yield from self.columns(*_rec_columns(rec))

    def columns(self, x, y, p, t):
        if self.input.native:
            x, y, p = x.cpu().numpy(), y.cpu().numpy(), p.cpu().numpy()
        group, first = [], 0
        for w in self.input.windows([(x, y, p, t.cpu().numpy())], (self.w, self.h), origin=0, device=self.dev):
            group.append(w.tensor.to(self.dev))
            if len(group) == self.b:
                yield first, torch.stack(group)
                first, group = first + len(group), []
        if group:
            yield first, torch.stack(group)


def _dat_columns(b):
    n = b.numel() // 8
    w = b[: 8 * n].view(torch.int32).view(n, 2)
    t = w[:, 0].to(torch.int64) & 0xFFFFFFFF
    d = w[:, 1]
    return d & 0x3FFF, (d >> 14) & 0x3FFF, (d >> 28) & 0xF, t


def _last(mask, idx):
    pos = torch.nonzero(mask).squeeze(1).to(idx.dtype)
    pos = torch.cat([pos.new_full((1,), -1), pos])
    return pos[torch.cumsum(mask, 0, dtype=torch.int64)]


def _evt3_columns(b, height, width, chunk=1 << 24, margin=1 << 16):
    n = b.numel() // 2
    w16 = b[: 2 * n].view(torch.int16)
    th = torch.nonzero(((w16 >> 12) & 0xF) == 8).squeeze(1)
    if th.numel() == 0:
        return None
    hv = (w16[th].to(torch.int32) & 0xFFF).to(torch.int64)
    prev = torch.cat([(hv[:1] - 1).clamp_(min=0), hv[:-1]])
    wrap = prev >= hv + 2048
    if bool(((hv < prev) & ~wrap).any()):
        return None
    st = (th, hv, torch.cumsum(wrap, 0), hv != prev, (hv[0] - 1).clamp(min=0) << 12)
    f0 = int(th[0])
    parts = []
    s = f0
    while s < n:
        e = min(n, s + chunk)
        m = margin
        while True:
            a = max(f0, s - m)
            r = _evt3_window(w16[a:min(n, e + 2)], s - a, e - a, a, a == f0, st, height, width)
            if r is not None:
                break
            m *= 4
        parts.append(r)
        s = e
    return [torch.cat(z) for z in zip(*parts)]


def _evt3_window(ww, lo, hi, a, start, st, height, width):
    th, hv, loops, chg, shift = st
    dev = ww.device
    w = ww.to(torch.int32) & 0xFFFF
    ty = w >> 12
    c = w & 0xFFF
    n = w.numel()
    idx = torch.arange(n, device=dev, dtype=torch.int32)
    emit = (idx >= lo) & (idx < hi)
    g0 = int(torch.searchsorted(th, torch.tensor([a], device=dev))[0])
    is_th = ty == 8
    rank = torch.cumsum(is_th, 0, dtype=torch.int32) - 1 + g0
    tl = torch.nonzero(is_th).squeeze(1)
    cm = torch.zeros(n, dtype=torch.bool, device=dev)
    cm[tl] = chg[g0:g0 + tl.numel()]
    lct = _last(cm, idx)
    ltl = _last(ty == 6, idx)
    ly = _last((ty == 0) | (ty == 1), idx)
    lvb = _last(ty == 3, idx)
    t1 = torch.cat([ty[1:], ty.new_zeros(1)])
    t2 = torch.cat([ty[2:], ty.new_zeros(2)])
    lyc = ly.clamp(min=0)
    yv = c[lyc]
    row = (ly >= 0) & (ty[lyc] == 0) & (yv < height)
    gsr = (ty == 4) & (t1 == 4) & (t2 == 5)
    if not start:
        evw = ((ty == 2) | gsr) & emit
        bad = evw & ((ly < 0) | ((ltl < 0) & (lct < 0))) | (gsr & emit & row & (lvb < 0))
        if bool(bad.any()):
            return None
    rank = rank.clamp(min=0)
    low = torch.where(ltl > lct, c[ltl.clamp(min=0)], 0).to(torch.int64)
    time = (loops[rank] << 24 | hv[rank] << 12 | low) - shift
    ax = torch.nonzero((ty == 2) & row & emit).squeeze(1)
    gs = gsr & row
    gcum = torch.cumsum(gs, 0, dtype=torch.int32)
    lvc = lvb.clamp(min=0)
    gi = torch.nonzero(gs & emit).squeeze(1)
    vb = c[lvc[gi]]
    base = (vb & 0x7FF) + 32 * (gcum[gi] - gcum[lvc[gi]] - 1)
    ok = (lvb[gi] >= 0) & (base + 32 <= width)
    gi, vb, base = gi[ok], vb[ok], base[ok]
    mask = c[gi].to(torch.int64) | c[gi + 1].to(torch.int64) << 12 | (c[gi + 2] & 0xFF).to(torch.int64) << 24
    bits = ((mask[:, None] >> torch.arange(32, device=dev)) & 1).bool()
    cg = bits.sum(1, dtype=torch.int32)
    cnt = torch.zeros(n, dtype=torch.int32, device=dev)
    cnt[ax] = 1
    cnt[gi] = cg
    off = torch.cumsum(cnt, 0) - cnt
    m = int(off[-1] + cnt[-1])
    x = torch.empty(m, dtype=torch.int32, device=dev)
    y = torch.empty(m, dtype=torch.int32, device=dev)
    p = torch.empty(m, dtype=torch.int32, device=dev)
    t = torch.empty(m, dtype=torch.int64, device=dev)
    pa = off[ax]
    ca = c[ax]
    x[pa], y[pa], p[pa], t[pa] = ca & 0x7FF, yv[ax], (ca >> 11) & 1, time[ax]
    nz = torch.nonzero(bits)
    g, bi = nz[:, 0], nz[:, 1]
    sg = torch.cumsum(cg, 0) - cg
    pg = off[gi][g] + (torch.arange(g.numel(), device=dev) - sg[g])
    wg = gi[g]
    x[pg], y[pg], p[pg], t[pg] = base[g] + bi.to(torch.int32), yv[wg], ((vb >> 11) & 1)[g], time[wg]
    return x, y, p, t


_H5 = None
_H5_INIT = threading.Lock()


def _h5_tools():
    global _H5
    with _H5_INIT:
        if _H5 is not None:
            return _H5
        try:
            import ctypes
            import h5py
            import hdf5plugin
            import numba
            lib = ctypes.CDLL(os.path.join(hdf5plugin.PLUGIN_PATH, "libh5blosc.so"))
            fn = lib.blosc_decompress_ctx
            fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
            fn.restype = ctypes.c_int

            @numba.njit(nogil=True)
            def dec(buf, offs, idx, out, base, csz):
                b = buf.ctypes.data
                o = out.ctypes.data + base
                for i in range(offs.size):
                    if fn(b + offs[i], o + idx[i] * csz, csz, 1) != csz:
                        return i
                return -1

            _H5 = (h5py, dec, threading.Lock())
        except Exception:
            _H5 = False
        return _H5


def _h5_index(path):
    tools = _h5_tools()
    if not tools:
        return None
    h5py, _, lock = tools
    cols = []
    with lock, h5py.File(path, "r") as f:
        g = f.get("events", f)
        if not all(isinstance(g.get(k), h5py.Dataset) for k in "xypt"):
            return None
        n0 = None
        for k in "xypt":
            d = g[k]
            pl = d.id.get_create_plist()
            if d.ndim != 1 or d.chunks is None or pl.get_nfilters() != 1 or pl.get_filter(0)[0] != 32001:
                return None
            if n0 is None:
                n0 = d.shape[0]
            if d.shape[0] != n0:
                return None
            rows = d.chunks[0]
            offs, idx, ok = [], [], [True]

            def cb(c):
                if c.filter_mask:
                    ok[0] = False
                offs.append(c.byte_offset)
                idx.append(c.chunk_offset[0] // rows)

            d.id.chunk_iter(cb)
            if not ok[0] or len(idx) * rows < n0:
                return None
            cols.append((d.dtype, rows * d.dtype.itemsize, np.array(offs, np.int64), np.array(idx, np.int64)))
    return n0, cols


def _h5_torch(g, n, dt, base):
    k = dt.itemsize
    v = g[base:base + n * k]
    if dt.kind == "f" or k not in (1, 2, 4, 8):
        return None
    raw = v.view({1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[k])
    if dt.kind == "u" and k < 4:
        return raw.to(torch.int32) & ((1 << (8 * k)) - 1)
    if dt.kind == "u" and k == 4:
        return raw.to(torch.int64) & 0xFFFFFFFF
    return raw


_PIECE = 32 << 20


class _Up:
    def __init__(self, device):
        self.s = torch.cuda.Stream(device)
        self.dev = device
        self.st = [torch.empty(_PIECE, dtype=torch.uint8).pin_memory() for _ in range(2)]
        self.np = [t.numpy() for t in self.st]
        self.ev = [None, None]
        self.k = 0

    def alloc(self, nb):
        with torch.cuda.stream(self.s):
            return torch.empty(nb, dtype=torch.uint8, device=self.dev)

    def buf(self):
        k = self.k
        if self.ev[k] is not None:
            self.ev[k].synchronize()
        return k, self.np[k]

    def push(self, k, g, off, nb):
        with torch.cuda.stream(self.s):
            g[off:off + nb].copy_(self.st[k][:nb], non_blocking=True)
            e = torch.cuda.Event()
            e.record(self.s)
        self.ev[k] = e
        self.k ^= 1

    def done(self):
        e = torch.cuda.Event()
        e.record(self.s)
        return e


_RPIECE = 8 << 20


class _Readers:
    def __init__(self, device, n):
        self.dev = device
        self.q = queue.SimpleQueue()
        self.th = [threading.Thread(target=self._run, daemon=True) for _ in range(n)]
        for t in self.th:
            t.start()

    def _run(self):
        s = torch.cuda.Stream(self.dev)
        st = [torch.empty(_RPIECE, dtype=torch.uint8).pin_memory() for _ in range(2)]
        mv = [memoryview(t.numpy()) for t in st]
        ev = [None, None]
        k = 0
        while True:
            job = self.q.get()
            if job is None:
                return
            fd, g, foff, goff, nb, done = job
            try:
                if ev[k] is not None:
                    ev[k].synchronize()
                m = os.preadv(fd, [mv[k][:nb]], foff)
                if m != nb:
                    raise OSError(f"short read: {m} of {nb} bytes at {foff}")
                with torch.cuda.stream(s):
                    g[goff:goff + nb].copy_(st[k][:nb], non_blocking=True)
                    e = torch.cuda.Event()
                    e.record(s)
                ev[k] = e
                k ^= 1
                done(e, None)
            except BaseException as x:
                done(None, x)

    def load(self, path, at, up):
        nb = os.path.getsize(path) - at
        g = up.alloc(nb)
        if nb <= 0:
            return g[:0]
        evs, errs = [], []
        cv = threading.Condition()
        n = -(-nb // _RPIECE)

        def done(e, x):
            with cv:
                (errs if x is not None else evs).append(x if x is not None else e)
                cv.notify()

        fd = os.open(path, os.O_RDONLY)
        try:
            up.s.synchronize()
            for a in range(0, nb, _RPIECE):
                self.q.put((fd, g, at + a, a, min(_RPIECE, nb - a), done))
            with cv:
                while len(evs) + len(errs) < n:
                    cv.wait()
        finally:
            os.close(fd)
        if errs:
            raise errs[0]
        for e in evs:
            up.s.wait_event(e)
        return g

    def close(self):
        for _ in self.th:
            self.q.put(None)
        for t in self.th:
            t.join()
        self.th = []


class RvtStream:
    def __init__(self, paths, *, height, width, batch=128, window_us=None, producers=8, device="cuda", open_kwargs=None,
                 gpu_decode=True, input=None, fill="auto", readers=0, resize="sum", window_ends=None):
        if fill not in ("auto", "base"):
            raise ValueError(f"fill {fill!r} is neither 'auto' nor 'base'")
        if resize not in RESIZE:
            raise ValueError(f"resize {resize!r} is neither 'sum' nor 'nearest'")
        self.fill = fill
        self.resize = resize
        self.readers = max(0, int(readers))
        self._pool = None
        self.paths = list(paths)
        self.input = settings(input, window_us)
        self.window_ends = None if window_ends is None else [list(ends) for ends in window_ends]
        if self.window_ends is not None:
            if len(self.window_ends) != len(self.paths) or any(not ends for ends in self.window_ends):
                raise ValueError("provide one nonempty window-end schedule per recording")
            if self.input.params["preset"] != "rvt_2024" or not gpu_decode or torch.device(device).type != "cuda":
                raise ValueError("window_ends requires CUDA packed decode with preset rvt_2024")
            for ends in self.window_ends:
                try:
                    ea = np.asarray(ends, dtype=np.int64)
                except OverflowError:
                    raise ValueError("window ends must be nonnegative and strictly increasing") from None
                if ea.ndim != 1 or int(ea[0]) < 0 or int(ea[-1]) >= 2**63 - 1 or (ea.size > 1 and bool((ea[1:] <= ea[:-1]).any())):
                    raise ValueError("window ends must be nonnegative and strictly increasing")
        self.h, self.w, self.batch, self.L = height, width, batch, self.input.window_us
        self.producers = max(1, int(producers))
        self.device = torch.device(device)
        self.kw = dict(open_kwargs or {})
        self.gpu_decode = gpu_decode
        self.native = True
        self.native_files = 0
        self.native_error = None
        self.events = 0
        self.fallbacks = []
        self.k7_files = 0

    def _builder(self):
        common = _CommonStream(self.input, self.h, self.w, self.batch, self.device)
        p = self.input.params
        if not self.input.native or p["preset"] not in ("rvt", "rvt_2024") or set(p) - {"preset", "bins", "cutoff"}:
            if self.resize == "nearest":
                raise ValueError("resize=nearest needs the rvt or rvt_2024 preset")
            return common
        bins, cutoff = p["bins"], p.get("cutoff", 10)
        if not (isinstance(bins, int) and isinstance(cutoff, int) and 1 <= bins <= 255 and 0 <= cutoff <= 255):
            return common
        w, h = self.input.output((self.w, self.h))
        return _Rvt(h, w, self.batch, self.L, self.device, common, bins, self.input.downsample, cutoff, p["preset"] == "rvt_2024",
                    nearest=self.resize == "nearest")

    def _load_h5(self, path, up):
        buf = np.fromfile(path, dtype=np.uint8)
        ix = _h5_index(path)
        if ix is None:
            return None
        n, cols = ix
        meta, base = [], 0
        for dt, csz, offs, idx in cols:
            if not np.array_equal(idx, np.arange(idx.size)):
                return None
            meta.append((dt, base))
            base += -(-idx.size * csz // 256) * 256
        g = up.alloc(base)
        dec = _h5_tools()[1]
        for (dt, csz, offs, idx), (_, b0) in zip(cols, meta):
            per = max(1, _PIECE // csz)
            for a in range(0, offs.size, per):
                b = min(offs.size, a + per)
                k, sb = up.buf()
                if dec(buf, offs[a:b], idx[a:b] - a, sb, 0, csz) >= 0:
                    return None
                up.push(k, g, b0 + a * csz, (b - a) * csz)
        return g, (n, meta)

    def _load_raw(self, path, at, up):
        nb = os.path.getsize(path) - at
        g = up.alloc(nb)
        off = 0
        with open(path, "rb", buffering=0) as f:
            f.seek(at)
            while off < nb:
                k, b = up.buf()
                m = f.readinto(memoryview(b)[:min(_PIECE, nb - off)])
                if not m:
                    break
                up.push(k, g, off, m)
                off += m
        return g[:off]

    def _load_events(self, path, up):
        try:
            rec = _open(path, **self.kw)
            out = np.empty(max(_estimate(path), 1), EVENT_DTYPE)
            n = rec.read_into(out)
            if n > len(out):
                out = np.empty(n, EVENT_DTYPE)
                n = rec.read_into(out)
        except ValueError:
            ev = _open(path, **self.kw).read(layout="soa")
            n = len(ev.t)
            out = np.empty(max(n, 1), EVENT_DTYPE)
            for k in ("x", "y", "p", "t"):
                out[k][:n] = getattr(ev, k)
        with torch.cuda.stream(up.s):
            return torch.from_numpy(out[:n].view(np.uint8)).to(self.device)

    def _produce(self, todo, ready, gate, err):
        try:
            up = _Up(self.device)
            while True:
                try:
                    i = todo.get_nowait()
                except queue.Empty:
                    return
                path = self.paths[i]
                gate.acquire()
                kind, at = _packed_kind(path) if self.gpu_decode else (None, 0)
                got = None
                if kind:
                    got = (self._pool.load(path, at, up) if self._pool is not None else self._load_raw(path, at, up)), kind
                elif self.gpu_decode and path.endswith((".h5", ".hdf5")):
                    got = self._load_h5(path, up)
                if got is None:
                    got = self._load_events(path, up), None
                ready.put((i, got[0], got[1], up.done()))
        except BaseException as e:
            err.append(e)
        finally:
            ready.put(None)

    def _fallback_one(self, i, rvt, kind, at):
        up = _Up(self.device)
        g = self._load_raw(self.paths[i], at, up) if kind else self._load_events(self.paths[i], up)
        main = torch.cuda.current_stream(self.device)
        main.wait_event(up.done())
        g.record_stream(main)
        if kind in ("evt3", "dat") and self.window_ends is not None:
            fast, ferr = _Native.make(rvt, self.h, self.w, "base")
            parts = fast(g, kind, self.window_ends[i]) if fast is not None else None
            if parts is not None:
                self.native_files += 1
                self.events += fast.events
                for j0, out in parts:
                    yield i, j0, out
                return
            raise RuntimeError(f"scheduled packed decode failed for {self.paths[i]}: {fast.reason if fast is not None else ferr}")
        for j0, out in self._common(i, g, kind, rvt):
            yield i, j0, out

    def _iter_stream(self, rvt, kinds):
        from ._native import StreamGpu
        dev_idx = self.device.index if self.device.index is not None else torch.cuda.current_device()
        io_env = os.environ.get("EVS_GPU_IO_THREADS")
        if io_env is not None:
            io_threads = max(1, int(io_env))
        elif self.readers > 0:
            io_threads = min(self.readers, 16)
        else:
            io_threads = 4
        specs = []
        max_bytes = 0
        max_ends = 0
        total_ends = 0
        for i, (path, (_, at)) in enumerate(zip(self.paths, kinds)):
            nb = max(0, os.path.getsize(path) - at)
            if nb > max_bytes:
                max_bytes = nb
            ends = [] if self.window_ends is None else self.window_ends[i]
            if len(ends) > max_ends:
                max_ends = len(ends)
            total_ends += len(ends)
            specs.append((path, at, nb, ends))
        chunk_env = int(os.environ.get("EVS_GPU_CHUNK_MB", "24"))
        chunk_def = max(65536, min(max(chunk_env, 1), 128) << 20)
        b_alloc = self.batch
        if self.window_ends is not None:
            b_alloc = min(b_alloc, max(len(e) for e in self.window_ends))
        sparse_mode = False
        if rvt.closed and self.window_ends is not None and os.environ.get("EVS_GPU_SPARSE", "1") != "0" and not (len(specs) == 1 and max_bytes <= chunk_def):
            tot_b = sum(sp[2] for sp in specs)
            if tot_b >= (1 << 20):
                tot_cov = 0
                tot_last = 0
                for ends in self.window_ends:
                    if ends:
                        a = np.asarray(ends, dtype=np.int64)
                        if a.size == 1:
                            tot_cov += max(0, int(a[0]) - max(0, int(a[0]) - rvt.L))
                        else:
                            s0 = np.maximum(0, a - rvt.L)
                            e_acc = np.maximum.accumulate(a)
                            gap = s0[1:] > (e_acc[:-1] + 4096)
                            starts = np.concatenate((s0[:1], s0[1:][gap]))
                            stops = np.concatenate((e_acc[:-1][gap], e_acc[-1:]))
                            tot_cov += int(np.maximum(0, stops - starts).sum())
                        tot_last += max(0, int(a[-1]))
                sparse_mode = tot_last > 0 and tot_cov * 100 < tot_last * 85
        single_shot = (not sparse_mode) and len(specs) == 1 and max_bytes <= chunk_def
        fp_env = os.environ.get("EVS_GPU_FILEPAR", "1") != "0"
        file_par = (not sparse_mode) and fp_env and (not single_shot) and len(specs) >= 2 and io_threads >= 2
        n_workers = min(io_threads, len(specs), 16) if file_par else 1
        align256 = lambda n: ((max(n, 256) + 255) // 256) * 256
        if sparse_mode:
            chunk_bytes = min(max(chunk_def, 8 << 20), 24 << 20)
            headroom = 0
            slots = 4
            p_slots = 3
        elif single_shot:
            chunk_bytes = align256(max_bytes)
            headroom = 0
            slots = 1
            p_slots = 1
        else:
            chunk_bytes = min(chunk_def, ((max(max_bytes, 65536) + 4095) // 4096) * 4096)
            headroom = (2 << 20) if (self.h * self.w <= 100000) else (6 << 20)
            slots = (6 if (self.h * self.w <= 100000 and chunk_def <= (16 << 20)) else 4) if file_par else 3
            p_slots = 2
        raw_stride = align256(headroom + chunk_bytes)
        raw_t = torch.empty((slots, raw_stride), dtype=torch.uint8, device=self.device)
        fixed_sz = align256(4608 + 524288 * 4 + 524288 * 4)
        max_nb = ((raw_stride // 2) + 1023) // 1024 + 1 + 64
        segs_sz = align256(64 * 104)
        tiles_sz = align256(256 * 48)
        meta_sz = segs_sz + align256(max_nb * 48) + align256((max_nb + 1) * 48) + 2 * align256(max_nb * 8) + tiles_sz
        wr_sz = align256(max(max_ends, 1024) * 32)
        ends_sz = align256(max(total_ends, 16) * 8)
        tails_sz = n_workers * align256(headroom) if file_par else 0
        work_sz = fixed_sz + p_slots * meta_sz + p_slots * wr_sz + ends_sz + tails_sz
        work_t = torch.empty(work_sz, dtype=torch.uint8, device=self.device)
        sg = StreamGpu(
            dev_idx,
            _nvrtc_paths(),
            self.h,
            self.w,
            rvt.h,
            rvt.w,
            rvt.f | (NEAREST if rvt.nearest else 0),
            rvt.bins,
            rvt.cutoff,
            rvt.closed,
            rvt.L,
            io_threads,
            specs,
            raw_t.data_ptr(),
            raw_stride,
            slots,
            work_t.data_ptr(),
            work_sz,
            b_alloc,
        )
        one_out_bytes = b_alloc * 2 * rvt.bins * rvt.h * rvt.w
        base_bytes = slots * raw_stride + work_sz
        n_out = 2 if (base_bytes + 2 * one_out_bytes <= (305 << 20)) else 1
        out_bufs = [torch.empty(b_alloc, 2 * rvt.bins, rvt.h, rvt.w, dtype=torch.uint8, device=self.device) for _ in range(n_out)]
        out_slot = 0
        st = torch.cuda.current_stream(self.device).cuda_stream
        try:
            if sg.is_super():
                while True:
                    buf = out_bufs[out_slot]
                    items = sg.fill_super(buf.data_ptr(), b_alloc, st)
                    if items is None:
                        break
                    if n_out == 2:
                        out_slot ^= 1
                    for tag, fi, first_win, off, count, reason in items:
                        if tag == 0:
                            yield fi, int(first_win), buf[off:off + count]
                        else:
                            if reason == "timestamps go back" and rvt.closed:
                                yield from self._fallback_one(fi, rvt, kinds[fi][0], kinds[fi][1])
                            else:
                                self.fallbacks.append((self.paths[fi], reason))
                                if self.window_ends is not None:
                                    raise RuntimeError(f"scheduled packed decode failed for {self.paths[fi]}: {reason}")
                                yield from self._fallback_one(fi, rvt, kinds[fi][0], kinds[fi][1])
            else:
                while True:
                    step = sg.next_step(b_alloc, st)
                    if step is None:
                        break
                    tag, fi, first_win, count, reason = step
                    if tag == 0:
                        out = out_bufs[out_slot][:count]
                        if n_out == 2:
                            out_slot ^= 1
                        sg.fill_current(out.data_ptr(), count, st)
                        yield fi, int(first_win), out
                    else:
                        if reason == "timestamps go back" and rvt.closed:
                            yield from self._fallback_one(fi, rvt, kinds[fi][0], kinds[fi][1])
                        else:
                            self.fallbacks.append((self.paths[fi], reason))
                            if self.window_ends is not None:
                                raise RuntimeError(f"scheduled packed decode failed for {self.paths[fi]}: {reason}")
                            yield from self._fallback_one(fi, rvt, kinds[fi][0], kinds[fi][1])
        finally:
            self.events += sg.events()
            nf = sg.native_files()
            self.native_files += nf
            self.k7_files += nf
            del sg
            del out_bufs, raw_t, work_t

    def __iter__(self):
        rvt = self._builder()
        want = self.native and isinstance(rvt, _Rvt) and self.device.type == "cuda"
        if want and self.gpu_decode and self.fill == "auto" and self.paths and os.environ.get("EVS_GPU_STREAM", "1") != "0":
            kinds = [_packed_kind(p) for p in self.paths]
            if all(k == "evt3" for k, _ in kinds):
                try:
                    yield from self._iter_stream(rvt, kinds)
                    return
                except ImportError:
                    pass
        todo = queue.SimpleQueue()
        for i in range(len(self.paths)):
            todo.put(i)
        k = min(self.producers, len(self.paths))
        ready = queue.Queue()
        gate = threading.Semaphore(k + 1)
        err = []
        self._pool = _Readers(self.device, self.readers) if self.readers and self.gpu_decode else None
        ths = [threading.Thread(target=self._produce, args=(todo, ready, gate, err), daemon=True) for _ in range(k)]
        for th in ths:
            th.start()
        fast, self.native_error = _Native.make(rvt, self.h, self.w, self.fill) if want else (None, None)
        main = torch.cuda.current_stream(self.device)
        live = k
        while live:
            got = ready.get()
            if got is None:
                live -= 1
                continue
            i, g, kind, ev = got
            main.wait_event(ev)
            g.record_stream(main)
            parts = None
            if kind in ("evt3", "dat") and want:
                ends = None if self.window_ends is None else self.window_ends[i]
                parts = fast(g, kind, ends) if fast is not None else None
                if parts is None:
                    self.fallbacks.append((self.paths[i], fast.reason if fast is not None else self.native_error))
                else:
                    self.native_files += 1
                    self.k7_files += fast.kernel == "k7"
                    self.events += fast.events
            if parts is None:
                if self.window_ends is not None:
                    err.append(RuntimeError(f"scheduled packed decode failed for {self.paths[i]}: {self.fallbacks[-1:] or kind}"))
                    gate.release()
                    continue
                parts = self._common(i, g, kind, rvt)
            for j0, out in parts:
                yield i, j0, out
            del g, parts
            gate.release()
        for th in ths:
            th.join()
        if self._pool is not None:
            self._pool.close()
            self._pool = None
        if err:
            raise err[0]

    def _common(self, i, g, kind, rvt):
        if kind is None:
            self.events += g.numel() // _REC
            return rvt.windows(g)
        if isinstance(kind, tuple):
            ne, meta = kind
            cols = [_h5_torch(g, ne, dt, b0) for dt, b0 in meta]
            cols = None if any(c is None for c in cols) else _inside(cols[0], cols[1], cols[2].clamp(min=0), cols[3], self.h, self.w)
        else:
            cols = _dat_columns(g) if kind == "dat" else _evt3_columns(g, self.h, self.w)
        if cols is None:
            ev = _open(self.paths[i], **self.kw).read(layout="soa")
            cols = [torch.from_numpy(np.ascontiguousarray(getattr(ev, a))).to(self.device) for a in ("x", "y", "p", "t")]
            cols = [c.to(torch.int32) & 0xFFFF for c in cols[:2]] + [cols[2], cols[3].to(torch.int64)]
        self.events += cols[3].numel()
        return rvt.columns(*cols)


class RvtResident:
    def __init__(self, paths, *, height, width, window_us=None, producers=8, device="cuda", open_kwargs=None, input=None,
                 fill="auto"):
        s = RvtStream(paths, height=height, width=width, batch=1, window_us=window_us, producers=producers, device=device,
                      open_kwargs=open_kwargs, input=input, fill=fill)
        self.paths, self.device = s.paths, s.device
        rvt = s._builder()
        if not isinstance(rvt, _Rvt) or s.device.type != "cuda":
            raise ValueError("RvtResident needs the rvt or rvt_2024 preset on a CUDA device")
        self.shape = (2 * rvt.bins, rvt.h, rvt.w)
        fast, err0 = _Native.make(rvt, s.h, s.w, fill)
        if fast is None:
            raise RuntimeError(err0)
        self.k = fast.k
        n = len(s.paths)
        todo = queue.SimpleQueue()
        for i in range(n):
            todo.put(i)
        k = min(s.producers, n)
        ready = queue.Queue()
        gate = threading.Semaphore(k + 1)
        err = []
        ths = [threading.Thread(target=s._produce, args=(todo, ready, gate, err), daemon=True) for _ in range(k)]
        for th in ths:
            th.start()
        main = torch.cuda.current_stream(s.device)
        self.raw, held, counts, self.events = {}, {}, [0] * n, 0
        live = k
        while live:
            got = ready.get()
            if got is None:
                live -= 1
                continue
            i, g, kind, ev = got
            main.wait_event(ev)
            g.record_stream(main)
            nw = fast.plan(g, kind) if kind in ("evt3", "dat") else None
            kid = self.k.keep() if nw is not None and fast.kernel == "k7" else None
            if kid is not None:
                self.raw[i] = (kid, g)
                counts[i] = nw
                self.events += fast.events
            else:
                if nw is not None:
                    parts = [fast.take(nw)]
                    self.events += fast.events
                else:
                    if kind in ("evt3", "dat"):
                        s.fallbacks.append((s.paths[i], fast.reason))
                    e0 = s.events
                    parts = [o.clone() for _, o in s._common(i, g, kind, rvt)]
                    self.events += s.events - e0
                held[i] = torch.cat(parts) if parts else torch.empty(0, *self.shape, dtype=torch.uint8, device=s.device)
                counts[i] = held[i].shape[0]
            del g
            gate.release()
        for th in ths:
            th.join()
        if err:
            raise err[0]
        self.fallbacks = s.fallbacks
        self.counts = counts
        self.k7_files = len(self.raw)
        self.held_files = len(held)
        base = np.cumsum([0] + counts)
        self.base = base
        fid = np.full(int(base[-1]), -1, np.int32)
        loc = np.zeros(int(base[-1]), np.int64)
        for i in range(n):
            loc[base[i]:base[i + 1]] = np.arange(counts[i])
            if i in self.raw:
                fid[base[i]:base[i + 1]] = self.raw[i][0]
        self.fid = torch.from_numpy(fid).to(s.device)
        self.loc = torch.from_numpy(loc).to(s.device)
        if held:
            hid = np.full(int(base[-1]), -1, np.int64)
            parts, at = [], 0
            for i in sorted(held):
                hid[base[i]:base[i + 1]] = np.arange(at, at + counts[i])
                at += counts[i]
                parts.append(held[i])
            self.held = torch.cat(parts)
            self.hid = torch.from_numpy(hid).to(s.device)
        else:
            self.held = self.hid = None

    def __len__(self):
        return int(self.base[-1])

    def fill(self, sel, out):
        m = sel.numel()
        o = out[:m]
        if m == 0:
            return o
        st = torch.cuda.current_stream(self.device).cuda_stream
        if self.held is None:
            f, w = self.fid[sel].contiguous(), self.loc[sel].contiguous()
            self.k.fill_sel(o.data_ptr(), f.data_ptr(), w.data_ptr(), m, st)
            return o
        h = self.hid[sel]
        if self.raw:
            f = self.fid[sel]
            w = torch.where(f >= 0, self.loc[sel], 0).contiguous()
            f = f.clamp(min=0).contiguous()
            self.k.fill_sel(o.data_ptr(), f.data_ptr(), w.data_ptr(), m, st)
        on = h >= 0
        o[on] = self.held[h[on]]
        return o

    def epoch(self, batch=128, shuffle=True, generator=None):
        n = len(self)
        order = torch.randperm(n, generator=generator).to(self.device) if shuffle else torch.arange(n, device=self.device)
        bufs = [torch.empty(batch, *self.shape, dtype=torch.uint8, device=self.device) for _ in range(2)]
        for b, a in enumerate(range(0, n, batch)):
            sel = order[a:a + batch]
            yield sel, self.fill(sel, bufs[b % 2])
