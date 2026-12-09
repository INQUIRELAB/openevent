import os
import numpy as np
import cupy as cp

from . import _native

TB = 128
SEGS = 128
IMAX = np.iinfo(np.int64).max
IMIN = np.iinfo(np.int64).min
CTX = np.dtype({'names': ['w', 'n', 'nseg', 'seg', 'fmt', 'ent', 'info', 'H', 'W'],
                'formats': ['u8', 'i8', 'i8', 'i4', 'i4', 'u8', 'u8', 'i4', 'i4'],
                'offsets': [0, 8, 16, 24, 28, 32, 40, 48, 52], 'itemsize': 56})
CT = {'u8': 'unsigned char', 'u16': 'u16', 'u32': 'u32', 'u64': 'u64', 'i32': 'int', 'i64': 'i64', 'f32': 'float', 'f64': 'double'}
NPT = {'u8': np.uint8, 'u16': np.uint16, 'u32': np.uint32, 'u64': np.uint64, 'i32': np.int32, 'i64': np.int64, 'f32': np.float32, 'f64': np.float64}
PRELUDE = r'''
typedef unsigned long long u64;
#define ADD(a, v) atomicAdd(&(a), (v))
#define MAX64(a, v) atomicMax((long long *)&(a), (long long)(v))
#define MIN64(a, v) atomicMin((long long *)&(a), (long long)(v))
__device__ __forceinline__ i64 wmin(i64 v) { for (int o = 16; o; o >>= 1) v = min(v, (i64)__shfl_down_sync(0xffffffffu, (long long)v, o)); return v; }
__device__ __forceinline__ i64 wmax(i64 v) { for (int o = 16; o; o >>= 1) v = max(v, (i64)__shfl_down_sync(0xffffffffu, (long long)v, o)); return v; }
__device__ __forceinline__ u64 wsum(u64 v) { for (int o = 16; o; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o); return v; }
#define LANE0 ((threadIdx.x & 31) == 0)
__device__ __forceinline__ void stage_b(const Ctx &k, u16 *sh, i64 blk) {
    i64 base = blk * TB * SEGS;
    for (int idx = threadIdx.x; idx < TB * SEGS; idx += TB) {
        i64 gi = base + idx;
        sh[(idx / SEGS) * SROW + idx % SEGS] = gi < k.n ? k.w[gi] : (u16)0;
    }
    int s = threadIdx.x;
    i64 gi = base + (i64)(s + 1) * SEGS;
    sh[s * SROW + SEGS] = gi < k.n ? k.w[gi] : (u16)0;
    sh[s * SROW + SEGS + 1] = gi + 1 < k.n ? k.w[gi + 1] : (u16)0;
    __syncthreads();
}
extern "C" __global__ void o_segt(const Ctx *kp, i64 toff, i64 *segt) {
    i64 j = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= kp->nseg) return;
    Ent e = kp->ent[j];
    segt[j] = e.th >= 0 ? e.base + e.low + toff : IMIN;
}
'''
HEAD = 'const Ctx *kp, i64 toff, const i64 *ST, i64 B0, i64 J1, i64 T0, i64 T1'
WALK = ('    __shared__ u16 sh[TB * SROW];\n    Ctx k = *kp;\n    i64 j = ((i64)blockIdx.x + B0) * TB + threadIdx.x, jj = j - B0 * TB;\n'
        '    stage_b(k, sh, (i64)blockIdx.x + B0);\n    const int H = k.H, W = k.W;\n    bool live = j < k.nseg && j < J1;\n    (void)jj;\n')
EV = 'if (x >= W || y >= H) return; t += toff; if (t < T0 || t >= T1) return;'
_MODS = {}


def up(a, b):
    return (a + b - 1) // b


class Op:
    def __init__(self, name, kind, body, state=(), pre='', fin='', readout=None, args=(), params=None, index=False, stats=False):
        self.name, self.kind, self.body = name, kind, body
        self.state, self.pre, self.fin = list(state), pre, fin
        self.readout, self.args, self.params = readout, list(args), dict(params or {})
        self.index, self.stats = index, stats

    def source(self, prm):
        p = dict(self.params)
        p.update(prm or {})
        d = ''.join(f'#define {k} ({v})\n' for k, v in p.items())
        u = ''.join(f'#undef {k}\n' for k in p)
        n, e = self.name, ''.join(f', {a}' for a, _ in self.args)
        st = ''.join(f', {CT[t]} *{s}' for s, t, _, _ in self.state)
        if self.kind == 'reduce':
            return f'''{d}
extern "C" __global__ void o_{n}({HEAD}{st}{e}) {{
{WALK}    {self.pre}
    auto f = [&](int x, int y, int p, i64 t) {{ {EV} {self.body} }};
    if (live) decode_sh(k, seg_ent(k, j), j, seg_f0(k), sh, f);
    {self.fin}
}}
{u}'''
        if self.kind == 'map':
            return f'''{d}
extern "C" __global__ void o_{n}_c({HEAD}, const u64 *segall, u32 *segcnt{e}) {{
{WALK}    if (!live) {{ if (j < k.nseg || jj < (i64)gridDim.x * TB) segcnt[jj] = 0; return; }}
    i64 gi = segall ? (i64)segall[j] : 0;
    u32 cnt = 0;
    auto f = [&](int x, int y, int p, i64 t) {{ {EV} i64 ix = gi++; bool keep = true; {self.body} cnt += keep; (void)ix; }};
    decode_sh(k, seg_ent(k, j), j, seg_f0(k), sh, f);
    segcnt[jj] = cnt;
}}
extern "C" __global__ void o_{n}_w({HEAD}, const u64 *segall, const u64 *segoff, u16 *ox, u16 *oy, unsigned char *op_, i64 *ot{e}) {{
{WALK}    if (!live) return;
    i64 gi = segall ? (i64)segall[j] : 0;
    u64 g = segoff[jj];
    auto f = [&](int x, int y, int p, i64 t) {{ {EV} i64 ix = gi++; bool keep = true; {self.body}
        if (keep) {{ ox[g] = (u16)x; oy[g] = (u16)y; op_[g] = (unsigned char)p; ot[g] = t; ++g; }} (void)ix; }};
    decode_sh(k, seg_ent(k, j), j, seg_f0(k), sh, f);
}}
{u}'''
        if self.kind == 'pixel':
            return f'''{d}
extern "C" __global__ void o_{n}(const u32 *sg, const i64 *tsrt, const u32 *pixoff, const u32 *pixend, i64 npix, int W, unsigned char *keep{e}) {{
    i64 q = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= npix) return;
    u32 e_ = pixend[q];
    if (!e_) return;
    {self.pre}
    for (u32 i = pixoff[q]; i < e_; ++i) {{ i64 t = tsrt[i]; bool kp = true; {self.body} keep[sg[i]] = kp; }}
}}
{u}'''
        if self.kind == 'neigh':
            return f'''{d}
extern "C" __global__ void o_{n}(const u32 *sg, i64 n, const u32 *pixs, const u32 *pixoff, const u32 *pixend, const i64 *tsrt, int H, int W, unsigned char *keep{e}) {{
    i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    u32 g = sg[i], pp = pixs[i];
    i64 t = tsrt[i];
    int y = (int)(pp / (u32)W), x = (int)(pp % (u32)W);
    auto lag = [&](int dx, int dy) -> i64 {{
        int nx = x + dx, ny = y + dy;
        if (nx < 0 || ny < 0 || nx >= W || ny >= H) return IMIN;
        u32 q = (u32)ny * (u32)W + (u32)nx, hi = pixend[q];
        if (hi == 0) return IMIN;
        u32 lo = pixoff[q];
        if (sg[lo] >= g) return IMIN;
        while (hi - lo > 1) {{ u32 mid = (lo + hi) >> 1; if (sg[mid] < g) lo = mid; else hi = mid; }}
        return tsrt[lo];
    }};
    bool kp = false;
    {self.body}
    keep[g] = kp;
}}
{u}'''
        raise ValueError(self.kind)


def module(src):
    m = _MODS.get(src)
    if m is None:
        m = cp.RawModule(code=src, options=('-std=c++17', f'-DTB={TB}', f'-DSEGS={SEGS}'))
        _MODS[src] = m
    return m


_BASE_SRC = None


def _base_src():
    global _BASE_SRC
    if _BASE_SRC is None:
        _BASE_SRC = _native.kernel_source('opc_base') + PRELUDE
    return _BASE_SRC


STATS = Op('stats', 'reduce', 'lo = min(lo, t); hi = max(hi, t); ++c;', state=[('S', 'i64', lambda H, W, P: 3, None)],
           pre='i64 lo = IMAX, hi = IMIN; u64 c = 0;',
           fin='lo = wmin(lo); hi = wmax(hi); c = wsum(c); if (LANE0 && c) { MIN64(S[0], lo); MAX64(S[1], hi); atomicAdd((u64 *)&S[2], c); }')
ALL = Op('all', 'map', '')
FULL = (IMIN, IMAX)


class Plan:
    xp = cp

    def __init__(self, words, H, W, toff=0):
        self.words, self.n, self.H, self.W, self.toff = words, int(words.size), H, W, np.int64(toff)
        self.base = module(_base_src())
        self._index()
        self.reset()
        self._all = None
        self._segt = None

    def reset(self):
        self._st = {}
        self._cols = {}

    def _index(self):
        k = self.base.get_function
        n, H, W = self.n, self.H, self.W
        nseg = up(n, SEGS)
        nblk = up(nseg, TB)
        self.nseg, self.nblk = nseg, nblk
        self.ent = cp.zeros(nseg * 64, cp.uint8)
        self.info = cp.zeros(32, cp.uint8)
        c = np.zeros(1, CTX)
        c['w'], c['n'], c['nseg'], c['seg'], c['fmt'] = self.words.data.ptr, n, nseg, SEGS, 0
        c['ent'], c['info'], c['H'], c['W'] = self.ent.data.ptr, self.info.data.ptr, H, W
        self.ctx = cp.asarray(c.view(np.uint8))
        s1 = cp.empty(nseg * 32, cp.uint8)
        agg1 = cp.empty(nblk * 32, cp.uint8)
        pre1 = cp.empty(nblk * 32, cp.uint8)
        s2 = cp.zeros(nseg * 32, cp.uint8)
        agg2 = cp.zeros(nblk * 32, cp.uint8)
        pre2 = cp.zeros(nblk * 32, cp.uint8)
        nb = np.int64(nblk)
        k('b_init')((1,), (1,), (self.ctx,))
        k('b_p1')((nblk,), (TB,), (self.ctx, s1, agg1))
        k('b_s1')((1,), (TB,), (agg1, pre1, nb))
        k('b_p2')((nblk,), (TB,), (self.ctx, s1, pre1, s2, agg2))
        k('b_s2')((1,), (TB,), (agg2, pre2, nb))
        k('o_resolve')((nblk,), (TB,), (self.ctx, s2, pre2))

    def segt(self):
        if self._segt is None:
            s = cp.empty(self.nseg, cp.int64)
            self.base.get_function('o_segt')((up(self.nseg, 256),), (256,), (self.ctx, self.toff, s))
            self._segt = s
        return self._segt

    def blocks(self, win):
        if win is None or tuple(win) == FULL:
            return 0, self.nblk, self.nseg
        s = self.segt()
        lo = int(cp.searchsorted(s, cp.asarray([int(win[0])], cp.int64), 'right')[0]) - 1 if win[0] != IMIN else 0
        hi = int(cp.searchsorted(s, cp.asarray([int(win[1])], cp.int64), 'left')[0]) + 1 if win[1] != IMAX else self.nseg
        lo, hi = max(lo, 0), min(hi, self.nseg)
        b0 = lo // TB
        return b0, max(up(hi, TB) - b0, 1), hi

    def _fn(self, op, prm, suffix=''):
        return module(_base_src() + op.source(prm)).get_function(f'o_{op.name}{suffix}')

    def _launch(self, fn, win, args):
        b0, nb, j1 = self.blocks(win)
        w = win or FULL
        fn((nb,), (TB,), (self.ctx, self.toff, args[0], np.int64(b0), np.int64(j1), np.int64(w[0]), np.int64(w[1]), *args[1:]))
        return b0, nb

    def stats(self, win=None):
        key = tuple(win or FULL)
        if key not in self._st:
            S = cp.array([IMAX, IMIN, 0], cp.int64)
            self._launch(self._fn(STATS, None), win, (S, S))
            self._st[key] = S
        return self._st[key]

    def tmax(self):
        s = self.segt()
        v = int(self.stats((int(s[max(self.nseg - 8, 0)]) - 1, IMAX))[1])
        return v if v != IMIN else int(self.stats()[1])

    def _alloc(self, op, prm):
        P = dict(op.params)
        P.update(prm or {})
        out = []
        for s, t, size, init in op.state:
            m = int(size(self.H, self.W, P))
            out.append(cp.zeros(m, NPT[t]) if init is None else cp.full(m, init, NPT[t]))
        return out, P

    def reduce(self, op, prm=None, extra=(), win=None):
        st, P = self._alloc(op, prm)
        ST = self.stats(win) if op.stats else cp.zeros(3, cp.int64)
        self._launch(self._fn(op, prm), win, (ST, *st, *extra))
        return op.readout(self, st, ST, P) if op.readout else st

    def segall(self):
        if self._all is None:
            c = cp.empty(self.nseg, cp.uint32)
            self._launch(self._fn(ALL, None, '_c'), None, (np.uint64(0), np.uint64(0), c))
            self._all = cp.cumsum(c, dtype=cp.uint64) - c
        return self._all

    def map(self, op, prm=None, extra=(), win=None):
        ST = self.stats(win) if op.stats else cp.zeros(3, cp.int64)
        sa = self.segall() if op.index else np.uint64(0)
        b0, nb, j1 = self.blocks(win)
        c = cp.empty(nb * TB, cp.uint32)
        self._launch(self._fn(op, prm, '_c'), win, (ST, sa, c, *extra))
        off = cp.cumsum(c, dtype=cp.uint64) - c
        N = int(off[-1] + c[-1])
        x, y = cp.empty(N, cp.uint16), cp.empty(N, cp.uint16)
        p, t = cp.empty(N, cp.uint8), cp.empty(N, cp.int64)
        self._launch(self._fn(op, prm, '_w'), win, (ST, sa, off, x, y, p, t, *extra))
        return {'x': x, 'y': y, 'p': p, 't': t}

    def cols(self, win=None):
        key = tuple(win or FULL)
        if key not in self._cols:
            ev = self.map(ALL, win=win)
            pix = ev['y'].astype(cp.uint32) * np.uint32(self.W) + ev['x'].astype(cp.uint32)
            self._cols[key] = (pix, ev['t'], ev['p'])
        return self._cols[key]

    def _sorted(self, win):
        pix, ts, ps = self.cols(win)
        N = int(pix.size)
        sg = cp.argsort(pix).astype(cp.uint32)
        npix = self.H * self.W
        pixoff = cp.empty(npix, cp.uint32)
        pixend = cp.zeros(npix, cp.uint32)
        tsrt = cp.empty(N, cp.int64)
        pixs = cp.empty(N, cp.uint32)
        f = self.base.get_function
        f('o_gather')((up(N, 256),), (256,), (sg, np.int64(N), ts, pix, tsrt, pixs))
        f('o_bounds')((up(N, 256),), (256,), (pixs, np.int64(N), pixoff, pixend))
        return N, sg, pixs, pixoff, pixend, tsrt

    def _compact(self, keep, win):
        pix, ts, ps = self.cols(win)
        N = int(pix.size)
        pos = cp.cumsum(keep, dtype=cp.uint32)
        M = int(pos[-1]) if N else 0
        x, y = cp.empty(M, cp.uint16), cp.empty(M, cp.uint16)
        p, t = cp.empty(M, cp.uint8), cp.empty(M, cp.int64)
        self.base.get_function('o_compact')((up(N, 256),), (256,), (keep, pos, np.int64(N), pix, ts, ps, np.int32(self.W), x, y, p, t))
        return {'x': x, 'y': y, 'p': p, 't': t}

    def pixel(self, op, prm=None, extra=(), win=None):
        N, sg, pixs, pixoff, pixend, tsrt = self._sorted(win)
        keep = cp.empty(N, cp.uint8)
        npix = self.H * self.W
        self._fn(op, prm)((up(npix, 128),), (128,), (sg, tsrt, pixoff, pixend, np.int64(npix), np.int32(self.W), keep, *extra))
        return self._compact(keep, win)

    def neigh(self, op, prm=None, extra=(), win=None):
        N, sg, pixs, pixoff, pixend, tsrt = self._sorted(win)
        keep = cp.empty(N, cp.uint8)
        self._fn(op, prm)((up(N, 256),), (256,), (sg, np.int64(N), pixs, pixoff, pixend, tsrt, np.int32(self.H), np.int32(self.W), keep, *extra))
        return self._compact(keep, win)

    def run(self, op, prm=None, extra=(), win=None):
        return getattr(self, op.kind)(op, prm, extra, win)


def load_raw(path):
    data = open(path, 'rb').read()
    pos = 0
    while data[pos:pos + 1] == b'%':
        pos = data.index(b'\n', pos) + 1
    body = data[pos:]
    return np.frombuffer(body[:len(body) // 2 * 2], np.uint16)
