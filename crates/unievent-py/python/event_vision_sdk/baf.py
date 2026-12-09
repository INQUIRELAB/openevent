import numpy as np
import cupy as cp

from . import _native

TB = 128
SEGS = 128
CTX = np.dtype({'names': ['w', 'n', 'nseg', 'seg', 'fmt', 'ent', 'info', 'H', 'W'],
                'formats': ['u8', 'i8', 'i8', 'i4', 'i4', 'u8', 'u8', 'i4', 'i4'],
                'offsets': [0, 8, 16, 24, 28, 32, 40, 48, 52], 'itemsize': 56})
NAMES = ['b_init', 'b_p1', 'b_s1', 'b_p2', 'b_s2', 'b_count', 'b_cols', 'b_count_sh', 'b_cols_sh', 'b_gather', 'b_bounds', 'b_hot', 'b_baf', 'b_compact']


def up(a, b):
    return (a + b - 1) // b


class BafGpu:
    def __init__(self, cu=None, seg=512, staged=False):
        self.seg = SEGS if staged else seg
        self.staged = staged
        self.mod = cp.RawModule(code=_native.kernel_source('baf') if cu is None else open(cu).read(), options=('-std=c++17', f'-DTB={TB}'))
        self.k = {n: self.mod.get_function(n) for n in NAMES}

    def decode(self, words, n, fmt, H, W, seg=None):
        seg = seg or self.seg
        sh = '_sh' if (self.staged and fmt == 0 and seg == SEGS) else ''
        k = self.k
        nseg = up(n, seg)
        nblk = up(nseg, TB)
        ent = cp.zeros(nseg * 64, cp.uint8)
        info = cp.zeros(32, cp.uint8)
        c = np.zeros(1, CTX)
        c['w'], c['n'], c['nseg'], c['seg'], c['fmt'] = words.data.ptr, n, nseg, seg, fmt
        c['ent'], c['info'], c['H'], c['W'] = ent.data.ptr, info.data.ptr, H, W
        ctx = cp.asarray(c.view(np.uint8))
        s2 = cp.zeros(nseg * 32, cp.uint8)
        pre2 = cp.zeros(nblk * 32, cp.uint8)
        nb = np.int64(nblk)
        if fmt == 0:
            s1 = cp.empty(nseg * 32, cp.uint8)
            agg1 = cp.empty(nblk * 32, cp.uint8)
            pre1 = cp.empty(nblk * 32, cp.uint8)
            agg2 = cp.zeros(nblk * 32, cp.uint8)
            k['b_init']((1,), (1,), (ctx,))
            k['b_p1']((nblk,), (TB,), (ctx, s1, agg1))
            k['b_s1']((1,), (TB,), (agg1, pre1, nb))
            k['b_p2']((nblk,), (TB,), (ctx, s1, pre1, s2, agg2))
            k['b_s2']((1,), (TB,), (agg2, pre2, nb))
        segcnt = cp.empty(nseg, cp.uint32)
        k['b_count' + sh]((nblk,), (TB,), (ctx, s2, pre2, segcnt))
        segoff = cp.cumsum(segcnt, dtype=cp.uint64) - segcnt
        N = int(segoff[-1] + segcnt[-1])
        pix = cp.empty(N, cp.uint32)
        ts = cp.empty(N, cp.int64)
        ps = cp.empty(N, cp.uint8)
        k['b_cols' + sh]((nblk,), (TB,), (ctx, segoff, pix, ts, ps))
        return {'N': N, 'pix': pix, 'ts': ts, 'ps': ps}

    def filter(self, d, H, W, dt, min_support=1, cross=False, hot=None, mask=None, columns=True):
        k = self.k
        N, pix, ts = d['N'], d['pix'], d['ts']
        npix = H * W
        sg = cp.argsort(pix).astype(cp.uint32)
        pixoff = cp.empty(npix, cp.uint32)
        pixend = cp.zeros(npix, cp.uint32)
        tsrt = cp.empty(N, cp.int64)
        pixs = cp.empty(N, cp.uint32)
        k['b_gather']((up(N, 256),), (256,), (sg, np.int64(N), ts, pix, tsrt, pixs))
        k['b_bounds']((up(N, 256),), (256,), (pixs, np.int64(N), pixoff, pixend))
        if hot is not None:
            mask = cp.zeros(up(npix, 32), cp.uint32)
            k['b_hot']((up(npix, 256),), (256,), (pixoff, pixend, np.int64(npix), np.uint32(hot), mask))
        keep = cp.empty(N, cp.uint8)
        nk = cp.zeros(1, cp.uint32)
        mptr = mask if mask is not None else np.uint64(0)
        k['b_baf']((up(N, 256),), (256,), (sg, np.int64(N), pixs, np.int32(H), np.int32(W), pixoff, pixend, tsrt, mptr,
                                          np.int64(dt), np.int32(min_support), np.int32(bool(cross)), keep, nk))
        out = {'N': N, 'keep': keep, 'kept': nk, 'mask': mask}
        if columns:
            pos = cp.cumsum(keep, dtype=cp.uint32)
            ox, oy = cp.empty(N, cp.uint16), cp.empty(N, cp.uint16)
            op, ot = cp.empty(N, cp.uint8), cp.empty(N, cp.int64)
            k['b_compact']((up(N, 256),), (256,), (keep, pos, np.int64(N), pix, ts, d['ps'], np.int32(W), ox, oy, op, ot))
            out.update(x=ox, y=oy, p=op, t=ot)
        return out

    def run(self, words, n, fmt, H, W, dt, **kw):
        d = self.decode(words, n, fmt, H, W)
        return self.filter(d, H, W, dt, **kw)


def load_raw(path):
    data = open(path, 'rb').read()
    pos = 0
    while data[pos:pos + 1] == b'%':
        pos = data.index(b'\n', pos) + 1
    body = data[pos:]
    return np.frombuffer(body[:len(body) // 2 * 2], np.uint16)


def event_cd(x, y, p, t):
    a = np.zeros(len(t), np.dtype({'names': ['x', 'y', 'p', 't'], 'formats': ['<u2', '<u2', '<i2', '<i8'], 'offsets': [0, 2, 4, 8], 'itemsize': 16}))
    a['x'], a['y'], a['p'], a['t'] = x, y, p, t
    return a
