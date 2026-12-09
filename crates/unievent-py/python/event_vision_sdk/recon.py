import numpy as np
import cupy as cp

from . import _native

TB = 128
CTX = np.dtype({'names': ['w', 'n', 'nseg', 'seg', 'fmt', 'ent', 'ft', 'mt', 'te', 'wmin', 'wmax', 'info', 'H', 'W', 'Ho', 'Wo', 'f', 'closed', 'L'],
                'formats': ['u8', 'i8', 'i8', 'i4', 'i4', 'u8', 'u8', 'u8', 'u8', 'u8', 'u8', 'u8', 'i4', 'i4', 'i4', 'i4', 'i4', 'i4', 'i8'],
                'offsets': [0, 8, 16, 24, 28, 32, 40, 48, 56, 64, 72, 80, 88, 92, 96, 100, 104, 108, 112], 'itemsize': 120})
KERNELS = ['k_init', 'k_p1', 'k_s1', 'k_p2', 'k_s2', 'k_stats', 'k_s3', 'k_off', 'k_vox', 'k_hpf']


def up(a, b):
    return (a + b - 1) // b


def load_raw(path):
    data = np.fromfile(path, np.uint8)
    pos = 0
    while data[pos] == ord('%'):
        pos = int(np.argmax(data[pos:] == ord('\n'))) + pos + 1
    body = data[pos:]
    return body[:len(body) // 2 * 2].view(np.uint16)


def pack_events(t, x, y, p):
    d = (x.astype(np.uint32) & 0x3FFF) | ((y.astype(np.uint32) & 0x3FFF) << 14) | ((p.astype(np.uint32) > 0).astype(np.uint32) << 28)
    out = np.empty((len(t), 2), np.uint32)
    out[:, 0] = t.astype(np.uint32)
    out[:, 1] = d
    return out


class Recon:
    def __init__(self, sources=None, seg=256):
        code = _native.kernel_source('recon') if sources is None else ''.join(open(s).read() for s in sources)
        self.mod = cp.RawModule(code=code, options=('-std=c++17', f'-DTB={TB}'))
        self.k = {n: self.mod.get_function(n) for n in KERNELS}
        self.seg = seg

    def decode(self, words, n, fmt, H, W, N):
        k, seg = self.k, self.seg
        self.words = words
        nseg = up(n, seg)
        nblk = up(nseg, TB)
        self.buf = b = {
            'ent': cp.zeros(nseg * 64, cp.uint8), 'info': cp.zeros(32, cp.uint8),
            'ft': cp.empty(nseg, cp.int64), 'mt': cp.empty(nseg, cp.int64),
            's1': cp.empty(nseg * 32, cp.uint8), 'agg1': cp.empty(nblk * 32, cp.uint8), 'pre1': cp.empty(nblk * 32, cp.uint8),
            's2': cp.zeros(nseg * 32, cp.uint8), 'agg2': cp.zeros(nblk * 32, cp.uint8), 'pre2': cp.zeros(nblk * 32, cp.uint8),
            'agg3': cp.empty(nblk * 24, cp.uint8), 'pre3': cp.empty(nblk * 24, cp.uint8),
            'off': cp.empty(nseg + 1, cp.int64)}
        c = np.zeros(1, CTX)
        c['w'], c['n'], c['nseg'], c['seg'], c['fmt'] = words.data.ptr, n, nseg, seg, fmt
        c['ent'], c['ft'], c['mt'], c['info'] = b['ent'].data.ptr, b['ft'].data.ptr, b['mt'].data.ptr, b['info'].data.ptr
        c['H'], c['W'], c['Ho'], c['Wo'], c['f'], c['L'] = H, W, H, W, 1, 1
        ctx = c[0]
        nb = np.int64(nblk)
        k['k_init']((1,), (1,), (b['info'],))
        if fmt == 0:
            k['k_p1']((nblk,), (TB,), (ctx, b['s1'], b['agg1']))
            k['k_s1']((1,), (TB,), (b['agg1'], b['pre1'], nb))
            k['k_p2']((nblk,), (TB,), (ctx, b['s1'], b['pre1'], b['s2'], b['agg2']))
            k['k_s2']((1,), (TB,), (b['agg2'], b['pre2'], nb))
        k['k_stats']((nblk,), (TB,), (ctx, b['s2'], b['pre2'], b['agg3']))
        k['k_s3']((1,), (TB,), (b['agg3'], b['pre3'], nb, b['info']))
        info = b['info'].view(cp.int64)
        nev = int(info[2])
        nw = nev // N
        t0 = cp.zeros(nw + 1, cp.int64)
        t1 = cp.zeros(nw + 1, cp.int64)
        k['k_off']((nblk,), (TB,), (ctx, b['pre3'], np.int64(N), b['off'], t0, t1))
        self.st = dict(ctx=ctx, nseg=nseg, nblk=nblk, H=H, W=W, N=N, nw=nw, nev=nev, t0=t0, t1=t1,
                       flags=int(b['info'][24:28].view(cp.int32)[0]))
        return self.st

    def fill(self, w0, nw, bins=5, vox=True, hpf=False, alpha=5.0, cth=0.1):
        s, b = self.st, self.buf
        P = s['H'] * s['W']
        v = cp.zeros((nw, bins, s['H'], s['W']), cp.float32) if vox else None
        h = cp.zeros((nw, s['H'], s['W']), cp.float32) if hpf else None
        self.k['k_vox']((up(s['nseg'], TB),), (TB,), (s['ctx'], b['off'], s['t0'], s['t1'], np.int64(s['N']), np.int64(w0), np.int64(nw), np.int32(bins),
                                                       np.float64(alpha), np.float64(cth),
                                                       v if vox else np.uint64(0), h if hpf else np.uint64(0)))
        return v, h

    def hpf_frames(self, h, w0, alpha, state):
        s = self.st
        nw = h.shape[0]
        P = s['H'] * s['W']
        out = cp.empty_like(h)
        self.k['k_hpf']((up(P, 256),), (256,), (h, s['t1'], np.int64(w0), np.int64(nw), np.int64(P), np.float64(alpha), state, out))
        return out


def normalize_nonzero(v):
    import torch
    x = torch.as_tensor(v, device='cuda')
    m = x != 0
    flat = x.flatten(1)
    nz = m.flatten(1).sum(1).clamp_min(1).to(x.dtype)
    mean = flat.sum(1) / nz
    std = torch.sqrt((flat * flat).sum(1) / nz - mean * mean)
    shp = (-1,) + (1,) * (x.dim() - 1)
    return m.to(x.dtype) * (x - mean.view(shp)) / std.view(shp)
