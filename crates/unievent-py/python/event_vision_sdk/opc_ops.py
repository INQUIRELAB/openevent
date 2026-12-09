import math
import numpy as np
import cupy as cp
from .opc import Op, IMIN, IMAX

HW2 = lambda H, W, P: 2 * H * W
HW1 = lambda H, W, P: H * W


def to_f32(v, xp):
    if xp is np:
        return v.astype(np.float32)
    d = xp.rint(v * 2.0 ** 149).astype(xp.uint32)
    return xp.where(v < 1.1754943508222875e-38, d, v.astype(xp.float32).view(xp.uint32)).view(xp.float32)
COUNT = Op('count', 'reduce', 'ADD(S[y * W + x], 1ull);', state=[('S', 'u64', HW1, None)],
           readout=lambda pl, s, ST, P: s[0].reshape(pl.H, pl.W))
POLCOUNT = Op('polcount', 'reduce', 'ADD(S[(p ? 0 : H * W) + y * W + x], 1ull);', state=[('S', 'u64', HW2, None)],
              readout=lambda pl, s, ST, P: s[0].reshape(2, pl.H, pl.W))
LAST = Op('last', 'reduce', 'MAX64(S[(p ? 0 : H * W) + y * W + x], t);', state=[('S', 'i64', HW2, IMIN)])
ATSURF = Op('atsurf', 'reduce', 'int a = (p ? 0 : H * W) + y * W + x; ADD(A[a], exp((double)(t - TREF) / TAU)); ADD(C[a], 1u);',
            state=[('A', 'f64', HW2, None), ('C', 'u32', HW2, None)],
            readout=lambda pl, s, ST, P: to_f32(pl.xp.where(s[1] > 0, s[0] / pl.xp.maximum(s[1], 1), 0), pl.xp).reshape(2, pl.H, pl.W))
VOXEL = Op('voxel', 'reduce', '''double tn = (double)(t - (TREF - WIN)) * (BINS - 1) / (double)WIN;
    int i0 = (int)floor(tn); double w1 = tn - i0; float v = p ? 1.f : -1.f; int a = y * W + x;
    if (i0 >= 0 && i0 < BINS) ADD(V[(i64)i0 * H * W + a], (float)(v * (1.0 - w1)));
    if (i0 + 1 < BINS && w1 > 0) ADD(V[(i64)(i0 + 1) * H * W + a], (float)(v * w1));''',
           state=[('V', 'f32', lambda H, W, P: P['BINS'] * H * W, None)],
           readout=lambda pl, s, ST, P: s[0].reshape(P['BINS'], pl.H, pl.W))
RATE = Op('rate', 'reduce', 'i64 b = (t - ST[0]) / BIN; if (b >= 0 && b < NB) { ADD(C[b * 2 + p], 1ull); }',
          state=[('C', 'u64', lambda H, W, P: 2 * P['NB'], None)], stats=True,
          readout=lambda pl, s, ST, P: s[0].reshape(P['NB'], 2))

FILTER_POL = Op('filter_pol', 'map', 'keep = p == POL;')
FLIP_X = Op('flip_x', 'map', 'x = W - 1 - x;')
FLIP_Y = Op('flip_y', 'map', 'y = H - 1 - y;')
INVERT = Op('invert', 'map', 'p = 1 - p;')
MERGE = Op('merge_pol', 'map', 'p = 0;')
CROP = Op('crop', 'map', 'keep = x >= X0 && x < X0 + CW && y >= Y0 && y < Y0 + CH; x -= X0; y -= Y0;')
TRANSLATE = Op('translate', 'map', 'x += DX; y += DY; keep = x >= 0 && x < W && y >= 0 && y < H;')
TRANSPOSE = Op('transpose', 'map', 'int z = x; x = y; y = z;')
ROT90 = Op('rot90', 'map', 'int z = x; x = H - 1 - y; y = z;')
MASK = Op('mask', 'map', 'keep = M[y * W + x] != 0;', args=[('const unsigned char *M', None)])
WINDOW = Op('window', 'map', '')
DECIMATE = Op('decimate', 'map', 'keep = ix % K == 0;', index=True)
RESIZE = Op('resize', 'map', 'x = (int)((i64)x * NW / W); y = (int)((i64)y * NH / H);')
TSHIFT = Op('time_shift', 'map', 't += DT;')
TNORM = Op('normalize_time', 'map', 't -= ST[0];', stats=True)
UNMASK = Op('unmask', 'map', 'keep = M[y * W + x] == 0;', args=[('const unsigned char *M', None)])

REFR_KEPT = Op('refr_kept', 'pixel', 'kp = !has || t - last >= DT; if (kp) { has = true; last = t; }', pre='bool has = false; i64 last = 0;')
REFR_ALL = Op('refr_all', 'pixel', 'kp = !has || t - last >= DT; has = true; last = t;', pre='bool has = false; i64 last = 0;')
BAF = Op('baf', 'neigh', '''int s = 0;
    for (int dy = -1; dy <= 1; ++dy) for (int dx = -1; dx <= 1; ++dx) {
        if (!dx && !dy) continue;
        i64 q = lag(dx, dy);
        if (q != IMIN && t - q <= DT) ++s;
    }
    kp = s >= 1;''')
DENOISE4 = Op('denoise4', 'neigh', '''const int D[4][2] = {{-1, 0}, {1, 0}, {0, -1}, {0, 1}};
    for (int k = 0; k < 4; ++k) { i64 q = lag(D[k][0], D[k][1]); if (q != IMIN && t - q < DT) kp = true; }''')
PIX_DECIMATE = Op('pix_decimate', 'pixel', '++c; kp = c >= K; if (kp) c = 0;', pre='i64 c = 0;')


def horizon_last(pl, horizon):
    T = pl.tmax()
    S = pl.reduce(LAST, win=(T - horizon, IMAX))[0].reshape(2, pl.H, pl.W)
    return T, S


def tsurf(pl, tau_us):
    T, S = horizon_last(pl, int(math.ceil(104 * tau_us)))
    v = to_f32(pl.xp.exp(-(T - pl.xp.where(S > IMIN, S, T)).astype(pl.xp.float64) / tau_us), pl.xp)
    return pl.xp.where(S > IMIN, v, pl.xp.float32(0))


def mcts(pl, windows_us):
    T, S = horizon_last(pl, int(max(windows_us)))
    out = pl.xp.zeros((2 * len(windows_us), pl.H, pl.W), pl.xp.float32)
    for ci, pol in enumerate((1, 0)):
        age = (T - S[pol]).astype(pl.xp.float64)
        for wi, w in enumerate(windows_us):
            v = pl.xp.maximum(1.0 - age / w, 0.0)
            out[ci * len(windows_us) + wi] = pl.xp.where(S[pol] > IMIN, v, 0).astype(pl.xp.float32)
    return out


def tencode(pl, window_us):
    T, S = horizon_last(pl, int(window_us))
    last = pl.xp.maximum(S[0], S[1])
    pos = S[0] >= S[1]
    has = (last > IMIN) & (T - last <= window_us)
    g = pl.xp.floor(255.0 * (T - last).astype(pl.xp.float64) / window_us + 0.5)
    out = pl.xp.zeros((3, pl.H, pl.W), pl.xp.uint8)
    out[0] = pl.xp.where(has & pos, 255, 0)
    out[1] = pl.xp.where(has, pl.xp.clip(g, 0, 255), 0).astype(pl.xp.uint8)
    out[2] = pl.xp.where(has & ~pos, 255, 0)
    return out


def atsurf(pl, tau_us):
    return pl.reduce(ATSURF, {'TAU': float(tau_us), 'TREF': pl.tmax()})


def voxel(pl, bins, win_us):
    T = pl.tmax()
    return pl.reduce(VOXEL, {'BINS': int(bins), 'WIN': int(win_us), 'TREF': T}, win=(T - win_us, IMAX))


def _scale(c, pct, xp):
    return xp.percentile(c[c > 0].astype(xp.float64), pct)


def _q(v, mode, xp):
    return xp.floor(v + 0.5) if mode == 'round' else xp.floor(v)


def countmask(pl, pct, mode='floor'):
    c = pl.reduce(POLCOUNT).astype(pl.xp.float64)
    sc = pl.xp.percentile(pl.xp.concatenate([c[0][c[0] > 0], c[1][c[1] > 0]]), pct)
    out = pl.xp.zeros((3, pl.H, pl.W), pl.xp.uint8)
    out[0] = _q(pl.xp.minimum(c[0] / sc, 1.0) * 255, mode, pl.xp)
    out[1] = pl.xp.where(c[0] + c[1] > 0, 255, 0)
    out[2] = _q(pl.xp.minimum(c[1] / sc, 1.0) * 255, mode, pl.xp)
    return out


def redblue(pl, pct, mode='floor'):
    xp = pl.xp
    f = xp.float32
    c = pl.reduce(POLCOUNT).astype(xp.float64)
    vp = xp.minimum(c[0].astype(f) / _scale(c[0], pct, xp).astype(f), f(1))
    vn = xp.minimum(c[1].astype(f) / _scale(c[1], pct, xp).astype(f), f(1))
    pw = vp >= vn
    a = _q(f(255) * (f(1) - vp), mode, xp)
    b = _q(f(255) * (f(1) - vn), mode, xp)
    has = c[0] + c[1] > 0
    out = xp.full((3, pl.H, pl.W), 255, xp.uint8)
    out[0] = xp.where(has & ~pw, b, 255)
    out[1] = xp.where(has, xp.where(pw, a, b), 255)
    out[2] = xp.where(has & pw, a, 255)
    return out


def event_rate(pl, bin_us):
    ST = pl.stats()
    nb = int((ST[1] - ST[0]) // bin_us) + 1
    return pl.reduce(RATE, {'BIN': int(bin_us), 'NB': nb})


def time_window(pl, t0, t1):
    return pl.map(WINDOW, win=(t0, t1))


def hot_pixel(pl, n_std):
    c = pl.reduce(COUNT).ravel()
    a = c[c > 0].astype(pl.xp.float64)
    thr = a.mean() + n_std * a.std()
    m = (c.astype(pl.xp.float64) > thr).astype(pl.xp.uint8)
    return pl.map(UNMASK, None, (m,))


def window_count(pl, t0, t1):
    return pl.reduce(COUNT, win=(t0, t1))
