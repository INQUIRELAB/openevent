import functools
import math

import numpy as np
import torch

REWIND = 1_000_000
I64_MIN = -(1 << 63)
I64_MAX = (1 << 63) - 1
CHUNK = 1 << 23


def _u64(c):
    return c - (1 << 64) if c >= 1 << 63 else c


GOLDEN = _u64(0x9E3779B97F4A7C15)
M1 = _u64(0xBF58476D1CE4E5B9)
M2 = _u64(0x94D049BB133111EB)


def _cols(ev):
    if ev.dim() != 2 or ev.shape[1] != 4 or ev.dtype != torch.int64:
        raise TypeError("event tensors are (N, 4) int64 with columns t, x, y, p")
    return ev[:, 0], ev[:, 1], ev[:, 2], ev[:, 3]


def check(ev, geometry):
    _, x, y, p = _cols(ev)
    w, h = (int(geometry[0]), int(geometry[1])) if geometry is not None else (1 << 16, 1 << 16)
    polarity = (p != 0) & (p != 1)
    bad = polarity | (x < 0) | (x >= w) | (y < 0) | (y >= h)
    if bool(bad.any()):
        i = int(bad.nonzero()[0, 0])
        if bool(polarity[i]):
            raise ValueError(f"event {i} has polarity {int(p[i])}; polarity must be 0 or 1")
        raise ValueError(f"event {i} at ({int(x[i])}, {int(y[i])}) lies outside the {w}x{h} geometry")


def _geometry(geometry, op):
    if geometry is None:
        raise TypeError(f"{op}() on a tensor needs geometry=(width, height)")
    return int(geometry[0]), int(geometry[1])


def _sorted(t):
    bad = t[1:] < t[:-1]
    if bool(bad.any()):
        i = int(bad.nonzero()[0, 0]) + 1
        raise ValueError(f"event {i} is earlier than the event before it; sort_by_time first")


def _count(idx, size, weights=None):
    add = torch.ones_like(idx) if weights is None else weights
    return torch.zeros(size, dtype=add.dtype, device=idx.device).index_add_(0, idx, add)


def _srl(z, k):
    return (z >> k) & ((1 << (64 - k)) - 1)


def _diff_f64(a, b):
    return ((a >> 32) - (b >> 32)).to(torch.float64) * 4294967296.0 + ((a & 0xFFFFFFFF) - (b & 0xFFFFFFFF)).to(torch.float64)


def crop(ev, *, x, y, width, height, geometry=None):
    g = _geometry(geometry, "crop")
    if width == 0 or height == 0 or x + width > g[0] or y + height > g[1] or min(x, y, width, height) < 0:
        raise ValueError(f"crop ({x}, {y}, {width}, {height}) does not lie inside the {g[0]}x{g[1]} geometry")
    _, ex, ey, _ = _cols(ev)
    out = ev[(ex >= x) & (ex < x + width) & (ey >= y) & (ey < y + height)]
    out[:, 1] -= x
    out[:, 2] -= y
    return out


def flip_x(ev, *, geometry=None):
    g = _geometry(geometry, "flip_x")
    _, x, _, _ = _cols(ev)
    out = ev.clone()
    out[:, 1] = g[0] - 1 - x
    return out


def flip_y(ev, *, geometry=None):
    g = _geometry(geometry, "flip_y")
    _, _, y, _ = _cols(ev)
    out = ev.clone()
    out[:, 2] = g[1] - 1 - y
    return out


def transpose(ev, *, geometry=None):
    t, x, y, p = _cols(ev)
    return torch.stack((t, y, x, p), 1)


def time_window(ev, *, t0=None, t1=None, geometry=None):
    if t0 is not None and t1 is not None and t1 <= t0:
        raise ValueError(f"time_window needs t1 > t0, got t0={t0} t1={t1}")
    t, _, _, _ = _cols(ev)
    keep = torch.ones_like(t, dtype=torch.bool)
    if t0 is not None:
        keep &= t >= t0
    if t1 is not None:
        keep &= t < t1
    return ev[keep]


def time_shift(ev, *, dt, geometry=None):
    t, _, _, _ = _cols(ev)
    bad = (t > I64_MAX - dt) if dt > 0 else (t < I64_MIN - dt)
    if bool(bad.any()):
        raise ValueError(f"event {int(bad.nonzero()[0, 0])}: the shifted timestamp overflows i64")
    out = ev.clone()
    out[:, 0] += dt
    return out


def downsample_xy(ev, *, factor, geometry=None):
    if factor < 1:
        raise ValueError("downsample_xy needs factor >= 1")
    _cols(ev)
    out = ev.clone()
    out[:, 1:3] = torch.div(out[:, 1:3], factor, rounding_mode="floor")
    return out


def polarity_select(ev, *, polarity, geometry=None):
    return ev[_cols(ev)[3] == polarity]


def merge_polarity(ev, *, value=0, geometry=None):
    _cols(ev)
    out = ev.clone()
    out[:, 3] = value
    return out


def hot_pixel_remove(ev, *, max_count, geometry=None):
    g = _geometry(geometry, "hot_pixel_remove")
    _, x, y, _ = _cols(ev)
    if max_count >= ev.shape[0]:
        return ev.clone()
    idx = y * g[0] + x
    counts = _count(idx, g[0] * g[1])
    return ev[counts[idx] <= max_count]


def refractory(ev, *, period_us, geometry=None):
    if period_us < 0:
        raise ValueError("refractory needs period_us >= 0")
    g = _geometry(geometry, "refractory")
    t, x, y, _ = _cols(ev)
    idx = y * g[0] + x
    order = torch.sort(idx, stable=True).indices
    si, st = idx[order], t[order]
    first = torch.ones_like(si, dtype=torch.bool)
    first[1:] = si[1:] != si[:-1]
    prev = torch.zeros_like(st)
    prev[1:] = st[:-1]
    keep = torch.empty_like(first)
    keep[order] = first | (st > prev.clamp(max=I64_MAX - period_us) + period_us)
    return ev[keep]


def random_drop(ev, *, p, seed=0, geometry=None):
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"random_drop needs 0 <= p <= 1, got {p}")
    _cols(ev)
    threshold = int(p * float(1 << 53))
    z = torch.arange(ev.shape[0], device=ev.device, dtype=torch.int64) * GOLDEN + _u64(seed % (1 << 64))
    z = (z ^ _srl(z, 30)) * M1
    z = (z ^ _srl(z, 27)) * M2
    z = z ^ _srl(z, 31)
    return ev[_srl(z, 11) >= threshold]


def sort_by_time(ev, *, geometry=None):
    t, _, _, _ = _cols(ev)
    return ev[torch.sort(t, stable=True).indices]


def _segments(t):
    starts, s, n = [0], 0, t.shape[0]
    while s < n:
        seg = t[s:]
        hw = torch.cummax(seg, 0).values
        bad = seg[1:] < hw[:-1].clamp(min=I64_MIN + REWIND) - REWIND
        if not bool(bad.any()):
            break
        s = s + 1 + int(bad.nonzero()[0, 0])
        starts.append(s)
    return starts


class _History:
    def __init__(self, a, active):
        self.a, self.active, self.hist, self.epoch = a, active, [], 0

    def push(self, index, events):
        h = self.a["history"]
        if len(self.hist) >= h:
            del self.hist[: len(self.hist) - (h - 1)]
        self.hist.append((index, events))
        self.epoch = min(self.epoch + 1, len(self.hist))

    def forget(self, index):
        start = len(self.hist) - self.epoch
        for j in range(start, len(self.hist)):
            if self.hist[j][0] == index:
                del self.hist[j]
                self.epoch -= 1
                return

    def derive(self):
        a = self.a
        if not self.hist:
            return a["dt_max"]
        quiet = min(e for _, e in self.hist)
        if quiet > 0:
            return min(max(a["k"] * self.active // quiet, a["dt_min"]), a["dt_max"])
        return a["dt_max"]


def _adaptive_dt(t, reach, starts, a, active):
    n, dev, period = t.shape[0], t.device, a["period"]
    dt = torch.empty(n, dtype=torch.int64, device=dev)
    state = _History(a, active)
    current = state.derive()
    bounds = starts + [n]
    for si in range(len(starts)):
        s, e = bounds[si], bounds[si + 1]
        ts, rs = t[s:e], reach[s:e]
        win = torch.div(torch.cummax(ts, 0).values, period, rounding_mode="floor")
        own = torch.div(ts, period, rounding_mode="floor")
        late = rs & (own < win)
        values, counts = torch.unique_consecutive(win, return_counts=True)
        run = torch.repeat_interleave(torch.arange(values.shape[0], device=dev), counts)
        counted = torch.zeros(values.shape[0], dtype=torch.int64, device=dev).index_add_(0, run, (rs & ~late).long())
        forgets = {}
        if bool(late.any()):
            pairs = torch.unique(torch.stack([run[late], own[late]], 1), dim=0).tolist()
            for k, o in pairs:
                forgets.setdefault(k, []).append(o)
        state.epoch = 0 if si > 0 else state.epoch
        wl, cl, per_run = values.tolist(), counted.tolist(), []
        tainted = True
        for k, w in enumerate(wl):
            if k > 0:
                cur = wl[k - 1]
                if not tainted:
                    state.push(cur, cl[k - 1])
                for kk in range(max(cur + 1, w - a["history"]), w):
                    state.push(kk, 0)
                tainted = False
                current = state.derive()
            per_run.append(current)
            for o in forgets.get(k, ()):
                state.forget(o)
        dt[s:e] = torch.tensor(per_run, dtype=torch.int64, device=dev)[run]
    return dt


WINDOW_DEFAULTS = {"period": 1_000_000, "history": 10, "k": 50_000, "dt_min": 5_000, "dt_max": 50_000}


def denoise_neighbour(ev, *, geometry=None, mask=None, neighbourhood="block", min_support=1, window=None):
    g = _geometry(geometry, "denoise_neighbour")
    w, h = g
    t, x, y, _ = _cols(ev)
    n, dev = ev.shape[0], ev.device
    block = {"block": True, "8": True, "cross": False, "4": False}.get(neighbourhood)
    if block is None:
        raise ValueError(f"neighbourhood must be 'block' or 'cross', not '{neighbourhood}'")
    if not 1 <= min_support <= (8 if block else 4):
        raise ValueError(f"min_support {min_support} is not between 1 and {8 if block else 4} for this neighbourhood")
    reach = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    m = None
    if mask is not None:
        m = mask.to(device=dev, dtype=torch.bool) if torch.is_tensor(mask) else torch.as_tensor(np.asarray(mask, dtype=bool), device=dev)
        if tuple(m.shape) != (h, w):
            raise ValueError(f"mask must have shape (roi height, roi width) = ({h}, {w}), not {list(m.shape)}")
        reach &= ~m[y.clamp(0, h - 1), x.clamp(0, w - 1)]
    if n == 0:
        return ev.clone()
    starts = _segments(t)
    if isinstance(window, dict):
        a = {**WINDOW_DEFAULTS, **window}
        dt = _adaptive_dt(t, reach, starts, a, w * h - (int(m.sum()) if m is not None else 0))
    else:
        dt = torch.full((n,), int(window if window is not None else 5000), dtype=torch.int64, device=dev)
    first = torch.zeros(n, dtype=torch.int64, device=dev)
    for s in starts[1:]:
        first[s:] = s
    pw = w + 2
    ridx = reach.nonzero().squeeze(1)
    rp = (y[ridx] + 1) * pw + (x[ridx] + 1)
    lookup = _pixel_lookup(rp, ridx, n, h, pw)
    offsets = [-1, 1, -pw, pw] + ([-pw - 1, -pw + 1, pw - 1, pw + 1] if block else [])
    keep = torch.zeros(n, dtype=torch.bool, device=dev)
    for c0 in range(0, ridx.shape[0], CHUNK):
        ci, cp = ridx[c0:c0 + CHUNK], rp[c0:c0 + CHUNK]
        ti, dti, fi = t[ci], dt[ci], first[ci]
        oldest = torch.where(ti < I64_MIN + dti, I64_MIN, ti - dti)
        support = torch.zeros(ci.shape[0], dtype=torch.int64, device=dev)
        for o in offsets:
            found, cj = lookup(cp + o, ci)
            support += (found & (cj >= fi) & (t[cj] >= oldest)).long()
        keep[ci] = support >= min_support
    return ev[keep]


def _pixel_lookup(rp, ridx, n, h, pw):
    if (h + 2) * pw * n <= I64_MAX + 1:
        keys = torch.sort(rp * n + ridx).values

        def packed(q, ci):
            pos = torch.searchsorted(keys, q * n + ci) - 1
            cand = keys[pos.clamp(min=0)]
            cq = torch.div(cand, n, rounding_mode="floor")
            return (pos >= 0) & (cq == q), cand - cq * n
        return packed
    order = torch.sort(rp, stable=True).indices
    sp, si = rp[order], ridx[order]
    last = max(si.shape[0] - 1, 0)
    steps = max(si.shape[0], 1).bit_length()

    def separate(q, ci):
        lo = torch.searchsorted(sp, q)
        a, b = lo, torch.searchsorted(sp, q, right=True)
        for _ in range(steps):
            mid = torch.div(a + b, 2, rounding_mode="floor")
            go = (mid < b) & (si[mid.clamp(max=last)] < ci)
            a, b = torch.where(go, mid + 1, a), torch.where(go, b, mid)
        j = a - 1
        return j >= lo, si[j.clamp(min=0, max=last)]
    return separate


def _window_mask(t, window):
    if window is None:
        return torch.ones_like(t, dtype=torch.bool)
    t0, t1 = window
    if t1 <= t0:
        raise ValueError("window: t1 must be > t0")
    return (t >= t0) & (t < t1)


def count_image(ev, *, geometry=None, polarity="split", window=None):
    w, h = _geometry(geometry, "count_image")
    t, x, y, p = _cols(ev)
    m = (x >= 0) & (x < w) & (y >= 0) & (y < h) & _window_mask(t, window)
    pix = y * w + x
    if polarity == "split":
        idx = (p & 1) * (w * h) + pix
        return _count(idx[m], 2 * w * h).to(torch.float32).reshape(2, h, w)
    if polarity == "signed":
        wt = torch.where(p != 0, 1.0, -1.0).to(torch.float64)
        return _count(pix[m], w * h, wt[m]).to(torch.float32).reshape(h, w)
    if polarity == "merged":
        return _count(pix[m], w * h).to(torch.float32).reshape(h, w)
    raise ValueError(f"polarity must be 'split', 'signed' or 'merged', not '{polarity}'")


def time_surface(ev, *, geometry=None, polarity="split", window=None, tau_us=30_000.0, t_ref=None, decay="exp"):
    w, h = _geometry(geometry, "time_surface")
    if polarity not in ("split", "merged"):
        raise ValueError("time surface: polarity must be Split or Merged")
    if not (math.isfinite(tau_us) and tau_us >= 2.2250738585072014e-308):
        raise ValueError("tau_us must be finite and at least f64::MIN_POSITIVE")
    t, x, y, p = _cols(ev)
    m = (x >= 0) & (x < w) & (y >= 0) & (y < h) & _window_mask(t, window)
    t_ref = None if t_ref == "last" else t_ref
    if t_ref is not None:
        m &= t <= t_ref
    ch = 2 if polarity == "split" else 1
    k = y * w + x
    if ch == 2:
        k = k + (p & 1) * (w * h)
    km = k[m]
    last = torch.full((ch * w * h,), I64_MIN, dtype=torch.int64, device=ev.device)
    last.scatter_reduce_(0, km, t[m], "amax")
    seen = torch.zeros(ch * w * h, dtype=torch.bool, device=ev.device).index_fill_(0, km, True)
    if t_ref is not None:
        ref = torch.tensor(t_ref, dtype=torch.int64, device=ev.device)
    elif t.shape[0]:
        ref = torch.where(m, t, I64_MIN).amax()
    else:
        ref = torch.tensor(I64_MIN, dtype=torch.int64, device=ev.device)
    age = torch.where(seen, _diff_f64(ref, last), 0.0)
    inv = 1.0 / tau_us
    if decay in ("exp", "exponential"):
        v = torch.exp(-age * inv)
    elif decay == "linear":
        v = torch.clamp(1.0 - age * inv, min=0.0)
    else:
        raise ValueError(f"decay must be 'exp' or 'linear', not '{decay}'")
    return torch.where(seen, v, 0.0).to(torch.float32).reshape(ch, h, w)


def voxel_grid(ev, *, geometry=None, bins=5, interp="bilinear", polarity="signed", normalize=None, window=None):
    w, h = _geometry(geometry, "voxel_grid")
    if bins < 1:
        raise ValueError("bins must be >= 1")
    t, x, y, p = _cols(ev)
    ing = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    if window is not None:
        t0, t1 = window
        if t1 <= t0:
            raise ValueError("window: t1 must be > t0")
    elif bool(ing.any()):
        t0, t1 = int(t[ing].min()), int(t[ing].max())
    else:
        t0, t1 = 0, 0
    span = max(t1 - t0, 1)
    scale = float(bins - 1) / float(t1 - t0) if t1 > t0 else 0.0
    m = ing & _window_mask(t, window)
    t, x, y, p = t[m], x[m], y[m], p[m]
    if polarity == "split":
        chan, val, ch = p & 1, torch.ones(t.shape[0], dtype=torch.float32, device=ev.device), 2
    elif polarity == "signed":
        chan, val, ch = torch.zeros_like(p), torch.where(p != 0, 1.0, -1.0).to(torch.float32), 1
    elif polarity == "merged":
        chan, val, ch = torch.zeros_like(p), torch.ones(t.shape[0], dtype=torch.float32, device=ev.device), 1
    else:
        raise ValueError(f"polarity must be 'split', 'signed' or 'merged', not '{polarity}'")
    plane = w * h
    pixel = y * w + x
    first = chan * bins
    out = torch.zeros(ch * bins * plane, dtype=torch.float64, device=ev.device)
    if interp == "nearest":
        edges = [e for e in (t0 - (-k * span // bins) for k in range(1, bins)) if e <= I64_MAX]
        b = torch.searchsorted(torch.tensor(edges, dtype=torch.int64, device=ev.device), t, right=True)
        out.index_add_(0, (first + b) * plane + pixel, val.to(torch.float64))
    elif interp == "bilinear":
        tn = _diff_f64(t, t0) * scale
        left = torch.floor(tn)
        wr = (tn - left).to(torch.float32)
        lb = left.to(torch.int64)
        cell = (first + lb) * plane + pixel
        idx = torch.stack([cell, cell + plane], 1).reshape(-1)
        add = torch.stack([val * (1.0 - wr), val * wr], 1).reshape(-1).to(torch.float64)
        ok = torch.stack([lb < bins, (wr > 0.0) & (lb + 1 < bins)], 1).reshape(-1)
        out.index_add_(0, idx[ok], add[ok])
    else:
        raise ValueError(f"interp must be 'bilinear' or 'nearest', not '{interp}'")
    out = out.to(torch.float32)
    normalize = None if normalize == "none" else normalize
    if normalize == "max_abs" and out.numel():
        top = out.abs().amax()
        out = torch.where(top > 0.0, out / top, out)
    elif normalize == "mean_std":
        nz = out != 0
        v = torch.where(nz, out.to(torch.float64), 0.0)
        k = nz.sum()
        mean = v.sum() / k
        std = (torch.clamp((v * v).sum() / k - mean * mean, min=0.0)).sqrt()
        out = torch.where(nz & (k > 0) & (std > 0.0), ((v - mean) / std).to(torch.float32), out)
    elif normalize is not None:
        raise ValueError(f"normalize must be None, 'mean_std' or 'max_abs', not '{normalize}'")
    return out.reshape((2, bins, h, w) if ch == 2 else (bins, h, w))


def event_frame_bins(ev, *, geometry=None, bins=10, window=None):
    v = voxel_grid(ev, geometry=geometry, bins=bins, interp="nearest", polarity="split", window=window)
    return v.permute(1, 0, 2, 3).contiguous()


def hats(ev, *, geometry=None, cell=10, radius=3, delta_t_us=100_000, tau_us=1_000_000.0):
    g = _geometry(geometry, "hats")
    if cell < 1 or delta_t_us < 0 or not (math.isfinite(tau_us) and tau_us > 0.0):
        raise ValueError("hats needs cell >= 1, delta_t_us >= 0 and a finite tau_us > 0")
    t, x, y, p = _cols(ev)
    _sorted(t)
    gx, gy = -(-g[0] // cell), -(-g[1] // cell)
    side = 2 * radius + 1
    surface, groups, dev = side * side, 2 * gy * gx, ev.device
    group = (p & 1) * (gy * gx) + torch.div(y, cell, rounding_mode="floor") * gx + torch.div(x, cell, rounding_mode="floor")
    hist = torch.zeros(groups * surface, dtype=torch.float64, device=dev)
    counts = _count(group, groups)
    n = t.shape[0]
    if n:
        order = torch.sort(group, stable=True).indices
        sg, st, sx, sy = group[order], t[order], x[order], y[order]
        times = torch.unique(st)
        ranks = times.shape[0] + 1
        if groups * ranks > I64_MAX:
            raise ValueError(f"hats: {groups} cells x {n} events exceed the search key range")
        key = sg * ranks + torch.searchsorted(times, st)
        oldest = torch.where(st < I64_MIN + delta_t_us, I64_MIN, st - delta_t_us)
        lo = torch.searchsorted(key, sg * ranks + torch.searchsorted(times, oldest))
        pos = torch.arange(n, device=dev)
        live = pos
        k = 0
        while live.numel():
            j = live - k
            dx, dy = sx[j] - sx[live], sy[j] - sy[live]
            ok = (dx.abs() <= radius) & (dy.abs() <= radius)
            i, j = live[ok], j[ok]
            val = torch.exp(-(st[i] - st[j]).to(torch.float64) / tau_us)
            hist.index_add_(0, sg[i] * surface + (dy[ok] + radius) * side + (dx[ok] + radius), val)
            k += 1
            live = live[live - k >= lo[live]]
    out = hist.view(groups, surface) / counts.clamp(min=1).to(torch.float64)[:, None]
    return out.to(torch.float32).reshape(2, gy, gx, side, side)


def _memory(fn):
    @functools.wraps(fn)
    def run(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except RuntimeError as error:
            text = str(error)
            if "out of memory" in text.lower() or "not enough memory" in text or "can't allocate memory" in text:
                raise MemoryError(f"cannot allocate the op output: {text}") from None
            raise
    return run


for _name in ("crop", "flip_x", "flip_y", "transpose", "time_window", "time_shift", "downsample_xy", "polarity_select", "merge_polarity",
              "hot_pixel_remove", "denoise_neighbour", "refractory", "random_drop", "sort_by_time", "count_image", "time_surface",
              "voxel_grid", "event_frame_bins", "hats"):
    globals()[_name] = _memory(globals()[_name])
