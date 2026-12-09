"""Array kernels behind ``transforms``: Tonic 1.7 semantics on structured event arrays, vectorized."""
from math import ceil

import numpy as np
from numpy.lib import recfunctions as rfn

from . import slicers as _slicers

__all__ = [
    "crop_numpy", "decimate_numpy", "denoise_numpy", "differentiator_downsample", "drop_by_area_numpy",
    "drop_by_time_numpy", "drop_event_numpy", "drop_pixel_numpy", "drop_pixel_raster", "identify_hot_pixel",
    "identify_hot_pixel_raster", "integrator_downsample", "refractory_period_numpy", "spatial_jitter_numpy",
    "time_jitter_numpy", "time_skew_numpy", "to_averaged_timesurface_numpy", "to_bina_rep_numpy", "to_frame_numpy",
    "to_timesurface_numpy", "to_voxel_grid_numpy", "uniform_noise_numpy",
]


def _axis(values, size):
    v = np.asarray(values).astype(np.int64, copy=False)
    if v.size and (v.min() < -size or v.max() >= size):
        bad = v[(v < -size) | (v >= size)][0]
        raise IndexError(f"index {bad} is out of bounds for axis with size {size}")
    return np.where(v < 0, v + size, v)


def _pixels(events, height):
    return events["x"].astype(np.int64) * height + events["y"].astype(np.int64)


def _xy(events):
    return np.ascontiguousarray(events["x"], np.int64), np.ascontiguousarray(events["y"], np.int64)


def denoise_numpy(events, filter_time=10000):
    assert "x" and "y" and "t" in events.dtype.names
    from ... import _native
    width = int(events["x"].max()) + 1
    height = int(events["y"].max()) + 1
    x, y = _xy(events)
    t = events["t"]
    stamp = np.ascontiguousarray(t + filter_time, np.float64)
    keep = _native._tonic_denoise_mask(x, y, np.ascontiguousarray(t, np.float64), stamp, float(np.float64(filter_time)), width, height)
    return events[keep]


def refractory_period_numpy(events, refractory_period):
    assert "t" and "x" and "y" in events.dtype.names
    from ... import _native
    width = int(events["x"].max()) + 1
    height = int(events["y"].max()) + 1
    x, y = _xy(events)
    keep = _native._tonic_refractory_mask(x, y, np.ascontiguousarray(events["t"], np.float64), float(refractory_period), width, height)
    return events[keep]


def decimate_numpy(events, n):
    assert "x" in events.dtype.names
    assert n > 0, "n has to be an integer greater than zero."
    if "y" in events.dtype.names:
        key = _pixels(events, int(np.max(events["y"])) + 1)
    else:
        key = events["x"].astype(np.int64)
    order = np.argsort(key, kind="stable")
    k = key[order]
    start = np.r_[0, np.flatnonzero(k[1:] != k[:-1]) + 1]
    rank = np.arange(len(k)) - np.repeat(start, np.diff(np.r_[start, len(k)])) + 1
    keep = np.zeros(len(events), bool)
    keep[order[rank % n == 0]] = True
    out = events[keep]
    return out if len(out) else np.array([])


def crop_numpy(events, sensor_size, target_size):
    assert target_size[0] <= sensor_size[0] and target_size[1] <= sensor_size[1]
    assert "x" and "y" in events.dtype.names
    x0 = int(np.random.rand() * (sensor_size[0] - target_size[0]))
    y0 = int(np.random.rand() * (sensor_size[1] - target_size[1]))
    x, y = events["x"], events["y"]
    out = events[(x >= x0) & (x < x0 + target_size[0]) & (y >= y0) & (y < y0 + target_size[1])]
    out["x"] -= x0
    out["y"] -= y0
    return out


def drop_event_numpy(events, drop_probability):
    n = events.shape[0]
    drop = np.random.choice(n, int(drop_probability * n + 0.5), replace=False)
    return np.delete(events, drop, axis=0)


def _ratio_ok(r):
    return (isinstance(r, float) and 0.0 <= r < 1.0) or (isinstance(r, tuple) and len(r) == 2 and all(0 <= v < 1.0 for v in r))


def drop_by_time_numpy(events, duration_ratio=0.2):
    assert "p" in events.dtype.names
    assert _ratio_ok(duration_ratio)
    t_end = events["t"].max()
    if type(duration_ratio) is tuple:
        duration_ratio = np.random.uniform(duration_ratio[0], duration_ratio[1])
    span = (t_end - 0.0) * duration_ratio
    start = np.random.uniform(0.0, t_end - span)
    return np.delete(events, (events["t"] >= start) & (events["t"] <= start + span))


def drop_by_area_numpy(events, sensor_size, area_ratio=0.2):
    assert "p" in events.dtype.names
    assert _ratio_ok(area_ratio)
    if not sensor_size:
        sensor_size = (int(events["x"].max() + 1), int(events["y"].max() + 1), len(np.unique(events["p"])))
    if type(area_ratio) is tuple:
        area_ratio = np.random.uniform(area_ratio[0] and area_ratio[1])
    cut_w = int(sensor_size[0] * area_ratio)
    cut_h = int(sensor_size[1] * area_ratio)
    x1 = np.random.randint(0, sensor_size[0] - cut_w)
    y1 = np.random.randint(0, sensor_size[1] - cut_h)
    x, y = events["x"], events["y"]
    return np.delete(events, (x >= x1) & (y >= y1) & (x <= x1 + cut_w - 1) & (y <= y1 + cut_h - 1))


def identify_hot_pixel(events, hot_pixel_frequency):
    assert "x" and "y" and "t" in events.dtype.names
    total = events["t"][-1] - events["t"][0]
    w = int(events["x"].max()) + 1
    h = int(events["y"].max()) + 1
    counts = np.bincount(events["x"].astype(np.int64) * h + events["y"].astype(np.int64), minlength=w * h).reshape(w, h)
    return np.asarray((counts > hot_pixel_frequency * total * 1e-6).nonzero()).T


def identify_hot_pixel_raster(events, hot_pixel_frequency):
    merged = events.sum(0) if events.ndim == 3 else events.sum(0).sum(0)
    ind = np.argwhere(merged > hot_pixel_frequency)
    return tuple(zip(ind[:, 1], ind[:, 0]))


def drop_pixel_numpy(events, coordinates):
    assert "x" and "y" in events.dtype.names
    coords = np.asarray(list(coordinates) if not isinstance(coordinates, np.ndarray) else coordinates, dtype=np.int64).reshape(-1, 2)
    if not len(coords):
        return events[np.ones(len(events), bool)]
    x = events["x"].astype(np.int64)
    y = events["y"].astype(np.int64)
    lo = min(int(coords[:, 1].min()), int(y.min()) if len(y) else 0)
    span = max(int(coords[:, 1].max()), int(y.max()) if len(y) else 0) - lo + 1
    drop = np.isin(x * span + (y - lo), coords[:, 0] * span + (coords[:, 1] - lo))
    return events[~drop]


def drop_pixel_raster(raster, coordinates):
    assert raster.ndim in (3, 4)
    for x, y in coordinates:
        raster[..., y, x] = 0
    return raster


def spatial_jitter_numpy(events, sensor_size, var_x=1, var_y=1, sigma_xy=0, clip_outliers=False):
    assert "x" and "y" in events.dtype.names
    shifts = np.random.multivariate_normal([0, 0], [[var_x, sigma_xy], [sigma_xy, var_y]], len(events))
    events["x"] = events["x"] + shifts[:, 0]
    events["y"] = events["y"] + shifts[:, 1]
    if clip_outliers:
        x, y = events["x"], events["y"]
        events = np.delete(events, np.where((x < 0) | (x >= sensor_size[0]) | (y < 0) | (y >= sensor_size[1])), axis=0)
    return events


def time_jitter_numpy(events, std=1, clip_negative=False, sort_timestamps=False):
    assert "t" in events.dtype.names
    events["t"] = events["t"] + np.random.normal(0, std, len(events))
    if clip_negative:
        events = np.delete(events, np.where(events["t"] < 0), axis=0)
    if sort_timestamps:
        events = events[np.argsort(events["t"])]
    return events


def time_skew_numpy(events, coefficient, offset=0):
    assert "t" in events.dtype.names
    if isinstance(coefficient, tuple):
        coefficient = (coefficient[1] - coefficient[0]) * np.random.random_sample() + coefficient[0]
    if isinstance(offset, tuple):
        offset = (offset[1] - offset[0]) * np.random.random_sample() + offset[0]
    events["t"] = events["t"] * coefficient + offset
    return events


def uniform_noise_numpy(events, sensor_size, n):
    noise = np.zeros(n, dtype=events.dtype)
    bounds = {"x": (0, sensor_size[0]), "y": (0, sensor_size[1]), "p": (0, sensor_size[2])}
    low = high = None
    for name in events.dtype.names:
        if name == "t":
            low, high = events["t"].min(), events["t"].max()
        elif name in bounds:
            low, high = bounds[name]
        noise[name] = np.random.uniform(low=low, high=high, size=n)
    both = np.concatenate((events, noise))
    return both[np.argsort(both["t"])]


def _sensor(events, sensor_size):
    if sensor_size:
        return sensor_size
    sx = int(events["x"].max() + 1)
    sp = len(np.unique(events["p"]))
    if "y" in events.dtype.names:
        return (sx, int(events["y"].max() + 1), sp)
    return (sx, 1, sp)


def _ranges(bounds):
    starts = np.asarray([b[0] for b in bounds], np.int64).reshape(-1)
    ends = np.asarray([b[1] for b in bounds], np.int64).reshape(-1)
    lens = np.maximum(ends - starts, 0)
    total = int(lens.sum())
    slot = np.repeat(np.arange(len(starts)), lens)
    offsets = np.arange(total) - np.repeat(np.cumsum(lens) - lens, lens)
    return slot, np.repeat(starts, lens) + offsets


def _clip_bounds(bounds, n):
    out = []
    for s, e in bounds:
        s, e = int(s), int(e)
        s = max(s + n, 0) if s < 0 else min(s, n)
        e = max(e + n, 0) if e < 0 else min(e, n)
        out.append((s, e))
    return out


def to_frame_numpy(events, sensor_size, time_window=None, event_count=None, n_time_bins=None, n_event_bins=None,
                   overlap=0.0, include_incomplete=False, start_time=None, end_time=None):
    assert "x" and "t" and "p" in events.dtype.names
    if sum(v is not None for v in (time_window, event_count, n_time_bins, n_event_bins)) != 1:
        raise ValueError("Please assign a value to exactly one of the parameters time_window, event_count, n_time_bins or n_event_bins.")
    sensor_size = _sensor(events, sensor_size)
    p = events["p"]
    if sensor_size[2] == 1:
        if np.unique(p).size > 1:
            raise ValueError("Single polarity sensor, but events contain both polarities.")
        p = np.zeros(len(events), np.int64)
    if time_window:
        bounds = _slicers.SliceByTime(time_window, overlap, include_incomplete, start_time, end_time).get_slice_metadata(events, None)
    elif event_count:
        bounds = _slicers.SliceByEventCount(event_count, overlap, include_incomplete).get_slice_metadata(events, None)
    elif n_time_bins:
        bounds = _slicers.SliceByTimeBins(n_time_bins, overlap).get_slice_metadata(events, None)
    else:
        bounds = _slicers.SliceByEventBins(n_event_bins, overlap).get_slice_metadata(events, None)
    bounds = _clip_bounds(bounds, len(events))
    slot, rows = _ranges(bounds) if bounds else (np.zeros(0, np.int64), np.zeros(0, np.int64))
    n_pol = sensor_size[2]
    pi = _axis(np.asarray(p)[rows].astype(int), n_pol)
    if "y" in events.dtype.names:
        w, h = sensor_size[0], sensor_size[1]
        cell = (pi * h + _axis(events["y"][rows], h)) * w + _axis(events["x"][rows], w)
        size = n_pol * h * w
        shape = (len(bounds), n_pol, h, w)
    else:
        w = sensor_size[0]
        cell = pi * w + _axis(events["x"][rows], w)
        size = n_pol * w
        shape = (len(bounds), n_pol, w)
    counts = np.bincount(slot * size + cell, minlength=len(bounds) * size)
    return counts.astype(np.int16).reshape(shape)


def to_voxel_grid_numpy(events, sensor_size, n_time_bins=10):
    assert "x" and "y" and "t" and "p" in events.dtype.names
    assert sensor_size[2] == 2
    w, h = sensor_size[0], sensor_size[1]
    t = events["t"]
    pols = events["p"].copy()
    pols[pols == 0] = -1
    span = t[-1] - t[0] if len(t) else 0
    if span != 0 and t.dtype.kind in "iuf" and isinstance(n_time_bins, (int, np.integer)):
        from ... import _native
        x, y = _xy(events)
        grid = _native._tonic_voxel_grid(x, y, np.ascontiguousarray(t, np.float64), np.ascontiguousarray(pols, np.float64),
                                         float(np.float64(t[0])), float(np.float64(span)), int(n_time_bins), int(w), int(h))
        return grid.reshape(n_time_bins, 1, h, w)
    ts = n_time_bins * (t.astype(float) - t[0]) / (t[-1] - t[0])
    tis = ts.astype(int)
    dts = ts - tis
    left = pols * (1.0 - dts)
    right = pols * dts
    base = events["x"].astype(int) + events["y"].astype(int) * w
    a = tis < n_time_bins
    b = (tis + 1) < n_time_bins
    plane = w * h
    size = n_time_bins * plane
    idx = np.concatenate((_axis(base[a] + tis[a] * plane, size), _axis(base[b] + (tis[b] + 1) * plane, size)))
    weights = np.concatenate((left[a], right[b])).astype(np.float64, copy=False)
    grid = np.bincount(idx, weights=weights, minlength=size) if len(idx) else np.zeros(size)
    return grid.reshape(n_time_bins, 1, h, w)


def to_timesurface_numpy(events, sensor_size, dt, tau, overlap=0, include_incomplete=False):
    assert dt >= 0, "Parameter delta_t cannot be negative."
    pieces = _slicers.slice_events_by_time(events, time_window=dt, overlap=overlap, include_incomplete=include_incomplete)
    memory = np.full(sensor_size[::-1], -np.inf)
    shape = memory.shape
    start = pieces[0]["t"][0]
    out = np.empty((len(pieces), *shape))
    for i, piece in enumerate(pieces):
        if len(piece):
            idx = np.ravel_multi_index((piece["p"].astype(int), piece["y"].astype(int), piece["x"].astype(int)), shape, mode="wrap")
            memory.reshape(-1)[idx] = piece["t"].astype(int)
        np.exp(-((i + 1) * dt + start - memory) / tau, out=out[i])
    return out


def to_bina_rep_numpy(event_frames, n_frames=1, n_bits=8):
    assert isinstance(event_frames, np.ndarray) and event_frames.ndim == 4
    assert n_frames >= 1
    assert n_bits >= 2
    if event_frames.shape[0] != n_bits * n_frames:
        raise ValueError(f"the input event_frames must have the right number of frames to the targeted sequence of {n_frames} bina-rep event frames of {n_bits}-bit representation. Got: {event_frames.shape[0]} frames. Expected: {n_frames}x{n_bits}={n_bits * n_frames} frames.")
    binary = (event_frames > 0).astype(np.float32)
    weights = (2 ** np.arange(n_bits - 1, -1, -1, dtype=np.float32)).reshape(n_bits, 1, 1, 1)
    out = np.zeros((n_frames, *binary.shape[1:]), np.float32)
    for i in range(n_frames):
        out[i] = np.sum(weights * binary[i * n_bits:(i + 1) * n_bits], 0) / (2 ** n_bits - 1)
    return out


def to_averaged_timesurface_numpy(events, sensor_size, cell_size, surface_size, time_window, tau, decay):
    assert surface_size <= cell_size
    assert surface_size % 2 != 0
    assert "p" in events.dtype.names
    assert decay in ("lin", "exp")
    w, h, n_pol = sensor_size
    grid_w = ceil(w / cell_size)
    n_cells = int(grid_w * ceil(h / cell_size))
    rho = surface_size // 2
    hist = np.zeros((n_cells, n_pol, surface_size, surface_size), np.float32)
    if not len(events):
        return hist
    x = events["x"].astype(np.int64)
    y = events["y"].astype(np.int64)
    cell = (y // cell_size) * grid_w + x // cell_size
    pol = np.maximum(0, events["p"].astype(np.int64))
    t = events["t"].astype(np.float32)
    group = cell * n_pol + pol
    order = np.argsort(group, kind="stable")
    g = group[order]
    edges = np.r_[0, np.flatnonzero(g[1:] != g[:-1]) + 1, len(g)]
    for a, b in zip(edges[:-1], edges[1:]):
        rows = order[a:b]
        n = len(rows)
        gx, gy, gt = x[rows], y[rows], t[rows]
        surfaces = np.zeros((n, surface_size, surface_size), np.float32)
        step = max(1, (1 << 22) // max(n, 1))
        for lo in range(0, n, step):
            hi = min(n, lo + step)
            i = np.arange(lo, hi)[:, None]
            j = np.arange(hi)[None, :]
            dx = gx[None, :hi] - gx[lo:hi, None]
            dy = gy[None, :hi] - gy[lo:hi, None]
            t_start = np.maximum(np.float32(0), gt[lo:hi, None] - time_window)
            ok = (j < i) & (np.abs(dx) <= rho) & (np.abs(dy) <= rho) & (gt[None, :hi] >= t_start)
            ii, jj = np.nonzero(ok)
            if not len(ii):
                continue
            ev = ii + lo
            gap = gt[ev] - gt[jj]
            val = np.exp(-gap / tau) if decay == "exp" else -gap / (3 * tau) + 1
            np.add.at(surfaces, (ev, dy[ii, jj] + rho, dx[ii, jj] + rho), val.astype(np.float32))
        surfaces[:, rho, rho] += 1
        hist[g[a] // n_pol, g[a] % n_pol] = np.sum(surfaces, axis=0) / max(1, n)
    return hist


def integrator_downsample(events, sensor_size, target_size, dt, noise_threshold=0, differentiator_call=False):
    assert "t" in events.dtype.names
    assert isinstance(noise_threshold, int)
    assert dt is not None
    events = events.copy()
    dt_scaling = False
    if np.issubdtype(events["t"].dtype, np.integer):
        dt *= 1000
        dt_scaling = True
    if differentiator_call:
        assert dt // events["t"][-1] == 0
    factor = np.asarray(target_size) / sensor_size[:-1]
    events["x"] = events["x"] * factor[0]
    events["y"] = events["y"] * factor[1]
    frames = to_frame_numpy(events, sensor_size=(*target_size, 2), time_window=dt)
    diffs = frames[:, 1] - frames[:, 0]
    spike = np.zeros(np.flip(target_size))
    history = []
    out = []
    for step, frame in enumerate(diffs):
        spike += frame
        pos = np.stack(np.nonzero(spike >= noise_threshold)).T
        neg = np.stack(np.nonzero(-spike >= noise_threshold)).T
        if pos.size or neg.size:
            history.append((step * dt, spike.copy()))
            spike[pos[:, 0], pos[:, 1]] = 0
            spike[neg[:, 0], neg[:, 1]] = 0
            out.append(np.column_stack((np.flip(pos, axis=1), np.ones((len(pos), 1)), step * dt * np.ones((len(pos), 1)))))
            out.append(np.column_stack((np.flip(neg, axis=1), np.zeros((len(neg), 1)), step * dt * np.ones((len(neg), 1)))))
    if differentiator_call:
        return dt_scaling, history
    dtype = np.dtype({"names": ["x", "y", "p", "t"], "formats": ["i4"] * 4})
    return rfn.unstructured_to_structured(np.concatenate(out), dtype=dtype)


def differentiator_downsample(events, sensor_size, target_size, dt, differentiator_time_bins=2, noise_threshold=0):
    assert "t" in events.dtype.names
    assert differentiator_time_bins % 1 == 0 and differentiator_time_bins >= 1
    dt_scaling, history = integrator_downsample(events.copy(), sensor_size=sensor_size, target_size=target_size,
                                                dt=dt / differentiator_time_bins, noise_threshold=noise_threshold, differentiator_call=True)
    if dt_scaling:
        dt *= 1000
    frames = np.zeros((int(history[-1][0] // dt + 1), *np.flip(target_size), 2))
    for stamp, spike in history:
        k = int(stamp // dt)
        frames[k, ..., 1] += spike >= noise_threshold
        frames[k, ..., 0] += -spike >= noise_threshold
    steps, y, x, p = np.nonzero(np.diff(frames, axis=0).clip(min=0))
    dtype = np.dtype({"names": ["x", "y", "p", "t"], "formats": ["i4"] * 4})
    return rfn.unstructured_to_structured(np.column_stack((x, y, p.astype(bool), steps * dt)), dtype=dtype)
