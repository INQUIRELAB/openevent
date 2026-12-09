import numpy as np

from ._native import CornersGpu, CornerTracker, EfastCpu, HarrisCpu, efast_cpu_tiled, efast_file

__all__ = ["CornersGpu", "CornerTracker", "EfastCpu", "HarrisCpu", "efast", "efast_file", "harris", "track", "track_stats"]


def _cols(*cols):
    return [np.ascontiguousarray(c, dtype=np.int64) for c in cols]


def efast(x, y, p, t, width, height, threads=1):
    if threads > 1:
        return efast_cpu_tiled(width, height, *_cols(x, y, p, t), threads)
    xa, ya, pa, ta = np.asarray(x), np.asarray(y), np.asarray(p), np.asarray(t)
    if xa.dtype == np.uint16 and ya.dtype == np.uint16 and pa.dtype == np.uint8:
        if ta.dtype == np.uint32:
            return EfastCpu(width, height).run_compact_u32(
                np.ascontiguousarray(xa), np.ascontiguousarray(ya), np.ascontiguousarray(pa), np.ascontiguousarray(ta)
            )
        if ta.dtype == np.int64:
            return EfastCpu(width, height).run_compact_i64(
                np.ascontiguousarray(xa), np.ascontiguousarray(ya), np.ascontiguousarray(pa), np.ascontiguousarray(ta)
            )
    return EfastCpu(width, height)(*_cols(xa, ya, pa, ta))


def harris(x, y, p, t, width, height, threshold=0.0, scale=1e-3, time_offset=0):
    return HarrisCpu(width, height, threshold, scale, time_offset)(*_cols(x, y, p, t))


def track(x, y, t, corner, width, height, radius=4.0, max_gap=20_000):
    x, y, t = _cols(x, y, t)
    return CornerTracker(width, height, radius, max_gap)(x, y, t, np.ascontiguousarray(corner, dtype=bool))


def track_stats(ids, x, y, t, min_points=10, window=10):
    ids = np.asarray(ids)
    m = ids >= 0
    o = np.argsort(ids[m], kind="stable")
    ids = ids[m][o]
    x = np.asarray(x)[m][o].astype(np.float64)
    y = np.asarray(y)[m][o].astype(np.float64)
    t = np.asarray(t)[m][o].astype(np.int64)
    cut = np.flatnonzero(np.diff(ids)) + 1
    ages, points, sq = [], 0, []
    for a, b in zip(np.r_[0, cut], np.r_[cut, ids.size]):
        if b - a < min_points:
            continue
        ages.append(t[b - 1] - t[a])
        points += b - a
        for s in range(a, b - window + 1, window):
            tt = (t[s:s + window] - t[s]).astype(np.float64)
            if np.ptp(tt) == 0:
                continue
            e = 0.0
            for v in (x[s:s + window], y[s:s + window]):
                e = e + (v - np.polyval(np.polyfit(tt, v, 1), tt)) ** 2
            sq.append(e)
    ages = np.asarray(ages, dtype=np.int64)
    sq = np.concatenate(sq) if sq else np.zeros(0)
    return {
        "tracks": int(ages.size),
        "points": int(points),
        "age_us_median": float(np.median(ages)) if ages.size else 0.0,
        "age_us_mean": float(ages.mean()) if ages.size else 0.0,
        "local_linear_rms_px": float(np.sqrt(sq.mean())) if sq.size else 0.0,
    }
