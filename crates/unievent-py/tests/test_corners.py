import numpy as np
import pytest

from event_vision_sdk import corners


RX3 = [0, 1, 2, 3, 3, 3, 2, 1, 0, -1, -2, -3, -3, -3, -2, -1]
RY3 = [3, 3, 2, 1, 0, -1, -2, -3, -3, -3, -2, -1, 0, 1, 2, 3]
RX4 = [0, 1, 2, 3, 4, 4, 4, 3, 2, 1, 0, -1, -2, -3, -4, -4, -4, -3, -2, -1]
RY4 = [4, 4, 3, 2, 1, 0, -1, -2, -3, -4, -4, -4, -3, -2, -1, 0, 1, 2, 3, 4]
NEVER = np.iinfo(np.int64).min


def synth(n, w, h, seed):
    r = np.random.default_rng(seed)
    k = np.arange(n)
    on = r.random(n) < 0.7
    x = np.where(on, np.minimum((8 + k * 40 // n) % w + r.integers(0, 7, n), w - 1), r.integers(0, w, n))
    y = np.where(on, np.minimum((6 + k * 30 // n) % h + r.integers(0, 7, n), h - 1), r.integers(0, h, n))
    p = r.integers(0, 2, n)
    t = 1000 + np.cumsum(r.integers(0, 3, n))
    return x.astype(np.int64), y.astype(np.int64), p.astype(np.int64), t.astype(np.int64)


def ring(v, mn, mx):
    n = len(v)
    for ln in range(mn, mx + 1):
        for s in range(n):
            arc = [v[(s + q) % n] for q in range(ln)]
            rest = [v[(s + q) % n] for q in range(ln, n)]
            if min(arc) > max(rest):
                return True
    return False


def ref_efast(x, y, p, t, w, h):
    sae = np.full((2, h, w), NEVER, dtype=np.int64)
    out = np.zeros(t.size, dtype=bool)
    for i in range(t.size):
        xi, yi, pi = int(x[i]), int(y[i]), int(p[i] > 0)
        if 4 <= xi < w - 4 and 4 <= yi < h - 4:
            s = sae[pi]
            if ring([s[yi + b, xi + a] for a, b in zip(RX3, RY3)], 3, 6):
                out[i] = ring([s[yi + b, xi + a] for a, b in zip(RX4, RY4)], 4, 8)
        sae[pi, yi, xi] = t[i]
    return out


def test_efast_equals_reference_arc_test():
    w, h = 40, 32
    x, y, p, t = synth(6000, w, h, 1)
    got = corners.efast(x, y, p, t, w, h)
    assert got.dtype == bool and got.any()
    assert np.array_equal(got, ref_efast(x, y, p, t, w, h))


def test_efast_distinguishes_timestamp_zero_from_unseen():
    x = [12, 13, 14, 12, 13, 14, 15, 12]
    y = [15, 15, 14, 16, 16, 15, 14, 12]
    p = [1] * 8
    t = [0] * 7 + [1]
    assert corners.efast(x, y, p, t, 240, 180).tolist() == [False] * 7 + [True]


def test_classes_carry_the_surface_across_calls():
    w, h = 64, 48
    x, y, p, t = synth(30000, w, h, 2)
    for whole, det in [
        (corners.efast(x, y, p, t, w, h), corners.EfastCpu(w, h)),
        (corners.harris(x, y, p, t, w, h, threshold=0.0), corners.HarrisCpu(w, h, 0.0)),
    ]:
        k = t.size // 3
        assert np.array_equal(np.concatenate([det(x[:k], y[:k], p[:k], t[:k]), det(x[k:], y[k:], p[k:], t[k:])]), whole)


def test_harris_threshold_orders_the_counts():
    w, h = 64, 48
    x, y, p, t = synth(30000, w, h, 3)
    lo = corners.harris(x, y, p, t, w, h, threshold=-0.02).sum()
    hi = corners.harris(x, y, p, t, w, h, threshold=0.05).sum()
    assert lo >= hi and lo > 0


def test_outside_event_is_value_error():
    with pytest.raises(ValueError, match="outside"):
        corners.efast([8], [0], [0], [1], 8, 8)


def test_track_links_moving_corner():
    ids = corners.track([10, 11, 12, 40, 13, 14, 40], [10, 10, 11, 30, 11, 12, 30], [0, 10, 20, 25, 30, 40, 500], [1, 1, 1, 1, 0, 1, 1], 64, 48, radius=3.0, max_gap=100)
    assert ids.tolist() == [0, 0, 0, 1, -1, 0, 2]


def test_track_stats_on_a_line():
    n = 40
    t = np.arange(n, dtype=np.int64) * 100
    x = 10 + np.arange(n) // 4
    y = np.full(n, 20)
    ids = corners.track(x, y, t, np.ones(n, bool), 64, 48)
    s = corners.track_stats(ids, x, y, t)
    assert s["tracks"] == 1 and s["points"] == n
    assert s["age_us_median"] == t[-1]
    assert 0.0 < s["local_linear_rms_px"] < 0.5


def test_gpu_detect_equals_cpu():
    try:
        g = corners.CornersGpu(0, _nvrtc())
    except RuntimeError as e:
        pytest.skip(f"no CUDA device: {e}")
    w, h = 346, 260
    x, y, p, t = synth(200000, w, h, 4)
    words = np.empty((t.size, 2), dtype=np.uint32)
    words[:, 0] = t
    words[:, 1] = x | (y << 14) | (p << 28)
    data = words.view(np.uint8).ravel()
    for det, want in [("efast", corners.efast(x, y, p, t, w, h)), ("harris", corners.harris(x, y, p, t, w, h))]:
        g.reset()
        fl, gx, gy, gp, gt = g.detect(data, "dat", w, h, detector=det)
        assert np.array_equal(gx, x) and np.array_equal(gy, y) and np.array_equal(gp, p) and np.array_equal(gt, t)
        assert np.array_equal(fl, want)


def _nvrtc():
    import glob
    import os
    import sys
    out = []
    for root in sys.path:
        out += sorted(glob.glob(os.path.join(root, "nvidia", "cuda_nvrtc", "lib", "libnvrtc.so*")))
    return out


def test_efast_threads_equal_one_thread():
    rng = np.random.default_rng(4)
    n, w, h = 200_000, 120, 90
    x = rng.integers(30, 90, n)
    y = rng.integers(20, 70, n)
    p = rng.integers(0, 2, n)
    t = np.cumsum(rng.integers(0, 3, n))
    one = corners.efast(x, y, p, t, w, h)
    assert one.any()
    for th in (2, 8):
        assert np.array_equal(corners.efast(x, y, p, t, w, h, threads=th), one)
