import numpy as np
import pytest

from event_vision_sdk import _native


def evt3(t, x, y, p):
    n = len(t)
    th = t >> 12
    first = np.zeros(n, bool)
    first[0] = True
    nth = first.copy()
    nth[1:] |= th[1:] != th[:-1]
    ntl = nth.copy()
    ntl[1:] |= t[1:] != t[:-1]
    ny = first.copy()
    ny[1:] |= y[1:] != y[:-1]
    cnt = nth.astype(np.int64) + ntl + ny + 1
    off = np.cumsum(cnt) - cnt
    w = np.zeros(int(cnt.sum()), np.uint16)
    w[off[nth]] = 0x8000 | (th[nth] & 0xFFF)
    pos = off + nth
    w[pos[ntl]] = 0x6000 | (t[ntl] & 0xFFF)
    pos = pos + ntl
    w[pos[ny]] = y[ny] & 0x7FF
    pos = pos + ny
    w[pos] = 0x2000 | (p << 11) | (x & 0x7FF)
    return w.astype("<u2").view(np.uint8)


def scene(v, windows=3, L=50_000):
    rng = np.random.default_rng(3)
    pts = rng.uniform([0, 0], [240, 180], (300, 2))
    t = np.sort(rng.integers(0, windows * L, windows * 6000))
    mid = (t // L) * L + L / 2
    k = rng.integers(0, len(pts), len(t))
    u = np.rint(pts[k, 0] + v[0] * (t - mid) * 1e-6)
    w = np.rint(pts[k, 1] + v[1] * (t - mid) * 1e-6)
    m = (u >= 0) & (u < 240) & (w >= 0) & (w < 180)
    return evt3(t[m].astype(np.int64), u[m].astype(np.int64), w[m].astype(np.int64), rng.integers(0, 2, m.sum()))


def test_cmax_gpu_recovers_translation():
    g = _native.CmaxGpu(0)
    windows, events = g.load(scene((150.0, -60.0)), (240, 180), [200.0, 200.0, 120.0, 90.0], 50_000)
    assert windows == 3
    r = g.solve("translation")
    assert r["params"].shape == (3, 2)
    assert int(r["events"].sum()) == events
    np.testing.assert_allclose(r["params"], np.tile([150.0, -60.0], (3, 1)), atol=4.0)


def test_cmax_gpu_rejects_unknown_model():
    g = _native.CmaxGpu(0)
    g.load(scene((0.0, 0.0), windows=1), (240, 180), [200.0, 200.0, 120.0, 90.0], 50_000)
    with pytest.raises(ValueError):
        g.solve("affine")
