import math

import numpy as np
import pytest

import event_vision_sdk as ue

W, H = 17, 11


def synthetic(n=3000, seed=7, sorted_t=True):
    r = np.random.default_rng(seed)
    t = np.cumsum(r.integers(0, 400, n)) if sorted_t else r.integers(0, 2_000_000, n)
    x, y = r.integers(0, W, n), r.integers(0, H, n)
    hot = r.random(n) < 0.2
    x[hot], y[hot] = 3, 4
    p = r.integers(0, 2, n)
    return ue.Events.from_arrays(x, y, p, t, geometry=(W, H))


def cols(ev):
    return [np.asarray(ev[k]).astype(np.int64) for k in ("t", "x", "y", "p")]


def same(ev, t, x, y, p, geometry):
    return tuple(ev.geometry) == tuple(geometry) and all(np.array_equal(a, b) for a, b in zip(cols(ev), (t, x, y, p)))


def test_ops_geometric_match_the_model():
    ev = synthetic()
    t, x, y, p = cols(ev)
    m = (x >= 2) & (x < 12) & (y >= 1) & (y < 9)
    assert same(ue.ops.crop(ev, x=2, y=1, width=10, height=8), t[m], x[m] - 2, y[m] - 1, p[m], (10, 8)), "OPS_CROP_MUST_MATCH_MODEL"
    assert same(ue.ops.flip_x(ev), t, W - 1 - x, y, p, (W, H))
    assert same(ue.ops.flip_y(ev), t, x, H - 1 - y, p, (W, H))
    assert same(ue.ops.transpose(ev), t, y, x, p, (H, W))
    assert same(ue.ops.downsample_xy(ev, factor=3), t, x // 3, y // 3, p, (6, 4))
    with pytest.raises(ValueError, match="does not lie inside"):
        ue.ops.crop(ev, x=10, y=0, width=10, height=2)


def test_ops_temporal_match_the_model():
    ev = synthetic()
    t, x, y, p = cols(ev)
    m = (t >= 100_000) & (t < 400_000)
    assert same(ue.ops.time_window(ev, t0=100_000, t1=400_000), t[m], x[m], y[m], p[m], (W, H)), "OPS_TIME_WINDOW_MUST_MATCH_MODEL"
    edge = int(t[len(t) // 2])
    m = t < edge
    assert same(ue.ops.time_window(ev, t1=edge), t[m], x[m], y[m], p[m], (W, H)), "OPS_TIME_WINDOW_MUST_BE_HALF_OPEN"
    assert same(ue.ops.time_shift(ev, dt=-5), t - 5, x, y, p, (W, H))
    with pytest.raises(ValueError, match="overflows"):
        ue.ops.time_shift(ev, dt=2**63 - 1)


def test_ops_polarity_match_the_model():
    ev = synthetic()
    t, x, y, p = cols(ev)
    m = p == 1
    assert same(ue.ops.polarity_select(ev, polarity=1), t[m], x[m], y[m], p[m], (W, H)), "OPS_POLARITY_SELECT_MUST_KEEP_ONE"
    assert same(ue.ops.merge_polarity(ev), t, x, y, np.zeros_like(p), (W, H))


def test_ops_sort_by_time_is_stable():
    t, x, y, p = cols(synthetic(sorted_t=False))
    t = (t // 50_000) * 50_000
    ev = ue.Events.from_arrays(x, y, p, t, geometry=(W, H))
    o = np.argsort(t, kind="stable")
    assert same(ue.ops.sort_by_time(ev), t[o], x[o], y[o], p[o], (W, H)), "OPS_SORT_MUST_BE_STABLE"


def test_ops_noise_filters_match_the_models():
    ev = synthetic()
    t, x, y, p = cols(ev)
    counts = np.bincount(y * W + x, minlength=W * H)
    m = counts[y * W + x] <= 50
    assert same(ue.ops.hot_pixel_remove(ev, max_count=50), t[m], x[m], y[m], p[m], (W, H))
    last, keep = {}, []
    for i in range(len(t)):
        k = (x[i], y[i])
        keep.append(k not in last or t[i] - last[k] > 3000)
        last[k] = t[i]
    m = np.array(keep)
    assert same(ue.ops.refractory(ev, period_us=3000), t[m], x[m], y[m], p[m], (W, H)), "OPS_REFRACTORY_MUST_MATCH_MODEL"


@pytest.mark.parametrize("window", [None, 4000])
def test_ops_denoise_neighbour_is_the_studio_filter(window):
    ev = synthetic(20000)
    mask = np.zeros((H, W), dtype=bool)
    mask[4, 3] = True
    baf = dict(neighbourhood="block", min_support=1, window=dict(ue.ops.STUDIO_WINDOW) if window is None else window)
    f = ue.Filter(W, H, mask=mask, baf=baf, tick="u64")
    kept = f.apply(ev.records)
    out = ue.ops.denoise_neighbour(ev, mask=mask, window=baf["window"])
    assert np.array_equal(out.records, kept), "OPS_DENOISE_MUST_EQUAL_FILTER"
    assert 0 < len(out) < len(ev)


def test_ops_random_drop_matches_splitmix():
    ev = synthetic()
    t, x, y, p = cols(ev)
    m64 = (1 << 64) - 1

    def mix(z):
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & m64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & m64
        return z ^ (z >> 31)

    thr = int(0.3 * float(1 << 53))
    m = np.array([mix((11 + i * 0x9E3779B97F4A7C15) & m64) >> 11 >= thr for i in range(len(t))])
    assert same(ue.ops.random_drop(ev, p=0.3, seed=11), t[m], x[m], y[m], p[m], (W, H)), "OPS_RANDOM_DROP_MUST_MATCH_SPLITMIX"
    assert len(ue.ops.random_drop(ev, p=0.0)) == len(ev) and len(ue.ops.random_drop(ev, p=1.0)) == 0


def hats_model(ev, cell, radius, delta, tau):
    t, x, y, p = cols(ev)
    gx, gy = -(-W // cell), -(-H // cell)
    side = 2 * radius + 1
    hist = np.zeros((2, gy, gx, side, side))
    n = np.zeros((2, gy, gx))
    for i in range(len(t)):
        c = (p[i] & 1, y[i] // cell, x[i] // cell)
        n[c] += 1
        for j in range(i, -1, -1):
            if t[i] - t[j] > delta:
                break
            if (p[j] & 1, y[j] // cell, x[j] // cell) != c:
                continue
            dx, dy = x[j] - x[i], y[j] - y[i]
            if abs(dx) <= radius and abs(dy) <= radius:
                hist[c + (dy + radius, dx + radius)] += math.exp(-(t[i] - t[j]) / tau)
    return (hist / np.maximum(n, 1)[..., None, None]).astype(np.float32)


def test_ops_representations_match_the_models():
    ev = synthetic(1500)
    got = ue.repr.hats(ev, cell=5, radius=2, delta_t_us=5000, tau_us=2000.0)
    assert np.allclose(got, hats_model(ev, 5, 2, 5000, 2000.0), rtol=1e-6, atol=1e-7), "OPS_HATS_MUST_MATCH_MODEL"
    v = ue.represent(ev, "voxel", bins=4, interp="nearest", polarity="split")
    assert np.array_equal(ue.repr.event_frame_bins(ev, bins=4), v.transpose(1, 0, 2, 3))
    assert np.array_equal(ue.repr.count_image(ev), ue.represent(ev, "event_count"))
    assert np.array_equal(ue.repr.voxel_grid(ev, bins=3), ue.represent(ev, "voxel", bins=3))
    assert np.array_equal(ue.repr.time_surface(ev, tau_us=5000.0), ue.represent(ev, "time_surface", tau_us=5000.0))
    assert isinstance(ue.repr.time_surface(tau_us=5000.0), ue.repr.Representation)
    with pytest.raises(ValueError, match="sort_by_time"):
        ue.repr.hats(synthetic(100, sorted_t=False))


def test_ops_chain_validates_and_threads_geometry():
    ev = synthetic()
    with pytest.raises(TypeError, match="unexpected keyword"):
        ue.ops.chain([(ue.ops.crop, dict(x=0, y=0, width=4, height=4, colour=1))])
    c = ue.ops.chain([ue.ops.flip_x, (ue.ops.crop, dict(x=1, y=1, width=8, height=6)), (ue.repr.count_image, {})])
    out = c(ev)
    ref = ue.represent(ue.ops.crop(ue.ops.flip_x(ev), x=1, y=1, width=8, height=6), "event_count")
    assert out.shape == (2, 6, 8) and np.array_equal(out, ref), "OPS_CHAIN_MUST_COMPOSE"
    with pytest.raises(TypeError, match="last step"):
        ue.ops.chain([ue.repr.count_image, ue.ops.flip_x])(ev)


def test_ops_errors_are_loud():
    ev = synthetic()
    with pytest.raises(TypeError, match="unexpected keyword"):
        ue._native._op(ev, "flip_x", width=3)
    with pytest.raises(TypeError, match="needs the keyword argument"):
        ue._native._op(ev, "crop", x=0, y=0, width=2)
    with pytest.raises(ValueError, match="differs from the events"):
        ue.ops.flip_x(ev, geometry=(W + 1, H))


def _torch_or_skip(device="cpu"):
    tch = pytest.importorskip("torch", exc_type=ImportError)
    if device == "cuda" and not tch.cuda.is_available():
        pytest.skip("no CUDA device")
    return tch


DEVICES = ["cpu", "cuda"]


CASES = [
    ("crop", dict(x=2, y=1, width=10, height=8)), ("flip_x", {}), ("flip_y", {}), ("transpose", {}),
    ("time_window", dict(t0=100_000, t1=400_000)), ("time_shift", dict(dt=-7)), ("downsample_xy", dict(factor=2)),
    ("polarity_select", dict(polarity=0)), ("merge_polarity", {}), ("hot_pixel_remove", dict(max_count=40)),
    ("denoise_neighbour", {}), ("denoise_neighbour", dict(window=3000, min_support=2)), ("refractory", dict(period_us=2500)),
    ("random_drop", dict(p=0.4, seed=5)), ("sort_by_time", {}),
]


@pytest.mark.parametrize("name,params", CASES)
@pytest.mark.parametrize("device", DEVICES)
def test_ops_torch_equals_native(device, name, params):
    tch = _torch_or_skip(device)
    ev = synthetic(20000)
    native = getattr(ue.ops, name)(ev, **params)
    out = getattr(ue.ops, name)(ue.ops.to_torch(ev, device=device), geometry=(W, H), **params)
    assert isinstance(out, tch.Tensor) and out.device.type == device
    assert tch.equal(out, ue.ops.to_torch(native, device=device)), f"{name}: torch differs from native"


@pytest.mark.parametrize("name,params", [
    ("count_image", {}), ("count_image", dict(polarity="signed")), ("voxel_grid", dict(bins=4)),
    ("voxel_grid", dict(bins=6, interp="nearest", polarity="split", normalize="max_abs")),
    ("time_surface", dict(tau_us=4000.0)), ("event_frame_bins", dict(bins=5)), ("hats", dict(cell=5, radius=2, delta_t_us=4000, tau_us=3000.0)),
])
@pytest.mark.parametrize("device", DEVICES)
def test_ops_torch_representations_match_native(device, name, params):
    _torch_or_skip(device)
    ev = synthetic(5000)
    native = getattr(ue.repr, name)(ev, **params)
    out = getattr(ue.repr, name)(ue.ops.to_torch(ev, device=device), geometry=(W, H), **params).cpu().numpy()
    assert out.shape == native.shape and out.dtype == np.float32
    assert np.all(np.abs(out - native) <= 1e-5 * np.maximum(1.0, np.abs(native))), name
