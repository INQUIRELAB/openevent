import numpy as np
import pytest

import event_vision_sdk as ue

I64_MIN, I64_MAX = -(1 << 63), (1 << 63) - 1
W, H = 8, 6


def torch():
    return pytest.importorskip("torch", exc_type=ImportError)


def events(rows, geometry=(W, H)):
    t, x, y, p = (np.array([r[i] for r in rows], dtype=np.int64) for i in range(4))
    return ue.Events.from_arrays(x, y, p, t, geometry=geometry)


def both(fn, ev, **params):
    torch()
    native = fn(ev, **params)
    out = fn(ue.ops.to_torch(ev), geometry=tuple(ev.geometry), **params)
    if isinstance(native, np.ndarray):
        return native, out.numpy()
    return ue.ops.to_torch(native), out


def same(a, b):
    tch = torch()
    if isinstance(a, np.ndarray):
        return a.shape == b.shape and np.array_equal(a, b)
    return tuple(a.shape) == tuple(b.shape) and tch.equal(a, b)


def error(fn, *args, **params):
    try:
        fn(*args, **params)
    except Exception as e:
        return e
    return None


def test_ops_extreme_timestamps_agree():
    ev = events([(I64_MIN + 1, 2, 2, 1), (I64_MAX, 2, 2, 1)])
    a, b = both(ue.ops.refractory, ev, period_us=1)
    assert len(a) == 2 and same(a, b), "OPS_TORCH_REFRACTORY_MUST_NOT_OVERFLOW"
    near = events([(I64_MIN + 5, 1, 1, 1), (I64_MIN + 10, 2, 1, 1)])
    a, b = both(ue.ops.denoise_neighbour, near, window=5000)
    assert len(a) == 1 and same(a, b), "OPS_TORCH_DENOISE_SEGMENTS_MUST_NOT_OVERFLOW"
    far = events([(-(1 << 62), 1, 1, 1), ((1 << 62) + (1 << 61), 2, 1, 1)])
    a, b = both(ue.ops.denoise_neighbour, far, window=5000)
    assert len(a) == 0 and same(a, b), "OPS_TORCH_DENOISE_AGE_MUST_NOT_OVERFLOW"
    spread = events([(I64_MIN + 1, 0, 0, 1), (0, 1, 0, 0), (I64_MAX, 2, 0, 1)])
    a, b = both(ue.repr.time_surface, spread, tau_us=3e19, decay="linear", polarity="merged")
    assert b.max() <= 1.0 and same(a, b), "OPS_TORCH_TIME_SURFACE_MUST_NOT_OVERFLOW"
    for interp in ("nearest", "bilinear"):
        a, b = both(ue.repr.voxel_grid, spread, bins=4, interp=interp, polarity="split")
        assert same(a, b), f"OPS_TORCH_VOXEL_MUST_NOT_OVERFLOW {interp}"
    frames = events([(0, 0, 0, 1), (1 << 61, 1, 0, 1), (1 << 62, 2, 0, 1)])
    a, b = both(ue.repr.event_frame_bins, frames, bins=4)
    assert a[3, 1, 0, 2] == 1.0 and same(a, b), "OPS_TORCH_FRAMES_MUST_NOT_OVERFLOW"
    groups = events([(I64_MIN + 1, 0, 0, 1), (I64_MIN + 2, 1, 0, 1), (I64_MAX - 1, 5, 4, 0), (I64_MAX, 6, 4, 0)])
    a, b = both(ue.repr.hats, groups, cell=4, radius=1, delta_t_us=I64_MAX, tau_us=1e30)
    assert same(a, b), "OPS_TORCH_HATS_MUST_NOT_OVERFLOW"


def test_ops_native_refractory_sees_minimum_timestamps():
    ev = events([(I64_MIN, 3, 3, 1)] * 3 + [(I64_MIN + 1, 3, 3, 0)])
    out = ue.ops.refractory(ev, period_us=0)
    assert np.array_equal(np.asarray(out["t"]), [I64_MIN, I64_MIN + 1]), "OPS_REFRACTORY_MINIMUM_TIMESTAMP_MUST_BE_SEEN"


def test_ops_repeated_minimum_timestamps_are_suppressed():
    ev = events([(I64_MIN, 3, 3, 1)] * 3 + [(I64_MIN + 1, 3, 3, 0)])
    a, b = both(ue.ops.refractory, ev, period_us=0)
    assert len(a) == 2 and same(a, b), "OPS_TORCH_REFRACTORY_MINIMUM_MUST_MATCH"


def test_ops_identical_events_accumulate_bit_for_bit():
    ev = events([(1, 0, 0, 1)] * 10_000, geometry=(1, 1))
    a, b = both(ue.repr.voxel_grid, ev, bins=2, window=(0, 3))
    assert same(a, b), "OPS_VOXEL_ACCUMULATION_MUST_MATCH"
    a, b = both(ue.repr.voxel_grid, ev, bins=3, interp="nearest", polarity="signed")
    assert same(a, b)
    a, b = both(ue.repr.count_image, ev, polarity="signed")
    assert same(a, b) and a[0, 0] == 10_000


BAD_PARAMS = [
    (ValueError, "polarity", "polarity_select", dict(polarity=2)),
    (ValueError, "value", "merge_polarity", dict(value=256)),
    (ValueError, "max_count", "hot_pixel_remove", dict(max_count=-1)),
    (ValueError, "factor", "downsample_xy", dict(factor=1.5)),
    (ValueError, "seed", "random_drop", dict(p=0.5, seed=-1)),
    (TypeError, "unknown key", "denoise_neighbour", dict(window=dict(period=1000, colour=1))),
    (ValueError, "history", "denoise_neighbour", dict(window=dict(history=0))),
    (ValueError, "dt_min", "denoise_neighbour", dict(window=dict(dt_min=10, dt_max=5))),
    (ValueError, "bins", "voxel_grid", dict(bins=0)),
    (ValueError, "tau_us", "hats", dict(tau_us=float("nan"))),
]


@pytest.mark.parametrize("kind,match,name,params", BAD_PARAMS)
@pytest.mark.parametrize("rows", [[(10, 1, 1, 1), (20, 2, 2, 0)], []])
def test_ops_parameters_are_validated_on_both_paths(kind, match, name, params, rows):
    tch = torch()
    ev = events(rows)
    fn = getattr(ue.ops, name, None) or getattr(ue.repr, name)
    got = [error(fn, ev, **params), error(fn, ue.ops.to_torch(ev) if rows else tch.zeros((0, 4), dtype=tch.int64), geometry=(W, H), **params)]
    assert all(type(e) is kind and match in str(e) for e in got), f"OPS_PARAMETERS_MUST_BE_VALIDATED: {got}"


def test_ops_native_parameters_are_validated():
    ev, empty = events([(10, 1, 1, 1), (20, 2, 2, 0)]), events([])
    got = [error(getattr(ue.ops, name), e, **params) for _, _, name, params in BAD_PARAMS[:8] for e in (ev, empty)]
    want = [(kind, match) for kind, match, _, _ in BAD_PARAMS[:8] for _ in (ev, empty)]
    assert all(type(e) is k and m in str(e) for e, (k, m) in zip(got, want)), f"OPS_NATIVE_PARAMETERS_MUST_BE_VALIDATED: {got}"


def test_ops_native_geometry_conflicts_raise():
    ev = events([(10, 1, 1, 1)])
    got = [error(ue.repr.count_image, ev, geometry=(W + 1, H)), error(ue.repr.hats, ev, geometry=(W + 1, H)),
           error(ue.repr.voxel_grid, ev, geometry=(W, H + 1)), error(ue.repr.time_surface, ev, geometry=(W, H + 1))]
    assert all(type(e) is ValueError and "differs" in str(e) for e in got), f"OPS_GEOMETRY_CONFLICTS_MUST_RAISE: {got}"


OPS = [
    ("crop", dict(x=0, y=0, width=4, height=4)), ("flip_x", {}), ("flip_y", {}), ("transpose", {}), ("time_window", dict(t0=0)),
    ("time_shift", dict(dt=1)), ("downsample_xy", dict(factor=2)), ("polarity_select", dict(polarity=1)), ("merge_polarity", {}),
    ("hot_pixel_remove", dict(max_count=3)), ("denoise_neighbour", {}), ("refractory", dict(period_us=1)), ("random_drop", dict(p=0.5)),
    ("sort_by_time", {}), ("count_image", {}), ("voxel_grid", {}), ("time_surface", {}), ("event_frame_bins", {}), ("hats", {}),
]


@pytest.mark.parametrize("bad,match", [((5, 1, 1, 2), "polarity"), ((5, -1, 1, 1), "outside"), ((5, 1, -1, 1), "outside"), ((5, W, 1, 1), "outside"), ((5, 1, H, 1), "outside")])
@pytest.mark.parametrize("name,params", OPS)
def test_ops_tensor_events_are_validated(name, params, bad, match):
    tch = torch()
    fn = getattr(ue.ops, name, None) or getattr(ue.repr, name)
    e = error(fn, tch.tensor([[1, 1, 1, 0], list(bad)], dtype=tch.int64), geometry=(W, H), **params)
    assert type(e) is ValueError and match in str(e) and "event 1" in str(e), f"OPS_TENSOR_EVENTS_MUST_BE_VALIDATED: {e!r}"


def test_ops_torch_paths_extract_nothing_to_the_host(monkeypatch):
    tch = torch()
    from event_vision_sdk import _ops_torch
    ev = events([(10 * i, i % W, i % H, i % 2) for i in range(200)])
    tt = ue.ops.to_torch(ev)
    mask = tch.zeros((H, W), dtype=tch.bool)
    mask[2, 3] = True
    calls = []

    def spy(name):
        original = getattr(tch.Tensor, name)

        def wrapped(self, *args, **kwargs):
            calls.append(name)
            return original(self, *args, **kwargs)
        monkeypatch.setattr(tch.Tensor, name, wrapped)

    for name in ("__float__", "__int__", "__bool__", "__index__", "item", "tolist", "numpy", "cpu", "__array__"):
        spy(name)
    _ops_torch.voxel_grid(tt, geometry=(W, H), bins=3, normalize="max_abs", window=(0, 2000))
    _ops_torch.voxel_grid(tt, geometry=(W, H), bins=3, normalize="mean_std", window=(0, 2000))
    _ops_torch.time_surface(tt, geometry=(W, H))
    _ops_torch.denoise_neighbour(tt, geometry=(W, H), mask=mask, window=4000)
    assert calls in ([], ["__bool__"]), f"OPS_TORCH_MUST_STAY_ON_DEVICE: {calls}"


def test_ops_chain_checks_declared_keywords():
    e = error(ue.ops.chain, [(ue.repr.time_surface, dict(tau=5000.0))])
    assert type(e) is TypeError and "tau" in str(e), "OPS_CHAIN_MUST_CHECK_KEYWORDS"


def test_ops_chain_and_torch_options_match_native():
    torch()
    ev = events([(10 * i, i % W, i % H, i % 2) for i in range(200)])
    a, b = both(ue.repr.time_surface, ev, tau_us=500.0, t_ref="last")
    c, d = both(ue.repr.voxel_grid, ev, bins=3, normalize="none")
    assert same(a, b) and same(c, d), "OPS_TORCH_OPTIONS_MUST_MATCH_NATIVE"


def test_ops_allocation_failures_raise_memory_error(monkeypatch):
    tch = torch()
    ev = ue.ops.to_torch(events([(10, 1, 1, 1), (20, 2, 2, 0)]))

    def fail(*args, **kwargs):
        raise RuntimeError("DefaultCPUAllocator: not enough memory: you tried to allocate 1 bytes.")
    monkeypatch.setattr(tch, "zeros", fail)
    e = error(ue.ops.hot_pixel_remove, ev, geometry=(W, H), max_count=1)
    assert type(e) is MemoryError, f"OPS_TORCH_ALLOCATION_MUST_RAISE_MEMORY_ERROR: {e!r}"
