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


def error(fn, *args, **params):
    try:
        fn(*args, **params)
    except Exception as e:
        return e
    return None


@pytest.mark.parametrize("polarity", ["split", "merged"])
def test_ops_native_time_surface_sees_a_minimum_timestamp(polarity):
    ev = events([(I64_MIN, 3, 2, 1)])
    surface = ue.repr.time_surface(ev, polarity=polarity)
    via_represent = ue.represent(ev, "time_surface", polarity=polarity)
    assert surface.max() == 1.0 and np.array_equal(surface, via_represent), "OPS_TIME_SURFACE_MINIMUM_MUST_BE_SEEN"


@pytest.mark.parametrize("polarity", ["split", "merged"])
def test_ops_torch_time_surface_sees_a_minimum_timestamp(polarity):
    torch()
    ev = events([(I64_MIN, 3, 2, 1), (I64_MIN, 5, 1, 0)])
    native = ue.repr.time_surface(ev, polarity=polarity)
    out = ue.repr.time_surface(ue.ops.to_torch(ev), geometry=(W, H), polarity=polarity).numpy()
    assert native.max() == 1.0 and np.array_equal(native, out), "OPS_TORCH_TIME_SURFACE_MINIMUM_MUST_BE_SEEN"


def brute_last(rp, ridx, q, ci):
    found, index = [], []
    for qq, cc in zip(q, ci):
        hits = [j for p, j in zip(rp, ridx) if p == qq and j < cc]
        found.append(bool(hits))
        index.append(max(hits) if hits else -1)
    return found, index


@pytest.mark.parametrize("w,h,n", [(65535, 65535, 1 << 31), (640, 480, 1 << 20)])
def test_ops_denoise_lookup_holds_at_the_key_range(w, h, n):
    tch = torch()
    from event_vision_sdk import _ops_torch
    pw = w + 2
    corner = h * pw + w
    rp = [1, corner - pw - 1, corner - 1, corner, corner, corner]
    ridx = [0, n - 12, n - 9, n - 7, n - 3, n - 2]
    q = [corner, corner, corner, corner + 1, corner - pw - 1, corner + pw + 1, 1, corner - 1]
    ci = [n - 1, n - 3, n - 7, n - 1, n - 1, n - 1, 1, n - 1]
    want = brute_last(rp, ridx, q, ci)
    i64 = dict(dtype=tch.int64)
    lookup = _ops_torch._pixel_lookup(tch.tensor(rp, **i64), tch.tensor(ridx, **i64), n, h, pw)
    found, index = lookup(tch.tensor(q, **i64), tch.tensor(ci, **i64))
    got = (found.tolist(), tch.where(found, index, -1).tolist())
    assert got == want, f"OPS_TORCH_DENOISE_KEYS_MUST_NOT_OVERFLOW: {got} != {want}"


def test_ops_huge_max_count_keeps_every_event():
    tch = torch()
    ev = events([(10, 1, 1, 1), (20, 1, 1, 0), (30, 2, 2, 1)])
    for max_count in (3, 1 << 63, (1 << 64) - 1):
        native = ue.ops.hot_pixel_remove(ev, max_count=max_count)
        out = ue.ops.hot_pixel_remove(ue.ops.to_torch(ev), geometry=(W, H), max_count=max_count)
        assert len(native) == 3 and tch.equal(out, ue.ops.to_torch(ev)), f"OPS_HUGE_MAX_COUNT_MUST_KEEP_EVERY_EVENT {max_count}"


GEOMETRIES = [((2.5, 1), ValueError), ((W, "6"), TypeError), (("8", "6"), TypeError), ((True, 6), TypeError), ((W,), TypeError),
              ((W, H, 2), TypeError), (W, TypeError), ((1 << 16, H), ValueError), ((-1, H), ValueError)]


@pytest.mark.parametrize("geometry,kind", GEOMETRIES)
def test_ops_geometry_is_validated_centrally(geometry, kind):
    tch = torch()
    tt = tch.tensor([[1, 1, 1, 0]], dtype=tch.int64)
    calls = [lambda: ue.ops.crop(tt, x=0, y=0, width=1, height=1, geometry=geometry), lambda: ue.ops.flip_x(tt, geometry=geometry),
             lambda: ue.repr.count_image(tt, geometry=geometry), lambda: ue.repr.time_surface(tt, geometry=geometry),
             lambda: ue.repr.voxel_grid(tt, geometry=geometry), lambda: ue.repr.hats(tt, geometry=geometry)]
    got = [error(c) for c in calls]
    assert all(type(e) is kind and "geometry" in str(e) for e in got), f"OPS_GEOMETRY_MUST_BE_VALIDATED: {got}"


def test_ops_representation_factories_and_native_entry_points_validate_geometry():
    torch()
    ev = events([(10, 1, 1, 1)])
    other = (W + 1, H)
    got = [error(ue.repr.voxel(bins=3, geometry=other), ev), error(ue.repr.event_count(geometry=other), ev),
           error(ue.repr.time_surface(geometry=other), ev), error(ue.represent, ev, "voxel", geometry=other),
           error(ue.represent, ev, "event_count", geometry=other), error(ue.represent, ev, "time_surface", geometry=other)]
    assert all(type(e) is ValueError and "differs" in str(e) for e in got), f"OPS_FACTORY_GEOMETRY_MUST_BE_VALIDATED: {got}"
    bad = [error(ue.repr.voxel, bins=0), error(ue.repr.voxel, bins="3"), error(ue.repr.event_count, polarity="both"),
           error(ue.repr.time_surface, tau_us="5")]
    assert [type(e) for e in bad] == [ValueError, TypeError, ValueError, TypeError], f"OPS_FACTORY_PARAMETERS_MUST_BE_VALIDATED: {bad}"


SYNCS = {"_local_scalar_dense", "bincount", "nonzero", "masked_select", "unique_consecutive", "_unique2", "unique_dim", "repeat_interleave"}
HOST = ("tolist", "numpy", "cpu", "__array__")
STUDIO = dict(period=1000, history=3, k=50_000, dt_min=50, dt_max=500)
READS = [
    ("crop", dict(x=0, y=0, width=4, height=4), 1), ("flip_x", {}, 0), ("flip_y", {}, 0), ("transpose", {}, 0), ("time_window", dict(t0=0, t1=900), 1),
    ("time_shift", dict(dt=1), 1), ("downsample_xy", dict(factor=2), 0), ("polarity_select", dict(polarity=1), 1), ("merge_polarity", {}, 0),
    ("hot_pixel_remove", dict(max_count=3), 1), ("hot_pixel_remove", dict(max_count=500), 0), ("refractory", dict(period_us=1), 1),
    ("random_drop", dict(p=0.5), 1), ("sort_by_time", {}, 0), ("denoise_neighbour", dict(window=4000), 3),
    ("denoise_neighbour", dict(window=STUDIO), 3 + 5), ("count_image", {}, 1), ("time_surface", {}, 2),
    ("voxel_grid", dict(window=(0, 2000)), 6), ("voxel_grid", {}, 11), ("voxel_grid", dict(interp="nearest", window=(0, 2000)), 4),
    ("event_frame_bins", dict(window=(0, 2000)), 4), ("event_frame_bins", {}, 9), ("hats", dict(cell=4, radius=1, delta_t_us=30), 2 + 5 * 2),
]
CUDA_UPLOADS = {15: 2, 20: 1, 21: 1, 22: 1}


def host_reads(tch, monkeypatch, run):
    from torch.utils._python_dispatch import TorchDispatchMode
    reads = []

    class Spy(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            name = func.overloadpacket.__name__
            masks = name in ("index", "index_put", "index_put_") and any(i is not None and i.dtype == tch.bool for i in args[1])
            if name in SYNCS or masks:
                reads.append(name)
            return func(*args, **(kwargs or {}))
    def spy(name):
        original = getattr(tch.Tensor, name)

        def wrapped(self, *args, **kwargs):
            reads.append(name)
            return original(self, *args, **kwargs)
        monkeypatch.setattr(tch.Tensor, name, wrapped)
    for name in HOST:
        spy(name)
    with Spy():
        run()
    monkeypatch.undo()
    return reads


def device_syncs(tch, run):
    from torch.profiler import ProfilerActivity, profile
    def count(fn):
        tch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            fn()
        return sum(e.count for e in prof.key_averages() if e.key in ("cudaStreamSynchronize", "cudaDeviceSynchronize", "cudaEventSynchronize"))
    return count(run) - count(lambda: None)


DEVICES = ["cpu", "cuda"]


def on(device):
    tch = torch()
    if device == "cuda" and not tch.cuda.is_available():
        pytest.skip("no CUDA device")
    return tch


@pytest.mark.parametrize("case", range(len(READS)), ids=[f"{n}-{i}" for i, (n, _, _) in enumerate(READS)])
@pytest.mark.parametrize("dev", DEVICES)
def test_ops_torch_host_reads_match_the_inventory(dev, case, monkeypatch):
    name, params, want = READS[case]
    tch = on(dev)
    from event_vision_sdk import _ops_torch
    ev = events([(10 * i, i % W, (i // W) % H, i % 2) for i in range(200)])
    tt = ue.ops.to_torch(ev, device=dev)
    run = lambda: getattr(_ops_torch, name)(tt, geometry=(W, H), **params)
    reads = host_reads(tch, monkeypatch, run)
    assert len(reads) == want, f"OPS_TORCH_HOST_READS_MUST_MATCH_THE_INVENTORY {name}: {reads}"
    if dev == "cuda":
        got = device_syncs(tch, run)
        assert got == want + CUDA_UPLOADS.get(case, 0), f"OPS_CUDA_SYNCS_MUST_MATCH_THE_INVENTORY {name}: {got}"
    checked = host_reads(tch, monkeypatch, lambda: _ops_torch.check(tt, (W, H)))
    assert len(checked) == 1, f"OPS_TORCH_VALIDATION_READS_ONE_FLAG: {checked}"


COUNTED = [
    ("ops", "hot_pixel_remove", dict(max_count=5)), ("ops", "transpose", {}), ("repr", "count_image", {}),
    ("repr", "count_image", dict(polarity="signed")), ("repr", "count_image", dict(polarity="merged")),
    ("repr", "hats", dict(cell=3, radius=1, delta_t_us=50, tau_us=40.0)),
]


@pytest.mark.parametrize("n", [0, 1, 300])
@pytest.mark.parametrize("family,name,params", COUNTED, ids=[f"{n}-{i}" for i, (_, n, _) in enumerate(COUNTED)])
@pytest.mark.parametrize("dev", DEVICES)
def test_ops_torch_counts_and_transpose_equal_native_on_each_device(dev, family, name, params, n):
    tch = on(dev)
    ev = events([(10 * i, (i // 4) % W, (i // (4 * W)) % H, int(i % 4 == 0)) for i in range(n)])
    native = getattr(getattr(ue, family), name)(ev, **params)
    out = getattr(getattr(ue, family), name)(ue.ops.to_torch(ev, device=dev), geometry=(W, H), **params)
    assert out.device.type == dev, f"OPS_TORCH_OUTPUT_MUST_STAY_ON_ITS_DEVICE {name}: {out.device}"
    if family == "ops":
        want = ue.ops.to_torch(native, device=dev)
        assert (out.dtype, out.shape) == (want.dtype, want.shape), f"OPS_TORCH_COUNTED_OPS_MUST_KEEP_DTYPE_AND_SHAPE {name}: {out.dtype} {out.shape}"
        assert out.cpu().numpy().tobytes() == want.cpu().numpy().tobytes(), f"OPS_TORCH_COUNTED_OPS_MUST_EQUAL_NATIVE {name} n={n}"
        return
    got = out.cpu().numpy()
    assert got.dtype == native.dtype and got.shape == native.shape, f"OPS_TORCH_COUNTS_MUST_MATCH_NATIVE_LAYOUT {name}: {got.dtype} {got.shape}"
    if params.get("polarity") == "signed" and n > 1:
        assert native.min() < 0, "OPS_SIGNED_COUNT_CASE_MUST_HOLD_NEGATIVE_CELLS"
    if name == "hats" and dev == "cuda":
        assert np.all(np.abs(got - native) <= 1e-5 * np.maximum(1.0, np.abs(native))), f"OPS_TORCH_CUDA_HATS_WITHIN_TOLERANCE n={n}"
    else:
        assert got.tobytes() == native.tobytes(), f"OPS_TORCH_COUNTS_MUST_EQUAL_NATIVE_BYTES {name} n={n}"


def test_ops_native_factories_and_entry_points_are_validated():
    ev = events([(10, 1, 1, 1), (20, 2, 2, 0)])
    other = (W + 1, H)
    got = [error(ue.repr.voxel, bins="3"), error(ue.repr.voxel(bins=3, geometry=other), ev), error(ue.represent, ev, "voxel", geometry=other),
           error(ue.represent, ev, "time_surface", geometry=other)]
    assert [type(e) for e in got] == [TypeError, ValueError, ValueError, ValueError], f"OPS_NATIVE_FACTORIES_MUST_BE_VALIDATED: {got}"


def test_ops_native_types_and_geometry_are_validated(monkeypatch):
    from event_vision_sdk import ops
    ev = events([(10, 1, 1, 1), (20, 2, 2, 0)])
    ran = []
    monkeypatch.setattr(ops._n, "_op", lambda *a, **k: ran.append("native"))
    got = [error(ue.ops.random_drop, ev, p="0.5"), error(ue.ops.time_shift, ev, dt="5"), error(ue.ops.flip_x, ev, geometry=("8", "6")),
           error(ue.ops.flip_x, ev, geometry=(8.0, H))]
    assert [type(e) for e in got] == [TypeError, TypeError, TypeError, ValueError] and not ran, f"OPS_NATIVE_TYPES_AND_GEOMETRY_MUST_BE_VALIDATED: {got} {ran}"


def test_ops_python_geometry_conflicts_raise_before_native(monkeypatch):
    from event_vision_sdk import ops, repr as rp
    ev = events([(10, 1, 1, 1)])
    ran = []
    monkeypatch.setattr(ops._n, "_op", lambda *a, **k: ran.append("op"))
    monkeypatch.setattr(rp, "_represent", lambda *a, **k: ran.append("represent"))
    monkeypatch.setattr(rp, "_hats", lambda *a, **k: ran.append("hats"))
    got = [error(ue.ops.flip_x, ev, geometry=(W + 1, H)), error(ue.repr.count_image, ev, geometry=(W, H + 1)), error(ue.repr.hats, ev, geometry=(W + 1, H))]
    assert all(type(e) is ValueError and "differs" in str(e) for e in got) and not ran, f"OPS_GEOMETRY_CONFLICTS_MUST_RAISE: {got} {ran}"


@pytest.mark.parametrize("tensor", [False, True])
def test_ops_non_numeric_parameters_raise_type_error_before_any_work(tensor, monkeypatch):
    tch = torch()
    from event_vision_sdk import _ops_torch, ops
    ev = events([(10, 1, 1, 1), (20, 2, 2, 0)])
    src = ue.ops.to_torch(ev) if tensor else ev
    ran = []
    monkeypatch.setattr(ops._n, "_op", lambda *a, **k: ran.append("native"))
    monkeypatch.setattr(_ops_torch, "random_drop", lambda *a, **k: ran.append("torch"))
    monkeypatch.setattr(_ops_torch, "check", lambda *a, **k: ran.append("scan"))
    kw = dict(geometry=(W, H)) if tensor else {}
    got = [error(ue.ops.random_drop, src, p="0.5", **kw), error(ue.ops.random_drop, src, p=0.5, seed="1", **kw),
           error(ue.ops.time_shift, src, dt="5", **kw), error(ue.ops.downsample_xy, src, factor=None, **kw)]
    assert all(type(e) is TypeError for e in got) and not ran, f"OPS_NON_NUMERIC_PARAMETERS_MUST_RAISE_TYPE_ERROR: {got} {ran}"
