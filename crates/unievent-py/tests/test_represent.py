"""Representations, judged against independent numpy code."""
import numpy as np
import pytest

import event_vision_sdk as ue
from conftest import synth_arrays, synth_events

W = H = 64


@pytest.fixture(scope="module")
def ev():
    x, y, p, t = synth_arrays(20_000, w=W, h=H, span=500_000, seed=21)
    return ue.Events.from_arrays(x, y, p, t, (W, H)), (x, y, p, t)


def test_event_count_split(ev):
    e, (x, y, p, t) = ev
    img = ue.represent(e, "event_count")
    assert img.dtype == np.float32 and img.shape == (2, H, W) and img.flags.c_contiguous and img.flags.writeable
    ref = np.zeros((2, H, W), np.float32)
    np.add.at(ref, (p, y, x), 1)
    np.testing.assert_array_equal(img, ref)
    assert img.sum() == len(x)


def test_event_count_signed_and_merged(ev):
    e, (x, y, p, t) = ev
    s = ue.represent(e, "event_count", polarity="signed")
    m = ue.represent(e, "event_count", polarity="merged")
    ref_s = np.zeros((H, W), np.float32)
    np.add.at(ref_s, (y, x), np.where(p == 1, 1, -1))
    ref_m = np.zeros((H, W), np.float32)
    np.add.at(ref_m, (y, x), 1)
    np.testing.assert_array_equal(s, ref_s)
    np.testing.assert_array_equal(m, ref_m)
    assert ue.represent(e, "frame", polarity="merged").shape == (H, W)  # "frame" is an alias


def test_window_is_half_open_and_reported(ev):
    e, (x, y, p, t) = ev
    img, rep = ue.represent(e, "event_count", window=(100_000, 200_000), report=True)
    sel = (t >= 100_000) & (t < 200_000)
    assert img.sum() == sel.sum()
    assert rep == {"used": int(sel.sum()), "out_of_geometry": 0, "outside_window": int((~sel).sum())}


def test_accepts_every_event_container(ev):
    e, (x, y, p, t) = ev
    ref = ue.represent(e, "event_count")
    np.testing.assert_array_equal(ue.represent(e.records, "event_count"), ref)
    np.testing.assert_array_equal(ue.represent((x, y, p, t), "event_count", geometry=(W, H)), ref)
    np.testing.assert_array_equal(ue.represent({"x": x, "y": y, "p": p, "t": t}, "event_count", geometry=(W, H)), ref)
    np.testing.assert_array_equal(ue.represent(e.as_soa(), "event_count"), ref)
    with pytest.raises(ValueError, match="geometry"):
        ue.represent((x, y, p, t), "event_count")
    with pytest.raises(TypeError):
        ue.represent([1, 2, 3], "event_count")


def test_time_surface_matches_the_formula(ev):
    e, (x, y, p, t) = ev
    tau = 30_000.0
    ts = ue.represent(e, "time_surface", tau_us=tau)
    assert ts.shape == (2, H, W) and ts.dtype == np.float32
    last = np.full((2, H, W), -1, np.int64)
    for xi, yi, pi, ti in zip(x, y, p, t):
        last[pi, yi, xi] = max(last[pi, yi, xi], ti)
    ref = np.where(last >= 0, np.exp(-(t.max() - last) / tau), 0).astype(np.float32)
    np.testing.assert_allclose(ts, ref, rtol=1e-5, atol=1e-7)
    lin = ue.represent(e, "time_surface", tau_us=tau, decay="linear")
    ref_l = np.where(last >= 0, np.maximum(1 - (t.max() - last) / tau, 0), 0).astype(np.float32)
    np.testing.assert_allclose(lin, ref_l, rtol=1e-5, atol=1e-6)


def test_time_surface_t_ref_excludes_later_events(ev):
    e, (x, y, p, t) = ev
    img, rep = ue.represent(e, "time_surface", t_ref=250_000, report=True)
    assert rep["outside_window"] == int((t > 250_000).sum())
    with pytest.raises(ValueError):
        ue.represent(e, "time_surface", t_ref="never")
    with pytest.raises(ValueError):
        ue.represent(e, "time_surface", polarity="signed")


def test_voxel_nearest_matches_the_binning_rule(ev):
    e, (x, y, p, t) = ev
    bins = 6
    v = ue.represent(e, "voxel", bins=bins, interp="nearest", polarity="split")
    assert v.shape == (2, bins, H, W)
    t0, t1 = t.min(), t.max()
    span = max(t1 - t0, 1)
    b = np.clip(((t - t0) * bins) // span, 0, bins - 1)
    ref = np.zeros((2, bins, H, W), np.float32)
    np.add.at(ref, (p, b, y, x), 1)
    np.testing.assert_array_equal(v, ref)


def test_voxel_bilinear_conserves_mass_and_shape(ev):
    e, (x, y, p, t) = ev
    v = ue.represent(e, "voxel", bins=5, interp="bilinear", polarity="merged")
    assert v.shape == (5, H, W)
    assert abs(float(v.sum()) - len(x)) < 1e-2 * len(x) ** 0.5 + 1  # linear weights add to one per event
    v1 = ue.represent(e, "voxel")  # the defaults: 5 bilinear bins, signed
    assert v1.shape == (5, H, W)


def test_voxel_normalize_and_sparse(ev):
    e, _ = ev
    d = ue.represent(e, "voxel", bins=4, interp="nearest", polarity="split")
    sp = ue.represent(e, "voxel", bins=4, interp="nearest", polarity="split", sparse=True)
    assert isinstance(sp, ue.SparseTensor) and sp.shape == [2, 4, H, W]
    assert sp.nnz == int((d != 0).sum())
    np.testing.assert_array_equal(sp.to_dense(), d)
    flat = d.reshape(-1)
    np.testing.assert_array_equal(flat[sp.indices], sp.values)
    n = ue.represent(e, "voxel", bins=4, normalize="max_abs")
    assert abs(float(np.abs(n).max()) - 1.0) < 1e-6
    ms = ue.represent(e, "voxel", bins=4, normalize="mean_std")
    nz = ms[ms != 0]
    assert abs(float(nz.mean())) < 1e-3


def test_unknown_keywords_raise_instead_of_being_ignored(ev):
    e, _ = ev
    with pytest.raises(TypeError, match="unexpected keyword"):
        ue.represent(e, "event_count", bins=4)
    with pytest.raises(TypeError, match="tau_us"):
        ue.represent(e, "voxel", tau_us=10.0)
    with pytest.raises(TypeError, match="unexpected keyword"):
        ue.represent(e, "time_surface", interp="nearest")
    with pytest.raises(ValueError, match="kind"):
        ue.represent(e, "nonsense")
    with pytest.raises(ValueError, match="preset"):
        ue.represent(e, "voxel", preset="v9")
    with pytest.raises(ValueError):
        ue.represent(e, "voxel", polarity="both")
    with pytest.raises(ValueError):
        ue.represent(e, "voxel", bins=0)


def test_preset_v0_is_event_vision_sdk_0_1(ev):
    e, (x, y, p, t) = ev
    # 0.1: event count signed; voxel 16 nearest split bins; time surface 30 ms exponential
    assert ue.represent(e, "event_count", preset="v0").shape == (H, W)
    assert ue.represent(e, "voxel", preset="v0").shape == (2, 16, H, W)
    assert ue.represent(e, "time_surface", preset="v0").shape == (2, H, W)


def test_ledger_receives_the_representation_counts(ev):
    e, (x, y, p, t) = ev
    L = ue.Ledger()
    ue.represent(e, "event_count", window=(0, 100_000), ledger=L)
    assert not L.is_clean or L.records == []  # window drops are recorded at stage Represent when there are some
    rec = [r for r in L.records if r.stage == "Represent"]
    assert rec and rec[0].events.lo == int((t >= 100_000).sum())


def test_events_outside_the_sensor_cannot_reach_a_representation():
    # the Python entry points check geometry, so the report's out_of_geometry stays 0 here
    e = ue.Events.from_arrays([1, 5], [1, 5], [0, 1], [10, 20], (8, 8))
    assert ue.represent(e, "event_count", report=True)[1]["out_of_geometry"] == 0
    with pytest.raises(ValueError):
        ue.represent(e.records, "event_count", geometry=(4, 4))


def test_histogram_is_the_count_image(ev):
    e, _ = ev
    np.testing.assert_array_equal(ue.represent(e, "histogram"), ue.represent(e, "count_image"))
    np.testing.assert_array_equal(ue.represent(e, "histogram", polarity="signed"), ue.represent(e, "count_image", polarity="signed"))
    assert ue.repr.kind("histogram") == "count_image"
    assert ue.repr.KINDS["histogram"] == "count_image"


def test_unknown_kind_lists_every_kind_and_alias(ev):
    e, _ = ev
    with pytest.raises(ValueError) as err:
        ue.represent(e, "nonsense")
    text = str(err.value)
    for name in ue.repr.KINDS:
        assert f"'{name}'" in text, name
    assert "'nonsense'" in text
