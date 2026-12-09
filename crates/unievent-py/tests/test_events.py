"""Events: construction, validation, views, layouts and the zero-copy rules."""
import sys
import gc

import numpy as np
import pytest

import event_vision_sdk as ue
from conftest import synth_arrays, synth_events


def test_dtype_is_openeb_eventcd():
    dt = ue.EVENT_DTYPE
    assert dt.itemsize == 16
    assert dt.names == ("x", "y", "p", "t")
    assert [dt.fields[n][1] for n in dt.names] == [0, 2, 4, 8]
    assert [dt.fields[n][0] for n in dt.names] == [np.dtype("<u2"), np.dtype("<u2"), np.dtype("<i2"), np.dtype("<i8")]


def test_from_arrays_round_trip():
    x, y, p, t = synth_arrays(1000)
    ev = ue.Events.from_arrays(x, y, p, t, (320, 320))
    assert len(ev) == 1000 and ev.geometry == (320, 320)
    np.testing.assert_array_equal(ev.x, x)
    np.testing.assert_array_equal(ev.y, y)
    np.testing.assert_array_equal(ev.p, p)
    np.testing.assert_array_equal(ev.t, t)
    assert ev.t0 == t[0] and ev.t1 == t[-1]
    rec = ev.records
    assert rec.dtype == ue.EVENT_DTYPE
    np.testing.assert_array_equal(rec["x"], x)
    np.testing.assert_array_equal(rec["t"], t)


def test_default_geometry_is_the_smallest_that_holds_the_events():
    ev = ue.Events.from_arrays([3, 9], [4, 1], [0, 1], [10, 20])
    assert ev.geometry == (10, 5)


@pytest.mark.parametrize(
    "x,y,p,t,geom",
    [
        ([65541], [0], [0], [0], (320, 320)),  # would wrap to 5 if narrowed without a check
        ([320], [0], [0], [0], (320, 320)),
        ([0], [320], [0], [0], (320, 320)),
        ([-1], [0], [0], [0], (320, 320)),
        ([0], [0], [2], [0], (320, 320)),
        ([0], [0], [-1], [0], (320, 320)),
    ],
)
def test_from_arrays_refuses_out_of_range(x, y, p, t, geom):
    with pytest.raises(ValueError):
        ue.Events.from_arrays(x, y, p, t, geom)


def test_from_arrays_length_mismatch_and_dtype():
    with pytest.raises(ValueError, match="differ in length"):
        ue.Events.from_arrays([1, 2], [1], [0, 1], [0, 1], (10, 10))
    with pytest.raises(TypeError):
        ue.Events.from_arrays([1.5], [1], [0], [0], (10, 10))


def test_from_records_structured_and_foreign_dtypes():
    x, y, p, t = synth_arrays(500)
    rec = np.zeros(500, ue.EVENT_DTYPE)
    rec["x"], rec["y"], rec["p"], rec["t"] = x, y, p, t
    ev = ue.Events.from_records(rec, (320, 320))
    np.testing.assert_array_equal(ev.records, rec)
    # a different structured dtype (wider fields, different order) is converted
    other = np.zeros(500, [("t", "<u8"), ("p", "u1"), ("y", "<i4"), ("x", "<i4")])
    other["x"], other["y"], other["p"], other["t"] = x, y, p, t
    ev2 = ue.Events.from_records(other, (320, 320))
    np.testing.assert_array_equal(ev2.records, rec)
    bad = rec.copy()
    bad["p"][3] = 5
    with pytest.raises(ValueError):
        ue.Events.from_records(bad, (320, 320))
    bad = rec.copy()
    bad["x"][3] = 400
    with pytest.raises(ValueError, match="outside"):
        ue.Events.from_records(bad, (320, 320))


def test_views_are_read_only():
    ev = synth_events(100)
    for a in (ev.x, ev.y, ev.p, ev.t, ev.records):
        assert not a.flags.writeable
        with pytest.raises(ValueError):
            a[0] = a[0]


def test_layout_conversion_keeps_the_events():
    ev = synth_events(2000)
    aos = ev.as_aos()
    soa = ev.as_soa()
    assert aos.layout == "aos" and soa.layout == "soa"
    np.testing.assert_array_equal(aos.records, soa.records)
    for c in "xypt":
        np.testing.assert_array_equal(aos[c], soa[c])
    assert aos.as_soa().layout == "soa"


def test_array_protocol_and_indexing():
    ev = synth_events(300)
    a = np.asarray(ev)
    assert a.dtype == ue.EVENT_DTYPE and len(a) == 300
    assert np.array(ev, copy=True).flags.writeable
    np.testing.assert_array_equal(np.asarray(ev, dtype=ue.EVENT_DTYPE), a)
    assert ev[5] == a[5] and ev[-1] == a[-1]
    sub = ev[10:20]
    assert isinstance(sub, ue.Events) and len(sub) == 10
    np.testing.assert_array_equal(sub.records, a[10:20])
    np.testing.assert_array_equal(ev["t"], a["t"])
    with pytest.raises(IndexError):
        ev[300]
    with pytest.raises(ValueError):
        ev[::2]
    with pytest.raises(ValueError, match="columns are"):
        ev["q"]
    with pytest.raises(TypeError):
        ev[1.5]


@pytest.mark.skipif(sys.platform != "linux", reason="zero-copy sealed storage is memfd and mprotect on Linux only; other systems get a read-only copy by design")
def test_window_is_half_open_and_a_view():
    ev = synth_events(5000, span=100_000)
    t = ev.t
    w = ev.window(20_000, 30_000)
    mask = (t >= 20_000) & (t < 30_000)
    np.testing.assert_array_equal(w.t, t[mask])
    assert len(ev.window(30_000, 20_000)) == 0
    assert len(ev.window(10**9, 10**10)) == 0
    assert np.shares_memory(w.t, ev.t)


def test_window_when_times_step_back():
    x = np.arange(8)
    t = np.array([5, 3, 9, 1, 7, 2, 8, 6])
    ev = ue.Events.from_arrays(x, x, np.zeros(8, int), t, (8, 8))
    assert ev.window(3, 8).t.tolist() == [5, 3, 7, 6]
    assert ev.window(7, 9).t.tolist() == [7, 8]
    assert ev.window(1, 10).t.tolist() == t.tolist()
    np.testing.assert_array_equal(ev.window(3, 8).x, x[(t >= 3) & (t < 8)])


@pytest.mark.parametrize("t, t0, t1, want", [([10, 30, 20], 15, 25, [20]), ([10, 20, 5, 30], 10, 25, [10, 20])])
@pytest.mark.parametrize("layout", ["soa", "aos"])
def test_window_keeps_exactly_the_events_inside_when_times_step_back(t, t0, t1, want, layout):
    n = len(t)
    ev = ue.Events.from_arrays(np.arange(n), np.arange(n), np.zeros(n, int), np.array(t), (8, 8))
    ev = ev if layout == "soa" else ev.as_aos()
    assert ev.window(t0, t1).t.tolist() == want, "WINDOW_MUST_KEEP_EXACTLY_THE_EVENTS_INSIDE"


def test_copy_is_independent_and_owns_memory():
    ev = synth_events(100)
    c = ev.copy()
    assert not np.shares_memory(c.t, ev.t)
    np.testing.assert_array_equal(c.records, ev.records)
    assert c.layout == ev.layout


def test_empty_events():
    ev = ue.Events.from_arrays([], [], [], [], (4, 4))
    assert len(ev) == 0 and ev.t0 is None and ev.t1 is None
    assert ev.records.shape == (0,)
    assert len(ev.window(0, 10)) == 0
    assert "n=0" in repr(ev)


def test_views_keep_their_buffer_alive():
    # the array outlives the Events object and every temporary: the buffer must not be recycled under it
    ev = synth_events(10_000)
    t_copy = ev.t.copy()
    view = ev.t
    del ev
    gc.collect()
    junk = [synth_events(10_000, seed=s) for s in range(20)]  # churn the buffer pool
    del junk
    gc.collect()
    np.testing.assert_array_equal(view, t_copy)


def test_columns_dict_and_column_names():
    ev = synth_events(50)
    cols = ev.columns()
    assert set(cols) == {"x", "y", "p", "t"}
    assert cols["x"].dtype == np.uint16 and cols["p"].dtype == np.uint8 and cols["t"].dtype == np.int64
