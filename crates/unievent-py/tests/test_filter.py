"""Filters, judged against a brute-force reference written in the test."""
import numpy as np
import pytest

import event_vision_sdk as ue
from conftest import synth_arrays

W = H = 48


def make(n=30_000, span=300_000, seed=2):
    x, y, p, t = synth_arrays(n, w=W, h=H, span=span, seed=seed, bursty=False)
    return ue.Events.from_arrays(x, y, p, t, (W, H)), (x, y, p, t)


def ref_filter(x, y, t, roi=None, mask=None, baf=None):
    """The rule in the filter-k documentation: ROI, then mask, then a neighbour fired within dt before the event."""
    rx, ry, rw, rh = roi or (0, 0, W, H)
    last = {}
    keep = []
    for xi, yi, ti in zip(x.tolist(), y.tolist(), t.tolist()):
        if not (rx <= xi < rx + rw and ry <= yi < ry + rh):
            keep.append(False)
            continue
        if mask is not None and mask[yi - ry, xi - rx]:
            keep.append(False)
            continue
        if baf is None:
            keep.append(True)
            continue
        nb = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        if baf.get("neighbourhood", "block") == "block":
            nb += [(-1, -1), (1, -1), (-1, 1), (1, 1)]
        n = sum(1 for dx, dy in nb if (xi + dx, yi + dy) in last and ti - last[(xi + dx, yi + dy)] <= baf["window"])
        last[(xi, yi)] = ti
        keep.append(n >= baf.get("min_support", 1))
    return np.array(keep, bool)


def test_no_filter_keeps_everything():
    e, (x, y, p, t) = make(2000)
    f = ue.Filter(W, H)
    assert f.run(e.records).all()
    assert f.counts["kept"] == 2000 and f.counts["closes"]


def test_roi_matches_reference():
    e, (x, y, p, t) = make()
    roi = (10, 5, 20, 30)
    f = ue.Filter(W, H, roi=roi)
    keep = f.run(e.records)
    np.testing.assert_array_equal(keep, ref_filter(x, y, t, roi=roi))
    c = f.counts
    assert c["kept"] == keep.sum() and c["outside_roi"] == (~keep).sum() and c["closes"]
    kept = f.apply(e.records)  # state carries on: the second pass is a different stream
    assert kept.dtype == ue.EVENT_DTYPE


def test_apply_returns_exactly_the_kept_events():
    e, (x, y, p, t) = make(5000)
    roi = (0, 0, 24, 24)
    kept = ue.Filter(W, H, roi=roi).apply(e.records)
    sel = ref_filter(x, y, t, roi=roi)
    np.testing.assert_array_equal(kept, e.records[sel])


def test_mask_matches_reference():
    e, (x, y, p, t) = make(8000)
    rng = np.random.default_rng(0)
    mask = rng.random((H, W)) < 0.2
    f = ue.Filter(W, H, mask=mask)
    keep = f.run(e.records)
    np.testing.assert_array_equal(keep, ref_filter(x, y, t, mask=mask))
    assert f.counts["masked"] == mask[y, x].sum()
    with pytest.raises(ValueError, match="mask must have shape"):
        ue.Filter(W, H, mask=np.zeros((3, 3), bool))


def test_mask_with_roi_is_shaped_like_the_roi():
    e, (x, y, p, t) = make(8000)
    roi = (8, 4, 16, 12)
    mask = np.zeros((12, 16), bool)
    mask[::2, ::3] = True
    keep = ue.Filter(W, H, roi=roi, mask=mask).run(e.records)
    np.testing.assert_array_equal(keep, ref_filter(x, y, t, roi=roi, mask=mask))


@pytest.mark.parametrize("nb,support", [("block", 1), ("block", 3), ("cross", 1), ("cross", 2)])
@pytest.mark.parametrize("tick", ["u16", "u32", "u64"])
def test_baf_matches_reference(nb, support, tick):
    e, (x, y, p, t) = make(12_000, span=120_000, seed=4)
    baf = dict(neighbourhood=nb, min_support=support, window=2000)
    f = ue.Filter(W, H, baf=baf, tick=tick)
    keep = f.run(e.records)
    np.testing.assert_array_equal(keep, ref_filter(x, y, t, baf=baf))
    c = f.counts
    assert c["kept"] == keep.sum()
    assert c["admitted"] == len(x) == c["kept"] + c["excluded"] and c["closes"]


def test_the_result_does_not_depend_on_how_the_stream_is_cut():
    e, (x, y, p, t) = make(20_000, span=200_000, seed=9)
    baf = dict(neighbourhood="block", min_support=2, window=1500)
    whole = ue.Filter(W, H, baf=baf).run(e.records)
    f = ue.Filter(W, H, baf=baf)
    parts = [f.run(e.records[a:b]) for a, b in zip(range(0, 20_000, 777), list(range(777, 20_000, 777)) + [20_000])]
    np.testing.assert_array_equal(np.concatenate(parts), whole)


def test_baf_with_roi_and_mask_together():
    e, (x, y, p, t) = make(15_000, span=100_000, seed=12)
    roi = (6, 6, 30, 30)
    mask = np.zeros((30, 30), bool)
    mask[10:14, 10:14] = True
    baf = dict(neighbourhood="block", min_support=1, window=3000)
    keep = ue.Filter(W, H, roi=roi, mask=mask, baf=baf).run(e.records)
    np.testing.assert_array_equal(keep, ref_filter(x, y, t, roi=roi, mask=mask, baf=baf))


def test_adaptive_window_runs_and_closes():
    e, (x, y, p, t) = make(40_000, span=3_000_000, seed=14)
    win = dict(period=100_000, history=4, k=5_000, dt_min=1000, dt_max=20_000)
    f = ue.Filter(W, H, baf=dict(min_support=1, window=win))
    keep = f.run(e.records)
    assert 0 < keep.sum() < len(keep)
    c = f.counts
    assert c["admitted"] == c["kept"] + c["excluded"] and c["closes"]
    assert 1000 <= f.dt <= 20_000
    h = f.history
    assert 0 < len(h) <= 4 and all(len(w) == 3 for w in h)


def test_gap_and_reset_are_accepted_and_counted():
    e, (x, y, p, t) = make(3000, span=30_000)
    f = ue.Filter(W, H, baf=dict(window=1000))
    f.run(e.records[:1500])
    f.gap()
    f.run(e.records[1500:])
    f.reset()
    f.run(e.records[:100])
    assert f.counts["closes"] and f.counts["admitted"] == 3100


def test_clock_going_backwards_is_an_undeclared_reset():
    ev = ue.Events.from_arrays([1, 2, 3], [1, 2, 3], [1, 1, 1], [5_000_000, 5_000_010, 10], (8, 8))
    f = ue.Filter(8, 8, baf=dict(window=100))
    f.run(ev.records)
    assert f.counts["undeclared_resets"] == 1


def test_configure_keeps_history_and_refuses_bad_settings():
    e, (x, y, p, t) = make(6000, span=60_000)
    kw = dict(min_support=1, window=2000)
    f = ue.Filter(W, H, baf=kw)
    f.run(e.records[:3000])
    f.configure(baf=kw)  # same ROI, BAF stays on: the per-pixel history is kept
    second = f.run(e.records[3000:])
    np.testing.assert_array_equal(second, ue.Filter(W, H, baf=kw).run(e.records)[3000:])
    with pytest.raises(ValueError):
        f.configure(baf=dict(min_support=9))
    with pytest.raises(ValueError):
        f.configure(roi=(0, 0, 0, 5))
    with pytest.raises(ValueError):
        f.configure(roi=(40, 40, 20, 20))
    f.run(e.records[:10])  # still usable after the refused changes
    assert f.counts["closes"]


def test_construction_errors():
    with pytest.raises(ValueError):
        ue.Filter(W, H, roi=(0, 0, 0, 0))
    with pytest.raises(ValueError):
        ue.Filter(W, H, roi=(40, 0, 20, 10))
    with pytest.raises(ValueError, match="tick"):
        ue.Filter(W, H, tick="u8")
    with pytest.raises(TypeError, match="unknown key"):
        ue.Filter(W, H, baf=dict(window=10, polarity=1))
    with pytest.raises(ValueError, match="neighbourhood"):
        ue.Filter(W, H, baf=dict(neighbourhood="star"))
    with pytest.raises(ValueError):
        ue.Filter(W, H, baf=dict(window=100_000), tick="u16")  # wider than a u16 tick serves
    assert "Filter(48x48" in repr(ue.Filter(W, H))


def test_filter_takes_any_event_container():
    e, (x, y, p, t) = make(2000)
    f1 = ue.Filter(W, H, roi=(0, 0, 20, 20))
    k1 = f1.run(e)
    k2 = ue.Filter(W, H, roi=(0, 0, 20, 20)).run((x, y, p, t))
    k3 = ue.Filter(W, H, roi=(0, 0, 20, 20)).run({"x": x, "y": y, "p": p, "t": t})
    np.testing.assert_array_equal(k1, k2)
    np.testing.assert_array_equal(k1, k3)


def test_events_outside_the_filter_area_are_excluded_and_counted():
    ev = ue.Events.from_arrays([100, 3], [3, 3], [0, 1], [1, 2], (128, 8))
    f = ue.Filter(W, H)
    assert f.run(ev.records).tolist() == [False, True]
    assert f.counts["outside_roi"] == 1 and f.counts["closes"]
