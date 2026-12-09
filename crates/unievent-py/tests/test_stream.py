"""Streaming iteration: native chunks, event counts, time windows, layouts, prefetch and the zero-copy rules."""
import sys
import numpy as np
import pytest

import event_vision_sdk as ue
from conftest import lossless, sha_array


@pytest.fixture(scope="module")
def whole(raw_files):
    return ue.read(str(raw_files["evt21"]))


@pytest.fixture(scope="module")
def rec(raw_files):
    return ue.open(str(raw_files["evt21"]))


def cat(slices):
    return np.concatenate([np.asarray(s) for s in slices]) if slices else np.empty(0, ue.EVENT_DTYPE)


def test_native_chunks_cover_the_file(rec, whole):
    chunks = [c.copy() for c in rec.stream()]
    assert len(chunks) > 1
    assert sha_array(cat(chunks)) == sha_array(whole.records)
    assert all(c.dtype == ue.EVENT_DTYPE for c in chunks)


def test_iterating_the_recording_is_the_native_stream(rec, whole):
    assert sha_array(cat([c.copy() for c in rec])) == sha_array(whole.records)


@pytest.mark.parametrize("n", [1, 7, 1000, 65_536, 123_457, 10_000_000])
def test_n_events_slices_are_exact(rec, whole, n):
    got = [s.copy() for s in rec.stream(n_events=n)]
    sizes = [len(s) for s in got]
    assert all(k == n for k in sizes[:-1])
    assert 0 < sizes[-1] <= n
    assert sum(sizes) == len(whole)
    assert sha_array(cat(got)) == sha_array(whole.records)


@pytest.mark.parametrize("dt", [1, 100, 1000, 10_000, 250_000, 10**9])
def test_delta_t_windows_are_aligned_and_half_open(rec, whole, dt):
    s = rec.stream(delta_t=dt)
    got, wins = [], []
    for ev in s:
        got.append(ev.copy())
        wins.append(s.window)
    assert sha_array(cat(got)) == sha_array(whole.records)
    for ev, (a, b) in zip(got, wins):
        assert a % dt == 0 and b - a == dt
        assert ev["t"].min() >= a and ev["t"].max() < b
    # consecutive windows move forward
    assert all(w1[0] > w0[0] for w0, w1 in zip(wins, wins[1:]))


def test_delta_t_skips_empty_windows_unless_asked(tmp_path):
    t = np.array([5, 6, 7, 5_000, 5_001, 20_000])
    ev = ue.Events.from_arrays(np.arange(6), np.arange(6), np.zeros(6, int), t, (8, 8))
    p = tmp_path / "gaps.raw"
    ue.write_raw(str(p), ev, format="evt21")
    r = ue.open(str(p), time_base="absolute")
    assert [len(s) for s in r.stream(delta_t=1000)] == [3, 2, 1]
    s = r.stream(delta_t=1000, skip_empty=False)
    sizes = [len(x) for x in s]
    assert sizes == [3] + [0] * 4 + [2] + [0] * 14 + [1]
    assert s.stats["slices"] == len(sizes)


def test_max_gap_windows_bounds_empty_windows(tmp_path):
    t = np.array([5, 6, 10_000_000_000])
    ev = ue.Events.from_arrays([1, 2, 3], [1, 2, 3], [0, 0, 1], t, (8, 8))
    p = tmp_path / "far.raw"
    ue.write_raw(str(p), ev, format="evt21")
    r = ue.open(str(p), time_base="absolute")
    sizes = [len(s) for s in r.stream(delta_t=1000, skip_empty=False, max_gap_windows=10)]
    assert sum(sizes) == 3 and len(sizes) <= 14


def test_start_ts_sets_the_window_origin(rec, whole):
    origin = whole.t0 - 333
    s = rec.stream(delta_t=1000, start_ts=origin)
    for k, ev in enumerate(s):
        a, b = s.window
        assert (a - origin) % 1000 == 0 and b - a == 1000
        assert ev["t"].min() >= a and ev["t"].max() < b
        if k == 0:
            assert a == origin
        if k == 20:
            break


def test_delta_t_and_n_events_together_cap_both(rec, whole):
    s = rec.stream(delta_t=10_000, n_events=500)
    got, wins = [], []
    for ev in s:
        got.append(ev.copy())
        wins.append(s.window)
    assert all(len(g) <= 500 for g in got)
    assert sha_array(cat(got)) == sha_array(whole.records)


def test_soa_layout_yields_events_with_columns(rec, whole):
    got = list(rec.stream(n_events=50_000, layout="soa"))
    assert all(isinstance(g, ue.Events) and g.layout == "soa" for g in got)
    t = np.concatenate([g.t.copy() for g in got])
    np.testing.assert_array_equal(t, whole["t"])
    x = np.concatenate([g.x.copy() for g in got])
    np.testing.assert_array_equal(x, whole["x"])


def test_prefetch_gives_the_same_events(rec, whole):
    for k in (1, 3):
        got = [c.copy() for c in rec.stream(delta_t=20_000, prefetch=k)]
        assert sha_array(cat(got)) == sha_array(whole.records)
    assert sha_array(rec.read(prefetch=2).records) == sha_array(whole.records)


def test_small_chunks_stitch_slices_without_changing_them(raw_files, whole):
    r = ue.open(str(raw_files["evt21"]), chunk_bytes=4096)
    s = r.stream(n_events=10_000)
    got = [x.copy() for x in s]
    assert s.stats["chunks"] > 100
    assert sha_array(cat(got)) == sha_array(whole.records)
    got = [x.copy() for x in r.stream(delta_t=50_000)]
    assert sha_array(cat(got)) == sha_array(whole.records)


@pytest.mark.skipif(sys.platform != "linux", reason="zero-copy sealed storage is memfd and mprotect on Linux only; other systems get a read-only copy by design")
def test_slices_inside_a_chunk_are_views_of_one_buffer(raw_files):
    r = ue.open(str(raw_files["evt21"]))
    s = r.stream(n_events=100)
    a, b = next(s), next(s)
    assert not a.flags.writeable and type(a.base).__name__ == "_Owner"
    addr = lambda arr: arr.__array_interface__["data"][0]
    assert addr(b) - addr(a) == 100 * 16  # the next slice starts where this one ends: no copy was made


def test_held_slices_survive_the_rest_of_the_stream(raw_files, whole):
    # keep every slice (no copies) while the stream runs on and recycles its buffers
    held = list(ue.open(str(raw_files["evt21"])).stream(n_events=9_999))
    assert sha_array(cat(held)) == sha_array(whole.records)
    held = list(ue.open(str(raw_files["evt21"])).stream(delta_t=5_000, prefetch=2))
    assert sha_array(cat(held)) == sha_array(whole.records)


def test_stats_and_done(rec, whole):
    s = rec.stream(n_events=40_000)
    assert not s.done
    for _ in s:
        pass
    st = s.stats
    assert s.done and st["events"] == len(whole) and st["slices"] == -(-len(whole) // 40_000)
    assert st["bytes_read"] > 0 and st["decode_s"] >= 0 and st["out_of_order"] == 0
    assert "EventStream(" in repr(s)
    with pytest.raises(StopIteration):
        next(s)


def test_close_and_context_manager(rec):
    with rec.stream(n_events=100) as s:
        first = next(s)
        assert len(first) == 100
    assert s.done
    with pytest.raises(StopIteration):
        next(s)
    s2 = rec.stream()
    next(s2)
    s2.close()
    s2.close()  # twice is fine
    assert list(s2) == []


def test_ledger_of_a_stream(rec):
    s = rec.stream(n_events=100_000)
    next(s)
    mid = s.ledger()  # RAW ledgers are valid at any time
    assert lossless(mid)
    for _ in s:
        pass
    assert lossless(s.ledger())
    assert lossless(rec.ledger())  # the last read that reached its end


def test_recording_ledger_before_any_read_is_an_error(raw_files):
    r = ue.open(str(raw_files["evt21"]))
    with pytest.raises(RuntimeError, match="no read"):
        r.ledger()
    r.read()
    assert lossless(r.ledger())


@pytest.mark.parametrize("kw,exc", [
    (dict(delta_t=0), ValueError),
    (dict(delta_t=-5), ValueError),
    (dict(n_events=0), ValueError),
    (dict(layout="rows"), ValueError),
    (dict(banana=1), TypeError),
])
def test_bad_stream_arguments(rec, kw, exc):
    with pytest.raises(exc):
        rec.stream(**kw)


def test_two_streams_of_one_recording_are_independent(rec, whole):
    a, b = rec.stream(n_events=70_000), rec.stream(delta_t=33_333)
    ga = [x.copy() for x in a]
    gb = [x.copy() for x in b]
    assert sha_array(cat(ga)) == sha_array(cat(gb)) == sha_array(whole.records)


def test_empty_recording_streams_nothing(tmp_path):
    ev = ue.Events.from_arrays([], [], [], [], (8, 8))
    p = tmp_path / "empty_events.raw"
    ue.write_raw(str(p), ev, format="evt21", geometry=(8, 8))
    r = ue.open(str(p))
    assert list(r.stream()) == [] and list(r.stream(delta_t=10)) == [] and len(r.read()) == 0
