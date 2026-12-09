import os
from pathlib import Path

import numpy as np
import pytest
import event_vision_sdk as ue
from event_vision_sdk.repr import StackedHistogram

W, H = 30, 20


def cols(n, seed, step=40):
    r = np.random.default_rng(seed)
    x = r.integers(0, W, n).astype(np.uint16)
    y = r.integers(0, H, n).astype(np.uint16)
    p = r.integers(0, 2, n).astype(np.uint8)
    t = (1_000 + np.cumsum(r.integers(0, step, n))).astype(np.int64)
    return x, y, p, t


def voxel_windows(x, y, p, t, lo, hi, bins=10, cut=10):
    out = np.zeros((len(lo), 2 * bins, H, W), np.uint8)
    for i, (a, b) in enumerate(zip(lo, hi)):
        if b > a:
            v = ue.represent((x[a:b], y[a:b], p[a:b], t[a:b]), "voxel_grid", bins=bins, interp="nearest", polarity="split", geometry=(W, H))
            out[i] = np.minimum(v, cut).astype(np.uint8).reshape(2 * bins, H, W)
    return out


def test_rvt_preset_is_the_clipped_voxel_count_on_a_50ms_grid():
    x, y, p, t = cols(40_000, 1)
    got = ue.represent((x, y, p, t), "stacked_histogram", preset="rvt", geometry=(W, H))
    n = int(t[-1]) // 50_000 + 1
    st = np.arange(n, dtype=np.int64) * 50_000
    want = voxel_windows(x, y, p, t, np.searchsorted(t, st), np.searchsorted(t, st + 50_000))
    assert got.dtype == np.uint8 and got.shape == (n, 20, H, W)
    assert np.count_nonzero(got != want) == 0


@pytest.mark.parametrize("preset", ["rvt", "rvt_2024"])
def test_block_stream_equals_one_call(preset):
    x, y, p, t = cols(30_000, 2)
    whole = ue.represent((x, y, p, t), "stacked_histogram", preset=preset, geometry=(W, H), dt_us=20_000)
    for block in (1_000, 4_096, 29_999):
        s = StackedHistogram(preset, geometry=(W, H), dt_us=20_000)
        parts = [s.push((x[a:a + block], y[a:a + block], p[a:a + block], t[a:a + block])) for a in range(0, len(t), block)]
        parts.append(s.finish())
        assert np.array_equal(np.concatenate(parts), whole)
        assert s.windows == len(whole)


def test_rvt_2024_wraps_at_256_and_takes_the_running_max():
    n = 300
    x, y, p, t = np.ones(n, np.uint16), np.zeros(n, np.uint16), np.ones(n, np.uint8), np.full(n, 10, np.int64)
    wrapped = ue.represent((x, y, p, t), "stacked_histogram", preset="rvt_2024", geometry=(W, H), ends=[10])
    exact = ue.represent((x, y, p, t), "stacked_histogram", preset="rvt", geometry=(W, H), ends=[11])
    assert wrapped[0, 10, 0, 1] == 10 and exact[0, 10, 0, 1] == 10
    m = 260
    assert ue.represent((x[:m], y[:m], p[:m], t[:m]), "stacked_histogram", preset="rvt_2024", geometry=(W, H), ends=[10])[0, 10, 0, 1] == 4
    tb = np.array([100, 300, 120, 400], np.int64)
    xb, yb, pb = np.arange(4, dtype=np.uint16), np.zeros(4, np.uint16), np.ones(4, np.uint8)
    a = ue.represent((xb, yb, pb, tb), "stacked_histogram", preset="rvt_2024", geometry=(W, H), dt_us=200, bins=2)
    b = ue.represent((xb, yb, pb, np.maximum.accumulate(tb)), "stacked_histogram", preset="rvt_2024", geometry=(W, H), dt_us=200, bins=2)
    assert np.array_equal(a, b)


def test_ledger_and_report_count_what_no_window_used():
    x = np.array([0, 5, 1, 2], np.uint16)
    y = np.zeros(4, np.uint16)
    p = np.zeros(4, np.uint8)
    t = np.array([0, 10, 20, 5_000], np.int64)
    led = ue.Ledger()
    arr, rep = ue.represent((x, y, p, t), "stacked_histogram", preset="rvt", geometry=(W, H), ends=[50], report=True, ledger=led)
    assert arr.shape == (1, 20, H, W)
    assert rep == {"used": 3, "out_of_geometry": 0, "outside_window": 1, "late": 0}
    causes = sorted((r.stage, r.cause, r.events.lo) for r in led.records)
    assert causes == [("Represent", "OutsideTimeWindow", 1)]
    led2 = ue.Ledger()
    s = StackedHistogram("rvt", geometry=(W, H), ends=[50], ledger=led2)
    s.push((x, y, p, t))
    s.finish()
    assert s.report == rep and len(led2.records) == 1
    with pytest.raises(ValueError, match="finished"):
        s.push((x, y, p, t))


def test_bad_requests_are_refused():
    x, y, p, t = cols(10, 3)
    with pytest.raises(ValueError, match="'rvt' or 'rvt_2024'"):
        ue.represent((x, y, p, t), "stacked_histogram", preset="v0", geometry=(W, H))
    with pytest.raises(ValueError, match="builds kind 'stacked_histogram'"):
        ue.represent((x, y, p, t), "voxel_grid", preset="rvt", geometry=(W, H))
    with pytest.raises(TypeError, match="unexpected keyword argument 'tau_us'"):
        ue.represent((x, y, p, t), "stacked_histogram", geometry=(W, H), tau_us=3)
    with pytest.raises(ValueError, match="nondecreasing"):
        StackedHistogram(geometry=(W, H), ends=[5, 3])


def write_event_list(path, x, y, p, t, chunk):
    h5py = pytest.importorskip("h5py")
    with h5py.File(path, "w") as f:
        g = f.create_group("events")
        for name, col in (("x", x), ("y", y), ("p", p.astype(np.int8)), ("t", t)):
            g.create_dataset(name, data=col, chunks=(chunk,))
        g["width"], g["height"], g["divider"] = np.int32(W), np.int32(H), np.int32(1)


def test_event_list_hdf5_streams_block_by_block(tmp_path):
    x, y, p, t = cols(200_000, 4)
    path = tmp_path / "seq_td.dat.h5"
    write_event_list(path, x, y, p, t, 4_096)
    rec = ue.open(str(path))
    whole = rec.read(layout="soa")
    s = StackedHistogram("rvt", geometry=(W, H))
    parts, blocks, seen = [], 0, 0
    for blk in ue.open(str(path)).stream(layout="soa", coalesce=True):
        assert np.array_equal(np.asarray(blk.t), t[seen:seen + len(blk.t)])
        seen += len(blk.t)
        blocks += 1
        parts.append(s.push(blk))
    parts.append(s.finish())
    assert seen == len(t) and blocks > 1
    assert np.array_equal(np.asarray(whole.t), t)
    assert np.array_equal(np.concatenate(parts), ue.represent(whole, "stacked_histogram", preset="rvt"))


@pytest.mark.parametrize("preset", ["rvt", "rvt_2024"])
def test_recording_represent_takes_the_stacked_histogram_presets(tmp_path, preset):
    x, y, p, t = cols(50_000, 6)
    path = tmp_path / "seq_td.dat.h5"
    write_event_list(path, x, y, p, t, 4_096)
    rec = ue.open(str(path))
    want, want_rep = ue.represent(rec.read(layout="soa"), "stacked_histogram", preset=preset, bins=5, report=True)
    got, rep = ue.open(str(path)).represent("stacked_histogram", preset=preset, bins=5, report=True)
    assert got.dtype == np.uint8 and got.shape[1:] == (10, H, W)
    assert np.array_equal(got, want) and rep == want_rep
    with pytest.raises(ValueError, match="stacked_histogram"):
        rec.represent("voxel_grid", preset="rvt")


FIXTURE = Path(os.environ.get("EVENT_VISION_SDK_RVT_FIXTURE") or "/nonexistent")
REPR = "stacked_histogram_dt=50_nbins=10"


def fixture_sequences():
    if not (FIXTURE / "runs/rvtA/test").is_dir():
        return []
    return sorted(f.name[:-len("_td.dat.h5")] for f in (FIXTURE / "in3/test").glob("*_td.dat.h5"))


@pytest.mark.skipif(not fixture_sequences(), reason="RVT fixture tensors are not on this machine")
@pytest.mark.parametrize("seq", fixture_sequences() or ["none"])
def test_rvt_2024_stream_matches_the_rvt_tensors_cell_for_cell(seq):
    h5py = pytest.importorskip("h5py")
    if not os.environ.get("HDF5_PLUGIN_PATH"):
        pytest.skip("the fixture is Blosc-compressed and HDF5_PLUGIN_PATH is not set")
    rep_dir = FIXTURE / f"runs/rvtA/test/{seq}/event_representations_v2/{REPR}"
    ends = np.load(rep_dir / "timestamps_us.npy").astype(np.int64)
    ref = h5py.File(rep_dir / "event_representations.h5", "r")["data"]
    rec = ue.open(str(FIXTURE / f"in3/test/{seq}_td.dat.h5"))
    s = StackedHistogram("rvt_2024", geometry=rec.geometry, ends=ends)
    k = cells = 0

    def check(out):
        nonlocal k, cells
        if len(out):
            cells += int(np.count_nonzero(out != ref[k:k + len(out)]))
            k += len(out)

    for blk in rec.stream(layout="soa", coalesce=True):
        check(s.push(blk))
    check(s.finish())
    assert (k, cells) == (ref.shape[0], 0)


def test_rvt_windows_follow_each_events_own_timestamp_at_any_chunking():
    x, y, p = np.arange(4, dtype=np.uint16), np.zeros(4, np.uint16), np.zeros(4, np.uint8)
    t = np.array([49_999, 50_001, 49_998, 100_000], np.int64)
    ev = ue.Events.from_arrays(x, y, p, t, geometry=(4, 1))
    a, rep = ue.represent(ev, "stacked_histogram", preset="rvt", report=True)
    assert a.sum(axis=(1, 2, 3)).tolist() == [2, 1, 1]
    assert rep["used"] == 4 and rep["outside_window"] == 0
    for chunk in (1, 2, 3, 4):
        s = StackedHistogram("rvt", geometry=(4, 1))
        parts = [s.push(ev[i:i + chunk]) for i in range(0, len(ev), chunk)] + [s.finish()]
        b = np.concatenate(parts)
        assert np.array_equal(b, a), chunk
        assert s.report == rep, chunk


def test_rvt_whole_places_every_event_and_streaming_counts_events_past_the_lateness_as_late():
    x, y, p = np.arange(3, dtype=np.uint16), np.zeros(3, np.uint16), np.zeros(3, np.uint8)
    t = np.array([10, 200_000, 20], np.int64)
    a, rep = ue.represent((x, y, p, t), "stacked_histogram", preset="rvt", geometry=(4, 1), report=True)
    assert a.sum(axis=(1, 2, 3)).tolist() == [2, 0, 0, 0, 1]
    assert rep == {"used": 3, "out_of_geometry": 0, "outside_window": 0, "late": 0}
    for chunk in (1, 2, 3):
        led = ue.Ledger()
        s = StackedHistogram("rvt", geometry=(4, 1), ledger=led)
        b = np.concatenate([s.push((x[i:i + chunk], y[i:i + chunk], p[i:i + chunk], t[i:i + chunk])) for i in range(0, 3, chunk)] + [s.finish()])
        assert b.sum(axis=(1, 2, 3)).tolist() == [1, 0, 0, 0, 1], chunk
        assert s.report == {"used": 2, "out_of_geometry": 0, "outside_window": 0, "late": 1}, chunk
        assert [(r.cause, r.events.lo) for r in led.records] == [("OutsideTimeWindow", 1)], chunk
        w = StackedHistogram("rvt", geometry=(4, 1), lateness_us=10**9)
        c = np.concatenate([w.push((x[i:i + chunk], y[i:i + chunk], p[i:i + chunk], t[i:i + chunk])) for i in range(0, 3, chunk)] + [w.finish()])
        assert np.array_equal(c, a) and w.report == rep, chunk
