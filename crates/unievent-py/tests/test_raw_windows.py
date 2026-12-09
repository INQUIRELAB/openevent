import numpy as np
import pytest

import event_vision_sdk as ue


@pytest.fixture()
def evt3(raw_files, tmp_path, monkeypatch):
    monkeypatch.setenv("EVENT_VISION_SDK_INDEX_DIR", str(tmp_path / "idx"))
    return str(raw_files["evt3"])


def whole(path):
    e = ue.open(path).read()
    return np.asarray(e.x), np.asarray(e.y), np.asarray(e.p), np.asarray(e.t)


@pytest.mark.parametrize("threads", ["1", "4"])
def test_raw_windows_match_the_sequential_read(evt3, monkeypatch, threads):
    monkeypatch.setenv("EVENT_VISION_SDK_THREADS", threads)
    x, y, p, t = whole(evt3)
    w = ue._native.EventWindows(ue.open(evt3))
    assert w.records == len(t) and not w.index_cached
    assert w.t_first == t.min() and w.t_last == t.max()
    span = int(t.max() - t.min())
    rng = np.random.default_rng(0)
    bounds = [(int(t.min()), int(t.max()) + 1), (int(t.min()) - 10, int(t.min()) + 5)]
    bounds += [(a, a + int(d)) for a, d in zip(rng.integers(t.min(), t.max(), 30).tolist(), rng.integers(1, span // 3, 30))]
    for a, b in bounds:
        m = (t >= a) & (t < b)
        e = w.get(a, b)
        for got, want in zip((e.x, e.y, e.p, e.t), (x, y, p, t)):
            assert np.array_equal(np.asarray(got), want[m])
        for got, want in zip(w.arrays(a, b), (x, y, p, t)):
            assert np.array_equal(got, want[m])


def test_raw_index_is_cached_and_empty_windows_are_empty(evt3):
    ue._native.EventWindows(ue.open(evt3))
    w = ue._native.EventWindows(ue.open(evt3))
    assert w.index_cached
    t_last = w.t_last
    assert len(w.get(t_last + 1, t_last + 100).t) == 0
    assert all(len(a) == 0 for a in w.arrays(5, 5))


def test_raw_index_rows_cover_the_recording(evt3):
    w = ue._native.EventWindows(ue.open(evt3))
    idx = np.asarray(w.index)
    assert len(idx) >= 2 and idx[:, 3].all()
    assert idx[0, 0] == w.t_first and idx[:, 2].max() == w.t_last
    assert (idx[1:, 1] >= idx[:-1, 2]).all()


@pytest.mark.parametrize("chunks", [None, (1 << 16,)])
def test_hdf5_windows_take_contiguous_and_chunked_columns(tmp_path, monkeypatch, chunks):
    h5py = pytest.importorskip("h5py")
    monkeypatch.setenv("EVENT_VISION_SDK_INDEX_DIR", str(tmp_path / "idx"))
    rng = np.random.default_rng(1)
    n = 300_000
    cols = dict(x=rng.integers(0, 640, n).astype(np.uint16), y=rng.integers(0, 480, n).astype(np.uint16),
                t=np.sort(rng.integers(0, 3_000_000, n)).astype(np.int64), p=rng.integers(0, 2, n).astype(np.uint8))
    path = tmp_path / "e.h5"
    with h5py.File(path, "w") as f:
        g = f.create_group("events")
        for k, a in cols.items():
            g.create_dataset(k, data=a, chunks=chunks)
    w = ue._native.EventWindows(ue.open(str(path), geometry=(640, 480)))
    for a, b in [(0, 3_000_001), (123_456, 456_789), (2_999_000, 3_100_000)]:
        m = (cols["t"] >= a) & (cols["t"] < b)
        got = w.arrays(a, b)
        for g_, k in zip(got, "xypt"):
            assert np.array_equal(np.asarray(g_), cols[k][m])


@pytest.mark.parametrize("step", ["4096", "65536"])
def test_raw_lazy_directory_matches_the_sequential_read(evt3, monkeypatch, step):
    monkeypatch.setenv("EVENT_VISION_SDK_RAW_INDEX_STEP", step)
    x, y, p, t = whole(evt3)
    full = ue._native.EventWindows(ue.open(evt3))
    lazy = ue._native.EventWindows(ue.open(evt3))
    assert not full.index_cached and lazy.index_cached
    assert (lazy.t_first, lazy.t_last, lazy.records) == (full.t_first, full.t_last, full.records)
    assert np.array_equal(np.asarray(lazy.index), np.asarray(full.index))
    rng = np.random.default_rng(2)
    span = int(t.max() - t.min())
    bounds = [(int(t.min()), int(t.max()) + 1), (int(t.min()) - 10, int(t.min()) + 5), (int(t.max()), int(t.max()) + 9)]
    bounds += [(a, a + int(d)) for a, d in zip(rng.integers(t.min(), t.max(), 60).tolist(), rng.integers(1, max(2, span // 4), 60))]
    for a, b in bounds:
        m = (t >= a) & (t < b)
        for got, want in zip(lazy.arrays(a, b), (x, y, p, t)):
            assert np.array_equal(got, want[m])
