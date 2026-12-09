import numpy as np
import pytest

pytest.importorskip("datasets")
torch = pytest.importorskip("torch")

import event_vision_sdk as ue


@pytest.fixture(scope="module")
def sparklers(ref_dir):
    return ue.read(str(ref_dir / "data" / "sparklers.raw"), layout="soa")


def _same(a, b):
    assert len(a) == len(b)
    for f in ("x", "y", "p", "t"):
        assert np.array_equal(np.asarray(getattr(a, f)), np.asarray(getattr(b, f))), f


def test_rows_round_trip(sparklers):
    ds = ue.hf.to_dataset(sparklers)
    assert len(ds) == len(sparklers)
    assert ds.features["t"].dtype == "int64"
    back = ue.hf.from_dataset(ds)
    _same(back, sparklers)
    assert back.geometry == sparklers.geometry
    assert back.time_unit == sparklers.time_unit


def test_rows_share_event_memory(sparklers):
    table = ue.hf.to_dataset(sparklers).data.table
    for f in ("x", "t"):
        assert np.shares_memory(table.column(f).chunks[0].to_numpy(), np.asarray(getattr(sparklers, f))), f


@pytest.mark.parametrize("fmt", ["torch", "numpy"])
def test_rows_formats(sparklers, fmt):
    rows = ue.hf.to_dataset(sparklers).with_format(fmt)[100:200]
    for f in ("x", "y", "p", "t"):
        value = rows[f].numpy() if fmt == "torch" else rows[f]
        assert np.array_equal(value, np.asarray(getattr(sparklers, f))[100:200]), f


def test_time_windows(sparklers):
    ds = ue.hf.to_dataset(sparklers, window_us=10000)
    t = np.asarray(sparklers.t)
    bins = t // 10000
    keys = np.unique(bins)
    assert len(ds) == len(keys)
    assert sum(ds["event_count"]) == len(sparklers)
    for i in (0, len(ds) // 2, len(ds) - 1):
        mask = bins == keys[i]
        row = ds[i]
        assert row["window_start"] == keys[i] * 10000 and row["window_stop"] == row["window_start"] + 10000
        w = ue.hf.window(ds, i)
        assert w.geometry == sparklers.geometry
        for f in ("x", "y", "p", "t"):
            assert np.array_equal(np.asarray(getattr(w, f)), np.asarray(getattr(sparklers, f))[mask]), f
    _same(ue.hf.from_dataset(ds), sparklers)


@pytest.mark.parametrize("fmt", ["torch", "numpy"])
def test_window_formats(sparklers, fmt):
    ds = ue.hf.to_dataset(sparklers, window_us=10000).with_format(fmt)
    row = ds[1]
    start = int(row["window_start"])
    t = np.asarray(sparklers.t)
    mask = (t >= start) & (t < start + 10000)
    for f in ("x", "y", "p", "t"):
        value = row[f].numpy() if fmt == "torch" else row[f]
        assert np.array_equal(value, np.asarray(getattr(sparklers, f))[mask]), f


def test_count_windows(sparklers):
    ds = ue.hf.to_dataset(sparklers, n_events=50000)
    assert len(ds) == -(-len(sparklers) // 50000)
    assert ds[len(ds) - 1]["event_count"] == len(sparklers) - 50000 * (len(ds) - 1)
    w = ue.hf.window(ds, 3)
    assert np.array_equal(np.asarray(w.t), np.asarray(sparklers.t)[150000:200000])


def test_geometry_survives_disk(sparklers, tmp_path):
    import datasets
    ue.hf.to_dataset(sparklers, window_us=10000).save_to_disk(str(tmp_path / "ds"))
    loaded = datasets.load_from_disk(str(tmp_path / "ds"))
    back = ue.hf.from_dataset(loaded)
    assert back.geometry == sparklers.geometry
    assert back.time_unit == sparklers.time_unit
    _same(back, sparklers)


def test_geometry_survives_shuffle_and_select(sparklers):
    ds = ue.hf.to_dataset(sparklers, n_events=50000).shuffle(seed=0).select([0])
    w = ue.hf.from_dataset(ds)
    assert w.geometry == sparklers.geometry
    assert len(w) == ds[0]["event_count"]
