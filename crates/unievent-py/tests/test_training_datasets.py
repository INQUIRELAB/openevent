import json
import os
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch", exc_type=ImportError)
import event_vision_sdk as ue

W, H = 64, 48
NMNIST_ROOT = Path(os.environ.get("EVENT_VISION_SDK_NMNIST_ROOT", Path.home() / "datasets" / "nmnist_registry"))


def events(n, seed, t_end=400_000):
    r = np.random.default_rng(seed)
    t = np.sort(r.integers(0, t_end, n)).astype(np.int64)
    return r.integers(0, W, n).astype(np.uint16), r.integers(0, H, n).astype(np.uint16), r.integers(0, 2, n).astype(np.uint8), t


def prophesee_folder(root, name="rec_000"):
    x, y, p, t = events(60_000, 1)
    ue.write_dat(str(root / f"{name}_td.dat"), (x, y, p, t), geometry=(W, H))
    dt = np.dtype([("t", "<i8"), ("x", "<f4"), ("y", "<f4"), ("w", "<f4"), ("h", "<f4"), ("class_id", "<u4"), ("track_id", "<u4"), ("class_confidence", "<f4")])
    rows = [(100_000, 4, 4, 24, 24, 0, 1, 1), (100_000, 30, 10, 12, 14, 2, 2, 1), (200_000, 40, 20, 3, 30, 1, 3, 1),
            (300_000, -6, 20, 30, 30, 1, 4, 1), (300_000, 2, 2, 61, 12, 0, 5, 1)]
    np.save(root / f"{name}_bbox.npy", np.array(rows, dt))
    return x, y, p, t


def stacked(x, y, p, t, ends, f=1):
    g = (-(-W // f), -(-H // f))
    return ue.represent((x // f, y // f, p, t), "stacked_histogram", preset="rvt", geometry=g, ends=ends)


def test_prophesee_folder_windows_end_at_label_times(tmp_path, capsys):
    x, y, p, t = prophesee_folder(tmp_path)
    ds = ue.datasets.Detection(tmp_path, split="val", cache=tmp_path / "cache", filter=None)
    assert (len(ds), ds.in_channels, ds.geometry, ds.num_classes) == (3, 20, (W, H), 3)
    want = stacked(x, y, p, t, [100_000, 200_000, 300_000])
    for k in range(3):
        img, target = ds[k]
        assert img.dtype == torch.uint8 and np.array_equal(img.numpy(), want[k])
        assert target["boxes"].dtype == torch.float32 and target["labels"].dtype == torch.int64
    assert ds[0][1]["boxes"].tolist() == [[4, 4, 28, 28], [30, 10, 42, 24]] and ds[0][1]["labels"].tolist() == [0, 2]
    assert "built 3 windows" in capsys.readouterr().err
    again = ue.datasets.Detection(tmp_path, split="val", cache=tmp_path / "cache", filter=None)
    assert "built" not in capsys.readouterr().err and np.array_equal(again[2][0].numpy(), ds[2][0].numpy())


def test_rvt_filter_downsample_and_every(tmp_path):
    x, y, p, t = prophesee_folder(tmp_path)
    ds = ue.datasets.Detection(tmp_path, split="train", downsample=2, cache=tmp_path / "cache")
    assert ds.geometry == (W // 2, H // 2) and len(ds) == 2
    assert ds[0][1]["boxes"].tolist() == [[2, 2, 14, 14]]
    assert ds[1][1]["boxes"].tolist() == [[0, 10, 12, 23.5]] and ds[1][1]["labels"].tolist() == [1]
    assert np.array_equal(ds[1][0].numpy(), stacked(x, y, p, t, [300_000], 2)[0])
    sparse = ue.datasets.Detection(tmp_path, split="val", every=2, cache=tmp_path / "cache")
    assert len(sparse) == 2 and sparse[1][1]["labels"].tolist() == [1, 0]


def test_fred_sequences(tmp_path):
    seq = tmp_path / "7" / "Event"
    seq.mkdir(parents=True)
    x, y, p, t = events(30_000, 2)
    ue.write(str(seq / "events.hdf5"), (x, y, p, t), geometry=(W, H))
    (tmp_path / "7" / "coordinates.txt").write_text("0.1: 10.0, 12.0, 30.5, 40.0, 1, DJI Mini 3\n0.25: 50.0, 40.0, 20.0, 10.0, 1, DJI Mini 3\n")
    ds = ue.datasets.Detection(tmp_path, split="val", cache=tmp_path / "cache")
    assert (ds.layout, len(ds), ds.num_classes) == ("fred", 2, 1)
    assert ds[1][1]["boxes"].tolist() == [[20, 10, 50, 40]] and ds[1][1]["labels"].tolist() == [0]
    rec = ue.open(str(seq / "events.hdf5")).read(layout="soa")
    want = stacked(np.asarray(rec.x), np.asarray(rec.y), np.asarray(rec.p).astype(np.uint8), np.asarray(rec.t), [100_000, 250_000])
    assert np.array_equal(ds[0][0].numpy(), want[0])
    assert np.array_equal(ue.datasets.Detection(tmp_path, split="val")[0][0].numpy(), want[0])


def test_streamed_by_default_writes_nothing_and_equals_the_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("EVENT_VISION_SDK_CACHE", str(tmp_path / "default_cache"))
    prophesee_folder(tmp_path, "rec_000")
    prophesee_folder(tmp_path, "rec_001")
    before = sorted(os.listdir(tmp_path))
    streamed = ue.datasets.Detection(tmp_path, split="train", downsample=2, filter=None)
    cached = ue.datasets.Detection(tmp_path, split="train", downsample=2, filter=None, cache=tmp_path / "cache")
    assert isinstance(streamed, torch.utils.data.IterableDataset) and isinstance(streamed, ue.datasets.Detection)
    assert not isinstance(cached, torch.utils.data.IterableDataset)
    assert sorted(os.listdir(tmp_path)) == sorted(before + ["cache"])
    assert (len(streamed), streamed.geometry, streamed.in_channels) == (len(cached), cached.geometry, cached.in_channels)
    for k in range(len(cached)):
        assert np.array_equal(streamed[k][0].numpy(), cached[k][0].numpy())
    streamed.shuffle = False
    ordered = list(streamed)
    assert len(ordered) == len(cached)
    for k, (img, target) in enumerate(ordered):
        assert np.array_equal(img.numpy(), cached[k][0].numpy()) and target["boxes"].tolist() == cached[k][1]["boxes"].tolist()


def test_streamed_shuffle_yields_every_window_once(tmp_path):
    for i in range(3):
        prophesee_folder(tmp_path, f"rec_{i:03d}")
    cached = ue.datasets.Detection(tmp_path, split="train", filter=None, cache=tmp_path / "cache")
    want = sorted(cached[k][0].numpy().tobytes() for k in range(len(cached)))
    streamed = ue.datasets.Detection(tmp_path, split="train", filter=None, shuffle_buffer=4)
    assert streamed.shuffle
    assert sorted(img.numpy().tobytes() for img, _ in streamed) == want
    loader = torch.utils.data.DataLoader(streamed, batch_size=None, num_workers=2)
    assert sorted(img.numpy().tobytes() for img, _ in loader) == want

def test_an_empty_folder_is_refused(tmp_path):
    with pytest.raises(FileNotFoundError, match="_bbox.npy"):
        ue.datasets.Detection(tmp_path)


@pytest.mark.skipif(not (NMNIST_ROOT / "n-mnist" / "test.zip").is_file(), reason="the N-MNIST test zip is not on this machine")
def test_nmnist_test_split_from_the_publisher_zip(tmp_path):
    ds = ue.datasets.NMNIST(NMNIST_ROOT, split="test", cache=tmp_path)
    assert (len(ds), ds.in_channels, ds.num_classes) == (10_000, 2, 10)
    assert np.bincount(ds.labels).tolist() == [980, 1135, 1032, 1010, 982, 892, 958, 1028, 974, 1009]
    img, label = ds[123]
    path = ds.files[123]
    want = ue.represent(ue.read(path, format="nmnist"), "count_image", geometry=(34, 34))
    assert label == int(Path(path).parent.name) and np.array_equal(img.numpy(), want)
    vox = ue.datasets.NMNIST(NMNIST_ROOT, split="test", representation="voxel_grid", bins=3, cache=tmp_path)
    assert vox[0][0].shape == (3, 34, 34) and vox.files == ds.files


def test_nmnist_takes_a_transform_or_a_representation_not_both(tmp_path):
    with pytest.raises(ValueError, match="not both"):
        ue.datasets.NMNIST(tmp_path, split="test", representation="voxel_grid", transform=len)
    with pytest.raises(ValueError, match="not both"):
        ue.datasets.NMNIST(tmp_path, split="test", transform=len, bins=3)


def test_nmnist_error_names_the_expected_layout(tmp_path):
    (tmp_path / "NMNIST").mkdir()
    with pytest.raises(ValueError) as err:
        ue.datasets.NMNIST(tmp_path, split="train", cache=tmp_path / "cache")
    assert "Expected layout: <root>/n-mnist/train.zip and <root>/n-mnist/test.zip" in str(err.value)
    assert str(tmp_path / "n-mnist" / "train.zip") in str(err.value)


def test_nmnist_bad_zip_keeps_its_own_error(tmp_path):
    (tmp_path / "n-mnist").mkdir()
    (tmp_path / "n-mnist" / "test.zip").write_bytes(b"not the archive")
    with pytest.raises(ValueError, match="md5") as err:
        ue.datasets.NMNIST(tmp_path, split="test", cache=tmp_path / "cache")
    assert "Expected layout" not in str(err.value)


@pytest.mark.skipif(not (NMNIST_ROOT / "n-mnist" / "test.zip").is_file(), reason="the N-MNIST test zip is not on this machine")
def test_nmnist_transform_gets_each_sample_events_and_builds_no_cache(tmp_path):
    ds = ue.datasets.NMNIST(NMNIST_ROOT, split="test", transform=ue.tonic.to_tonic, cache=tmp_path)
    assert len(ds) == 10_000 and ds.tensors is None and not list(tmp_path.glob("nmnist_*.npy"))
    events, label = ds[123]
    want = ue.tonic.to_tonic(ue.read(ds.files[123], format="nmnist"))
    assert label == int(Path(ds.files[123]).parent.name) == ds.labels[123]
    assert events.dtype == want.dtype and np.array_equal(events, want)
    frames, _ = ue.datasets.NMNIST(NMNIST_ROOT, split="test", transform=ue.repr.frames(window_us=3000), cache=tmp_path)[123]
    assert torch.equal(frames, torch.from_numpy(ue.repr.frames(want, window_us=3000, geometry=(34, 34))))


@pytest.mark.skipif(not (NMNIST_ROOT / "n-mnist" / "test.zip").is_file(), reason="the N-MNIST test zip is not on this machine")
def test_nmnist_checks_the_zip_digest_again_only_when_the_zip_changes(tmp_path, monkeypatch):
    from event_vision_sdk import _datasets_torch as dt
    calls, real = [], dt._fetch
    monkeypatch.setattr(dt, "_fetch", lambda *a, **k: calls.append(a) or real(*a, **k))
    first = dt.NMNIST(NMNIST_ROOT, split="test", transform=len, cache=tmp_path)
    second = dt.NMNIST(NMNIST_ROOT, split="test", transform=len, cache=tmp_path)
    assert len(calls) == 1 and first.zip == second.zip and second.files == first.files
    marker = tmp_path / "n-mnist" / "test.verified.json"
    known = json.loads(marker.read_text())
    known["stamp"][2] -= 1
    marker.write_text(json.dumps(known))
    dt.NMNIST(NMNIST_ROOT, split="test", transform=len, cache=tmp_path)
    assert len(calls) == 2
