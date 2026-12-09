"""openevent.compat.tonic against Tonic 1.7: same outputs bit for bit, and it runs with Tonic absent."""
import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest

import event_vision_sdk as ue
from event_vision_sdk.compat import tonic as ct

DTYPE = np.dtype([("x", int), ("y", int), ("t", int), ("p", int)])
SENSOR = (34, 26, 2)


@pytest.fixture(scope="module")
def tonic():
    real = pytest.importorskip("tonic")
    assert real.__file__ != ct.__file__ and real.__version__ == "1.7.0"
    return real


def synthetic(n=4000, seed=0, sensor=SENSOR, dtype=DTYPE):
    rng = np.random.default_rng(seed)
    ev = np.zeros(n, dtype)
    ev["x"] = rng.integers(0, sensor[0], n)
    ev["y"] = rng.integers(0, sensor[1], n)
    ev["t"] = np.sort(rng.integers(0, 200_000, n))
    ev["p"] = rng.integers(0, 2, n)
    return ev


def recorded():
    ev = ue.open(ue.sample_evt3_path()).read()
    out = np.zeros(len(ev), DTYPE)
    for k in "xytp":
        out[k] = ev[k]
    return out[:30000], (304, 240, 2)


def same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    assert a.dtype == b.dtype and a.shape == b.shape, (a.dtype, b.dtype, a.shape, b.shape)
    if a.dtype.names:
        for k in a.dtype.names:
            np.testing.assert_array_equal(a[k], b[k])
    else:
        np.testing.assert_array_equal(a, b)


def run_both(tonic, make, events, seed=7):
    np.random.seed(seed)
    want = make(tonic.transforms)(events.copy())
    np.random.seed(seed)
    got = make(ct.transforms)(events.copy())
    return want, got


DETERMINISTIC = {
    "frame_time": lambda T, s: T.ToFrame(sensor_size=s, time_window=20000),
    "frame_time_overlap": lambda T, s: T.ToFrame(sensor_size=s, time_window=20000, overlap=5000, include_incomplete=True),
    "frame_count": lambda T, s: T.ToFrame(sensor_size=s, event_count=700, overlap=100, include_incomplete=True),
    "frame_time_bins": lambda T, s: T.ToFrame(sensor_size=s, n_time_bins=7, overlap=0.25),
    "frame_event_bins": lambda T, s: T.ToFrame(sensor_size=s, n_event_bins=5, overlap=0.1),
    "frame_bounds": lambda T, s: T.ToFrame(sensor_size=s, time_window=15000, start_time=-5000, end_time=230000),
    "image": lambda T, s: T.ToImage(sensor_size=s),
    "voxel": lambda T, s: T.ToVoxelGrid(sensor_size=s, n_time_bins=6),
    "timesurface": lambda T, s: T.ToTimesurface(sensor_size=s, dt=25000, tau=30000),
    "denoise": lambda T, s: T.Denoise(filter_time=3000),
    "refractory": lambda T, s: T.RefractoryPeriod(delta=4000),
    "decimation": lambda T, s: T.Decimation(n=3),
    "center_crop": lambda T, s: T.CenterCrop(sensor_size=s, size=(20, 16)),
    "crop_time": lambda T, s: T.CropTime(min=10000, max=150000),
    "downsample": lambda T, s: T.Downsample(time_factor=0.001, spatial_factor=0.5),
    "downsample_target": lambda T, s: T.Downsample(sensor_size=s, target_size=(s[0] // 3, s[1] // 2)),
    "merge": lambda T, s: T.MergePolarities(),
    "align": lambda T, s: T.TimeAlignment(),
    "hot_pixels": lambda T, s: T.DropPixel(hot_pixel_frequency=40),
    "drop_pixels": lambda T, s: T.DropPixel(coordinates=[(1, 2), (3, 4), (5, 5), (0, 0)]),
    "as_type": lambda T, s: T.NumpyAsType(int),
    "compose": lambda T, s: T.Compose([T.Denoise(filter_time=5000), T.ToFrame(sensor_size=s, n_time_bins=4)]),
    "averaged_ts": lambda T, s: T.ToAveragedTimesurface(sensor_size=s, surface_size=3, cell_size=6, time_window=20000, tau=5000),
    "averaged_ts_lin": lambda T, s: T.ToAveragedTimesurface(sensor_size=s, surface_size=5, cell_size=9, time_window=8000, tau=3000, decay="lin"),
}

RANDOM = {
    "drop_event": lambda T, s: T.DropEvent(p=0.3),
    "drop_event_range": lambda T, s: T.DropEvent(p=(0.1, 0.6)),
    "drop_time": lambda T, s: T.DropEventByTime(duration_ratio=0.3),
    "drop_time_range": lambda T, s: T.DropEventByTime(duration_ratio=(0.1, 0.5)),
    "drop_area": lambda T, s: T.DropEventByArea(sensor_size=s, area_ratio=0.3),
    "drop_area_range": lambda T, s: T.DropEventByArea(sensor_size=s, area_ratio=(0.1, 0.5)),
    "event_drop": lambda T, s: T.EventDrop(sensor_size=s),
    "random_crop": lambda T, s: T.RandomCrop(sensor_size=s, target_size=(s[0] // 2, s[1] // 2)),
    "random_drop_pixel": lambda T, s: T.RandomDropPixel(p=0.2, sensor_size=s),
    "flip_polarity": lambda T, s: T.RandomFlipPolarity(p=0.9),
    "flip_lr": lambda T, s: T.RandomFlipLR(sensor_size=s, p=0.9),
    "flip_ud": lambda T, s: T.RandomFlipUD(sensor_size=s, p=0.9),
    "time_reversal": lambda T, s: T.RandomTimeReversal(p=0.9),
    "refractory_range": lambda T, s: T.RefractoryPeriod(delta=(1000, 9000)),
    "spatial_jitter": lambda T, s: T.SpatialJitter(sensor_size=s, var_x=2, var_y=1.5, sigma_xy=0.3, clip_outliers=True),
    "time_jitter": lambda T, s: T.TimeJitter(std=200, clip_negative=True, sort_timestamps=True),
    "time_skew": lambda T, s: T.TimeSkew(coefficient=(0.8, 1.2), offset=(0, 150)),
    "uniform_noise": lambda T, s: T.UniformNoise(sensor_size=s, n=(100, 400)),
}


@pytest.mark.parametrize("name", sorted(DETERMINISTIC))
@pytest.mark.parametrize("source", ["synthetic", "recorded"])
def test_deterministic_transforms_match_tonic(tonic, name, source):
    events, sensor = (synthetic(), SENSOR) if source == "synthetic" else recorded()
    if name.startswith("averaged_ts") and source == "recorded":
        events = events[:3000]
    want, got = run_both(tonic, lambda T: DETERMINISTIC[name](T, sensor), events)
    same(want, got)


@pytest.mark.parametrize("name", sorted(RANDOM))
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_seeded_random_transforms_match_tonic(tonic, name, seed):
    want, got = run_both(tonic, lambda T: RANDOM[name](T, SENSOR), synthetic(seed=seed), seed=seed)
    same(want, got)


def test_unsorted_and_one_dimensional_inputs_match_tonic(tonic):
    ev = synthetic(seed=5)
    shuffled = ev[np.random.default_rng(1).permutation(len(ev))]
    for make in (lambda T: T.Denoise(filter_time=8000), lambda T: T.RefractoryPeriod(delta=2000), lambda T: T.Decimation(n=2)):
        same(*run_both(tonic, make, shuffled))
    audio = np.zeros(3000, np.dtype([("x", int), ("t", int), ("p", int)]))
    rng = np.random.default_rng(3)
    audio["x"], audio["t"], audio["p"] = rng.integers(0, 70, 3000), np.sort(rng.integers(0, 10**6, 3000)), 0
    same(*run_both(tonic, lambda T: T.ToFrame(sensor_size=(70, 1, 1), time_window=50000), audio))
    same(*run_both(tonic, lambda T: T.Decimation(n=4), audio))


def test_bina_rep_and_event_downsampling_match_tonic(tonic):
    ev = synthetic(seed=4)
    frames = tonic.transforms.ToFrame(sensor_size=SENSOR, n_time_bins=8)(ev.copy())
    same(tonic.transforms.ToBinaRep(n_frames=2, n_bits=4)(frames), ct.transforms.ToBinaRep(n_frames=2, n_bits=4)(frames))
    small = ev[:600].copy()
    small["t"] = small["t"] // 10
    for method, extra in (("integrator", {}), ("differentiator", {"differentiator_time_bins": 2})):
        kw = dict(sensor_size=SENSOR, target_size=(17, 13), dt=0.5, downsampling_method=method, noise_threshold=1, **extra)
        same(tonic.transforms.EventDownsampling(**kw)(small.copy()), ct.transforms.EventDownsampling(**kw)(small.copy()))


def test_raster_transforms_and_targets_match_tonic(tonic):
    frames = tonic.transforms.ToFrame(sensor_size=SENSOR, n_time_bins=4)(synthetic(seed=6))
    same(*run_both(tonic, lambda T: T.DropPixel(hot_pixel_frequency=30), frames.astype(np.int64)))
    same(*run_both(tonic, lambda T: T.RandomDropPixel(p=0.3), frames.copy(), seed=3))
    same(*run_both(tonic, lambda T: T.RandomTimeReversal(p=1.0), frames.copy()))
    same(tonic.transforms.Repeat(3)(np.arange(4)), ct.transforms.Repeat(3)(np.arange(4)))
    same(tonic.transforms.ToOneHotEncoding(5)(np.array([0, 3])), ct.transforms.ToOneHotEncoding(5)(np.array([0, 3])))


def test_empty_inputs_match_tonic(tonic):
    empty = np.zeros(0, DTYPE)
    for make in (lambda T: T.ToFrame(sensor_size=SENSOR, time_window=1000), lambda T: T.ToFrame(sensor_size=SENSOR, n_time_bins=3),
                 lambda T: T.DropPixel(coordinates=[(1, 1)]), lambda T: T.UniformNoise(sensor_size=SENSOR, n=5)):
        same(*run_both(tonic, make, empty))


SLICERS = {
    "time": lambda S: S.SliceByTime(time_window=17000, overlap=3000, include_incomplete=True),
    "time_bounds": lambda S: S.SliceByTime(time_window=25000, start_time=1000, end_time=150000),
    "time_bins": lambda S: S.SliceByTimeBins(bin_count=6, overlap=0.2),
    "event_count": lambda S: S.SliceByEventCount(event_count=333, overlap=33, include_incomplete=True),
    "event_bins": lambda S: S.SliceByEventBins(bin_count=7, overlap=0.1),
    "indices": lambda S: S.SliceAtIndices(start_indices=np.array([0, 10, 500]), end_indices=np.array([5, 400, 3999])),
    "timepoints": lambda S: S.SliceAtTimePoints(start_tw=np.array([0, 50000]), end_tw=np.array([40000, 190000])),
}


@pytest.mark.parametrize("name", sorted(SLICERS))
def test_slicers_match_tonic(tonic, name):
    ev = synthetic(seed=8)
    want_meta = SLICERS[name](tonic.slicers).get_slice_metadata(ev, 3)
    got_meta = SLICERS[name](ct.slicers).get_slice_metadata(ev, 3)
    same(np.asarray(want_meta), np.asarray(got_meta))
    want, wt = SLICERS[name](tonic.slicers).slice(ev, 3)
    got, gt = SLICERS[name](ct.slicers).slice(ev, 3)
    assert wt == gt and len(want) == len(got)
    for a, b in zip(want, got):
        same(a, b)
    assert isinstance(SLICERS[name](ct.slicers), ct.slicers.Slicer)


def mnist_bytes(ev, overflow_every=700):
    rows = []
    for i, e in enumerate(ev):
        if i and i % overflow_every == 0:
            rows.append([0, 240, 0, 0, 0])
        t = int(e["t"]) & 0x7FFFFF
        rows.append([int(e["x"]), int(e["y"]), (int(e["p"]) << 7) | (t >> 16), (t >> 8) & 255, t & 255])
    return np.asarray(rows, np.uint8).tobytes()


def test_mnist_reader_matches_tonic(tonic, tmp_path):
    ev = synthetic(n=5000, seed=9, sensor=(34, 34, 2))
    ev["t"] = np.sort(np.random.default_rng(2).integers(0, 8000, len(ev)))
    path = tmp_path / "00002.bin"
    path.write_bytes(mnist_bytes(ev))
    for dtype in (DTYPE, tonic.io.events_struct):
        same(tonic.io.read_mnist_file(str(path), dtype=dtype), ct.io.read_mnist_file(str(path), dtype=dtype))
    with open(path, "rb") as a, open(path, "rb") as b:
        same(tonic.io.read_mnist_file(a, dtype=DTYPE, is_stream=True), ct.io.read_mnist_file(b, dtype=DTYPE, is_stream=True))


def test_pad_tensors_matches_tonic(tonic):
    torch = pytest.importorskip("torch", exc_type=ImportError)
    batch = [(np.ones((3, 2, 4, 4), np.float32), 1), (np.ones((5, 2, 4, 4), np.float32), 0)]
    for first in (True, False):
        a = tonic.collation.PadTensors(batch_first=first)(batch)
        b = ct.collation.PadTensors(batch_first=first)(batch)
        assert all(torch.equal(x, y) for x, y in zip(a, b))


def test_public_names_cover_tonic(tonic):
    for module in ("transforms", "slicers", "io", "collation"):
        theirs = {n for n in dir(getattr(tonic, module)) if not n.startswith("_") and n[0].isupper() or n.startswith(("slice_", "read_"))}
        ours = set(dir(getattr(ct, module)))
        assert not {n for n in theirs if n not in ("Any", "BinaryIO", "Protocol", "Callable", "Iterable")} - ours, module
    functional = {n for n in tonic.functional.__all__ if hasattr(tonic.functional, n)}
    assert functional <= set(ct.functional.__all__)
    for name in ("Dataset", "SlicedDataset", "MemoryCachedDataset", "DiskCachedDataset", "Aug_DiskCachedDataset", "CachedDataset"):
        assert hasattr(ct, name)
    assert {"NMNIST", "NCALTECH101", "DVSGesture", "POKERDVS", "CIFAR10DVS", "DSEC"} <= set(dir(ct.datasets))
    assert {n for n in ("DVSGesture", "POKERDVS", "CIFAR10DVS", "DSEC") if hasattr(tonic.datasets, n)} <= set(ct.datasets.__all__)


def make_nmnist(root, per_class=2):
    rng = np.random.default_rng(0)
    expected = []
    for label in range(10):
        folder = root / "NMNIST" / "Train" / str(label)
        folder.mkdir(parents=True)
        for k in range(per_class):
            ev = synthetic(n=300 + k, seed=label * 10 + k, sensor=(34, 34, 2))
            ev["t"] = np.sort(rng.integers(0, 300_000, len(ev)))
            (folder / f"{k:05d}.bin").write_bytes(mnist_bytes(ev))
            expected.append(label)
    return expected


def test_nmnist_and_ncaltech_read_the_publisher_layout(tmp_path):
    labels = make_nmnist(tmp_path)
    ds = ct.datasets.NMNIST(save_to=str(tmp_path), train=True, transform=ct.transforms.ToFrame(sensor_size=ct.datasets.NMNIST.sensor_size, n_time_bins=3))
    assert len(ds) == 20 and ds.targets == labels
    frames, target = ds[5]
    assert frames.shape == (3, 2, 34, 34) and target == labels[5]
    raw = ct.io.read_mnist_file(ds.data[5], dtype=ct.datasets.NMNIST.dtype)
    binned = sum(len(s) for s in ct.slicers.SliceByTimeBins(bin_count=3).slice(raw, 0)[0])
    assert frames.sum() == binned and len(raw) - binned <= 3
    stable = ct.datasets.NMNIST(save_to=str(tmp_path), first_saccade_only=True, stabilize=True)
    ev, _ = stable[0]
    assert len(ev) and ev["t"].max() < 1e5 and ev["x"].min() >= 0 and ev["x"].max() <= 33
    for name in ("Faces_easy", "anchor"):
        folder = tmp_path / "NCALTECH101" / "Caltech101" / name
        folder.mkdir(parents=True)
        ev = synthetic(n=500, seed=len(name), sensor=(200, 150, 2))
        ev["x"] += 10
        ev["y"] += 5
        ev["t"] %= 8000
        ev["t"].sort()
        (folder / "image_0001.bin").write_bytes(mnist_bytes(ev))
    cal = ct.datasets.NCALTECH101(save_to=str(tmp_path))
    assert cal.targets == ["Faces_easy", "anchor"]
    ev, target = cal[1]
    assert target == "anchor" and ev["x"].min() == 0 and ev["y"].min() == 0
    with pytest.raises(FileNotFoundError):
        ct.datasets.NMNIST(save_to=str(tmp_path), train=False)


def test_sliced_and_cached_datasets(tmp_path):
    make_nmnist(tmp_path, per_class=1)
    ds = ct.datasets.NMNIST(save_to=str(tmp_path))
    sliced = ct.SlicedDataset(ds, ct.slicers.SliceByTime(time_window=50000), metadata_path=str(tmp_path / "meta"))
    again = ct.SlicedDataset(ds, ct.slicers.SliceByTime(time_window=50000), metadata_path=str(tmp_path / "meta"))
    assert len(sliced) == len(again) > len(ds)
    a, ta = sliced[3]
    b, tb = again[3]
    same(a, b)
    assert ta == tb
    memory = ct.MemoryCachedDataset(ds, transform=ct.transforms.ToImage(sensor_size=(34, 34, 2)))
    assert memory[2][0].shape == (2, 34, 34) and 2 in memory.samples_dict
    disk = ct.DiskCachedDataset(ds, cache_path=str(tmp_path / "cache"))
    first, t1 = disk[4]
    cached, t2 = disk[4]
    same(first, cached)
    assert int(t1) == int(t2) == ds.targets[4]
    zero, _ = disk[0]
    reopened = ct.DiskCachedDataset(None, cache_path=str(tmp_path / "cache"))
    assert len(reopened) == 2
    same(reopened[0][0], zero)
    with pytest.raises(IndexError, match="only has 2 items"):
        reopened[4]


def test_disk_cache_reopened_without_a_dataset_matches_tonic(tonic, tmp_path):
    make_nmnist(tmp_path, per_class=1)
    ds = ct.datasets.NMNIST(save_to=str(tmp_path))
    for module, name in ((tonic, "theirs"), (ct, "ours")):
        path = str(tmp_path / name)
        module.DiskCachedDataset(ds, cache_path=path)[0]
        module.DiskCachedDataset(ds, cache_path=path)[1]
        reopened = module.DiskCachedDataset(None, cache_path=path)
        assert len(reopened) == 2
        with pytest.raises(IndexError):
            reopened[2]


def test_time_bins_drop_the_events_tonic_drops(tonic):
    raw = synthetic(n=301, seed=3)
    for bins in (2, 3, 7):
        want = tonic.transforms.ToFrame(sensor_size=SENSOR, n_time_bins=bins)(raw.copy())
        got = ct.transforms.ToFrame(sensor_size=SENSOR, n_time_bins=bins)(raw.copy())
        same(want, got)
        assert got.sum() < len(raw)


def test_sdk_events_round_trip_through_tonic_arrays():
    ev = ue.open(ue.sample_evt3_path()).read()
    arr = ct.from_events(ev, dtype=DTYPE)
    back = ct.to_events(arr, sensor_size=(304, 240, 2))
    np.testing.assert_array_equal(back.t, ev.t)
    frames = ct.transforms.ToFrame(sensor_size=(304, 240, 2), n_time_bins=2)(arr)
    assert frames.sum() == sum(len(s) for s in ct.slicers.SliceByTimeBins(bin_count=2).slice(arr, 0)[0]) >= len(ev) - 2


def test_runs_with_tonic_absent():
    code = textwrap.dedent("""
        import sys
        sys.modules["tonic"] = None
        import numpy as np
        import openevent
        import openevent.compat.tonic as tonic
        from openevent.compat.tonic.transforms import Compose, Denoise, ToFrame
        ev = tonic.from_events(openevent.open(openevent.sample_evt3_path()).read(), dtype=[("x", int), ("y", int), ("t", int), ("p", int)])
        frames = Compose([Denoise(filter_time=10000), ToFrame(sensor_size=(304, 240, 2), n_time_bins=3)])(ev)
        assert frames.shape == (3, 2, 240, 304) and 0 < frames.sum() <= len(ev)
        assert "tonic" not in {m.split(".")[0] for m in sys.modules if sys.modules[m] is not None}
        print("ok")
    """)
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=120)
    assert out.returncode == 0 and out.stdout.strip() == "ok", out.stderr


def gesture_tree(root, n_files=100):
    rng = np.random.default_rng(11)
    folder = root / "DVSGesture" / "ibmGestureTrain"
    for k in range(n_files):
        light = "fluorescent" if k % 2 else "led"
        sub = folder / f"user{k // 11 + 1:02d}_{light}"
        sub.mkdir(parents=True, exist_ok=True)
        n = 200 + k
        a = np.stack([rng.integers(0, 128, n), rng.integers(0, 128, n), rng.integers(0, 2, n), np.sort(rng.integers(0, 6000, n))], 1).astype(np.float64)
        np.save(sub / f"{k % 11}.npy", a)
    (root / "DVSGesture" / "ibmGestureTrain.tar.gz").write_bytes(b"")


def poker_tree(root, per_class=5):
    rng = np.random.default_rng(12)
    for cls in ("cl", "he", "di", "sp"):
        sub = root / "POKERDVS" / "pips_train" / cls
        sub.mkdir(parents=True)
        for k in range(per_class):
            n = 50 + k
            np.save(sub / f"{cls}_{k}.npy", np.stack([np.sort(rng.integers(0, 9000, n)), rng.integers(0, 35, n), rng.integers(0, 35, n), rng.integers(0, 2, n)], 1))
    (root / "POKERDVS" / "pips_train.tar.gz").write_bytes(b"")


@pytest.mark.parametrize("name", ["DVSGesture", "POKERDVS"])
def test_more_datasets_match_tonic(tonic, tmp_path, name):
    (gesture_tree if name == "DVSGesture" else poker_tree)(tmp_path)
    theirs = getattr(tonic.datasets, name)(save_to=str(tmp_path), train=True)
    ours = getattr(ct.datasets, name)(save_to=str(tmp_path), train=True)
    assert len(ours) == len(theirs) > 0 and list(ours.targets) == list(theirs.targets)
    assert ours.sensor_size == theirs.sensor_size and ours.dtype == theirs.dtype
    for i in (0, len(ours) // 2, len(ours) - 1):
        a, ta = theirs[i]
        b, tb = ours[i]
        same(a, b)
        assert ta == tb
    if name == "DVSGesture":
        assert ours.users == theirs.users and ours.lighting == theirs.lighting


def test_cifar10dvs_ncars_and_detection_datasets(tmp_path):
    rng = np.random.default_rng(13)

    def ev(n, w, h):
        a = np.zeros(n, ue.EVENT_DTYPE)
        a["x"], a["y"], a["p"], a["t"] = rng.integers(0, w, n), rng.integers(0, h, n), rng.integers(0, 2, n), np.sort(rng.integers(0, 90000, n))
        return a

    for cls in ("airplane", "truck"):
        (tmp_path / "CIFAR10DVS" / cls).mkdir(parents=True)
        ue.write(str(tmp_path / "CIFAR10DVS" / cls / f"{cls}_0.aedat4"), ue.Events.from_records(ev(300, 128, 128), (128, 128)))
    cifar = ct.datasets.CIFAR10DVS(save_to=str(tmp_path))
    assert cifar.targets == [0, 9]
    events, target = cifar[1]
    assert events.dtype.names == ("t", "x", "y", "p") and len(events) == 300 and target == 9

    for cls in ("background", "cars"):
        (tmp_path / "NCARS" / "n-cars_train" / cls).mkdir(parents=True)
        ue.write_dat(str(tmp_path / "NCARS" / "n-cars_train" / cls / "obj_0_td.dat"), ev(150, 120, 100), geometry=(120, 100))
    cars = ct.datasets.NCARS(save_to=str(tmp_path))
    assert cars.targets == [0, 1] and len(cars[1][0]) == 150

    for cls, size in ((ct.datasets.Gen1, (304, 240)), (ct.datasets.Prophesee1Mpx, (1280, 720))):
        folder = tmp_path / cls.__name__ / "val"
        folder.mkdir(parents=True)
        a = ev(400, *size)
        ue.write_dat(str(folder / "rec_td.dat"), a, geometry=size)
        np.save(folder / "rec_bbox.npy", np.zeros(2, [("t", "<u8"), ("x", "<f4")]))
        ds = cls(save_to=str(tmp_path), split="val")
        events, boxes = ds[0]
        assert len(ds) == 1 and len(boxes) == 2 and cls.sensor_size[:2] == size
        np.testing.assert_array_equal(events["t"], a["t"])
        with pytest.raises(ValueError):
            cls(save_to=str(tmp_path), split="nope")


def test_dsec_reads_tonic_folders_and_publisher_zips(tmp_path, monkeypatch):
    h5py = pytest.importorskip("h5py")
    import zipfile
    monkeypatch.setenv("OPENEVENT_CACHE", str(tmp_path / "cache"))
    rng = np.random.default_rng(14)
    n = 1000
    cols = dict(x=rng.integers(0, 640, n).astype(np.uint16), y=rng.integers(0, 480, n).astype(np.uint16),
                p=rng.integers(0, 2, n).astype(np.uint8), t=np.sort(rng.integers(0, 50000, n)).astype(np.uint32))
    h5 = tmp_path / "events.h5"
    with h5py.File(h5, "w") as f:
        for k, v in cols.items():
            f.create_dataset(f"events/{k}", data=v)
        f.create_dataset("t_offset", data=np.int64(77))
        f.create_dataset("ms_to_idx", data=np.searchsorted(cols["t"], np.arange(51) * 1000).astype(np.uint64))
    tonic_layout = tmp_path / "DSEC" / "zurich_city_00_a" / "events_left"
    tonic_layout.mkdir(parents=True)
    (tonic_layout / "events.h5").write_bytes(h5.read_bytes())
    with zipfile.ZipFile(tmp_path / "DSEC" / "thun_00_a_events_left.zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.write(h5, "events.h5")
    ds = ct.datasets.DSEC(save_to=str(tmp_path), split=["thun_00_a", "zurich_city_00_a"])
    assert len(ds) == 2
    for i in range(2):
        data, targets = ds[i]
        arr = data[0]["events_left"]
        assert arr.dtype == ct.datasets.DSEC.dtype and targets == []
        np.testing.assert_array_equal(arr["t"], cols["t"].astype(np.int64) + 77)
        np.testing.assert_array_equal(arr["x"], cols["x"])
        assert len(data[0]["ms_to_idx"]) == 51


def test_to_dlpack_hands_frames_and_events_to_torch():
    torch = pytest.importorskip("torch", exc_type=ImportError)
    ev = synthetic(seed=15)
    frames = ct.transforms.ToFrame(sensor_size=SENSOR, n_time_bins=4)(ev)
    out = ct.transforms.ToDLPack()(frames)
    tensor = torch.from_dlpack(out)
    assert tensor.data_ptr() == out.__array_interface__["data"][0] and torch.equal(tensor, torch.as_tensor(frames))
    cols = ct.transforms.ToDLPack(sensor_size=SENSOR)(ev)
    tx = torch.from_dlpack(cols.x)
    assert tx.data_ptr() == cols.x.data_ptr
    np.testing.assert_array_equal(tx.numpy(), ev["x"])
    np.testing.assert_array_equal(cols.to_torch()["t"].numpy(), ev["t"])
    packed = torch.from_dlpack(cols)
    assert tuple(packed.shape) == (len(ev), 4)
    composed = ct.transforms.Compose([ct.transforms.Denoise(filter_time=5000), ct.transforms.ToDLPack(sensor_size=SENSOR)])(ev)
    assert composed.n == len(ct.transforms.Denoise(filter_time=5000)(ev))


def test_new_names_import_with_tonic_absent():
    code = textwrap.dedent("""
        import sys
        sys.modules["tonic"] = None
        from openevent.compat.tonic.datasets import CIFAR10DVS, DSEC, DVSGesture, Gen1, NCARS, POKERDVS, Prophesee1Mpx
        from openevent.compat.tonic.transforms import ToDLPack
        import openevent.compat.tonic as t
        assert t.datasets.Gen1 is Gen1 and t.transforms.ToDLPack is ToDLPack
        print("ok")
    """)
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=120)
    assert out.returncode == 0 and out.stdout.strip() == "ok", out.stderr
