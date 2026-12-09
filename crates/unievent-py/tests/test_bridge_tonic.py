import os
from pathlib import Path

import numpy as np
import pytest
import event_vision_sdk as ue

tonic = pytest.importorskip("tonic", exc_type=ImportError)
import tonic.transforms as T

import event_vision_sdk.tonic as uetonic
import event_vision_sdk.transforms as uetf

NMNIST = Path(os.environ.get("EVENT_VISION_SDK_NMNIST_DIR") or "/nonexistent")
TONIC_DTYPE = np.dtype([("x", int), ("y", int), ("t", int), ("p", int)])
SENSOR = (34, 34, 2)


def nmnist_files(count=20):
    files = sorted(NMNIST.glob("*/*.bin"))
    if not files:
        pytest.skip(f"no N-MNIST .bin files under {NMNIST}")
    return files[::max(1, len(files) // count)][:count]


@pytest.fixture(params=range(20), ids=lambda i: f"file{i}")
def sample(request):
    path = nmnist_files()[request.param]
    return ue.open(str(path), format="nmnist").read(), tonic.io.read_mnist_file(str(path), dtype=TONIC_DTYPE)


def test_sdk_read_equals_tonic_reader(sample):
    events, reference = sample
    assert events.geometry == (34, 34) and uetonic.sensor_size(events) == SENSOR
    array = uetonic.to_tonic(events)
    assert len(array) == len(reference) > 0
    for field in ("x", "y", "t", "p"):
        assert np.array_equal(array[field], reference[field]), field


@pytest.mark.parametrize("transform", [
    lambda: T.ToFrame(SENSOR, n_time_bins=3),
    lambda: T.ToFrame(SENSOR, time_window=10_000),
    lambda: T.ToVoxelGrid(SENSOR, n_time_bins=5),
    lambda: T.Compose([T.Denoise(filter_time=10_000), T.ToFrame(SENSOR, n_event_bins=4)]),
], ids=["frame_bins", "frame_window", "voxel", "denoise_frame"])
def test_tonic_transforms_on_sdk_events_equal_tonic_pipeline(sample, transform):
    events, reference = sample
    before = events.records.copy()
    ours = uetonic.Apply(transform())(events)
    theirs = transform()(reference.copy())
    assert ours.shape == theirs.shape
    assert np.array_equal(ours, theirs)
    assert np.array_equal(events.records, before)


def test_to_tonic_is_a_read_only_view_and_copy_true_copies():
    events = ue.open(str(nmnist_files(1)[0]), format="nmnist").read()
    before = events.records.copy()
    aliased = uetonic.to_tonic(events)
    assert np.shares_memory(aliased, events.records) and not aliased.flags.writeable
    with pytest.raises(ValueError):
        aliased["t"][0] = 0
    T.ToVoxelGrid(SENSOR, n_time_bins=5)(aliased)
    assert np.array_equal(events.records, before)
    copied = uetonic.to_tonic(events, copy=True)
    assert not np.shares_memory(copied, events.records)
    copied["t"] = 0
    assert np.array_equal(events.records, before)


@pytest.mark.parametrize("transform", [
    lambda: T.ToFrame(SENSOR, time_window=10_000), lambda: T.ToFrame(SENSOR, n_time_bins=3), lambda: T.ToFrame(SENSOR, event_count=500),
    lambda: T.ToVoxelGrid(SENSOR, n_time_bins=5), lambda: T.ToTimesurface(SENSOR, dt=10_000, tau=30_000), lambda: T.ToImage(SENSOR),
    lambda: T.ToAveragedTimesurface(SENSOR), lambda: T.Denoise(filter_time=10_000), lambda: T.Decimation(2), lambda: T.DropEvent(0.3),
    lambda: T.RandomFlipLR(SENSOR, p=1.0), lambda: T.RandomFlipUD(SENSOR, p=1.0), lambda: T.RefractoryPeriod(1000), lambda: T.TimeJitter(10),
    lambda: T.SpatialJitter(SENSOR, 1, 1), lambda: T.CenterCrop(SENSOR, (20, 20)), lambda: T.Downsample(spatial_factor=0.5),
    lambda: T.TimeSkew(1.1), lambda: T.MergePolarities(), lambda: T.NumpyAsType(int),
])
def test_tonic_transforms_accept_the_read_only_view(transform):
    events = ue.open(str(nmnist_files(1)[0]), format="nmnist").read()
    before = events.records.copy()
    transform()(uetonic.to_tonic(events))
    assert np.array_equal(events.records, before)


@pytest.mark.parametrize("ours, theirs", [
    (lambda: uetf.FlipX(p=1.0), lambda: T.RandomFlipLR(SENSOR, p=1.0)),
    (lambda: uetf.FlipY(p=1.0), lambda: T.RandomFlipUD(SENSOR, p=1.0)),
], ids=["flip_x", "flip_y"])
def test_sdk_transform_inside_tonic_compose_equals_tonic_transform(sample, ours, theirs):
    _, reference = sample
    frame = T.ToFrame(SENSOR, n_time_bins=3)
    mixed = T.Compose([uetonic.Transform(ours(), sensor_size=SENSOR), frame])
    pure = T.Compose([theirs(), frame])
    out = mixed(reference.copy())
    assert np.array_equal(out, pure(reference.copy()))


def test_sdk_transform_keeps_tonic_dtype_and_round_trips(sample):
    _, reference = sample
    out = uetonic.Transform(uetf.Compose([uetf.FlipX(p=1.0), uetf.FlipX(p=1.0)]), sensor_size=SENSOR)(reference.copy())
    assert out.dtype == reference.dtype
    assert np.array_equal(out, reference)
    back = uetonic.from_tonic(reference, sensor_size=SENSOR)
    assert back.geometry == (34, 34) and len(back) == len(reference)
    assert np.array_equal(np.asarray(back.t), reference["t"])
