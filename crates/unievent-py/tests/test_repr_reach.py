import os
import pickle
from pathlib import Path

import numpy as np
import pytest
import event_vision_sdk as ue

tonic = pytest.importorskip("tonic", exc_type=ImportError)
torch = pytest.importorskip("torch")
import tonic.functional as TF
import tonic.transforms as T

import event_vision_sdk.tonic as uetonic
from event_vision_sdk.torch import FileDataset, pad_collate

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


@pytest.mark.parametrize("window_us", [1000, 10_000, 33_333])
@pytest.mark.parametrize("include_incomplete", [False, True])
def test_frames_equal_tonic_to_frame(sample, window_us, include_incomplete):
    events, reference = sample
    ours = ue.repr.frames(events, window_us=window_us, include_incomplete=include_incomplete)
    theirs = T.ToFrame(SENSOR, time_window=window_us, include_incomplete=include_incomplete)(reference.copy())
    assert ours.dtype == np.float32 and ours.shape == theirs.shape
    assert np.array_equal(ours, theirs)
    assert ours.sum() <= len(reference)


def test_frames_start_zero_equal_tonic_start_time_zero(sample):
    events, reference = sample
    ours = ue.repr.frames(events, window_us=5000, start="zero", dtype=np.int16)
    theirs = TF.to_frame_numpy(reference.copy(), SENSOR, time_window=5000, start_time=0)
    assert ours.dtype == np.int16 and np.array_equal(ours, theirs)


def test_frames_transform_pickles_and_returns_tensor():
    events = ue.open(str(nmnist_files(1)[0]), format="nmnist").read()
    transform = pickle.loads(pickle.dumps(ue.repr.frames(window_us=10_000)))
    out = transform(events)
    assert isinstance(out, torch.Tensor)
    assert np.array_equal(out.numpy(), ue.repr.frames(events, window_us=10_000))
    assert np.array_equal(ue.repr.frames(uetonic.to_tonic(events), window_us=10_000, geometry=(34, 34)), out.numpy())


def test_frames_rejects_bad_arguments():
    events = ue.open(str(nmnist_files(1)[0]), format="nmnist").read()
    with pytest.raises(ValueError):
        ue.repr.frames(events, window_us=0)
    with pytest.raises(ValueError):
        ue.repr.frames(events, window_us=10, start="last")
    with pytest.raises(ValueError):
        ue.repr.frames(uetonic.to_tonic(events), window_us=10)
    assert ue.repr.frames(uetonic.to_tonic(events)[:0], window_us=10, geometry=(34, 34)).shape == (0, 2, 34, 34)


@pytest.mark.parametrize("dtype", [np.int32, np.uint16, np.int64])
def test_count_dtype(sample, dtype):
    events, _ = sample
    base = ue.repr.count_image(events)
    ours = ue.repr.count_image(events, dtype=dtype)
    assert base.dtype == np.float32 and ours.dtype == dtype
    assert np.array_equal(ours, base.astype(dtype))
    bins = ue.repr.event_frame_bins(events, bins=4)
    ints = ue.repr.event_frame_bins(events, bins=4, dtype=dtype)
    assert bins.dtype == np.float32 and ints.dtype == dtype and np.array_equal(ints, bins.astype(dtype))
    tensor = ue.repr.count_image(dtype=dtype)(events)
    assert tensor.dtype == torch.from_numpy(np.zeros(0, dtype)).dtype and np.array_equal(tensor.numpy(), ours)


def test_count_dtype_rejected_where_it_does_not_apply():
    with pytest.raises(TypeError):
        ue.repr.Representation("hats", {"dtype": np.int32})
    with pytest.raises(TypeError):
        ue.repr.Representation("voxel_grid", {"dtype": np.int32})


def test_voxel_bins_scale_equals_tonic(sample):
    events, reference = sample
    ours = ue.repr.voxel_grid(events, bins=5, time_scale="bins")
    theirs = T.ToVoxelGrid(SENSOR, n_time_bins=5)(reference.copy())
    assert ours.shape == (5, 34, 34) and theirs.shape == (5, 1, 34, 34)
    assert np.allclose(ours, theirs[:, 0], rtol=0, atol=1e-4)
    assert np.abs(ours - theirs[:, 0]).max() < 1e-4
    factory = ue.repr.voxel_grid(bins=5, time_scale="bins")(events)
    assert np.array_equal(factory.numpy(), ours)


def test_voxel_default_scale_unchanged(sample):
    events, _ = sample
    base = ue.repr.voxel_grid(events, bins=5)
    assert np.array_equal(base, ue.repr.voxel_grid(events, bins=5, time_scale="bins_minus_one"))
    assert not np.array_equal(base, ue.repr.voxel_grid(events, bins=5, time_scale="bins"))


@pytest.mark.parametrize("normalize", ["max_abs", "mean_std"])
def test_voxel_bins_scale_normalize_matches_numpy(sample, normalize):
    events, reference = sample
    raw = T.ToVoxelGrid(SENSOR, n_time_bins=5)(reference.copy())[:, 0].astype(np.float64)
    if normalize == "max_abs":
        want = raw / np.abs(raw).max()
    else:
        nz = raw != 0
        want = raw.copy()
        want[nz] = (raw[nz] - raw[nz].mean()) / raw[nz].std()
    ours = ue.repr.voxel_grid(events, bins=5, time_scale="bins", normalize=normalize)
    assert np.allclose(ours, want, rtol=0, atol=1e-3)


def test_voxel_time_scale_rejects_bad_values():
    events = ue.open(str(nmnist_files(1)[0]), format="nmnist").read()
    with pytest.raises(ValueError):
        ue.repr.voxel_grid(events, time_scale="half")
    with pytest.raises(ValueError):
        ue.repr.voxel_grid(events, interp="nearest", time_scale="bins")


def test_pad_collate_equals_tonic_pad_tensors():
    files = nmnist_files(8)
    frames = [torch.from_numpy(ue.repr.frames(ue.open(str(f), format="nmnist").read(), window_us=20_000)) for f in files]
    frames = [f[: 5 + i] for i, f in enumerate(frames)]
    labels = list(range(len(frames)))
    assert len({f.shape[0] for f in frames}) > 1
    for batch_first in (True, False):
        theirs, their_labels = tonic.collation.PadTensors(batch_first=batch_first)(list(zip(frames, labels)))
        ours, our_labels, lengths = pad_collate(list(zip(frames, labels)), batch_first=batch_first)
        assert ours.shape == theirs.shape and torch.equal(ours, theirs.to(ours.dtype))
        assert torch.equal(our_labels, torch.tensor(labels))
        assert lengths.tolist() == [f.shape[0] for f in frames]


def test_file_dataset_transform_with_pad_collate_equals_tonic():
    files = nmnist_files(6)
    dataset = FileDataset(files, transform=ue.repr.frames(window_us=10_000), labels=list(range(6)), open_kwargs={"format": "nmnist"})
    batch = next(iter(torch.utils.data.DataLoader(dataset, batch_size=6, collate_fn=pad_collate)))
    assert batch["data"].shape[0] == 6 and batch["label"].tolist() == list(range(6))
    for i, path in enumerate(files):
        theirs = T.ToFrame(SENSOR, time_window=10_000)(tonic.io.read_mnist_file(str(path), dtype=TONIC_DTYPE))
        n = int(batch["lengths"][i])
        assert n == len(theirs)
        assert np.array_equal(batch["data"][i, :n].numpy(), theirs)
        assert not batch["data"][i, n:].any()
    with pytest.raises(ValueError):
        FileDataset(files, transform=ue.repr.frames(window_us=10), representation="count_image")
