import pathlib

import numpy as np
import pytest

import event_vision_sdk as ue
from event_vision_sdk import agent
from event_vision_sdk import repr as R

RAW = str(pathlib.Path(__file__).resolve().parents[2] / "unievent-backend-genx320" / "fixtures" / "hand_wave2_slice.raw")
CANONICAL = ["count_image", "event_frame_bins", "hats", "time_surface", "voxel_grid"]


@pytest.fixture(scope="module")
def ev():
    return ue.read(RAW)


def test_one_table_names_every_kind():
    assert sorted(set(R.KINDS.values())) == CANONICAL
    assert all(R.KINDS[k] == k for k in CANONICAL)
    assert agent.KINDS == R.KINDS
    assert {k: R.kind(k) for k in ("voxel", "event_count", "frame", "count", "timesurface")} == {
        "voxel": "voxel_grid", "event_count": "count_image", "frame": "count_image", "count": "count_image", "timesurface": "time_surface"}


@pytest.mark.parametrize("old,new", [("voxel", "voxel_grid"), ("event_count", "count_image"), ("frame", "count_image"), ("timesurface", "time_surface")])
def test_represent_takes_the_canonical_name_and_keeps_the_old_one(ev, old, new):
    np.testing.assert_array_equal(ue.represent(ev, old), ue.represent(ev, new))


def test_represent_and_repr_give_the_same_tensor_for_each_kind(ev):
    np.testing.assert_array_equal(ue.represent(ev, "voxel_grid", bins=3), R.voxel_grid(ev, bins=3))
    np.testing.assert_array_equal(ue.represent(ev, "count_image"), R.count_image(ev))
    np.testing.assert_array_equal(ue.represent(ev, "time_surface", tau_us=5000), R.time_surface(ev, tau_us=5000))
    np.testing.assert_array_equal(ue.represent(ev, "hats", cell=8), R.hats(ev, cell=8))
    np.testing.assert_array_equal(ue.represent(ev, "event_frame_bins", bins=4), R.event_frame_bins(ev, bins=4))


def test_event_frame_bins_is_the_nearest_split_voxel_with_bins_first(ev):
    v = ue.represent(ev, "voxel_grid", bins=4, interp="nearest", polarity="split")
    f = ue.represent(ev, "event_frame_bins", bins=4)
    assert f.shape == (4, 2, 320, 320) and f.flags.c_contiguous
    np.testing.assert_array_equal(f, v.transpose(1, 0, 2, 3))
    assert ue.represent(ev, "event_frame_bins").shape[0] == 10


def test_unknown_kind_and_keyword_name_the_vocabulary(ev):
    with pytest.raises(ValueError, match="'count_image', 'time_surface', 'voxel_grid', 'event_frame_bins' or 'hats'"):
        ue.represent(ev, "voxels")
    with pytest.raises(TypeError, match=r"represent\('hats'\) got an unexpected keyword argument 'bins'"):
        ue.represent(ev, "hats", bins=2)
    with pytest.raises(ValueError, match="voxel_grid"):
        R.kind("voxels")


def test_factories_use_the_same_names():
    assert R.voxel_grid(bins=3).kind == "voxel_grid"
    assert R.voxel(bins=3).kind == "voxel_grid"
    assert R.event_count().kind == "count_image"
    assert R.Representation("voxel", {}).kind == "voxel_grid"
    assert R.hats().kind == "hats" and R.event_frame_bins(bins=2).kind == "event_frame_bins"
    assert R.voxel_grid(bins=3).params == {"bins": 3, "interp": "bilinear", "polarity": "signed"}


def test_factory_transforms_match_the_eager_call(ev):
    torch = pytest.importorskip("torch")
    for t, eager in [(R.voxel_grid(bins=3), R.voxel_grid(ev, bins=3)), (R.event_frame_bins(bins=2), R.event_frame_bins(ev, bins=2)),
                     (R.count_image(), R.count_image(ev)), (R.hats(cell=8), R.hats(ev, cell=8))]:
        out = t(ev)
        assert isinstance(out, torch.Tensor)
        np.testing.assert_array_equal(out.numpy(), eager)


def test_recording_represent_takes_the_canonical_names():
    rec = ue.open(RAW)
    np.testing.assert_array_equal(rec.represent("voxel_grid", bins=2), ue.represent(ue.read(RAW), "voxel", bins=2))
    with pytest.raises(ValueError, match=r"represent\(recording.read\(\), 'hats'\)"):
        ue.open(RAW).represent("hats")
