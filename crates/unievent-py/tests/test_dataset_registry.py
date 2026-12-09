import numpy as np
import pytest

import event_vision_sdk as ue


def test_the_registry_lists_n_mnist_and_gen1():
    assert {"n-mnist/train", "n-mnist/test", "gen1/test"} <= set(ue.datasets.names())


def test_a_missing_split_needs_an_explicit_download(tmp_path):
    with pytest.raises(ValueError, match="download=True"):
        ue.datasets.fetch("n-mnist", "test", root=tmp_path)
    assert not any(tmp_path.iterdir())


def test_a_corrupt_local_copy_is_refused(tmp_path):
    (tmp_path / "n-mnist").mkdir()
    (tmp_path / "n-mnist" / "test.zip").write_bytes(b"not the archive")
    with pytest.raises(ValueError, match="md5 .* but n-mnist/test is 69ca8762b2fe404d9b9bad1103e97832"):
        ue.datasets.fetch("n-mnist", "test", root=tmp_path, download=True)


def test_gen1_points_to_its_publisher(tmp_path):
    with pytest.raises(ValueError, match="prophesee.ai"):
        ue.datasets.fetch("gen1", "test", root=tmp_path, download=True)


NEW = {
    "n-caltech101/all", "n-caltech101/annotations", "dvs-gesture/train", "dvs-gesture/test", "cifar10-dvs/ship", "cifar10-dvs/airplane",
    "n-imagenet-mini/train", "n-imagenet-mini/val", "n-imagenet-mini/lists", "ecd/urban", "ecd/slider_depth", "mvsec/indoor_flying4", "mvsec/outdoor_day2_gt",
    "fred/train", "fred/test", "dsec/thun_00_a", "dsec/thun_01_a", "m3ed/car_urban_night_penno_small_loop_darker", "ev-imo/eval_box_npz",
    "etram/annotations", "etram/ego", "etram/raw-val", "etram/hdf5-test", "n-cars/all", "gen1/train", "gen1/val", "1mpx/train", "1mpx/val", "1mpx/test",
    "tum-vie/mocap-6dof", "ddd20/all", "dvs-lip/all", "3et/all", "vpr/night", "ebbinnot/aedat4", "poker-dvs/test", "raw2event/10000_automobile_5_1087", "ddd17/rec1500314184", "asl-dvs/subject1",
    "seenic/hubble-approach-fast-centre",
    "edht21/dvs",
    "reach/all",
    "griffin-intrusion/day2-camera2",
    "uzh-fpv/indoor_45_16_davis",
    "eccv18-stereo/monitor1",
    "ced/additional_ir_filter",
    "eds/00_peanuts_dark",
}


def test_the_registry_lists_every_dataset_it_promises_once():
    names = ue.datasets.names()
    assert NEW <= set(names)
    assert len(names) == len(set(names))


def test_fetch_all_is_exported_and_listed():
    assert "fetch_all" in ue.datasets.__all__
    assert callable(ue.datasets.fetch_all)


def test_fetch_on_a_multi_file_split_errors_and_names_fetch_all(tmp_path):
    with pytest.raises(ValueError, match=r"fred/test holds 47 files; use fetch_all"):
        ue.datasets.fetch("fred", "test", root=tmp_path)
    with pytest.raises(ValueError, match=r"fred/train holds 184 files; use fetch_all"):
        ue.datasets.fetch("fred", "train", root=tmp_path, download=True)
    with pytest.raises(ValueError, match=r"n-imagenet-mini/train holds 10 files; use fetch_all"):
        ue.datasets.fetch("n-imagenet-mini", "train", root=tmp_path, download=True)
    assert not any(tmp_path.iterdir())


def test_fetch_all_without_download_asks_for_it_and_writes_nothing(tmp_path):
    with pytest.raises(ValueError, match="download=True"):
        ue.datasets.fetch_all("fred", "test", root=tmp_path)
    with pytest.raises(ValueError, match="Caltech101_annotations.zip"):
        ue.datasets.fetch_all("n-caltech101", "annotations", root=tmp_path)
    assert not any(tmp_path.iterdir())


def test_fetch_all_checks_a_single_file_split_like_fetch(tmp_path):
    (tmp_path / "n-mnist").mkdir()
    (tmp_path / "n-mnist" / "test.zip").write_bytes(b"not the archive")
    with pytest.raises(ValueError, match="md5 .* but n-mnist/test is 69ca8762b2fe404d9b9bad1103e97832"):
        ue.datasets.fetch_all("n-mnist", "test", root=tmp_path)


def test_fetch_all_returns_every_part_in_registry_order_for_a_multi_file_split(tmp_path):
    root = tmp_path
    for i in range(8):
        (root / "etram" / "Ego" / f"ego_{i}.raw").mkdir(parents=True)
    got = ue.datasets.fetch_all("etram", "ego", root=root)
    assert [g["path"].name for g in got] == [f"ego_{i}.raw" for i in range(8)]
    assert all(g["downloaded"] is False and g["sha256"] == "" for g in got)
    assert set(got[0]) == {"path", "sha256", "downloaded"}


@pytest.mark.parametrize("dataset,split,page", [
    ("etram", "raw-val", "docs.google.com/forms"),
    ("etram", "annotations", "docs.google.com/forms"),
    ("gen1", "train", "prophesee.ai/2020/01/24"),
    ("1mpx", "val", "prophesee.ai/2020/11/24"),
])
def test_manual_entries_refuse_download_and_give_the_form(tmp_path, dataset, split, page):
    with pytest.raises(ValueError, match="cannot be downloaded automatically") as e:
        ue.datasets.fetch_all(dataset, split, root=tmp_path, download=True)
    assert page in str(e.value) and "place the split" in str(e.value)
    assert not any(tmp_path.iterdir())


def test_a_manual_entry_with_one_file_refuses_download_through_fetch_too(tmp_path):
    with pytest.raises(ValueError, match="cannot be downloaded automatically"):
        ue.datasets.fetch("gen1", "test", root=tmp_path, download=True)
    with pytest.raises(ValueError, match="cannot be downloaded automatically"):
        ue.datasets.fetch("1mpx", "test", root=tmp_path)


def test_a_local_manual_copy_that_does_not_match_its_pinned_sha256_is_refused_and_kept(tmp_path):
    with pytest.raises(ValueError, match="cannot be downloaded"):
        ue.datasets.fetch_all("etram", "annotations", root=tmp_path, download=True)
    p = tmp_path / "etram" / "Static" / "Eight class annotations" / "eight_class_annotations_test.zip"
    p.parent.mkdir(parents=True)
    p.write_bytes(b"not the archive")
    with pytest.raises(ValueError, match="sha256 .*remove the file"):
        ue.datasets.fetch_all("etram", "annotations", root=tmp_path, download=True)
    assert p.read_bytes() == b"not the archive"


def test_a_name_the_registry_does_not_hold_lists_what_it_does(tmp_path):
    with pytest.raises(ValueError, match="no dataset .nope. split .x.; the registry holds n-mnist/train, n-mnist/test"):
        ue.datasets.fetch_all("nope", "x", root=tmp_path)


def test_read_options_carry_what_a_dataset_file_does_not_declare():
    assert ue.datasets.read_options("tum-vie") == {"geometry": (1280, 720)}
    assert ue.datasets.read_options("1mpx") == {"geometry": tuple(ue.datasets.profile("1mpx")["geometry"]["value"])}
    assert ue.datasets.read_options("dvs-lip") == {"geometry": (128, 128)}
    assert ue.datasets.read_options("poker-dvs") == {"geometry": (35, 35), "columns": "txyp"}
    assert ue.datasets.read_options("3et") == {"geometry": (240, 180), "columns": "txyp"}
    assert ue.datasets.read_options("seenic") == {"geometry": (640, 480)}
    assert ue.datasets.read_options("griffin-intrusion") == {"timestamp_unit": "ns"}
    assert ue.datasets.read_options("uzh-fpv") == {"timestamp_unit": "ns"}
    assert ue.datasets.read_options("eccv18-stereo") == {"timestamp_unit": "ns", "stream": "/davis_left/events"}
    assert ue.datasets.read_options("ced") == {"timestamp_unit": "ns"}
    assert ue.datasets.read_options("eds") == {"geometry": (640, 480)}
    assert ue.datasets.read_options("n-mnist") == {}


def test_vpr_read_options_carry_the_nanosecond_time_unit_its_bags_need():
    assert ue.datasets.read_options("vpr") == {"timestamp_unit": "ns"}


def test_a_tum_vie_style_file_reads_with_its_registry_geometry(tmp_path):
    h5py = pytest.importorskip("h5py")
    p = tmp_path / "mocap-6dof-events_right.h5"
    with h5py.File(p, "w") as f:
        f["events/x"] = np.array([1279, 0], dtype=np.uint16)
        f["events/y"] = np.array([719, 3], dtype=np.uint16)
        f["events/t"] = np.array([5, 9], dtype=np.int64)
        f["events/p"] = np.array([1, 0], dtype=np.uint8)
    with pytest.raises(Exception, match="does not declare geometry"):
        ue.read(p)
    a = np.asarray(ue.read(p, **ue.datasets.read_options("tum-vie")))
    assert [tuple(int(e[k]) for k in "txyp") for e in a] == [(5, 1279, 719, 1), (9, 0, 3, 0)]
