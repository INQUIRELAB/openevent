"""openevent.open: one call for files, ROS 2 bag folders, publisher archives, .oes stores and dataset folders."""
import os
import zipfile

import numpy as np
import pytest

import openevent
from event_vision_sdk import _universal

CACHE = os.path.expanduser("~/.cache/event-vision-sdk/datasets")
DATA = os.environ.get("EVENT_VISION_SDK_TEST_DATA") or "/nonexistent"
REF = os.environ.get("EVENT_VISION_SDK_REF_DIR") or "/nonexistent"
REAL = {
    "evt3": (openevent.sample_evt3_path(), (304, 240)),
    "evt3_m3ed": (DATA + "/m3ed_night.raw", (1280, 720)),
    "aedat4": (REF + "/data_extra/aedat4/sample_data.aedat4", (346, 260)),
    "aedat4_lz4": (REF + "/data_extra/aedat4/sparklers_LZ4.aedat4", (640, 480)),
    "m3ed_h5": (CACHE + "/m3ed/car_urban_night_penno_small_loop_darker_data.h5", (1280, 720)),
    "1mpx_dat": (CACHE + "/1mpx/moorea_2019-01-30_000_td_549500000_609500000_td.dat", (1280, 720)),
    "rosbag_ns": (DATA + "/ecd/slider_depth.bag", (240, 180)),
    "dsec_zip": (CACHE + "/dsec/thun_00_a_events_left.zip", (640, 480)),
}
REAL_DIRS = {
    "1mpx": CACHE + "/1mpx",
    "dsec": CACHE + "/dsec",
    "m3ed": CACHE + "/m3ed",
    "n-caltech101": CACHE + "/n-caltech101",
}


@pytest.fixture(autouse=True)
def member_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENEVENT_CACHE", str(tmp_path / "members"))


def events(n=3000, w=304, h=240, seed=0):
    rng = np.random.default_rng(seed)
    a = np.zeros(n, openevent.EVENT_DTYPE)
    a["x"] = rng.integers(0, w, n)
    a["y"] = rng.integers(0, h, n)
    a["p"] = rng.integers(0, 2, n)
    a["t"] = np.sort(rng.integers(0, 200_000, n))
    return a


def atis_bytes(a):
    t = a["t"].astype(np.int64) & 0x7FFFFF
    rows = np.stack([a["x"], a["y"], (a["p"].astype(np.int64) << 7) | (t >> 16), (t >> 8) & 255, t & 255], 1)
    return rows.astype(np.uint8).tobytes()


@pytest.mark.parametrize("name", sorted(REAL))
def test_real_files_open_with_their_geometry(name):
    path, geometry = REAL[name]
    if not os.path.exists(path):
        pytest.skip(f"{path} is not on this machine")
    rec = openevent.open(path)
    assert tuple(rec.geometry) == geometry
    if name in ("evt3", "rosbag_ns", "aedat4"):
        ev = rec.read()
        assert len(ev) > 0 and int(ev["x"].max()) < geometry[0] and int(ev["y"].max()) < geometry[1]


@pytest.mark.parametrize("layout", sorted(REAL_DIRS))
def test_real_dataset_folders_become_views(layout):
    root = REAL_DIRS[layout]
    if not os.path.isdir(root):
        pytest.skip(f"{root} is not on this machine")
    view = openevent.open(root)
    assert isinstance(view, openevent.DatasetView) and view.dataset == layout and len(view) > 0
    assert len(view.files) == len(view)
    if layout == "n-caltech101":
        assert "accordion" in view.classes and len(view.classes) >= 100
        ev = view.read(0)
        assert len(ev) > 0 and view.labels(0) == view.samples[0].target


def test_real_caltech_zip_reads_members_in_place():
    path = CACHE + "/n-caltech101/Caltech101.zip"
    if not os.path.isfile(path):
        pytest.skip("Caltech101.zip is not on this machine")
    view = openevent.open(path)
    folder = DATA + "/ncaltech101/extracted/Caltech101"
    assert view.dataset == "n-caltech101" and len(view) == 8709
    i = next(k for k, s in enumerate(view.samples) if s.member.endswith("accordion/image_0001.bin"))
    ev = view.read(i)
    if os.path.isdir(folder):
        ref = openevent.open(folder + "/accordion/image_0001.bin", format="ncaltech101").read()
        np.testing.assert_array_equal(ev.t, ref.t)
        np.testing.assert_array_equal(ev.x, ref.x)


def test_synthetic_gen1_folder(tmp_path):
    root = tmp_path / "gen1"
    for split, k in (("train", 2), ("val", 1)):
        (root / split).mkdir(parents=True)
        for i in range(k):
            openevent.write_dat(str(root / split / f"rec{i}_td.dat"), events(seed=i), geometry=(304, 240))
            np.save(root / split / f"rec{i}_bbox.npy", np.zeros(3, [("t", "<u8"), ("x", "<f4"), ("y", "<f4"), ("w", "<f4"), ("h", "<f4"), ("class_id", "u1")]))
    view = openevent.open(root)
    assert view.dataset == "gen1" and len(view) == 3 and view.splits == ["train", "val"]
    train = view.split("train")
    assert len(train) == 2 and len(train.labels(0)) == 3
    ev = train.read(1)
    np.testing.assert_array_equal(ev.t, events(seed=1)["t"])
    cols = train.to_dlpack(0)
    np.testing.assert_array_equal(np.from_dlpack(cols.t), events(seed=0)["t"])


def test_synthetic_caltech_zip_and_folder(tmp_path):
    data = tmp_path / "ncaltech"
    data.mkdir()
    archive = data / "Caltech101.zip"
    want = {}
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for cls in ("anchor", "Faces_easy"):
            a = events(n=500, w=200, h=150, seed=len(cls))
            a["t"] %= 8_000_000
            a.sort(order="t")
            want[cls] = a
            z.writestr(f"Caltech101/{cls}/image_0001.bin", atis_bytes(a))
    with zipfile.ZipFile(data / "Caltech101_annotations.zip", "w") as z:
        z.writestr("Caltech101_annotations/anchor/annotation_0001.bin", b"\0" * 10)
    view = openevent.open(archive)
    assert view.dataset == "n-caltech101" and view.classes == ["Faces_easy", "anchor"] and len(view) == 2
    for i in range(2):
        ev = view.read(i)
        ref = want[view.labels(i)]
        np.testing.assert_array_equal(ev.x, ref["x"])
        np.testing.assert_array_equal(ev.t, ref["t"])
    folder = openevent.open(data)
    assert folder.dataset == "n-caltech101" and len(folder) == 2 and folder.files[0].startswith(str(archive))


def test_synthetic_dsec_zip_and_folder(tmp_path):
    h5py = pytest.importorskip("h5py")
    a = events(n=4000, w=640, h=480, seed=3)
    inner = tmp_path / "events.h5"
    with h5py.File(inner, "w") as f:
        g = f.create_group("events")
        for k in "xypt":
            g.create_dataset(k, data=a[k].astype({"x": np.uint16, "y": np.uint16, "p": np.uint8, "t": np.uint32}[k]))
        f.create_dataset("ms_to_idx", data=np.searchsorted(a["t"], np.arange(0, 201) * 1000).astype(np.uint64))
        f.create_dataset("t_offset", data=np.int64(5_000_000))
    root = tmp_path / "dsec"
    root.mkdir()
    with zipfile.ZipFile(root / "zurich_00_a_events_left.zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.write(inner, "events.h5")
    rec = openevent.open(root / "zurich_00_a_events_left.zip")
    assert tuple(rec.geometry) == (640, 480)
    ev = rec.read()
    assert len(ev) == len(a)
    np.testing.assert_array_equal(ev.x, a["x"])
    view = openevent.open(root)
    assert view.dataset == "dsec" and len(view) == 1 and view.samples[0].target == "zurich_00_a"
    assert len(view.read(0)) == len(a)


def test_synthetic_ros2_bag_folder(tmp_path):
    a = events(n=2000, w=346, h=260, seed=4)
    bag = tmp_path / "bag"
    bag.mkdir()
    openevent.write(str(bag / "bag_0.mcap"), openevent.Events.from_records(a, (346, 260)), format="ros2")
    (bag / "metadata.yaml").write_text("rosbag2_bagfile_information:\n  version: 5\n  storage_identifier: mcap\n  relative_file_paths:\n  - bag_0.mcap\n")
    rec = openevent.open(bag)
    ev = rec.read()
    assert len(ev) == len(a)
    np.testing.assert_array_equal(ev.x, a["x"])
    assert openevent.detect(bag)[0] == "ros2"


def test_synthetic_oes_store(tmp_path):
    from event_vision_sdk import store
    a = events(n=20_000, w=1280, h=720, seed=5)
    path = tmp_path / "a.oes"
    store.write(path, a, 1280, 720)
    rec = openevent.open(path)
    assert isinstance(rec, _universal.StoreRecording) and rec.geometry == (1280, 720) and len(rec) == len(a)
    ev = rec.read(layout="soa")
    np.testing.assert_array_equal(ev.t, a["t"])
    cols = openevent.to_dlpack(ev)
    np.testing.assert_array_equal(np.from_dlpack(cols.x), a["x"])
    t0, t1 = int(a["t"][100]), int(a["t"][9000])
    assert len(rec.window(t0, t1)) == int(((a["t"] >= t0) & (a["t"] < t1)).sum())


def test_member_path_refuses_escapes_and_reuses_the_extraction(tmp_path):
    archive = tmp_path / "x.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("d/a.bin", b"12345")
    with pytest.raises(ValueError):
        _universal.member_path(archive, "../a.bin")
    first = _universal.member_path(archive, "d/a.bin")
    assert open(first, "rb").read() == b"12345" and first.startswith(str(tmp_path / "members"))
    assert _universal.member_path(archive, "d/a.bin") == first


def test_fred_zip_and_zip_root_open():
    import openevent
    from pathlib import Path
    fred_root = Path.home() / ".cache" / "event-vision-sdk" / "datasets" / "fred"
    fred_zip = fred_root / "test" / "21.zip"
    if not fred_zip.is_file():
        pytest.skip("FRED zip cache not present")
    vz = openevent.open(fred_zip)
    assert vz.layout == "fred" and len(vz) == 1
    assert vz[0].geometry == (1280, 720)
    lbl = vz.labels(0)
    assert lbl is not None and len(lbl["t"]) > 0
    vr = openevent.open(fred_root)
    assert vr.layout == "fred" and len(vr) >= 1
