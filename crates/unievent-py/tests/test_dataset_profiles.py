import os

import pytest

torch = pytest.importorskip("torch", exc_type=ImportError)
import event_vision_sdk as ue

KEYS = {"name", "version", "task", "loader", "status", "blocker", "registry", "splits", "decode", "clock", "geometry", "polarity", "labels", "representation", "source", "unverified"}
PROFILES = sorted(ue.datasets.profiles())
READY = [n for n in PROFILES if ue.datasets.profile(n)["status"] == "ok"]
BLOCKED = [n for n in PROFILES if ue.datasets.profile(n)["status"] == "blocked"]


def test_profiles_ship_beside_the_module():
    assert len(PROFILES) == 31
    assert all("v1" in v for v in ue.datasets.profiles().values())
    assert os.path.isfile(os.path.join(os.path.dirname(ue.datasets.__file__), "profiles", "n-mnist.v1.json"))


@pytest.mark.parametrize("name", PROFILES)
def test_profile_fields(name):
    p = ue.datasets.profile(name)
    assert KEYS <= set(p)
    assert p["name"] == name and p["version"] == "v1"
    assert p["registry"] in {n.split("/")[0] for n in ue.datasets.names()} or p["status"] == "blocked"
    for sp in p["splits"].values():
        assert all(f"{p['registry']}/{r}" in ue.datasets.names() for r in sp.get("registry", [])) or p["status"] == "blocked"
    assert (p["blocker"] is None) == (p["status"] == "ok")


@pytest.mark.parametrize("name", BLOCKED)
def test_blocked_names_say_why(name):
    with pytest.raises(ue.datasets.DatasetUnavailable, match=name):
        ue.datasets.load(name)


def test_unknown_override_is_refused():
    with pytest.raises(TypeError, match="unknown override"):
        ue.datasets.load("n-mnist", "test", window_size=3)


def _present_split(p):
    order = sorted(p["splits"].items(), key=lambda kv: (0 if kv[0] == "test" else 1 if kv[0] in ("val", "mini-val") else 2))
    for split, sp in order:
        try:
            for rs in sp["registry"] + ([sp["labels_registry"]] if sp.get("labels_registry") else []):
                ue.datasets.fetch_all(p["registry"], rs)
        except (FileNotFoundError, OSError, ValueError, RuntimeError):
            continue
        return split
    return None


@pytest.mark.slow
@pytest.mark.parametrize("name", [n for n in READY if n != "etram"] + ["etram"])
def test_first_batch_with_no_settings(name):
    p = ue.datasets.profile(name)
    split = _present_split(p)
    if split is None:
        pytest.skip(f"{name}: no split has its files under the default data root")
    ds = ue.datasets.load(name, split)
    x, y = next(iter(torch.utils.data.DataLoader(ds, batch_size=4, collate_fn=ue.datasets.collate)))
    assert (len(next(iter(y.values()))) if isinstance(y, dict) else len(y)) == min(4, len(ds))


def _here(name, split):
    try:
        ue.datasets.fetch_all(name, split)
    except (FileNotFoundError, OSError, ValueError, RuntimeError):
        return False
    return True


def test_archive_reads_a_folder_and_a_7z(tmp_path):
    py7zr = pytest.importorskip("py7zr")
    from event_vision_sdk._profiles import _Archive
    (tmp_path / "src" / "a").mkdir(parents=True)
    (tmp_path / "src" / "a" / "x.txt").write_text("1")
    arc = _Archive(tmp_path / "src", tmp_path / "out")
    assert arc.members() == ["a/x.txt"]
    assert open(arc.get("a/x.txt")).read() == "1"
    with py7zr.SevenZipFile(tmp_path / "s.7z", "w") as z:
        z.writeall(tmp_path / "src", "src")
    arc = _Archive(tmp_path / "s.7z", tmp_path / "out")
    assert arc.members() == ["src/a/x.txt"]
    assert open(arc.get("src/a/x.txt")).read() == "1"


def test_hdf5_filter_plugins_are_found_without_settings(monkeypatch):
    hdf5plugin = pytest.importorskip("hdf5plugin")
    from event_vision_sdk._profiles import _hdf5_plugins
    monkeypatch.setenv("HDF5_PLUGIN_PATH", "")
    monkeypatch.delenv("HDF5_PLUGIN_PATH")
    _hdf5_plugins()
    assert os.path.samefile(os.environ["HDF5_PLUGIN_PATH"], hdf5plugin.PLUGIN_PATH)


@pytest.mark.slow
def test_ncars_splits_hold_the_published_counts_and_folder_labels():
    if not _here("n-cars", "all"):
        pytest.skip("n-cars: the archive is not under the default data root")
    for split in ("train", "test"):
        ds = ue.datasets.load("n-cars", split)
        assert len(ds) == ue.datasets.profile("n-cars")["splits"][split]["count"]
        assert all(label == int(m.split("/")[-2] == "cars") for _, m, label in ds.samples)


@pytest.mark.slow
def test_gen1_first_target_is_the_first_label_time_left_by_the_filter():
    np = pytest.importorskip("numpy")
    if not _here("gen1", "test"):
        pytest.skip("gen1: the test folder is not under the default data root")
    ds = ue.datasets.load("gen1", "test")
    b = np.load(ds.recordings[0][:-len("_td.dat.h5")] + "_bbox.npy")
    for t in np.unique(b["t"]):
        r = b[b["t"] == t]
        x0, y0 = r["x"].clip(0, 303), r["y"].clip(0, 239)
        x1, y1 = (r["x"] + r["w"]).clip(0, 303), (r["y"] + r["h"]).clip(0, 239)
        w, h = x1 - x0, y1 - y0
        keep = (w > 0) & (h > 0) & (w ** 2 + h ** 2 >= 900) & (w >= 10) & (h >= 10)
        if keep.any():
            break
    _, y = ds[0]
    assert ds.ends[0][0] == t
    assert np.array_equal(y["boxes"].numpy(), np.stack([x0, y0, x1, y1], 1)[keep].astype(np.float32))
    assert np.array_equal(y["labels"].numpy(), r["class_id"][keep].astype(np.int64))


@pytest.mark.slow
def test_m3ed_pose_targets_are_the_stored_matrices_at_their_times():
    np = pytest.importorskip("numpy")
    h5py = pytest.importorskip("h5py")
    seq = "car_urban_night_penno_small_loop_darker"
    if not _here("m3ed", f"{seq}_pose_gt"):
        pytest.skip("m3ed: the pose file is not under the default data root")
    ds = ue.datasets.load("m3ed", seq)
    with h5py.File(ue.datasets.fetch("m3ed", f"{seq}_pose_gt")["path"], "r") as f:
        ts, m = f["ts"][...], f["Cn_T_C0"][...]
    _, y = ds[0]
    i = int(np.flatnonzero(ts == y["t"])[0])
    assert np.array_equal(y["Cn_T_C0"].numpy(), m[i])
    assert len(ds) == len(ts) - i


@pytest.mark.slow
def test_tum_vie_pose_targets_are_the_mocap_rows_at_their_floored_times():
    np = pytest.importorskip("numpy")
    if not _here("tum-vie", "mocap-6dof_gt"):
        pytest.skip("tum-vie: the ground-truth archive is not under the default data root")
    ds = ue.datasets.load("tum-vie", "mocap-6dof")
    import tarfile
    with tarfile.open(ue.datasets.fetch("tum-vie", "mocap-6dof_gt")["path"]) as t:
        a = np.loadtxt(t.extractfile("mocap_data.txt"), ndmin=2)
    _, y = ds[0]
    i = int(np.flatnonzero(np.floor(a[:, 0]).astype(np.int64) == y["t"])[0])
    assert np.array_equal(y["position"].numpy(), a[i, 1:4])
    assert np.array_equal(y["orientation"].numpy(), a[i, 4:8])
    assert len(ds) == len(a) - i


@pytest.mark.slow
def test_1mpx_mini_val_windows_are_the_dat_events_before_each_label_time():
    np = pytest.importorskip("numpy")
    if not _here("1mpx", "mini-val"):
        pytest.skip("1mpx: the mini-val recording is not under the default data root")
    ds = ue.datasets.load("1mpx", "mini-val")
    x, y = next(iter(ds))
    rec = ds.recordings[0]
    with open(rec, "rb") as f:
        while f.peek(1)[:1] == b"%":
            f.readline()
        off = f.tell() + 2
    raw = np.memmap(rec, np.uint32, "r", offset=off).reshape(-1, 2)
    b = np.load(rec[:-len("_td.dat")] + "_bbox.npy")
    end = int(b["ts"].min())
    lo, hi = np.searchsorted(raw[:, 0].astype(np.int64), [end - 50_000, end])
    assert x.shape == (20, 720, 1280)
    assert int(np.minimum(x.numpy(), 255).astype(np.int64).sum()) <= hi - lo
    q = b[b["ts"] == end]
    assert np.array_equal(np.sort(y["labels"].numpy()), np.sort(q["class_id"].astype(np.int64)))


@pytest.mark.slow
def test_ev_imo_masks_follow_their_frame_times_and_events_round_to_whole_microseconds():
    np = pytest.importorskip("numpy")
    if not _here("ev-imo", "eval_box_npz"):
        pytest.skip("ev-imo: the eval_box npz archive is not under the default data root")
    ds = ue.datasets.load("ev-imo", "eval_box")
    import io
    import tarfile
    with tarfile.open(ue.datasets.fetch("ev-imo", "eval_box_npz")["path"]) as t:
        z = np.load(io.BytesIO(t.extractfile("eval/box/npz/seq_00.npz").read()), allow_pickle=True)
        e, mask, frames = z["events"], z["mask"], z["meta"].item()["frames"]
    us = np.rint(e[:, 0].astype(np.float64) * 1e6).astype(np.int64)
    ft = [int(np.rint(f["ts"] * 1e6)) for f in frames]
    i = next(k for k, v in enumerate(ft) if v >= us[0] + 50_000)
    _, y = ds[0]
    assert y["t"] == ft[i]
    assert np.array_equal(y["mask"].numpy(), mask[i])
    ev = np.asarray(ds.events(0))
    lo, hi = np.searchsorted(us, [ft[i] - 50_000, ft[i]], side="right")
    assert np.array_equal(ev["t"].astype(np.int64), us[lo:hi])
    assert np.array_equal(ev["x"].astype(np.int64), e[lo:hi, 1].astype(np.int64))


@pytest.mark.slow
def test_ddd20_steering_samples_hold_the_polarity_packets_of_the_50_ms_before_each_reading():
    np = pytest.importorskip("numpy")
    h5py = pytest.importorskip("h5py")
    if not _here("ddd20", "rec1500314184"):
        pytest.skip("ddd20: rec1500314184.hdf5.7z is not under the default data root")
    import struct
    ds = ue.datasets.load("ddd20", "rec1500314184")
    with h5py.File(ds.recording, "r") as f:
        host = f["dvs/timestamp"][...]
        st, sv = f["steering_wheel_angle/timestamp"][...], f["steering_wheel_angle/data"][...]
        rows = [i for i in range(len(host)) if host[i] != 0]
        labs = [(int(t), float(v[1])) for t, v in zip(st, sv) if t > 0 and host[rows[0]] + 50_000 <= t <= host[rows[-1]]]
        assert len(ds) == len(labs)
        for j in (0, len(ds) // 2):
            end, angle = labs[j]
            _, y = ds[j]
            assert (y["t"], y["steering_wheel_angle"]) == (end, angle)
            t, d = [], []
            for i in rows:
                if end - 50_000 < host[i] <= end:
                    r = f["dvs/data"][i]
                    etype, _, esize, _, overflow, capacity, _, _ = struct.unpack("hhiiiiii", bytes(r[1]))
                    if etype == 1:
                        a = np.frombuffer(bytes(r[2]), np.uint32).reshape(capacity, esize // 4)
                        d.append(a[:, 0])
                        t.append(a[:, 1].astype(np.int64) + (overflow << 31))
            d, t = np.concatenate(d), np.concatenate(t)
            ev = np.asarray(ds.events(j))
            assert np.array_equal(ev["t"].astype(np.int64), t)
            assert np.array_equal(ev["x"].astype(np.int64), (d >> 17).astype(np.int64))
            assert np.array_equal(ev["y"].astype(np.int64), (d >> 2 & 0x7FFF).astype(np.int64))
            assert np.array_equal(ev["p"].astype(np.int64), (d >> 1 & 1).astype(np.int64))


@pytest.mark.slow
def test_vpr_night_fixes_follow_the_publisher_gps_rule_and_clock_offset():
    np = pytest.importorskip("numpy")
    pynmea2 = pytest.importorskip("pynmea2")
    if not _here("vpr", "night"):
        pytest.skip("vpr: the night bag and NMEA log are not under the default data root")
    paths = [str(f["path"]) for f in ue.datasets.fetch_all("vpr", "night")]
    nmea = next(p for p in paths if p.endswith(".nmea"))
    fixes, first, prev = [], None, (0, 0)
    with open(nmea, encoding="utf-8") as f:
        for line in f:
            try:
                m = pynmea2.parse(line)
            except pynmea2.ParseError:
                continue
            first = m.timestamp if first is None else first
            if m.sentence_type in ("GSV", "VTG", "GSA"):
                continue
            if m.latitude != 0 and m.longitude != 0 and m.latitude != prev[0] and m.longitude != prev[1] and np.linalg.norm(np.array([m.latitude, m.longitude]) - np.array(prev)) > 0.0001:
                s = (m.timestamp.hour - first.hour) * 3600 + (m.timestamp.minute - first.minute) * 60 + (m.timestamp.second - first.second)
                fixes.append((m.latitude, m.longitude, s, int(round((s + 1587975221.10) * 1000)) * 1_000_000))
                prev = (m.latitude, m.longitude)
    ds = ue.datasets.load("vpr", "night")
    t = ds._span
    kept = [f for f in fixes if f[3] - 120_000_000 >= t[0] and f[3] <= t[-1]]
    assert len(ds) == len(kept)
    for j in (0, len(ds) // 2, len(ds) - 1):
        _, y = ds[j]
        assert (y["latitude"], y["longitude"], y["gps_seconds"], y["t"]) == kept[j]
        ev = np.asarray(ds.events(j))
        assert len(ev) and ev["t"][0] > y["t"] - 120_000_000 and ev["t"][-1] <= y["t"]
