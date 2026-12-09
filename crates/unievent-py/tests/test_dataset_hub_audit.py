import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

import openevent as oe
from event_vision_sdk import _audit as A
from event_vision_sdk import _manifests as M

REG = os.path.expanduser(os.environ.get("OPENEVENT_TEST_REGISTRY", "~/.cache/openevent/test/registry"))
GEN1 = os.path.expanduser(os.environ.get("OPENEVENT_TEST_GEN1", "~/.cache/openevent/test/gen1/train"))
DVS = os.path.expanduser(os.environ.get("OPENEVENT_TEST_DVSCLEAN", "~/.cache/openevent/test/DVSCLEAN"))
CLIP = "17-04-10_18-36-50_500000_60500000"


def _have(*paths):
    return pytest.mark.skipif(not all(os.path.exists(p) for p in paths), reason="set OPENEVENT_TEST_* to run external-dataset tests")


def _cli(*args):
    return subprocess.run([sys.executable, "-m", "openevent", *args], capture_output=True, text=True, timeout=600)


def test_six_datasets_and_aliases():
    names = oe.datasets.list()
    assert {"gen1", "1mpx", "dsec", "dsec-det", "m3ed", "fred", "dvsclean"} <= set(names)
    assert M.spec("gen4").name == "1mpx" and M.spec("DSEC_DET").name == "dsec-det"
    with pytest.raises(KeyError):
        M.spec("cifar")


@pytest.mark.parametrize("ds,path,cap,clip", [
    ("gen1", "train/17-04-10_18-36-50_500000_60500000_td.dat.h5", "17-04-10_18-36-50", "17-04-10_18-36-50_500000_60500000"),
    ("gen1", "val/17-04-10_18-36-50_cut_3_td.dat", "17-04-10_18-36-50", "17-04-10_18-36-50_cut_3"),
    ("1mpx", "train/moorea_2019-02-19_005_td_610500000_670500000_bbox.npy", "moorea_2019-02-19_005", "moorea_2019-02-19_005_td_610500000_670500000"),
    ("dsec", "train/zurich_city_04_a_events_left.zip", "zurich_city_04", "zurich_city_04_a"),
    ("dsec-det", "train/interlaken_00_c/events.h5", "interlaken_00", "interlaken_00_c"),
    ("m3ed", "car_urban_night_penno_small_loop_darker_pose_gt.h5", "car_urban_night_penno_small_loop_darker", "car_urban_night_penno_small_loop_darker"),
    ("fred", "test/17.zip", "17", "17"),
    ("fred", "17/Event/Frames/0001.png", "17", "17"),
    ("dvsclean", "simulated_data/MAH00444_50.hdf5", "MAH00444", "MAH00444_50"),
    ("dvsclean", "simulated_data/MAH00444_100.hdf5", "MAH00444", "MAH00444_100"),
    ("dvsclean", "real_data/outdoor/bike_02.hdf5", "outdoor/bike_02", "outdoor/bike_02"),
])
def test_capture_id_parsers(ds, path, cap, clip):
    k = M.parse(ds, path)
    assert k is not None and k.capture_id == cap and k.clip_id == clip


def test_pinned_manifests():
    v = oe.datasets.manifest("gen1", "val30")
    assert len(v.clips) == 30 and len(v.captures) == 6 and v.parent_split == "train" and not v.sealed
    assert len(v.capture_sha256) == 64
    assert oe.datasets.manifest("gen1", "test").sealed and oe.datasets.manifest("1mpx", "test").sealed
    mini = oe.datasets.manifest("1mpx", "mini-val")
    assert mini.entries and all(e.sha256 and len(e.sha256) == 64 for e in mini.entries)
    m3 = oe.datasets.manifest("m3ed")
    assert any(e.md5 for e in m3.entries) and any(e.sha256 for e in m3.entries)
    assert len(oe.datasets.manifest("fred").entries) >= 200
    dv = oe.datasets.manifest("dvsclean")
    sim = [e for e in dv.entries if e.logical_path.startswith("simulated")]
    assert len(sim) == 98 and len({e.capture_id for e in sim}) == 49


def _touch(p, data=b"\0" * 64):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "wb") as f:
        f.write(data)


def test_planted_leaks_are_found(tmp_path):
    g = tmp_path / "g"
    _touch(g / "train" / "17-04-10_18-36-50_500000_60500000_td.dat.h5", b"a" * 99)
    _touch(g / "val" / "17-04-10_18-36-50_60500000_120500000_td.dat.h5", b"b" * 99)
    _touch(g / "train" / "17-04-11_10-00-00_500000_60500000_td.dat.h5", b"same bytes" * 40)
    _touch(g / "val" / "17-05-01_09-00-00_500000_60500000_td.dat.h5", b"same bytes" * 40)
    r = oe.datasets.audit(g, dataset="gen1", full=True)
    caps = [c for o in r.leakage["capture_overlap"] for c in o["captures"]]
    assert "17-04-10_18-36-50" in caps
    assert r.leakage["content_duplicates"] and not r.ok
    d = tmp_path / "dv"
    _touch(d / "train" / "MAH00001_50.hdf5")
    _touch(d / "test" / "MAH00001_100.hdf5", b"\1" * 64)
    r = oe.datasets.audit(d, dataset="dvsclean", full=True)
    assert any("MAH00001" in o["captures"] for o in r.leakage["capture_overlap"])
    s = tmp_path / "ds"
    _touch(s / "train" / "zurich_city_01_a_events_left.zip", b"PK\5\6" + b"\0" * 18)
    _touch(s / "test" / "zurich_city_02_a_events_left.zip", b"PK\5\6" + b"\0" * 18 + b"x")
    r = oe.datasets.audit(s, dataset="dsec", full=True)
    assert any("zurich_city" in o["cities"] for o in r.leakage["city_overlap"])
    assert not r.leakage["capture_overlap"]
    h = tmp_path / "h"
    _touch(h / "train" / "17-06-01_10-00-00_500000_60500000_td.dat.h5", b"h" * 77)
    os.makedirs(h / "val")
    os.link(h / "train" / "17-06-01_10-00-00_500000_60500000_td.dat.h5", h / "val" / "17-06-02_10-00-00_500000_60500000_td.dat.h5")
    os.symlink(h / "train" / "17-06-01_10-00-00_500000_60500000_td.dat.h5", h / "val" / "17-06-03_10-00-00_500000_60500000_td.dat.h5")
    r = oe.datasets.audit(h, dataset="gen1", full=True)
    assert r.leakage["hardlinks"]
    assert r.inventory["symlinks_rejected"] and any(i["check"] == "inventory" for i in r.errors)


def test_auc_matches_sklearn_on_tied_cases():
    sk = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(7)
    worst, cases = 0.0, 0
    for i in range(96):
        n = int(rng.integers(5, 400))
        s = rng.integers(0, int(rng.integers(2, 12)), n).astype(np.float64)
        y = rng.random(n) < rng.uniform(0.1, 0.9)
        if y.all() or not y.any():
            continue
        worst = max(worst, abs(A.roc_auc(s, y) - sk.roc_auc_score(y, s)))
        cases += 1
    assert cases >= 77 and worst <= 1e-15


def test_phase_lock_and_ks_math():
    t = 99_999 + 500_000 * np.arange(200)
    row = A.phase_lock(t)["50000"]
    assert row["R"] == pytest.approx(1.0) and row["locked"] and row["modal_1ms_frac"] == 1.0
    rng = np.random.default_rng(0)
    free = A.phase_lock(rng.integers(0, 10 ** 9, 2000))["50000"]
    assert free["R"] < 0.1 and not free["locked"] and free["ks_p"] > 1e-3
    assert A.kolmogorov_sf(0.5) == pytest.approx(0.9639452436648751, abs=1e-12)
    assert A.kolmogorov_sf(1.5) == pytest.approx(0.0222179626165251, abs=1e-12)


def test_counter_overflow_and_blackwell_ambiguity():
    c = A.counter_probe(np.array([255, 256, 32767, 32768]))
    assert c["cells_ge_256"] == 3 and c["cells_ge_32768"] == 1 and not c["uint8_ok"] and not c["int16_ok"]
    assert A.counter_probe(np.array([255, 0]))["uint8_ok"] and A.counter_probe(np.array([32767]))["int16_ok"]
    assert A.counter_probe(np.array([256, 266, 267]))["uint8_wrap_into_display"] == 2
    b = A._blackwell()
    assert b["modulus"] == 256 and b["cutoff"] == 10 and b["wrap_ambiguous"]


def test_sealed_split_guard_reads_no_payload(tmp_path, monkeypatch):
    sealed = tmp_path / "gen1" / "test"
    _touch(sealed / "17-04-10_18-36-50_500000_60500000_td.dat.h5", b"secret" * 10)
    _touch(tmp_path / "gen1" / "train" / "17-04-11_18-36-50_500000_60500000_td.dat.h5", b"open" * 10)
    for f in ("_sha256", "_read_events", "_fingerprint", "_zip_members"):
        monkeypatch.setattr(A, f, lambda *a, _f=f, **k: (_ for _ in ()).throw(AssertionError(f"{_f} touched a payload")))
    with pytest.raises(oe.datasets.SealedSplitError):
        oe.datasets.audit(sealed, dataset="gen1")
    with pytest.raises(oe.datasets.SealedSplitError):
        oe.datasets.audit(tmp_path / "gen1", dataset="gen1", split="test")
    monkeypatch.undo()
    r = oe.datasets.audit(tmp_path / "gen1", dataset="gen1", full=True)
    assert r.inventory.get("sealed_skipped") or any(i["check"] == "sealed" for i in r.issues)
    assert not any("test" in f for f in json.dumps(r.leakage).split('"') if f.endswith(".h5"))
    v = oe.datasets.load("gen1", "test")
    assert v.sealed and len(v) == 0 and v.root is None
    with pytest.raises(oe.datasets.SealedSplitError):
        iter(v)
    with pytest.raises(oe.datasets.SealedSplitError):
        v.open(0)
    r = _cli("audit", str(sealed), "--dataset", "gen1")
    assert r.returncode != 0 and "sealed" in (r.stderr + r.stdout).lower()


@_have(GEN1)
def test_gen1_val30_real_audit_and_view():
    r = oe.datasets.audit(GEN1, dataset="gen1", split="val30")
    assert r.integrity["status"] in ("verified", "partial_verified")
    assert not r.leakage["capture_overlap"]
    ph = r.probes["label_phase"]["periods"]["50000"]
    assert ph["R"] == pytest.approx(1.0, abs=1e-9) and ph["n"] >= 32 and ph["locked"]
    assert r.probes["reader"]["regressions"] == 0
    assert r.coverage["mode"]["full"] is False and r.coverage["mode"]["complete"] is False
    assert r.coverage["mode"]["elapsed_s"] < 6.0
    v = oe.datasets.load("gen1", "val30", root=os.path.dirname(GEN1), strict=False)
    assert len(v) == 30 and len(v.captures) == 6
    lab = v.labels(0)
    assert {"t", "x", "y", "w", "h", "class_id", "track_id"} <= set(lab.dtype.names)


@_have(os.path.join(REG, "m3ed"), os.path.join(REG, "dsec-det"), os.path.join(REG, "dsec"))
def test_real_phase_locking_m3ed_dsec_det():
    m = oe.datasets.audit(os.path.join(REG, "m3ed"), dataset="m3ed").probes["label_phase"]["periods"]["50000"]
    assert m["R"] >= 0.99 and m["n"] >= 32
    d = oe.datasets.audit(os.path.join(REG, "dsec-det"), dataset="dsec-det").probes["label_phase"]["periods"]["50000"]
    assert 0.85 <= d["R"] <= 0.95
    s = oe.datasets.audit(os.path.join(REG, "dsec"), dataset="dsec")
    assert s.integrity["status"] in ("verified", "partial_verified")


@_have(os.path.join(REG, "fred"))
def test_fred_inventory_is_honest_about_missing_train():
    r = oe.datasets.audit(os.path.join(REG, "fred"), dataset="fred")
    assert r.integrity["status"] in ("partial_verified", "unverified", "verified")
    assert r.integrity.get("expected", 0) >= 200
    assert any("missing" in i["message"] for i in r.issues) or r.integrity["status"] == "verified"


@_have(DVS)
def test_dvsclean_real_shortcut_probe():
    r = oe.datasets.audit(DVS, dataset="dvsclean")
    f = r.probes["shortcuts"]["features"]
    for k in ("polarity", "t_mod_100", "t_mod_1000", "dt_prev", "dt_min", "xy", "xyp"):
        assert k in f
    assert f["dt_min"]["auc"] is not None and f["dt_min"]["auc"] > 0.6
    assert f["dt_prev"]["auc"] is not None and f["dt_prev"]["auc"] > 0.6
    assert r.probes["reader"]["nonbinary_polarity"] > 0
    assert r.coverage["mode"]["complete"] is False


def test_fast_and_full_coverage_honesty(tmp_path):
    if not os.path.isfile(os.path.join(GEN1, f"{CLIP}_td.dat.h5")):
        pytest.skip("development clip absent")
    d = tmp_path / "gen1" / "train"
    d.mkdir(parents=True)
    for suf in ("_td.dat.h5", "_bbox.npy"):
        shutil.copyfile(os.path.join(GEN1, CLIP + suf), d / (CLIP + suf))
    code = ("import json, resource, sys, openevent as oe\n"
            "r = oe.datasets.audit(sys.argv[1], dataset='gen1', full=True)\n"
            "print(json.dumps({'mode': r.coverage['mode'], 'events': r.probes['reader']['events'],"
            " 'peak_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}))\n")
    out = subprocess.run([sys.executable, "-c", code, str(d)], capture_output=True, text=True, timeout=3600, check=True)
    full = json.loads(out.stdout.strip().splitlines()[-1])
    assert full["mode"]["full"] is True
    assert full["mode"]["complete"] is True, full
    assert full["events"] > 150_000_000
    assert full["peak_kib"] < 3 * 1024 * 1024, full
    fast = oe.datasets.audit(GEN1, dataset="gen1", split="val30")
    assert fast.coverage["mode"]["complete"] is False


def test_cli_audit_exit_codes(tmp_path):
    g = tmp_path / "g"
    _touch(g / "train" / "17-04-10_18-36-50_500000_60500000_td.dat.h5", b"a" * 99)
    _touch(g / "val" / "17-04-10_18-36-50_60500000_120500000_td.dat.h5", b"b" * 99)
    assert _cli("audit", str(g), "--dataset", "gen1").returncode == 0
    assert _cli("audit", str(g), "--dataset", "gen1", "--strict").returncode == 1
    assert _cli("audit", str(g), "--dataset", "nope").returncode == 2
    r = _cli("audit", str(g), "--dataset", "gen1", "--json")
    doc = json.loads(r.stdout)
    assert set(doc) >= {"integrity", "inventory", "leakage", "probes", "coverage", "issues"}
    if os.path.isfile(os.path.join(GEN1, f"{CLIP}_td.dat.h5")):
        old = _cli("audit", os.path.join(GEN1, f"{CLIP}_td.dat.h5"), "--labels", os.path.join(GEN1, f"{CLIP}_bbox.npy"))
        assert old.returncode == 0 and old.stdout.strip()


def _real_chunk(n):
    path = os.path.join(GEN1, f"{CLIP}_td.dat.h5")
    if not os.path.isfile(path):
        pytest.skip("development clip absent")
    ev = next(iter(oe.open(path).stream(n_events=n, layout="soa")))
    return A._soa(ev)


def _split(arrs, step):
    n = len(arrs[3])
    return [tuple(v[i:i + step] for v in arrs) for i in range(0, n, step)]


def _same_probe(a, b):
    assert set(a) == set(b)
    for k in a:
        if k == "polarity":
            assert np.array_equal(a[k], b[k])
        else:
            assert a[k] == b[k], k


@pytest.mark.parametrize("step", [1, 977, 65_537, 400_000])
def test_streamed_full_probe_equals_whole_read(step):
    ev = _real_chunk(1_500_000 if step > 1 else 20_000)
    w, h = M.spec("gen1").sensor_wh
    wu = 50_000 if step > 1 else 500
    whole = A._probe_file([ev], w, h, wu)
    assert whole["windows"] > 1 and whole["events"] == len(ev[3])
    _same_probe(A._probe_file(_split(ev, step), w, h, wu), whole)
    x, y, p, t = ev
    shift = (x + 7, y, p, t)
    _same_probe(A._probe_file(_split(shift, step), w, h, wu), A._probe_file([shift], w, h, wu))


def test_streamed_probe_detects_a_reopened_window_and_falls_back():
    ev = _real_chunk(600_000)
    w, h = M.spec("gen1").sensor_wh
    parts = _split(ev, 200_000)
    with pytest.raises(A._WindowReopened):
        A._probe_file([parts[1], parts[0], parts[2]], w, h, 50_000)
    swapped = tuple(np.concatenate([b[i] for b in (parts[1], parts[0], parts[2])]) for i in range(4))
    whole = A._probe_file([swapped], w, h, 50_000)
    assert whole["regressions"] >= 1 and whole["events"] == len(ev[3])
