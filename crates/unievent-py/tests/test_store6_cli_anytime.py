import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import event_vision_sdk as ue
from event_vision_sdk import store


def sample_events():
    return np.asarray(ue.open(str(ue.sample_evt3_path())).read())


@pytest.mark.parametrize("mode", ["fast", "max"])
def test_store_v6_round_trips_and_keeps_the_v1_api(mode, tmp_path):
    ev = sample_events()
    blob = store.encode_v6(ev, 304, 240, mode=mode)
    assert bytes(blob[:8]) == b"OESTORE6"
    back = store.decode_v6(blob)
    for k in ("x", "y", "p", "t"):
        np.testing.assert_array_equal(back[k], ev[k])
    assert store.encode_oestore6 is store.encode_v6 and store.store6_decode is store.decode_v6
    path = tmp_path / "s.oes6"
    store.write_v6(path, ev, 304, 240, mode=mode)
    s = store.open(path)
    assert isinstance(s, store.Store6) and len(s) == len(ev) and s.sensor_size == (304, 240)
    np.testing.assert_array_equal(s.window(100_000, 150_000)["t"], ev["t"][(ev["t"] >= 100_000) & (ev["t"] < 150_000)])
    v1 = store.decode(store.encode(ev, 304, 240))
    np.testing.assert_array_equal(v1["t"], ev["t"])


def cli(*args):
    exe = Path(sys.executable).parent / "openevent"
    cmd = [str(exe)] if exe.exists() else [sys.executable, "-m", "event_vision_sdk"]
    return subprocess.run([*cmd, *args], capture_output=True, text=True, timeout=120)


def test_openevent_script_is_installed():
    exe = Path(sys.executable).parent / "openevent"
    if not exe.exists() and shutil.which("openevent") is None:
        pytest.skip("not installed from a wheel")


def test_openevent_inspect_reports_the_fixture():
    r = cli("inspect", str(ue.sample_evt3_path()), "--json")
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)
    ev = sample_events()
    assert (out["format"], out["width"], out["height"], out["events"]) == ("EVT3", 304, 240, len(ev))
    assert out["on"] + out["off"] == len(ev) and out["monotonic"]
    assert out["cells_ge_256"] >= 1 and out["max_cell"] >= 256
    text = cli("inspect", str(ue.sample_evt3_path()))
    assert text.returncode == 0 and "cells >= 256" in text.stdout


def test_openevent_audit_flags_overflow_and_phase_locked_labels(tmp_path):
    labels = np.zeros(40, dtype=[("t", "<u8"), ("x", "<f4"), ("y", "<f4"), ("w", "<f4"), ("h", "<f4"), ("class_id", "u1")])
    labels["t"] = np.arange(40) * 50_000 + 49_999
    lp = tmp_path / "locked_bbox.npy"
    np.save(lp, labels)
    r = cli("audit", str(ue.sample_evt3_path()), "--labels", str(lp), "--json")
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)
    assert out["probes"]["reader"]["ok"]
    assert not out["probes"]["overflow"]["ok"] and out["probes"]["overflow"]["uint8_cells_ge_256"] >= 1
    assert out["probes"]["label_phase"]["phase_locked"] is True
    assert any("overflow" in f for f in out["findings"])
    rng = np.random.default_rng(3)
    labels["t"] = np.sort(rng.integers(0, 10**7, 40))
    np.save(lp, labels)
    out = json.loads(cli("audit", str(ue.sample_evt3_path()), "--labels", str(lp), "--json").stdout)
    assert out["probes"]["label_phase"]["phase_locked"] is False


def test_openevent_eval_clock_counts_reversals(tmp_path):
    scores = {"methods": [{"name": "A", "offline_ap": 0.48, "phase_ap": [0.40, 0.30, 0.20]},
                          {"name": "B", "offline_ap": 0.45, "clock_ap": 0.42},
                          {"name": "C", "offline_ap": 0.40, "clock_ap": 0.35}]}
    p = tmp_path / "scores.json"
    p.write_text(json.dumps(scores))
    r = cli("eval-clock", str(p), "--json")
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)
    assert out["clock_order"] == ["B", "C", "A"] and out["offline_order"] == ["A", "B", "C"]
    assert len(out["reversals"]) == 2 and out["pairs"] == 3
    assert abs(out["kendall_tau"] - (-1 / 3)) < 1e-12
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"methods": [{"name": "A", "offline_ap": 0.4}]}))
    assert cli("eval-clock", str(bad)).returncode == 1


def test_native_cli_still_answers_its_own_commands():
    r = cli("formats")
    assert r.returncode == 0 and "evt3" in r.stdout.lower()


def test_anytime_raw_dataset_streams_detector_tensors():
    torch = pytest.importorskip("torch")
    from event_vision_sdk.torch import AnytimeRawDataset
    ds = AnytimeRawDataset([ue.sample_evt3_path()], window_us_range=(10_000, 150_000), dt_us_range=(10_000, 150_000), seed=7)
    samples = list(ds)
    assert len(samples) >= 3 and samples[0]["seq_reset"] and not any(s["seq_reset"] for s in samples[1:])
    for s in samples:
        assert s["tensor"].shape == (20, 240, 304) and s["tensor"].dtype == torch.float32
        assert 0 < s["window_us"] <= 150_000 and float(s["tensor"].max()) <= 10
    ends = [s["end_us"] for s in samples]
    assert all(b - a == s["dt_us"] for a, b, s in zip(ends, ends[1:], samples[1:]))
    assert len({s["window_us"] for s in samples}) > 1
    wrap = AnytimeRawDataset([str(ue.sample_evt3_path())], counter_mode="wrap_mod_256", bins=1, cutoff=255, random_phase=False, window_us_range=(50_000, 50_000), dt_us_range=(50_000, 50_000))
    sat = AnytimeRawDataset([str(ue.sample_evt3_path())], counter_mode="saturate", bins=1, cutoff=255, random_phase=False, window_us_range=(50_000, 50_000), dt_us_range=(50_000, 50_000))
    pairs = list(zip(wrap, sat))
    assert any(not torch.equal(a["tensor"], b["tensor"]) for a, b in pairs)
    labels = np.zeros(3, dtype=[("t", "<u8"), ("x", "<f4")])
    labels["t"] = [10, 60_000, 400_000]
    lp = Path(os.environ.get("TMPDIR", "/tmp")) / f"anytime_{os.getpid()}_bbox.npy"
    np.save(lp, labels)
    try:
        got = [s for s in AnytimeRawDataset([ue.sample_evt3_path()], bbox_npy=str(lp), random_phase=False, window_us_range=(50_000, 50_000), dt_us_range=(50_000, 50_000))]
        assert sum(len(s["labels"]) for s in got) >= 2
    finally:
        lp.unlink()
