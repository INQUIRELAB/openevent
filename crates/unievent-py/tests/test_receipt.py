import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import event_vision_sdk as ue
from event_vision_sdk import receipt as R

REF = Path(os.environ.get("EVENT_VISION_SDK_REF_DIR") or "/nonexistent")
RAW = REF / "data" / "80_balls.raw"
DAT = REF / "out_extra" / "dat" / "80_balls_cd.dat"
H5 = REF / "data_extra" / "hdf5" / "80_balls.hdf5"


def need(path):
    return pytest.mark.skipif(not path.exists(), reason=f"reference file {path} is absent")


def synthetic(n=5000, w=64, h=48, seed=3):
    g = np.random.default_rng(seed)
    t = np.sort(g.integers(0, 200_000, n)).astype(np.int64)
    return ue.Events.from_arrays(g.integers(0, w, n).astype(np.uint16), g.integers(0, h, n).astype(np.uint16),
                     g.integers(0, 2, n).astype(np.uint8), t, geometry=(w, h))


def flip_one_byte(array):
    out = np.array(array, copy=True)
    out.view(np.uint8).reshape(-1)[out.nbytes // 2] ^= 1
    return out


def test_receipt_off_keeps_the_return():
    ev = synthetic()
    assert isinstance(ue.represent(ev, "count_image"), np.ndarray)
    assert isinstance(ue.represent(ev, "count_image", receipt=False), np.ndarray)
    with pytest.raises(TypeError):
        ue.represent(ev, "count_image", source="x.raw")


def test_receipt_matches_intact_tensor_and_survives_json():
    ev = synthetic()
    img, r = ue.represent(ev, "count_image", receipt=True)
    assert r["schema"] == "event_vision_sdk.receipt" and r["version"] == 1
    assert r["tensor"]["shape"] == list(img.shape) and r["tensor"]["dtype"] == img.dtype.str
    assert r["counts"]["read"] == len(ev) and r["counts"]["used"] == len(ev)
    assert R.verify(img, r)["ok"]
    assert R.verify(img, R.loads(R.dumps(r)))["ok"]
    assert r["selection"] == {"by": "none"}
    out = R.reproduce(r)
    assert not out["ok"] and "memory" in out["reason"]


def test_report_and_receipt_together():
    img, rep, r = ue.represent(synthetic(), "voxel_grid", bins=3, report=True, receipt=True)
    assert rep["used"] == r["counts"]["used"]
    assert R.verify(img, r)["ok"]


def test_verify_fails_on_one_byte_change():
    img, r = ue.represent(synthetic(), "time_surface", tau_us=10_000.0, receipt=True)
    bad = flip_one_byte(img)
    v = R.verify(bad, r)
    assert not v["ok"] and v["failed"] == ["sha256"]
    assert not R.verify(img.reshape(-1), r)["ok"]
    assert not R.verify(img.astype(np.float64), r)["ok"]


def test_verify_needs_only_numpy_and_the_file(tmp_path):
    img, r = ue.represent(synthetic(), "count_image", receipt=True)
    np.save(tmp_path / "t.npy", img)
    np.save(tmp_path / "bad.npy", flip_one_byte(img))
    (tmp_path / "r.json").write_text(R.dumps(r))
    code = ("import importlib.util, json, sys, numpy as np\n"
            "sys.modules['event_vision_sdk'] = None\n"
            "s = importlib.util.spec_from_file_location('rc', sys.argv[1]); m = importlib.util.module_from_spec(s); s.loader.exec_module(m)\n"
            "r = json.load(open(sys.argv[2]))\n"
            "print(m.verify(np.load(sys.argv[3]), r)['ok'], m.verify(np.load(sys.argv[4]), r)['ok'])\n")
    out = subprocess.run([sys.executable, "-I", "-c", code, R.__file__, str(tmp_path / "r.json"), str(tmp_path / "t.npy"),
                          str(tmp_path / "bad.npy")], capture_output=True, text=True, check=True)
    assert out.stdout.split() == ["True", "False"]


def _reproduces(r):
    out = R.reproduce(r)
    assert out["ok"], out["failed"]
    return out


@need(RAW)
def test_recording_represent_reproduces_on_reference_raw():
    rec = ue.open(str(RAW))
    img, r = rec.represent("count_image", receipt="full")
    assert R.verify(img, r)["ok"]
    assert r["source"]["sha256"] == R.file_sha256(str(RAW)) and r["source"]["size"] == RAW.stat().st_size
    assert r["reader"]["format"] == rec.format and r["reader"]["open"]["format"] == "raw"
    assert r["selection"]["by"] == "whole" and r["counts"]["read"] > 0
    assert r["ledger"]["state"] == rec.ledger().state
    out = _reproduces(r)
    assert out["checks"]["source_sha256"]


@need(RAW)
def test_stream_window_rvt_reproduces_on_reference_raw():
    rec = ue.open(str(RAW))
    stream = rec.stream(delta_t=50_000, layout="soa")
    for _ in range(20):
        window = next(stream)
    hist, r = ue.represent(window, "stacked_histogram", preset="rvt", receipt=True, source=rec, stream=stream)
    assert r["selection"]["by"] == "event_index" and r["selection"]["count"] == len(window)
    assert r["window"]["t_end"] - r["window"]["t_start"] == 50_000
    _reproduces(r)
    r2 = json.loads(json.dumps(r))
    r2["selection"]["offset"] += 1
    assert not R.reproduce(r2)["ok"]


@need(RAW)
def test_offset_selection_reproduces_and_a_changed_file_fails(tmp_path):
    rec = ue.open(str(RAW))
    events = rec.read(layout="soa")[1000:51000]
    vox, r = ue.represent(events, "voxel_grid", bins=5, receipt="full", source=rec, offset=1000)
    assert r["events"]["sha256"] != R.NOT_COMPUTED
    _reproduces(r)
    moved = tmp_path / "copy.raw"
    data = bytearray(RAW.read_bytes())
    data[-1] ^= 1
    moved.write_bytes(bytes(data))
    out = R.reproduce(r, path=moved)
    assert not out["ok"] and "source_sha256" in out["failed"]


@need(RAW)
def test_stacked_histogram_push_and_finish_receipts_reproduce():
    rec = ue.open(str(RAW))
    h = ue.repr.StackedHistogram("rvt", geometry=rec.geometry, receipt=True, source=rec)
    receipts = []
    stream = rec.stream(n_events=200_000, layout="soa")
    for _ in range(3):
        tensor, r = h.push(next(stream))
        receipts.append((tensor, r))
    stream.close()
    receipts.append(h.finish())
    assert sum(t.shape[0] for t, _ in receipts) == h.windows
    for tensor, r in receipts:
        assert R.verify(tensor, r)["ok"]
        if tensor.shape[0]:
            _reproduces(r)


@need(DAT)
def test_reproduce_on_dat():
    rec = ue.open(str(DAT))
    vox, r = rec.represent("voxel_grid", bins=4, receipt=True)
    assert r["reader"]["open"]["format"] == "dat"
    _reproduces(r)
    ts, r = ue.represent(rec.read(layout="soa")[:20_000], "time_surface", tau_us=20_000.0, receipt=True, source=rec, offset=0)
    _reproduces(r)


@need(H5)
def test_reproduce_on_hdf5():
    rec = ue.open(str(H5))
    img, r = rec.represent("count_image", receipt=True)
    _reproduces(r)
    stream = rec.stream(delta_t=50_000, layout="soa")
    for _ in range(5):
        window = next(stream)
    hist, r = ue.represent(window, "stacked_histogram", preset="rvt", receipt=True, source=rec, stream=stream)
    _reproduces(r)


@need(RAW)
def test_torch_window_dataset_and_collate_carry_receipts():
    torch = pytest.importorskip("torch")
    from event_vision_sdk.torch import EventDataset, FileDataset, collate, collate_packed
    ds = EventDataset(str(RAW), window_us=50_000, receipt=True)
    samples = [ds[i] for i in (3, 4, 5, 6)]
    for s in samples:
        assert R.verify(s["data"], s["receipt"])["ok"]
    _reproduces(samples[2]["receipt"])
    for fn in (collate, collate_packed):
        batch = fn(samples)
        assert isinstance(batch["receipt"], list) and len(batch["receipt"]) == 4
        assert R.verify(batch["data"], batch["receipt"])["ok"]
    batch = collate(samples)
    batch["data"]["t"][1, 0] += 1
    v = R.verify(batch["data"], batch["receipt"])
    assert not v["ok"] and v["failed"] == [1]
    files = FileDataset([str(RAW), str(RAW)], representation="count_image", receipt=True)
    pair = [files[0], files[1]]
    stacked = torch.utils.data.default_collate([p["data"] for p in pair])
    assert R.verify(stacked, [p["receipt"] for p in pair])["ok"]
    _reproduces(pair[0]["receipt"])
    events = FileDataset(str(RAW), receipt=True)[0]
    assert R.verify(events["data"], events["receipt"])["ok"]


def test_stacked_push_that_emits_no_window_still_has_a_receipt():
    g = np.random.default_rng(5)
    ev = ue.Events.from_arrays(g.integers(0, 64, 50).astype(np.uint16), g.integers(0, 48, 50).astype(np.uint16),
                               g.integers(0, 2, 50).astype(np.uint8), np.sort(g.integers(0, 10_000, 50)).astype(np.int64),
                               geometry=(64, 48))
    h = ue.repr.StackedHistogram("rvt", geometry=(64, 48), receipt=True)
    tensor, r = h.push(ev)
    assert tensor.shape[0] == 0 and r["windows"]["count"] == 0
    assert R.verify(tensor, r)["ok"]
    tensor, r = h.finish()
    assert tensor.shape[0] == 1 and r["windows"]["first"] == 0
    assert R.verify(tensor, r)["ok"]
