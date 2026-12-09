import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import event_vision_sdk as ue
from conftest import synth_events
from event_vision_sdk import _live
from event_vision_sdk.input import Input
from event_vision_sdk.rvt import _recipe

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="the live pipeline runs on Linux")

BOXES = [("t", "<u8"), ("x", "<f4"), ("y", "<f4"), ("w", "<f4"), ("h", "<f4"), ("class_id", "u1"), ("class_confidence", "<f4"), ("track_id", "<u4")]


def stub(tmp_path, input=None, name="weights.pt", body=b"weights"):
    path = tmp_path / name
    path.write_bytes(body)
    chosen = input or Input(preset="rvt", anchor="rvt")
    chosen.save(path, model="rvt")
    return SimpleNamespace(checkpoint=str(path), input=chosen, variant="base", geometry=(1280, 720), classes=("a", "b", "c"), in_res=(384, 640),
                           downsample=2, score_thresh=0.25, settings_from_file=True, device=SimpleNamespace(type="cpu"))


@pytest.fixture
def raw(tmp_path):
    path = tmp_path / "rec.raw"
    ue.write_raw(str(path), synth_events(20000, w=1280, h=720, span=2_000_000, seed=3, t0=1_000_000), format="evt3")
    return str(path)


def labels(path, times):
    boxes = np.zeros(len(times), BOXES)
    boxes["t"] = times
    np.save(path, boxes)
    return str(path)


def test_key_follows_checkpoint_bytes_and_settings(tmp_path):
    base = stub(tmp_path)
    key = _live.engine_key(base, "10.0")[0]
    assert _live.engine_key(stub(tmp_path, name="same.pt"), "10.0")[0] == key
    assert _live.engine_key(stub(tmp_path, name="other.pt", body=b"other"), "10.0")[0] != key
    assert _live.engine_key(stub(tmp_path, input=Input(preset="rvt_2024", anchor="rvt"), name="set.pt"), "10.0")[0] != key
    assert _live.engine_key(stub(tmp_path, input=Input(preset="rvt", anchor="rvt", bins=5), name="bins.pt"), "10.0")[0] != key
    assert _live.engine_key(base, "10.1")[0] != key


def test_sidecar_edited_after_load_raises(tmp_path, raw, monkeypatch):
    model = stub(tmp_path)
    side = model.checkpoint + ".input.json"
    card = json.load(open(side))
    card["input"]["params"]["preset"] = "rvt_2024"
    json.dump(card, open(side, "w"))
    monkeypatch.setattr(_live, "_no_engine_reason", lambda: "no TensorRT on this machine")
    with pytest.raises(ValueError, match="load the checkpoint again"):
        _live.live(model, raw)


def test_engine_builds_on_miss_and_not_on_hit(tmp_path, monkeypatch):
    monkeypatch.setenv("EVENT_VISION_SDK_CACHE", str(tmp_path / "cache" / "tensors"))
    monkeypatch.setattr(_live, "_trt_python", lambda: (sys.executable, "10.0"))
    calls = []

    def build(model, py, version, folder, key, settings):
        calls.append(key)
        os.makedirs(folder)
        with open(os.path.join(folder, "meta.json"), "w") as f:
            json.dump(dict(settings=settings), f)
        return 7.0

    monkeypatch.setattr(_live, "_build_engine", build)
    model = stub(tmp_path)
    first = _live._engine(model)
    second = _live._engine(model)
    assert len(calls) == 1
    assert first[2] == 7.0 and second[2] == 0.0
    assert first[:2] == second[:2] and first[0].startswith(str(tmp_path / "cache" / "engines"))
    _live._engine(stub(tmp_path, input=Input(preset="rvt_2024", anchor="rvt"), name="set.pt"))
    assert len(calls) == 2


def test_engine_with_wrong_saved_settings_refuses(tmp_path, monkeypatch):
    monkeypatch.setenv("EVENT_VISION_SDK_CACHE", str(tmp_path / "cache" / "tensors"))
    monkeypatch.setattr(_live, "_trt_python", lambda: (sys.executable, "10.0"))
    model = stub(tmp_path)
    key = _live.engine_key(model, "10.0")[0]
    folder = tmp_path / "cache" / "engines" / key
    folder.mkdir(parents=True)
    (folder / "meta.json").write_text(json.dumps(dict(settings={})))
    with pytest.raises(RuntimeError, match="differ from its key"):
        _live._engine(model)


def test_window_ends_drop_windows_before_the_first_event(tmp_path, raw):
    model = stub(tmp_path)
    first = _live._first_time(raw)
    assert 1_000_000 <= first < 1_100_000
    L = model.input.window_us
    times = [first - 200_000, first + 100_000, first + 300_000]
    found = labels(tmp_path / "times.npy", times)
    plan = np.asarray([e for e, _ in model.input.plan(np.unique(times))], np.int64)
    ends = _live._window_ends(model, raw, found)
    assert len(ends) and len(ends) < len(plan)
    assert np.array_equal(ends, plan[plan - L >= first])


def test_window_ends_find_labels_beside_the_recording(tmp_path, raw):
    model = stub(tmp_path)
    first = _live._first_time(raw)
    labels(tmp_path / "rec_bbox.npy", [first + 100_000, first + 200_000])
    assert _live._window_ends(model, raw, None) is not None


def test_labels_outside_the_file_clock_raise(tmp_path, raw):
    model = stub(tmp_path)
    found = labels(tmp_path / "times.npy", [10, 20])
    with pytest.raises(ValueError, match="own clock"):
        _live._window_ends(model, raw, found)


def test_no_labels_goes_to_the_grid_and_says_so(tmp_path, raw, capsys):
    model = stub(tmp_path)
    assert _live._window_ends(model, raw, None) is None
    assert "50000 us grid" in capsys.readouterr().err


def test_grid_anchor_needs_no_labels(tmp_path, raw, capsys):
    model = stub(tmp_path, input=Input(preset="rvt", anchor="grid"))
    assert _live._window_ends(model, raw, None) is None
    assert capsys.readouterr().err == ""


def test_no_engine_goes_to_pytorch_and_says_so(tmp_path, raw, monkeypatch, capsys):
    monkeypatch.setattr(_live, "_no_engine_reason", lambda: "no TensorRT on this machine")
    run = _live.live(stub(tmp_path), raw)
    assert run.backend == "pytorch" and run.report["reason"] == "no TensorRT on this machine"
    assert "running PyTorch, not an engine: no TensorRT on this machine" in capsys.readouterr().err
    with pytest.raises(ValueError, match="tensors= needs the engine"):
        _live.live(stub(tmp_path), raw, tensors=str(tmp_path / "t"))
    with pytest.raises(ValueError, match="camera route needs the engine"):
        _live.live(stub(tmp_path), "camera")


def test_other_geometry_goes_to_pytorch(tmp_path, raw, monkeypatch, capsys):
    monkeypatch.setattr(_live, "_no_engine_reason", lambda: None)
    model = stub(tmp_path)
    model.geometry = (304, 240)
    assert _live.live(model, raw).backend == "pytorch"
    assert "1280x720" in capsys.readouterr().err


@pytest.mark.parametrize("preset,closed", [("rvt", False), ("rvt_2024", True)])
def test_arguments_come_from_the_settings(tmp_path, raw, monkeypatch, preset, closed):
    monkeypatch.setattr(_live, "_no_engine_reason", lambda: None)
    monkeypatch.setattr(_live, "_engine", lambda model: ("/e/engine", "/e/shim.so", 0.0))
    model = stub(tmp_path, input=Input(window_us=25_000, preset=preset, anchor="rvt", bins=5))
    first = _live._first_time(raw)
    found = labels(tmp_path / "times.npy", [first + 100_000, first + 300_000])
    run = _live.live(model, raw, labels=found, speed=0.5, record="r")
    out = tmp_path / "out"
    out.mkdir()
    args, env, work, got = run._arguments(str(out))
    assert got is closed and ("--closed" in args) is closed
    value = lambda flag: args[args.index(flag) + 1]
    assert value("--window-ms") == "25.0" and value("--bins") == "5" and value("--classes") == "3"
    assert value("--speed") == "0.5" and value("--nms-conf") == "0.25" and value("--engine") == "/e/engine"
    assert "--ds2" in args and "--grid" not in args and value("--preds") == str(out / "preds.bin")
    written = np.loadtxt(value("--window-ends"), dtype=np.int64)
    assert np.array_equal(written, run.ends if closed else run.ends - 1)
    assert "LD_LIBRARY_PATH" not in env


def test_arguments_on_the_grid(tmp_path, raw, monkeypatch):
    monkeypatch.setattr(_live, "_no_engine_reason", lambda: None)
    monkeypatch.setattr(_live, "_engine", lambda model: ("/e/engine", "/e/shim.so", 0.0))
    run = _live.live(stub(tmp_path), raw)
    args = run._arguments(str(tmp_path))[0]
    assert "--grid" in args and "--window-ends" not in args


def test_shipped_recipes():
    assert _recipe(None, "1mpx").to_dict() == Input(preset="rvt", anchor="rvt").to_dict()
    assert _recipe(None, "gen1").to_dict() == Input(preset="rvt", anchor="grid").to_dict()
    assert _recipe(None, "etram").to_dict() == Input(preset="rvt_2024", anchor="rvt").to_dict()
