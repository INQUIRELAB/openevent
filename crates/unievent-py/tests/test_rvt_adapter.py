import os
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import event_vision_sdk as ue

torch = pytest.importorskip("torch")
ROOT = os.environ.get("EVENT_VISION_SDK_RVT_ROOT")
FIXTURE = Path(os.environ.get("EVENT_VISION_SDK_RVT_FIXTURE") or "/nonexistent")
CKPT = Path(os.environ.get("EVENT_VISION_SDK_RVT_CHECKPOINT", FIXTURE / "rvt-b.ckpt"))
SEQ = "17-10-12_16-51-41_1891500000_1951500000"
REPR = "stacked_histogram_dt=50_nbins=10"
needs_rvt = pytest.mark.skipif(not (ROOT and CKPT.is_file()), reason="needs EVENT_VISION_SDK_RVT_ROOT (an RVT checkout) and the RVT-B Gen1 checkpoint")


@pytest.fixture(scope="module")
def model():
    return ue.models.rvt(CKPT, variant="base", dataset="gen1", score_thresh=0.001)


@pytest.fixture(scope="module")
def model2024():
    return ue.models.rvt(CKPT, variant="base", dataset="gen1", score_thresh=0.001, preset="rvt_2024")


def test_missing_rvt_code_names_the_pinned_commit(monkeypatch):
    from event_vision_sdk import rvt
    monkeypatch.delenv("EVENT_VISION_SDK_RVT_ROOT", raising=False)
    with pytest.raises(ImportError, match=rvt.RVT_COMMIT):
        ue.models.rvt(CKPT)


def test_half_resolution_slice_is_torch_nearest_exact():
    x = torch.randint(0, 11, (2, 20, 720, 1280), dtype=torch.uint8)
    ref = torch.nn.functional.interpolate(x.float(), scale_factor=0.5, mode="nearest-exact").to(torch.uint8)
    assert torch.equal(x[..., 1::2, 1::2], ref)


@needs_rvt
def test_rvt_modules_do_not_leak_into_sys_modules(model, monkeypatch):
    mine = types.ModuleType("utils")
    monkeypatch.setitem(sys.modules, "utils", mine)
    ue.models.rvt(CKPT, variant="base", dataset="gen1")
    assert sys.modules["utils"] is mine
    assert not any(k.split(".")[0] in ("config", "data", "models", "modules") for k in sys.modules)


@needs_rvt
def test_too_large_a_recording_is_refused(model):
    ev = (np.array([0, 400], np.uint16), np.array([0, 10], np.uint16), np.array([0, 1], np.uint8), np.array([0, 10], np.int64))
    with pytest.raises(ValueError, match="at most 304x240"):
        model(types.SimpleNamespace(x=ev[0], y=ev[1], p=ev[2], t=ev[3], geometry=(640, 480)))


@needs_rvt
def test_state_is_reset_between_recordings(model):
    r = np.random.default_rng(0)
    n = 200_000
    ev = (r.integers(0, 304, n).astype(np.uint16), r.integers(0, 240, n).astype(np.uint16), r.integers(0, 2, n).astype(np.uint8), np.sort(r.integers(0, 400_000, n)).astype(np.int64))
    a, b = model(ev), model(ev)
    assert [d["t"] for d in a] == [(k + 1) * 50_000 for k in range(8)]
    assert all(np.array_equal(x["boxes"], y["boxes"]) and np.array_equal(x["scores"], y["scores"]) for x, y in zip(a, b))


@needs_rvt
@pytest.mark.skipif(not (FIXTURE / f"runs/rvtA/test/{SEQ}").is_dir(), reason="RVT fixture tensors are not on this machine")
def test_raw_recording_gives_the_detections_of_rvt_own_tensors(model2024):
    model = model2024
    h5py = pytest.importorskip("h5py")
    if not os.environ.get("HDF5_PLUGIN_PATH"):
        pytest.skip("the fixture is Blosc-compressed and HDF5_PLUGIN_PATH is not set")
    rep = FIXTURE / f"runs/rvtA/test/{SEQ}/event_representations_v2/{REPR}"
    ends = np.load(rep / "timestamps_us.npy").astype(np.int64)
    tensors = h5py.File(rep / "event_representations.h5", "r")["data"][:]
    got = model(str(FIXTURE / f"in3/test/{SEQ}_td.dat.h5"), ends=ends)
    model.reset()
    want = model.step(tensors)
    model.reset()
    assert [d["t"] for d in got] == ends.tolist()
    for g, w in zip(got, want):
        assert g["labels"].tolist() == w["labels"].tolist()
        np.testing.assert_allclose(g["boxes"], w["boxes"], atol=1e-3)
        np.testing.assert_allclose(g["scores"], w["scores"], atol=1e-4)


def test_rvt_preset_drops_events_that_step_back_in_time():
    from event_vision_sdk.input import Input
    r = np.random.default_rng(2)
    n = 20_000
    x, y, p = r.integers(0, 304, n).astype(np.uint16), r.integers(0, 240, n).astype(np.uint16), r.integers(0, 2, n).astype(np.uint8)
    t = np.sort(r.integers(0, 200_000, n)).astype(np.int64)
    t[5000:5003] = t[4999] - 1000
    keep = t >= np.maximum.accumulate(t)
    input = Input(preset="rvt", bins=10, window_us=50_000)

    def windows(blocks):
        return np.stack([w.tensor.numpy() for w in input.windows(blocks, (304, 240), origin=0, in_order=True)])

    got = windows([(x[:5000], y[:5000], p[:5000], t[:5000]), (x[5000:], y[5000:], p[5000:], t[5000:])])
    assert keep.sum() == n - 3
    assert np.array_equal(got, windows([(x[keep], y[keep], p[keep], t[keep])]))


@needs_rvt
def test_labels_renumber_and_drop_classes(model):
    r = np.random.default_rng(1)
    n = 200_000
    ev = (r.integers(0, 304, n).astype(np.uint16), r.integers(0, 240, n).astype(np.uint16), r.integers(0, 2, n).astype(np.uint8), np.sort(r.integers(0, 400_000, n)).astype(np.int64))
    mapped = ue.models.rvt(CKPT, variant="base", dataset="gen1", score_thresh=0.001, labels={"pedestrian": 5})
    for a, b in zip(model(ev), mapped(ev)):
        keep = a["labels"] == 1
        assert np.array_equal(a["boxes"][keep], b["boxes"]) and np.array_equal(b["labels"], np.full(int(keep.sum()), 5))
    with pytest.raises(ValueError, match="two-wheeler"):
        ue.models.rvt(CKPT, variant="base", dataset="gen1", labels={"two-wheeler": 0})


def test_detection_map_scores_a_recurrent_model_per_recording():
    pytest.importorskip("torchmetrics")
    from event_vision_sdk.input import Input, Window
    from event_vision_sdk.rvt import RVT

    settings = Input()

    class Labelled:
        input = Input(downsample=2)

        def windows(self, input=None):
            assert input is settings
            target = [{"boxes": np.array([[1, 2, 30, 40]], np.float32), "labels": np.array([0])}, {"boxes": np.zeros((0, 4), np.float32), "labels": np.zeros(0, np.int64)}]
            one = np.zeros((20, 240, 304), np.uint8)
            yield Window(one, 100_000, 150_000, (304, 240), True, "rec", (target[0],))
            yield Window(one, 300_000, 350_000, (304, 240), False, "rec", (target[1],))

    calls = []

    class Fake:
        predictions = RVT.predictions
        _fits = RVT._fits
        input, labels, classes, geometry, dataset = settings, None, ("car",), (304, 240), "gen1"

        def reset(self):
            calls.append("reset")

        def step(self, window, detect=True):
            calls.append(detect)
            return [{"boxes": np.array([[2, 4, 60, 80]], np.float32), "scores": np.array([0.9], np.float32), "labels": np.array([0])}]

    result = ue.metrics.detection_map(Fake(), Labelled())
    assert calls == ["reset", True, True, "reset"] and result["map"] == 1.0


@needs_rvt
def test_origin_starts_windows_before_the_first_event(model):
    r = np.random.default_rng(1)
    n = 50_000
    ev = (r.integers(0, 304, n).astype(np.uint16), r.integers(0, 240, n).astype(np.uint16), r.integers(0, 2, n).astype(np.uint8), np.sort(r.integers(120_000, 300_000, n)).astype(np.int64))
    assert [d["t"] for d in model(ev)] == [150_000, 200_000, 250_000, 300_000]
    assert [d["t"] for d in model(ev, origin=0)] == [(k + 1) * 50_000 for k in range(6)]


@needs_rvt
@pytest.mark.skipif(not (FIXTURE / f"ref/gen1/test/{SEQ}").is_dir(), reason="released RVT Gen1 tensors are not on this machine")
def test_default_preset_gives_the_detections_of_the_released_gen1_tensors(model):
    h5py = pytest.importorskip("h5py")
    if not os.environ.get("HDF5_PLUGIN_PATH"):
        pytest.skip("the released tensors are Blosc-compressed and HDF5_PLUGIN_PATH is not set")
    rep = FIXTURE / f"ref/gen1/test/{SEQ}/event_representations_v2/{REPR}"
    ts = np.load(rep / "timestamps_us.npy").astype(np.int64)
    tensors = h5py.File(rep / "event_representations.h5", "r")["data"][:]
    got = model(str(FIXTURE / f"in470/test/{SEQ}_td.dat.h5"), origin=0)[:len(ts)]
    model.reset()
    want = model.step(tensors)
    model.reset()
    assert [d["t"] for d in got] == ts[:, 1].tolist()
    for g, w in zip(got, want):
        assert g["labels"].tolist() == w["labels"].tolist()
        np.testing.assert_allclose(g["boxes"], w["boxes"], atol=1e-3)
        np.testing.assert_allclose(g["scores"], w["scores"], atol=1e-4)


@needs_rvt
def test_gen1_weights_with_no_saved_settings_read_the_released_tensors_recipe(model):
    assert (model.input.params["preset"], model.input.anchor, model.input.window_us) == ("rvt", "grid", 50_000)
