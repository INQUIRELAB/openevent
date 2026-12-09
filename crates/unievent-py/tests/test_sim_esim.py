import math

import numpy as np
import pytest

from event_vision_sdk import sim_esim

cp = pytest.importorskip("cupy")
try:
    _GPU = cp.cuda.runtime.getDeviceCount() > 0
except Exception:
    _GPU = False
gpu = pytest.mark.skipif(not _GPU, reason="needs a CUDA device")


def test_lin_log_lut_follows_v2e():
    lut = sim_esim.lin_log_lut(20.0)
    assert lut.dtype == np.float32 and lut.shape == (256,)
    assert lut[0] == 0.0
    assert abs(float(lut[255]) - math.log(255.0)) < 1e-6
    assert np.all(np.diff(lut) > 0)


def test_log_lut_is_monotone():
    lut = sim_esim.log_lut(1e-3)
    assert lut.shape == (256,) and np.all(np.diff(lut) > 0)


def _frames():
    k = np.arange(6, dtype=np.int64)[:, None]
    i = np.arange(128, dtype=np.int64)[None, :]
    return ((i * 37 + k * k * 29) % 256).astype(np.uint8).reshape(6, 8, 16)


@gpu
def test_single_pixel_hand_count():
    lut = np.zeros(256, np.float32)
    lut[20] = 0.5
    sim = sim_esim.EsimGpu(1, 1, 0.2, 0.2, 0, lut=lut)
    ev = sim.push(np.array([[[10]], [[20]]], np.uint8), [0, 1000])
    assert len(ev) == 2
    assert ev.t.get().tolist() == [400, 800]
    assert ev.p.get().tolist() == [1, 1]


@gpu
def test_events_sorted_and_tensor_agrees():
    fr = _frames()
    ts = np.arange(6, dtype=np.int64) * 1_000_000 + 1_000_000
    ev = sim_esim.EsimGpu(16, 8).push(fr, ts)
    t, x, y, p = ev.t.get(), ev.x.get().astype(np.int64), ev.y.get().astype(np.int64), ev.p.get()
    assert len(t) > 0
    key = np.lexsort((p, x, y, t))
    assert np.array_equal(key, np.arange(len(t)))
    bin_ns = 2_000_000
    out = cp.zeros((3, 2, 8, 16), cp.uint32)
    sim_esim.EsimGpu(16, 8).fill(fr, ts, out, int(ts[0]), bin_ns)
    ref = np.zeros((3, 2, 8, 16), np.uint32)
    b = (t - ts[0]) // bin_ns
    keep = (b >= 0) & (b < 3)
    np.add.at(ref, (b[keep], (p[keep] > 0).astype(np.int64), y[keep], x[keep]), 1)
    assert np.array_equal(out.get(), ref)


@gpu
def test_split_pushes_equal_one_push():
    fr = _frames()
    ts = np.arange(6, dtype=np.int64) * 1_000_000 + 1_000_000
    one = sim_esim.EsimGpu(16, 8).push(fr, ts).raw.get()
    sim = sim_esim.EsimGpu(16, 8)
    parts = [sim.push(fr[:3], ts[:3]), sim.push(fr[3:], ts[3:])]
    two = np.concatenate([e.raw.get() for e in parts if e is not None])
    assert np.array_equal(one, two)


@gpu
def test_rejects_bad_input():
    sim = sim_esim.EsimGpu(4, 4)
    with pytest.raises(TypeError):
        sim.push(np.zeros((2, 4, 4), np.float32), [0, 1])
    with pytest.raises(ValueError):
        sim.push(np.zeros((2, 4, 4), np.uint8), [5, 5])
    with pytest.raises(ValueError):
        sim_esim.EsimGpu(0, 4)
