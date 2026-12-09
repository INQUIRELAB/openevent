import os

import numpy as np
import pytest

import event_vision_sdk as evs
from event_vision_sdk import cuda

DATA = os.environ.get("EVS_GPU_TEST_RAW", "")

pytestmark = pytest.mark.skipif(not os.path.isfile(DATA), reason="set EVS_GPU_TEST_RAW to an EVT 3.0 recording and run on an NVIDIA machine")


def _cpu_counts(path, first, count, window_us):
    r = evs.read(path)
    w, h = r.geometry
    t = r.records["t"]
    out = np.zeros((count, 2, h, w), dtype=np.int64)
    for k in range(count):
        s = r.records[(t >= (first + k) * window_us) & (t < (first + k + 1) * window_us)]
        np.add.at(out[k], (s["p"].astype(np.int64), s["y"].astype(np.int64), s["x"].astype(np.int64)), 1)
    return out


def test_open_gpu_matches_cpu_counts():
    rec = cuda.open_gpu(DATA, window_us=50_000, bins=1, cutoff=255)
    assert rec.windows > 3 and rec.events > 0
    arr = rec.fill(1, 3)
    assert arr.shape[0] == 3 and arr.dtype == "uint8"
    assert arr.__dlpack_device__()[0] == 2
    got = arr.numpy().astype(np.int64)
    assert np.array_equal(got, _cpu_counts(DATA, 1, 3, 50_000))


def test_fill_rejects_window_past_end():
    rec = cuda.open_gpu(DATA, window_us=50_000, bins=1, cutoff=255)
    with pytest.raises(ValueError):
        rec.fill(rec.windows + 1, 1)


def test_open_gpu_rejects_other_formats(tmp_path):
    p = tmp_path / "x.csv"
    p.write_text("1,2,3,4\n")
    with pytest.raises(ValueError):
        cuda.open_gpu(str(p))
