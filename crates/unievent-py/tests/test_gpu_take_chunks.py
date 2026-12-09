import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")

import event_vision_sdk as ue
from event_vision_sdk.gpu import RvtStream, take_bytes
from event_vision_sdk.input import Input


def recording(path, H, W, n, T, seed):
    g = np.random.default_rng(seed)
    t = np.sort(g.integers(0, T, n)).astype(np.int64)
    x = g.integers(0, W, n).astype(np.uint16)
    y = g.integers(0, H, n).astype(np.uint16)
    p = g.integers(0, 2, n).astype(np.uint8)
    ue.write_raw(str(path), (x, y, p, t), format="evt3", geometry=(W, H))


def windows(path, H, W, batch):
    st = RvtStream([str(path)], height=H, width=W, batch=batch, producers=1, input=Input(window_us=50_000, preset="rvt_2024"))
    out = [(j0, o.cpu().clone()) for _, j0, o in st]
    return st.native_files, out


def test_take_bytes_reads_the_environment(monkeypatch):
    monkeypatch.delenv("EVS_GPU_TAKE_BYTES", raising=False)
    assert take_bytes() == 4 << 30
    monkeypatch.setenv("EVS_GPU_TAKE_BYTES", "12345")
    assert take_bytes() == 12345


@pytest.mark.parametrize("batch", [3, 8])
def test_chunked_fill_gives_the_same_windows_as_one_take(tmp_path, monkeypatch, batch):
    H, W = 48, 64
    f = tmp_path / "r.raw"
    recording(f, H, W, 60_000, 1_030_000, 3)
    monkeypatch.delenv("EVS_GPU_TAKE_BYTES", raising=False)
    n1, a = windows(f, H, W, batch)
    monkeypatch.setenv("EVS_GPU_TAKE_BYTES", "1")
    n2, b = windows(f, H, W, batch)
    assert n1 == n2 == 1
    assert [j for j, _ in a] == [j for j, _ in b]
    assert all(o.shape[0] <= batch for _, o in b)
    assert torch.equal(torch.cat([o for _, o in a]), torch.cat([o for _, o in b]))
    assert sum(o.shape[0] for _, o in b) == 21
