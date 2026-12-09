import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")

import event_vision_sdk as ue
from event_vision_sdk.gpu import RvtStream
from event_vision_sdk.input import Input


def recording(path, H, W, n, T, seed):
    g = np.random.default_rng(seed)
    t = np.sort(g.integers(0, T, n)).astype(np.int64)
    x = g.integers(0, W, n).astype(np.uint16)
    y = g.integers(0, H, n).astype(np.uint16)
    p = g.integers(0, 2, n).astype(np.uint8)
    ue.write_raw(str(path), (x, y, p, t), format="evt3", geometry=(W, H))


def windows(path, H, W, fill, downsample=1, resize="sum"):
    st = RvtStream([str(path)], height=H, width=W, batch=4, producers=1, fill=fill, resize=resize,
                   input=Input(window_us=50_000, downsample=downsample, preset="rvt_2024"))
    out = torch.cat([o.cpu() for _, _, o in st])
    return st.native_files, out


@pytest.mark.parametrize("fill", ["auto", "base"])
def test_nearest_downsample_keeps_the_odd_pixels_of_the_full_histogram(tmp_path, fill):
    H, W = 96, 128
    f = tmp_path / "r.raw"
    recording(f, H, W, 400_000, 530_000, 5)
    n1, full = windows(f, H, W, fill)
    n2, near = windows(f, H, W, fill, downsample=2, resize="nearest")
    assert n1 == n2 == 1
    assert near.shape == (11, 20, H // 2, W // 2)
    assert torch.equal(near, full[:, :, 1::2, 1::2])
    _, summed = windows(f, H, W, fill, downsample=2)
    assert not torch.equal(near, summed)


def test_resize_must_be_sum_or_nearest():
    with pytest.raises(ValueError):
        RvtStream([], height=8, width=8, batch=1, resize="bilinear")


@pytest.mark.parametrize("fill", ["auto", "base"])
def test_explicit_ends_preserve_overlap_gaps_and_closed_boundaries(tmp_path, fill):
    height, width = 96, 128
    path = tmp_path / "schedule.raw"
    times = np.array([0, 19, 20, 21, 30, 100, 120, 121, 130, 350, 399, 400, 401])
    x = np.arange(1, len(times) + 1, dtype=np.uint16)
    y = np.ones_like(x)
    p = (x % 2).astype(np.uint8)
    ue.write_raw(str(path), (x, y, p, times), format="evt3", geometry=(width, height))
    ends = [120, 130, 280, 400, 490, 1000]
    stream = RvtStream(
        [str(path)], height=height, width=width, batch=2, producers=1, fill=fill,
        input=Input(window_us=100, preset="rvt_2024"), window_ends=[ends],
    )
    batches = [(j, output.cpu()) for _, j, output in stream]
    assert [j for j, _ in batches] == [0, 2, 4]
    actual = torch.cat([output for _, output in batches])
    expected = torch.zeros((len(ends), 20, height, width), dtype=torch.uint8)
    for w, end in enumerate(ends):
        positions = np.flatnonzero((times >= end - 100) & (times <= end))
        if positions.size:
            start, stop = times[positions[[0, -1]]]
            for i in positions:
                bin_index = min(9, 10 * (times[i] - start) // max(stop - start, 1))
                expected[w, 10 * p[i] + bin_index, y[i], x[i]] += 1
    assert stream.native_files == 1
    assert stream.k7_files == (fill == "auto")
    assert torch.equal(actual, expected)
