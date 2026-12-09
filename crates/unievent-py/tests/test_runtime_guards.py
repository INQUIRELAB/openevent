import numpy as np
import pytest

from event_vision_sdk import EventWindows


def write_evt3(path, words, width, height):
    header = f"% format EVT3;height={height};width={width}\n% end\n".encode()
    path.write_bytes(header + np.asarray(words, dtype="<u2").tobytes())
    return str(path)


def test_indexed_windows_reject_negative_and_reversed_bounds(tmp_path):
    path = write_evt3(
        tmp_path / "ordered.raw", [0x8000, 0x8001, 0x60C8, 0, 0x2801, 0x8002], 16, 16
    )
    index, _, _ = EventWindows.build_ueidx5(path, workers=1)
    reader = EventWindows.open_fast(path, index_path=index)
    assert len(reader.arrays(0, 4500)[0]) == 1
    for start, end in [(-1, 4500), (4500, 4499)]:
        with pytest.raises(ValueError, match="invalid indexed window"):
            reader.arrays(start, end)
        with pytest.raises(ValueError, match="invalid indexed window"):
            reader.arrays_batch([0, start], [4500, end])
        with pytest.raises(ValueError, match="invalid indexed window"):
            reader.arrays_batch_views([0, start], [4500, end])


@pytest.fixture
def cuda_stream():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    from event_vision_sdk.input import Input
    from event_vision_sdk.gpu import RvtStream

    def stream(paths, ends, width, height, batch):
        return RvtStream(
            paths, height=height, width=width, batch=batch, readers=1,
            input=Input(window_us=300, preset="rvt_2024", bins=1), window_ends=ends,
        )

    return torch, stream


def test_stream_carry_capacity_preserves_all_tensor_cells(tmp_path, cuda_stream, monkeypatch):
    torch, stream = cuda_stream
    monkeypatch.setenv("EVS_GPU_CHUNK_MB", "24")
    width, height = 1280, 54
    cells = np.repeat(np.arange(0, width, 4, dtype="<u2") | 0x2800, 256)
    rows = np.empty((height, len(cells) + 1), dtype="<u2")
    rows[:, 0] = np.arange(height)
    rows[:, 1:] = cells
    words = np.concatenate(([0x8000, 0x8001, 0x60C8], rows.ravel(), [0x8002]))
    path = write_evt3(tmp_path / "carries.raw", words, width, height)
    assert width // 4 * height * 31 == 535680
    for config in ("dense", "sparse"):
        ends = list(range(4300, 4331))
        paths = [path]
        schedules = [ends]
        if config == "sparse":
            empty = write_evt3(tmp_path / "empty.raw", [0x8000, 0x8001], width, height)
            paths.append(empty)
            schedules.append([4300])
        seen = 0
        for file_idx, _, batch in stream(paths, schedules, width, height, 31):
            assert torch.count_nonzero(batch).item() == 0
            if file_idx == 0:
                seen += len(batch)
        assert seen == 31


def test_stream_rejects_late_time_high_regression_before_first_batch(tmp_path, cuda_stream, monkeypatch):
    _, stream = cuda_stream
    monkeypatch.setenv("EVS_GPU_CHUNK_MB", "1")
    words = np.full((1 << 19) + 8, 0x60C8, dtype="<u2")
    words[:7] = [0x8000, 0x8001, 0x60C8, 0, 0x2801, 0x8002, 0x8001]
    path = write_evt3(tmp_path / "regression.raw", words, 16, 16)
    result = iter(stream([path], [[4500, 20000]], 16, 16, 1))
    with pytest.raises(RuntimeError, match="TIME_HIGH goes back without a wrap"):
        next(result)
