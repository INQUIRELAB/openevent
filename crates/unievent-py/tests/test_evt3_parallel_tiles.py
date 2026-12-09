import os

import numpy as np
import pytest

import event_vision_sdk as ue
from event_vision_sdk import serve


def split_header(data):
    at = 0
    while data[at:at + 1] == b"%":
        at = data.index(b"\n", at) + 1
    return data[:at], data[at:]


def big_recording(path, copies):
    head, payload = split_header(ue.sample_evt3_path().read_bytes())
    w = np.frombuffer(payload[:len(payload) & ~1], "<u2")
    high = (w >> 12) == 0x8
    span = int((w[high] & 0xFFF).max()) + 1
    assert copies * span < 4096
    parts = []
    for k in range(copies):
        c = w.copy()
        c[high] = (c[high] & 0xF000) | ((c[high] & 0xFFF) + k * span)
        parts.append(c)
    path.write_bytes(head + np.concatenate(parts).tobytes())
    return path


def decoded_tiles(events, width, height, grid):
    x, y, p = events["x"].astype(np.int64), events["y"].astype(np.int64), events["p"].astype(np.int64)
    tx = np.where(x < width, x * grid // width, grid - 1)
    out = np.zeros((2, grid, grid), np.uint64)
    np.add.at(out, (p, y * grid // height, tx), 1)
    return out


@pytest.fixture(scope="module")
def big(tmp_path_factory):
    path = big_recording(tmp_path_factory.mktemp("tiles") / "big.raw", 8)
    return path, np.asarray(ue.open(str(path)).read())


def test_the_fixture_is_large_enough_to_run_in_parallel(big):
    path, ev = big
    assert path.stat().st_size > 512 << 10 and len(ev) > 200_000


@pytest.mark.parametrize("grid", [1, 8, 13, 64])
def test_parallel_in_memory_counts_match_the_decoder(big, grid):
    path, ev = big
    _, payload = split_header(path.read_bytes())
    want = decoded_tiles(ev, 304, 240, grid)
    runs = [serve.tile_activity(payload, 304, 240, grid, threads=n) for n in (1, 2, 8, 32, None)]
    for a in runs:
        np.testing.assert_array_equal(a.neg, want[0])
        np.testing.assert_array_equal(a.pos, want[1])
        assert a.total == len(ev) and a.words == runs[0].words


def test_parallel_windows_match_the_decoder(big, tmp_path):
    path, ev = big
    t = ev["t"].astype(np.int64)
    n = len(t)
    windows = [(int(t[0]), int(t[-1]) + 1), (int(t[n // 7]), int(t[6 * n // 7])), (int(t[n // 3]) + 1, int(t[n // 3]) + 50_000), (-10, 10**12), (int(t[n // 2]), int(t[n // 2]) + 1)]
    ix = tmp_path / "big.tiles"
    for t0, t1 in windows:
        sel = ev[(t >= t0) & (t < t1)]
        want = decoded_tiles(sel, 304, 240, 8)
        runs = [serve.window_tile_activity(path, t0, t1, index_path=ix, threads=k) for k in (1, 3, 8, 32, None)]
        for a in runs:
            np.testing.assert_array_equal(a.neg, want[0])
            np.testing.assert_array_equal(a.pos, want[1])
            assert a.total == len(sel) and a.words == runs[0].words
    assert ix.read_bytes()[:8] == b"OETILES1"


def test_a_rewritten_file_is_read_again(tmp_path):
    path = big_recording(tmp_path / "grow.raw", 3)
    first = serve.window_tile_activity(path, -1, 10**12, threads=8)
    big_recording(path, 6)
    os.utime(path, ns=(1, 1))
    ev = np.asarray(ue.open(str(path)).read())
    again = serve.window_tile_activity(path, -1, 10**12, threads=8)
    assert again.total == len(ev) > first.total


def test_same_size_file_replacement_invalidates_persisted_index(tmp_path):
    head = b"% evt 3.0\n% format EVT3;height=48;width=64\n% end\n"
    a = tmp_path / "a.raw"
    b = tmp_path / "b.raw"
    ix = tmp_path / "a.oetiles"
    w1 = np.array([0x8001, 0x8002, 0x0001, 0x2001, 0x2002], np.uint16)
    w2 = np.array([0x8001, 0x8003, 0x0001, 0x2001, 0x2002], np.uint16)
    a.write_bytes(head + w1.tobytes())
    b.write_bytes(head + w2.tobytes())
    assert serve.window_tile_activity(a, 8192, 12288, index_path=ix).total == 2
    os.replace(b, a)
    assert serve.window_tile_activity(a, 8192, 12288, index_path=ix).total == 0
    assert serve.window_tile_activity(a, 12288, 16384, index_path=ix).total == 2


def test_in_place_overwrite_with_restored_mtime_invalidates_warm_and_cold_index(tmp_path):
    head = b"% evt 3.0\n% format EVT3;height=48;width=64\n% end\n"
    a = tmp_path / "ov.raw"
    ix = tmp_path / "ov.oetiles"
    w1 = np.array([0x8001, 0x8002, 0x0001, 0x2001, 0x2002], np.uint16)
    w2 = np.array([0x8001, 0x8003, 0x0001, 0x2001, 0x2002], np.uint16)
    a.write_bytes(head + w1.tobytes())
    st0 = a.stat()
    assert serve.window_tile_activity(a, 8192, 12288, index_path=ix).total == 2
    with open(a, "r+b") as f:
        f.seek(0)
        f.write(head + w2.tobytes())
    os.utime(a, ns=(st0.st_atime_ns, st0.st_mtime_ns))
    assert a.stat().st_ino == st0.st_ino and a.stat().st_mtime_ns == st0.st_mtime_ns
    assert serve.window_tile_activity(a, 8192, 12288, index_path=ix).total == 0
    assert serve.window_tile_activity(a, 12288, 16384, index_path=ix).total == 2
