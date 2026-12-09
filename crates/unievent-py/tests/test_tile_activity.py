import numpy as np
import pytest

import event_vision_sdk as ue
from event_vision_sdk import serve


def payload(path):
    data = path.read_bytes()
    at = 0
    while data[at:at + 1] == b"%":
        at = data.index(b"\n", at) + 1
    return data[at:]


def decoded_tiles(events, width, height, grid):
    x, y, p = events["x"].astype(np.int64), events["y"].astype(np.int64), events["p"].astype(np.int64)
    tx = np.where(x < width, x * grid // width, grid - 1)
    ty = y * grid // height
    out = np.zeros((2, grid, grid), np.uint64)
    np.add.at(out, (p, ty, tx), 1)
    return out


def test_sample_path_is_a_bundled_evt3_recording():
    path = ue.sample_evt3_path()
    assert path.is_file() and 60_000 <= path.stat().st_size <= 110_000
    rec = ue.open(str(path))
    assert rec.format == "EVT3" and tuple(rec.geometry) == (304, 240)
    assert len(rec.read()) > 25_000


@pytest.mark.parametrize("grid", [1, 8, 13, 64])
def test_tile_activity_matches_a_full_decode(grid):
    path = ue.sample_evt3_path()
    events = np.asarray(ue.open(str(path)).read())
    want = decoded_tiles(events, 304, 240, grid)
    raw = payload(path)
    for buf in (raw, np.frombuffer(raw, np.uint8), bytearray(raw), memoryview(raw)):
        a = serve.tile_activity(buf, 304, 240, grid)
        assert a.counts.shape == (grid, grid) and a.counts.dtype == np.uint64
        np.testing.assert_array_equal(a.neg, want[0])
        np.testing.assert_array_equal(a.pos, want[1])
        np.testing.assert_array_equal(a.counts, want[0] + want[1])
        assert a.total == len(events) and a.words == len(raw) // 2


def test_window_tile_activity_matches_decoded_windows(tmp_path):
    path = ue.sample_evt3_path()
    events = np.asarray(ue.open(str(path)).read())
    ix = tmp_path / "sample.tiles"
    for t0, t1 in [(0, 50_000), (100_000, 150_000), (123_456, 123_457), (480_000, 900_000), (-10, 10**9)]:
        sel = events[(events["t"] >= t0) & (events["t"] < t1)]
        want = decoded_tiles(sel, 304, 240, 8)
        a = serve.window_tile_activity(path, t0, t1, index_path=ix)
        np.testing.assert_array_equal(a.counts, want[0] + want[1])
        np.testing.assert_array_equal(a.pos, want[1])
        assert a.total == len(sel)
    assert ix.is_file() and ix.read_bytes()[:8] == b"OETILES1"
    again = serve.window_tile_activity(path, 100_000, 150_000, index_path=ix)
    assert again.total == int(((events["t"] >= 100_000) & (events["t"] < 150_000)).sum())


def test_tile_activity_rejects_bad_grids_and_buffers():
    with pytest.raises(ValueError):
        serve.tile_activity(b"\x00\x80", 304, 240, 0)
    with pytest.raises(ValueError):
        serve.tile_activity(b"\x00\x80", 304, 240, 65)
    with pytest.raises(ValueError):
        ue._native.evt3_tile_activity([1, 2], 304, 240)
    empty = serve.tile_activity(b"", 304, 240)
    assert empty.total == 0 and empty.words == 0


def test_mid_stream_counts_events_before_the_first_clock_word():
    words = np.array([0x0005, 0x2003, 0x2004, 0x8001, 0x2005], np.uint16)
    assert serve.tile_activity(words.tobytes(), 64, 48).total == 0
    assert serve.tile_activity(words.tobytes(), 64, 48, mid_stream=True).total == 3
