import numpy as np
import pytest

import event_vision_sdk as ue


def _columns(blocks):
    blocks = [np.asarray(b) for b in blocks]
    blocks = [b for b in blocks if len(b)]
    return {k: np.concatenate([np.asarray(b[k]).astype(np.int64) for b in blocks]) for k in ("x", "y", "p", "t")}


@pytest.mark.parametrize("fmt", ["evt2", "evt3"])
def test_replay_gives_the_file_readers_events(tmp_path, fmt):
    rng = np.random.default_rng(7)
    n = 200_000
    ev = np.zeros(n, dtype=[("x", "<u2"), ("y", "<u2"), ("p", "<i2"), ("t", "<i8")])
    ev["t"] = np.sort(rng.integers(0, 3_000_000, n))
    ev["x"] = rng.integers(0, 1280, n)
    ev["y"] = rng.integers(0, 720, n)
    ev["p"] = rng.integers(0, 2, n)
    path = str(tmp_path / f"rec_{fmt}.raw")
    ue.write(path, ev, format=fmt, geometry=(1280, 720))
    want = _columns(ue.open(path).stream(n_events=50_000))
    cam = ue.live.replay(path, speed=0)
    got = _columns(cam.stream(n_events=50_000))
    ledger = cam.stop()
    assert ledger.records == [] and cam.ledger_clean
    assert len(want["t"]) == n
    for k in want:
        np.testing.assert_array_equal(got[k], want[k])


@pytest.mark.parametrize("fmt,cut", [("evt2", 3), ("evt3", 1), ("evt21", 5)])
def test_a_file_cut_mid_word_does_not_replay_clean(tmp_path, fmt, cut):
    n = 50_000
    ev = np.zeros(n, dtype=[("x", "<u2"), ("y", "<u2"), ("p", "<i2"), ("t", "<i8")])
    ev["t"] = np.arange(n) * 10
    w, h = (320, 320) if fmt == "evt21" else (1280, 720)
    ev["x"] = np.arange(n) % w
    ev["y"] = np.arange(n) % h
    path = tmp_path / f"rec_{fmt}.raw"
    ue.write(str(path), ev, format=fmt, geometry=(w, h))
    whole = ue.live.replay(str(path), speed=0)
    list(whole.stream(n_events=50_000))
    whole.stop()
    assert whole.clean
    data = path.read_bytes()
    path.write_bytes(data[:-cut])
    cam = ue.live.replay(str(path), speed=0)
    list(cam.stream(n_events=50_000))
    cam.stop()
    assert not cam.clean and not cam.ledger_clean


def test_evt21_replay_keeps_the_geometry_the_file_declares(tmp_path):
    n = 50_000
    ev = np.zeros(n, dtype=[("x", "<u2"), ("y", "<u2"), ("p", "<i2"), ("t", "<i8")])
    ev["t"] = np.arange(n) * 10
    ev["x"] = np.arange(n) % 1280
    ev["y"] = np.arange(n) % 720
    path = str(tmp_path / "hd.raw")
    ue.write(path, ev, format="evt21", geometry=(1280, 720))
    cam = ue.live.replay(path, speed=0)
    got = _columns(cam.stream(n_events=10_000))
    cam.stop()
    assert cam.clean
    want = _columns(ue.open(path).stream(n_events=10_000))
    assert len(got["x"]) == n and got["x"].max() == 1279 and got["y"].max() == 719
    for k in want:
        np.testing.assert_array_equal(got[k], want[k])
