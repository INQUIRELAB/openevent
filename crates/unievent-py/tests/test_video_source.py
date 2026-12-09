import struct
import zlib

import numpy as np
import pytest

import event_vision_sdk as ue


def _sequence(d, frames=8, w=20, h=12):
    for k in range(frames):
        px = bytes(50 if i % w < 4 + k else 200 for i in range(w * h))
        (d / f"f{k:03d}.pgm").write_bytes(b"P5\n%d %d\n255\n" % (w, h) + px)
    return d


def test_open_video_source_gives_the_analytic_events(tmp_path):
    d = _sequence(tmp_path)
    ev = ue.open(f"video:{d}", noise="clean", fps=100).read()
    assert len(ev) == 504
    assert (ev["p"] == 0).all()
    assert (np.diff(ev["t"].astype(np.int64)) >= 0).all()
    counts = np.bincount(ev["x"].astype(np.int64), minlength=20)
    assert list(counts[4:11]) == [72] * 7 and counts[:4].sum() == 0 and counts[11:].sum() == 0


def test_read_and_simulate_report_a_clean_session(tmp_path):
    d = _sequence(tmp_path)
    ev = ue.read(f"video:{d}?noise=clean,fps=100")
    assert len(ev) == 504
    rep = ue.simulate(d, tmp_path / "o.raw", noise="clean", fps=100, seed=3)
    assert rep["clean"] and rep["events"] == 504 and rep["lane_lost"] == 0 and rep["backward_steps"] == 0
    a = ue.simulate(d, tmp_path / "a.raw", seed=5, shot_noise_rate_hz=200, fps=100)
    b = ue.simulate(d, tmp_path / "b.raw", seed=5, shot_noise_rate_hz=200, fps=100)
    assert a["events"] == b["events"]
    assert (tmp_path / "a.raw").read_bytes() == (tmp_path / "b.raw").read_bytes()


def _png(path, w, h, px):
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    rows = b"".join(b"\x00" + px[r * w:(r + 1) * w] for r in range(h))
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


def test_a_registry_resolved_frame_directory_reaches_the_simulator(tmp_path):
    d = tmp_path / "frames"
    d.mkdir()
    for k in range(8):
        _png(d / f"f{k:03d}.png", 20, 12, bytes(50 if i % 20 < 4 + k else 200 for i in range(20 * 12)))
    want = len(ue.open(f"video:{d}", noise="clean", fps=100).read())
    got = []
    for opener, uri in ((ue.open, str(d)), (ue.open, f"file://{d}"), (ue.read, str(d))):
        try:
            r = opener(uri, noise="clean", fps=100)
            got.append(len(r if opener is ue.read else r.read()))
        except (ue.ReadError, TypeError) as e:
            got.append(repr(e))
    assert want == 504 and got == [want] * 3, f"REGISTRY_VIDEO_MUST_REACH_THE_SIMULATOR: {got}"


def test_bad_parameters_raise(tmp_path):
    d = _sequence(tmp_path)
    with pytest.raises(ValueError):
        ue.open(f"video:{d}", pos_thres=-1)
    with pytest.raises(ValueError):
        ue.open(f"video:{d}", no_such_key=1)
