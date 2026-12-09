import hashlib
import os
import struct
from pathlib import Path

import numpy as np
import pytest

import event_vision_sdk as sdk
from event_vision_sdk import opc_chain as ch

DATA = Path(os.environ.get("EVENT_VISION_SDK_TEST_DATA") or "/nonexistent")
M3ED = DATA / "m3ed_night.raw"
MOOREA = DATA / "moorea_2019-06-21_001_427500000_487500000.raw"
MASKED = DATA / "masked_q64.raw"


def _arr(x):
    return x.numpy() if hasattr(x, "numpy") else np.asarray(x)


def _bit_diffs(a: np.ndarray, b: np.ndarray) -> int:
    assert a.shape == b.shape and a.dtype == b.dtype
    return int((a.view(np.uint32) != b.view(np.uint32)).sum())


def _write_evt3(path: Path, words) -> Path:
    hdr = b"% date 2026-01-01 00:00:00\n% evt 3.0\n% format EVT3;height=720;width=1280\n% geometry 1280x720\n% end\n"
    path.write_bytes(hdr + struct.pack("<" + "H" * len(words), *words))
    return path


def _ecv_chain(ev, name: str, win_ms: float):
    if name == "C1_tsurf":
        return _arr(ev.tsurf(tau_ms=50.0))
    if name == "C1_voxel":
        return _arr(ev.voxel(bins=5, window_ms=win_ms))
    if name == "C3_tsurf":
        return _arr(ev.crop(160, 120, 640, 480).filter_polarity(1).tsurf(tau_ms=50.0))
    if name == "C3_voxel":
        return _arr(ev.crop(160, 120, 640, 480).filter_polarity(1).voxel(bins=5, window_ms=win_ms))
    if name == "C3_k100":
        return _arr(ev.flip_x().invert_polarity().tsurf(tau_ms=50.0))
    if name == "C5_tsurf":
        return _arr(
            ev.crop(160, 120, 640, 480)
            .filter_polarity(1)
            .refractory_filter(1000, refresh="kept")
            .flip_x()
            .tsurf(tau_ms=50.0)
        )
    if name == "C5_voxel":
        return _arr(
            ev.crop(160, 120, 640, 480)
            .filter_polarity(1)
            .background_activity_filter(2000)
            .flip_x()
            .voxel(bins=5, window_ms=win_ms)
        )
    raise ValueError(name)


def _compile_named(name: str, win_ms: float = 50.0):
    if name == "C1_tsurf":
        return sdk.compile_chain([], ch.tsurf(50.0))
    if name == "C1_voxel":
        return sdk.compile_chain([], ch.voxel(5, win_ms))
    if name == "C3_tsurf":
        return sdk.compile_chain([ch.crop(160, 120, 640, 480), ch.filter_polarity(1)], ch.tsurf(50.0))
    if name == "C3_voxel":
        return sdk.compile_chain([ch.crop(160, 120, 640, 480), ch.filter_polarity(1)], ch.voxel(5, win_ms))
    if name == "C3_k100":
        return sdk.compile_chain([ch.flip_x(), ch.invert_polarity()], ch.tsurf(50.0))
    if name == "C5_tsurf":
        return sdk.compile_chain(
            [ch.crop(160, 120, 640, 480), ch.filter_polarity(1), ch.refractory_filter(1000, "kept"), ch.flip_x()],
            ch.tsurf(50.0),
        )
    if name == "C5_voxel":
        return sdk.compile_chain(
            [ch.crop(160, 120, 640, 480), ch.filter_polarity(1), ch.background_activity_filter(2000), ch.flip_x()],
            ch.voxel(5, win_ms),
        )
    raise ValueError(name)


def test_public_exports():
    assert hasattr(sdk, "compile_chain")
    assert hasattr(sdk, "opc_chain")
    c = sdk.compile_chain([ch.crop(0, 0, 320, 240)], ch.tsurf(25.0), width=640, height=480)
    assert c.out_shape == (2, 240, 320)


def test_ref47_tail_out_of_crop_fixture(tmp_path):
    ecv = pytest.importorskip("eventcv")
    words = [0x8001, 0x6000, 120, 0x28A0, 0x63E8, 120, 0x28A1]
    for hi in range(2, 1467):
        words.extend([0x8000 | hi, 0x6000, 0, 0x280A])
    p = _write_evt3(tmp_path / "fixture_tail.raw", words)
    ref = _ecv_chain(ecv.load(str(p), sensor_size=(1280, 720)), "C3_tsurf", 50.0)
    assert int((ref != 0).sum()) == 2
    c = _compile_named("C3_tsurf", 50.0)
    for nt in (1, 16):
        for reuse in (True, False):
            got = c.run_whole(p, threads=nt, reuse=reuse)
            assert _bit_diffs(ref, got) == 0


def test_partial_out_of_crop_tail_horizon(tmp_path):
    ecv = pytest.importorskip("eventcv")
    words = [0x8001, 0x6000, 120, 0x28A0]
    for hi in range(2, 26):
        words.extend([0x8000 | hi, 0x6000, 0, 0x280A])
    words.extend([0x801A, 0x6000, 120, 0x28A1])
    for hi in range(27, 1300):
        words.extend([0x8000 | hi, 0x6000, 0, 0x280A])
    p = _write_evt3(tmp_path / "fixture_partial_tail.raw", words)
    ref = _ecv_chain(ecv.load(str(p), sensor_size=(1280, 720)), "C3_tsurf", 50.0)
    assert int((ref != 0).sum()) == 2
    c = _compile_named("C3_tsurf", 50.0)
    for nt in (1, 16):
        got = c.run_whole(p, threads=nt, reuse=True)
        assert _bit_diffs(ref, got) == 0


def test_polarity_filtered_tail_fixture(tmp_path):
    ecv = pytest.importorskip("eventcv")
    words = [0x8001, 0x6000, 120, 0x28A0, 0x63E8, 120, 0x28A1]
    for hi in range(2, 1467):
        words.extend([0x8000 | hi, 0x6000, 120, 0x20A2])
    p = _write_evt3(tmp_path / "fixture_pol_tail.raw", words)
    ref = _ecv_chain(ecv.load(str(p), sensor_size=(1280, 720)), "C3_tsurf", 50.0)
    assert int((ref != 0).sum()) == 2
    c = _compile_named("C3_tsurf", 50.0)
    for nt in (1, 16):
        got = c.run_whole(p, threads=nt, reuse=True)
        assert _bit_diffs(ref, got) == 0


def test_segment_boundary_t0_exact_fixture(tmp_path):
    ecv = pytest.importorskip("eventcv")
    words = [0x8001, 0x6000, 100, 0x2001]
    while len(words) < 8188:
        words.extend([100, 0x2002])
    words.extend([0x800D, 0x6350, 449, 0x2418])
    assert len(words) == 8192
    words.extend([101, 0x2003, 0x801A, 0x6000, 102, 0x2004])
    p = _write_evt3(tmp_path / "fixture_seg_boundary.raw", words)
    for cname in ("C3_k100", "C1_voxel"):
        c = _compile_named(cname, 50.0)
        ref_wins = [np.ascontiguousarray(_ecv_chain(sl, cname, 50.0)) for sl in ecv.open(str(p), dt_ms=50.0, sensor_size=(1280, 720))]
        assert len(ref_wins) >= 2
        for nt in (1, 16):
            for reuse in (True, False):
                got_wins = [np.ascontiguousarray(a.copy()) for a in c.iter_windows(p, dt_ms=50.0, threads=nt, reuse=reuse, window_ms=50.0)]
                assert len(got_wins) == len(ref_wins)
                for rw, gw in zip(ref_wins, got_wins):
                    assert _bit_diffs(rw, gw) == 0


def test_redundant_time_high_non_mono_fixture(tmp_path):
    ecv = pytest.importorskip("eventcv")
    words = [0x8001, 0x63E8, 120, 0x28A0]
    while len(words) < 8192:
        words.extend([120, 0x28A2])
    words.extend([0x8001, 0x6064, 120, 0x28A0, 0x6500, 120, 0x28A1])
    p = _write_evt3(tmp_path / "fixture_redundant_th.raw", words)
    ref = _ecv_chain(ecv.load(str(p), sensor_size=(1280, 720)), "C3_k100", 50.0)
    c = _compile_named("C3_k100", 50.0)
    for nt in (1, 16):
        assert _bit_diffs(ref, c.run_whole(p, threads=nt, reuse=True)) == 0


@pytest.mark.skipif(not M3ED.exists(), reason="m3ed_night.raw unavailable")
@pytest.mark.parametrize("name", ["C1_tsurf", "C1_voxel", "C3_tsurf", "C3_voxel", "C3_k100", "C5_tsurf", "C5_voxel"])
def test_m3ed_whole_bit_identical(name):
    ecv = pytest.importorskip("eventcv")
    fw = 5099.103
    ref = _ecv_chain(ecv.load(str(M3ED), sensor_size=(1280, 720)), name, fw)
    c = _compile_named(name, fw)
    for nt in (1, 16):
        for reuse in (True, False):
            got = c.run_whole(M3ED, threads=nt, reuse=reuse, window_ms=fw)
            assert _bit_diffs(ref, got) == 0


@pytest.mark.skipif(not M3ED.exists(), reason="m3ed_night.raw unavailable")
@pytest.mark.parametrize("name", ["C1_tsurf", "C1_voxel", "C3_tsurf", "C3_voxel", "C3_k100", "C5_tsurf", "C5_voxel"])
def test_m3ed_50ms_bit_identical(name):
    ecv = pytest.importorskip("eventcv")
    c = _compile_named(name, 50.0)
    ref_h = hashlib.sha256()
    n_ref = 0
    for sl in ecv.open(str(M3ED), dt_ms=50.0, sensor_size=(1280, 720)):
        ref_h.update(np.ascontiguousarray(_ecv_chain(sl, name, 50.0)).tobytes())
        n_ref += 1
    for nt in (1, 16):
        got_h = hashlib.sha256()
        n_got = 0
        for arr in c.iter_windows(M3ED, dt_ms=50.0, threads=nt, reuse=True, window_ms=50.0):
            got_h.update(np.ascontiguousarray(arr).tobytes())
            n_got += 1
        assert n_got == n_ref
        assert got_h.hexdigest() == ref_h.hexdigest()


@pytest.mark.skipif(not M3ED.exists(), reason="m3ed_night.raw unavailable")
def test_general_ops_and_instance_isolation():
    ecv = pytest.importorskip("eventcv")
    s = ecv.load(str(M3ED), sensor_size=(1280, 720))

    c_dec = sdk.compile_chain([ch.decimate(3)], ch.tsurf(50.0))
    assert _bit_diffs(_arr(s.decimate(3).tsurf(tau_ms=50.0)), c_dec.run_whole(M3ED, threads=1)) == 0

    c_mcts = sdk.compile_chain([ch.crop(160, 120, 640, 480)], ch.mcts((2.0, 4.0, 8.0)))
    assert _bit_diffs(_arr(s.crop(160, 120, 640, 480).mcts(windows_ms=[2.0, 4.0, 8.0])), c_mcts.run_whole(M3ED, threads=1)) == 0

    c_a = _compile_named("C5_tsurf", 50.0)
    c_b = _compile_named("C5_voxel", 50.0)
    it_a = c_a.iter_windows(M3ED, dt_ms=50.0, threads=1, reuse=False, window_ms=50.0)
    it_b = c_b.iter_windows(M3ED, dt_ms=50.0, threads=1, reuse=False, window_ms=50.0)
    a0 = next(it_a)
    b0 = next(it_b)
    a1 = next(it_a)
    b1 = next(it_b)
    assert a0.shape == (2, 480, 640) and a1.shape == (2, 480, 640)
    assert b0.shape == (5, 480, 640) and b1.shape == (5, 480, 640)
    it_a.close()
    it_b.close()


@pytest.mark.skipif(not MASKED.exists(), reason="masked_q64.raw unavailable")
def test_masked_q64_holdout_bit_identical():
    ecv = pytest.importorskip("eventcv")
    ref_t = _ecv_chain(ecv.load(str(MASKED), sensor_size=(1280, 720)), "C3_tsurf", 50.0)
    c_t = _compile_named("C3_tsurf", 50.0)
    for nt in (1, 16):
        assert _bit_diffs(ref_t, c_t.run_whole(MASKED, threads=nt, reuse=True)) == 0
    ref_h = hashlib.sha256()
    n_ref = 0
    for sl in ecv.open(str(MASKED), dt_ms=50.0, sensor_size=(1280, 720)):
        ref_h.update(np.ascontiguousarray(_ecv_chain(sl, "C5_voxel", 50.0)).tobytes())
        n_ref += 1
    c_v = _compile_named("C5_voxel", 50.0)
    for nt in (1, 16):
        got_h = hashlib.sha256()
        n_got = 0
        for arr in c_v.iter_windows(MASKED, dt_ms=50.0, threads=nt, reuse=True, window_ms=50.0):
            got_h.update(np.ascontiguousarray(arr).tobytes())
            n_got += 1
        assert n_got == n_ref and got_h.hexdigest() == ref_h.hexdigest()


@pytest.mark.skipif(not MOOREA.exists(), reason="moorea_1mpx.raw unavailable")
def test_moorea_holdout_bit_identical():
    ecv = pytest.importorskip("eventcv")
    sm = ecv.load(str(MOOREA), sensor_size=(1280, 720))
    for name, fw in [("C5_tsurf", 60000.0), ("C5_voxel", 60000.0)]:
        ref = _ecv_chain(sm, name, fw)
        c = _compile_named(name, fw)
        for nt in (1, 16):
            got = c.run_whole(MOOREA, threads=nt, reuse=True, window_ms=fw)
            assert _bit_diffs(ref, got) == 0
