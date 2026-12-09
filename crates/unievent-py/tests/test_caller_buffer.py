"""Whole reads into caller-owned memory and representations built while a file decodes, against read() and represent()."""
import json
from pathlib import Path

import numpy as np
import pytest

import event_vision_sdk as ue
from conftest import synth_arrays

CRATES = Path(__file__).resolve().parents[2]
FIXTURES = [CRATES / "unievent-backend-genx320/fixtures/hand_wave2_slice.raw", CRATES / "unievent-hdf5/fixtures/tiny_1.hdf5"]


@pytest.fixture
def files(tmp_path):
    x, y, p, t = synth_arrays(n=30000, w=320, h=320)
    out = list(FIXTURES)
    for fmt in ("evt2", "evt3", "evt21"):
        path = tmp_path / f"s_{fmt}.raw"
        ue.write_raw(str(path), (x, y, p, t), format=fmt, geometry=(320, 320))
        out.append(path)
    dat = tmp_path / "s.dat"
    ue.write_dat(str(dat), (x, y, p, t), geometry=(320, 320))
    out.append(dat)
    return [str(f) for f in out]


def test_read_into_a_reused_array_equals_read(files):
    out = np.empty(0, dtype=ue.EVENT_DTYPE)
    for _ in range(2):
        for path in files:
            rec = ue.open(path)
            want = rec.read()
            want_ledger = rec.ledger().to_json()
            n = rec.read_into(out)
            assert n == len(want)
            if n > len(out):
                assert rec.ledger().to_json() == want_ledger
                out = np.empty(n, dtype=ue.EVENT_DTYPE)
                assert rec.read_into(out) == n
            got = out[:n]
            assert np.array_equal(got, np.asarray(want)), "READ_INTO_MUST_EQUAL_READ"
            assert rec.ledger().to_json() == want_ledger, "READ_INTO_MUST_KEEP_THE_LEDGER"


def test_a_short_array_is_never_written_past_its_end_and_the_size_needed_is_named(files):
    path = files[0]
    n = len(ue.read(path))
    guard = np.zeros(n, dtype=ue.EVENT_DTYPE)
    assert ue.open(path).read_into(guard[: n // 2]) == n
    assert not guard[n // 2:].view(np.uint8).any(), "READ_INTO_MUST_NOT_WRITE_PAST_OUT"
    with pytest.raises(ValueError, match=f"at least {n}"):
        ue.read(path, out=np.empty(n - 1, dtype=ue.EVENT_DTYPE))
    with pytest.raises(TypeError):
        ue.open(path).read_into(np.empty(n, dtype=np.int64))
    ro = np.empty(n, dtype=ue.EVENT_DTYPE)
    ro.flags.writeable = False
    with pytest.raises(ValueError):
        ue.open(path).read_into(ro)


def test_an_arena_reuses_its_buffer_and_matches_read(files):
    arena = ue.Arena()
    for path in files + files:
        want = np.asarray(ue.read(path))
        got = arena.read(path)
        assert np.array_equal(got, want)
    cap = arena.capacity
    arena.read(files[0])
    assert arena.capacity == cap


def requests(t0, t1):
    half = (t0 + (t1 - t0) // 4, t0 + 3 * (t1 - t0) // 4 + 1)
    out = []
    for pol in ("split", "signed", "merged"):
        out.append(("event_count", dict(polarity=pol)))
        out.append(("event_count", dict(polarity=pol, window=half)))
        out.append(("voxel", dict(polarity=pol, bins=4, interp="nearest", normalize="mean_std")))
        out.append(("voxel", dict(polarity=pol, bins=6, window=half, normalize="max_abs")))
    for pol in ("split", "merged"):
        out.append(("time_surface", dict(polarity=pol, tau_us=20000.0, decay="linear", window=half)))
        out.append(("time_surface", dict(polarity=pol, t_ref=(t0 + t1) // 2)))
    out.append(("voxel", dict(preset="v0")))
    return out


def test_a_representation_built_during_decode_equals_represent_of_read(files):
    for path in files:
        rec = ue.open(path)
        events = rec.read(layout="soa")
        t = np.asarray(events.t)
        for kind, params in requests(int(t.min()), int(t.max())):
            want, want_report = ue.represent(events, kind, report=True, **params)
            got, report = rec.represent(kind, report=True, **params)
            assert report == want_report, f"FUSED_REPORT_MUST_EQUAL {path} {kind} {params}"
            assert got.dtype == want.dtype and got.shape == want.shape and np.array_equal(got.view(np.uint32), want.view(np.uint32)), f"FUSED_MUST_EQUAL {path} {kind} {params}"
    with pytest.raises(TypeError):
        ue.open(files[0]).represent("voxel", sparse=True)
    with pytest.raises(TypeError):
        ue.open(files[0]).represent("event_count", bins=3)


def test_file_dataset_fused_equals_read_then_represent(files):
    torch = pytest.importorskip("torch", exc_type=ImportError)
    from event_vision_sdk.torch import FileDataset
    a = FileDataset(files, representation="voxel", params=dict(bins=5), labels=list(range(len(files))))
    b = FileDataset(files, representation="voxel", params=dict(bins=5), fused=False)
    for i in range(len(files)):
        sa, sb = a[i], b[i]
        assert torch.equal(sa["data"], sb["data"]) and sa["label"] == i and json.loads(sa["ledger"]) == json.loads(sb["ledger"])
    for raw in (FileDataset(files), FileDataset(files, arena=True)):
        for i, path in enumerate(files):
            want = np.asarray(ue.read(path))
            got = raw[i]["data"]
            assert all(np.array_equal(got[f].numpy(), want[f]) for f in ("x", "y", "p", "t"))
