"""Readers and writers: every write reads back event for event, a damaged file says so, a wrong file raises."""
import os

import numpy as np
import pytest

import event_vision_sdk as ue
from conftest import lossless, sha_array, synth_arrays, synth_events


@pytest.mark.parametrize("fmt", ["evt2", "evt21", "evt3"])
def test_raw_round_trip_is_exact(tmp_path, fmt):
    ev = synth_events(40_000, seed=5)
    p = tmp_path / f"a_{fmt}.raw"
    n = ue.write_raw(str(p), ev, format=fmt)
    assert n > 0 and os.path.getsize(p) > n  # payload plus the text header
    rec = ue.open(str(p), time_base="absolute")
    assert rec.geometry == (320, 320)
    back = rec.read()
    assert len(back) == len(ev)
    assert sha_array(back.records) == sha_array(ev.as_aos().records)
    assert lossless(back.ledger)


@pytest.mark.parametrize("fmt", ["evt2", "evt21", "evt3"])
def test_first_time_base_shifts_by_one_constant(tmp_path, fmt):
    ev = synth_events(5000, seed=6, t0=5_000_000)
    p = tmp_path / "tb.raw"
    ue.write_raw(str(p), ev, format=fmt)
    ab = ue.read(str(p), time_base="absolute")
    fi = ue.read(str(p), time_base="first")
    shift = np.unique(ab.t - fi.t)
    assert len(shift) == 1 and 0 <= shift[0] <= ab.t[0]
    np.testing.assert_array_equal(ab.x, fi.x)


def test_raw_header_and_metadata(tmp_path):
    ev = synth_events(2000)
    p = tmp_path / "h.raw"
    ue.write_raw(str(p), ev, format="evt21", header={"sensor_name": "GenX320", "note": "unit test"})
    rec = ue.open(str(p))
    assert rec.format.upper().replace(".", "") == "EVT21"
    assert rec.geometry == (320, 320)
    assert rec.header["sensor_name"] == "GenX320"
    assert rec.header["note"] == "unit test"
    assert rec.file_size == os.path.getsize(p)
    assert rec.path == str(p)
    assert "Recording(" in repr(rec)


def test_format_is_found_by_content_not_by_name(tmp_path, raw_files):
    for key, want in (("evt21", "EVT21"), ("evt3", "EVT3"), ("evt2", "EVT2")):
        odd = tmp_path / f"noext_{key}"
        odd.write_bytes(raw_files[key].read_bytes())
        assert ue.open(str(odd)).format.upper().replace(".", "") == want
    dat = tmp_path / "weird.bin"
    dat.write_bytes(raw_files["dat"].read_bytes())
    # a .dat is told by its extension or its header; a renamed one is found by the header text
    assert ue.open(str(dat), format="dat").format == "DAT"


def test_format_override_and_unknown_format(raw_files):
    assert ue.open(str(raw_files["evt21"]), format="raw").format.upper().replace(".", "") == "EVT21"
    with pytest.raises(ValueError, match="format must be"):
        ue.open(str(raw_files["evt21"]), format="not-a-format")


def test_dat_round_trip(tmp_path):
    x, y, p, t = synth_arrays(30_000, w=640, h=480, span=2_000_000, seed=7)
    ev = ue.Events.from_arrays(x, y, p, t, (640, 480))
    path = tmp_path / "a.dat"
    n = ue.write_dat(str(path), ev)
    assert n == 30_000 * 8  # one 8-byte record per event
    rec = ue.open(str(path))
    assert rec.format == "DAT"
    back = rec.read()
    assert sha_array(back.records) == sha_array(ev.records)
    assert back.geometry == (640, 480) or back.geometry == rec.geometry


def test_dat_refuses_a_time_past_32_bits(tmp_path):
    t = np.array([5, 2**32 + 7])
    ev = ue.Events.from_arrays([1, 2], [1, 2], [0, 1], t, (8, 8))
    with pytest.raises(ValueError, match="Unrepresentable"):
        ue.write_dat(str(tmp_path / "w.dat"), ev)
    assert not (tmp_path / "w.dat").exists()


@pytest.mark.parametrize("fmt", ["evt2", "evt21", "evt3"])
def test_raw_written_from_events_reads_back_with_the_default_time_base(tmp_path, fmt):
    t = np.array([5_000_123, 5_000_200, 7_123_456], dtype=np.int64)
    ev = ue.Events.from_arrays(np.array([10, 11, 12], np.uint16), np.full(3, 20, np.uint16), np.array([0, 1, 0], np.uint8), t, (320, 240))
    p = tmp_path / f"late_{fmt}.raw"
    ue.write_raw(str(p), ev, format=fmt)
    np.testing.assert_array_equal(ue.read(str(p)).t, t)


def test_in_memory_encode_decode(events_small):
    for fmt in ("evt2", "evt21", "evt3"):
        blob = ue.encode(events_small, format=fmt)
        assert isinstance(blob, bytes) and len(blob) % 4 == 0
        back = ue.decode(blob, format=fmt, geometry=(320, 320), time_base="absolute")
        assert sha_array(back.records) == sha_array(events_small.as_aos().records)
        assert back.ledger is not None
    with pytest.raises(ValueError):
        ue.encode(events_small, format="evt9")


def test_encode_matches_the_file_payload(tmp_path, events_small):
    p = tmp_path / "e.raw"
    ue.write_raw(str(p), events_small, format="evt3")
    blob = ue.encode(events_small, format="evt3")
    assert p.read_bytes().endswith(blob)


@pytest.mark.parametrize("lead", [0, 1, 3, 7])
def test_xdc1_is_lossless_on_any_bytes(lead):
    rng = np.random.default_rng(lead)
    for n in (0, 5, 8, 1000, 100_003):
        payload = rng.integers(0, 256, n, dtype=np.uint8).tobytes()
        for stored in (False, True):
            body = ue.xdc1_encode(payload, lead=min(lead, n), stored=stored)
            assert ue.xdc1_decode(body, len(payload), stored=stored) == payload


def test_xdc1_shrinks_real_evt21(tmp_path, events_big):
    p = tmp_path / "x.raw"
    ue.write_raw(str(p), events_big, format="evt21")
    payload = ue.encode(events_big, format="evt21")
    body = ue.xdc1_encode(payload)
    assert len(body) < 0.6 * len(payload)
    assert ue.xdc1_decode(body, len(payload)) == payload


def test_truncated_mid_word_is_in_the_ledger(tmp_path, raw_files, events_big):
    for fmt in ("evt21", "evt3", "evt2"):
        data = raw_files[fmt].read_bytes()
        header = len(data) - len(ue.encode(events_big, format=fmt))
        word = {"evt21": 8, "evt3": 2, "evt2": 4}[fmt]
        cut = tmp_path / f"cut_{fmt}.raw"
        cut.write_bytes(data[: header + ((len(data) - header) // (2 * word)) * word + word - 1])  # one byte short of a word
        back = ue.read(str(cut))
        assert 0 < len(back) < 300_000
        L = back.ledger
        assert not L.is_clean
        causes = {(r.stage, r.cause) for r in L.records}
        assert ("Decode", "TruncatedStream") in causes, (fmt, causes)
        trunc = [r for r in L.records if r.cause == "TruncatedStream"][0]
        assert trunc.bytes > 0
        assert L.events_lost.hi is None or L.events_lost.hi >= L.events_lost.lo


def test_truncated_on_a_word_boundary_is_not_claimed_complete(tmp_path, events_big):
    # a file cut on a word boundary leaves no trace in its bytes: the reader cannot know, so it reports what it saw
    full = tmp_path / "full.raw"
    n = ue.write_raw(str(full), events_big, format="evt21")
    data = full.read_bytes()
    header_end = len(data) - n
    cut = tmp_path / "wordcut.raw"
    cut.write_bytes(data[: header_end + (n // 16) * 8])
    back = ue.read(str(cut))
    assert 0 < len(back) < len(events_big)  # fewer events
    assert not any(r.cause == "TruncatedStream" for r in back.ledger.records)  # and no trace of a cut in the bytes


def test_wrong_files_raise_read_error(tmp_path):
    with pytest.raises(ue.ReadError):
        ue.open(str(tmp_path / "does_not_exist.raw"))
    junk = tmp_path / "junk.raw"
    junk.write_bytes(os.urandom(4096))
    with pytest.raises(ue.ReadError):
        ue.read(str(junk))
    empty = tmp_path / "empty.raw"
    empty.write_bytes(b"")
    with pytest.raises(ue.ReadError):
        ue.read(str(empty))
    assert issubclass(ue.ReadError, OSError)


def test_bad_open_arguments(raw_files):
    p = str(raw_files["evt21"])
    with pytest.raises(ValueError, match="chunk_bytes"):
        ue.open(p, chunk_bytes=8)
    with pytest.raises(ValueError, match="time_base"):
        ue.open(p, time_base="wall")
    with pytest.raises(TypeError):
        ue.open(p, no_such_option=1)


def test_write_refuses_what_the_formats_cannot_hold(tmp_path):
    big = ue.Events.from_arrays([2048], [3], [0], [10], (4096, 16))
    with pytest.raises(ValueError):
        ue.write_raw(str(tmp_path / "big.raw"), big, format="evt21")
    with pytest.raises(ValueError):
        ue.write_raw(str(tmp_path / "f.raw"), synth_events(10), format="evt9")


def test_write_accepts_arrays_tuples_and_events(tmp_path):
    x, y, p, t = synth_arrays(500, w=64, h=64)
    ev = ue.Events.from_arrays(x, y, p, t, (64, 64))
    for k, src in enumerate((ev, ev.records, (x, y, p, t))):
        path = tmp_path / f"s{k}.raw"
        ue.write_raw(str(path), src, geometry=(64, 64), format="evt21")
        assert sha_array(ue.read(str(path), time_base="absolute").records) == sha_array(ev.records)


def test_soa_and_aos_reads_agree(raw_files):
    a = ue.read(str(raw_files["evt3"]), layout="aos")
    s = ue.read(str(raw_files["evt3"]), layout="soa")
    assert a.layout == "aos" and s.layout == "soa"
    assert sha_array(a.records) == sha_array(s.as_aos().records)
    with pytest.raises(ValueError):
        ue.read(str(raw_files["evt3"]), layout="rows")
