"""The MCAP + XDC1 archive: exact round trips, inspection, and what each recovery mode does with damage."""
import collections

import numpy as np
import pytest

import event_vision_sdk as ue
from conftest import sha_array, synth_events


@pytest.fixture(scope="module")
def pair(tmp_path_factory, events_big):
    d = tmp_path_factory.mktemp("arch")
    raw, mcap = d / "a.raw", d / "a.mcap"
    ue.write_raw(str(raw), events_big, format="evt21", header={"sensor_name": "GenX320"})
    info = ue.archive.write(str(mcap), str(raw), chunk_bytes=256 * 1024)
    return raw, mcap, info


def test_archive_of_a_raw_file_reads_back_exactly(pair):
    raw, mcap, info = pair
    a = ue.read(str(raw))
    b = ue.read(str(mcap))
    assert sha_array(a.records) == sha_array(b.records)
    assert b.ledger.events_lost.lo == 0 and b.ledger.events_lost.hi is None
    assert any((r.stage, r.cause) == ("Io", "Unknown") for r in b.ledger.records)


def test_write_report(pair):
    raw, mcap, info = pair
    assert set(info) == {"packets", "payload_bytes", "file_bytes", "ratio"}
    assert info["file_bytes"] == mcap.stat().st_size
    assert 0.1 < info["ratio"] < 0.8 and info["packets"] > 1
    assert abs(info["ratio"] - info["file_bytes"] / info["payload_bytes"]) < 1e-9


def test_inspect(pair):
    raw, mcap, info = pair
    i = ue.archive.inspect(str(mcap))
    assert i["closed"] and i["stop"] == "End" and i["file_bytes"] == mcap.stat().st_size
    assert i["packets"] == info["packets"] + 1 or i["packets"] == info["packets"]
    assert i["raw_payload_bytes"] == info["payload_bytes"]
    assert i["source"][2] == "GenX320" and i["source"][3].upper().startswith("EVT")
    assert len(i["recording_id"]) == 32
    assert i["holes"] == []


def test_recording_metadata_of_an_archive(pair):
    raw, mcap, info = pair
    r = ue.open(str(mcap))
    assert r.format == "MCAP"
    assert r.geometry == (320, 320)
    assert r.header["complete"] == "false" and r.header["sensor"] == "GenX320"


def test_archiving_raw_does_not_invent_complete_acquisition(pair):
    raw, mcap, _ = pair
    assert ue.read(str(raw)).ledger.events_lost.hi is None
    info = ue.archive.inspect(str(mcap), mode="strict")
    assert info["closed"] and info["boots"][0]["uncertain"] is not None
    assert not ue.read(str(mcap), archive_mode="strict").ledger.is_clean


def test_archive_from_events_and_arrays(tmp_path, events_small):
    for k, src in enumerate((events_small, events_small.records)):
        p = tmp_path / f"e{k}.mcap"
        ue.archive.write(str(p), src, geometry=(320, 320))
        back = ue.read(str(p), time_base="absolute")
        assert sha_array(back.records) == sha_array(events_small.as_aos().records)


def test_archive_from_events_reads_back_with_the_default_time_base(tmp_path):
    ev = synth_events(5000, seed=11, t0=829)
    p = tmp_path / "late.mcap"
    ue.archive.write(str(p), ev, geometry=(320, 320))
    assert sha_array(ue.read(str(p)).records) == sha_array(ev.as_aos().records)


@pytest.mark.parametrize("fmt", ["evt2", "evt3"])
def test_archive_of_other_raw_formats(tmp_path, events_small, fmt):
    raw = tmp_path / f"o_{fmt}.raw"
    ue.write_raw(str(raw), events_small, format=fmt)
    m = tmp_path / f"o_{fmt}.mcap"
    ue.archive.write(str(m), str(raw))
    assert sha_array(ue.read(str(m)).records) == sha_array(ue.read(str(raw)).records)


def test_options(tmp_path, events_small):
    p = tmp_path / "opt.mcap"
    rid = bytes(range(16))
    r = ue.archive.write(str(p), events_small, geometry=(320, 320), packet_bytes=4096, zstd_level=1, recording_id=rid, sensor="TestSensor")
    i = ue.archive.inspect(str(p))
    assert i["recording_id"] == rid.hex() and i["source"][2] == "TestSensor"
    assert r["packets"] > 5  # small packets give many of them
    with pytest.raises(ValueError):
        ue.archive.write(str(tmp_path / "x.mcap"), events_small, geometry=(320, 320), recording_id=b"short")
    with pytest.raises(ValueError, match="sync"):
        ue.archive.write(str(tmp_path / "x.mcap"), events_small, geometry=(320, 320), sync="sometimes")
    with pytest.raises(ValueError, match="chunk_bytes"):
        ue.archive.write(str(tmp_path / "x.mcap"), events_small, geometry=(320, 320), chunk_bytes=10)


def test_cut_archive_modes(tmp_path, pair):
    raw, mcap, info = pair
    full = ue.read(str(mcap))
    data = mcap.read_bytes()
    cut = tmp_path / "cut.mcap"
    cut.write_bytes(data[: len(data) // 2])
    # the default reads up to the last sync: a prefix of the full read, and the ledger says the rest is missing
    d = ue.read(str(cut))
    assert 0 < len(d) < len(full)
    assert sha_array(d.records) == sha_array(full.records[: len(d)])
    assert not d.ledger.is_clean and d.ledger.events_lost.lo >= 0
    # salvage also returns what lies past the last sync, up to the cut
    s = ue.read(str(cut), archive_mode="salvage")
    assert len(d) <= len(s) < len(full)
    assert sha_array(s.records) == sha_array(full.records[: len(s)])
    assert not s.ledger.is_clean
    assert not ue.archive.inspect(str(cut), mode="salvage")["closed"]
    with pytest.raises(ue.ReadError):
        ue.read(str(cut), archive_mode="strict")


def test_a_cut_inside_the_only_chunk_has_nothing_vouched_for(tmp_path, events_big):
    p = tmp_path / "onechunk.mcap"
    ue.archive.write(str(p), events_big, geometry=(320, 320), sync="close")  # 4 MiB chunks: the file is one chunk
    data = p.read_bytes()
    cut = tmp_path / "onechunk_cut.mcap"
    cut.write_bytes(data[: len(data) // 2])
    d = ue.read(str(cut))
    assert len(d) == 0 and not d.ledger.is_clean  # the chunk never closed: nothing is vouched for
    assert len(ue.read(str(cut), archive_mode="salvage")) > 0  # but its packets are there for the asking


def test_a_flipped_byte_is_caught_by_the_crc(tmp_path, pair):
    raw, mcap, info = pair
    data = bytearray(mcap.read_bytes())
    data[len(data) // 3] ^= 0xFF
    bad = tmp_path / "flip.mcap"
    bad.write_bytes(bytes(data))
    full = ue.read(str(mcap))
    whole = collections.Counter(map(tuple, full.records.tolist()))
    with pytest.raises(ue.ReadError):
        ue.read(str(bad), archive_mode="strict")
    for mode in ("point_in_time", "salvage"):
        got = ue.read(str(bad), archive_mode=mode)
        assert 0 < len(got) < len(full), mode
        assert not got.ledger.is_clean
        # no wrong event is delivered: everything that comes is an event of the undamaged archive
        extra = collections.Counter(map(tuple, got.records.tolist()))
        extra.subtract(whole)
        assert all(v <= 0 for v in extra.values()), mode
    pit = ue.read(str(bad), archive_mode="point_in_time")
    assert sha_array(pit.records) == sha_array(full.records[: len(pit)])  # point in time is a prefix
    assert len(ue.read(str(bad), archive_mode="salvage")) >= len(pit)


def test_bad_mode_and_non_archives(tmp_path, pair):
    raw, mcap, info = pair
    with pytest.raises(ValueError):
        ue.open(str(mcap), archive_mode="hopeful")
    with pytest.raises(ValueError):
        ue.archive.inspect(str(mcap), mode="hopeful")
    with pytest.raises(ue.ReadError):
        ue.archive.inspect(str(raw))
    with pytest.raises(ue.ReadError):
        ue.archive.write(str(tmp_path / "n.mcap"), str(tmp_path / "missing.raw"))


def test_stream_an_archive_like_a_file(pair):
    raw, mcap, info = pair
    full = ue.read(str(raw))
    got = np.concatenate([c.copy() for c in ue.open(str(mcap)).stream(delta_t=100_000)])
    assert sha_array(got) == sha_array(full.records)


def test_legacy_word_order_raw_is_refused_not_archived_wrong(tmp_path):
    ev = ue.Events.from_arrays(np.array([0, 5, 9]), np.array([0, 3, 7]), np.array([1, 0, 1]), np.array([100, 2000, 70_000]), (320, 320))
    raw, mcap = tmp_path / "legacy.raw", tmp_path / "legacy.mcap"
    ue.write_raw(str(raw), ev, format="evt21", word_order="legacy", header={"sensor_name": "GenX320"})
    assert ue.read(str(raw), time_base="absolute").t.tolist() == [100, 2000, 70_000]
    try:
        ue.archive.write(str(mcap), str(raw))
        refused = ""
    except ValueError as e:
        refused = str(e)
    assert "legacy word order" in refused and not mcap.exists(), "LEGACY_WORD_ORDER_MUST_NOT_BE_ARCHIVED_AS_NATIVE"
