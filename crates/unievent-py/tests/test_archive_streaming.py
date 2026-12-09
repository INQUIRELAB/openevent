"""verify_streaming hands out what point_in_time does: the same events in the same chunks, and the same final ledger,
on a clean archive and on reordered, damaged and truncated copies of it."""
import json
import struct

import numpy as np
import pytest
import event_vision_sdk as ue
from conftest import sha_array, synth_events

CHUNK, MESSAGE_INDEX = 0x06, 0x07


def chunk_groups(b):
    """Byte ranges of each chunk with the message indexes that follow it."""
    at, groups = 8, []
    while at + 9 <= len(b):
        op, n = b[at], struct.unpack_from("<Q", b, at + 1)[0]
        end = at + 9 + n
        if end > len(b):
            break
        if op == CHUNK:
            groups.append([at, end])
        elif op == MESSAGE_INDEX and groups and groups[-1][1] == at:
            groups[-1][1] = end
        at = end
    return groups


def copies(b):
    groups = chunk_groups(b)
    (a1, e1), (a2, e2) = next((g, h) for g, h in zip(groups[1:], groups[2:]) if g[1] == h[0])
    damaged = bytearray(b)
    mid = groups[len(groups) // 2]
    damaged[(mid[0] + mid[1]) // 2] ^= 0x01
    return {"clean": b, "reordered": b[:a1] + b[a2:e2] + b[a1:e1] + b[e2:], "damaged": bytes(damaged), "truncated": b[: len(b) * 3 // 5],
            "duplicated": b[:e1] + b[a1:e1] + b[e1:], "gap": b[:a1] + b[e1:]}


def ledger_of(ledger):
    full = json.loads(ledger.to_json())
    acq = full["acquisition"]
    return json.loads(json.dumps(full).replace(str(acq), '"ACQ"').replace(f"process:{acq & 0xFFFF_FFFF:x}/", "process:ACQ/"))


def outcome(path, mode):
    try:
        stream = ue.open(str(path), archive_mode=mode).stream()
        chunks = [np.array(c, copy=True) for c in stream]
        events = ue.read(str(path), archive_mode=mode)
    except ue.ReadError as e:
        return "error", str(e)
    got = np.concatenate(chunks) if chunks else np.zeros(0, events.as_aos().records.dtype)
    streamed, read = ledger_of(stream.ledger()), ledger_of(events.ledger)
    assert streamed == read, f"THE_EXHAUSTED_STREAM_AND_THE_READ_MUST_KEEP_ONE_FULL_LEDGER: {mode}"
    return [len(c) for c in chunks], sha_array(got), sha_array(events.as_aos().records), read


@pytest.fixture(scope="module")
def archive_bytes(tmp_path_factory):
    path = tmp_path_factory.mktemp("streaming") / "source.mcap"
    ue.archive.write(str(path), synth_events(400_000, seed=11), geometry=(320, 320), packet_bytes=16_384, chunk_bytes=65_536)
    return path.read_bytes()


def messages(path):
    return sum(n for topic, n in ue.archive.inspect(str(path))["topics"].items() if topic)


@pytest.mark.parametrize("mode", ["point_in_time", "verify_streaming"])
def test_today_a_read_that_stops_early_bounds_what_it_left_unread(tmp_path, archive_bytes, mode):
    clean, damaged = tmp_path / "clean.mcap", tmp_path / "damaged.mcap"
    clean.write_bytes(archive_bytes)
    damaged.write_bytes(copies(archive_bytes)["damaged"])
    whole, got = ue.read(str(clean), archive_mode=mode), ue.read(str(damaged), archive_mode=mode)
    unread_events, unread_records = len(whole) - len(got), messages(clean) - messages(damaged)
    assert unread_events > 0 and unread_records > 0
    assert not any(name == "unread_records" for _, name, _ in whole.ledger.anomalies)
    anomalies = {name: n for _, name, n in got.ledger.anomalies}
    assert anomalies.get("unread_records") == unread_records, f"THE_LEDGER_COUNTS_THE_UNREAD_RECORDS: {anomalies}"
    [tail] = [r for r in got.ledger.records if r.cause == "TruncatedStream"]
    assert tail.events.hi is not None and unread_events <= tail.events.hi, f"THE_UNREAD_EVENT_BOUND_HOLDS: {unread_events} unread, {tail}"


@pytest.mark.parametrize("copy", ["clean", "reordered", "damaged", "truncated", "duplicated", "gap"])
def test_today_verify_streaming_hands_out_what_point_in_time_does(tmp_path, archive_bytes, copy):
    path = tmp_path / f"{copy}.mcap"
    path.write_bytes(copies(archive_bytes)[copy])
    want, got = outcome(path, "point_in_time"), outcome(path, "verify_streaming")
    assert got == want, "VERIFY_STREAMING_MUST_EQUAL_POINT_IN_TIME: " + copy


def test_today_a_duplicated_chunk_is_skipped_and_declared(tmp_path, archive_bytes):
    groups = chunk_groups(archive_bytes)
    (a1, e1), _ = next((g, h) for g, h in zip(groups[1:], groups[2:]) if g[1] == h[0])
    clean, dup, gap = tmp_path / "clean.mcap", tmp_path / "duplicated.mcap", tmp_path / "gap.mcap"
    clean.write_bytes(archive_bytes)
    dup.write_bytes(copies(archive_bytes)["duplicated"])
    gap.write_bytes(copies(archive_bytes)["gap"])
    want = sha_array(ue.read(str(clean)).as_aos().records)
    holed = ue.read(str(gap))
    before_base = sum(r.events.lo for r in holed.ledger.records if (r.stage, r.cause) == ("Decode", "BeforeTimeBase"))
    own = 400_000 - len(holed) - before_base
    assert 0 < own < 400_000
    for mode in ("point_in_time", "verify_streaming"):
        events = ue.read(str(dup), archive_mode=mode)
        assert (len(events), sha_array(events.as_aos().records)) == (400_000, want), "A_DUPLICATED_CHUNK_KEEPS_EVERY_OTHER_EVENT: " + mode
        anomalies = {name: n for _, name, n in events.ledger.anomalies}
        assert anomalies.get("duplicate_chunks_skipped") == 1 and anomalies.get(f"duplicate_chunk_at_{e1}_events") == own, f"THE_SKIPPED_DUPLICATE_IS_DECLARED: {mode} {anomalies}"


def test_today_verify_streaming_claims_nothing_before_the_end(tmp_path, archive_bytes):
    path = tmp_path / "clean.mcap"
    path.write_bytes(archive_bytes)
    recording = ue.open(str(path), archive_mode="verify_streaming")
    pending = {k: recording.header[k] for k in ("records", "closed", "complete")}
    assert pending == dict.fromkeys(pending, "pending"), "VERIFY_STREAMING_HEADER_MUST_WAIT_FOR_THE_END"
