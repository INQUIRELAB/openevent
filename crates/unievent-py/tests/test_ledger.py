"""The loss ledger as Python objects: building, intervals, JSON and pickle round trips, and what real damage leaves."""
import json
import pickle

import pytest

import event_vision_sdk as ue
from conftest import lossless


def test_empty_ledger():
    L = ue.Ledger()
    assert L.is_clean and len(L) == 0 and L.records == [] and L.anomalies == [] and L.incidents == []
    assert L.events_lost == ue.Interval(0, 0, "exact")
    assert isinstance(L.acquisition, int)
    assert "clean=true" in repr(L)


def test_events_argument_forms():
    L = ue.Ledger()
    L.record("Decode", "ReservedWord", 5, words=5)
    L.record("Io", "TruncatedStream", (10, 20), bytes=7)
    L.record("Capture", "Unknown", (3, None))
    L.record("Transport", "SequenceGap", None, frames=2)
    got = {(r.stage, r.cause): r for r in L.records}
    assert got[("Decode", "ReservedWord")].events == ue.Interval(5, 5, "exact")
    assert got[("Decode", "ReservedWord")].words == 5
    assert got[("Io", "TruncatedStream")].events == ue.Interval(10, 20, "between")
    assert got[("Io", "TruncatedStream")].bytes == 7
    assert got[("Capture", "Unknown")].events == ue.Interval(3, None, "unknown")
    assert got[("Capture", "Unknown")].events.hi is None
    assert got[("Transport", "SequenceGap")].events.lo == 0 and got[("Transport", "SequenceGap")].events.hi is None
    assert got[("Transport", "SequenceGap")].frames == 2
    assert not L.is_clean
    assert L.events_lost.lo >= 10 and L.events_lost.hi is None


def test_records_of_one_stage_and_cause_add_up():
    L = ue.Ledger()
    L.record("Decode", "BeforeTimeBase", 3)
    L.record("Decode", "BeforeTimeBase", 4)
    (r,) = L.records
    assert r.events == ue.Interval(7, 7, "exact")
    assert L.events_lost == ue.Interval(7, 7, "exact")


def test_names_are_checked():
    L = ue.Ledger()
    with pytest.raises(ValueError, match="stages are"):
        L.record("Nowhere", "Unknown", 1)
    with pytest.raises(ValueError, match="causes are"):
        L.record("Decode", "Gremlins", 1)
    with pytest.raises(ValueError):
        L.anomaly("Nowhere", "x", 1)
    assert L.is_clean  # a refused record leaves nothing behind
    assert ue.Ledger().record("decode", "beforetimebase", 1) is None  # case does not matter


def test_anomaly_is_not_a_loss_but_is_not_clean():
    L = ue.Ledger()
    L.anomaly("Decode", "time_high_regressed", 3)
    assert L.anomalies == [("Decode", "time_high_regressed", 3)]
    assert not L.is_clean and L.events_lost == ue.Interval(0, 0, "exact")


def test_interval_contains_and_repr():
    a, b, c = ue.Interval(5, 5, "exact"), ue.Interval(2, 9, "between"), ue.Interval(4, None, "unknown")
    assert a.contains(5) and not a.contains(4) and b.contains(2) and b.contains(9) and not b.contains(10)
    assert c.contains(4) and c.contains(10**12) and not c.contains(3)
    assert "exactly 5" in repr(a) and "2..=9" in repr(b) and "at least 4" in repr(c)
    assert a == ue.Interval(5, 5, "exact") and a != b


def _sample():
    L = ue.Ledger()
    L.record("Decode", "BeforeTimeBase", 7, words=1)
    L.record("Io", "TruncatedStream", (0, None), bytes=33, first_offset=1024)
    L.record("Transport", "SequenceGap", (4, 9), frames=2, packets=2)
    L.anomaly("Capture", "wrap_unproven", 1)
    return L


def _same(a, b):
    key = lambda L: sorted((r.stage, r.cause, r.frames, r.packets, r.words, r.bytes, r.events.lo, r.events.hi, r.first_offset) for r in L.records)
    return key(a) == key(b) and sorted(a.anomalies) == sorted(b.anomalies) and a.events_lost == b.events_lost


def test_json_round_trip(tmp_path):
    L = _sample()
    text = L.to_json()
    d = json.loads(text)
    assert {"records", "anomalies"} <= set(d)
    assert _same(L, ue.Ledger.from_json(text))
    p = tmp_path / "l.json"
    L.save(str(p))
    assert _same(L, ue.Ledger.load(str(p)))
    assert L.to_dict()["records"] == d["records"]
    s = L.summary()
    assert {"stage", "cause", "events_lo", "events_hi", "words", "bytes"} <= set(s[0])
    with pytest.raises(ValueError):
        ue.Ledger.from_json("{}")
    with pytest.raises(ValueError):
        ue.Ledger.from_json("not json")


def test_pickle_round_trip():
    L = _sample()
    M = pickle.loads(pickle.dumps(L))
    assert _same(L, M)


def test_equality():
    assert _same(_sample(), _sample())
    a = _sample()
    b = ue.Ledger.from_json(a.to_json())
    assert a == b
    assert _same(a, b)


def test_union_counts_a_shared_incident_once():
    a = _sample()
    u = ue.Ledger.union([a, a])
    assert u.events_lost == a.events_lost
    assert ue.Ledger.union([a]).events_lost == a.events_lost


def test_incidents_and_witnesses():
    L = _sample()
    inc = L.incidents
    assert len(inc) >= 3
    for i in inc:
        acq, branch, n = i.id
        assert acq == L.acquisition
        assert i.events.lo >= 0
        for w in i.witnesses:
            assert w.record.stage in {"Decode", "Io", "Transport"}
            assert isinstance(w.spans, dict)
    assert isinstance(L.overlaps, list)


def test_a_file_read_never_claims_completeness(raw_files):
    ev = ue.read(str(raw_files["evt3"]))
    L = ev.ledger
    assert lossless(L) and L.events_lost.lo == 0
    # what it cannot know is said, as the one record of unknown size
    assert [(r.stage, r.cause, r.events.lo, r.events.hi) for r in L.records] == [("Io", "Unknown", 0, None)]
    assert not L.is_clean


def test_damage_shows_up_with_its_location(tmp_path, events_big):
    p = tmp_path / "d.raw"
    n = ue.write_raw(str(p), events_big, format="evt21")
    baseline = ue.read(str(p))
    assert not any(r.cause == "ReservedWord" for r in baseline.ledger.records)
    data = bytearray(p.read_bytes())
    start = len(data) - n
    # a reserved event-type word in the middle of the payload
    k = start + (n // 16) * 8
    data[k : k + 8] = (0x7 << 60).to_bytes(8, "little")
    q = tmp_path / "d2.raw"
    q.write_bytes(bytes(data))
    back = ue.read(str(q))
    assert len(back) <= len(events_big)
    assert not back.ledger.is_clean
    damaged = [r for r in back.ledger.records if r.cause == "ReservedWord"]
    assert len(damaged) == 1
    assert damaged[0].words == 1
    assert damaged[0].first_offset == k - start
    assert back.ledger.records != baseline.ledger.records
