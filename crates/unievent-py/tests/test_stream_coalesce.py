"""Opt-in stream batching keeps event order, loss attribution and borrowed views.

The signature fallback in _coalesced exists only to qualify the unmodified base:
that wheel must expose its tiny native AEDAT batches to the size assertion,
rather than fail early because the new keyword does not exist yet.
"""
import gc
import inspect
import json

import numpy as np
import pytest

import event_vision_sdk as ue

BATCH_EVENTS = 65_536
FIELDS = ("x", "y", "p", "t")


def _coalesced(recording, **kwargs):
    if "coalesce" in inspect.signature(recording.stream).parameters:
        kwargs["coalesce"] = True
    return recording.stream(**kwargs)


def _columns(chunk):
    if isinstance(chunk, ue.Events):
        return {field: getattr(chunk, field) for field in FIELDS}
    return {field: chunk[field] for field in FIELDS}


def _ledger_amounts(ledger):
    # Independent reads deliberately have independent acquisition/incident IDs.
    records = sorted(
        (r.stage, r.cause, r.frames, r.packets, r.words, r.bytes,
         r.events.lo, r.events.hi, r.events.certainty, r.first_offset)
        for r in ledger.records
    )
    return json.loads(ledger.summary_json()), records, sorted(ledger.anomalies)


def _expected_sizes(total, count):
    full, tail = divmod(total, count)
    return [count] * full + ([tail] if tail else [])


def _check_events(stream, whole):
    sizes = []
    offset = 0
    for chunk in stream:
        stop = offset + len(chunk)
        for field, column in _columns(chunk).items():
            assert not column.flags.writeable
            np.testing.assert_array_equal(column, getattr(whole, field)[offset:stop])
        sizes.append(len(chunk))
        offset = stop
    assert offset == len(whole)
    assert stream.done
    assert stream.stats["events"] == len(whole)
    assert _ledger_amounts(stream.ledger()) == _ledger_amounts(whole.ledger)
    return sizes


@pytest.fixture(scope="module", params=["sample_data", "sparklers_LZ4"])
def aedat_reference(ref_dir, request):
    path = ref_dir / "data_extra" / "aedat4" / f"{request.param}.aedat4"
    assert path.is_file(), f"required AEDAT regression fixture missing: {path}"
    whole = ue.read(str(path))
    assert len(whole) > 0
    if request.param == "sample_data":
        assert len(whole) < BATCH_EVENTS
    else:
        assert len(whole) > 2 * BATCH_EVENTS
    return path, whole


@pytest.mark.parametrize("layout", ["aos", "soa"])
@pytest.mark.parametrize("prefetch", [0, 2])
def test_aedat_coalesced_batch_sizes(aedat_reference, layout, prefetch):
    path, whole = aedat_reference
    recording = ue.open(str(path))
    stream = _coalesced(recording, layout=layout, prefetch=prefetch)
    sizes = _check_events(stream, whole)
    expected_sizes = _expected_sizes(len(whole), BATCH_EVENTS)
    assert sizes == expected_sizes, "COALESCED_STREAM_MUST_BATCH_EVENTS"
    assert _ledger_amounts(recording.ledger()) == _ledger_amounts(whole.ledger)


@pytest.mark.parametrize("count", [2048, 100_000])
def test_coalesced_explicit_event_counts_stay_exact(aedat_reference, count):
    path, whole = aedat_reference
    stream = _coalesced(ue.open(str(path)), n_events=count)
    assert _check_events(stream, whole) == _expected_sizes(len(whole), count)


def test_aedat_default_chunks_follow_chunk_bytes(ref_dir):
    path = ref_dir / "data_extra" / "aedat4" / "sample_data.aedat4"
    assert path.is_file(), f"required AEDAT regression fixture missing: {path}"
    recording = ue.open(str(path))
    whole = recording.read()
    default = _check_events(recording.stream(), whole)
    assert default == [len(whole)], "AEDAT_DEFAULT_CHUNKS_MUST_FOLLOW_CHUNK_BYTES"
    assert [len(chunk) for chunk in recording] == default
    assert [len(chunk) for chunk in recording.stream(coalesce=False)] == default
    assert _check_events(_coalesced(recording), whole) == [len(whole)]
    packets = _check_events(ue.open(str(path), chunk_bytes=64).stream(), whole)
    assert len(packets) > 100, "AEDAT_SMALL_CHUNK_BYTES_MUST_SPLIT"
    larger = ref_dir / "data_extra" / "aedat4" / "sparklers_LZ4.aedat4"
    assert larger.is_file(), f"required AEDAT regression fixture missing: {larger}"
    whole = ue.read(str(larger))
    sizes = _check_events(ue.open(str(larger)).stream(), whole)
    assert 1 < len(sizes) < len(_check_events(ue.open(str(larger), chunk_bytes=64).stream(), whole)), "AEDAT_DEFAULT_CHUNKS_MUST_FOLLOW_CHUNK_BYTES"


@pytest.mark.parametrize("layout", ["aos", "soa"])
@pytest.mark.parametrize("prefetch", [0, 2])
@pytest.mark.parametrize("count", [None, 2048])
def test_coalesced_time_windows_keep_native_boundaries(ref_dir, layout, prefetch, count):
    path = ref_dir / "data_extra" / "aedat4" / "sample_data.aedat4"
    assert path.is_file(), f"required AEDAT regression fixture missing: {path}"
    recording = ue.open(str(path))
    options = dict(delta_t=5_000, n_events=count, layout=layout, prefetch=prefetch)
    native = recording.stream(**options)
    expected = []
    for chunk in native:
        expected.append((native.window, {f: c.copy() for f, c in _columns(chunk).items()}))
    stream = _coalesced(recording, **options)
    seen = 0
    for index, chunk in enumerate(stream):
        assert index < len(expected)
        window, columns = expected[index]
        assert stream.window == window
        for field, column in _columns(chunk).items():
            np.testing.assert_array_equal(column, columns[field])
        seen += 1
    assert seen == len(expected)
    assert list(stream) == []
    assert stream.done
    assert _ledger_amounts(stream.ledger()) == _ledger_amounts(native.ledger())


@pytest.mark.parametrize("layout", ["aos", "soa"])
@pytest.mark.parametrize("prefetch", [0, 2])
def test_coalesced_views_survive_close_deletion_and_further_reads(ref_dir, layout, prefetch):
    path = ref_dir / "data_extra" / "aedat4" / "sparklers_LZ4.aedat4"
    assert path.is_file(), f"required AEDAT regression fixture missing: {path}"
    recording = ue.open(str(path))
    stream = _coalesced(recording, layout=layout, prefetch=prefetch)
    first = next(stream)
    held = _columns(first)
    snapshots = {field: column.copy() for field, column in held.items()}
    next(stream)
    next(stream)
    stream.close()
    assert stream.done and list(stream) == []
    del first, stream, recording
    gc.collect()
    # New readers and recycled decoder buffers cannot overwrite an exported owner.
    later = ue.read(str(path), layout=layout, prefetch=prefetch)
    assert len(later) >= len(next(iter(held.values())))
    for field, column in held.items():
        assert not column.flags.writeable
        np.testing.assert_array_equal(column, snapshots[field])
        with pytest.raises(ValueError):
            column[0] = 0


@pytest.mark.parametrize("layout", ["aos", "soa"])
@pytest.mark.parametrize("prefetch", [0, 2])
def test_coalesced_empty_stream_is_exhausted(tmp_path, layout, prefetch):
    path = tmp_path / "empty_coalesced.raw"
    events = ue.Events.from_arrays([], [], [], [], (8, 8))
    ue.write_raw(str(path), events, format="evt21", geometry=(8, 8))
    stream = _coalesced(ue.open(str(path)), layout=layout, prefetch=prefetch)
    assert list(stream) == [] and stream.done
    assert stream.stats["events"] == 0
    stream.close()
    stream.close()
    assert list(stream) == []
