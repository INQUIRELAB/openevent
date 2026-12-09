"""Real HDF5 reads retain signed timestamps and report time descents through the EVT3 ledger contract."""
from pathlib import Path
import struct

import numpy as np
import pytest
import event_vision_sdk as ue


def recording(path, chunks):
    # Classic schema from the committed fixture; fresh raw, filter-skipped chunks and a new B-tree leaf.
    data = bytearray((Path(__file__).resolve().parents[2] / "unievent-hdf5/fixtures/tiny_1.hdf5").read_bytes())
    assert data[6168:6176] == bytes([1, 1, 1, 0, 0, 0, 0, 0])
    assert data[6536:6539] == bytes([3, 2, 2])
    ce = len(chunks[0])
    assert all(len(chunk) == ce for chunk in chunks)
    struct.pack_into('<Q', data, 6176, sum(map(len, chunks)))
    struct.pack_into('<I', data, 6547, ce)
    tree = len(data)
    struct.pack_into('<Q', data, 6539, tree)
    data.extend(b'TREE\x01\x00' + struct.pack('<H', len(chunks)) + b'\xff' * 16)
    data.extend(bytes(len(chunks) * 32 + 24))
    for i, chunk in enumerate(chunks):
        payload = b''.join(struct.pack('<HHh2xq', 1, 2, 1, t) for t in chunk)
        struct.pack_into('<IIQQQ', data, tree + 24 + i * 32, len(payload), 1, i * ce, 0, len(data))
        data.extend(payload)
    path.write_bytes(data)
    return np.array([(1, 2, 1, t) for chunk in chunks for t in chunk], dtype=ue.EVENT_DTYPE)


def assert_evidence(ledger, regressions):
    records = ledger.records
    assert len(records) == int(regressions > 0), ledger.to_json()
    if regressions:
        record = records[0]
        assert (record.stage, record.cause) == ('Decode', 'TimestampRegression')
        assert (record.events.lo, record.events.hi) == (0, None)
        assert (record.frames, record.packets, record.words, record.bytes, record.first_offset) == (0, 0, 0, 0, None)
        assert (ledger.events_lost.lo, ledger.events_lost.hi) == (0, None)
    else:
        assert ledger.is_clean
    assert not ledger.anomalies


@pytest.mark.parametrize('layout', ['aos', 'soa'])
@pytest.mark.parametrize('chunks,regressions', [
    ([[10, 20, 15, 16], [16, 17, 18, 19]], 1),
    ([[10, 20, 30, 40], [10, 20, 30, 40]], 1),
    ([[10, 20, 30, 40], [35, 36, 36, 37]], 1),
    ([[-2**63, -10, -10, -5], [-5, -1, 0, 2**63-1]], 0),
])
def test_hdf5_timestamp_order_whole_and_stream(tmp_path, layout, chunks, regressions):
    path = tmp_path / 'timestamp_order.hdf5'
    expected = recording(path, chunks)
    reader = ue.open(str(path), time_base='absolute')
    for prefetch in [0, 2]:
        events = reader.read(layout=layout, prefetch=prefetch)
        for field in ('x', 'y', 'p', 't'):
            np.testing.assert_array_equal(getattr(events, field), expected[field])
        assert_evidence(events.ledger, regressions)
        assert_evidence(reader.ledger(), regressions)
        stream = reader.stream(layout=layout, prefetch=prefetch, n_events=3)
        offset = 0
        for chunk in stream:
            for field in ('x', 'y', 'p', 't'):
                actual = chunk[field] if layout == 'aos' else getattr(chunk, field)
                np.testing.assert_array_equal(actual, expected[field][offset:offset+len(chunk)])
            offset += len(chunk)
        assert offset == len(expected)
        assert_evidence(stream.ledger(), regressions)
        assert_evidence(reader.ledger(), regressions)
