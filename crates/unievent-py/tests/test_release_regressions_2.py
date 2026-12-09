"""Scalar sink stores preserve all fields, padding, order, and retained NumPy views."""
import numpy as np
import pytest
import event_vision_sdk as ue

@pytest.mark.parametrize("fmt", ["dat", "evt2", "evt21"])
def test_scalar_store_matches_vector_store_and_retains_views(tmp_path, fmt):
    n = 130001
    x = np.arange(n, dtype=np.uint16) % 320
    y = (np.arange(n, dtype=np.uint32) * 13 % 320).astype(np.uint16)
    p = (np.arange(n) % 2).astype(np.uint8)
    t = np.arange(n, dtype=np.int64) // 3
    events = ue.Events.from_arrays(x, y, p, t, (320, 320))
    path = tmp_path / ("records.dat" if fmt == "dat" else "records.raw")
    if fmt == "dat":
        ue.write_dat(str(path), events, geometry=(320, 320))
    else:
        ue.write_raw(str(path), events, format=fmt, geometry=(320, 320))
    held = list(ue.open(str(path), time_base="absolute").stream(n_events=50000))
    for _ in range(3):
        other = ue.read(str(path), time_base="absolute").records
        assert np.array_equal(other, events.records)
    got = np.concatenate(held)
    assert [len(a) for a in held] == [50000, 50000, 30001]
    for field in ("x", "y", "p", "t"):
        assert np.array_equal(got[field], events.records[field])
    for a in held:
        assert not a.flags.writeable
        assert not np.any(a.view(np.uint8).reshape(-1, 16)[:, 6:8])
