"""Agreement with OpenEB's own Python bindings (``metavision_core``), where they are installed.

On the Raspberry Pi they are: the files are real GenX320 recordings, and our writers' output is read back by OpenEB.
"""
import numpy as np
import pytest

import event_vision_sdk as ue

pytestmark = pytest.mark.openeb

mv = pytest.importorskip("metavision_core.event_io", reason="OpenEB's Python bindings are not installed")


def oe_all(path, **kw):
    it = mv.EventsIterator(str(path), **kw)
    return [e.copy() for e in it]


def fields_equal(a, b) -> bool:
    return len(a) == len(b) and all(np.array_equal(a[k], b[k]) for k in ("x", "y", "p", "t"))


def same_events(chunks, other):
    a = np.concatenate([c for c in chunks if len(c)]) if any(len(c) for c in chunks) else np.empty(0, ue.EVENT_DTYPE)
    return fields_equal(a, np.asarray(other))


@pytest.fixture(scope="module")
def real_files(raw_dir):
    return sorted(raw_dir.glob("*.raw"))[:3]


def test_real_recordings_read_event_for_event(real_files):
    for f in real_files:
        mine = ue.read(str(f))
        theirs = np.concatenate(oe_all(f, delta_t=10_000))
        assert fields_equal(theirs, mine.records), f.name
        first = next(iter(mv.EventsIterator(str(f), delta_t=10_000)))
        assert first.dtype == ue.EVENT_DTYPE and first.dtype.itemsize == 16  # the same record layout, field offsets included
        assert mine.records.dtype == first.dtype
        assert mv.EventsIterator(str(f), delta_t=10_000).get_size() == mine.geometry


def test_n_events_slices_match(real_files):
    for f in real_files[:2]:
        theirs = oe_all(f, n_events=50_000, mode="n_events")
        mine = [c.copy() for c in ue.open(str(f)).stream(n_events=50_000)]
        assert [len(c) for c in theirs] == [len(c) for c in mine]
        assert all(fields_equal(a, b) for a, b in zip(theirs, mine))


def test_delta_t_slices_match(real_files):
    for f in real_files[:2]:
        theirs = [c for c in oe_all(f, delta_t=10_000) if len(c)]
        mine = [c.copy() for c in ue.open(str(f)).stream(delta_t=10_000)]
        assert len(theirs) == len(mine)
        assert all(fields_equal(a, b) for a, b in zip(theirs, mine))


@pytest.mark.parametrize("fmt", ["evt2", "evt21", "evt3"])
def test_files_we_write_are_read_back_by_openeb(raw_files, events_big, fmt):
    theirs = np.concatenate(oe_all(raw_files[fmt], delta_t=50_000))
    assert fields_equal(theirs, ue.read(str(raw_files[fmt])).records)
    src = events_big.as_aos().records
    assert all(np.array_equal(theirs[k], src[k]) for k in ("x", "y", "p"))
    shift = np.unique(src["t"] - theirs["t"])  # OpenEB counts from the first time-high word, as the default here does
    assert len(shift) == 1 and 0 <= shift[0] <= src["t"][0]


def test_openeb_reads_a_dat_we_write(raw_files):
    theirs = np.concatenate(oe_all(raw_files["dat"], delta_t=50_000))
    assert fields_equal(theirs, ue.read(str(raw_files["dat"])).records)
