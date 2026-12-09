"""Detached writers and ledger operations allow Python progress and Ctrl-C."""
import pytest
import event_vision_sdk as ue
from _controlled_native import run_native


def test_native_checkpoint_records_gil_state():
    from _controlled_native import armed
    from event_vision_sdk import _native as native
    with armed("test.gil", block_at=0) as attached:
        native._test_checkpoint_gil(False)
        assert attached.hits == 1 and attached.gil_held, "PYTHON_CHECKPOINT_GIL_OBSERVER"
    with armed("test.gil", block_at=0) as detached:
        native._test_checkpoint_gil(True)
        assert detached.hits == 1 and not detached.gil_held, "detached checkpoint must observe the released GIL"


def test_signal_poll_clock_boundaries():
    from _controlled_native import armed
    from event_vision_sdk import _native as native
    with armed("signals.poll", block_at=0) as clock:
        native._test_reset_poll_clock()
        native._test_signal_checkpoint()
        assert clock.hits == 1, "first native block must check signals"
        observed = []
        for age in (0, 99_999, 100_000, 100_001):
            clock.set_elapsed_us(age)
            before = clock.hits
            native._test_signal_checkpoint()
            observed.append(clock.hits - before)
        assert observed == [0, 0, 1, 1], "PYTHON_SIGNAL_CLOCK_BOUNDARIES"


@pytest.mark.parametrize("operation", ["save", "load"])
def test_today_ledger_io_releases_gil(tmp_path, operation):
    assert run_native(  # PYTHON_LEDGER_GIL
'''
import sys
import event_vision_sdk as ue
from _controlled_native import progress_during
ledger = ue.Ledger()
ledger.anomaly('Io', 'retained metadata', 1)
path, operation = sys.argv[1:]
ledger.save(path)
if operation == 'save':
    progress_during(lambda: ledger.save(path))
else:
    restored = progress_during(lambda: ue.Ledger.load(path))
    assert restored.to_json() == ledger.to_json()
''', tmp_path / "ledger.json", operation)


@pytest.mark.parametrize("writer", ["raw", "dat", "archive", "encode"])
def test_today_writer_interrupts_within_one_second(tmp_path, writer):
    assert run_native(  # PYTHON_WRITER_SIGNAL_BOUNDARY
'''
import sys
import numpy as np
import event_vision_sdk as ue
from _controlled_native import interrupt_during
n = 200_003
events = ue.Events.from_arrays(np.zeros(n, dtype='u2'), np.zeros(n, dtype='u2'),
                              np.zeros(n, dtype='u1'), np.arange(n, dtype='i8'), (8, 8))
path, writer = sys.argv[1:]
operations = {'raw': lambda: ue.write_raw(path, events),
              'dat': lambda: ue.write_dat(path, events),
              'archive': lambda: ue.archive.write(path, events),
              'encode': lambda: ue.encode(events)}
interrupt_during(operations[writer])
''', tmp_path / "output", writer)


def test_writer_and_ledger_real_poll_smoke(tmp_path):
    events = ue.Events.from_arrays([1, 2], [1, 2], [0, 1], [1, 2], (8, 8))
    ue.write_raw(str(tmp_path / "output.raw"), events)
    ue.write_dat(str(tmp_path / "output.dat"), events)
    ue.archive.write(str(tmp_path / "output.mcap"), events)
    assert ue.encode(events)
    ledger = ue.Ledger()
    ledger.anomaly("Io", "metadata", 1)
    ledger.save(str(tmp_path / "ledger.json"))
    assert ue.Ledger.load(str(tmp_path / "ledger.json")).to_json() == ledger.to_json()


@pytest.mark.parametrize("key", ["evt", "format", "geometry", "endianness"])
def test_today_reserved_raw_header_rejected(tmp_path, key):
    events = ue.Events.from_arrays([1], [1], [1], [1], (8, 8))
    error = None
    try:
        ue.write_raw(str(tmp_path / "output.raw"), events, header={key: "bad"})
    except ValueError as caught:
        error = caught
    assert isinstance(error, ValueError), "RAW_HEADER_MUST_REJECT_RESERVED_FIELDS"
