"""Native entry points release the GIL and poll signals at bounded work boundaries."""
import event_vision_sdk as ue
from _controlled_native import run_native


def test_today_sniff_releases_gil(raw_files):
    assert run_native(  # PYTHON_SNIFF_GIL
'''
import sys
import event_vision_sdk as ue
from _controlled_native import progress_during
recording = progress_during(lambda: ue.open(sys.argv[1]))
assert len(recording.read()) == 300_000
''', raw_files["evt21"])


def test_today_mcap_stream_open_releases_gil(raw_files, tmp_path):
    path = tmp_path / "source.mcap"
    ue.archive.write(str(path), str(raw_files["evt21"]))
    assert run_native(  # PYTHON_MCAP_OPEN_GIL
'''
import sys
import event_vision_sdk as ue
from _controlled_native import progress_during
recording = ue.open(sys.argv[1])
stream = progress_during(recording.stream)
assert sum(map(len, stream)) == 300_000
stream.close()
''', path)


def test_today_stream_close_releases_gil(raw_files):
    assert run_native(  # PYTHON_STREAM_CLOSE_GIL
'''
import sys
import event_vision_sdk as ue
from _controlled_native import progress_during
stream = ue.open(sys.argv[1], chunk_bytes=64).stream(prefetch=1)
next(stream)
progress_during(stream.close)
assert stream.done
''', raw_files["evt21"])


def test_today_long_whole_read_checks_signals_within_one_second(raw_files):
    # Keep the mutation entry point; verdict checks work boundaries, not seconds.
    assert run_native(  # PYTHON_WHOLE_READ_SIGNAL_BOUNDARY
'''
import sys
import event_vision_sdk as ue
from _controlled_native import interrupt_during
recording = ue.open(sys.argv[1], time_base='absolute', chunk_bytes=64)
interrupt_during(recording.read)
''', raw_files["evt21"])


def test_today_stream_signal_polling_allows_concurrent_stats(raw_files):
    assert run_native(  # PYTHON_STATS_SIGNAL_HANDSHAKE
'''
import _thread
import sys
import threading
import event_vision_sdk as ue
from _controlled_native import armed
stream = ue.open(sys.argv[1], time_base='absolute', chunk_bytes=64).stream(n_events=300_000)
with armed('signals.poll') as pull:
    inspector_ready = threading.Event()
    inspector_control = []
    stats = []
    def inspect():
        with armed('reader.contention') as contention:
            inspector_control.append(contention)
            inspector_ready.set()
            if pull.wait():
                stats.append(stream.stats)
    def coordinate():
        inspector_ready.wait()
        contention = inspector_control[0]
        if contention.wait():
            _thread.interrupt_main()
            pull.release()
            # Keep a forbidden held-GIL accessor parked until the pull has
            # unwound and released its state mutex. Releasing it here would
            # let the mutant spin with the GIL and hide this assertion behind
            # run_native's deadlock guard. The detached path keeps its original
            # concurrent stats/signal handshake.
            if not contention.gil_held:
                contention.release()
    inspector = threading.Thread(target=inspect)
    coordinator = threading.Thread(target=coordinate)
    inspector.start()
    coordinator.start()
    outcome = 'returned'
    try:
        next(stream)
    except KeyboardInterrupt:
        outcome = 'KeyboardInterrupt'
    finally:
        pull.cancel()
        for control in inspector_control:
            control.cancel()
        inspector.join()
        coordinator.join()
    assert not pull.gil_held and not inspector_control[0].gil_held, 'reader contention held the GIL at its checkpoint'
    assert outcome == 'KeyboardInterrupt' and stats, (outcome, stats)
    assert pull.hits == 1 and inspector_control[0].hits > 0
stream.close()
''', raw_files["evt21"])


def test_today_prefetch_wait_checks_signals_within_one_second(raw_files):
    assert run_native(  # PYTHON_PREFETCH_SIGNAL_BOUNDARY
'''
import sys
import event_vision_sdk as ue
from _controlled_native import interrupt_during
stream = ue.open(sys.argv[1], chunk_bytes=64).stream(prefetch=1)
values = interrupt_during(lambda: next(stream), point='prefetch.wait', block_at=1)
assert values == [100_000], ('prefetch must poll signals after each bounded receive', values)
stream.close()
''', raw_files["evt21"])


def test_reader_real_probe_smoke(raw_files):
    # Actual I/O, poll clock, prefetch receive and worker shutdown, without controls.
    recording = ue.open(str(raw_files["evt21"]), chunk_bytes=64)
    assert len(recording.read()) == 300_000
    stream = recording.stream(prefetch=1)
    assert sum(map(len, stream)) == 300_000
    stream.close()
    assert stream.done
