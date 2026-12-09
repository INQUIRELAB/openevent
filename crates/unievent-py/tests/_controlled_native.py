"""Native scheduling handshakes; the child watchdog contains planted deadlocks."""
import _thread
from contextlib import contextmanager
from pathlib import Path
import subprocess
import sys
import threading

from event_vision_sdk import _native as native


class NativeResult:
    def __init__(self, passed, detail):
        self.passed, self.detail = passed, detail

    def __bool__(self):
        return self.passed

    def __repr__(self):
        return self.detail


def run_native(code, *args):
    prelude = "import sys; sys.path.insert(0, " + repr(str(Path(__file__).parent)) + ")\n"
    try:
        child = subprocess.run([sys.executable, "-c", prelude + code, *map(str, args)],
                               text=True, capture_output=True, timeout=60)
    except subprocess.TimeoutExpired as error:
        return NativeResult(False, "native checkpoint synchronization deadlocked: " + str(error))
    return NativeResult(child.returncode == 0, repr((child.returncode, child.stdout, child.stderr)))


@contextmanager
def armed(point, block_at=1):
    assert hasattr(native, "_test_arm"), "build the acceptance wheel with --features test-seams"
    control = native._test_arm(point, block_at)
    try:
        yield control
    finally:
        control.cancel()
        native._test_clear()


def progress_during(call, point="signals.enter", action=lambda: None):
    with armed(point) as control:
        progressed = []
        def worker():
            if control.wait():
                action()
                progressed.append(True)
                control.release()
        thread = threading.Thread(target=worker)
        thread.start()
        old_interval = sys.getswitchinterval()
        try:
            sys.setswitchinterval(60)
            result = call()
        finally:
            sys.setswitchinterval(old_interval)
            control.cancel()
            thread.join()
        assert not control.gil_held, "native operation held the GIL at its checkpoint"
        assert progressed and control.hits > 0, "native operation did not release the GIL at its checkpoint"
        return result


def interrupt_during(call, point="signals.poll", block_at=2):
    with armed(point, block_at) as control:
        delivered = []
        def sender():
            if control.wait():
                delivered.append(True)
                _thread.interrupt_main()
                control.release()
        thread = threading.Thread(target=sender)
        thread.start()
        outcome = "returned"
        try:
            call()
        except KeyboardInterrupt:
            outcome = "KeyboardInterrupt"
        finally:
            control.cancel()
            thread.join()
        assert delivered, "operation never reached the controlled native boundary"
        assert outcome == "KeyboardInterrupt", ("native operation did not poll the pending signal", outcome)
        assert control.hits == block_at, ("signal was checked after additional native batches", control.hits, block_at)
        return control.values
