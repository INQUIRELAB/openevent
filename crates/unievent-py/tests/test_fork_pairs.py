"""A fork never copies double-mapped event storage, and neither process can change what the other's arrays show."""
import os
import subprocess
import sys
import textwrap

import pytest


pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="double-mapped buffers are Linux only")


def run(code, *args):
    try:
        child = subprocess.run([sys.executable, "-c", textwrap.dedent(code), *args], capture_output=True, text=True, timeout=60, env=dict(os.environ, EVENT_VISION_SDK_DOUBLE_MAP="1"))
    except subprocess.TimeoutExpired as error:
        return None, "timed out: " + str(error)
    return child.stdout.split(), f"{child.returncode} {child.stdout} {child.stderr[-1500:]}"


MAPS = """
        def mapping(at):
            for line in open("/proc/self/maps"):
                f = line.split()
                a, b = (int(v, 16) for v in f[0].split("-"))
                if a <= at < b:
                    return f[1] + ":" + (f[5] if len(f) > 5 else "anon")
            return "gone"
"""


def test_a_parent_take_after_fork_leaves_the_childs_view_read_only():
    out, detail = run("""
        import ctypes, os, signal, time, numpy as np
        libc = ctypes.CDLL(None, use_errno=True)
        atfork = getattr(libc, "__register_atfork")
        atfork.argtypes = [ctypes.c_void_p] * 4
        signal.signal(signal.SIGUSR1, lambda *a: None)
        assert atfork(None, None, ctypes.cast(libc.pause, ctypes.c_void_p).value, None) == 0
        import event_vision_sdk as ue
    """ + MAPS + """
        n = 1000
        ev = ue.Events.from_arrays(np.arange(n) % 8, np.arange(n) % 8, np.arange(n) % 2, np.arange(n) + 3, (8, 8))
        held = ev.t
        want = held.copy()
        r, w = os.pipe()
        pid = os.fork()
        if pid == 0:
            seen = mapping(held.__array_interface__["data"][0])
            os.write(w, ("%s %s" % (seen.split(":")[0], "SAME" if np.array_equal(held, want) else "CHANGED")).encode())
            os._exit(0)
        del held
        ev.take()["t"][:] = -1
        while not os.waitpid(pid, os.WNOHANG)[0]:
            os.kill(pid, signal.SIGUSR1)
            time.sleep(0.05)
        print(os.read(r, 64).decode())
    """)
    assert out is not None and len(out) == 2 and out[0].startswith("r-") and out[1] == "SAME", f"A_CHILDS_VIEW_MUST_STAY_READ_ONLY_AFTER_A_PARENT_TAKE: {detail}"


def test_a_fork_during_a_paused_fill_copies_nothing():
    out, detail = run("""
        import os, threading, numpy as np, event_vision_sdk as ue
        from event_vision_sdk import _native as native
        assert hasattr(native, "_test_arm"), "build the acceptance wheel with --features test-seams"
    """ + MAPS + """
        n, big = 1000, 3 * 65536 + 7
        old = ue.Events.from_arrays(np.arange(n) % 8, np.arange(n) % 8, np.arange(n) % 2, np.arange(n) + 3, (8, 8))
        view = old.t
        want = view.copy()
        armed, box = threading.Event(), {}
        def fill():
            box["ctl"] = native._test_arm("events.chunk", 22)
            armed.set()
            box["ev"] = ue.Events.from_arrays(np.arange(big) % 8, np.arange(big) % 8, np.arange(big) % 2, np.arange(big), (8, 8))
            native._test_clear()
        a = threading.Thread(target=fill)
        a.start()
        armed.wait()
        assert box["ctl"].wait()
        r, w = os.pipe()
        pid = os.fork()
        if pid == 0:
            seen = mapping(view.__array_interface__["data"][0])
            same = np.array_equal(view, want)
            os.write(w, ("%s %s" % ("SHARED" if "memfd:event-vision-sdk-events" in seen else "COPIED:" + seen, "SAME" if same else "CHANGED")).encode())
            os._exit(0)
        box["ctl"].release()
        a.join()
        child = os.read(r, 256).decode()
        os.waitpid(pid, 0)
        filled = np.array_equal(box["ev"].t, np.arange(big))
        print(child, "FILLED" if filled else "LOST", "SAME" if np.array_equal(view, want) else "CHANGED")
    """)
    assert out == ["SHARED", "SAME", "FILLED", "SAME"], f"A_FORK_MUST_NOT_COPY_EVENT_STORAGE: {detail}"


def test_a_fill_forked_from_a_signal_handler_stops_in_the_child_and_finishes_in_the_parent():
    out, detail = run("""
        import os, signal, threading, numpy as np, event_vision_sdk as ue
        from event_vision_sdk import _native as native
        assert hasattr(native, "_test_arm"), "build the acceptance wheel with --features test-seams"
        big = 4 * 65536 + 7
        r, w = os.pipe()
        forked = []
        def handler(*_):
            if not forked:
                forked.append(os.fork())
        signal.signal(signal.SIGUSR1, handler)
        ctl = native._test_arm("events.chunk", 27)
        def poke():
            ctl.wait()
            os.kill(os.getpid(), signal.SIGUSR1)
            ctl.release()
        threading.Thread(target=poke).start()
        try:
            ev = ue.Events.from_arrays(np.arange(big) % 8, np.arange(big) % 8, np.arange(big) % 2, np.arange(big), (8, 8))
            got = "FILLED" if np.array_equal(ev.t, np.arange(big)) and np.array_equal(ev.x, np.arange(big) % 8) else "LOST"
        except Exception as error:
            got = type(error).__name__
        native._test_clear()
        if forked[0] == 0:
            os.write(w, got.encode())
            os._exit(0)
        os.waitpid(forked[0], 0)
        print(os.read(r, 64).decode(), got)
    """)
    assert out == ["RuntimeError", "FILLED"], f"A_FILL_SPLIT_BY_A_FORK_MUST_STOP_IN_THE_CHILD_AND_FINISH_IN_THE_PARENT: {detail}"


def test_a_foreign_fork_handler_may_allocate_events():
    out, detail = run("""
        import ctypes, gc, os, numpy as np, event_vision_sdk as ue
        libc = ctypes.CDLL(None, use_errno=True)
        atfork = getattr(libc, "__register_atfork")
        atfork.argtypes = [ctypes.c_void_p] * 4
        n = 1000
        cols = (np.arange(n) % 8, np.arange(n) % 8, np.arange(n) % 2, np.arange(n))
        made = []
        @ctypes.CFUNCTYPE(None)
        def prepare():
            made.append(ue.Events.from_arrays(*cols, (8, 8)))
        assert atfork(ctypes.cast(prepare, ctypes.c_void_p).value, None, None, None) == 0
        first = ue.Events.from_arrays(*cols, (8, 8))
        go = os.pipe()
        pid = os.fork()
        if pid == 0:
            os.read(go[0], 1)
            os._exit(0 if np.array_equal(made[0].t, cols[3]) and np.array_equal(first.t, cols[3]) else 3)
        made.clear()
        del first
        gc.collect()
        keep = [ue.Events.from_arrays(*cols[:3], cols[3] + 1, (8, 8)) for _ in range(40)]
        os.write(go[1], b"g")
        print("FORKED", os.waitpid(pid, 0)[1], "SAME" if all(np.array_equal(k.t, cols[3] + 1) for k in keep) else "CHANGED")
    """)
    assert out == ["FORKED", "0", "SAME"], f"A_FOREIGN_FORK_HANDLER_MUST_NOT_DEADLOCK: {detail}"


def test_a_read_split_by_a_fork_stops_in_the_child(raw_files):
    out, detail = run("""
        import os, signal, sys, threading, event_vision_sdk as ue
        from event_vision_sdk import _native as native
        assert hasattr(native, "_test_arm"), "build the acceptance wheel with --features test-seams"
        r, w = os.pipe()
        forked = []
        def handler(*_):
            if not forked:
                forked.append(os.fork())
        signal.signal(signal.SIGUSR1, handler)
        native._test_reset_poll_clock()
        ctl = native._test_arm("signals.poll", 1)
        def poke():
            ctl.wait()
            os.kill(os.getpid(), signal.SIGUSR1)
            ctl.release()
        threading.Thread(target=poke).start()
        try:
            got = "READ%d" % len(ue.open(sys.argv[1]).read(layout="soa"))
        except Exception as error:
            got = type(error).__name__
        native._test_clear()
        if forked[0] == 0:
            os.write(w, got.encode())
            os._exit(0)
        os.waitpid(forked[0], 0)
        print(os.read(r, 64).decode(), got)
    """, str(raw_files["evt21"]))
    assert out == ["RuntimeError", "READ300000"], f"A_READ_SPLIT_BY_A_FORK_MUST_STOP_IN_THE_CHILD: {detail}"


def test_a_batch_split_by_a_fork_stops_in_the_child():
    out, detail = run("""
        import os, signal, threading, numpy as np, event_vision_sdk as ue
        from event_vision_sdk import _native as native
        assert hasattr(native, "_test_arm"), "build the acceptance wheel with --features test-seams"
        n = 200_000
        records = np.zeros(n, dtype=ue.EVENT_DTYPE)
        records["x"], records["y"], records["p"], records["t"] = np.arange(n) % 8, np.arange(n) % 8, np.arange(n) % 2, np.arange(n)
        r, w = os.pipe()
        forked = []
        def handler(*_):
            if not forked:
                forked.append(os.fork())
        signal.signal(signal.SIGUSR1, handler)
        ctl = native._test_arm("events.chunk", 2)
        def poke():
            ctl.wait()
            os.kill(os.getpid(), signal.SIGUSR1)
            ctl.release()
        threading.Thread(target=poke).start()
        try:
            ev = ue.Events.from_records(records, (8, 8))
            got = "EVENTS%d" % len(ev) + ("SAME" if np.array_equal(ev.t, records["t"]) else "CHANGED")
        except Exception as error:
            got = type(error).__name__
        native._test_clear()
        if forked[0] == 0:
            os.write(w, got.encode())
            os._exit(0)
        os.waitpid(forked[0], 0)
        print(os.read(r, 64).decode(), got)
    """)
    assert out == ["RuntimeError", "EVENTS200000SAME"], f"A_BATCH_SPLIT_BY_A_FORK_MUST_STOP_IN_THE_CHILD: {detail}"
