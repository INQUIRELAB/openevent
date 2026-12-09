"""take() hands unshared event storage to the caller as writable arrays, no copy; shared storage stays read-only."""
import gc
import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest

import event_vision_sdk as ue

from conftest import synth_arrays

COLS = ("x", "y", "p", "t")


def events(layout="soa", n=5000):
    x, y, p, t = synth_arrays(n, 640, 480, seed=5)
    ev = ue.Events.from_arrays(x, y, p, t, (640, 480))
    return ev if layout == "soa" else ev.as_aos().copy()


def ptr(column):
    return column.__array_interface__["data"][0]


def snapshot(ev):
    out = {c: (ptr(getattr(ev, c)), getattr(ev, c).copy()) for c in COLS}
    gc.collect()
    return out


@pytest.mark.parametrize("layout", ["soa", "aos"])
@pytest.mark.skipif(sys.platform != "linux", reason="zero-copy sealed storage is memfd and mprotect on Linux only; other systems get a read-only copy by design")
def test_take_hands_over_storage_without_copy(layout):
    ev = events(layout)
    before = snapshot(ev)
    taken = ev.take()
    assert list(taken) == list(COLS)
    for c in COLS:
        assert ptr(taken[c]) == before[c][0], "TAKE_MUST_HAND_OVER_EVENT_STORAGE"
        np.testing.assert_array_equal(taken[c], before[c][1])
        assert taken[c].flags.writeable
    taken["t"] -= taken["t"][0]
    assert taken["t"][0] == 0


@pytest.mark.skipif(sys.platform != "linux", reason="zero-copy sealed storage is memfd and mprotect on Linux only; other systems get a read-only copy by design")
def test_take_refuses_shared_storage():
    ev = events()
    view = ev.x
    with pytest.raises(BufferError, match="shared"):
        ev.take()
    del view
    gc.collect()
    part = ev[10:20]
    with pytest.raises(BufferError, match="shared"):
        ev.take()
    with pytest.raises(BufferError, match="shared"):
        part.take()
    del part
    exported = ev.__arrow_c_array__()
    with pytest.raises(BufferError, match="shared"):
        ev.take()
    del exported
    gc.collect()
    assert ptr(ev.take()["t"]) != 0


def test_taken_events_refuse_every_read():
    ev = events()
    ev.take()
    with pytest.raises(BufferError, match="taken"):
        ev.take()
    for read in (lambda: ev.x, lambda: ev["t"], lambda: ev.records, lambda: ev.columns(), lambda: ev[0], lambda: ev[1:3],
                 lambda: ev.window(0, 10**9), lambda: ev.copy(), lambda: ev.as_aos(), lambda: np.asarray(ev), lambda: ev.t0,
                 lambda: ev.__arrow_c_array__(), lambda: ev.__arrow_c_stream__(), lambda: ue.represent(ev, "event_count")):
        with pytest.raises(BufferError, match="taken"):
            read()
    assert len(ev) == 5000 and "taken" in repr(ev)


def test_torch_take_shares_and_may_write():
    torch = pytest.importorskip("torch", exc_type=ImportError)
    ev = events()
    before = snapshot(ev)
    tensors = ue.torch.take(ev)
    for c in COLS:
        assert tensors[c].data_ptr() == before[c][0]
    tensors["t"].sub_(tensors["t"][0].item())
    assert int(tensors["t"][0]) == 0


@pytest.mark.skipif(sys.platform != "linux", reason="zero-copy sealed storage is memfd and mprotect on Linux only; other systems get a read-only copy by design")
def test_dropped_events_give_the_allocator_writable_storage(tmp_path):
    path = tmp_path / "events.npy"
    n = 1 << 18
    np.save(path, np.array([(i % 8, i % 8, i, i % 2) for i in range(n)], dtype=[("x", "<u2"), ("y", "<u2"), ("t", "<i8"), ("p", "u1")]))
    code = textwrap.dedent(f"""
        import ctypes, gc, event_vision_sdk as ue
        libc = ctypes.CDLL(None)
        assert libc.mallopt(-3, 64 << 20) == 1 and libc.mallopt(-1, 1 << 30) == 1
        def perms(at):
            for line in open("/proc/self/maps"):
                a, b = (int(v, 16) for v in line.split()[0].split("-"))
                if a <= at < b:
                    return line.split()[1]
            return "gone"
        ev = ue.open({str(path)!r}, geometry=(8, 8)).read(layout="soa")
        at = ev.t.__array_interface__["data"][0]
        sealed = perms(at)
        del ev
        gc.collect()
        print(sealed, perms(at))
    """)
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    sealed, after = run.stdout.split()
    assert sealed.startswith("r-"), run.stdout
    assert after == "gone" or after.startswith("rw"), "DROPPED_STORAGE_MUST_BE_WRITABLE"


@pytest.mark.parametrize("layout", ["soa", "aos"])
def test_take_unseals_page_protected_storage(layout):
    code = textwrap.dedent(f"""
        import numpy as np, event_vision_sdk as ue
        for n in (1 << 18, 1 << 20):
            ev = ue.Events.from_arrays(np.arange(n) % 8, np.arange(n) % 8, np.arange(n) % 2, np.arange(n), (8, 8))
            if {layout!r} == "aos":
                ev = ev.as_aos().copy()
            seen = (int(ev.t[0]), int(ev.x[0]))
            taken = ev.take()
            taken["t"][0] = -1
            taken["x"][1] = 5
            print("WROTE", int(taken["t"][0]), int(taken["x"][1]))
    """)
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert run.returncode == 0 and run.stdout.count("WROTE -1 5") == 2, "TAKE_MUST_UNSEAL_EVENT_STORAGE"


@pytest.mark.skipif(sys.platform == "win32", reason="needs os.fork")
def test_take_in_a_forked_child_never_changes_the_parents_events():
    code = textwrap.dedent("""
        import os, numpy as np, event_vision_sdk as ue
        n = 1000
        ev = ue.Events.from_arrays(np.arange(n) % 8, np.arange(n) % 8, np.arange(n) % 2, np.arange(n) + 3, (8, 8))
        r, w = os.pipe()
        pid = os.fork()
        if pid == 0:
            try:
                ev.take()["t"][0] = -1
                os.write(w, b"TOOK")
            except Exception:
                os.write(w, b"REFUSED")
            os._exit(0)
        os.waitpid(pid, 0)
        print(os.read(r, 16).decode(), int(ev.t[0]))
    """)
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert run.returncode == 0 and run.stdout.split() == ["TOOK", "3"], f"A_FORKED_CHILD_MUST_NOT_CHANGE_THE_PARENTS_EVENTS: {run.stdout} {run.stderr[-500:]}"


FORKED = textwrap.dedent("""
    import gc, os, sys, numpy as np, event_vision_sdk as ue
    n = 1000
    def fresh(k):
        return ue.Events.from_arrays(np.arange(n) % 8, np.arange(n) % 8, np.arange(n) % 2, np.arange(n) + k, (8, 8))
    ev = fresh(3)
    held = ev.take() if sys.argv[1] == "taken" else {"t": ev.t}
    want = held["t"].copy()
    at = held["t"].__array_interface__["data"][0]
    go, done = os.pipe(), os.pipe()
    pid = os.fork()
    if pid == 0:
        os.read(go[0], 1)
        same = np.array_equal(held["t"], want)
        if sys.argv[1] == "taken":
            held["t"][0] = 11
        os.write(done[1], b"SAME" if same else b"CHANGED")
        os._exit(0)
    os.close(done[1])
    if sys.argv[1] == "take":
        del held
        gc.collect()
        taken = ev.take()["t"]
        taken[:] = -1
        moved = taken.__array_interface__["data"][0] != at
    elif sys.argv[1] == "reuse":
        del held, ev
        gc.collect()
        keep = [fresh(10**6) for _ in range(40)]
    else:
        held["t"][:] = -1
    os.write(go[1], b"g")
    print(os.read(done[0], 16).decode(), os.waitpid(pid, 0)[1], *(["COPIED" if moved else "SHARED"] if sys.argv[1] == "take" else []))
""")


@pytest.mark.parametrize("parent", ["take", "reuse", "taken"])
@pytest.mark.skipif(sys.platform == "win32", reason="needs os.fork")
def test_the_parent_never_changes_a_forked_childs_events(parent):
    run = subprocess.run([sys.executable, "-c", FORKED, parent], capture_output=True, text=True, timeout=120, env=dict(os.environ, EVENT_VISION_SDK_DOUBLE_MAP="1"))
    want = ["SAME", "0"] + (["COPIED"] if parent == "take" else [])
    assert run.returncode == 0 and run.stdout.split() == want, f"A_PARENT_MUST_NOT_CHANGE_A_FORKED_CHILDS_EVENTS: {run.stdout} {run.stderr[-500:]}"


@pytest.mark.parametrize("parent", ["take", "reuse", "taken"])
@pytest.mark.skipif(sys.platform == "win32", reason="needs os.fork")
def test_with_pairs_off_the_parent_never_changes_a_forked_childs_events(parent):
    run = subprocess.run([sys.executable, "-c", FORKED, parent], capture_output=True, text=True, timeout=120, env=dict(os.environ, EVENT_VISION_SDK_DOUBLE_MAP="0"))
    assert run.returncode == 0 and run.stdout.split()[:2] == ["SAME", "0"], f"PAIRS_OFF_PARENT_MUST_NOT_CHANGE_A_FORKED_CHILDS_EVENTS: {run.stdout} {run.stderr[-500:]}"
