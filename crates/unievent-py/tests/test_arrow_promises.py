"""The Arrow export keeps the promises the guide makes: read-only storage, a clean exit, Ctrl-C still interrupts."""
import ctypes
import os
import signal
import subprocess
import sys
import textwrap

import pytest

import event_vision_sdk as ue

from conftest import synth_arrays


def child(code, timeout, sealed=False):
    env = {k: v for k, v in os.environ.items() if k != "EVENT_VISION_SDK_SEAL"}
    if sealed:
        env["EVENT_VISION_SDK_SEAL"] = "1"
    return subprocess.run([sys.executable, "-c", textwrap.dedent(code)], capture_output=True, text=True, timeout=timeout, env=env)


WRITES = {
    "pyarrow_dlpack": ("pyarrow", "torch.from_dlpack(pa.table(ev).column('x').chunk(0))[0] = 7"),
    "from_numpy": ("torch", "torch.from_numpy(ev.t)[0] = -1"),
    "as_tensor": ("torch", "torch.as_tensor(ev.t)[0] = -1"),
    "ctypes": (None, "ctypes.memset((a := ev.t).ctypes.data, 0xff, 8)"),
}


@pytest.mark.parametrize("sealed", [False, True], ids=["default", "sealed"])
@pytest.mark.parametrize("route", WRITES)
def test_arrow_consumers_cannot_write_event_storage(route, sealed):
    need, write = WRITES[route]
    if need:
        pytest.importorskip(need)
        pytest.importorskip("torch", exc_type=ImportError)
    imports = "import ctypes, numpy as np, event_vision_sdk as ue" + (", pyarrow as pa, torch" if need == "pyarrow" else ", torch" if need else "")
    run = child(f"""
        {imports}
        n = 1 << 20
        ev = ue.Events.from_arrays(np.arange(n) % 8, np.arange(n) % 8, np.arange(n) % 2, np.arange(n), (8, 8))
        before = (ev.x.copy(), ev.t.copy())
        print("WRITING", flush=True)
        try:
            {write}
        except Exception:
            pass
        print("CHANGED" if not (np.array_equal(ev.x, before[0]) and np.array_equal(ev.t, before[1])) else "KEPT")
    """, 120, sealed)
    assert "WRITING" in run.stdout and "CHANGED" not in run.stdout and kept_or_stopped(run, sealed), "ARROW_EXPORT_MUST_KEEP_EVENT_STORAGE_READ_ONLY"


CONSUMERS = {
    "pyarrow_dlpack": ("pyarrow", "torch.from_dlpack(pa.table(ev).column('x').chunk(0))", "x", "7"),
    "from_numpy": ("torch", "torch.from_numpy(ev.t)", "t", "-1"),
    "as_tensor": ("torch", "torch.as_tensor(ev.t)", "t", "-1"),
}


@pytest.mark.parametrize("route", CONSUMERS)
def test_arrow_consumers_get_a_copy_when_sealing_is_refused(route):
    need, consumer, column, value = CONSUMERS[route]
    pytest.importorskip(need)
    pytest.importorskip("torch", exc_type=ImportError)
    if not hasattr(ue._native, "_test_refuse_seal"):
        pytest.skip("forcing a refused seal needs the test-seams build")
    imports = "import numpy as np, event_vision_sdk as ue" + (", pyarrow as pa, torch" if need == "pyarrow" else ", torch")
    run = child(f"""
        {imports}
        n = 1 << 20
        ue._native._test_refuse_seal(True)
        ev = ue.Events.from_arrays(np.arange(n) % 8, np.arange(n) % 8, np.arange(n) % 2, np.arange(n), (8, 8))
        before = (ev.x.copy(), ev.t.copy())
        tensor = {consumer}
        if not (isinstance(tensor, torch.Tensor) and tensor.shape == (n,) and tensor[:16].tolist() == ev.{column}[:16].tolist()):
            raise SystemExit("CONSUMER_NOT_BUILT")
        print("WRITING", flush=True)
        try:
            tensor[0] = {value}
        except RuntimeError:
            pass
        print("CHANGED" if not (np.array_equal(ev.x, before[0]) and np.array_equal(ev.t, before[1])) else "KEPT")
    """, 120, True)
    assert "WRITING" in run.stdout and "CHANGED" not in run.stdout and kept_or_stopped(run, sealed=False), f"REFUSED_SEAL_CONSUMERS_GET_A_COPY: {run.stdout} {run.stderr[-500:]}"


def kept_or_stopped(run, sealed):
    if sealed and sys.platform == "linux":
        return run.returncode == -signal.SIGSEGV
    return run.returncode == 0 and "KEPT" in run.stdout


CAPSULE_WRITE = """
        import ctypes, numpy as np, event_vision_sdk as ue
        from event_vision_sdk import _native as native
        native._test_refuse_seal({refused})
        get = ctypes.pythonapi.PyCapsule_GetPointer
        get.restype, get.argtypes = ctypes.c_void_p, [ctypes.py_object, ctypes.c_char_p]
        n = 1 << 20
        ev = ue.Events.from_arrays(np.arange(n) % 8, np.arange(n) % 8, np.arange(n) % 2, np.arange(n), (8, 8))
        _, array = ev.__arrow_c_array__()
        top = (ctypes.c_void_p * 10).from_address(get(array, b"arrow_array"))
        child = (ctypes.c_void_p * 10).from_address((ctypes.c_void_p * 4).from_address(top[6])[3])
        data = (ctypes.c_void_p * 2).from_address(child[5])[1]
        print("WRITING", flush=True)
        ctypes.memset(data, 0xff, 8)
        print("CHANGED" if int(ev.t[0]) != 0 else "KEPT")
"""


@pytest.mark.parametrize("sealed", [False, True], ids=["default", "sealed"])
def test_arrow_capsule_seals_storage_before_any_view(sealed):
    run = child(CAPSULE_WRITE.format(refused=False), 120, sealed)
    assert "WRITING" in run.stdout and "CHANGED" not in run.stdout and kept_or_stopped(run, sealed), "ARROW_CAPSULE_MUST_SEAL_EVENT_STORAGE"


def test_arrow_capsule_hands_out_a_copy_when_sealing_is_refused():
    run = child(CAPSULE_WRITE.format(refused=True), 120, True)
    assert "WRITING" in run.stdout and kept_or_stopped(run, sealed=False), f"ARROW_FALLBACK_MUST_EXPORT_A_COPY: {run.returncode} {run.stdout} {run.stderr[-500:]}"


@pytest.mark.parametrize("sealed", [False, True], ids=["default", "sealed"])
@pytest.mark.parametrize("route", WRITES)
@pytest.mark.parametrize("n", [1, 100, 5000])
@pytest.mark.skipif(sys.platform != "linux", reason="zero-copy sealed storage is memfd and mprotect on Linux only; other systems get a read-only copy by design")
def test_small_exports_never_hand_out_writable_event_storage(route, n, sealed):
    need, write = WRITES[route]
    if need:
        pytest.importorskip(need)
        pytest.importorskip("torch", exc_type=ImportError)
    imports = "import ctypes, numpy as np, event_vision_sdk as ue" + (", pyarrow as pa, torch" if need == "pyarrow" else ", torch" if need else "")
    run = child(f"""
        {imports}
        n = {n}
        ev = ue.Events.from_arrays(np.arange(n) % 8, np.arange(n) % 8, np.arange(n) % 2, np.arange(n), (8, 8))
        before = (ev.x.copy(), ev.t.copy())
        print("WRITING", flush=True)
        try:
            {write}
        except Exception:
            pass
        print("CHANGED" if not (np.array_equal(ev.x, before[0]) and np.array_equal(ev.t, before[1])) else "KEPT")
    """, 120, sealed)
    stopped = run.returncode == -signal.SIGSEGV
    assert "WRITING" in run.stdout and "CHANGED" not in run.stdout and (stopped or "KEPT" in run.stdout), f"SMALL_EXPORTS_MUST_NOT_SHARE_WRITABLE_STORAGE: {run.stdout} {run.stderr[-500:]}"
    assert stopped == sealed, "SMALL_EXPORTS_ARE_SEALED_ONLY_WHEN_ASKED_AND_COPIED_OTHERWISE"


def refuses_copy(make):
    try:
        make()
    except ValueError:
        return True
    return False


def test_asarray_without_copy_never_copies():
    import numpy as np
    from _controlled_native import native
    if np.lib.NumpyVersion(np.__version__) < "2.0.0":
        pytest.skip("NumPy 1 does not pass copy to __array__")
    a = np.arange(100)
    ev = ue.Events.from_arrays(a % 8, a % 8, a % 2, a, (8, 8)).as_aos().copy()
    native._test_refuse_seal(True)
    try:
        refused = refuses_copy(lambda: np.asarray(ev, copy=False))
        copied = np.asarray(ev)
    finally:
        native._test_refuse_seal(False)
    assert refused, "ASARRAY_WITHOUT_COPY_MUST_REFUSE_STORAGE_IT_CANNOT_SEAL"
    np.testing.assert_array_equal(copied["t"], a)
    if sys.platform != "linux":
        assert refuses_copy(lambda: np.asarray(ev, copy=False)), "ASARRAY_WITHOUT_COPY_IS_REFUSED_WHERE_STORAGE_CANNOT_BE_SEALED"
        return
    shared = np.asarray(ev, copy=False)
    assert shared.__array_interface__["data"][0] == ev.records.__array_interface__["data"][0]
    assert refuses_copy(lambda: np.asarray(ev, dtype=[("x", "<u4"), ("y", "<u4"), ("p", "<i4"), ("t", "<i8")], copy=False)), "ASARRAY_WITHOUT_COPY_MUST_REFUSE_A_CAST"
    assert np.asarray(ev, dtype=ue.EVENT_DTYPE, copy=False).__array_interface__["data"][0] == shared.__array_interface__["data"][0]


def test_asarray_without_copy_refuses_an_uncached_column_conversion():
    import numpy as np
    if np.lib.NumpyVersion(np.__version__) < "2.0.0":
        pytest.skip("NumPy 1 does not pass copy to __array__")
    a = np.arange(100)
    ev = ue.Events.from_arrays(a % 8, a % 8, a % 2, a, (8, 8))
    assert refuses_copy(lambda: np.asarray(ev, copy=False)), "ASARRAY_WITHOUT_COPY_MUST_REFUSE_AN_UNCACHED_CONVERSION"
    if sys.platform == "linux":
        kept = ev.records
        assert np.asarray(ev, copy=False).__array_interface__["data"][0] == kept.__array_interface__["data"][0]


@pytest.fixture
def big_raw(tmp_path):
    x, y, p, t = synth_arrays(5_000_000, 320, 320, seed=11)
    path = tmp_path / "big.raw"
    ue.write_raw(str(path), ue.Events.from_arrays(x, y, p, t, (320, 320)))
    return path


def test_interpreter_exits_while_duckdb_scans_a_stream(big_raw):
    pytest.importorskip("duckdb")
    try:
        run = child(f"""
            import threading, time, duckdb, event_vision_sdk as ue
            st = ue.open({str(big_raw)!r}).stream(n_events=50, layout="soa")
            threading.Thread(target=lambda: duckdb.sql("SELECT sum(t) FROM st").fetchone(), daemon=True).start()
            time.sleep(0.3)
        """, 60)
    except subprocess.TimeoutExpired:
        pytest.fail("ARROW_STREAM_MUST_NOT_HANG_INTERPRETER_EXIT")
    assert run.returncode == 0, run.stderr[-2000:]


def test_ctrl_c_interrupts_an_arrow_stream_read(big_raw):
    pa = pytest.importorskip("pyarrow")
    reader = pa.RecordBatchReader.from_stream(ue.open(str(big_raw)).stream(n_events=200_000, layout="soa"))
    old = signal.signal(signal.SIGALRM, lambda *_: os.kill(os.getpid(), signal.SIGINT))
    signal.setitimer(signal.ITIMER_REAL, 0.02)
    try:
        with pytest.raises(KeyboardInterrupt):
            for _ in reader:
                pass
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def test_polars_and_duckdb_tell_nanoseconds_from_microseconds():
    pl = pytest.importorskip("polars")
    duckdb = pytest.importorskip("duckdb")
    import numpy as np
    a = np.arange(10)
    us = ue.Events.from_arrays(a, a, a % 2, a, (16, 16))
    ns = ue.Events.from_arrays(a, a, a % 2, a, (16, 16), time_unit="ns")
    assert pl.DataFrame(us).schema["t"] != pl.DataFrame(ns).schema["t"], "ARROW_TIME_UNIT_MUST_REACH_POLARS"
    assert duckdb.sql("SELECT t FROM us").types != duckdb.sql("SELECT t FROM ns").types, "ARROW_TIME_UNIT_MUST_REACH_DUCKDB"


class _Stream(ctypes.Structure):
    _fields_ = [(n, ctypes.c_void_p) for n in ("get_schema", "get_next", "get_last_error", "release", "private_data")]


class _Array(ctypes.Structure):
    _fields_ = [(n, ctypes.c_int64) for n in ("length", "null_count", "offset", "n_buffers", "n_children")] + [(n, ctypes.c_void_p) for n in ("buffers", "children", "dictionary", "release", "private_data")]


def _stream_of(cap):
    get = ctypes.pythonapi.PyCapsule_GetPointer
    get.restype, get.argtypes = ctypes.c_void_p, [ctypes.py_object, ctypes.c_char_p]
    return _Stream.from_address(get(cap, b"arrow_array_stream"))


def _pull(s):
    a = _Array()
    rc = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p)(s.get_next)(ctypes.addressof(s), ctypes.addressof(a))
    n = a.length
    if rc == 0 and a.release:
        ctypes.CFUNCTYPE(None, ctypes.c_void_p)(a.release)(ctypes.addressof(a))
    return rc, n


def _last_error(s):
    return ctypes.CFUNCTYPE(ctypes.c_char_p, ctypes.c_void_p)(s.get_last_error)(ctypes.addressof(s))


@pytest.fixture
def small_raw(tmp_path):
    x, y, p, t = synth_arrays(20_000, 320, 320, seed=12)
    path = tmp_path / "small.raw"
    ue.write_raw(str(path), ue.Events.from_arrays(x, y, p, t, (320, 320)))
    return path


def test_arrow_stream_pulls_without_the_gil(small_raw):
    from _controlled_native import armed
    cap = ue.open(str(small_raw)).stream(n_events=1000, layout="soa").__arrow_c_stream__()
    s = _stream_of(cap)
    with armed("arrow.next", block_at=0) as probe:
        rc, n = _pull(s)
        assert rc == 0 and n == 1000 and probe.hits == 1 and not probe.gil_held, "ARROW_STREAM_MUST_PULL_WITHOUT_THE_GIL"


@pytest.mark.skipif(sys.platform == "win32", reason="needs os.fork")
def test_arrow_stream_refuses_a_forked_child(small_raw):
    cap = ue.open(str(small_raw)).stream(n_events=1000, layout="soa").__arrow_c_stream__()
    s = _stream_of(cap)
    r, w = os.pipe()
    pid = os.fork()
    if pid == 0:
        rc, _ = _pull(s)
        os.write(w, f"{rc} {(_last_error(s) or b'').decode()}".encode())
        os._exit(0)
    os.close(w)
    os.waitpid(pid, 0)
    got = os.read(r, 4096).decode()
    os.close(r)
    assert got.startswith("5 ") and "fork" in got, "ARROW_STREAM_MUST_REFUSE_A_FORKED_CHILD"
    assert _pull(s) == (0, 1000), "the parent still reads the stream"


def test_arrow_stream_export_consumes_the_stream(small_raw):
    st = ue.open(str(small_raw)).stream(n_events=1000, layout="soa")
    cap = st.__arrow_c_stream__()
    try:
        next(st)
        refused = False
    except RuntimeError:
        refused = True
    assert refused, "ARROW_EXPORT_MUST_CONSUME_THE_STREAM"
    assert _pull(_stream_of(cap)) == (0, 1000), "the export still reads every batch"
