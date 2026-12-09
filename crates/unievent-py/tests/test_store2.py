import os, tempfile
import numpy as np
from event_vision_sdk import store


def scan(n, seed=0):
    r = np.random.default_rng(seed)
    a = np.zeros(n, dtype=store.DTYPE)
    a["t"] = np.cumsum(r.choice([0, 0, 1, 2, 90_000], n, p=[0.5, 0.2, 0.2, 0.0999, 0.0001])) + 7
    a["y"] = np.repeat(r.integers(0, 720, n // 4 + 1), 4)[:n]
    a["x"] = (np.cumsum(r.integers(1, 4, n)) % 1280)
    a["p"] = (np.arange(n) // 3) % 2
    return a


def test_round_trip_levels():
    a = scan(100_000)
    for level in ("fast", "max", "ctx"):
        b = store.encode2(a, 1280, 720, level)
        assert len(b) < a.nbytes // 2
        assert np.array_equal(store.decode2(b), a)


def test_write_open_window():
    a = scan(150_000, 1)
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "a.oes2")
        n = store.write2(p, a, 1280, 720)
        assert n == os.path.getsize(p)
        st = store.open(p)
        assert isinstance(st, store.Store2)
        assert len(st) == len(a) and st.sensor_size == (1280, 720)
        assert np.array_equal(st.read(), a)
        t0, t1 = int(a["t"][5000]), int(a["t"][90000])
        assert np.array_equal(st.window(t0, t1), a[(a["t"] >= t0) & (a["t"] < t1)])
        assert st.directory().shape == (st.blocks, 2)


def test_ctx_level_window():
    a = scan(140_000, 3)
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "c.oes2")
        store.write2(p, a, 1280, 720, "ctx")
        st = store.open(p)
        t0, t1 = int(a["t"][70000]), int(a["t"][135000])
        assert np.array_equal(st.window(t0, t1), a[(a["t"] >= t0) & (a["t"] < t1)])


def test_bad_level():
    try:
        store.encode2(scan(10), 1280, 720, "best")
    except ValueError:
        return
    raise AssertionError("bad level accepted")


def test_decode2_gpu():
    import pytest
    cp = pytest.importorskip("cupy")
    try:
        cp.cuda.runtime.getDeviceCount()
    except Exception:
        pytest.skip("no CUDA device")
    a = scan(200_000, 2)
    for level in ("fast", "max"):
        b = store.encode2(a, 1280, 720, level)
        got = store.decode2_gpu(b).get().view(np.uint8).view(store.DTYPE)
        assert np.array_equal(got, a)
    try:
        store.decode2_gpu(b"OESTORE1" + bytes(40))
    except ValueError:
        return
    raise AssertionError("bad magic accepted")
