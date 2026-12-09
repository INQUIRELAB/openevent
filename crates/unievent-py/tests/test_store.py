import os, tempfile
import numpy as np
import event_vision_sdk as s
from event_vision_sdk import store


def sample(n, seed=0):
    r = np.random.default_rng(seed)
    a = np.zeros(n, dtype=store.DTYPE)
    a["t"] = np.cumsum(r.integers(0, 3, n)) + 100
    a["x"] = r.integers(0, 1280, n)
    a["y"] = r.integers(0, 720, n)
    a["p"] = r.integers(0, 2, n)
    return a


def test_write_read_window():
    a = sample(50_000)
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "a.oes")
        n = store.write(p, a, 1280, 720)
        assert n == os.path.getsize(p)
        st = store.open(p)
        assert len(st) == len(a) and st.sensor_size == (1280, 720)
        assert np.array_equal(st.read(), a)
        t0, t1 = int(a["t"][1000]), int(a["t"][30000])
        assert np.array_equal(st.window(t0, t1), a[(a["t"] >= t0) & (a["t"] < t1)])
        assert st.directory().shape == (st.blocks, 4)


def test_encode_decode_bytes_and_sdk_events():
    a = sample(9_000, 1)
    assert np.array_equal(store.decode(store.encode(a, 1280, 720).tobytes()), a)
    with tempfile.TemporaryDirectory() as d:
        raw = os.path.join(d, "a.raw")
        s.write(raw, a, format="evt3")
        ev = np.asarray(s.open(raw).read())
        assert np.array_equal(store.decode(store.encode(ev, 1280, 720).tobytes()), ev)


def test_rejects_bad_polarity():
    a = sample(10, 2)
    a["p"][3] = 5
    try:
        store.encode(a, 1280, 720)
    except ValueError:
        return
    raise AssertionError("polarity 5 accepted")


if __name__ == "__main__":
    for f in (test_write_read_window, test_encode_decode_bytes_and_sdk_events, test_rejects_bad_polarity):
        f()
        print("PASS", f.__name__)
