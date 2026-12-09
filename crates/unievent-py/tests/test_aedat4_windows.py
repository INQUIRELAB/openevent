import numpy as np
import pytest

import event_vision_sdk as ue


@pytest.fixture()
def aedat4(ref_dir, tmp_path, monkeypatch):
    p = ref_dir / "data_extra/aedat4/sample_data.aedat4"
    if not p.exists():
        pytest.skip("Reference fixture absent")
    monkeypatch.setenv("EVENT_VISION_SDK_INDEX_DIR", str(tmp_path / "idx"))
    return str(p)


@pytest.mark.parametrize("threads", ["1", "4"])
def test_aedat4_windows_match_the_sequential_read(aedat4, monkeypatch, threads):
    monkeypatch.setenv("EVENT_VISION_SDK_THREADS", threads)
    e = ue.open(aedat4, time_base="absolute").read()
    x, y, p, t = (np.asarray(a) for a in (e.x, e.y, e.p, e.t))
    w = ue._native.EventWindows(ue.open(aedat4, time_base="absolute"))
    assert w.records == len(t) and not w.index_cached
    assert w.t_first == t.min() and w.t_last == t.max()
    rng = np.random.default_rng(0)
    span = int(t.max() - t.min())
    bounds = [(int(t.min()), int(t.max()) + 1), (int(t.min()) - 10, int(t.min()) + 5), (int(t.max()) + 1, int(t.max()) + 50)]
    bounds += [(a, a + int(d)) for a, d in zip(rng.integers(t.min(), t.max(), 40).tolist(), rng.integers(1, max(2, span // 3), 40))]
    for a, b in bounds:
        m = (t >= a) & (t < b)
        for got, want in zip(w.arrays(a, b), (x, y, p, t)):
            assert np.array_equal(got, want[m])


def test_aedat4_index_is_cached(aedat4):
    first = ue._native.EventWindows(ue.open(aedat4, time_base="absolute"))
    second = ue._native.EventWindows(ue.open(aedat4, time_base="absolute"))
    assert not first.index_cached and second.index_cached
    assert np.array_equal(np.asarray(first.index), np.asarray(second.index))
    a, b = first.t_first, first.t_first + (first.t_last - first.t_first) // 2
    for u, v in zip(first.arrays(a, b), second.arrays(a, b)):
        assert np.array_equal(u, v)
