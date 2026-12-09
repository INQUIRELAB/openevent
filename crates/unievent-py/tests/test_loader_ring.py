import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from event_vision_sdk.torch import DataLoader

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="the shared ring needs fork")


class Windows(torch.utils.data.Dataset):
    def __len__(self):
        return 48

    def __getitem__(self, i):
        g = np.random.default_rng(i)
        n = 20_000 + 3_000 * (i % 7)
        t = np.cumsum(g.integers(0, 50, n)).astype(np.int64)
        return {"t": t, "x": g.integers(0, 1280, n).astype(np.uint16), "p": torch.from_numpy(g.integers(0, 2, n).astype(np.int8)), "i": i}


def expected(i):
    return Windows()[i]


def as_np(v):
    return v.numpy() if isinstance(v, torch.Tensor) else v


def check(batch, idx):
    assert [s["i"] for s in batch] == idx
    for s in batch:
        want = expected(s["i"])
        for k in ("t", "x", "p"):
            got, ref = as_np(s[k]), as_np(want[k])
            assert type(s[k]) is type(want[k]) and got.dtype == ref.dtype and got.shape == ref.shape
            assert np.array_equal(got, ref)


def loader(copy, mb=64):
    return DataLoader(Windows(), batch_size=4, num_workers=3, collate_fn=list, copy=copy, shared_memory_mb=mb, multiprocessing_context="fork")


def snapshot(batch):
    return [{k: (as_np(v).copy() if k != "i" else v) for k, v in s.items()} for s in batch]


def ring_span(dl):
    a = np.frombuffer(dl._ring.data, np.uint8)
    return a.ctypes.data, a.ctypes.data + a.nbytes


def test_views_match_copy_path_exactly():
    dl = loader(copy=False)
    views, inside = [], 0
    for batch in dl:
        lo, hi = ring_span(dl)
        inside += all(lo <= as_np(s["t"]).ctypes.data < hi for s in batch)
        views.append(snapshot(batch))
    copies = [snapshot(b) for b in loader(copy=True)]
    assert inside == len(views) == len(copies) == 12
    for v, c in zip(views, copies):
        assert [s["i"] for s in v] == [s["i"] for s in c]
        for sv, sc in zip(v, c):
            for k in ("t", "x", "p"):
                assert sv[k].dtype == sc[k].dtype and np.array_equal(sv[k], sc[k])


@pytest.mark.parametrize("copy", [True, False])
def test_held_batches_stay_valid(copy):
    held = list(loader(copy=copy, mb=2))
    assert len(held) == 12
    for b, batch in enumerate(held):
        check(batch, list(range(4 * b, 4 * b + 4)))


def test_held_views_survive_next_epoch_with_persistent_workers():
    dl = DataLoader(Windows(), batch_size=4, num_workers=2, collate_fn=list, persistent_workers=True, shared_memory_mb=8, multiprocessing_context="fork")
    first = next(iter(dl))
    for _ in range(2):
        for batch in dl:
            pass
    check(first, [0, 1, 2, 3])
