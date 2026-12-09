import multiprocessing

import numpy as np
import pytest
import event_vision_sdk as ue

torch = pytest.importorskip("torch", exc_type=ImportError)
from torch.utils.data import DataLoader

import event_vision_sdk.torch as uet


@pytest.fixture
def recordings(tmp_path):
    rng = np.random.default_rng(7)
    paths = []
    for i, n in enumerate((5_000, 1, 12_345)):
        t = np.sort(rng.integers(0, 400_000, n))
        events = ue.Events.from_arrays(rng.integers(0, 640, n), rng.integers(0, 480, n), rng.integers(0, 2, n), t, (640, 480))
        path = tmp_path / f"r{i}.raw"
        ue.write_raw(str(path), events, format="evt3")
        paths.append(path)
    return paths


def by_index(samples):
    out = {}
    for sample in samples:
        index = int(sample["index"])
        assert index not in out, "WINDOW_SEEN_TWICE"
        out[index] = sample
    return out


def same(a, b):
    assert a["source"] == b["source"] and int(a["window_index"]) == int(b["window_index"])
    assert int(a["event_count"]) == int(b["event_count"])
    for field in ("x", "y", "p", "t"):
        assert torch.equal(a["data"][field], b["data"][field]), field


def contexts():
    return [c for c in ("fork", "spawn") if c in multiprocessing.get_all_start_methods()]


@pytest.mark.parametrize("context", contexts())
@pytest.mark.parametrize("windows", [{"window_us": 10_000}, {"n_events": 997}])
def test_map_dataset_two_persistent_workers_match_single_process(recordings, context, windows):
    dataset = uet.EventDataset(recordings, **windows)
    reference = by_index(DataLoader(dataset, batch_size=None, num_workers=0))
    assert sorted(reference) == list(range(len(dataset)))
    loader = DataLoader(dataset, batch_size=None, shuffle=True, num_workers=2, persistent_workers=True,
                        multiprocessing_context=context)
    for _ in range(2):
        epoch = by_index(loader)
        assert sorted(epoch) == list(range(len(dataset)))
        for index, sample in epoch.items():
            same(sample, reference[index])
    assert sum(int(s["event_count"]) for s in reference.values()) == 5_000 + 1 + 12_345


@pytest.mark.parametrize("context", contexts())
@pytest.mark.parametrize("windows", [{"window_us": 10_000}, {"n_events": 997}])
def test_iterable_dataset_shards_across_two_persistent_workers(recordings, context, windows):
    dataset = uet.IterableEventDataset(recordings, **windows)
    reference = by_index(DataLoader(dataset, batch_size=None, num_workers=0))
    assert sorted(reference) == list(range(len(reference)))
    assert len(reference) == len(uet.EventDataset(recordings, **windows))
    loader = DataLoader(dataset, batch_size=None, num_workers=2, persistent_workers=True,
                        multiprocessing_context=context)
    for _ in range(2):
        epoch = by_index(loader)
        assert sorted(epoch) == sorted(reference)
        for index, sample in epoch.items():
            same(sample, reference[index])


def test_take_is_zero_copy_and_refuses_shared_storage():
    n = 4_096
    events = ue.Events.from_arrays(np.arange(n) % 640, np.arange(n) % 480, np.arange(n) % 2, np.arange(n), (640, 480))
    view = np.asarray(events.x)
    with pytest.raises(BufferError):
        uet.take(events)
    del view
    addresses = {f: np.asarray(getattr(events, f)).__array_interface__["data"][0] for f in ("x", "y", "p", "t")}
    tensors = uet.take(events)
    for field, tensor in tensors.items():
        assert tensor.data_ptr() == addresses[field], field
    tensors["x"][0] = 7
    assert int(tensors["x"][0]) == 7
    assert torch.equal(tensors["t"], torch.arange(n))


def test_take_of_a_decoded_recording_is_zero_copy(recordings):
    events = ue.open(str(recordings[2])).read()
    addresses = {f: np.asarray(getattr(events, f)).__array_interface__["data"][0] for f in ("x", "y", "p", "t")}
    tensors = uet.take(events)
    assert {f: t.data_ptr() for f, t in tensors.items()} == addresses
    assert len(tensors["t"]) == 12_345
