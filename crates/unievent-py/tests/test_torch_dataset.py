"""Dataset windows, accounting, bounded readers and real DataLoader processes."""
import importlib
import json
import multiprocessing
import os
import pickle
import random
from pathlib import Path

import numpy as np
import pytest
import event_vision_sdk as ue

torch = pytest.importorskip("torch", exc_type=ImportError)


def api():
    try:
        module = importlib.import_module("event_vision_sdk.torch")
    except ImportError:
        module = None
    assert module is not None and hasattr(module, "EventDataset"), "TORCH_DATASET_API_REQUIRED"
    return module


def fixed_transform(events):
    return torch.tensor([len(events), int(events.x[0]) if len(events) else -1])


class ReaderAudit(torch.utils.data.Dataset):
    def __init__(self, dataset):
        self.dataset = dataset
    def __len__(self):
        return len(self.dataset)
    def __getitem__(self, index):
        sample = self.dataset[index]
        sample["reader_pid"] = self.dataset._reader_pid
        sample["pid"] = os.getpid()
        return sample


@pytest.fixture
def boundary_file(tmp_path):
    events = ue.Events.from_arrays(np.arange(11), np.arange(11), np.arange(11) % 2,
                                  [0, 0, 9, 10, 10, 19, 20, 29, 30, 30, 50], (32, 32))
    path = tmp_path / "boundary.raw"
    ue.write_raw(str(path), events, format="evt21")
    return path


def ids(samples):
    return [int(x) for sample in samples for x in sample["data"]["x"]]


@pytest.mark.parametrize("kind", ["EventDataset", "IterableEventDataset"])
def test_time_windows_half_open_equal_timestamps_gaps_and_tail(boundary_file, kind):
    dataset = getattr(api(), kind)(boundary_file, window_us=10)
    samples = list(dataset)
    assert [s["event_count"] for s in samples] == [3, 3, 2, 2, 1], "TORCH_TIME_WINDOW_BOUNDARIES"
    assert [s["window_start"] for s in samples] == [0, 10, 20, 30, 50], "TORCH_EMPTY_WINDOWS_SKIPPED"
    assert ids(samples) == list(range(11)), "TORCH_WINDOW_EXACT_COVERAGE"
    assert all(s["window_stop"] - s["window_start"] == 10 for s in samples)
    assert all(s["window_start"] <= int(t) < s["window_stop"] for s in samples for t in s["data"]["t"])


@pytest.mark.parametrize("kind", ["EventDataset", "IterableEventDataset"])
def test_count_windows_keep_tail_and_source_order(boundary_file, kind):
    dataset = getattr(api(), kind)([boundary_file, boundary_file], n_events=4)
    samples = list(dataset)
    assert [s["event_count"] for s in samples] == [4, 4, 3] * 2, "TORCH_COUNT_WINDOW_TAIL"
    assert ids(samples) == list(range(11)) * 2, "TORCH_COUNT_EXACT_COVERAGE"
    assert [s["index"] for s in samples] == list(range(6))


@pytest.mark.parametrize("kwargs", [{}, {"window_us": 10, "n_events": 2}, {"window_us": 0},
                         {"window_us": -1}, {"window_us": True}, {"window_us": 1.5},
                         {"n_events": 0}, {"n_events": False}, {"n_events": "2"},
                         {"n_events": 4, "max_window_events": 3},
                         {"window_us": 2, "read_events": 0}])
def test_window_arguments_rejected(boundary_file, kwargs):
    module = api()
    for kind in (module.EventDataset, module.IterableEventDataset):
        error = None
        try:
            kind(boundary_file, **kwargs)
        except Exception as exc:
            error = exc
        assert isinstance(error, (ValueError, TypeError)), "TORCH_WINDOW_ARGUMENTS_REQUIRED"


def test_random_negative_index_and_pickle_reset(boundary_file):
    dataset = api().EventDataset(boundary_file, n_events=3)
    truth = [s["data"]["x"].clone() for s in dataset]
    for index in [3, 0, -1, 1, 1, 2, -4]:
        try:
            actual = dataset[index]["data"]["x"]
        except Exception:
            actual = None
        assert actual is not None and torch.equal(actual, truth[index]), "TORCH_RANDOM_INDEX_DETERMINISM"
    for index in [len(dataset), -len(dataset) - 1]:
        with pytest.raises(IndexError):
            dataset[index]
    assert dataset._reader_pid == os.getpid()
    try:
        restored = pickle.loads(pickle.dumps(dataset))
    except Exception:
        restored = None
    assert restored is not None and restored._reader_pid is None and restored._stream is None, "TORCH_PICKLE_RESETS_READER"
    assert ids(restored) == list(range(11))


@pytest.mark.parametrize("kind", ["EventDataset", "IterableEventDataset"])
def test_transform_keeps_complete_ledger_json(boundary_file, kind):
    # A byte after the final valid word is visible only when the decoder reaches EOF.
    with boundary_file.open("ab") as file:
        file.write(b"\x01")
    samples = list(getattr(api(), kind)(boundary_file, n_events=4, transform=fixed_transform))
    assert all(isinstance(s["data"], torch.Tensor) and isinstance(s["ledger"], str) for s in samples), "TORCH_LEDGER_DEFAULT_COLLATE"
    for sample in samples:
        decoded = ue.Ledger.from_json(sample["ledger"])
        assert json.loads(decoded.to_json()) == json.loads(sample["ledger"]), "TORCH_LEDGER_METADATA_PRESERVED"
    final = samples[-1]
    ledger = ue.Ledger.from_json(final["ledger"])
    assert any(r.cause == "TruncatedStream" for r in ledger.records), "TORCH_FINAL_EOF_LEDGER_REQUIRED"
    if kind == "EventDataset":
        assert all(s["ledger"] == final["ledger"] for s in samples), "TORCH_MAP_FULL_FILE_LEDGER"
    assert final["ledger_complete"] is True and final["source"] == str(boundary_file)
    assert final["ledger_scope"] == ("file" if kind == "EventDataset" else "cumulative")


@pytest.mark.parametrize("kind", ["EventDataset", "IterableEventDataset"])
@pytest.mark.parametrize("context", ["fork", "spawn"])
def test_dataloader_four_workers_unique_and_default_collatable(boundary_file, kind, context):
    if context not in multiprocessing.get_all_start_methods():
        pytest.skip(f"no {context}")
    dataset = getattr(api(), kind)([boundary_file] * 8, n_events=3, transform=fixed_transform)
    if kind == "EventDataset":
        dataset[0]  # parent has a live cursor; workers must reset rather than inherit its use
    loader = torch.utils.data.DataLoader(dataset, batch_size=8, num_workers=4,
                                        multiprocessing_context=context)
    samples = list(loader)
    indices = [int(x) for batch in samples for x in batch["index"]]
    assert sorted(indices) == list(range(32)), "TORCH_WORKERS_EXACTLY_ONCE"
    assert sum(int(x) for batch in samples for x in batch["event_count"]) == 88
    assert all(isinstance(s["ledger"], str) for batch in samples for s in [{"ledger": x} for x in batch["ledger"]])


@pytest.mark.parametrize("context", ["fork", "spawn"])
def test_workers_replace_parent_cursor_before_forward_indexing(boundary_file, context):
    if context not in multiprocessing.get_all_start_methods():
        pytest.skip(f"no {context}")
    dataset = api().EventDataset(boundary_file, n_events=1, transform=fixed_transform)
    dataset[0]
    loader = torch.utils.data.DataLoader(ReaderAudit(dataset), batch_size=2, num_workers=4,
                                        sampler=list(range(1, len(dataset))), multiprocessing_context=context)
    try:
        batches = list(loader)
    except Exception:
        batches = None
    assert batches is not None and all(torch.equal(b["reader_pid"], b["pid"]) and not bool(torch.any(b["pid"] == os.getpid()))
               for b in batches), "TORCH_WORKERS_REOPEN_PARENT_READER"


def test_iterable_opens_lazily_and_restarts_each_epoch(boundary_file, monkeypatch):
    module = api()
    calls = []
    real_open = ue.open
    def observed(*args, **kwargs):
        calls.append(os.getpid())
        return real_open(*args, **kwargs)
    monkeypatch.setattr(ue, "open", observed)
    dataset = module.IterableEventDataset(boundary_file, n_events=3)
    assert not calls, "TORCH_ITERABLE_MUST_OPEN_IN_WORKER"
    assert ids(dataset) == ids(dataset) == list(range(11))
    assert len(calls) == 2


def test_bounded_index_does_not_materialize_recording(boundary_file, monkeypatch):
    module = api()
    real_open = ue.open
    class StreamingOnly:
        def __init__(self, *args, **kwargs):
            self.reader = real_open(*args, **kwargs)
        def __getattr__(self, name):
            assert name != "read", "TORCH_INDEX_MUST_STREAM"
            return getattr(self.reader, name)
    monkeypatch.setattr(ue, "open", StreamingOnly)
    dataset = module.EventDataset(boundary_file, n_events=3, read_events=2)
    assert dataset._stream is None and dataset._reader_pid is None and dataset._chunk is None and dataset._recording is None, "TORCH_INDEX_RETAINS_NO_READER"
    assert ids(dataset) == list(range(11))


def test_dataset_format_decodes_once_for_any_index_order(tmp_path, monkeypatch):
    module = api()
    path = tmp_path / "events.npy"
    np.save(path, np.array([(i, i, i % 2, 10 * i) for i in range(10)], dtype=[("x", "u2"), ("y", "u2"), ("p", "u1"), ("t", "i8")]))
    calls = []
    real_open = ue.open
    def observed(*args, **kwargs):
        calls.append(args)
        return real_open(*args, **kwargs)
    monkeypatch.setattr(ue, "open", observed)
    dataset = module.EventDataset(path, n_events=2, open_kwargs={"geometry": (16, 16)})
    samples = [dataset[i] for i in reversed(range(len(dataset)))]
    assert [int(x) for s in reversed(samples) for x in s["data"]["x"]] == list(range(10))
    assert len(calls) == 2, "TORCH_DATASET_FORMAT_MUST_DECODE_ONCE_PER_PROCESS"


def test_dataset_format_sources_stay_decoded_under_shuffle(tmp_path, monkeypatch):
    module = api()
    paths = []
    for k in range(4):
        paths.append(tmp_path / f"events{k}.npy")
        np.save(paths[-1], np.array([(i, i, i % 2, 10 * i + k) for i in range(10)], dtype=[("x", "u2"), ("y", "u2"), ("p", "u1"), ("t", "i8")]))
    reads = []
    real_open = ue.open
    class Counted:
        def __init__(self, recording):
            self.recording = recording
        def read(self, *args, **kwargs):
            reads.append(self.recording.path)
            return self.recording.read(*args, **kwargs)
        def __getattr__(self, name):
            return getattr(self.recording, name)
    monkeypatch.setattr(ue, "open", lambda *args, **kwargs: Counted(real_open(*args, **kwargs)))
    dataset = module.EventDataset(paths, n_events=2, open_kwargs={"geometry": (16, 16)})
    order = list(range(len(dataset)))
    random.Random(7).shuffle(order)
    got = {i: [int(t) for t in dataset[i]["data"]["t"]] for i in order}
    assert [t for i in range(len(dataset)) for t in got[i]] == [10 * i + k for k in range(4) for i in range(10)]
    assert len(reads) == len(paths), "TORCH_SHUFFLED_SOURCES_MUST_STAY_DECODED"
    bounded = module.EventDataset(paths, n_events=2, open_kwargs={"geometry": (16, 16)}, cache_events=15)
    for i in order:
        bounded[i]
        assert sum(len(events) for events in bounded._wholes.values()) <= 15, "TORCH_SOURCE_CACHE_BOUNDED"


@pytest.mark.parametrize("kind", ["EventDataset", "IterableEventDataset"])
def test_time_window_memory_cap_raises_instead_of_splitting(boundary_file, kind):
    error = None
    try:
        list(getattr(api(), kind)(boundary_file, window_us=100, max_window_events=4, read_events=2))
    except ValueError as exc:
        error = exc
    assert error is not None and "max_window_events" in str(error), "TORCH_TIME_WINDOW_MEMORY_BOUND"


@pytest.mark.parametrize("kind", ["EventDataset", "IterableEventDataset"])
@pytest.mark.parametrize("read_events", [2, 8])
def test_time_regressions_are_rejected_within_and_across_chunks(tmp_path, kind, read_events):
    from test_hdf5_timestamp_order import recording
    path = tmp_path / "regression.hdf5"
    recording(path, [[0, 15, 10, 20], [30, 40, 50, 60]])
    error = None
    try:
        list(getattr(api(), kind)(path, window_us=10, read_events=read_events))
    except ValueError as exc:
        error = exc
    assert error is not None and "regress" in str(error).lower(), "TORCH_TIME_REGRESSION_REJECTED"


@pytest.mark.parametrize("fmt", ["evt2", "evt21", "evt3", "dat", "mcap", "hdf5"])
def test_all_writer_produced_formats(tmp_path, fmt):
    if fmt == "hdf5":
        from test_hdf5_timestamp_order import recording
        path = tmp_path / "fixture.hdf5"
        recording(path, [[0, 5, 10, 15], [20, 25, 30, 35]])
    else:
        events = ue.Events.from_arrays(range(8), range(8), np.arange(8) % 2, np.arange(8) * 5, (32, 32))
        path = tmp_path / ("fixture." + ("raw" if fmt.startswith("evt") else fmt))
        if fmt.startswith("evt"):
            ue.write_raw(str(path), events, format=fmt)
        elif fmt == "dat":
            ue.write_dat(str(path), events)
        else:
            ue.archive.write(str(path), events, geometry=(32, 32))
    expected = ue.read(str(path))
    for kind in (api().EventDataset, api().IterableEventDataset):
        for plan in [dict(n_events=3), dict(window_us=10)]:
            samples = list(kind(path, read_events=2, **plan))
            for field in ("x", "y", "p", "t"):
                actual = torch.cat([s["data"][field] for s in samples]).numpy()
                np.testing.assert_array_equal(actual, getattr(expected, field))
            final = samples[-1]
            assert final["ledger_complete"], "TORCH_ALL_FORMAT_FINAL_LEDGER"
            if fmt == "hdf5":
                assert all(s["ledger_scope"] == "file" for s in samples), "TORCH_WORKER_LEDGER_SCOPE_HONEST"


def test_aedat4_native_fixture(ref_dir):
    path = ref_dir / "data_extra/aedat4/test-minimal.aedat4"
    assert path.is_file()
    expected = ue.read(str(path))
    for kind in (api().EventDataset, api().IterableEventDataset):
        samples = list(kind(path, n_events=7, read_events=3))
        assert sum(s["event_count"] for s in samples) == len(expected)
        for field in ("x", "y", "p", "t"):
            np.testing.assert_array_equal(torch.cat([s["data"][field] for s in samples]).numpy(), getattr(expected, field))
        assert all(s["ledger_scope"] == "file" and s["ledger_complete"] for s in samples)


@pytest.mark.parametrize("kind", ["EventDataset", "IterableEventDataset"])
def test_empty_recordings_have_no_windows(tmp_path, kind):
    path = tmp_path / "empty.raw"
    ue.write_raw(str(path), ue.Events.from_arrays([], [], [], [], (8, 8)), format="evt21")
    dataset = getattr(api(), kind)(path, n_events=3)
    assert list(dataset) == [], "TORCH_EMPTY_RECORDING_HAS_NO_WINDOW"
    assert 0 in dataset.file_ledgers and isinstance(ue.Ledger.from_json(dataset.file_ledgers[0]), ue.Ledger), "TORCH_EMPTY_FILE_LEDGER_PRESERVED"
