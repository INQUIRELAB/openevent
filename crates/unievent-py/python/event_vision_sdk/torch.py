"""Bounded PyTorch datasets over recordings supported by :mod:`event_vision_sdk`.

Choose exactly one of ``window_us`` or ``n_events``. Time windows are half-open,
aligned to multiples of ``window_us`` in the recording's selected time base;
``window_us`` stays microseconds for a recording opened with
``timestamp_unit="ns"``, whose window bounds are then nanoseconds;
empty windows are skipped and the final partial window is retained. Regressing
timestamps are rejected in time mode. Count mode preserves file order.

``EventDataset`` streams once to build an ordinal index and complete file
ledgers. It retains no events or reader from that pass. Each process opens its
own bounded cursor lazily; backward/random access replays the file because the
SDK has no general seek API. ``IterableEventDataset`` streams each epoch, with
workers selecting disjoint global window indices. Workers decode independently
(including skipped windows), so increasing worker count also increases I/O.

Every sample is a dictionary: ``data`` is the transform result, or a dictionary
of x/y/p/t tensors; ``ledger`` is the SDK's complete JSON serialization, which
keeps incident identities, unknown bounds and other metadata intact. A transform
cannot remove that outer ledger. ``ledger_scope`` is ``file`` for the map dataset
and for streaming formats whose ledger is unavailable until EOF (HDF5/AEDAT4,
which need a bounded preliminary accounting pass). Other streaming samples carry
``cumulative`` read snapshots, including decoder read-ahead; ``ledger_complete``
is true on their last sample after EOF. These are read ledgers, not per-window
loss estimates. Empty recordings produce no samples; single-process iteration
retains their EOF accounting in ``file_ledgers``. Worker-local accounting stays
in the worker; use the map dataset's file ledgers to inspect empty files there.

Raw windows have variable lengths: ``DataLoader(..., collate_fn=collate)`` pads
them to ``(B, L)`` with ``lengths`` and ``mask``; ``collate_fn=collate_packed``
concatenates them with ``offsets``. Fixed-shape transforms work with ordinary batching.
Transforms and subclasses must be pickleable for spawned workers. Memory is
O(``read_events + max_window_events``) event storage, with one window of
look-ahead and temporary storage for stitching. Oversized time windows raise
instead of silently splitting. Decoder-internal buffering is format dependent.
Dataset formats (``Recording.whole_file``) decode a whole file before its first
event, so their memory is the decoded recording. The map dataset slices windows
from decodes it keeps per process, at most ``cache_events`` events of them
(default 50,000,000, about 650 MB at 13 bytes per column event), dropping the
least recently used; one file larger than that is kept alone. Shuffled indices
over several such files then decode each file once while they fit. A stream
holds its decode until EOF.
"""
from __future__ import annotations

import numbers
import operator
import os
from collections import OrderedDict
from typing import NamedTuple

import numpy as np

try:
    import torch as _torch
except ImportError as error:
    raise ImportError("PyTorch support requires pip install 'event-vision-sdk[torch]'") from error

import event_vision_sdk as _ue
from ._native import Events as _Events
from ._native import collate_events as _collate_events
from . import receipt as _receipt

from ._loader import DataLoader, worker_threads as _worker_threads
from ._anytime import AnytimeRawDataset

__all__ = ["AnytimeRawDataset", "DataLoader", "EventDataset", "FileDataset", "IterableEventDataset", "collate", "collate_detection", "collate_packed", "pad_collate", "take"]

_FIELDS = ("x", "y", "p", "t")


def _columns(item):
    if isinstance(item, np.ndarray) and item.dtype.names:
        return {f: item[f] for f in item.dtype.names}
    if isinstance(item, _Events):
        return {f: np.asarray(getattr(item, f)) for f in _FIELDS}
    if isinstance(item, dict) and item and set(_FIELDS) <= set(item):
        return {k: v.detach().cpu().numpy() if isinstance(v, _torch.Tensor) else np.asarray(v) for k, v in item.items()}
    return None


def collate(batch, *, packed=False, pad_value=0):
    """Collate a DataLoader batch whose samples hold variable-length events.

    Event columns (a ``{"x", "y", "p", "t"}`` mapping of tensors or arrays, an :class:`Events`, or a structured
    array), at any depth of a sample dict, become ``{"x", "y", "p", "t"}`` tensors of shape ``(B, L)`` padded with
    ``pad_value``, plus ``lengths`` ``(B,)`` and ``mask`` ``(B, L)``. ``packed=True`` concatenates them to ``(N,)``
    with ``lengths``, ``offsets`` ``(B + 1,)`` and ``batch`` ``(N,)``. Other values use PyTorch's default collate,
    or stay a list when they cannot be stacked (ledgers, sources). Column dtypes are kept.
    """
    if not batch:
        raise ValueError("collate: empty batch")
    first = batch[0]
    if _receipt.is_receipt(first):
        return list(batch)
    if _columns(first) is not None:
        out = _collate_events([_columns(b) for b in batch], packed=packed, pad_value=pad_value)
        out = {k: _torch.from_numpy(v) for k, v in out.items()}
        if isinstance(first, _Events):
            out["geometry"] = [tuple(b.geometry) for b in batch]
            out["ledger"] = [b.ledger for b in batch]
        return out
    if isinstance(first, dict):
        return {k: collate([b[k] for b in batch], packed=packed, pad_value=pad_value) for k in first}
    try:
        return _torch.utils.data.default_collate(batch)
    except (TypeError, RuntimeError):
        return list(batch)


def collate_packed(batch):
    """:func:`collate` with ``packed=True``, for ``DataLoader(collate_fn=collate_packed)``."""
    return collate(batch, packed=True)


def collate_detection(batch):
    images = [b[0] for b in batch]
    if all(i.shape == images[0].shape for i in images):
        images = _torch.stack(images)
    counts = [len(b[1]["boxes"]) for b in batch]
    keys = list(batch[0][1])
    joined = {k: _torch.cat([b[1][k] for b in batch]) for k in keys}
    parts = {k: joined[k].split(counts) for k in keys}
    return images, [{k: parts[k][i] for k in keys} for i in range(len(batch))]


def take(events):
    """Writable tensors ``{"x", "y", "p", "t"}`` over the storage of ``events``, no copy (see ``Events.take``)."""
    return {name: _torch.from_numpy(column) for name, column in events.take().items()}


def _tensors(events):
    if events.layout == "soa":
        try:
            return take(events)
        except BufferError:
            pass
    return {field: _torch.from_dlpack(getattr(events, field)) for field in ("x", "y", "p", "t")}


class _Window(NamedTuple):
    source: int
    number: int
    offset: int
    count: int
    start: int
    stop: int
    unit: str = "us"


def _positive(name, value):
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _join(parts, geometry):
    if len(parts) == 1:
        return parts[0]
    return _ue.Events.from_records(np.concatenate([part.records for part in parts]), geometry, parts[0].time_unit)


class _Options:
    def _configure(self, files, window_us, n_events, transform, read_events, max_window_events, open_kwargs, receipt=None):
        self.receipt = None if receipt is None or receipt is False else _receipt._mode(receipt)
        self._receipt_heads = {}
        if (window_us is None) == (n_events is None):
            raise ValueError("choose exactly one of window_us or n_events")
        self.window_us = None if window_us is None else _positive("window_us", window_us)
        self.n_events = None if n_events is None else _positive("n_events", n_events)
        self.read_events = _positive("read_events", read_events)
        self.max_window_events = _positive("max_window_events", max_window_events)
        if self.n_events is not None and self.n_events > self.max_window_events:
            raise ValueError("n_events exceeds max_window_events")
        if transform is not None and not callable(transform):
            raise TypeError("transform must be callable")
        if isinstance(files, (str, bytes, os.PathLike)):
            files = [files]
        self.files = tuple(os.fsdecode(os.fspath(path)) for path in files)
        self.transform = transform
        self.open_kwargs = dict(open_kwargs or {})
        self.file_ledgers = {}

    def _open_stream(self, recording):
        return recording.stream(n_events=self.read_events, layout="soa", coalesce=True,
                                max_pending_events=max(self.read_events, self.max_window_events))

    def _windows(self, source, stream, materialize):
        """Partition bounded count chunks; never ask the native time slicer to sort."""
        offset = number = count = 0
        start = stop = previous = None
        parts = []
        unit = stream.time_unit
        span = None if self.window_us is None else self.window_us * (1000 if unit == "ns" else 1)
        for chunk in stream:
            if not len(chunk):
                continue
            times = np.asarray(chunk.t)
            if self.window_us is not None:
                regressed = (previous is not None and int(times[0]) < previous) or bool(np.any(times[1:] < times[:-1]))
                if regressed:
                    raise ValueError(f"timestamp regression in {self.files[source]!r}; time windows require nondecreasing timestamps")
                previous = int(times[-1])
            position = 0
            while position < len(chunk):
                if start is None:
                    start = offset if self.n_events is not None else (int(times[position]) // span) * span
                    stop = start + (self.n_events if self.n_events is not None else span)
                if self.n_events is not None:
                    end = min(len(chunk), position + self.n_events - count)
                else:
                    # Search only after validating the entire input chunk's ordering.
                    end = int(np.searchsorted(times, stop, side="left"))
                take = end - position
                if count + take > self.max_window_events:
                    raise ValueError(f"time window in {self.files[source]!r} exceeds max_window_events={self.max_window_events}")
                if take:
                    if materialize:
                        parts.append(chunk[position:end])
                    count += take
                    position = end
                complete = count == self.n_events if self.n_events is not None else position < len(chunk)
                if complete:
                    window = _Window(source, number, offset, count, start, stop, unit)
                    yield window, _join(parts, stream.geometry) if materialize else None
                    offset += count
                    number += 1
                    count = 0
                    parts = []
                    start = stop = None
        if count:
            window = _Window(source, number, offset, count, start,
                             offset + count if self.n_events is not None else stop, unit)
            yield window, _join(parts, stream.geometry) if materialize else None

    def _sample(self, events, window, index, ledger, scope, complete):
        count = len(events) if window.count is None else window.count
        if self.transform is not None:
            data = self.transform(events)
        elif self.receipt is None:
            data = _tensors(events)
        else:
            data = {field: _torch.from_dlpack(getattr(events, field)) for field in ("x", "y", "p", "t")}
        sample = {"data": data, "ledger": ledger, "source": self.files[window.source],
                  "index": index, "window_index": window.number,
                  "window_start": window.start, "window_stop": window.stop,
                  "window_unit": "events" if self.n_events is not None else window.unit,
                  "event_count": count, "ledger_scope": scope, "ledger_complete": complete}
        if self.receipt is not None:
            sample["receipt"] = self._window_receipt(events, data, window, ledger)
        return sample

    def _head(self, source):
        head = self._receipt_heads.get(source)
        if head is None:
            recording = _ue.open(self.files[source], **self.open_kwargs)
            head = self._receipt_heads[source] = (_receipt._source(recording, self.receipt), recording.geometry)
        return head

    def _window_receipt(self, events, data, window, ledger):
        head, geometry = self._head(window.source)
        if self.transform is None:
            tensor, layout = data, "events"
        elif isinstance(data, (np.ndarray, _torch.Tensor)):
            tensor, layout = data, "dense"
        else:
            tensor, layout = events, "events"
        edges = None if self.n_events is not None else (window.start, window.stop)
        return _receipt._for_dataset_sample(mode=self.receipt, function=type(self).__name__, tensor=tensor,
                                            layout=layout, head=head, geometry=geometry, offset=window.offset,
                                            count=window.count, edges=edges, unit=window.unit, ledger_json=ledger,
                                            events=events, transform=self.transform)


class EventDataset(_Options, _torch.utils.data.Dataset):
    """Map-style windows with a compact streaming index and process-local reader.

    Constructor arguments after ``files`` are keyword-only. ``open_kwargs`` are
    forwarded to :func:`event_vision_sdk.open`, e.g. ``{"time_base": "absolute"}``.
    ``cache_events`` bounds the whole-file decodes kept per process.
    The index assumes files remain unchanged throughout the dataset's lifetime.
    """

    def __init__(self, files, *, window_us=None, n_events=None, transform=None,
                 read_events=65_536, max_window_events=8_000_000, open_kwargs=None, cache_events=50_000_000,
                 receipt=None):
        self._configure(files, window_us, n_events, transform, read_events, max_window_events, open_kwargs, receipt)
        self.cache_events = _positive("cache_events", cache_events)
        self._index = []
        self._whole_sources = set()
        self._random_sources = set()
        self._reset_reader()
        for source, path in enumerate(self.files):
            recording = _ue.open(path, **self.open_kwargs)
            windows = self._block_windows(source, recording)
            if windows is not None:
                self._random_sources.add(source)
                self._index.extend(windows)
                self.file_ledgers[source] = None
                continue
            if recording.whole_file:
                self._whole_sources.add(source)
            with self._open_stream(recording) as stream:
                for window, _ in self._windows(source, stream, False):
                    self._index.append(window)
                self.file_ledgers[source] = stream.ledger().to_json()

    def _block_windows(self, source, recording):
        if self.window_us is None or not recording.whole_file:
            return None
        try:
            reader = _ue.EventWindows(recording)
        except (ValueError, OSError):
            return None
        idx = np.asarray(reader.index, dtype=np.int64).reshape(-1, 4)
        if not len(idx):
            return []
        if not (idx[:, 3].all() and (idx[1:, 1] >= idx[:-1, 2]).all()):
            return None
        self._readers[source] = reader
        self._reader_pid = os.getpid()
        span = self.window_us
        starts = np.arange(int(idx[0, 0]) // span, int(idx[:, 2].max()) // span + 1, dtype=np.int64) * span
        keep = np.searchsorted(idx[:, 1], starts + span, "left") > np.searchsorted(idx[:, 2], starts, "left")
        return [_Window(source, number, None, None, start, start + span)
                for number, start in enumerate(starts[keep].tolist())]

    def _reset_reader(self):
        self._readers = {}
        self._reader_pid = None
        self._recording = self._stream = self._chunk = None
        self._cursor_source = None
        self._cursor_offset = self._chunk_position = 0
        self._wholes = OrderedDict()

    def _drop_cursor(self):
        if self._reader_pid == os.getpid() and self._stream is not None:
            self._stream.close()
        self._recording = self._stream = self._chunk = None
        self._cursor_source = None
        self._cursor_offset = self._chunk_position = 0

    def _decoded(self, source):
        whole = self._wholes.pop(source, None)
        if whole is None:
            whole = _ue.open(self.files[source], **self.open_kwargs).read(layout="soa")
            self._reader_pid = os.getpid()
            held = len(whole)
            while self._wholes and held + sum(len(events) for events in self._wholes.values()) > self.cache_events:
                self._wholes.popitem(last=False)
        self._wholes[source] = whole
        return whole

    def __getstate__(self):
        state = self.__dict__.copy()
        for name in ("_reader_pid", "_recording", "_stream", "_chunk", "_wholes", "_cursor_source"):
            state[name] = None
        state["_readers"] = {}
        state["_cursor_offset"] = state["_chunk_position"] = 0
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._reset_reader()

    def __len__(self):
        return len(self._index)

    def _events_at(self, window):
        if self._reader_pid != os.getpid():
            self._reset_reader()
            _worker_threads()
        if window.source in self._random_sources:
            reader = self._readers.get(window.source)
            if reader is None:
                reader = self._readers[window.source] = _ue.EventWindows(_ue.open(self.files[window.source], **self.open_kwargs))
                self._reader_pid = os.getpid()
            return reader.get(window.start, window.stop)
        if window.source in self._whole_sources:
            # The reader decodes the whole file anyway: keep that decode and slice it,
            # instead of replaying the file for every earlier index or other source.
            events = self._decoded(window.source)[window.offset:window.offset + window.count]
            if len(events) != window.count:
                raise RuntimeError("recording changed after the dataset index was built")
            return events
        if self._cursor_source != window.source or self._stream is None or window.offset < self._cursor_offset:
            self._drop_cursor()
            self._recording = _ue.open(self.files[window.source], **self.open_kwargs)
            self._reader_pid = os.getpid()
            self._cursor_source = window.source
            self._stream = self._open_stream(self._recording)
        parts = []
        remaining = window.count
        while remaining:
            if self._chunk is None or self._chunk_position == len(self._chunk):
                try:
                    self._chunk = next(self._stream)
                except StopIteration as error:
                    raise RuntimeError("recording changed after the dataset index was built") from error
                self._chunk_position = 0
            available = len(self._chunk) - self._chunk_position
            skip = min(available, max(0, window.offset - self._cursor_offset))
            self._chunk_position += skip
            self._cursor_offset += skip
            available -= skip
            if self._cursor_offset < window.offset:
                continue
            take = min(available, remaining)
            if take:
                parts.append(self._chunk[self._chunk_position:self._chunk_position + take])
                self._chunk_position += take
                self._cursor_offset += take
                remaining -= take
        return _join(parts, self._stream.geometry)

    def __getitem__(self, index):
        index = operator.index(index)
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError("dataset index out of range")
        window = self._index[index]
        return self._sample(self._events_at(window), window, index,
                            self.file_ledgers[window.source], "file", True)

    def close(self):
        """Release this process's cursor and decodes; later indexing lazily reopens them."""
        self._drop_cursor()
        self._reset_reader()


class IterableEventDataset(_Options, _torch.utils.data.IterableDataset):
    """Streaming windows; each worker independently opens, scans and shards files.

    The same arguments as :class:`EventDataset` apply. No reader is opened at
    construction or transferred to workers. Each new iteration starts an epoch.
    """

    def __init__(self, files, *, window_us=None, n_events=None, transform=None,
                 read_events=65_536, max_window_events=8_000_000, open_kwargs=None, receipt=None):
        self._configure(files, window_us, n_events, transform, read_events, max_window_events, open_kwargs, receipt)

    def __iter__(self):
        worker = _torch.utils.data.get_worker_info()
        worker_id, workers = (0, 1) if worker is None else (worker.id, worker.num_workers)
        index = 0
        for source, path in enumerate(self.files):
            recording = _ue.open(path, **self.open_kwargs)
            file_ledger = None
            if recording.format.upper() in ("HDF5", "AEDAT4"):
                # These workers expose accounting only at EOF. Obtain an honest
                # file-scope snapshot with a bounded scan, never a whole read.
                with self._open_stream(recording) as accounting:
                    for _ in accounting:
                        pass
                    file_ledger = accounting.ledger().to_json()
                self.file_ledgers[source] = file_ledger
            with self._open_stream(recording) as stream:
                windows = self._windows(source, stream, True)
                current = next(windows, None)
                if current is None:
                    self.file_ledgers[source] = stream.ledger().to_json()
                    continue
                while current is not None:
                    following = next(windows, None)
                    complete = file_ledger is not None or following is None
                    ledger = file_ledger if file_ledger is not None else stream.ledger().to_json()
                    if following is None:
                        self.file_ledgers[source] = ledger
                    if index % workers == worker_id:
                        window, events = current
                        yield self._sample(events, window, index, ledger,
                                           "file" if file_ledger is not None else "cumulative", complete)
                    current = following
                    index += 1


class FileDataset(_torch.utils.data.Dataset):
    """One sample per file, as in classification sets that store one recording per sample.

    With ``representation`` (a :func:`event_vision_sdk.represent` kind, with its keyword parameters in ``params``), ``data``
    is that tensor, built while the file decodes (:meth:`Recording.represent`); ``fused=False`` reads the file and
    then builds it, the same tensor. Without it, ``data`` is a dictionary of x/y/p/t tensors over the read's own
    columns; ``arena=True`` decodes into one reusable buffer per process (:class:`event_vision_sdk.Arena`) and copies the
    columns out of it, which measured slower in a DataLoader than the columns themselves. RAW, DAT, AEDAT4 and HDF5.
    ``ledger`` is the file's ledger as JSON; ``label`` is ``labels[index]`` when labels are given. ``labels="folder"``
    takes each file's parent folder name as its class and sets ``label`` to its index in ``classes`` (the sorted names).
    Fused decoding reads RAW, DAT, AEDAT4 and HDF5 only; pass ``fused=False`` for NumPy and other formats.
    """

    def __init__(self, files, *, representation=None, params=None, labels=None, fused=True, arena=False, open_kwargs=None,
                 receipt=None, transform=None):
        if representation is not None and transform is not None:
            raise ValueError("FileDataset takes representation= or transform=, not both")
        if transform is not None and receipt not in (None, False):
            raise ValueError("receipt= records a representation, which a transform= callable is not; pass representation= for receipts")
        self.receipt = None if receipt is None or receipt is False else _receipt._mode(receipt)
        self.transform = transform
        if isinstance(files, (str, bytes, os.PathLike)):
            files = [files]
        self.files = tuple(os.fsdecode(os.fspath(path)) for path in files)
        self.classes = None
        if isinstance(labels, str):
            if labels != "folder":
                raise ValueError(f"labels must be a list with one label per file or 'folder', not {labels!r}")
            names = [os.path.basename(os.path.dirname(path)) for path in self.files]
            self.classes = tuple(sorted(set(names)))
            labels = [self.classes.index(name) for name in names]
        if labels is not None and len(labels) != len(self.files):
            raise ValueError("labels must hold one label per file")
        self.labels = None if labels is None else list(labels)
        self.representation = representation
        self.params = dict(params or {})
        self.fused = bool(fused)
        self.arena = bool(arena)
        self.open_kwargs = dict(open_kwargs or {})
        self._arena = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_arena"] = None
        return state

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        index = operator.index(index)
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError("dataset index out of range")
        recording = _ue.open(self.files[index], **self.open_kwargs)
        receipt = None
        if self.transform is not None:
            data = self.transform(recording.read())
        elif self.representation is not None:
            if self.fused:
                try:
                    array = recording.represent(self.representation, receipt=self.receipt, **self.params)
                except ValueError as e:
                    if "use read() for" not in str(e):
                        raise
                    raise ValueError(f"{e}; pass fused=False to FileDataset for {self.files[index]}") from e
            else:
                array = _ue.represent(recording.read(layout="soa"), self.representation, receipt=self.receipt,
                                      source=recording if self.receipt is not None else None, **self.params)
            if self.receipt is not None:
                array, receipt = array
            data = _torch.from_numpy(array)
        elif self.arena:
            if self._arena is None:
                self._arena = _ue.Arena()
            events = self._arena.read(recording)
            data = {field: _torch.from_numpy(np.ascontiguousarray(events[field], dtype=np.uint8 if field == "p" else None)) for field in ("x", "y", "p", "t")}
        else:
            data = _tensors(recording.read(layout="soa"))
        sample = {"data": data, "ledger": recording.ledger().to_json(), "source": self.files[index], "index": index}
        if self.receipt is not None:
            if receipt is None:
                receipt = _receipt._for_dataset_sample(
                    mode=self.receipt, function="FileDataset", tensor=data, layout="events",
                    head=_receipt._source(recording, self.receipt), geometry=recording.geometry, offset=None,
                    count=len(data["t"]), edges=None, unit=recording.time_unit, ledger_json=sample["ledger"],
                    events=data)
            sample["receipt"] = receipt
        if self.labels is not None:
            sample["label"] = self.labels[index]
        return sample


def _pad_stack(items, batch_first, pad_value):
    tensors = [item if isinstance(item, _torch.Tensor) else _torch.as_tensor(np.asarray(item)) for item in items]
    lengths = _torch.tensor([t.shape[0] for t in tensors], dtype=_torch.int64)
    return _torch.nn.utils.rnn.pad_sequence(tensors, batch_first=batch_first, padding_value=pad_value), lengths


def pad_collate(batch, *, batch_first=True, pad_value=0):
    if not batch:
        raise ValueError("pad_collate: empty batch")
    first = batch[0]
    if isinstance(first, dict):
        out = collate([{k: v for k, v in b.items() if k != "data"} for b in batch])
        out["data"], out["lengths"] = _pad_stack([b["data"] for b in batch], batch_first, pad_value)
        return out
    if isinstance(first, (tuple, list)):
        data, lengths = _pad_stack([b[0] for b in batch], batch_first, pad_value)
        rest = [_torch.utils.data.default_collate([b[i] for b in batch]) for i in range(1, len(first))]
        return (data, *rest, lengths)
    return _pad_stack(batch, batch_first, pad_value)
