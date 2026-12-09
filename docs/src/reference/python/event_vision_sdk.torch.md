# `event_vision_sdk.torch`

Bounded PyTorch datasets over recordings supported by :mod:`event-vision-sdk`.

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

PyTorch datasets over your own recordings, for when the ready-made `event_vision_sdk.datasets` do not fit. They cut files into
windows and hand each window to a `transform` you choose. The [PyTorch guide](../../guides/python-torch.md) has worked
examples.

## Which dataset

| Class | One sample is | Use it when |
|---|---|---|
| `EventDataset(files, *, window_us=None, n_events=None, ...)` | one window of a file | you want random access (`dataset[i]`) and shuffling |
| `IterableEventDataset(files, *, window_us=None, n_events=None, ...)` | one window, read in order | files are too large to index first; DataLoader workers split the windows between them |
| `FileDataset(files, *, representation=None, params=None, labels=None, ...)` | one whole file | each file is one labelled sample, as in classification sets |

## Window parameters (`EventDataset`, `IterableEventDataset`)

| Parameter | Default | What it does |
|---|---|---|
| `files` | required | one path or a list of paths (RAW, DAT, AEDAT4, HDF5, ...) |
| `window_us` | `None` | window length in microseconds. Give exactly one of `window_us` and `n_events` |
| `n_events` | `None` | window length in events |
| `transform` | `None` | function applied to each window's events, for example `openevent.repr.voxel_grid(bins=5)` or a `openevent.transforms.Compose`. Without one, `data` holds `x`, `y`, `p`, `t` tensors |
| `read_events` | `65536` | events decoded per read; a tuning knob, not a result |
| `max_window_events` | `8000000` | a window with more events raises an error instead of filling memory |
| `open_kwargs` | `None` | passed to `event_vision_sdk.open`, for example `{"time_base": "absolute"}` |
| `cache_events` | `50000000` | `EventDataset` only: events of whole-file decodes kept per process |

Each sample is a dictionary: `data`, the window's `ledger`, `source` (the file), `index`, `window_index`,
`window_start`, `window_stop`, `window_unit`, `event_count`, `ledger_scope` and `ledger_complete`.

## `FileDataset` parameters

`representation` is a `event_vision_sdk.represent` kind (`"count_image"`, `"voxel_grid"`, ...) built while the file decodes,
with its options in `params`. `labels` gives one label per file and adds a `label` key. `fused=False` decodes first and
builds the tensor after, with the same result. `arena=True` reuses one decode buffer per process. `transform` replaces
`representation`; give one or the other.

## Batching

Windows hold different numbers of events, so PyTorch's default batching fails on raw columns. Pass one of these as
`DataLoader(collate_fn=...)`:

- `collate`: pads `x`, `y`, `p`, `t` to the longest window, shape `(B, L)`, and adds `lengths` and `mask`.
  `pad_value` sets the padding.
- `collate_packed`: joins them end to end, shape `(N,)`, with `lengths`, `offsets` and `batch` (the window of each event).
- `collate_detection`: for `(image, target)` detection samples; stacks the images and keeps one target dictionary
  per image. `openevent.models.fit` and `openevent.metrics.detection_map` use it for you.
- `pad_collate`: pads a batch of variable-length tensors.

`take(events)` returns writable `x`, `y`, `p`, `t` tensors over the events' own memory, without a copy.

## Signatures

Generated by `docs/tools/api_ref.py` from the installed package: signatures from the `.pyi` stubs where they exist, otherwise from `inspect.signature`, and the text each object carries. A name with no text lists its signature only. The text above this section is hand-written in `docs/api_intro/event_vision_sdk.torch.md` and kept when the page is regenerated.

## `EventDataset`

<!-- no-run: signature listing, not code -->
```python
class event_vision_sdk.torch.EventDataset(files: _Files, *, window_us: Optional[int]=None, n_events: Optional[int]=None, transform: Optional[_Transform]=None, read_events: int=65536, max_window_events: int=8000000, open_kwargs: Optional[Mapping[str, Any]]=None, cache_events: int=50000000) -> None
```

Map-style windows with a compact streaming index and process-local reader.

Constructor arguments after ``files`` are keyword-only. ``open_kwargs`` are
forwarded to :func:`event_vision_sdk.open`, e.g. ``{"time_base": "absolute"}``.
``cache_events`` bounds the whole-file decodes kept per process.
The index assumes files remain unchanged throughout the dataset's lifetime.

Members:

- `EventDataset.close() -> None`

  Release this process's cursor and decodes; later indexing lazily reopens them.


## `FileDataset`

<!-- no-run: signature listing, not code -->
```python
class event_vision_sdk.torch.FileDataset(files: _Files, *, representation: Optional[str]=None, params: Optional[Mapping[str, Any]]=None, labels: Optional[Iterable[Any]]=None, fused: bool=True, arena: bool=False, open_kwargs: Optional[Mapping[str, Any]]=None, transform: Optional[_Transform]=None) -> None
```

One sample per file, as in classification sets that store one recording per sample.

With ``representation`` (a :func:`event_vision_sdk.represent` kind, with its keyword parameters in ``params``), ``data``
is that tensor, built while the file decodes (:meth:`Recording.represent`); ``fused=False`` reads the file and
then builds it, the same tensor. Without it, ``data`` is a dictionary of x/y/p/t tensors over the read's own
columns; ``arena=True`` decodes into one reusable buffer per process (:class:`event_vision_sdk.Arena`) and copies the
columns out of it, which measured slower in a DataLoader than the columns themselves. RAW, DAT, AEDAT4 and HDF5.
``ledger`` is the file's ledger as JSON; ``label`` is ``labels[index]`` when labels are given.

## `IterableEventDataset`

<!-- no-run: signature listing, not code -->
```python
class event_vision_sdk.torch.IterableEventDataset(files: _Files, *, window_us: Optional[int]=None, n_events: Optional[int]=None, transform: Optional[_Transform]=None, read_events: int=65536, max_window_events: int=8000000, open_kwargs: Optional[Mapping[str, Any]]=None) -> None
```

Streaming windows; each worker independently opens, scans and shards files.

The same arguments as :class:`EventDataset` apply. No reader is opened at
construction or transferred to workers. Each new iteration starts an epoch.

## `collate`

<!-- no-run: signature listing, not code -->
```python
event_vision_sdk.torch.collate(batch: Sequence[Any], *, packed: bool=False, pad_value: int=0) -> Any
```

Collate a DataLoader batch whose samples hold variable-length events.

Event columns (a ``{"x", "y", "p", "t"}`` mapping of tensors or arrays, an :class:`Events`, or a structured
array), at any depth of a sample dict, become ``{"x", "y", "p", "t"}`` tensors of shape ``(B, L)`` padded with
``pad_value``, plus ``lengths`` ``(B,)`` and ``mask`` ``(B, L)``. ``packed=True`` concatenates them to ``(N,)``
with ``lengths``, ``offsets`` ``(B + 1,)`` and ``batch`` ``(N,)``. Other values use PyTorch's default collate,
or stay a list when they cannot be stacked (ledgers, sources). Column dtypes are kept.

## `collate_detection`

<!-- no-run: signature listing, not code -->
```python
event_vision_sdk.torch.collate_detection(batch: Sequence[tuple[Any, dict[str, Any]]]) -> tuple[list[Any], list[dict[str, Any]]]
```

## `collate_packed`

<!-- no-run: signature listing, not code -->
```python
event_vision_sdk.torch.collate_packed(batch: Sequence[Any]) -> Any
```

:func:`collate` with ``packed=True``, for ``DataLoader(collate_fn=collate_packed)``.

## `pad_collate`

<!-- no-run: signature listing, not code -->
```python
event_vision_sdk.torch.pad_collate(batch: Sequence[Any], *, batch_first: bool=True, pad_value: float=0) -> Any
```

## `take`

<!-- no-run: signature listing, not code -->
```python
event_vision_sdk.torch.take(events: Events) -> dict[str, Any]
```

Writable tensors ``{"x", "y", "p", "t"}`` over the storage of ``events``, no copy (see ``Events.take``).
