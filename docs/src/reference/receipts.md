# Tensor receipts

A receipt says how one model-input tensor was made: from which file, read how,
which events, which representation, and what the tensor's bytes hash to. Any
reader can check a tensor against its receipt with NumPy and SHA-256 alone; the
SDK can also re-read the file and recompute the tensor.

| Output | How to ask | Returns |
|---|---|---|
| `event_vision_sdk.represent(events, kind, ...)` | `receipt=True` or `"full"`; `source=` the `Recording` or path; `offset=` or `stream=` | `(tensor, receipt)`, or `(tensor, report, receipt)` with `report=True` |
| `Recording.represent(kind, ...)` | `receipt=True` or `"full"` | the same |
| `event_vision_sdk.repr.StackedHistogram(...)` | `receipt=`, `source=`, `offset=` on the constructor | `push` and `finish` return `(tensor, receipt)` |
| `event_vision_sdk.torch.EventDataset`, `IterableEventDataset`, `FileDataset` | `receipt=True` or `"full"` | each sample holds `"receipt"` |
| `event_vision_sdk.torch.collate`, `collate_packed` | (carried) | the batch holds `"receipt"`: a list, one per sample |

`receipt=True` (also spelled `"fast"`) hashes the tensor only. `"full"` also
hashes the source file and the input events.

```python
import event_vision_sdk as evs
rec = evs.open("80_balls.raw")
image, receipt = rec.represent("count_image", receipt=True)
assert evs.receipt.verify(image, receipt)["ok"]
assert evs.receipt.reproduce(receipt)["ok"]
```

## The `receipt=` keyword

- `receipt=None` or `False` (the default): nothing changes; the call returns
  what it returned before.
- `receipt=True` or `"fast"`: the tensor is hashed.
- `receipt="full"`: the source file and the input events are hashed too.
- Any other value raises `ValueError`.

On `event_vision_sdk.represent`, `source=` names the `Recording` (or path) the events
came from. The events are then taken to be its whole read, unless `offset=`
gives the event index of their first event, or `stream=` gives the
`EventStream` that just yielded them (its window edges become `window`).
`source=`, `offset=` or `stream=` without `receipt=` raise `TypeError`.

## `verify(tensor, receipt)`

`event_vision_sdk.receipt.verify` imports only NumPy, `hashlib` and `json`; the file
`event_vision_sdk/receipt.py` runs on its own when copied. It checks `schema`,
`version`, `tensor.layout`, `tensor.shape` (or `tensor.count` for events),
`tensor.dtype` (or `tensor.dtypes`) and `tensor.sha256`, and returns
`{"ok", "checks", "failed", "expected", "got"}`. A tensor it cannot read gives
`ok: false`, `failed: ["readable"]` and the `error`.

A list of receipts checks a batch: row `i` of a stacked `(B, ...)` tensor, or
row `i` of collated event columns cut by `lengths` (padded) or `offsets`
(packed). The result is then `{"ok", "failed", "rows"}`: `failed` lists the bad
row indices and `rows` holds one single-tensor result per sample.

## `reproduce(receipt, *, path=None)`

`event_vision_sdk.receipt.reproduce` reopens the source with `reader.open`, selects the
events by `selection`, reruns `representation.function` with
`representation.params`, and compares the result with `tensor` and the `used`,
`outside_window` and `out_of_geometry` counts. It also checks `source.size`, and
`source.sha256` when the receipt holds one. `path=` reads a moved copy; the size
and hash must still match. It returns `{"ok", "checks", "failed", "tensor",
"verify"}`: `tensor` is the recomputed tensor and `verify` the `verify` result
against it. A receipt with `selection.by == "none"` (events from memory) or a
`transform` returns `ok: false` with the cause in `reason`. A value that is not
a receipt raises `ValueError`.

`dumps(receipt)` and `loads(text)` write and read the JSON form;
`tensor_digest`, `events_digest` and `file_sha256` compute the hashes below.

## Hash rules

A reader in another language computes the hashes this way.

- **Dense tensor** (`layout: "dense"`): SHA-256 of the C-order bytes of the
  array, little-endian. `dtype` is the NumPy type string (`"<f4"` float32,
  `"|u1"` uint8). A torch tensor is hashed as its CPU NumPy view.
- **Sparse tensor** (`layout: "sparse"`): the dense form of a `SparseTensor`,
  hashed as above.
- **Events** (`layout: "events"`): SHA-256 over the bytes of `x` (uint16 LE),
  `y` (uint16 LE), `p` (uint8), `t` (int64 LE), in that order, one column after
  the other. Columns of other integer types are converted first; a value that
  does not fit is an error.
- **Source file**: SHA-256 of every byte of the file.
- **Ledger**: SHA-256 of the UTF-8 bytes of `Ledger.to_json()`.

## Fields

Every key up to `tensor` is always present. `geometry_given` appears on
`represent` receipts, `windows` on `StackedHistogram` receipts and `transform`
on dataset receipts. A value the SDK did not compute is `null`, or the string
`"not computed"` for a hash.

| Field | Type | Meaning |
|---|---|---|
| `schema` | string | `"event_vision_sdk.receipt"` |
| `version` | int | `1` |
| `sdk.name`, `sdk.version` | string | `"event-vision-sdk"` and `event_vision_sdk.__version__` |
| `source` | object or null | `null` when the events came from memory |
| `source.path` | string | absolute path the SDK opened |
| `source.name` | string | file name |
| `source.size` | int | bytes, as opened |
| `source.sha256` | string | file hash with `"full"`, else `"not computed"` |
| `reader.format` | string | the format the reader decoded (`"EVT2"`, `"EVT3"`, `"DAT"`, `"HDF5"`, ...) |
| `reader.open` | object | keywords for `event_vision_sdk.open`: `format`, `stream`, `time_base`, `chunk_bytes`, `archive_mode` and `geometry`; a dataset reader has `format: "dataset"` and its options as JSON in `dataset` |
| `reader.time_base` | string | `"first"` (time from the first RAW time-high word) or `"absolute"` |
| `reader.time_unit` | string | `"us"` or `"ns"` |
| `selection.by` | string | `"whole"`: the whole read; `"event_index"`: events `offset` to `offset + count - 1` of the whole read; `"none"`: not from a file |
| `selection.offset`, `selection.count` | int | event index of the first event and number of events |
| `window` | object or null | `t_start`, `t_end`, `unit` and `rule` (`"t_start <= t < t_end"`): the time window the events or the representation used |
| `representation.function` | string | `represent`, `Recording.represent`, `StackedHistogram.push`, `StackedHistogram.finish`, `EventDataset`, `IterableEventDataset` or `FileDataset` |
| `representation.kind` | string or null | `count_image`, `time_surface`, `voxel_grid`, `event_frame_bins`, `hats`, `stacked_histogram`; `null` for event tensors |
| `representation.preset` | string or null | `v0`, `rvt`, `rvt_2024` |
| `representation.params` | object | every keyword passed, as JSON |
| `representation.geometry` | [int, int] or null | `[width, height]` of the events |
| `geometry_given` | [int, int] or null | the `geometry=` keyword of `represent`, when given |
| `counts.read` | int | events given to the representation (fused `Recording.represent`: `used + outside_window + out_of_geometry`) |
| `counts.used` | int or null | events that entered the tensor |
| `counts.outside_window` | int or null | events outside `window` |
| `counts.out_of_geometry` | int or null | events outside `[0, width) x [0, height)` |
| `events` | object or null | `count`, `t_first`, `t_last` (first and last stored time) and `sha256` (with `"full"`) of the input events |
| `ledger` | object or null | the source's loss ledger: `state`, `clean`, `events_lost` (`lo`, `hi`, `certainty`; `hi` null when unbounded) and `sha256` |
| `tensor.layout` | string | `dense`, `sparse` or `events` |
| `tensor.shape` | [int] | dense and sparse |
| `tensor.dtype` | string | dense and sparse |
| `tensor.count`, `tensor.columns`, `tensor.dtypes` | | events |
| `tensor.sha256` | string | the tensor hash |
| `windows.first`, `windows.count` | int | `StackedHistogram` only: index of the first window in this tensor among all windows the builder emitted, and how many |
| `transform` | string or null | dataset receipts: the transform's name; the tensor is its output when that is an array, else the events before it |

## Limits

- A `StackedHistogram` receipt assumes the pushed events are consecutive
  events of `source`, starting at `offset`.
- `event_vision_sdk.represent(..., source=rec)` without `offset` or `stream` records
  the whole read; `reproduce` fails if the events were a part of it.
- A receipt is not signed. `verify` proves the tensor matches the receipt, not
  who wrote the receipt.
