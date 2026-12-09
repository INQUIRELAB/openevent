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
