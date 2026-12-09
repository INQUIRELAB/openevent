Turn events into dense tensors a network can take. Every function works two ways:

- **With events**, it returns the array now: `openevent.repr.count_image(events)` has shape `(2, height, width)`.
- **Without events**, it returns a reusable, picklable transform for a dataset: `EventDataset(files, window_us=50_000,
  transform=openevent.repr.voxel_grid(bins=5))`.

Inputs may be `Events`, a structured array with `x`, `y`, `p`, `t`, or PyTorch tensors (computed with PyTorch, on
their device). `geometry=(width, height)` is needed only when the events carry no sensor size.

| Function | Output shape | Main parameters |
|---|---|---|
| `count_image` | `(2, H, W)` with `polarity="split"`, `(H, W)` with `"signed"` or `"merged"` | `polarity`: `"split"` keeps OFF and ON apart, `"signed"` adds ON and subtracts OFF, `"merged"` counts both; `window=(t0, t1)` keeps `t0 <= t < t1`; `dtype` |
| `voxel_grid` | `(bins, H, W)` with the default `polarity="signed"`, `(2, bins, H, W)` with `"split"` | `bins` (5): time slices; `interp`: `"bilinear"` spreads each event over its two nearest slices, `"nearest"` puts it in one; `normalize`: `None`, `"mean_std"`, `"max_abs"`; `time_scale="bins"` spaces the slices as if there were `bins + 1` and keeps the first `bins` |
| `event_frame_bins` | `(bins, 2, H, W)` | `bins` (10): time slices of per-polarity counts |
| `time_surface` | `(2, H, W)` | `tau_us` (30000): decay time; `decay`: `"exponential"` or `"linear"`; `t_ref`: the time the surface is read at |
| `hats` | `(2, H / cell, W / cell, 2 x radius + 1, 2 x radius + 1)` | `cell` (10 pixels), `radius` (3), `delta_t_us` (100000), `tau_us` (1000000): the HATS descriptor |
| `frames` | `(n, 2, H, W)` | `window_us` (required): consecutive fixed-length count frames; `start="first"` or `"zero"`; `include_incomplete` keeps a last short frame |
| `StackedHistogram` | `(windows, 2 x bins, H, W)`, `uint8` | streaming RVT histogram: create it with `preset="rvt"`, `geometry`, and `bins`, `cutoff`, `dt_us` or `ends` to override; call `push(events)` per block and `finish()` at the end. `openevent.datasets.Detection` uses it |

`event_count` and `voxel` are older names for `count_image` and `voxel_grid`. `kind(name)` maps any accepted name to its
canonical one, and `KINDS` lists them. Every option is described with its values in
[Representation options](../../guides/python-process.md#representation-options).
