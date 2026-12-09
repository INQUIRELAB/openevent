# Event operations: one signature

Every event operation has one call shape, as every OpenCV function takes an
image and returns an image:

<!-- no-run: signature pattern, not code -->
```python
evs.ops.<name>(events, *, geometry=None, **params) -> events
evs.repr.<name>(events, *, geometry=None, **params) -> array
```

## The contract

- **Input.** An `evs.Events`, anything `evs.represent` accepts, or a torch
  tensor of shape `(N, 4)`, `int64`, with columns `t, x, y, p`.
  `evs.ops.to_torch(events, device=...)` makes such a tensor and
  `evs.ops.from_torch(tensor, geometry=...)` turns it back into events.
- **Output.** The same kind as the input. Events in, new immutable `evs.Events`
  out, with the input's ledger and time unit. Tensor in, tensor out, on the
  input's device. `evs.repr` returns a NumPy `float32` array or a torch
  `float32` tensor.
- **Pure.** An op never changes its input and keeps no state between calls.
  `random_drop(p=, seed=)` hashes the seed and the event index, so a call
  drops the same events on every device.
- **Keyword-only parameters.** An unknown or missing keyword raises
  `TypeError`.
- **Geometry.** Events carry their geometry. A tensor has none, so pass
  `geometry=(width, height)` to an op that needs it: two integers from 0 to
  65535. A `geometry=` that differs from the events' own raises `ValueError`,
  in `evs.ops`, `evs.repr`, the `evs.repr` transform factories and
  `evs.represent`. `crop`, `transpose` and `downsample_xy` change the
  geometry. `op.geometry_after(geometry, **params)` gives the new one.
- **Validation.** Every op checks its parameters and geometry, and the events
  of a tensor, before it does anything else, including on empty input. Tensor
  events must have polarity 0 or 1 and coordinates inside the geometry.
- **Errors.** Errors about events raise `ValueError` naming the event index:
  a tensor event with another polarity or outside the geometry, a
  `time_shift` overflow, and unsorted input to `hats`. A parameter that is
  not a number where a number is expected (`p="0.5"`) raises `TypeError`; a
  number of the wrong kind or range (`factor=1.5`) raises `ValueError`. Both
  name the parameter and carry no event index; unknown keywords raise
  `TypeError`. A failed allocation raises `MemoryError` on both paths.
- **Same answer on CPU and GPU.** Integer ops return the same events in the
  same order. Each representation rounds to `float32` once, at the end:
  count images hold exact integer counts until then (`signed` adds +1 and
  -1); voxel grids and `event_frame_bins` round each contribution to `float32`
  and add it in `float64`. A voxel grid with `normalize` rounds twice: the sum
  is rounded to `float32` before normalization, and `mean_std` then computes
  in `float64` from those `float32` values and rounds the result again
  (`max_abs` divides the `float32` values); HATS adds `float64` exponentials, divides by the
  cell's event count in `float64`, then rounds; time surfaces add nothing,
  they take the latest timestamp per cell and decay it in `float64`. Counts
  are exact up to 2^24 per cell in the `float32` result. On the CPU both
  paths add in input order, so their results are equal byte for byte. On a
  GPU, `index_add_` adds in no fixed order, so float representations agree
  within `1e-5 * max(1, |value|)` per cell.
- **Host reads.** On a tensor, an op that selects events reads the length of
  its output from the device, and validation reads one flag. `flip_x`,
  `flip_y`, `transpose`, `downsample_xy`, `merge_polarity` and
  `sort_by_time` read nothing else.
  On CUDA, a nearest-bin voxel grid and `event_frame_bins` upload their bin
  edges, and the adaptive `denoise_neighbour` window uploads its per-window
  values and reads the run expansion once more; each of these waits for the
  device. No op copies event data between host and device.

| family | ops |
|---|---|
| geometric | `crop(x, y, width, height)`, `flip_x`, `flip_y`, `transpose`, `downsample_xy(factor)` |
| temporal | `time_window(t0=None, t1=None)`, `time_shift(dt)`, `sort_by_time` |
| polarity | `polarity_select(polarity)`, `merge_polarity(value=0)` |
| noise | `hot_pixel_remove(max_count)`, `denoise_neighbour(mask, neighbourhood, min_support, window)`, `refractory(period_us)` |
| sampling | `random_drop(p, seed=0)` |
| representations | `count_image`, `voxel_grid`, `time_surface`, `event_frame_bins(bins)`, `hats(cell, radius, delta_t_us, tau_us)` |

`denoise_neighbour` is the Studio noise filter. It takes the same parameters
as `evs.Filter`'s background-activity filter: a hot-pixel `mask`, a `block` or
`cross` neighbourhood, `min_support`, and a fixed or adaptive `window`. Its
default is Studio's "Clean" setting: block, one neighbour, and a 5 to 50 ms
window derived from the quietest of the last ten seconds. `hats` is the
histogram of averaged time surfaces of Sironi et al., CVPR 2018.

## Chaining

`evs.ops.chain` checks every step's keywords when it is built and runs the
steps left to right. A representation can only be the last step. The chain
below reads a recording, applies the Studio noise filter, crops the central
160x160 pixels and builds a five-bin voxel grid for torch. It then runs the
same chain on a torch tensor, on the GPU when CUDA is available:

```python
import torch
import event_vision_sdk as evs

events = evs.read("recording.raw")
pipeline = evs.ops.chain([
    evs.ops.denoise_neighbour,
    (evs.ops.crop, dict(x=80, y=80, width=160, height=160)),
    (evs.repr.voxel_grid, dict(bins=5)),
])
grid = torch.from_numpy(pipeline(events))
device = "cuda" if torch.cuda.is_available() else "cpu"
other = pipeline(evs.ops.to_torch(events, device=device), geometry=events.geometry)
```

The runnable example is `examples/python/ops_chain.py`. From the repository
root, with `event-vision-sdk[torch]` installed, run:

```bash
python examples/python/ops_chain.py
```

Its default input is `apps/studio/tests/fixtures/hand_wave2_6chunks.raw`, a
GenX320 recording of 189,605 events at 320x320 pixels. The script prints:

```text
read=189605 geometry=(320, 320)
kept=121817 after denoise_neighbour
tensor=(5, 160, 160) dtype=torch.float32 nonzero=17017
tensor path matches=True
```
