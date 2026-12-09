# Migrating from evlib

This page moves a script from evlib 0.13.2 (Polars-based) to the Event Vision
SDK (`import event_vision_sdk as evs`). The scripts are in `examples/migration/evlib/`
and were run on the same RAW files with both libraries.

## Call mapping

| evlib 0.13.2 | Event Vision SDK | Notes |
|---|---|---|
| `evlib.load_events(p)` → Polars `LazyFrame` | `evs.read(p)` → `Events` | `ev.x`, `ev.y`, `ev.p`, `ev.t` are numpy arrays. For Polars, `pl.DataFrame(evs.read(p, layout="soa"))` (see the Arrow, Polars and DuckDB guide). |
| column `polarity` (-1 / 1) | `ev.p` (0 / 1) | |
| column `t` (`Duration[us]`, absolute) | `ev.t` (int64 µs, from the start of the file by default) | `time_base="absolute"` keeps sensor time. |
| `height=..., width=...` arguments | `ev.geometry` (from the file header) | No geometry argument needed. |
| `create_stacked_histogram(ev, h, w, bins, window_duration_ms)` | `evs.repr.event_frame_bins(ev, bins=bins, window=(t0, t0 + bins * dt))` | Dense `[bins, 2, H, W]` float32 instead of a long table. |
| `create_voxel_grid(ev, h, w, n_time_bins)` + `densify_voxel_grid` | `evs.repr.voxel_grid(ev, bins=n)` | Different time scaling, see below. |

## Task 1: stacked histogram

10 bins of 50 ms from the first event.

```diff
--- before_evlib_histogram.py
+++ after_evlib_histogram.py
@@ -1,6 +1,7 @@
 import sys
-import evlib
+import numpy as np
+import event_vision_sdk as evs
 
-events = evlib.load_events(sys.argv[1])
-hist = evlib.create_stacked_histogram(events, height=480, width=640, bins=10, window_duration_ms=50.0)
-hist.write_parquet(sys.argv[2])
+ev = evs.read(sys.argv[1])
+t0 = int(ev.t.min())
+np.save(sys.argv[2], evs.repr.event_frame_bins(ev, bins=10, window=(t0, t0 + 10 * 50_000)))
```

evlib returns a long table (`time_bin, polarity, y, x, count`). The SDK returns
the dense array a model takes, so the evlib side would need one more
densifying step to feed the same model.

## Task 2: voxel grid

5 bins over the whole recording.

```diff
--- before_evlib_voxel.py
+++ after_evlib_voxel.py
@@ -1,7 +1,5 @@
 import sys
 import numpy as np
-import evlib
+import event_vision_sdk as evs
 
-events = evlib.load_events(sys.argv[1])
-vox = evlib.create_voxel_grid(events, height=480, width=640, n_time_bins=5)
-np.save(sys.argv[2], evlib.densify_voxel_grid(vox, n_time_bins=5, height=480, width=640))
+np.save(sys.argv[2], evs.repr.voxel_grid(evs.read(sys.argv[1]), bins=5))
```

## Measured

Timed on `80_balls.raw` (EVT 2.0, 4,588,809 events): wall time of the whole script, Python start-up included, median of 3 runs pinned to one core (`examples/migration/measure.py`). Lines are physical non-blank lines.

| Task | Lines | Time (s) | Exact |
|---|---|---|---|
| Stacked histogram | 5 → 6 | 0.58 → 0.11 | Yes, cell for cell, on `sparklers` and `80_balls` |
| Voxel grid | 6 → 4 | 0.80 → 0.14 | No: different time scaling; the SDK matches Zhu et al.'s definition |

The SDK histogram script is one line longer because it returns a dense array where evlib returns a table.

## Behaviour changes to know

- **Stacked histogram: identical.** On `sparklers.raw` (521,252 events) and
  `80_balls.raw`, evlib's table, densified, and the SDK's array both equal an
  independent numpy count of the OpenEB-decoded events, cell for cell.
- **Voxel grid: different definition.** The SDK follows Zhu et al. (2019): an
  event at normalised time `t* = (B - 1)(t - t0) / (t_N - t0)` is split
  between bins `floor(t*)` and `floor(t*) + 1`, so every event keeps its full
  weight. evlib follows tonic's `to_voxel_grid_numpy`, which scales by `B`
  instead of `B - 1` and drops the share that falls past the last bin. The
  measured result:
  - SDK against a numpy implementation of Zhu's formula: max difference
    7.5e-7 (`sparklers`) and 1.8e-6 (`80_balls`), float32 rounding.
  - evlib against tonic's formula: max difference 1.1e-14 and 2.8e-14.
  - evlib against the SDK: up to 14.6 (`sparklers`) and 21.1 (`80_balls`) in
    one cell. evlib's total signed mass on `sparklers` is -135,463 against
    -149,530 for the SDK and the reference, because tonic's scaling drops part
    of every event in the last fifth of the recording.

  evlib's own comment calls its grid "Zhu et al. 2019 event volume". The SDK
  matches that paper; evlib matches tonic. A model trained on evlib voxels sees
  different inputs after migrating and should be retrained or fine-tuned. The
  SDK has no option for tonic's scaling today.
- **Output types.** evlib's voxel is float64 `[B, 1, H, W]`; the SDK's is
  float32 `[B, H, W]` (signed polarity). Pass `polarity="split"` for
  `[2, B, H, W]`.
- **Event order.** `evlib.load_events` sorts by `t` by default. `evs.read`
  keeps file order. Histograms and voxels do not depend on order.
- **Time origin.** evlib keeps absolute sensor time (`80_balls.raw` starts at
  23,634,934 µs). The SDK starts at the file's first time base
  (54 µs on the same file), which is what OpenEB gives. Code that compares
  timestamps across libraries needs `time_base="absolute"`.
