# Migrating from OpenEB Python

This page moves a script from OpenEB 5.2's Python modules (`metavision_core`,
`metavision_sdk_stream`) to the Event Vision SDK (`import event_vision_sdk as evs`).
Every script below is in `examples/migration/openeb/` and was run on the same
files with both libraries.

## Call mapping

| OpenEB 5.2 | Event Vision SDK | Notes |
|---|---|---|
| `EventsIterator(input_path=p, delta_t=dt)` | `evs.open(p).stream(delta_t=dt, skip_empty=False)` | Same `x, y, p, t` record layout. See the leading-gap note below. |
| `EventsIterator(...).get_size()` → `(height, width)` | `evs.open(p).geometry` → `(width, height)` | Order is swapped. |
| loop of `np.add.at(h, (p, y, x), 1)` per window | `evs.repr.event_frame_bins(ev, bins=n, window=(0, n * dt))` | One call for the whole stack, `[n, 2, H, W]`, OFF before ON. |
| per-window count image | `evs.repr.count_image(window_events, geometry=rec.geometry)` | `[2, H, W]` float32. |
| `Camera.from_file(p)` + `CameraStreamSlicer` | `evs.read(p)` or `evs.open(p).stream(...)` | |
| `HDF5EventFileWriter(out)` + `add_cd_events` + `close` | `evs.write(out, events, format="hdf5")` | Different HDF5 layout, see below. |
| reading an OpenEB HDF5 file | `evs.read("file.hdf5")` | The SDK reads OpenEB's `/CD/events` files, ECF-compressed ones included. |

## Task 1: per-window count histograms

`delta_t=10000` windows, one `[2, H, W]` count image per window, saved as one stack.

```diff
--- before_openeb_histograms.py
+++ after_openeb_histograms.py
@@ -1,12 +1,7 @@
 import sys
 import numpy as np
-from metavision_core.event_io import EventsIterator
+import event_vision_sdk as evs
 
-it = EventsIterator(input_path=sys.argv[1], delta_t=10000)
-height, width = it.get_size()
-hists = []
-for evs in it:
-    h = np.zeros((2, height, width), dtype=np.int32)
-    np.add.at(h, (evs["p"], evs["y"], evs["x"]), 1)
-    hists.append(h)
-np.save(sys.argv[2], np.stack(hists))
+ev = evs.read(sys.argv[1])
+n = int(ev.t[-1]) // 10000 + 1
+np.save(sys.argv[2], evs.repr.event_frame_bins(ev, bins=n, window=(0, n * 10000)))
```

The SDK reads the file once and bins all windows in one call. If the file does
not fit in memory, stream it instead (`after_openeb_histograms_stream.py`):

```diff
--- after_openeb_histograms.py
+++ after_openeb_histograms_stream.py
@@ -2,6 +2,6 @@
 import numpy as np
 import event_vision_sdk as evs
 
-ev = evs.read(sys.argv[1])
-n = int(ev.t[-1]) // 10000 + 1
-np.save(sys.argv[2], evs.repr.event_frame_bins(ev, bins=n, window=(0, n * 10000)))
+rec = evs.open(sys.argv[1])
+hists = [evs.repr.count_image(w, geometry=rec.geometry) for w in rec.stream(delta_t=10000, start_ts=0, skip_empty=False)]
+np.save(sys.argv[2], np.stack(hists))
```

## Task 2: RAW to HDF5

```diff
--- before_openeb_hdf5.py
+++ after_openeb_hdf5.py
@@ -1,9 +1,4 @@
 import sys
-from metavision_sdk_stream import Camera, CameraStreamSlicer, HDF5EventFileWriter
+import event_vision_sdk as evs
 
-camera = Camera.from_file(sys.argv[1])
-writer = HDF5EventFileWriter(sys.argv[2])
-writer.add_metadata_map_from_camera(camera)
-for evs_slice in CameraStreamSlicer(camera.move()):
-    writer.add_cd_events(evs_slice.events)
-writer.close()
+evs.write(sys.argv[2], evs.read(sys.argv[1]), format="hdf5")
```

## Measured

Timed on `80_balls.raw` (EVT 2.0, 4,588,809 events, 629 windows): wall time of the whole script, Python start-up included, median of 3 runs pinned to one core (`examples/migration/measure.py`). Lines are physical non-blank lines.

| Task | Lines | Time (s) | Exact |
|---|---|---|---|
| Count histograms | 11 → 6 | 4.37 → 1.59 | Yes: 629 of 629 windows on `80_balls`, 201 of 201 on `200_jets_at_200hz`, 10 of 10 on `sparklers` |
| Count histograms, streamed | 11 → 6 | 4.37 → 1.25 | Yes on `80_balls` and `sparklers`; on `200_jets_at_200hz` the 20 leading empty windows are missing |
| RAW to HDF5 | 8 → 3 | 6.39 → 0.18 | Events yes (4,588,809 of 4,588,809); file layout no, OpenEB cannot read the SDK file |

The histogram timings are noisy because both scripts write a 1.5 GB array: the three OpenEB runs took 4.37, 2.84 and 13.77 s, the SDK runs 1.63, 1.59 and 1.59 s. The HDF5 comparison is not like for like: OpenEB compresses with ECF and the SDK writes uncompressed.

## Behaviour changes to know

- **Same events, same time base.** On all five RAW files checked
  (`200_jets_at_200hz`, `sparklers`, `80_balls`, `hand_spinner` EVT 2.0 and
  `pedestrians` EVT 3.0, 39,297,796 events), `evs.read(p)` returns the same
  `x, y, p, t` arrays as OpenEB's `EventsIterator`, timestamps included. The SDK's
  default `time_base="first"` gives OpenEB's shifted times on these files.
- **Geometry order.** OpenEB's `get_size()` returns `(height, width)`. The
  SDK's `geometry` is `(width, height)`.
- **Count dtype.** OpenEB scripts usually accumulate into an integer array. SDK
  representations return float32. Counts stay exact (float32 holds integers up
  to 16,777,216 per cell).
- **Leading empty windows in streams.** `EventsIterator` yields windows from
  t = 0, so a file whose first event is at 204,754 µs starts with 20 empty
  windows. The SDK stream aligns windows to multiples of `delta_t` but starts at
  the first event's window, even with `start_ts=0, skip_empty=False`. On
  `200_jets_at_200hz.raw` the stream gives 181 windows against OpenEB's 201; the
  181 are identical to OpenEB's windows 20 to 200. `event_frame_bins` with
  `window=(0, n * delta_t)` reproduces OpenEB's 201 windows exactly.
- **Out-of-order events.** `event_frame_bins` bins each event by its own
  timestamp. OpenEB closes a window at the first event past its end, so a late
  event stays in the open window. The two agree on every file above.
- **HDF5 layout.** OpenEB writes `/CD/events` (compound records,
  ECF-compressed, filter 36559) plus `/CD/indexes` and `/EXT_TRIGGER`.
  `evs.write(..., format="hdf5")` writes uncompressed `events/x`, `events/y`,
  `events/t`, `events/p` columns with `width` and `height`. The events are
  identical, and the SDK reads both layouts, but OpenEB cannot read the SDK's
  file (`KeyError: object 'CD' doesn't exist`), and the SDK file is larger
  (59,657,328 against 15,773,928 bytes on `80_balls.raw`, 3.8 times).
- **Whole-file write.** `evs.write` takes events in memory. It does not accept a
  `Recording` or a stream, so a file larger than memory cannot be converted
  in one call yet.
- **Triggers.** OpenEB's HDF5 files here carry an `/EXT_TRIGGER` group. The
  SDK file has no trigger group. The test files hold no triggers, so trigger
  round-trips were not checked.
