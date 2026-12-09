# Migrating from AEStream

This page moves a script from AEStream 0.6.4 to the Event Vision SDK
(`import event_vision_sdk as evs`). The scripts are in `examples/migration/aestream/`
and were run on the same files with both libraries: an AEDAT 4 file
(`sparklers_LZ4.aedat4`, 521,252 events), a Prophesee DAT file
(`spinner.dat`, 54,165,303 events) and an EVT 3.0 RAW file
(`pedestrians.raw`, 39,297,796 events).

## Call mapping

| AEStream 0.6.4 | Event Vision SDK | Notes |
|---|---|---|
| `FileInput(path, (w, h)).load()` | `evs.read(path)` | Geometry comes from the file; no resolution argument. |
| fields `timestamp, x, y, polarity` (`i8, i2, i2, i1`) | fields `x, y, p, t` (`u2, u2, i2, i8`) | `evs.read(path).records` is the structured array; `ev.x`, `ev.t` are column views. |
| `with FileInput(path, (w, h), ignore_time=True) as s: s.read()` | `evs.repr.count_image(ev, polarity="merged")` | Deterministic, see below. |
| frame shape `(w, h)` | `[H, W]` | Transpose (`.T`) to keep AEStream's layout. |
| `get_iterator(frame_ms=...)` | `evs.open(path).stream(delta_t=frame_ms * 1000)` | Fixed time windows in file time. |
| `read(backend="torch")` | `evs.torch` | See the PyTorch guide. |

## Task 1: load a file

```diff
--- before_aestream_load.py
+++ after_aestream_load.py
@@ -1,6 +1,5 @@
 import sys
 import numpy as np
-from aestream import FileInput
+import event_vision_sdk as evs
 
-events = FileInput(sys.argv[1], (int(sys.argv[3]), int(sys.argv[4]))).load()
-np.save(sys.argv[2], events)
+np.save(sys.argv[2], evs.read(sys.argv[1]).records)
```

## Task 2: frames

AEStream accumulates a frame between two `read()` calls while the file
streams. The script reads until the stream ends and sums the frames, the
part of the output that does not depend on read timing.

```diff
--- before_aestream_frames.py
+++ after_aestream_frames.py
@@ -1,10 +1,5 @@
 import sys
 import numpy as np
-from aestream import FileInput
+import event_vision_sdk as evs
 
-frames = []
-with FileInput(sys.argv[1], (int(sys.argv[3]), int(sys.argv[4])), ignore_time=True) as stream:
-    while stream.is_streaming():
-        frames.append(stream.read())
-    frames.append(stream.read())
-np.save(sys.argv[2], np.sum(frames, axis=0))
+np.save(sys.argv[2], evs.repr.count_image(evs.read(sys.argv[1]), polarity="merged").T)
```

## Measured

Wall time of the whole script, Python start-up included, median of 3 runs pinned to one core (`examples/migration/measure.py`). Lines are physical non-blank lines.

| Task | File | Lines | Time (s) | Exact |
|---|---|---|---|---|
| Load | AEDAT 4 `sparklers_LZ4` | 5 → 4 | 0.069 → 0.054 | Yes |
| Load | DAT `spinner` | 5 → 4 | 0.61 → 0.24 | Yes |
| Load | EVT 3.0 `pedestrians` | 5 → 4 | 0.77 → 0.24 | No: AEStream timestamps differ on every event; the SDK equals OpenEB |
| Frames | AEDAT 4 `sparklers_LZ4` | 9 → 4 | 0.096 → 0.060 | Yes |
| Frames | DAT `spinner` | 9 → 4 | 2.87 → 0.46 | Yes |
| Frames | EVT 3.0 `pedestrians` | 9 → 4 | 2.57 → 0.41 | No: AEStream counts 1,042 extra events; the SDK equals the decoded count |

## Behaviour changes to know

- **AEDAT 4 and DAT: identical.** On `sparklers_LZ4.aedat4` and `spinner.dat`
  both libraries return the same `x, y, p, t` for every event, and the summed
  AEStream frames equal the SDK count image.
- **EVT 3.0: AEStream timestamps are wrong; the SDK's match OpenEB.** On
  `pedestrians.raw` both libraries return the same `x, y, p` for all
  39,297,796 events, but every AEStream timestamp differs from the SDK's. The
  SDK's timestamps equal OpenEB 5.2's `EventsIterator` on every event
  (7,800 to 30,057,864 µs, never decreasing). AEStream's run from 2,576,395 to
  4,294,967,295 (the 32-bit maximum) and go backwards 3,218,394 times. Any
  time-based step on AEStream's EVT 3.0 output (windows, frames by time,
  time surfaces) changes after migrating, toward the OpenEB result.
- **EVT 3.0 frames.** In one run on `pedestrians.raw`, AEStream's summed frames
  held 1,042 more events than its own `load()` of the same file, spread over
  2,519 pixels. The SDK count image equals the decoded event count
  (39,297,796).
- **Deterministic frames.** AEStream splits the stream into frames by when
  `read()` is called; by default it also paces playback to real time
  (`ignore_time=False`). The SDK bins by event time, so the same call gives the
  same frames on every run.
- **Geometry.** AEStream needs the resolution at open. The SDK
  reads it from the header (`evs.open(path).geometry`), and `geometry=(w, h)`
  overrides it for headerless files.
- **Field names and types.** `polarity` becomes `p`, `timestamp` becomes `t`;
  `x` and `y` are unsigned.
