# Filters, representations and persistence

The Python bindings expose filtering, representation building and
file writing. Most of the heavy work runs in Rust with the GIL released.
Archiving encodes the events before releasing the GIL, and `Ledger.save()`
writes while holding it.

## Filtering

`event_vision_sdk.Filter` holds the region of interest, the pixel mask and the state
of the background-activity filter (BAF). The BAF removes isolated events: for
each neighbouring pixel it looks at the last event that pixel fired, and it
keeps an event only when at least `min_support` neighbours support it. A
neighbour supports the event when its last event is at most `window` ticks
older. A neighbour whose last event is newer also supports it, which happens
when timestamps step back. The filter ignores polarity. Construct the filter
with the sensor size, then call `.apply(events)` to get the kept events, or
`.run(events)` to get a boolean keep-mask.

```python
import event_vision_sdk

recording = event_vision_sdk.open("recording.raw")
events = recording.read()
width, height = recording.geometry

flt = event_vision_sdk.Filter(
    width,
    height,
    baf={
        "neighbourhood": "cross",
        "min_support": 1,
        "window": 1000,
    },
)
filtered = flt.apply(events)
print(f"kept: {len(filtered)} of {len(events)}")
```

Source: `docs/examples/py/filter_events.py`. On `hand_spinner.raw` it prints:

```text
kept: 9285066 of 11965597
```

`recording.geometry` is `None` when the file declares no sensor size. Then
pass the size yourself.

Leave out `baf` to apply only the region of interest and the mask. The `baf`
keys are:

- `neighbourhood`: `"block"` (the eight surrounding pixels, the default) or
  `"cross"` (the four pixels above, below, left and right).
- `min_support`: how many neighbours must have fired within the window, from
  1 to the number of neighbours. The default is 1.
- `window`: the window in ticks. The default is 5000. For events read from
  RAW, DAT, AEDAT 4 and HDF5 files a tick is one microsecond. Instead of a
  number, `window` can be a dictionary with the keys `period`, `history`, `k`,
  `dt_min` and `dt_max` (defaults 1 000 000, 10, 50 000, 5 000 and 50 000).
  That gives an adaptive window, which [Filtering events](filters.md)
  describes.

`event_vision_sdk.Filter` also takes `tick`, which is the width of the timestamps it
stores for each pixel: `"u16"`, `"u32"` (the default) or `"u64"`. A window
wider than that width allows (16 383 ticks for `"u16"`) raises `ValueError`.

`.apply(events)` returns a new structured array of the kept events. Like
every array a read returns, it is read-only. `.run(events)` returns a boolean
array with one entry per event.

### Region of interest and mask

`roi=(x, y, width, height)` limits the filter to a rectangle that lies
inside the sensor. `mask=` takes a boolean array with the shape of the
region of interest, `(height, width)`, where `True` switches a pixel off.

```python
import numpy as np
import event_vision_sdk

recording = event_vision_sdk.open("recording.raw")
events = recording.read()
width, height = events.geometry

roi = (100, 50, 200, 100)  # x, y, width, height
mask = np.zeros((roi[3], roi[2]), dtype=bool)  # one entry per ROI pixel
mask[:10, :10] = True  # True switches a pixel off


def new_filter():
    return event_vision_sdk.Filter(
        width,
        height,
        roi=roi,
        mask=mask,
        baf={"neighbourhood": "cross", "min_support": 1, "window": 1000},
    )


flt = new_filter()
filtered = flt.apply(events)
print(f"apply: kept {len(filtered)} of {len(events)}")
print(f"counts: {flt.counts}")

# A filter keeps its state between calls, so a second pass needs a new filter.
keep = new_filter().run(events)
kept = events.records[keep]
print(f"run: kept {len(kept)} of {len(keep)}")
```

Source: `docs/examples/py/filter_roi.py`. On `hand_spinner.raw` (640x480) it
prints:

```text
apply: kept 4 of 11965597
counts: {'admitted': 11965597, 'kept': 4, 'outside_roi': 11962412, 'masked': 0, 'unsupported': 3181, 'unsupported_uncertain': 0, 'undeclared_resets': 0, 'excluded': 11965593, 'closes': True}
run: kept 4 of 11965597
```

Only 3185 events fall inside the region. The rest are counted as
`outside_roi`. None of the events fell on a masked pixel, so `masked` is 0.
Of the 3185 events, 4 had a supporting neighbour and 3181 did not
(`unsupported`). `.run` keeps the same 4 events as `.apply`.

### Counters

`flt.counts` is a dictionary of counters that always close: `admitted` equals
`kept + outside_roi + masked + unsupported + unsupported_uncertain`.
`unsupported` counts events with too few supporting neighbours.
`unsupported_uncertain` counts the same kind of event when its window reaches
back before the first event the filter saw since it was built or since the
last `gap()` or `reset()`, so a missing neighbour may be a missing event. The
dictionary also holds `excluded` (the sum of the four exclusion counters),
`undeclared_resets` (events far behind the newest time seen, which the filter
treats as a clock reset; each one is also counted in one of the other
counters) and `closes`, which is always true.

### State between calls

A filter keeps its pixel history and its counts from one call to the next.
Feeding a long recording to `.apply` in consecutive slices gives the same
result as one call. Calling `.run(events)` after `.apply(events)` on the
same filter sends the recording through it a second time, starting from the
pixel history of the first pass, and adds the second pass to `flt.counts`.
To get both the keep-mask and the kept events, call `.run()` once and select
the events with the keep-mask (`events.records[keep]`), or use two separate
filters as above.

### Copies

The filter does not modify its input. What it copies depends on the input:

- An `Events` object read with the default `layout="aos"` is judged in
  place, so the input is not copied. An `Events` object in column layout
  (`layout="soa"`) is first converted to structured records. That copy is
  made once and kept on the object.
- A bare structured array, such as `events.records`, is copied before it is
  judged, even when its layout already matches. Anything else, such as a
  dictionary of columns, is converted first.
- `.run()` returns a new boolean array. `.apply()` copies the kept events
  into a new, read-only structured array.

## Representations

`event_vision_sdk.represent()` builds a dense tensor from events. The events come
first, then the representation name; the sensor size goes in the
`geometry=` keyword (it is taken from `Events` objects automatically):

```python
import event_vision_sdk

recording = event_vision_sdk.open("recording.raw")
events = recording.read()
geo = recording.geometry

img = event_vision_sdk.represent(events, "event_count", geometry=geo)
print(f"event_count shape: {img.shape}")  # (2, H, W)

ts = event_vision_sdk.represent(events, "time_surface", geometry=geo, tau_us=30000)
print(f"time_surface shape: {ts.shape}")  # (2, H, W); merged polarity gives (1, H, W)

vox = event_vision_sdk.represent(events, "voxel", geometry=geo, bins=10)
print(f"voxel shape: {vox.shape}")  # (10, H, W); split polarity gives (2, 10, H, W)
```

Source: `docs/examples/py/build_repr.py`.

Default polarity: `event_count` and `time_surface` use split polarity (OFF
in channel 0, ON in channel 1); `voxel` uses signed polarity. The shape
depends on the polarity:

| Representation | `"split"` | `"signed"` | `"merged"` |
|---|---|---|---|
| `event_count` | `(2, H, W)` | `(H, W)` | `(H, W)` |
| `time_surface` | `(2, H, W)` | not allowed | `(1, H, W)` |
| `voxel` | `(2, bins, H, W)` | `(bins, H, W)` | `(bins, H, W)` |

On `hand_spinner.raw` (640x480) the script prints:

```text
event_count shape: (2, 480, 640)
time_surface shape: (2, 480, 640)
voxel shape: (10, 480, 640)
```

Without `sparse=True`, `represent()` returns a `float32` array that owns its
memory. The Rust output buffer becomes the array's storage without a copy.

### Representation options

The full call is `represent(events, kind, *, geometry=None, ledger=None,
report=False, preset=None, **options)`. A keyword that is not in the tables
below, or that does not apply to the chosen representation, raises
`TypeError`.

| Argument | Applies to | Values |
|---|---|---|
| `ledger` | all | a `event_vision_sdk.Ledger`; the counts of rejected events are added to it at stage `Represent` |
| `report` | all | `True` returns `(array, report)`; `report` is a dictionary with `used`, `out_of_geometry` and `outside_window` |
| `preset` | all | `"v0"` starts from the settings of the 0.1 version of this library (event count with signed polarity; voxel grid with 16 bins, nearest-bin placement and split polarity); other keywords then override it |
| `polarity` | all | `"split"`, `"signed"`, `"merged"` (`"signed"` is refused for `time_surface` with `ValueError`) |
| `window` | all | a tuple `(t0, t1)` with `t1 > t0`, half open: only events with `t0 <= t < t1` |
| `tau_us` | time_surface | decay constant in microseconds (default 30000) |
| `t_ref` | time_surface | reference time: `None` or `"last"` (the default) for the latest timestamp among the events used, or a time; with a time, events later than it are left out |
| `decay` | time_surface | `"exponential"` (or `"exp"`), `"linear"` |
| `bins` | voxel | number of temporal bins (default 5) |
| `interp` | voxel | `"nearest"`, `"bilinear"` (default) |
| `normalize` | voxel | `"none"`, `"mean_std"`, `"max_abs"` |
| `sparse` | voxel | `True` returns a `SparseTensor` of the nonzero cells |
| `threads` | voxel | worker threads for the sparse path (default 1) |

The report counts events. `used` events went into the output and
`out_of_geometry` events lie outside the sensor size. `outside_window` events
fall outside the `window`. For a time surface with a fixed `t_ref`, it also
counts the events later than `t_ref`, even inside the `window`. The three add
up to the number of input events. With `ledger=`, the last two counts go into
the ledger as exact counts. The ledger has no proof that those two groups of events are apart, so
`events_lost` gives a bound on the total instead of simply adding the counts.
Each call adds the counts again.

## Ledger persistence

The loss ledger can be serialized to JSON:

```python
ledger = events.ledger

# Full identity-preserving JSON
json_str = ledger.to_json()

# Summary
summary = ledger.summary_json()

# Restore the full JSON
restored = event_vision_sdk.Ledger.from_json(json_str)
```

Source: `docs/examples/py/write_and_archive.py`. The script writes its
output files into a temporary folder. Its output is at the end of the
[Archive operations](#archive-operations) section.

`to_json()` preserves every incident, witness and span, so it suits
archival, and `Ledger.from_json()` restores it. `ledger.save(path)` writes
the same JSON to a file and `Ledger.load(path)` reads it back.
`summary_json()` produces a compact overview that cannot be restored.

## Writing files

```python
sample = events[:100_000]

# Write RAW
event_vision_sdk.write_raw("output.raw", sample, format="evt3")

# Write DAT
event_vision_sdk.write_dat("output.dat", sample)
```

Source: `docs/examples/py/write_and_archive.py`. Both
functions return the payload size in bytes. `write_raw` accepts the
formats `"evt2"`, `"evt21"` (the default) and `"evt3"`. It raises
`ValueError` for coordinates of 2048 or more, a negative time, events that
are not sorted by time, a pixel outside the geometry, or a polarity other
than 0 or 1. `write_dat` raises `ValueError` when a time is outside 0 to 2^32 - 1 µs,
a coordinate does not fit in 14 bits or the polarity is not 0 or 1.

## Archive operations

```python
# Write an archive
event_vision_sdk.archive.write("output.mcap", sample)

# Inspect an archive
info = event_vision_sdk.archive.inspect("output.mcap")
print(f"records: {info['records']}, closed: {info['closed']}")
```

Source: `docs/examples/py/write_and_archive.py`.
`event_vision_sdk.archive.write` returns a dictionary with `packets`,
`payload_bytes`, `file_bytes` and `ratio` (file bytes over payload bytes). It
also takes the path of a RAW file, which it archives without decoding.
An archive records the sensor name but not the image size. When you open one,
`recording.geometry` has a value only for the sensor name `GenX320` (320x320);
pass `sensor=` to `archive.write` to set the name. Without it, the name of
an archive made from events is `GenX320` when the geometry is 320x320 and
`unknown` otherwise; for a RAW file it is the `sensor_name` of the file header,
or `unknown`. `event_vision_sdk.archive.inspect(path, mode)` takes the
recovery mode `"strict"`, `"point_in_time"` (the default) or `"salvage"` and
returns a dictionary that includes the number of `records`, whether the
archive was `closed`, its `holes` and its `durability`. See
[Recovering archives](read-archive.md) for what the recovery modes do.

On `hand_spinner.raw`, `write_and_archive.py` prints:

```text
ledger json: 667 characters, summary: 195 characters
restored ledger equals the original: True
write_raw: 473372 payload bytes
write_dat: 800000 payload bytes
archive.write: {'packets': 13, 'payload_bytes': 804280, 'file_bytes': 302068, 'ratio': 0.3755756701646193}
records: 18, closed: True
RAW reads back 100000 of 100000 events
DAT reads back 100000 of 100000 events
archive reads back 100000 of 100000 events
```

The DAT file holds 8 bytes per event, so 100 000 events take 800 000 bytes.
The archive keeps its 13 packets in 302 068 bytes, 0.376 of their payload. The
18 records are those 13 packets plus a session, a source, a durability
acknowledgement, an end and a closing record. Each file read back gives all
100 000 events.

## Output on the file in the repository

The four scripts of this page also run on the RAW file the repository ships
(320x320, 11 269 events), for example:

```bash
python docs/examples/py/filter_events.py crates/unievent-backend-genx320/fixtures/hand_wave2_slice.raw
```

`filter_events.py`:

```text
kept: 208 of 11269
```

`filter_roi.py` (its region fits in the 320x320 sensor):

```text
apply: kept 55 of 11269
counts: {'admitted': 11269, 'kept': 55, 'outside_roi': 8789, 'masked': 14, 'unsupported': 2266, 'unsupported_uncertain': 145, 'undeclared_resets': 0, 'excluded': 11214, 'closes': True}
run: kept 55 of 11269
```

`build_repr.py`:

```text
event_count shape: (2, 320, 320)
time_surface shape: (2, 320, 320)
voxel shape: (10, 320, 320)
```

`write_and_archive.py` (the file has fewer than 100 000 events, so the
sample is the whole file):

```text
ledger json: 1082 characters, summary: 346 characters
restored ledger equals the original: True
write_raw: 61064 payload bytes
write_dat: 90152 payload bytes
archive.write: {'packets': 2, 'payload_bytes': 92176, 'file_bytes': 40210, 'ratio': 0.43623068911647284}
records: 7, closed: True
RAW reads back 11269 of 11269 events
DAT reads back 11269 of 11269 events
archive reads back 11269 of 11269 events
```

## Notes

- Copying depends on the path. A single-chunk native read returns views of
  the decoder's memory; a read that spans several chunks stitches them first.
  Filtering uses an AoS `Events` object in place, and
  `represent()` hands its output buffer to the new array without a copy.
  `represent()` works on columns, so it converts an `Events` object read
  with `layout="aos"` once and keeps the result on the object. Converting
  between the structured and column layouts copies.
- Paths are plain `str` values. These functions do not accept
  `pathlib.Path` objects.
