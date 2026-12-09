# Reading event streams in Python

The `event-vision-sdk` module opens any supported format and returns events as
NumPy arrays.

## Open a file

```python
import event_vision_sdk

recording = event_vision_sdk.open("recording.raw")
```

`event_vision_sdk.open(path)` returns a `Recording`. The same Rust opener serves
Python, the CLI and Studio. It works out the format from the content first:
the signatures of AEDAT 2/3/4, NumPy, HDF5, MCAP, ROS bags and SQLite, then
the text header of a RAW or DAT file, and only then a `.dat` file name. Pass
`format=` to name the format yourself: `"raw"`, `"dat"`, `"aedat4"`,
`"hdf5"`, `"mcap"` (an archive), or a dataset format: `"aedat2"`, `"aedat3"`,
`"atis"`, `"nmnist"`, `"ncaltech101"`, `"ncars"`, `"npy"`, `"npz"`,
`"rosbag"`, `"ros2"`, `"db3"`, `"es"` or `"parquet"`. Headerless ATIS files are never guessed.

An AEDAT 4 file can hold several streams. `recording.streams` lists
`(name, type, size)` for each one. When the file has more than one event
stream, `open()` fails until you pick one with `stream="name"`.

Opening reads metadata, not events. For RAW and DAT it reads the text header.
For AEDAT 4 it reads the file header and the table of packets (a file
without a table is scanned packet by packet). For HDF5 it reads the file
structure and the chunk index of the event dataset. An archive is the
exception: opening it reads the whole file into memory and recovers its
records, using the recovery mode set by `archive_mode` (default
`"point_in_time"`), though it still decodes no events.

Events are decoded when you call `recording.read()` or `recording.stream()`.
A `Recording` is not a context manager, so there is no `with` form for
`open()`.

To read the whole file at once:

```python
events = recording.read()
print(f"{len(events)} events")
```

`event_vision_sdk.read(path)` is a shortcut for `open(path).read()`.

## Events

`recording.read()` returns an `Events` object. It holds the events as
read-only arrays, available as attributes:

| Attribute | dtype | Meaning |
|---|---|---|
| `x` | `uint16` | Pixel x coordinate |
| `y` | `uint16` | Pixel y coordinate |
| `t` | `int64` | Timestamp (microseconds) |
| `p` | `int16` (structured records) or `uint8` (SoA columns) | Polarity: 0 = OFF, 1 = ON |

`recording.read(layout="aos")` is the default and stores the events as
structured records (`events.records`, dtype `event_vision_sdk.EVENT_DTYPE`).
`recording.read(layout="soa")` stores them as separate columns. The
polarity dtype follows the layout: `int16` in the structured records,
`uint8` in the SoA columns.

```python
events = recording.read()
print(f"events:   {len(events)}")
print(f"t range:  {events.t[0]} .. {events.t[-1]} us")
print(f"x range:  {events.x.min()} .. {events.x.max()}")
```

Source: `docs/examples/py/read_raw.py`.

### Views and copies

Whether an array is a view or a copy depends on the layout and on what you
ask for:

- A single-chunk native read returns read-only views of the decoder's memory:
  `events.records` after an AoS read, and `events.x`, `y`, `p` and `t` after
  an SoA read. A read that spans several decoder chunks stitches them into one
  buffer first (one copy), and the arrays view that buffer.
- Buffers up to 4 MiB are double-mapped by default: each is mapped twice, the
  decoder writes one mapping and the arrays view the other, read-only one, so
  sealing them needs no system call. Setting `EVENT_VISION_SDK_DOUBLE_MAP=0` before the
  first read turns this off, and every buffer is then ordinary memory sealed
  with page protection.
- `EVENT_VISION_SDK_SLAB=K` (K from 1 to 64) together with `EVENT_VISION_SDK_DOUBLE_MAP=0`
  turns on private huge-page slabs for streamed RAW and DAT chunks: chunked
  reads at base speed, whole reads unchanged, every exported page read-only,
  tiny chunks slower, up to a few MiB pinned per live chunk, needs THP
  madvise. The mode is off by default; the variable is read once, and
  any other value, or the mode without `EVENT_VISION_SDK_DOUBLE_MAP=0` or without
  transparent huge pages, is refused with an error when a stream opens.
  A forked child must open its own stream, in this mode as in every other.
- Reading a field of an AoS result, such as `events.x`, does not convert the
  layout and does not copy. It returns the matching field of the structured
  array as a strided view.
- Asking for the other layout converts the data and copies once: for example
  `events.records` after an SoA read, `events.as_soa()` after an AoS read, or
  `events.as_aos()` after an SoA read. The object keeps the converted copy,
  so a second request costs nothing.
- `events[i:j]` (step 1 only) returns an `Events` that shares the parent's
  storage, one run of consecutive events, on every system and whether or
  not that storage can be sealed. Its arrays follow the sealing rule below. `events.window(t0, t1)` keeps exactly the events with
  `t0 <= t < t1`, in file order. When the timestamps never step back it
  returns a view. When they do (a DAT file allows it), the matching events
  need not be consecutive, so `window` returns a copy of them: for
  timestamps `[10, 5, 20, 15]`, `window(10, 20)` returns the events at 10
  and 15.
- Every view above needs the event storage sealed read-only at the page
  level, so that no consumer can write through it. Sealing is off unless
  `EVENT_VISION_SDK_SEAL=1` is set. When the storage is not sealed (the
  default, every system other than Linux, or a Linux kernel that
  refuses), a write through a column changes only the copy it received, and `events.x` and the other columns, `events.records`,
  `numpy.asarray(events)` and the Arrow exports each return a copy instead,
  and `numpy.asarray(events, copy=False)` raises `ValueError`. An empty
  `Events` needs no sealing, so its views share storage on every system.
- `numpy.asarray(events, dtype=...)` copies unless `copy=False` is given,
  and `copy=False` with a dtype other than `EVENT_DTYPE` raises
  `ValueError`. On column events, `copy=False` also raises `ValueError`
  until `events.records` has made the structured conversion once.
- `events.copy()` returns another `Events` object that owns its memory. Its
  arrays are read-only too. For a writable structured array use
  `events.records.copy()`. For a writable column, copy that array, for
  example `events.x.copy()`.

```python
print(f"events.records writable:         {events.records.flags.writeable}")
print(f"events.x writable:               {events.x.flags.writeable}")
print(f"events.copy().x writable:        {events.copy().x.flags.writeable}")
print(f"events.records.copy() writable:  {events.records.copy().flags.writeable}")
print(f"events.x.copy() writable:        {events.x.copy().flags.writeable}")
```

Source: `docs/examples/py/views_and_copies.py`. On `hand_spinner.raw` it prints:

```text
events.records writable:         False
events.x writable:               False
events.copy().x writable:        False
events.records.copy() writable:  True
events.x.copy() writable:        True
```

The GIL is released during decoding, so you can read in a background
thread.

## Geometry

`recording.geometry` is a property. It is an optional `(width, height)`
tuple, `None` when the file does not carry a geometry:

```python
geo = recording.geometry
if geo is not None:
    width, height = geo
    print(f"{width}x{height}")
```

`events.geometry` gives the geometry of a read result. It is never `None`:
when the file declares no size, it is a default (2048x2048 for RAW,
16384x16384 for DAT, 32768x32768 for the other formats).

## Streaming (windowed access)

For large files, call `recording.stream()` and iterate over the result to
get events in windows. `stream()` takes `delta_t` (window length in
microseconds) or `n_events` (events per window), or both, and the window
closes at whichever limit is reached first. With neither, it yields the
decoder's own chunks: each holds about `chunk_bytes` of the file (the
`open` argument, 256 KiB by default). For AEDAT 4 that is the run of
consecutive packets whose stored bytes reach `chunk_bytes`, so a small
value such as `open(path, chunk_bytes=64)` yields about one packet per
chunk.

Pass `coalesce=True` to combine small native chunks into batches. With neither
`delta_t` nor `n_events`, each batch holds 65 536 events, except for a shorter
last batch. This reduces Python iterations for files with small event packets,
such as AEDAT 4. Explicit `n_events` and `delta_t` keep the same slicing rules,
including counts smaller or larger than 65 536 and time windows. Events stay in
file order, with the same layouts, read-only views and loss accounting.

```python
sizes = [len(chunk) for chunk in recording.stream(coalesce=True)]
print(f"{len(sizes)} batches, {sum(sizes)} events")
```

The default `coalesce=False` preserves native chunks when neither limit is
given. Iterating over `recording` directly also uses this native mode.

```python
total = 0
with recording.stream(delta_t=100_000) as stream:
    for i, chunk in enumerate(stream):
        if i < 3:
            print(f"  chunk {i}: {len(chunk)} events, t0={chunk['t'][0]}")
        total += len(chunk)
    triggers = stream.triggers()
    print(f"trigger keys: {list(triggers.keys())}")
print(f"total events: {total}")
```

Source: `docs/examples/py/read_stream.py`.

Time windows are aligned to multiples of `delta_t` (or to `start_ts` when you
pass it), so with `delta_t=100_000` the windows cover 0 to 99 999 µs,
100 000 to 199 999 µs and so on. Three rules change what a slice holds:

- Events stay in file order. A window closes at the first event at or past
  its end. An event that comes later in the file with an earlier time stays
  in the window that is open when it arrives, so a slice can hold events
  from before its nominal interval. `stream.stats["out_of_order"]` counts
  them.
- A window can be split into several slices. It is cut when it reaches
  `n_events`, or, without `n_events`, `max_pending_events` (default
  8 000 000).
- A window with no events is skipped. Pass `skip_empty=False` to get it as
  an empty slice. A gap of more than `max_gap_windows` windows (default
  1 000 000) is still skipped, and `stream.stats["skipped_windows"]` counts
  the windows left out.

With the default `layout="aos"`, each iteration yields a structured array
(index fields as `chunk["t"]`). With `layout="soa"`, each iteration yields an
`Events` object (use `chunk.t`):

```python
with recording.stream(n_events=100_000, layout="soa") as stream:
    for chunk in stream:
        print(f"  chunk: {len(chunk)} events, t0={chunk.t[0]}")
```

Source: `docs/examples/py/stream_soa.py`. On `hand_spinner.raw` (11 965 597
events) it prints 120 lines, one per slice of 100 000 events. The last slice
holds the 65 597 events that remain. The first two lines and the last line:

```text
  chunk: 100000 events, t0=16
  chunk: 100000 events, t0=40078
  chunk: 65597 events, t0=4970536
```

Leaving the `with` block, or calling `stream.close()`, stops the stream. A
stream stopped before its end records a coverage gap of unknown size in its
ledger.

## Triggers

Triggers come from the `EventStream` returned by `recording.stream()`, not
from the `Recording`. `stream.triggers()` returns a dictionary of arrays
keyed by field name: `t`, `id` and `value`. The streaming example
above prints these keys after it has read the whole stream.

## Loss ledger

```python
ledger = recording.ledger()
print(f"lost: {ledger.events_lost}")
```

`events_lost` is a property that returns an `Interval`. Its `lo` and `hi`
fields bound the true number of lost events; `hi` is `None` when no upper
bound is known. `recording.ledger()` returns the ledger of the latest read or
stream of this recording that ended: a completed `read()`, a stream read to
its end, or a stream closed early. The ledger of a stream closed early holds a
coverage gap. While a new stream runs, `recording.ledger()` still returns the
earlier ledger. Before any read or stream has ended, it raises
`RuntimeError`. A read result also carries its ledger as `events.ledger`.

`Interval(at least 0)` is the normal result for a clean RAW file. It means
that the ledger found no event that is certainly lost (`lo` is 0) and cannot
set an upper bound (`hi` is `None`). A file cut at a word boundary leaves no
trace in its bytes, so the ledger cannot prove that the file is complete.
The ledger keeps this as one record at stage `Io` with cause `Unknown` (see
`ledger.records`). It is a note that the end of the file could not be checked.
It does not mean that reading failed.

The ledger object provides the same accounting as the Rust `LossLedger`.
See [Filters, representations and persistence](python-process.md) for
serialization.

## Format information

```python
print(f"format:   {recording.format}")
```

`format` is a property. Its value is one of `"EVT2"`, `"EVT21"`, `"EVT3"`,
`"DAT"`, `"AEDAT4"`, `"HDF5"` or `"MCAP"` (an archive), or the dataset
reader's own name for a dataset file.

## Example output

`read_raw.py` on `hand_spinner.raw`:

```text
geometry: 640x480
format:   EVT2
events:   11965597
t range:  16 .. 4999999 us
x range:  0 .. 639
lost:     Interval(at least 0)
```

`read_stream.py` on `hand_spinner.raw`:

```text
  chunk 0: 257996 events, t0=16
  chunk 1: 263512 events, t0=100000
  chunk 2: 261772 events, t0=200000
trigger keys: ['t', 'id', 'value']
total events: 11965597
```

The scripts also run on the RAW file in the repository:

```bash
python docs/examples/py/read_raw.py crates/unievent-backend-genx320/fixtures/hand_wave2_slice.raw
```

`read_raw.py` on `hand_wave2_slice.raw`:

```text
geometry: 320x320
format:   EVT21
events:   11269
t range:  0 .. 16219 us
x range:  0 .. 319
lost:     Interval(at least 5)
```

`read_stream.py` on `hand_wave2_slice.raw`:

```text
  chunk 0: 11269 events, t0=0
trigger keys: ['t', 'id', 'value']
total events: 11269
```

The file covers 16 ms, so it fits in one 100 ms window. Its lower bound of 5
lost events counts the CD events that come before the file's first TIME_HIGH
word (`Decode / BeforeTimeBase`, see [Reading RAW files](read-raw.md)).
