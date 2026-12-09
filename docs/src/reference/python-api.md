# Python API

The Python package is `event-vision-sdk`. Its work is done by a native extension,
`event_vision_sdk._native`, built from the `unievent-py` crate. The package ships
type stubs (`*.pyi` files and a `py.typed` marker), so editors and type
checkers see every signature on this page.

This page lists the public names, their signatures, the ownership rules
and the exceptions. The guides show them in use:

- [Installing the Python package](../guides/python-install.md);
- [Reading event streams](../guides/python-read-stream.md);
- [Filters, representations and persistence](../guides/python-process.md);
- [Live capture from Python](../guides/python-live.md).

## Modules

| Module | Holds |
|---|---|
| `event-vision-sdk` | Every name below. `event_vision_sdk.__all__` lists 33 names |
| `event_vision_sdk.archive` | `write`, `inspect` |
| `event_vision_sdk.cert` | `seal`, `certify`, `Certificate`, `receipt` |
| `event_vision_sdk.live` | `Camera`, `replay`, `available` |
| `event_vision_sdk._native` | The extension module. Import from `event-vision-sdk` instead |

`open`, `read`, `sources`, `Source`, `Arena`, `simulate`, `show`,
`to_frames` and the modules `ops`, `repr` and `torch` are written in Python.
Everything else comes from the extension.

## Functions

<!-- no-run: signature listing, not code -->
```python
event_vision_sdk.open(path, *, format=None, stream=None, time_base="first",
              chunk_bytes=262144, archive_mode="point_in_time") -> Recording
event_vision_sdk.read(path, *, layout="aos", prefetch=0, **open_kwargs) -> Events
event_vision_sdk.represent(events, kind, *, geometry=None, ledger=None, report=False,
                   preset=None, **params) -> ndarray | (result, dict)
event_vision_sdk.write_raw(path, events, *, format="evt21", geometry=None,
                   word_order="native", header=None) -> int
event_vision_sdk.write_dat(path, events, *, date=None, geometry=None) -> int
event_vision_sdk.encode(events, *, format="evt21", word_order="native", geometry=None) -> bytes
event_vision_sdk.decode(data, *, format, geometry=None, time_base="first",
                word_order="native", layout="aos") -> Events
event_vision_sdk.xdc1_encode(payload, *, lead=0, stored=False, level=3) -> bytes
event_vision_sdk.xdc1_decode(body, payload_len, *, stored=False) -> bytes
```

| Function | What it does |
|---|---|
| `open` | Opens a RAW, DAT, AEDAT 4, HDF5 or archive file. `format` is `"raw"`, `"dat"`, `"aedat4"`, `"hdf5"` or `"mcap"`; without it the format is detected. `stream` picks an AEDAT 4 event stream. `archive_mode` is `"strict"`, `"point_in_time"` or `"salvage"` |
| `read` | `open(path, **open_kwargs).read(layout=..., prefetch=...)` |
| `represent` | Builds a `float32` array of kind `"event_count"`, `"time_surface"` or `"voxel"` (a `SparseTensor` with `sparse=True`). With `report=True` it also returns the counts used, out of geometry and outside the window. Options a kind does not take raise `TypeError` |
| `write_raw`, `write_dat` | Write events and return the payload bytes written |
| `encode`, `decode` | EVT 2, EVT 2.1 or EVT 3 bytes in memory, without a file |
| `xdc1_encode`, `xdc1_decode` | The archive's lossless payload coding |

`events` arguments accept an `Events`, a structured array of
`EVENT_DTYPE`, a `dict` with `x`, `y`, `p`, `t` arrays, or a tuple of four
arrays in that order.

`EVENT_DTYPE` is the 16-byte record of OpenEB's `EventCD`: `x` u2, `y` u2,
`p` i2, two padding bytes, `t` i8.

## Classes

### `Recording`

Returned by `open`. Opening sniffs and probes the file (metadata, headers,
packet tables), but decodes no events until `read()` or `stream()`. The cost
depends on the format: RAW and DAT parse their text header; AEDAT 4 reads the
file header and the packet table (or scans headers when there is no table);
HDF5 reads the file structure and chunk index; MCAP reads the whole file into
memory and runs recovery.

<!-- no-run: signature listing, not code -->
```python
Recording.read(layout="aos", prefetch=0) -> Events
Recording.stream(*, delta_t=None, n_events=None, layout="aos", start_ts=None,
                 skip_empty=True, prefetch=0, max_gap_windows=1_000_000,
                 max_pending_events=8_000_000) -> EventStream
Recording.ledger() -> Ledger
iter(recording)  # the same as recording.stream()
```

Properties: `path`, `format`, `geometry` (`None` when the file declares no
size), `file_size`, `time_base`, `header`, `streams`, `event_stream`.

`ledger()` returns the ledger of the last read or stream that finished. It
raises `RuntimeError` before one has.

### `EventStream`

An iterator of slices. With neither `delta_t` nor `n_events` it yields the
decoder's own chunks. With `n_events=N` it yields N events at a time, the
last slice possibly shorter; a live stream can also flush a shorter-count
slice when the source reports idle. With `delta_t=D` it yields windows of D
microseconds. With both, a slice ends at whichever limit comes first.

<!-- no-run: signature listing, not code -->
```python
EventStream.ledger() -> Ledger
EventStream.triggers() -> dict[str, ndarray]
EventStream.close() -> None
with recording.stream(...) as s: ...
```

Properties: `window`, `split`, `layout`, `geometry`, `done`, `stats`.
`layout="aos"` yields structured arrays; `"soa"` yields `Events`.

### `Events`

<!-- no-run: signature listing, not code -->
```python
Events.from_arrays(x, y, p, t, geometry=None) -> Events
Events.from_records(records, geometry=None) -> Events
Events.window(t0, t1) -> Events
Events.copy() -> Events
Events.as_soa() -> Events
Events.as_aos() -> Events
Events.columns() -> dict[str, ndarray]
len(events); events["x"]; events[i:j]; events[i]; numpy.asarray(events)
```

Properties: `geometry`, `ledger` (the read's ledger, or `None`), `layout`,
`x`, `y`, `p`, `t`, `records`, `t0`, `t1`.

### `Ledger` and its parts

<!-- no-run: signature listing, not code -->
```python
Ledger()
Ledger.record(stage, cause, events=None, words=0, bytes=0, frames=0,
              packets=0, first_offset=None) -> None
Ledger.anomaly(stage, name, count) -> None
Ledger.to_json() -> str           # version 1 file, identity kept
Ledger.summary_json() -> str      # aggregate summary with anomaly entries and overlap pairs
Ledger.from_json(text) -> Ledger
Ledger.save(path) -> None
Ledger.load(path) -> Ledger
Ledger.union(ledgers) -> Ledger
Ledger.to_dict() -> dict
Ledger.summary() -> list[dict]
```

Properties: `records`, `anomalies`, `incidents`, `overlaps`,
`events_lost`, `is_clean`, `clean_except_declared`, `acquisition`.
`len(ledger)` is the number of
incidents. `events` in `record` is an exact count, a `(lo, hi)` pair with
`hi` possibly `None`, or `None` for an unknown count.

| Class | Fields |
|---|---|
| `Interval(lo, hi=None, certainty=None)` | `lo`, `hi` (`None`: no upper bound), `certainty` (`"exact"`, `"between"` or `"unknown"`), `contains(n)` |
| `LossRecord` | `stage`, `cause`, `frames`, `packets`, `words`, `bytes`, `events` (an `Interval`), `first_offset` |
| `Incident` | `id` as `(acquisition, branch, number)`, `events`, `witnesses` |
| `Witness` | `record`, `spans` |

[Reports and ledger files](formats/reports.md) specifies both JSON forms.

### `Filter` and `SparseTensor`

<!-- no-run: signature listing, not code -->
```python
Filter(width, height, *, roi=None, mask=None, baf=None, tick="u32")
Filter.run(events) -> ndarray[bool]
Filter.apply(events) -> ndarray
Filter.gap() -> None
Filter.reset() -> None
Filter.configure(*, roi=None, mask=None, baf=None) -> None
```

`Filter` properties: `counts`, `dt`, `history`. `SparseTensor`, returned by
`represent` for a sparse voxel grid, has `shape`, `indices`, `values`,
`nnz` and `to_dense()`.

### `event_vision_sdk.archive`

<!-- no-run: signature listing, not code -->
```python
archive.write(path, source, *, packet_bytes=65536, zstd_level=3, recording_id=None,
              sensor=None, geometry=None, sync="chunk", chunk_bytes=4194304) -> dict
archive.inspect(path, mode="point_in_time") -> dict
```

`source` is a RAW file path, an `Events` object or a structured array. To
read an archive's events, use `event_vision_sdk.open(path)`; there is no
`archive.open`.

### `event_vision_sdk.live`

<!-- no-run: signature listing, not code -->
```python
live.Camera(dev="/dev/video0", *, nbuf=32, record=None, layout="aos", i2c="auto",
            heap=None, csi2_regs=None, policy="required", credits=1000) -> Camera
live.replay(path, *, layout="aos", speed=1.0, lose_frame=None, max_words=4096,
            record=None, policy="required", credits=1000, backpressure=True,
            pacing="events") -> Camera
live.available(dev="/dev/video0") -> bool
Camera.stream(*, delta_t=None, n_events=None, start_ts=None, skip_empty=True,
              max_gap_windows=1000000, max_pending_events=8000000) -> EventStream
Camera.configure(facility, value) -> None
Camera.stop() -> Ledger
Camera.ledger() -> Ledger
Camera.health() -> dict[str, str]
with live.Camera(...) as cam: ...
```

`Camera` properties: `frames`, `clean`, `ledger_clean`, `done`. `policy`
is `"required"`, `"required_gap"`, `"drop_oldest"` or `"drop_newest"`.
`csi2_regs` must be `None`: Python does not read the receiver's counters.
[Live capture from Python](../guides/python-live.md) explains the lane
policies and the ledger.

## Ownership rules

- Arrays from a read or a stream are **read-only views** of the decoder's
  memory. They stay valid as long as you hold them, after the stream moves
  on or closes.
- A whole-file read that spans several decoder chunks stitches them into one
  buffer first (one copy), and the arrays view that buffer. A single-chunk
  read returns views with no copy. A stream slice that spans two chunks is
  stitched the same way.
- Asking for the other layout (`as_soa()` after an AoS read, `records`
  after an SoA read) copies once, and the `Events` object keeps the copy.
- `events[i:j]` shares the parent's storage on every system, sealed or not;
  its arrays follow the next rule.
- Views and Arrow exports share the storage only when it can be sealed
  read-only (Linux). Otherwise they carry a copy, and
  `numpy.asarray(events, copy=False)` raises `ValueError`.
  `events.window(t0, t1)` copies when the timestamps step back.
- `numpy.asarray(events, dtype=...)` copies unless `copy=False` is given.
  `copy=False` raises `ValueError` for a dtype other than `EVENT_DTYPE`,
  and for column events whose structured conversion is not kept yet.
- An empty `Events` needs no sealing: its views share storage on every
  system.
- `copy()` gives an `Events` that owns its memory. Its arrays are still
  read-only. Call `.copy()` on a NumPy array for a writable one.
- No function writes into an array you pass in. `Filter` copies a NumPy
  array before it releases the GIL, because other code could still write
  to that array meanwhile. An `Events` object is used in place, since its
  memory cannot change.
- Decoding, filtering, representations and writes release the GIL.

[Views and copies](../guides/python-read-stream.md#views-and-copies) shows
each rule with its output.

## Exceptions

| Exception | Raised for |
|---|---|
| `event_vision_sdk.ReadError` (a subclass of `OSError`) | A file or archive that cannot be opened or read, a read that failed part way, an XDC1 body with a defect |
| `event_vision_sdk.WriteError` (a subclass of `OSError`) | An I/O failure while writing a RAW, DAT or archive file, creating a live recording, or saving a ledger |
| `ValueError` | An argument value the function does not take: an unknown format, layout, time base, word order or policy; a zero `delta_t` or `n_events`; events the target format cannot hold; a ledger JSON with the wrong schema or an unsupported version; an absent or invalid configuration facility value |
| `TypeError` | An unknown keyword argument, an option the chosen representation does not take, or an incompatible argument type |
| `RuntimeError` | A ledger asked for before any read or stream has finished, while a worker stream is still running, or a busy/ended configuration transaction |
| `IndexError` | An event index past the end |
| `NotImplementedError` | `live.Camera(csi2_regs=...)` with a non-`None` string; `Camera()` on a non-Linux platform |
| `OSError` | `Ledger.load` on a path it cannot read |

`ReadError` and `WriteError` are both subclasses of `OSError`. Catch
`OSError` to handle both reading and writing failures.

Source: `docs/examples/py/api_errors.py`

```python
{{#include ../../examples/py/api_errors.py}}
```

Run it with the GenX320 fixture and a scratch folder:

```bash
python docs/examples/py/api_errors.py crates/unievent-backend-genx320/fixtures/hand_wave2_slice.raw scratch
```

**Output**:

```text
open a missing file                          ReadError: scratch/missing.raw: No such file or directory (os error 2)
open with an unknown format name             ValueError: format must be raw, dat, aedat4, hdf5 or mcap, not 'evt5'
open with an unknown keyword                 TypeError: open() got an unexpected keyword argument 'chunk'
read with layout='rows'                      ValueError: layout must be 'aos' or 'soa', not 'rows'
stream with delta_t=0                        ValueError: delta_t must be a positive number of microseconds
stream with n_events=0                       ValueError: n_events must be positive
ledger() before any read finished            RuntimeError: no read of this recording has finished yet; iterate a stream to its end or call read()
index past the last event                    IndexError: event index out of range
write_raw with a negative time               ValueError: encode: NegativeTime { index: 0 }
write_raw into a missing folder              WriteError: i/o: No such file or directory (os error 2)
represent with an unknown option             TypeError: represent('event_count') got an unexpected keyword argument 'colour' (it takes: polarity, window)
Ledger.from_json on a summary                ValueError: ledger JSON requires the event_vision_sdk.ledger persistence schema (summary JSON is not persistence)
xdc1_decode of a cut body                    ReadError: xdc1: XDC1 Length defect
live.Camera with csi2_regs                   NotImplementedError: csi2_regs: receiver counters are not read from Python; pass None
live.replay with policy='keep_all'           ValueError: policy must be 'required', 'required_gap', 'drop_oldest' or 'drop_newest', not 'keep_all'
ReadError is an OSError: True
arrays from a read are read-only: True True
```

`live.Camera` checks `csi2_regs` before it touches any device, so this
example runs on a machine without a camera.

## Values the runtime accepts beyond the stubs

The stubs list the documented spelling of each string option. The runtime
also accepts a few other spellings. Code that uses them works, but a type
checker flags it.

| Option | Stub values | Also accepted |
|---|---|---|
| `layout` | `"aos"`, `"soa"` | `"records"`, `"columns"` |
| `time_base` | `"first"`, `"first_time_high"`, `"absolute"`, `"sensor"` | - |
| `format` of `write_raw`, `encode`, `decode` | `"evt2"`, `"evt20"`, `"2.0"`, `"evt21"`, `"2.1"`, `"evt3"`, `"3.0"` | other letter-case variants |
| `word_order` | `"native"`, `"legacy"` (stub type `str`) | `"little"` |
| `baf` `neighbourhood` | `"block"`, `"cross"` | `"8"`, `"4"` |
| `represent` `kind` | (stub type `str`) `"event_count"`, `"time_surface"`, `"voxel"` | `"frame"`, `"timesurface"` |
| `csi2_regs` | `None` only | Any non-`None` string raises `NotImplementedError`; incompatible types raise `TypeError` |

## Stub and runtime parity

`api_parity.py` reads the stubs shipped in the installed wheel and
compares every function and method they declare with the signature the
extension reports at run time: parameter names, their kinds (positional
or keyword-only) and their defaults.

Source: `docs/examples/py/api_parity.py`

```python
{{#include ../../examples/py/api_parity.py}}
```

```bash
python docs/examples/py/api_parity.py
```

**Output** (the wheel built from this tree):

```text
event_vision_sdk 1.0.0: 34 names in __all__, 0 missing
51 stub functions and methods compared with their runtime signatures (2 overloads skipped)
  event_vision_sdk.read: stub (path, layout, prefetch, format, stream, time_base, chunk_bytes, archive_mode) vs runtime (path, layout, prefetch, open_kwargs)
1 differences
```

The one difference is by design. `read` is a Python wrapper that passes
`**open_kwargs` to `open`, and its stub spells those keywords out so a type
checker can check them. Both forms take the same keyword arguments.

The script checks names, kinds and defaults. It does not check types, and
it skips the two `represent` overloads, whose only difference is the type
of the result. It also does not see the extra spellings in the table above,
since those are string values, not parameters.

On a machine with many cores and a tight virtual-memory limit
(`ulimit -v`), `import numpy` can fail with a misleading message about the
NumPy source tree. Set `OPENBLAS_NUM_THREADS=1` before starting Python to
avoid the large allocation.
