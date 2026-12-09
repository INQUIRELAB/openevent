# Reading RAW files

A Prophesee RAW file is a text header of `% key value` lines, followed by an
EVT byte stream. The header ends at the `% end` line, or at the first line
that does not start with `%`. The stream uses one of three encodings: EVT2,
EVT 2.1 or EVT3.

## Open and inspect

```rust,ignore
use unievent_raw::RawReader;

let mut reader = RawReader::open("recording.raw")?;
println!("format: {:?}", reader.spec.format);
println!("geometry: {}x{}", reader.geometry().width, reader.geometry().height);
```

`RawReader::open` parses the header and picks the wire format and the sensor
size. The header's `format` line gives both, for example
`EVT3;height=720;width=1280`. If that line gives no size, the reader tries a
`geometry` line (`1280x720`) and then a recognised `system_ID`. Older files
have no `format` line. They carry an `evt` line (`2.0`, `2.1` or `3.0`) and a
`geometry` line, and the reader accepts those. Without an `evt` line it falls
back to a recognised `system_ID` for the format as well. A `system_ID` is used
only when the header names no integrator other than Prophesee.

When no format can be found, `open` fails with `RawError::NoFormat`. A format
the reader cannot decode fails with `RawError::UnsupportedFormat`. The reader
never guesses.

The format is in the public `spec` field, a `FormatSpec`:

```rust,ignore
pub struct FormatSpec {
    pub format: EvtFormat,
    pub geometry: Option<Geometry>,
    pub word_order: WordOrder,
}
```

`geometry` is `None` when the header declares no sensor size. In that case
`reader.geometry()` returns 2048 x 2048, the full EVT address space.
`word_order` is `WordOrder::Legacy` for EVT 2.1 files whose header says
`endianness=legacy` (in the `format` value or in an `endianness` line). Such
files store each 64-bit word with its two 32-bit halves swapped.

## One-shot reading

Read all events at once:

```rust,ignore
let (batch, ledger) = reader.read_all()?;
println!("{} events", batch.len());
println!("lost: {:?}", ledger.events_lost());
```

`read_all()` returns an `EventBatch` (events stored as one array per field)
and a `LossLedger`. It reads the file to its end, so call it on a freshly
opened reader.

## Streaming

For large files, read in chunks and clear the batch after each chunk, so
memory stays bounded. Open a new reader; the one above is already at the end
of the file.

```rust,ignore
use unievent_raw::RawReader;
use unievent_stream::{EventBatch, SoaSink};

let mut reader = RawReader::open("recording.raw")?;
let mut batch = EventBatch::new(reader.geometry());
let mut total = 0;
loop {
    let more = reader.next_chunk(&mut SoaSink::new(&mut batch))?;
    total += batch.len();   // process batch.x(), batch.y(), batch.t(), batch.p() here
    batch.clear();
    if !more {
        break;
    }
}
println!("{total} events");
let ledger = reader.ledger();
```

Each `next_chunk` call reads up to one chunk of raw bytes (256 KiB by default;
change it with `with_chunk_size`), decodes it and appends the events to the
sink. It returns `false` at the end of the file. Process the batch after every call,
including the one that returns `false`, because the end-of-file step can still
deliver events. The sink borrows the batch for one call only.

Triggers, OTHERS words (monitoring words that are not events) and
clock-epoch markers are stored in `batch.marks()`, and `clear()` removes them
with the events. Read them before you clear the batch. After the loop,
`reader.ledger()` returns the same ledger that `read_all()` would have
returned.

## Time base

A TIME_HIGH word carries the upper bits of the sensor clock; the other words
carry only the lower bits. By default the decoder subtracts the epoch's origin
TIME_HIGH value from every timestamp (`TimeBase::FirstTimeHigh`), so each
epoch starts near zero. At a detected reset, the decoder chooses a fresh
origin from the reset TIME_HIGH. EVT2 and EVT 2.1 subtract the origin
directly; EVT3 subtracts `max(H − 1, 0) << 12`, where H is the origin's
12-bit TIME_HIGH value. When the first TIME_HIGH is nonzero, EVT3 timestamps
start near 4,096 µs instead of zero.

Words before the first TIME_HIGH have no time reference. The decoder drops
them and records them as `Decode / BeforeTimeBase`.

`TimeBase::Absolute` keeps sensor time as encoded, plus counted clock wraps.
Use it when you need the camera's own clock. It still drops words before the
first TIME_HIGH. Open the file with it like this (`TimeBase` is in the
`unievent-evt` crate):

```rust,ignore
use unievent_evt::TimeBase;

let mut reader = RawReader::open_with("recording.raw", TimeBase::Absolute)?;
```

## Ledger entries

The ledger of a RAW file holds these loss records. A record appears only when
its cause was found, except `Io / Unknown`, which every fully read file has.
The count is the number of events the record stands for.

| Record | Cause | Count |
|---|---|---|
| `Decode / BeforeTimeBase` | Words before the first TIME_HIGH | The CD events they held. Exact for EVT2 and EVT 2.1. For EVT3, at least that number, with no upper bound |
| `Decode / ReservedWord` | Words of a reserved or unsupported type | At least 0, no upper bound |
| `Decode / OutOfGeometry` | Contrast-detection (CD) events outside the sensor size. EVT2 checks only when the header declares a size. EVT 2.1 drops a whole 32-pixel word when any of its events lies past the edge | Exact |
| `Decode / InvalidVectorBase` | EVT3 vectors that cannot be placed: no valid base X, a base too close to the right edge, or a group that was cut | Exact |
| `Decode / UnsupportedEventClass` | EVT3 exposure-measurement events | Exact |
| `Decode / TruncatedStream` | Bytes at the end that do not complete a word or a group | At least 0, and at most the cut words times the most events one word holds (EVT 2.0: 1, EVT 2.1: 32, EVT 3.0: 12) |
| `Decode / TimestampRegression` | EVT3 CD events of one camera whose full time, after counted wraps, is earlier than the previous CD event's, as a replayed or stale chunk produces (counter `cd_time_regressions`) | At least 0, no upper bound. The events stay delivered |
| `Capture / SensorTimeHole` | A hole in sensor time (EVT 2.1, see below) | At least 0, no upper bound |
| `Io / Unknown` | The end of the file (see below) | At least 0, no upper bound |

Anomalies lose nothing. When their count is above zero they are listed apart
from the records: `time_high_discrepancies`, `x_beyond_width_delivered` (EVT3
single events past the width, which the reader delivers), `time_loops`,
`sensor_time_jumps` and `sensor_time_jump_us`.

## The uncertain end of file

A RAW file has no end marker. A file cut on a word boundary leaves no trace in
its bytes, so the reader cannot tell a complete file from a truncated one.

Once the reader has reached the end of the file, its ledger holds one
`Io / Unknown` record for that end. The record only marks this uncertainty;
it does not mean an I/O error happened. Its event count is unknown: at least 0
events, with no upper bound. For EVT 2.1 the record is placed after the last
TIME_HIGH; for EVT2 and EVT3 it has no position. A ledger read before the end
of the file does not have it yet.

So a clean file reports `Count { unit: Events, lo: 0, hi: None }`. The lower
bound 0 means no lost event was proven. The open upper bound means the reader
cannot rule out a cut at the end.

## Holes in sensor time (EVT 2.1)

In an EVT 2.1 file, a TIME_HIGH step past its 64 us unit means sensor time was
skipped. The reader records each such hole as a `Capture / SensorTimeHole`
with an unknown event count (at least 0, no upper bound), placed in the sensor
time it skipped. The count stays unknown because an encoded file need not
repeat TIME_HIGH, so a hole may hold no event.

Holes are kept in a bounded space. A clock epoch is a stretch of the stream
with one continuous clock; a new epoch starts when TIME_HIGH falls back
without a wrap.

- The EVT 2.1 decoder holds up to 4 holes at a time. The reader takes them
  from the decoder after each chunk that found one. When the decoder is full,
  a later hole in the same clock epoch widens the last one. A later hole after
  a clock reset cannot be placed and is counted as unplaced.
- The reader keeps up to 64 placed holes. After that, a hole in the same clock
  epoch as the last one widens it. Any other hole, and any unplaced hole from
  the decoder, is recorded together as one `SensorTimeHole` record with no
  position.

## Full example

Source: `docs/examples/src/read_raw.rs`

```rust,ignore
{{#include ../../examples/src/read_raw.rs}}
```

Run it from the repository root:

```bash
cargo run --manifest-path docs/examples/Cargo.toml --release --bin read_raw -- <recording.raw>
```

The output below comes from `hand_spinner.raw`, one of the six Prophesee RAW
samples behind the SDK's reference data. `fixtures.toml` in the repository
root lists that data, for example the reference decode `out/hand_spinner.evcd`
and the HDF5 copy `data_extra/hdf5/hand_spinner.hdf5`. For a file that is in
the repository, use
`crates/unievent-backend-genx320/fixtures/hand_wave2_slice.raw`, a 96 KiB
slice of an EVT 2.1 recording from a GenX320 sensor. It keeps its RAW header.

**Output** (`hand_spinner.raw`):

```text
format:   Evt2
geometry: 640x480
events:   11965597
lost:     Count { unit: Events, lo: 0, hi: None }
t range:  16 .. 4999999 us
```

The `lost` line is the end-of-file record described above: no event was
proven lost, and the upper bound stays open.

**Output** (`hand_wave2_slice.raw`, the file in the repository):

```text
format:   Evt21
geometry: 320x320
events:   11269
lost:     Count { unit: Events, lo: 0, hi: None }
t range:  0 .. 16219 us
```

This file is EVT 2.1 with a 320x320 sensor. Its `lost` line has a lower bound
of 0. The file starts with words that come before the first TIME_HIGH word.
They held 5 CD events, which the ledger keeps as an exact
`before_first_time_base` note, not a loss. The upper bound stays open, as above.
