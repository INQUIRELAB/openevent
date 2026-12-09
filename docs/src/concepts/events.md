# Events and sinks

Every event camera pixel fires independently when it detects a brightness
change. Each firing produces one **contrast-detection event** (CD event):
a pixel coordinate, a polarity (brighter or darker) and a timestamp.

## EventCD

The SDK represents a CD event as a 16-byte `repr(C)` struct. Its layout is
the one Prophesee's OpenEB library uses, so an array of events can be handed
to C, C++ or Python array code that expects that layout, with no conversion:

```rust,ignore
#[repr(C)]
pub struct EventCD {
    pub x: u16,
    pub y: u16,
    pub p: i16,
    // 2 bytes padding (implicit)
    pub t: i64,   // Timestamp, in ticks of the clock epoch
}   // 16 bytes total
```

- `x`, `y`: pixel column and row. A coordinate is valid when `x < width`
  and `y < height` of the sensor's `Geometry` (below).
- `p`: polarity: `1` for ON (brightness increase), `0` for OFF (decrease).
  Stored as `i16` to keep the 16-byte layout above; valid values are 0 and 1.
- `t`: timestamp (`Timestamp = i64`).
  Two bytes of padding between `p` and `t` are implicit in the `repr(C)` layout.

A timestamp counts ticks of the clock epoch in effect (see
[Non-CD word classes](#non-cd-word-classes)). It is sensor time, not wall
time. The RAW, DAT, AEDAT 4 and HDF5 readers all count in microseconds.

## Geometry

A `Geometry` holds the sensor's pixel dimensions:

```rust,ignore
pub struct Geometry {
    pub width: u16,
    pub height: u16,
}
```

`Geometry` stores `u16` dimensions, so it can describe sensors up to 65535
pixels per side. `Geometry::MAX_EVT` (2048 x 2048) is the address space of
the EVT formats (11-bit coordinates), not an SDK-wide maximum. When a file
declares no geometry, the DAT reader falls back to 16384 x 16384, and the
AEDAT 4 and HDF5 readers to 32768 x 32768.

### Events outside the geometry

Each reader has its own rule for a coordinate outside the geometry it knows.
The RAW decoders drop such an event and record a loss, except for a single
EVT3 X event beyond the width. The DAT and HDF5 readers deliver it and count
an *anomaly*: a count that flags something odd
and removes nothing. The AEDAT 4 reader does both: it drops a negative
coordinate and delivers one that is beyond the stream's declared size. See
[Loss ledger](loss-ledger.md).

| Reader | Event outside the geometry | Recorded as |
|---|---|---|
| RAW, EVT2 | Dropped when the reader has a geometry from the header (see [RAW format](../reference/formats/raw-dat-evcd.md)). Not checked when it has none. | Loss `Decode / OutOfGeometry` |
| RAW, EVT2.1 | Dropped. A CD word is dropped whole, with every event in its mask, when its row or its highest set pixel is outside. With no geometry from the header the limit is 2048 x 2048. | Loss `Decode / OutOfGeometry` |
| RAW, EVT3 | Checked against the header geometry, or 2048 x 2048 when the header gives none. A row at or beyond the height is dropped. The row value is the full 12 bits of the row word, so a row word with its orig bit set (value 2048 or more) is dropped when the height is 2048 or less. A vector with no valid base, or whose 32-pixel window ends past the width, is dropped. A single X event beyond the width is delivered. | Losses `Decode / OutOfGeometry` (rows) and `Decode / InvalidVectorBase` (vectors); anomaly `x_beyond_width_delivered` (single X) |
| DAT | Delivered. Checked only when the header gives `Width` and `Height`. | Anomaly `out_of_geometry` |
| AEDAT 4 | A negative x or y is dropped. A non-negative coordinate beyond the stream's declared size is delivered; with no declared size nothing is checked. | Loss `Decode / OutOfGeometry` (negative); anomaly `out_of_geometry_delivered` (beyond the size) |
| HDF5 | Delivered. Checked only when the file has the root `geometry` attribute. | Anomaly `out_of_geometry_delivered` |

## Non-CD word classes

Besides CD events, a `Sink` receives three more classes of word. Triggers and
OTHERS words come from the wire formats. Clock epochs are announced by the
decoders and readers:

| Class | Fields | Meaning |
|---|---|---|
| **Trigger** | `t`, `id`, `value` | External trigger signal. `id` is the channel and `value` is `true` for a rising edge |
| **Others** | `t`, `subtype`, `payload` | Format-specific auxiliary data |
| **Clock epoch** | `id`, `tick_hz`, `opening` | Start of a new clock epoch |

A clock epoch is a stretch of sensor time with one tick unit and no jump.
`tick_hz` is the number of ticks per second in the epoch, and `opening` says
why it opened: the first epoch of a stream, a restart of the source, a sensor
clock that fell back without a wrap, or a condition a backend declares. Each
timestamp that follows counts ticks of the epoch in effect.

Each class has its own delivery path through the `Sink` trait.

## The Sink trait

Every decoder writes its output through a `Sink`. Four methods have no
default: `cd_vector`, `trigger`, `others` and `clock_epoch`. The rest
provide defaults that cover most sinks:

```rust,ignore
pub trait Sink {
    fn cd_vector(&mut self, x0: u16, y: u16, p: u8, t: Timestamp, mask: u32);
    fn cd(&mut self, x: u16, y: u16, p: u8, t: Timestamp) { /* calls cd_vector with mask = 1 */ }
    fn cd_columns(&mut self, xs: &[u16], ys: &[u16], ps: &[u8], ts: &[Timestamp]) { /* calls cd per element */ }
    fn reserve_events(&mut self, _n: usize) {}
    fn cd_spare(&mut self, _n: usize) -> Option<CdSpare<'_>> { None }
    fn cd_slots(&mut self, _n: usize) -> Option<&mut [EventCD]> { None }
    fn cd_commit(&mut self, k: usize) { /* panics if k > 0 and no slots were lent */ }
    fn trigger(&mut self, t: Timestamp, id: u8, value: bool);
    fn others(&mut self, t: Timestamp, subtype: u16, payload: u32);
    fn clock_epoch(&mut self, epoch: ClockEpoch, t: Timestamp);
    fn flush(&mut self);
    fn coalesces_flushes(&self) -> bool { false }
}
```

- `cd_vector`: delivers a run of CD events that share row `y`, polarity `p`
  and timestamp `t`. The `u32` mask is spatial: bit *i* set means an event at
  pixel `x0 + i`.
- `cd`: delivers one event. Default: calls `cd_vector` with mask = 1.
- `cd_columns`: delivers a block of events from parallel column slices.
  Default: calls `cd` per element. Readers with columnar storage (HDF5, DAT,
  AEDAT 4) call this once per block; column sinks override it with bulk copies.
- `reserve_events`: hint that about `n` CD events are coming. Default: ignored.
- `cd_spare`, `cd_slots`, `cd_commit`: zero-copy paths for sinks that store
  `EventCD` records. Defaults return `None` or panic on a non-empty commit
  with no lent slots.
- `trigger`: external trigger record.
- `others`: auxiliary word the decoder does not interpret.
- `clock_epoch`: announces a new clock epoch, with the timestamp at which it
  opens.
- `flush`: signals the end of a decode batch.
- `coalesces_flushes`: `true` when flush is a no-op, so a reader may coalesce
  several decode batches. Default: `false`.

A reader calls these methods as it decodes. The sink accumulates whatever
it needs.

## Storage: AoS and SoA

The SDK offers two in-memory layouts for event collections.

### Array of Structures (AoS)

A contiguous `&[EventCD]` slice. Each element is 16 bytes.

`AosBatch` is a `Sink` that collects CD events into an array of `EventCD` and
calls your closure with each batch. `AosBatch::new` keeps the array inline
(2,080 events, 33,280 bytes) and passes 1 to 2,079 events per call;
`AosBatch::with_buffer` takes a buffer you supply. It handles CD events only.
It counts the triggers, OTHERS words and clock epochs it receives in
`Excluded` and does not pass them on.

### Structure of Arrays (SoA)

`EventBatch` stores events in separate column vectors:

```rust,ignore
pub struct EventBatch {
    x: Vec<u16>,
    y: Vec<u16>,
    t: Vec<Timestamp>,
    p: Vec<u8>,         // 0 = OFF, 1 = ON
    marks: Vec<Placed>,
    epoch: Option<ClockEpoch>,
    pub geometry: Geometry,
}   // columns are private; access via x(), y(), t(), p() methods
```

Columns are private; read them via `batch.x()`, `batch.y()`, `batch.t()`,
`batch.p()` (returning slices), or `batch.as_slice()` for an `EventSlice`.
`marks` interleaves non-CD records (triggers, others, epoch boundaries)
between CD rows in arrival order (stream position), accessed via
`batch.marks()`. Each mark is a `Placed { row, mark }`: it came after the
batch's first `row` CD events.

`EventSlice` is the borrowed view, holding column slices instead of vectors.
Polarity in the batch is `u8` (0/1), while `EventCD` uses `i16` (0/1) to
keep its 16-byte layout.

`SoaSink` implements `Sink` and writes all word classes into an
`EventBatch`.

### Choosing a layout

| | AoS (`&[EventCD]`) | SoA (`EventBatch`) |
|---|---|---|
| Allocation | None (inline buffer or one you supply) | Heap vectors |
| Size per event | 16 bytes | 13 bytes |
| Non-CD events | Counted, not stored | Stored as marks |
| Typical use | Filter kernels (`Filter::run` takes `&[EventCD]`) | File readers, encoders and representations (they take an `EventSlice`) |

The RAW, DAT, AEDAT 4 and HDF5 readers return `(EventBatch, LossLedger)`
from `read_all()`, inside a `Result`. The AEDAT 4 reader's `read_all` also
takes the name of the event stream. The filter crate works on `&[EventCD]`
slices and allocates nothing.

## Each&lt;F&gt;

`Each<F>` is a CD-only callback sink. It calls a closure for every CD event
and counts everything else as `Excluded` (triggers, OTHERS words and clock
epochs), which you read with `.excluded()`. Useful for streaming pipelines
that process one event at a time.

## Example: AoS callback

`AosBatch` collects CD events into a contiguous `&[EventCD]` buffer and
calls your closure with each batch. Triggers, OTHERS words and clock epochs
are counted as `Excluded`:

Source: `docs/examples/src/events_aos_1.rs`

```rust,ignore
{{#include ../../examples/src/events_aos_1.rs}}
```

```bash
cargo run --manifest-path docs/examples/Cargo.toml --release --bin events_aos_1
```

```text
  (0, 5) p=1 t=10
  (2, 5) p=1 t=10
  (9, 9) p=0 t=15
CD events: 3
excluded: 1 triggers, 1 epochs
```

The same words through SoA columns, marks and column validation are in the
[`rust_api_3` example](../reference/rust-api.md#unievent-stream).

## Example: count events and measure the rate

Source: `docs/examples/src/count_events.rs`. It reads a RAW file with
`read_all()`, then prints the number of CD events, the number of marks, the
lost-event interval, the duration (last timestamp minus first) and the mean
event rate. From the repository root:

```bash
cargo run --manifest-path docs/examples/Cargo.toml --release --bin count_events -- <recording.raw>
```

The output below is from `hand_spinner.raw`, one of six Prophesee sample
recordings that the SDK's conformance code names (`200_jets_at_200hz`,
`80_balls`, `hand_spinner`, `laser`, `pedestrians`, `sparklers`). The
repository does not ship these files. `fixtures.toml` at the repository root
lists the data derived from them, for example `out/hand_spinner.evcd`. The
repository does ship one small RAW file,
`crates/unievent-backend-genx320/fixtures/hand_wave2_slice.raw` (about
96 KiB), that the same command accepts. Its output is below the first one.

```text
events:       11965597
marks:        1
lost events:  Count { unit: Events, lo: 0, hi: None }
duration:     5.000 s
event rate:   2393128 ev/s
```

- `events` is `batch.len()`, the number of CD events.
- `marks` is `batch.marks().len()`. The decoder announces one clock epoch at
  its first time reference, and that is the one mark. The read delivered no
  triggers, no OTHERS words and no later clock epoch.
- `lost events` is the interval `[0, no upper bound]`. Nothing shows that an
  event was lost, and nothing shows that the file is complete. See
  [Loss ledger](loss-ledger.md#example-the-ledger-of-a-raw-file).
- `event rate` is events divided by duration, a mean over the whole
  recording.

Output for `hand_wave2_slice.raw`:

```text
events:       11269
marks:        1
lost events:  Count { unit: Events, lo: 0, hi: None }
duration:     0.016 s
event rate:   694802 ev/s
```

The slice lasts 16 ms, so its mean rate is lower than the one above. Its lost
interval starts at 5 because the file begins with 5 CD events that have no
time reference (see [Loss ledger](loss-ledger.md#example-the-ledger-of-a-raw-file)).
