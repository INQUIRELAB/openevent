# Loss ledger

Event cameras produce millions of events per second. Between the sensor
and your analysis, events can be lost at every stage: sensor overflow,
USB drops, corrupt packets, decoder rejects, filter exclusions. The loss
ledger accounts for the loss evidence it is given: what the reader, decoder
and capture path report. It does not see what you do downstream, so
exclusions made there reach the ledger only if you record them.

## What the ledger does not collect for you

Three kinds of counter live outside the ledger. Each has its own type:

| Where | Type | What it counts | Reaches a ledger |
|---|---|---|---|
| CD-only sinks such as `Each` and `AosBatch` | `Excluded`, read with `.excluded()` | `triggers`, `others` and `epochs` the sink received and did not pass to its callback | No |
| The filter (`unievent-filter-k`) | `Counts`, read with `Filter::counts()` | `admitted`, `kept`, and the four exclusions `outside_roi`, `masked`, `unsupported` and `unsupported_uncertain`. `excluded()` adds the four exclusions. `undeclared_resets` is a separate count and is not an exclusion | No |
| A representation call | `ReprReport` | `used`, `out_of_geometry` and `outside_window` | Only when you call `report.record(&mut ledger)` |

The ledger has a place for filter exclusions, `Stage::Filter` with
`Cause::IntentionalFilter`, but the filter crate never writes to a ledger.
If you want those events in the total, record them yourself with
[`record`](#recording-loss). Once recorded, they count in `events_lost()` like
any other loss.

`ReprReport::record` adds its two rejection counts at `Stage::Represent`:
`out_of_geometry` as `Cause::OutOfGeometry` and `outside_window` as
`Cause::OutsideTimeWindow`. Each count is exact. Used events add nothing.
The two counts are disjoint, but the ledger holds no evidence that proves
it, so `events_lost()` returns a bounded total, not necessarily their sum.
With 1 out-of-geometry and 2 outside-window events it returns `[2, 3]`.
Calling `record` twice for one report adds the counts twice.

## Count

A `Count` represents a quantity that may not be exactly known:

```rust,ignore
pub struct Count { /* private fields */ }

impl Count {
    pub const fn exact(unit: Unit, n: u64) -> Self;
    pub const fn at_least(unit: Unit, lo: u64) -> Self;
    pub const fn between(unit: Unit, lo: u64, hi: u64) -> Option<Self>;

    pub const fn unit(&self) -> Unit;
    pub const fn lo(&self) -> u64;
    pub const fn hi(&self) -> Option<u64>;  // None = unbounded
    pub const fn certainty(&self) -> Certainty;
}
```

The fields are private; read them through the accessors.

- `Count::exact(unit, n)`: exactly *n*.
- `Count::at_least(unit, lo)`: at least *lo*, upper bound unknown.
- `Count::between(unit, lo, hi)`: between *lo* and *hi* inclusive.
  Returns `None` when the bounds are not valid.
- `Count::at_least(unit, 0)`: `[0, None]`: some events may have been
  lost, but the count is completely unknown. There is no separate
  `unknown` constructor.

A count is an interval `[lo, hi]`. `lo` is the least the evidence proves.
`hi` is the most it allows, and `None` means the evidence sets no finite
limit. An unknown count is `[0, None]`, never zero. Only `[0, 0]` means
"certainly none lost."

### Certainty

| Variant | Meaning |
|---|---|
| `Exact` | `lo == hi` |
| `Bounded` | `lo < hi`, both finite |
| `Unknown` | `hi` is `None` |

### Unit

Counts are measured in: `Events`, `Words`, `Bytes`, `Frames`, `Packets`.

## Stage and Cause

Every loss record names **where** it happened (stage) and **why** (cause).

### Stage

| Stage | Where |
|---|---|
| `Capture` | Sensor or receiver, for example receiver discards and missing frame markers |
| `Transport` | Host queues and buffer pools between capture and decode |
| `Decode` | Byte stream to events: a wire-format decoder or a file reader |
| `Filter` | Intentional removal, such as a region of interest or a noise filter |
| `Represent` | Events a representation could not place (outside the geometry or the time window) |
| `Io` | File reading and writing |

### Cause

The `Cause` enum has 26 variants. The key ones for file reading:

| Cause | Meaning |
|---|---|
| `BeforeTimeBase` | Words with no time reference: before the stream's first time word |
| `ReservedWord` | A word of a reserved or unsupported type |
| `OutOfGeometry` | Pixel outside the declared sensor geometry |
| `InvalidVectorBase` | An EVT3 vector with no valid base, or a base too close to the right edge |
| `UnsupportedEventClass` | Events of a class the decoder or reader does not deliver: EVT3 exposure-measurement rows and AEDAT 4 trigger streams |
| `TruncatedStream` | Bytes at the end of the stream that never complete a word, a group or a record |
| `CorruptPacket` | A packet or chunk of a container file (AEDAT 4, HDF5) that failed to read, decompress or verify, or that the file's own index marks as unusable |
| `SensorTimeHole` | Sensor time skipped past one time-word period, as the RAW reader finds in an EVT2.1 file. Events may be missing in the gap, and their number is unknown |
| `CoverageGap` | A frame boundary the receiver cannot vouch for: frames may be missing there |
| `DeclaredStartupGap` | A startup boundary the device declared as possibly incomplete. Replaces `CoverageGap` for an eligible increasing startup boundary once a second observed frame confirms it. Requires a producer declaration (`Declaration::StartupBoundary`) |
| `Unknown` | A counter that should have explained the loss could not be read, or cannot exclude a loss |

The `Cause` enum is the full list of cause codes.

## DecodeCounters

Every decoder maintains a fixed set of 20 allocation-free counters. Some
apply to one format only; `x_beyond_width_events`, for example, is EVT3 only.
Examples:

- `bytes_in`, `truncated_bytes`
- `words_before_base`, `events_before_base`
- `reserved_words`, `unsupported_class_events`
- `out_of_range_words`, `out_of_range_events`
- `invalid_vector_words`, `invalid_vector_events`, `cut_vector_bits`
- `time_high_discrepancies`, `time_loops`, `time_high_jumps`
- `x_beyond_width_events`, `marker_mid_frame`, `marker_unresolved`
- `resync_jumps`, `resync_jump_us`

A file reader folds its decoder's counters into its ledger for you. To do it
yourself, call `LossLedger::add_decoder(&counters, evt3)`, where `evt3` says
whether the decoder was an EVT3 decoder. It records the losses at
`Stage::Decode` as disjoint records (see `record_disjoint` below) and adds the
`time_high_discrepancies` and `x_beyond_width_delivered` anomalies.

## LossLedger

The `LossLedger` is the full accounting structure:

```rust,ignore
let mut reader = RawReader::open("recording.raw")?;
let (batch, ledger) = reader.read_all()?;

let lost = ledger.events_lost();
println!("lost: {lost:?}");
```

### Recording loss

`record(stage, cause, words, bytes, events, offset)` adds one loss entry.
`words` and `bytes` are plain counts, `events` is a `Count`, and `offset`
is an `Option<u64>` for the first affected position in the stream. Records
with the same stage and cause, made in one branch, add into one incident.
The ledger stays small however long the run is.

```rust,ignore
use unievent_core::count::{Count, Unit};
use unievent_evidence::{Cause, LossLedger, Stage};

let mut ledger = LossLedger::new();
ledger.record(
    Stage::Decode,
    Cause::OutOfGeometry,
    0,
    0,
    Count::exact(Unit::Events, 5),
    None,
);
```

A ledger belongs to one **branch** of processing. The first branch, the
trunk, is capture and decode. `LossLedger::branch(BranchId)` opens a view for
another branch, such as a second decoder of the same bytes.

`record_disjoint` takes the same arguments. Use it from a stage that sets
each event of its input aside under at most one cause. A decoder does this,
because it classifies each word once, and so does a file reader, which
classifies each packet or record once. Aggregates built only from
`record_disjoint` calls form a partition of their branch: their exact counts
add up in `events_lost()`. The ledger cannot check this, so you guarantee it.
Two decoders that read the same bytes in one branch are not disjoint. A later
plain `record` of the same stage and cause makes that aggregate an ordinary
one again. Disjointness holds among the partition's aggregates only: an
ordinary record or a witness can still overlap any of them.

### Incidents and witnesses

Internally the ledger organizes losses into **incidents**. Each incident
has one or more **witnesses**. A witness is one record: its counts and,
when the stage can name them, its place in sequence numbers, sensor ticks or
a poll interval. Two witnesses may count the same events (for example a
corrupt-packet count and a lost-event count taken from the same packet).
`LossLedger::overlaps()` lists the pairs of incidents that may share events.

### events_lost()

Returns the total lost events as a `Count` interval. It is not a simple sum
of witnesses. `lo` adds only the lower bounds of witnesses that are proven to
hold different events, so witnesses that may share events do not add. `hi` is
the sum of every witness's upper bound, or `None` when one of them has no
finite bound or the sum does not fit in a `u64`. `lo` is the least the
evidence proves and `hi` is the most it allows.

### Persistence

The Rust `LossLedger::to_json()` returns a summary string: one record per
stage/cause aggregate, the anomaly list and the overlap pairs. The overlap
pairs name their incidents as descriptive identifiers
(`process:1/branch:0/incident:1`). The records do not preserve individual
incident, witness or span identities, so the JSON does not round-trip to a
full ledger. The full, identity-preserving persistence is Python's
`Ledger.to_json()`. Python's `summary_json()` calls the Rust summary
serializer and returns the same summary form.

### What the readers record

The RAW, DAT, AEDAT 4 and HDF5 readers each count what they find while
decoding. Their `read_all()` returns the ledger with the events. When you
decode into your own `Sink` with `next_chunk()` or `decode_all()`, call the
reader's `ledger()` method afterwards. It maps the reader's counters (for
example `AedatCounters`, `Hdf5Counters`, `DatCounters`) to ledger records. The
RAW and DAT readers add their end-of-file record only once they have read the
whole file. Archive recovery does not produce a ledger; see
[File formats](formats.md#archive-recovery).

Common reader losses:

| Reader | Typical ledger entries |
|---|---|
| RAW | `Io / Unknown` (the end of the file, see the example below), `Decode / BeforeTimeBase`, `Decode / ReservedWord`, `Decode / OutOfGeometry` (EVT2 with a geometry from the header, EVT2.1, EVT3 rows), `Decode / InvalidVectorBase` and `Decode / UnsupportedEventClass` (EVT3), `Decode / TruncatedStream` (partial last word), `Capture / SensorTimeHole` (EVT2.1) |
| DAT | `Io / Unknown` (the end of the file), `Io / TruncatedStream` (partial last record). Coordinates beyond the declared size are delivered and counted as the `out_of_geometry` anomaly, not as a loss |
| AEDAT 4 | `Decode / CorruptPacket` (failed packets and packets the table marks without timestamps), `Decode / OutOfGeometry` (negative coordinates), `Decode / UnsupportedEventClass` (triggers). For a file without a data table, which was not closed cleanly: `Io / TruncatedStream` (bytes after the last whole packet) and `Io / Unknown` (the end of the file) |
| HDF5 | `Decode / CorruptPacket` (chunks that failed or are missing), `Io / Unknown` (chunks stored past the dataset's extent). Trigger events in the file are not read and are not counted |

## Example: the ledger of a RAW file

Source: `docs/examples/src/loss_ledger.rs`. It opens a RAW file, reads it to
the end, and prints the lost-event interval and the whole ledger as JSON. From
the repository root:

```bash
cargo run --manifest-path docs/examples/Cargo.toml --release --bin loss_ledger -- <recording.raw>
```

The output below is from `hand_wave2_slice.raw`, the small EVT 2.1 fixture
shipped with the repository
(`crates/unievent-backend-genx320/fixtures/hand_wave2_slice.raw`). A clean
EVT2 file, such as `hand_spinner.raw` from the Prophesee sample set (which the
repository does not ship), produces a single `Io / Unknown` record with no
decode losses.

```text
events lost: Count { unit: Events, lo: 0, hi: None }
{"records":[{"stage":"Io","cause":"Unknown","frames":0,"packets":0,"words":0,"bytes":0,"events":0,"events_hi":null,"events_kind":"at_least","first_offset":98304}],"anomalies":[],"overlaps":[],"notes":[{"kind":"before_first_time_base","stage":"Decode","words":5,"events":[5,5]}]}
```

Read it like this:

- The ledger holds one record and one note. The note
  `before_first_time_base` is exact: 5 CD events came before the file's first
  time word. The acquisition begins at the first time word, so these events
  are not a loss, and `lo` is 0.
- `Io / Unknown` is the end-of-file witness. A RAW file has no end marker,
  and a file cut on a word boundary leaves no trace in its bytes. The reader
  cannot tell a complete file from one cut there, so it never reports a RAW
  file complete.
- The `Io / Unknown` record does not mean an I/O failure. The read succeeded.
  Its `first_offset` is 98,304: the payload bytes the reader consumed. The
  reader declares this position as `RawEof`, so it qualifies under
  `is_declared()`. Its event count is not exact zero, so the ledger is
  lossy, declared, not clean except declared.
- `lo: 0` (`"events":0` in the JSON) for the EOF record means no minimum
  number of missing events is established. `hi: None` (`"events_hi":null`)
  means no finite upper bound. The interval is "at least 0", not "0 lost". A
  zero here is only the lower bound.
- For an EVT2.1 file the record is also placed in sensor time, after the
  file's last time word. For an EVT2 or EVT3 file it has no time position.
- `anomalies` and `overlaps` are empty: the decoder found nothing odd.

## Live capture

A live capture keeps its books in two places, and they answer different
questions.

- **The capture ledger** accounts for events between the sensor and the
  published stream. The backend's capture decodes every frame where it lies
  and records what it finds. You read this ledger after End.
- **The session's lanes and health** account for packets after the source
  published them: seqs missing before admission, packets the session could not
  store, packets a lane missed. These never enter the ledger. See
  [Completion](completion.md) and [Live buffers](live-buffers.md).

### What the capture records

The GenX320 capture (`unievent_capture::Capture`, run by the GenX320 backend)
writes these records:

| Stage / cause | Unit | What it witnesses |
|---|---|---|
| `Transport / SequenceGap` | frames | Frames missing from the receiver's V4L2 sequence numbers, frames lost before the first dequeue included |
| `Capture / FrameGap` | frames | A driver timestamp gap of two or more frame periods, confirmed by a hole in sensor time (the Pi 5 receiver does not advance its sequence for frames it drops when no buffer is queued) |
| `Capture / BufferError` | frames | A buffer the driver flagged with an error. The frame is withheld whole, never decoded. Events unknown |
| `Capture / InvalidLength` | frames | A buffer whose `bytesused` disagrees with the bytes delivered |
| `Capture / MissingFrameMarker` | frames | A buffer without the EVT 2.1 end-of-frame marker |
| `Capture / CoverageGap` | frames | A frame boundary the receiver cannot vouch for, with no sequence gap counting it, or a reset of the sequence numbers. Frames may be missing there. Events unknown. The first frame boundary of a boot is `Capture / DeclaredStartupGap` when the device declares its startup as possibly incomplete (see above) |
| `Capture / SensorTimeHole` | events | A hole in sensor time that no frame gap or injected drop explains. Events unknown |
| `Capture / ReceiverDiscard` | packets | The Pi 5 receiver's CSI-2 discard counters, when they are read |
| `Capture / Unknown` | | A receiver counter that was unreadable, saturated, or read too far apart to exclude a wrap |
| `Transport / QueueOverflow` | events | A host-side drop injected for testing (`Injection::drop_frame`) |
| `Capture / SourceError`, `Io / WriteError` | | A source error or a recording write failure that ended the run |
| `Decode / ...` | words, events | The decoder's losses, as for a RAW file: words before a time base, reserved words, out-of-geometry words, frames cut at a marker inside them (`MarkerMidFrame`, `MarkerUnresolved`) |

Anomalies: `sensor_time_jumps` and `sensor_time_jump_us` (TIME_HIGH stepping
past its 64 µs unit; the sensor repeats TIME_HIGH every 16 µs), and
`marker_cut_overlaps_hole` when a marker cut and a sensor-time hole may witness
the same missing data.

After a gap the decoder drops the words before the next TIME_HIGH and counts
them as `Decode / BeforeTimeBase`. It never places them at a time from before
the gap.

The first frame boundary of a boot is a `DeclaredStartupGap` when the device
declares that its startup boundary may be incomplete
(`SourceGuarantees::startup_continuous` is false) and a second observed frame
confirms the boundary. The V4L2 GenX320 device makes this declaration, so a
live ledger holds that record whenever the first boundary was observed this
way, and is then not strictly clean (`is_clean()` is false). It qualifies as
[clean except declared](completion.md#clean-except-declared)
(`is_clean_except_declared()`) when the only incidents carry valid producer
declarations, each counts exactly zero lost events, and no anomaly or
undeclared loss was recorded.

### What the stream itself announces

The ledger is built at End. While the stream runs, the backend publishes its
frame-level accounting as cumulative counter readings in the packets, so any
consumer can follow it:

| Counter id | Name | Cause code | Unit |
|---|---|---|---|
| 1 | `SEQUENCE_GAP` | `SEQUENCE_GAP` | frames |
| 2 | `TIME_BASE_BREAKS` | `DISCONTINUITY` | frames |
| 3 | `WITHHELD_BYTES` | `WITHHELD` | bytes |
| 4 | `TIME_BASE_DOUBTS` | `POSSIBLE_DISCONTINUITY` | frames |

With the receiver's counters attached (`Genx320::with_receiver_from`), a fifth,
`RECEIVER_DISCARDS`, counts packets. `WITHHELD_BYTES` counts bytes the backend
received and did not publish that may be the sensor's; End's tail is uncertain
up to that count. See [Cause codes](../reference/cause-codes.md).

### Building the ledger

`Genx320::accounts()` returns a shared slot that holds the decoder and the
accounting as they stood at the last End. `Genx320::boot_accounts()` keeps
them for each of the latest 64 boots of a supervised session; older boots are
folded into totals. Build the ledger with `unievent_capture::build_ledger`, and
add the receiver counters with `add_csi2` when you read them (the CLI does).

### Example: a frame lost by the receiver

Source: `docs/examples/src/loss_ledger_1.rs`. It runs the GenX320 backend over
its fake device, as in [Completion](completion.md#example-a-live-source-that-cannot-say-complete),
but the device skips frame 10 and its sequence number. The program polls the
backend directly, keeps the last reading of each counter, and builds the ledger
at End.

```rust,ignore
{{#include ../../examples/src/loss_ledger_1.rs}}
```

```bash
cargo run --manifest-path docs/examples/Cargo.toml --release --bin loss_ledger_1
```

Output:

```text
End tail: Uncertain(Count { unit: Bytes, lo: 0, hi: Some(1584) })
counter 1 (Frames): Some(1)
counter 2 (Frames): Some(1)
counter 3 (Bytes): Some(1584)
counter 4 (Frames): Some(1)
events lost: Count { unit: Events, lo: 13, hi: None }
clean: false
{"records":[{"stage":"Transport","cause":"SequenceGap","frames":1,"packets":0,"words":0,"bytes":0,"events":0,"events_hi":null,"events_kind":"at_least","first_offset":null},{"stage":"Capture","cause":"DeclaredStartupGap","frames":1,"packets":0,"words":0,"bytes":0,"events":0,"events_hi":null,"events_kind":"at_least","first_offset":null},{"stage":"Capture","cause":"SensorTimeHole","frames":0,"packets":0,"words":0,"bytes":0,"events":0,"events_hi":null,"events_kind":"at_least","first_offset":null},{"stage":"Decode","cause":"BeforeTimeBase","frames":0,"packets":0,"words":13,"bytes":0,"events":13,"events_hi":13,"events_kind":"exact","first_offset":null}],"anomalies":[{"stage":"Capture","name":"sensor_time_jumps","count":1},{"stage":"Capture","name":"sensor_time_jump_us","count":64}],"overlaps":[["process:1/branch:0/incident:3","process:1/branch:0/incident:5"],["process:1/branch:0/incident:4","process:1/branch:0/incident:5"],["process:1/branch:0/incident:4","process:1/branch:0/incident:6"],["process:1/branch:0/incident:4","process:1/branch:0/incident:7"],["process:1/branch:0/incident:5","process:1/branch:0/incident:6"],["process:1/branch:0/incident:5","process:1/branch:0/incident:7"]]}
```

Read it like this:

- The stream announced the loss as it happened: one frame missing from the
  sequence (counter 1), one frame decoded from a cleared time base (counter 2),
  and one doubted boundary (counter 4, the first frame).
- `Transport / SequenceGap` is the lost frame. Its event count is `[0, None]`:
  the receiver says a frame is missing, not how many events it held.
- `Capture / DeclaredStartupGap` is the first frame boundary. The device
  declared its startup boundary as possibly incomplete
  (`startup_continuous: false`), and the second observed frame confirmed the
  boundary.
- `Decode / BeforeTimeBase` holds 13 exact events: the 5 the fixture holds
  before its first time word, and 8 that came after the gap before the next
  TIME_HIGH. Without the gap the same run records 5.
- `Capture / SensorTimeHole` and the two anomalies are the sensor clock's own
  witness of the gap: a TIME_HIGH step of 64 µs past its unit.
- `overlaps` lists the pairs of incidents that may count the same missing
  events, using descriptive identifiers (`process:1/branch:0/incident:N`), so
  `events_lost()` does not add them: its lower bound is the 13 exact events,
  and its upper bound is unknown.
- End is uncertain up to 1,584 bytes: 8 withheld bytes for each of the 198
  frames published.

On the real camera, the recorded 10 s `event-vision-sdk bench` run on a Raspberry Pi 5
with the GenX320 (2026-10-21, a pre-release build with clearing off)
captured 2,203 frames with no sequence gap. Its ledger held two kinds of
record: the first boundary as `Capture / DeclaredStartupGap`, and
`Decode / MarkerUnresolved` with 3,056 bytes in 128 frames whose end the
decoder could not judge.
