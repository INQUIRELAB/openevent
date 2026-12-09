# Reading AEDAT 4 files

AEDAT 4.0 is the recording format of iniVation's event-camera software. It
uses flatbuffers (a binary serialization format) for structure and supports
LZ4 or Zstd compression. A file can hold several streams: events, frames, IMU
(motion sensor) samples and triggers. The reader decodes event streams only.
It lists the other streams, and it counts the events of trigger streams in the
ledger without delivering them.

## File layout

1. **Magic:** 14 bytes (`#!AER-DAT4.0\r\n`).
2. **IOHeader:** `u32` size, then a flatbuffer containing compression mode,
   data-table position and an XML info node.
3. **Packets:** each has `i32` stream ID, `i32` body size, then a
   compressed or raw flatbuffer body.
4. **Data table:** at the data-table position, up to the end of the file, a
   list of every packet. The position is -1 when the recording was not closed
   cleanly. There is then no table, and the reader finds the packets by
   scanning the file.

Event packets (EVTS type) hold vectors of 16-byte structs:

```text
t: i64, x: i16, y: i16, polarity: u8, [3 bytes pad]
```

## Open and read

```rust,ignore
use unievent_aedat::Aedat4Reader;

let mut reader = Aedat4Reader::open("recording.aedat4")?;
let (batch, ledger) = reader.read_all(None)?;
println!("{} events", batch.len());
```

Pass `None` for the stream name to use `event_stream(None)`, which selects
the only EVTS stream automatically. If the file has multiple EVTS streams,
`None` returns `AedatError::AmbiguousEventStream`; pass the name:

```rust,ignore
let (batch, ledger) = reader.read_all(Some("events"))?;
```

## Stream information

List available streams (the `streams` field is public):

```rust,ignore
for info in &reader.streams {
    println!("{}: type_id={}, source={}", info.name, info.type_id, info.source);
}
```

`StreamInfo` fields: `id`, `name`, `type_id`, `size`, `source`.

## Compression

The reader handles all five modes transparently:

| Variant | Algorithm |
|---|---|
| `None` | Uncompressed |
| `Lz4` | LZ4 standard |
| `Lz4High` | LZ4 high compression |
| `Zstd` | Zstandard standard |
| `ZstdHigh` | Zstandard high compression |

## Decoding methods

`name` is an `Option<&str>`, as in `read_all(None)` above.

- `read_all(name)`: one-shot, returns `(EventBatch, LossLedger)`.
- `decode_all(name, &mut sink)`: pushes the selected event stream through a
  sink.
- `decode_stream(&StreamInfo, &mut sink)`: decodes one stream.
- `decode_packet(index, &StreamInfo, &mut sink)`: decodes one packet,
  addressed by its index. Call it for index 0 first, then upward in order, so
  that the stream's accounting is complete.
- `decode_stream_parallel(&StreamInfo, &mut sink, workers)`: decodes a
  stream on up to `workers` threads (at most 64).

`decode_stream` takes the stream by reference, but `event_stream` borrows the
reader. Clone the `StreamInfo` before you call a method that borrows the
reader mutably:

```rust,ignore
use unievent_core::Geometry;
use unievent_stream::{EventBatch, SoaSink};

let selected = reader.event_stream(None)?.clone();
let mut batch = EventBatch::new(selected.size.unwrap_or(Geometry::new(1 << 15, 1 << 15)));
let mut sink = SoaSink::new(&mut batch);
reader.decode_stream(&selected, &mut sink)?;
let ledger = reader.ledger();
```

`decode_stream` returns no ledger, so call `reader.ledger()` after it.

## AedatCounters

The reader tracks:

- `packets`: event packets processed; `events`: events delivered
- `bad_packets`: packets that failed to read, decompress or verify
- `lost_events`: events in bad packets, per the data table
- `dropped_negative_coord`: events with negative x or y; they are dropped
  because the coordinates cannot be stored as `u16`
- `out_of_geometry`: coordinates beyond sensor dimensions (delivered); counted
  only when the stream declares its size
- `polarity_not_binary`: polarity outside {0, 1}; the event is delivered as
  polarity 1
- `truncated_bytes`: bytes after the last whole packet in a file without a
  data table
- `untimed_packets`, `untimed_elements`: data-table entries of the selected
  event stream with no timestamp, and the event count the table gives them;
  the reader skips them
- `trigger_packets`, `trigger_events`: trigger data, not delivered
- `bad_packets_unknown_count`, `untimed_unknown_count`,
  `trigger_unknown_count`: how many of those packets have no known event
  count
- `element_count_mismatch`, `negative_element_count`: table counts that
  disagree with the packet, and table entries with a negative count (treated
  as unknown)
- `lz4_zero_offsets`: LZ4-compressed packets that contain zero-offset
  matches (forbidden by the LZ4 format but decoded as zero bytes for
  compatibility)
- `time_regressions`: events whose timestamp is earlier than the event
  before it in the selected stream (AEDAT4 time never wraps, and the
  publisher writes events in time order); they are delivered. Declared trigger streams do
  not disable this check. A verified `TIMESTAMP_RESET` trigger from the same nonempty
  `info/source` starts a new comparison interval at its packet position; other triggers
  do not affect event order. Reset-bearing traversals run on the calling thread so the
  boundary stays in table order. Independently buffered triggers do not establish a
  boundary inside an event packet; the reader grants no allowance for a later descent

## Ledger entries

| Record | Source | Count |
|---|---|---|
| `Decode / CorruptPacket` | Bad packets and untimed packets | The events the data table gives those packets. Exact when every count is known. If any packet has no usable count, the count is at least the known sum, with no upper bound |
| `Decode / OutOfGeometry` | Events with a negative coordinate, dropped | Exact |
| `Decode / UnsupportedEventClass` | Events in trigger streams, not delivered | Exact when every trigger packet could be counted. Otherwise at least the counted events, with no upper bound |
| `Io / TruncatedStream` | Bytes after the last whole packet, in a file without a data table | At least 0 events, with no upper bound |
| `Io / Unknown` | The end of a file without a data table | At least 0 events, with no upper bound |
| `Decode / TimestampRegression` | Any `time_regressions`: the stream's time went backward, as a replayed, stale or reordered packet does | At least 0 events, with no upper bound. The events stay delivered |

The first three records are disjoint: each event is counted under at most one
cause, so their exact counts add. The two `Io` records apply only to a file
without a data table. Such a file may have been cut at a packet boundary,
which leaves no trace in its bytes.

Events with nonnegative coordinates beyond sensor dimensions, non-binary
polarity and table counts that disagree with the packets are anomalies and
delivered. Events with a negative coordinate are dropped and recorded as
`Decode / OutOfGeometry` loss.

The reader opens one clock epoch (microsecond, `Opening::Start`) before
the first event.

## Reading the loss figure

The output below reports `lo: 101, hi: Some(101)`: exactly 101 events lost.
Two facts about the code explain why the figure is exact.

- `hi` is the sum of the upper bounds of all records. A file without a data
  table adds an `Io / Unknown` record with no upper bound, and a packet
  with no known event count leaves its own record without an upper bound. So
  a finite `hi` means this file has a data table and every count in the total
  was known.
- The first three records in the table are disjoint, so their exact counts
  add to the total.

The example prints only the total. To see how the total splits, add these
lines after the `read_all` call. They print the counters and the records of
the ledger:

```rust,ignore
println!("{:?}", reader.counters);
for r in ledger.records() {
    println!("{:?} / {:?}: {:?}", r.stage, r.cause, r.events);
}
```

For `sample_data.aedat4` they print:

```text
AedatCounters { packets: 144, events: 9193, bad_packets: 0, lost_events: 0, bad_packets_unknown_count: 0, dropped_negative_coord: 0, out_of_geometry: 0, polarity_not_binary: 0, truncated_bytes: 0, untimed_packets: 0, untimed_elements: 0, untimed_unknown_count: 0, trigger_packets: 76, trigger_events: 101, trigger_unknown_count: 0, element_count_mismatch: 0, negative_element_count: 0, lz4_zero_offsets: 0, time_regressions: 0 }
Decode / UnsupportedEventClass: Count { unit: Events, lo: 101, hi: Some(101) }
```

All 101 lost events are trigger events. The file has 76 trigger packets that
hold 101 trigger events, and the reader does not deliver them. It counts them
under `Decode / UnsupportedEventClass`. No packet was bad or untimed and no
coordinate was negative, so the ledger holds no other record. Every trigger
packet had a known event count, so the figure is exact.

## Parallel decoding

`read_all` decodes in parallel when the selected stream has at least 16
packets and at least 1 MiB of stored packet data. It starts one thread per
MiB stored, at most the available CPU cores and at most 64. A stream that
stores exactly 1 MiB uses one thread. `decode_stream_parallel` decodes on a
given thread count (clamped to 1–64). Delivery and accounting follow the
packet order (the order of the data table, or the file order when there is
no table).

## Full example

Source: `docs/examples/src/read_aedat4.rs`

```rust,ignore
{{#include ../../examples/src/read_aedat4.rs}}
```

Run it from the repository root:

```bash
cargo run --manifest-path docs/examples/Cargo.toml --release --bin read_aedat4 -- <recording.aedat4>
```

The output below comes from `sample_data.aedat4`, an iniVation sample that the
SDK tests read (see `fixtures.toml` in the repository root). For a file that
is in the repository, use `crates/unievent-aedat/fixtures/sample_small.aedat4`,
a three-event slice of an AEDAT 4 sample. Its output is below the first one.

**Output** (`sample_data.aedat4`):

```text
streams:
  events: type_id=EVTS
  frames: type_id=FRME
  imu: type_id=IMUS
  triggers: type_id=TRIG
events:   9193
geometry: 346x260
lost:     Count { unit: Events, lo: 101, hi: Some(101) }
t range:  1663249605734020 .. 1663249609547839 us
```

**Output** (`sample_small.aedat4`):

```text
streams:
  events: type_id=EVTS
events:   3
geometry: 640x480
lost:     Count { unit: Events, lo: 0, hi: Some(0) }
t range:  0 .. 0 us
```

## Edge cases: ambiguous streams, damaged packets, missing table

Source: `docs/examples/src/read_aedat4_2.rs`

```rust,ignore
{{#include ../../examples/src/read_aedat4_2.rs}}
```

Run it from the repository root:

```bash
cargo run --manifest-path docs/examples/Cargo.toml --release --bin read_aedat4_2
```

The program builds synthetic AEDAT 4 files in memory (the flatbuffer
construction is inlined because the SDK's test builders are not public) and
reads each.

**Ambiguous event stream**: a file with two EVTS streams (`left` and `right`).
`read_all(None)` returns `AmbiguousEventStream` because it cannot choose.
Passing the name selects one.

```text
=== Ambiguous event stream ===
AmbiguousEventStream: ["left", "right"]
selecting "left":
events (left): 1
lost:          Count { unit: Events, lo: 0, hi: Some(0) }
```

**Damaged packet**: one good event packet and one whose body is garbage. The
reader delivers the 2 events from the good packet and records the 3 events of
the bad packet as `Decode / CorruptPacket` loss. The loss figure is exact
because the data table knows the element count of every packet.

```text
=== Damaged packet ===
events:     2
lost:       Count { unit: Events, lo: 3, hi: Some(3) }
AedatCounters { packets: 2, events: 2, bad_packets: 1, lost_events: 3, bad_packets_unknown_count: 0, dropped_negative_coord: 0, out_of_geometry: 0, polarity_not_binary: 0, truncated_bytes: 0, truncated_at: None, missing_table_at: None, untimed_packets: 0, untimed_elements: 0, untimed_unknown_count: 0, trigger_packets: 0, trigger_events: 0, trigger_unknown_count: 0, element_count_mismatch: 0, negative_element_count: 0, lz4_zero_offsets: 0, time_regressions: 0, first: [Some((531, 571, 2)), None, None, None, None, None, None] }
  Decode / CorruptPacket: Count { unit: Events, lo: 3, hi: Some(3) }
```

**Missing data table**: `dataTablePosition` is -1 (the recording was not
closed). The reader finds the packets by scanning the file. Without a table it
cannot tell whether data was lost after the last packet, so the loss has no
upper bound.

```text
=== Missing data table ===
events:     2
lost:       Count { unit: Events, lo: 0, hi: None }
AedatCounters { packets: 2, events: 2, bad_packets: 0, lost_events: 0, bad_packets_unknown_count: 0, dropped_negative_coord: 0, out_of_geometry: 0, polarity_not_binary: 0, truncated_bytes: 0, truncated_at: None, missing_table_at: None, untimed_packets: 0, untimed_elements: 0, untimed_unknown_count: 0, trigger_packets: 0, trigger_events: 0, trigger_unknown_count: 0, element_count_mismatch: 0, negative_element_count: 0, lz4_zero_offsets: 0, time_regressions: 0, first: [None, None, None, None, None, None, None] }
  Io / Unknown: Count { unit: Events, lo: 0, hi: None }
```

**Open errors**: asking for a stream the file does not hold returns
`NoEventStream`, and a header that names an unknown compression type is
refused at open with `Unsupported`.

```text
=== Open errors ===
stream "middle":   NoEventStream
compression 9:     Unsupported("compression type 9")
```
