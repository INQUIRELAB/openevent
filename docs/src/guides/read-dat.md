# Reading DAT files

DAT is a legacy Prophesee file of already-decoded events. It is not an EVT
stream: a text header is followed by fixed-size 8-byte records.

## Format layout

A DAT file has:
1. A text header (`% key value` lines).
2. A 2-byte prefix: type byte + size byte (always 8).
3. A sequence of 64-bit little-endian records.

The type byte applies to the whole file. It selects one of two kinds of
record:

| Type byte | Kind | Bit layout |
|---|---|---|
| 0x00 | `Event2d` (CD) | `ts[31:0]`, `x[45:32]`, `y[59:46]`, `p[63:60]` |
| 0x0C | CD | `ts[31:0]`, `x[45:32]`, `y[59:46]`, `p[63:60]` |
| 0x0E | Trigger | `ts[31:0]`, `p[35:32]`, `id[63:58]` |

Timestamps are the stored 32-bit microsecond counter. The reader does not
shift or unwrap them. A recording longer than about 71 minutes 35 seconds
(2^32 us) shows a backward step in the timestamp, counted as
`time_regressions`.

## Open and read

```rust,ignore
use unievent_raw::dat::DatReader;

let mut reader = DatReader::open("recording.dat")?;
let (batch, ledger) = reader.read_all()?;
println!("{} events", batch.len());
```

`DatReader::open` parses the header, verifies the type/size prefix and
detects the record kind. A missing `Version` header field is accepted; a
present one must equal `"2"`. The record size must be 8, and the type byte
must be one of the three in the table. A different `Version`, record size or
type byte is refused with `RawError::UnsupportedFormat`.

A trigger file (type byte `0x0E`) delivers its records as triggers. They are
stored in `batch.marks()`, and `batch.len()` stays 0.

The sensor size comes from the header's `Width` and `Height` lines.
`reader.geometry()` returns it, or 16384 x 16384 (the full 14-bit address
space) when the header has no size.

## Streaming

For large files, read in chunks and clear the batch after each chunk, so
memory stays bounded. Open a new reader; one that has already run
`read_all()` is at the end of the file.

```rust,ignore
use unievent_raw::dat::DatReader;
use unievent_stream::{EventBatch, SoaSink};

let mut reader = DatReader::open("recording.dat")?;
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

Each `next_chunk` call reads up to one chunk (256 KiB by default, a whole
number of records) and appends its events to the sink. A call that reaches
the end of the file returns `true` if it decoded at least one record; the
next call returns `false`. The sink borrows the batch for one call only. Process the
batch after every call, then clear it.

## DatCounters

The reader tracks:

- `records`: total records decoded
- `polarity_not_binary`: CD events with polarity outside {0, 1}; they are
  delivered unchanged. Trigger polarity is converted to a boolean (`p != 0`)
  and does not increment this counter
- `out_of_geometry`: coordinates beyond the declared sensor size (counted
  only when the header declares `Width` and `Height`); the events are
  delivered
- `time_regressions`: backward timestamp steps
- `truncated_bytes`: leftover bytes at EOF that don't form a full record

## Ledger entries

The reader drops no event. A CD record with a pixel outside the header's
size, a polarity other than 0 or 1, or a timestamp that steps back is
delivered and counted. Those three counters go into the ledger as anomalies, not as
losses. The loss records are:

| Record | When | Count |
|---|---|---|
| `Io / TruncatedStream` | Leftover bytes at the end of the file (`truncated_bytes`) | Exactly 1 event: the leftover bytes are one cut record |
| `Io / Unknown` | The end of the file, once the whole file has been read | At least 0 events, no upper bound |

A file cut on a record boundary leaves no trace in its bytes. The reader
therefore cannot tell a complete file from a truncated one, and it records the
end of every file it reads as an `Io / Unknown` loss of unknown events. The
record does not mean an I/O error happened. For its count, `lo: 0` means no
minimum number of missing events is established, and `hi: None` means no
finite upper bound is established.

Unlike RAW, DAT attaches no producer declaration to its EOF incident. After
a complete read, both `is_clean()` and `is_clean_except_declared()` are false,
even when decoding found no malformed records. See
[Completion](../concepts/completion.md#clean).

## Writing DAT

`write_dat()` encodes CD events into the DAT format:

```rust,ignore
pub fn write_dat(path: impl AsRef<Path>, events: &EventSlice, date: &str) -> Result<u64, RawError>
```

This snippet writes the events of the RAW file in the repository to a DAT
file:

```rust,ignore
use unievent_raw::{dat::write_dat, RawReader};

let path = "crates/unievent-backend-genx320/fixtures/hand_wave2_slice.raw";
let (batch, _ledger) = RawReader::open(path)?.read_all()?;
let n = write_dat("hand_wave2_slice.dat", &batch.as_slice(), "2026-10-20")?;
```

The geometry comes from the slice, and `date` is written to the header's
`Date` line. The function returns the number of event bytes written (8 per
event). The x and y fields hold 14 bits each. A coordinate above 16,383, a
time outside 0 to 2^32 - 1 µs or a polarity other than 0 or 1 is rejected with `RawError::Encode` before the file
is created, not silently truncated.

## Full example

Source: `docs/examples/src/read_dat.rs`

```rust,ignore
{{#include ../../examples/src/read_dat.rs}}
```

Run it from the repository root:

```bash
cargo run --manifest-path docs/examples/Cargo.toml --release --bin read_dat -- <recording.dat>
```

The output below comes from `spinner.dat`, the DAT sample that Prophesee
publishes and the SDK tests read (see `fixtures.toml` in the repository root).

**Output** (`spinner.dat`):

```text
geometry: 640x480
events:   54165303
lost:     Count { unit: Events, lo: 0, hi: None }
t range:  0 .. 5002329 us
```

The `lost` line is the end-of-file record: no event was proven lost, and the
upper bound stays open.

### A DAT file from the repository

The repository contains no DAT file, but you can write one from the RAW file
it ships. The first command below uses the Python package (see
[Installing the Python package](python-install.md)). It reads
`hand_wave2_slice.raw` and writes its events to `hand_wave2_slice.dat` in the
current folder. The second command reads that file:

```bash
python -c "import event_vision_sdk; event_vision_sdk.write_dat('hand_wave2_slice.dat', event_vision_sdk.read('crates/unievent-backend-genx320/fixtures/hand_wave2_slice.raw'))"
cargo run --manifest-path docs/examples/Cargo.toml --release --bin read_dat -- hand_wave2_slice.dat
```

**Output** (`hand_wave2_slice.dat`):

```text
geometry: 320x320
events:   11269
lost:     Count { unit: Events, lo: 0, hi: None }
t range:  0 .. 16219 us
```

The DAT file holds the 11 269 events that the RAW reader delivered, 8 bytes
each. The 5 events that the RAW file's ledger counts as lost were not
delivered, so they are not in the DAT file. Its `lost` line is the end-of-file
record only. The Rust snippet in [Writing DAT](#writing-dat) writes the same
records.

## Edge cases: triggers, timestamp wrap, truncated records

Source: `docs/examples/src/read_dat_2.rs`

```rust,ignore
{{#include ../../examples/src/read_dat_2.rs}}
```

Run it from the repository root:

```bash
cargo run --manifest-path docs/examples/Cargo.toml --release --bin read_dat_2
```

The program builds three synthetic DAT files in memory and reads each.

**A trigger file** (type byte `0x0E`): three trigger records on two channels.
The reader delivers them as marks, not CD events, so `batch.len()` is 0 and
`batch.marks()` holds the triggers (plus the clock epoch).

```text
=== Trigger file ===
kind:   Trigger
events: 0
marks:  4
  Placed { row: 0, mark: Epoch { t: 1000, epoch: ClockEpoch { id: ClockEpochId(1), tick_hz: 1000000, opening: Start } } }
  Placed { row: 0, mark: Trigger { t: 1000, id: 0, value: true } }
  Placed { row: 0, mark: Trigger { t: 2000, id: 0, value: false } }
  Placed { row: 0, mark: Trigger { t: 3000, id: 1, value: true } }
lost:   Count { unit: Events, lo: 0, hi: None }
DatCounters { records: 3, polarity_not_binary: 0, out_of_geometry: 0, time_regressions: 0, reserved_bits: 0, truncated_bytes: 0 }
```

**Timestamp wrap**: three CD records whose timestamps cross the 32-bit
boundary (~71 min 35 s). The third record's timestamp is smaller than the
second's by more than 2^31, so it reads as a wrap, not a `time_regressions`.

```text
=== Timestamp wrap ===
events:           3
t values:         [4294967290, 4294967295, 5]
time_regressions: 0
DatCounters { records: 3, polarity_not_binary: 0, out_of_geometry: 0, time_regressions: 0, reserved_bits: 0, truncated_bytes: 0 }
```

**Truncated record**: one whole CD record followed by 3 leftover bytes. The
reader delivers the one record and counts the leftover bytes. The ledger has
two `Io` records: one for the truncated bytes, exactly 1 event, and the
standard end-of-file record.

```text
=== Truncated record ===
events:         1
truncated_bytes: 3
DatCounters { records: 1, polarity_not_binary: 0, out_of_geometry: 0, time_regressions: 0, reserved_bits: 0, truncated_bytes: 3 }
lost:           Count { unit: Events, lo: 1, hi: None }
  Io / TruncatedStream: Count { unit: Events, lo: 1, hi: Some(1) }
  Io / Unknown: Count { unit: Events, lo: 0, hi: None }
```
