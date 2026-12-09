# File formats

The SDK reads four recording formats made by different camera vendors and
tools, and it has its own archive format. Each wraps a different wire
encoding or record layout.

## Wire encodings

Events travel over USB or sit in files as compact binary words. The SDK
decodes three Prophesee wire encodings:

| Encoding | Word size | Notes |
|---|---|---|
| **EVT2** | 4 bytes | Little-endian. One word per event, with separate time words |
| **EVT2.1** | 8 bytes | Typed words with fields and masks. One word carries up to 32 events of a row. Transport framing is separate |
| **EVT3** | 2 bytes | Stateful words. Row, vector-base and time words set state that later words use |

Each word carries a type tag and packed fields. The SDK's push decoders
(`unievent-evt`) consume raw bytes and emit events through a `Sink`.
The tick rate for all EVT formats is 1 MHz (`EVT_TICK_HZ = 1_000_000`).

Wire decoders are allocation-free and `no_std`-compatible.

## Container formats

### RAW

Prophesee's native recording format.

- **Layout:** text header (`% key value` lines; a `% end` line is accepted but
  not required) followed by an EVT byte stream.
- **Reader:** `RawReader` (`unievent-raw`).
- **Wire formats:** EVT2, EVT2.1, EVT3 (detected from the header).
  `endianness=legacy` is supported for EVT2.1.
- **Streaming:** chunked via `next_chunk()` with a `Sink`.
- **One-shot:** `read_all()` returns `(EventBatch, LossLedger)`.
- **Geometry:** from the header `format` line with inline params
  (`;height=N;width=N`), else from the `geometry` line (`WxH`), else from a
  `system_ID` table that applies only when no header line names an integrator
  other than `Prophesee`. With no geometry from any source the reader uses
  2048 x 2048. A standalone `Width` or `Height` line is not read. See
  [RAW, DAT and EVCD formats](../reference/formats/raw-dat-evcd.md).

Every RAW file ends with an uncertain loss: since the stream can be cut
on any word boundary with no end marker, the reader records an
`Io / Unknown` loss of unknown count once it has read the whole file.

### DAT

Prophesee's legacy decoded-event format.

- **Layout:** text header, then a 2-byte type/size prefix (`type`, `size=8`)
  followed by 64-bit little-endian records. The type byte applies to every
  record in the file, so a file holds either CD records or trigger records.
- **Reader:** `DatReader` (`unievent-raw`).
- **CD records** (type 0x00 or 0x0C): `ts[31:0]`, `x[45:32]`, `y[59:46]`, `p[63:60]`.
- **Trigger records** (type 0x0E): `ts[31:0]`, `p[35:32]`, `id[63:58]`.
- **Timestamps:** 32-bit counter that wraps at ~71 minutes. The reader does
  not unwrap it. A backward step of less than 2^31 us counts as a
  `time_regressions` anomaly and a `TimestampRegression` loss record; a wrap
  is not counted.
- **Geometry:** from the `Width` and `Height` header lines, when both are
  present and both parse as `u16`; otherwise 16384 x 16384.
- **Streaming:** `next_chunk()` or `decode_all()` with a `Sink`, or
  `read_all()`.

### AEDAT 4

iniVation's event-camera recording format.

- **Layout:** 14-byte magic (`#!AER-DAT4.0\r\n`), `u32` size, an IOHeader
  flatbuffer (compression mode, data-table position, XML info node), then a
  sequence of packets.
- **Reader:** `Aedat4Reader` (`unievent-aedat`).
- **Packets:** `i32` stream ID, `i32` size, then a compressed or raw flatbuffer
  body. Event packets hold 16-byte structs: `t:i64, x:i16, y:i16, polarity:u8`
  and 3 bytes of padding.
- **Compression:** None, Lz4, Lz4High, Zstd, ZstdHigh. The mode in the file
  header applies to every packet.
- **Stream selection:** `event_stream(Some(name))` picks the EVTS stream with
  that name, and `event_stream(None)` picks the only one.
  `AmbiguousEventStream` if the caller supplies no name and multiple EVTS
  streams exist.
- **Streams decoded:** only the selected event stream. IMU, frame and other
  streams are not decoded. The events of trigger streams are counted as lost.
- **Files not closed cleanly:** such a file has no data table. The reader scans
  the packets in file order, and its ledger ends with an `Io / Unknown` loss.
- **Parallel decoding:** on a machine with more than one CPU, `read_all()`
  decodes with up to one thread per core (at most one per stored MiB of the
  selected stream, capped at 64) when the stream has at least 16 packets
  totaling at least 1 MiB. `with_workers` sets an explicit count.
  `decode_stream_parallel(stream, sink, workers)` asks for it directly.

### HDF5 / ECF

Prophesee's HDF5-based format with a custom compression codec.

- **Layout:** standard HDF5 container with `/CD/events` compound dataset
  (`{x:u16, y:u16, p:i16, t:i64}`), chunked, with ECF filter
  (ID `0x8ECF`).
- **Reader:** `Hdf5Reader` (`unievent-hdf5`). No `libhdf5` dependency; the
  reader parses HDF5 structure directly. It accepts only the classic layout
  that libhdf5 writes by default and refuses any other with
  `H5Error::Unsupported`. It reads `/CD/events` only. Trigger events at
  `/EXT_TRIGGER/events` are not decoded; the ledger counts them lost as
  `Decode / UnsupportedEventClass`.
- **ECF codec:** lossless, decoded per chunk. A chunk starts with a header
  that gives the event count and selects the layout of the rest. Timestamps
  are stored as run lengths of small time steps. The coordinates and
  polarity follow in one of three layouts: all three packed together, y as
  run lengths with x and polarity packed, or y as run lengths with x masks
  and polarity run lengths.
- **Geometry:** from root attribute `geometry` (`"WxH"` string); otherwise
  32768 x 32768.
- **Parallel decoding:** on a machine with more than one CPU, `read_all()`
  decodes with up to 4 threads when the dataset has at least 16 chunks and at
  least 65,536 events. `decode_all_parallel(sink, workers)` asks for it
  directly.

### Archive (MCAP + XDC1)

The SDK's own exact-storage format.

- **Layout:** MCAP container with profile `event-vision-sdk` v1. A raw packet from an
  EVT2.1 source is XDC1-coded (lossless column compression). Other raw
  packets, decoded packets and auxiliary packets use zstd. Trigger and control
  packets are stored as they are, and so is any packet whose compressed form
  is not smaller. Each record carries an ordinal and CRC.
- **Recovery:** `recover(bytes, mode, declarations, health_acks)` from
  `unievent-record`, returning `Result<Recovery, ReadError>`. Use
  `recover_within(...)` for a custom budget.
- **Modes:** `Strict` returns an error at the first defect. `PointInTime` (the
  default) returns the longest prefix of valid records. `Salvage` returns that
  prefix, the valid records of the chunk where it was cut, and then every later
  region that parses as valid records; the byte ranges it skipped are listed in
  `holes`. After the walk, every mode also checks records against each other.
  A record that fails is dropped in `PointInTime` and `Salvage`, and is an
  error in `Strict`. In every mode, a file that is not an MCAP file of profile
  `event-vision-sdk` v1 is `ReadError::Profile`, and a record that needs more memory
  than the `DecodeBudget` allows is `ReadError::Budget`. The one exception is a
  later candidate that `Salvage` cannot read within the budget: it skips it and
  lists it in `over_budget`.
- **Preservation:** `ByteExact`: packets stored exactly as arrived.

## Format capability matrix

| Capability | RAW | DAT | AEDAT 4 | HDF5/ECF | Archive |
|---|:---:|:---:|:---:|:---:|:---:|
| Read | yes | yes | yes | yes | yes |
| Write | yes | yes | - | - | yes |
| Push into a `Sink` | yes (`next_chunk`) | yes (`next_chunk`) | yes (`decode_all`, or `decode_packet` per packet) | yes (`decode_all`) | - |
| Recovery modes (`Strict`, `PointInTime`, `Salvage`) | - | - | - | - | yes |
| Parallel decode | yes (EVT2, Unix) | yes (CD, Unix) | yes | yes | - |
| CD events | yes | yes | yes | yes | yes |
| Triggers | yes | yes | counted lost | - | yes |
| Other words | yes | - | - | - | yes |
| What the writer keeps | event values (`EventExact`) | event values, times from 0 to 2^32 - 1 µs | - | - | packet bytes (`ByteExact`) |

Both the AEDAT 4 and HDF5 readers push events into sinks, and the Python
bindings stream both. The archive is different: it is recovered from the whole
file with `recover`, not read incrementally. AEDAT 4 trigger events are not
decoded. Each one is counted under `UnsupportedEventClass` and contributes to
`events_lost()`.

## Common reader pattern

The RAW, DAT, AEDAT 4 and HDF5 readers push events into a `Sink` and build a
`LossLedger`. Their one-shot path looks the same:

```rust,ignore
let mut reader = RawReader::open("recording.raw")?;
let (batch, ledger) = reader.read_all()?;
```

The AEDAT 4 reader's `read_all` takes the name of the event stream:
`read_all(None)` or `read_all(Some("name"))`.

The batch holds the events the reader delivered. The ledger holds what the
reader counted: events it dropped, anomalies, and the uncertainty at the end
of the file. See [Loss ledger](loss-ledger.md) for what each reader counts.

### Archive recovery

Archive recovery is separate. `recover` returns a `Recovery`, not a tuple.
It holds the records that survived, in order, plus labels that say how far
to trust them: a label for each boot (one start of a source), the durability label,
where the walk stopped, the byte ranges it skipped (`holes`) and the places
where `Salvage` found a candidate it could not read within the budget
(`over_budget`). It carries no event batch and no `LossLedger`. Read the
labels, `holes` and `over_budget` before you rely on a recovered archive.
