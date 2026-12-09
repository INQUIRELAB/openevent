# Reader errors

The RAW, DAT, AEDAT 4 and HDF5 readers return a `Result` whose error type
carries the reason the open or read failed. This page lists every variant of
those error types, plus the encoder and batch errors, when each occurs, and
what to do about it. Archive errors are on the
[Storage errors](errors-storage.md) page. A damaged packet or chunk inside an
otherwise readable file is not an error: the reader skips it and records a
loss in the [Loss ledger](../concepts/loss-ledger.md).

## RawError (unievent-raw)

`RawReader` and `DatReader` both return this type, and so do `write_raw` and
`write_dat`.

| Variant | When | Recoverable | Action |
|---|---|---|---|
| `Io(io::Error)` | File not found, permission denied, read failure, or a header longer than 1 MiB | Maybe | Check the path and permissions |
| `NoFormat` | The reader could not resolve a format. The header has no `format` line and no `evt` line, and the `system_ID` fallback gave none: `system_ID` is missing, is not a decimal number, or is not in the reader's table, or a header line names an integrator other than `Prophesee` | No | The reader cannot tell the wire encoding from the header. The file needs a `format` line, or an `evt` line, in its header. See [RAW, DAT and EVCD formats](formats/raw-dat-evcd.md) |
| `BadHeader(String)` | A header value is malformed, such as an unreadable `width` or `height` in the `format` line, or a DAT file that ends before its type and size bytes | No | The file is not a valid RAW or DAT file |
| `UnsupportedFormat(String)` | The header declares something the SDK does not decode: an unknown format name or `evt` value, an `endianness=` value in the `format` line other than `little` (or `legacy` on `EVT21`), a DAT `Version` other than 2, a DAT record size other than 8, or an unknown DAT record type | No | Check the format version |
| `Encode(EncodeError)` | From the writer path (`write_raw` or `write_dat`) | No | See EncodeError below |

A separate `endianness` line raises no error. The reader acts on
`endianness legacy` for an EVT2.1 file and ignores any other value.

The text of the `NoFormat` message names only the `format` and `evt` lines.
The reader has also tried the `system_ID` fallback by the time it raises the
error, and the message does not mention it.

## AedatError (unievent-aedat)

| Variant | When | Recoverable | Action |
|---|---|---|---|
| `Io(io::Error)` | File I/O failure | Maybe | Check path and permissions |
| `NotAedat4` | First 14 bytes are not `#!AER-DAT4.0\r\n` | No | Not an AEDAT 4 file |
| `Corrupt(String)` | The file header, the data table or the file size is invalid, or a packet index is out of range. A damaged packet does not raise it: the reader skips the packet and records a `Decode / CorruptPacket` loss | No | The file is damaged |
| `Unsupported(String)` | Unknown compression type | No | File uses a compression the SDK does not handle |
| `NoEventStream` | No EVTS stream found, or none matching the given name | No | Check stream names in the public `reader.streams` field |
| `AmbiguousEventStream(Vec<String>)` | Multiple EVTS streams and no name specified | No | Pass the stream name to `read_all(Some("name"))` |

## H5Error (unievent-hdf5)

| Variant | When | Recoverable | Action |
|---|---|---|---|
| `Io(io::Error)` | File I/O failure | Maybe | Check path and permissions |
| `NotHdf5` | Not a valid HDF5 file | No | Check the file format |
| `Unsupported(String)` | A layout the reader does not parse (superblock version 2 or later, new-style groups, chunk layout version 4, address sizes other than 8 bytes, a dataset that is not one-dimensional), a `/CD/events` element that is not the 16-byte compound of `x`, `y`, `p` and `t`, or filters other than ECF | No | The file uses an HDF5 layout the SDK does not support |
| `NotFound(String)` | Path not found (e.g. no `/CD/events` dataset) | No | The file does not contain events in the expected location |
| `Corrupt(String)` | Structural damage in the HDF5 metadata, such as the headers, the B-trees or the chunk index. A chunk whose data is damaged does not raise it: the reader skips the chunk and records a `Decode / CorruptPacket` loss | No | The file is damaged |

## EncodeError (unievent-evt)

Returned by EVT encoders and `write_raw`. `write_dat` returns only
`Unrepresentable` (for coordinates above 16,383 or polarity other than
0 or 1); it does not check timestamp order or sign. `index` is the first
event that broke the rule:

| Variant | When | Action |
|---|---|---|
| `NotSorted { index }` | Timestamps not monotonically non-decreasing | Sort events by timestamp before encoding |
| `NegativeTime { index }` | Negative timestamp. EVT encoders reject these, whatever time base the events were read with | Shift the timestamps to zero or above before encoding |
| `OutOfGeometry { index }` | Pixel outside the slice's geometry, or polarity other than 0 or 1 (EVT encoders) | Filter out-of-bounds events before encoding |
| `Unrepresentable { index }` | A value the format cannot hold: x or y of 2048 or more, or too many time wraps (EVT 2.x). For the DAT writer: x or y above 16383, or polarity other than 0 or 1 | Check value ranges for the target format |

Reading a file with the `Absolute` time base does not make a negative
timestamp encodable. Fix the timestamps first.

## BatchError (unievent-stream)

Returned when a checked constructor or `validate()` refuses the columns of
an `EventBatch` or `EventSlice`. `index` is the first offending event.

| Variant | When |
|---|---|
| `LengthMismatch { x, y, t, p }` | The column vectors (`x`, `y`, `t`, `p`) do not all have the same length |
| `XOutOfRange { index, value }` | x is negative or at or above the geometry width |
| `YOutOfRange { index, value }` | y is negative or at or above the geometry height |
| `BadPolarity { index, value }` | Polarity is not 0 or 1 |
| `TimeNotSorted { index }` | Timestamps go backward, when sorted input is required |

## EcfError (unievent-hdf5)

`EcfError(&'static str)` is what the `ecf` module's decode functions
(`ecf::decode_chunk`) return when a chunk is corrupt, for example a read past
the end of the chunk, an event count above 65535, or a run that goes past the
event count. It is typically a sign of file corruption.

`Hdf5Reader` does not pass it on. A chunk that fails to decode, or whose
event count matches neither the dataset's expected count for that chunk nor
the full chunk capacity, is skipped and recorded in the ledger as a
`Decode / CorruptPacket` loss. `read_all` still returns `Ok`.

## Reproducers

Source: `docs/examples/src/errors_readers_1.rs`

```rust,ignore
{{#include ../../examples/src/errors_readers_1.rs}}
```

Run it from the repository root:

```bash
cargo run --manifest-path docs/examples/Cargo.toml --release --bin errors_readers_1
```

The program triggers variants of each error type with the smallest possible
input and prints the error message. The variants that need a built file have
their reproducers on the reader pages:

- `AedatError::AmbiguousEventStream`, `NoEventStream` and `Unsupported`:
  [Reading AEDAT 4](../guides/read-aedat4.md#edge-cases-ambiguous-streams-damaged-packets-missing-table).
- `H5Error::Unsupported`, `NotFound` and `Corrupt`, and `EcfError`:
  [Reading HDF5](../guides/read-hdf5.md#edge-cases-refused-layout-failed-chunk).
- `Io` is shown once, for `RawError`. `AedatError::Io` and `H5Error::Io`
  wrap the same kind of `io::Error`.

```text
=== RawError ===
  Io: No such file or directory (os error 2)
  BadHeader: dat type/size bytes: failed to fill whole buffer
  UnsupportedFormat: dat event type 0xFF
  NoFormat: header has neither a 'format' nor an 'evt' line

=== AedatError ===
  NotAedat4: not an AEDAT 4 file
  Corrupt: header size 999999 does not fit the 18-byte file

=== H5Error ===
  NotHdf5: not a valid HDF5 file

=== EncodeError ===
  NotSorted: event 1: time earlier than the event before it
  NegativeTime: event 0: negative time
  OutOfGeometry: event 0: pixel outside the geometry or polarity not 0 or 1
  Unrepresentable: event 0: a value the format cannot hold (x or y >= 2048, or too many time wraps)

=== BatchError ===
  LengthMismatch: event columns of unequal length: x 2, y 1, t 2, p 2
  XOutOfRange: event 0: x = 100 outside the geometry
  YOutOfRange: event 0: y = 100 outside the geometry
  BadPolarity: event 0: polarity 5, not 0 or 1
  TimeNotSorted: event 1: time earlier than the event before it
```
