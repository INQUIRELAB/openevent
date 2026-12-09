# Written file formats

Every format the SDK writes, the function that writes it, and its
guarantees.

| Writer | Function | Format | Preservation | Limitations |
|---|---|---|---|---|
| RAW | `write_raw()`, `write(format="evt3")`, `event-vision-sdk convert IN OUT --to FORMAT` | RAW + EVT stream | EventExact, with the conditions below | CD events only (no triggers or others); EVT3 first-timestamp limitation; EVT2/2.1 wrap ceiling (MAX_WRAPS = 1 << 14) |
| DAT | `write_dat()`, `write()`, `event-vision-sdk convert` | DAT v2, 64-bit LE records | EventExact, with time conditions below | 14-bit x/y, binary polarity, times from 0 to 2^32 - 1 µs (~71 min; others refused), CD only |
| AEDAT4 | `write()`, `event-vision-sdk convert` | AEDAT 4.0, uncompressed, with a data table | EventExact | 16-bit signed x/y; CD only |
| HDF5 | `write()`, `event-vision-sdk convert` | `events/x,y,t,p`, `width`, `height` | EventExact | needs libhdf5 at run time |
| NumPy | `write()`, `event-vision-sdk convert` | `.npy` structured x,y,t,p; `.npz` with `geometry` and `event_vision_sdk_header` | EventExact | `.npy` holds no geometry or ledger |
| CSV | `write()`, `event-vision-sdk convert` | text `t,x,y,p` with `#` header lines | EventExact | |
| Arrow | `write()`, `event-vision-sdk convert` | Arrow IPC file, uncompressed | EventExact | |
| Plug-ins | `register_format`, `register_writer`, `EVENT_VISION_SDK_FORMAT_PATH` | the plug-in's | the plug-in's | See [Format registry and plug-ins](format-registry.md) |
| EVCD | `event-vision-sdk dump-evcd` | 16-byte `EventCD` records | Event values only | No header, no marks. See [EVCD](formats/raw-dat-evcd.md#evcd-eventcd-binary-layout) |
| Archive | `Recorder` (Rust), `event_vision_sdk.archive.write()` (Python) | MCAP; payloads XDC1, zstd or stored | ByteExact | Rust: needs a source declaration (`BackendContract` from `unievent-contract`). Python: `event_vision_sdk.archive.write()` builds one |
| Capture RAW | `event-vision-sdk capture --out FILE` | RAW + EVT 2.1 stream | Wire bytes of every admitted frame | Text header, then the payload bytes as received |
| Capture sidecar | `event-vision-sdk capture --out FILE` | `FILE.ledger.txt` | Text report | Written beside the RAW file when `--out` is present. Contains the same `key=value` report printed to stdout. See [Live capture report](formats/reports.md#live-capture-report) |
| Archive (CLI) | `event-vision-sdk capture --archive FILE` | MCAP | ByteExact | Wire bytes and packets through the session's archive lane. See [Archive and XDC1 format](formats/archive-xdc1.md) |
| Latency mask | `event-vision-sdk latency calibrate` | `mask.txt` | Text | One `x,y` line per LED pixel. See [Latency reports](formats/reports.md#latency-reports) |
| Latency cal | `event-vision-sdk latency calibrate` | `cal.json` | JSON | Calibration result: polarity, bounding box, response rates |
| Latency summary | `event-vision-sdk latency run` | `summary.json` | JSON | Run result: detection window, gate rules, pass/fail |
| Latency slots | `event-vision-sdk latency run` | `slots.csv` | CSV | One row per slot: timing, detection, latency |
| Latency frames | `event-vision-sdk latency run` | `frames.csv` | CSV | One row per frame: timing, sequence, events, bad flags |
| Ledger (Rust) | `LossLedger::to_json()` | JSON summary | Counts only | A summary string. It cannot rebuild the ledger |
| Ledger (Python) | `Ledger.to_json()`, `Ledger.save()` | Versioned JSON | Identity-preserving | Text format, not events |

## Preservation levels

- **EventExact**: every event's `(x, y, p, t)` round-trips through
  write then read. The wire encoding may differ (e.g. a different
  TIME_HIGH placement), but the decoded values are identical. The
  guarantee holds under the conditions of each writer:
  - **RAW:** read the file back with the `Absolute` time base
    (`RawReader::open_with(path, TimeBase::Absolute)`). The default
    `FirstTimeHigh` base subtracts the first TIME_HIGH, so times come back
    shifted. Timestamps must be zero or above and sorted. In EVT3,
    timestamps must be below MAX_EVT3_TIME (2^44 µs): the writer steps
    TIME_HIGH up from 0 to the first event, and a later time is refused with
    `EncodeError::TimeOutOfRange`. In EVT2 and EVT2.1, timestamps requiring more than MAX_WRAPS
    (1 << 14) time wraps are refused. The header must also describe the
    payload, see [RAW writer](#raw-writer): its geometry must contain every
    event, and `extra` must not repeat a header key the writer sets.
  - **DAT:** times outside 0 to 2^32 - 1 µs are refused, so every written
    time round-trips.

- **ByteExact**: the wire bytes of every admitted packet are stored and
  recovered exactly, packet header and payload, byte for byte. When the
  input is a RAW file, the packets hold the file's payload, not its text
  header. The archive keeps two header values (the format and the sensor
  name), not the header bytes.

## RAW writer

`write_raw(path, &FormatSpec, &EventSlice, extra: &[(&str, &str)])`
encodes an `EventSlice` as a RAW file and returns the payload size. It
writes the text header, then the EVT byte stream. `extra` adds header
lines (`key`, `value`) before the format lines. `FormatSpec` carries the
wire format, an optional geometry (the slice's geometry when absent) and,
for EVT2.1, the word order.

Two header rules decide whether the file reads back as written:

- The encoder checks each pixel against the slice's geometry
  (`EventSlice.geometry`). The header's geometry comes from `FormatSpec`
  when it has one. If that geometry is smaller than the slice's, the write
  succeeds, but the reader applies the header's size, not the slice's.
  EVT2 and EVT2.1 drop the events outside it as `Decode / OutOfGeometry`.
  EVT3 drops the events on rows past the height. It delivers a single event
  past the width, see [Events and sinks](../concepts/events.md).
- The reader takes the first line of each key, and `extra` lines come first.
  An `extra` line with the key `format`, or `endianness legacy` on an EVT2.1
  file, therefore changes how the payload is decoded. Leave the keys the
  writer sets (`evt`, `format`, `geometry`, `endianness`) out of `extra`.

The Python `write_raw` uses one `geometry=` for both, so only its `header=`
entries (written as `extra`) can break the round trip.

Supported formats: EVT2, EVT2.1 and EVT3. The events must be sorted by
timestamp and have no negative timestamp. The writer refuses events that break
a rule with an `EncodeError` (see [Reader errors](errors-readers.md)):
`NotSorted`, `NegativeTime`, `OutOfGeometry` (a pixel outside the geometry, or
a polarity other than 0 or 1) or `Unrepresentable` (x or y of 2048 or more, or
too many time wraps). The command `event-vision-sdk convert IN OUT --to FORMAT` reads
a RAW file with the `Absolute` time base and writes it again as `evt2`, `evt21`
or `evt3`.

## DAT writer

`write_dat(path, &EventSlice, date)` writes CD events as 64-bit LE records
with a text header and returns the payload size in bytes. `date` fills the
header's `Date` line.

A coordinate above 16383 (the 14-bit range), a time outside 0 to 2^32 - 1 µs
or a polarity other than 0 or 1 is refused with `Unrepresentable`, before the file is created. Nothing is
truncated. Only CD events are written.
Triggers and other word classes are not.

## Archive recorder

The `Recorder` struct writes an MCAP archive:

- `Recorder::open(storage, settings, probe, recording_id, realtime_ns, monotonic_ns)`
  starts a recording.
- `source(&contract, now_ns)` declares each source before its first packet. The
  declaration is a `BackendContract` from `unievent-contract`.
- `packet(wire_bytes, arrival_ns)` stores one admitted packet. `refused(...)`
  stores a refused frame.
- `close(reason, now_ns)` ends the recording and returns the storage with a
  `CloseState`.

Each stored record gets an ordinal and a CRC. A packet's payload is coded by
its kind: XDC1 for raw packets from an EVT 2.1 source, zstd for other raw,
decoded and auxiliary packets, and stored bytes for trigger and control
packets. A payload whose coded form is not smaller is stored as it is.

From Python, `event_vision_sdk.archive.write(path, source)` writes an archive from a
RAW file, an `Events` object or a structured array. From a RAW file, it reads
the text header for the format and the `sensor_name`, then stores the payload
that follows as packets, byte for byte. The text header itself is not stored.
From events, the function first encodes them as EVT 2.1, and the archive keeps
those bytes. [Recovering archives](../guides/read-archive.md)
has a complete write-and-read example.

See [Archive and XDC1 format](formats/archive-xdc1.md) for the full
specification.

## Ledger JSON

The Rust `LossLedger::to_json()` returns a summary string: the per-cause
records, the anomaly counts and the incident pairs that may overlap. It
does not keep incident identities, so it cannot rebuild the ledger. The
`dump-evcd` command prints it as the `ledger=` value of its summary line.

The Python `Ledger.to_json()` is the identity-preserving form. It is
versioned, and every incident, witness and span round-trips through
`Ledger.to_json()` and `Ledger.from_json()`. `Ledger.save(path)` and
`Ledger.load(path)` write and read it as a file. `Ledger.summary_json()`
gives the Rust summary. `from_json()` rejects a summary-only string.
