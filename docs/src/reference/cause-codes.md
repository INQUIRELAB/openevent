# Cause codes

event-vision-sdk names a loss in three places, with three separate code sets:

| Code set | Type | Where you see it |
|---|---|---|
| Loss causes | `unievent_evidence::Stage` and `Cause` enums | Loss ledger records, and the ledger JSON's `"stage"` and `"cause"` strings |
| Counter cause codes | `u16`, in `unievent_contract::cause` | A backend's declared counters and the counter readings on its packets |
| Refusal codes | `u16`, from `unievent_record::wire_code` and `violation_code` | Beside each refused frame in an archive |

The sets do not map onto each other in code. A counter reading with cause
`SEQUENCE_GAP` (3) on a packet does not become a ledger record by itself: the
GenX320 capture records its own `Transport / SequenceGap` witness from its own
accounting, and that is what reaches the ledger.

## Loss causes

A ledger record has a stage (where) and a cause (why). The JSON writes both as
the Rust variant name, for example `"stage":"Decode","cause":"BeforeTimeBase"`.
Python's `LossRecord` uses the same names.

### Stage

| Stage | Where |
|---|---|
| `Capture` | Sensor or receiver: receiver discards, missing frame markers, frame gaps |
| `Transport` | Host queues and buffer pools between capture and decode |
| `Decode` | Bytes to events: a wire-format decoder or a file reader |
| `Filter` | Intentional removal, such as a region of interest or a noise filter |
| `Represent` | Events a representation could not place |
| `Io` | File reading and writing |

### Cause

All 26 causes. "Recorded as" lists the stage and cause pairs the SDK's own code
records. "Never reached the host" is `Cause::missing_data()`: true when the
cause witnesses data lost before it arrived, as opposed to data that arrived and
was set aside. Two such witnesses with no shared position (no common sequence
numbers, sensor ticks or poll interval) may describe one loss, so the ledger
does not add them.

| Cause | Meaning | Recorded as | Never reached the host |
|---|---|---|---|
| `BeforeTimeBase` | Words with no time reference: before the first TIME_HIGH, or before the first one after a gap the decoder was told of. Exact for EVT 2.x, a lower bound for EVT 3.0 | `Decode` | no |
| `ReservedWord` | A word of a reserved or unsupported type: a sign of misaligned or wrongly ordered data | `Decode` | no |
| `OutOfGeometry` | A pixel outside the declared sensor geometry | `Decode`, `Represent` | no |
| `InvalidVectorBase` | An EVT 3.0 vector with no valid base, or a base too near the right edge | `Decode` | no |
| `UnsupportedEventClass` | Events of a class not delivered: EVT 3.0 exposure-measurement rows, AEDAT 4 trigger streams | `Decode` | no |
| `TruncatedStream` | Bytes that never complete a word, a group or a record | `Decode`, `Io` | no |
| `ReceiverDiscard` | The receiver dropped data. Counted in packets (CSI-2 discard counters) | `Capture` | yes |
| `MissingFrameMarker` | A capture buffer without its end-of-frame marker | `Capture` | yes |
| `MarkerMidFrame` | A buffer cut at a word inside the frame that matched the end-of-frame marker; the rest of the frame was not decoded. Events unknown | `Decode` | yes |
| `MarkerUnresolved` | Withheld bytes not proven event-free: a buffer's end-of-frame marker followed by bytes that may be the frame's rest or stale data. `bytes` is the undecided extent. Events unknown | `Capture`, `Decode` | yes |
| `BufferError` | A buffer the driver flagged as errored; its bytes are withheld whole | `Capture` | yes |
| `SequenceGap` | Frames missing from the V4L2 sequence numbers | `Transport` | yes |
| `FrameGap` | Frames missing from the driver timestamps (two or more frame periods) while the sequence numbers stayed contiguous | `Capture` | yes |
| `SensorTimeHole` | Sensor time skipped past one TIME_HIGH period with no receiver witness. Where the data was lost is not known. Events unknown | `Capture` | yes |
| `QueueOverflow` | A bounded queue was full. The CLI's `--inject-drop` frame is counted here | `Transport` | no |
| `CorruptPacket` | A packet or chunk of an AEDAT 4 or HDF5 file that failed to read, decompress or verify, or that the file's index marks unusable | `Decode`, `Io` | no |
| `IntentionalFilter` | Removed on purpose by a filter | none: no SDK component records it | no |
| `OutsideTimeWindow` | Outside a representation's time window | `Represent` | no |
| `Unknown` | A counter that should have explained a loss could not be read, or cannot exclude one. A RAW or DAT file's end is recorded this way | `Capture`, `Io` | yes |
| `SourceError` | The capture source failed mid-run; nothing after the failure was acquired | `Capture` | no |
| `WriteError` | Writing the recording failed; bytes from the failure on are not in the file | `Io` | no |
| `InvalidLength` | A buffer whose reported length (`bytesused`) disagrees with the bytes delivered | `Capture` | no |
| `CoverageGap` | A frame boundary the receiver cannot vouch for; frames may be missing there. Counts boundaries; events unknown | `Capture` | yes |
| `DeclaredStartupGap` | Explicitly declared initial coverage gap, temporally bounded by its witness's increasing host interval. Counts boundaries; event population unknown | `Capture` | yes |
| `VerifiedEmptyTail` | Withheld stopping-tail bytes proven to contain no events. Events exactly zero | `Capture` | no |
| `TimestampRegression` | Same-source event time decreased where the format supplies no wrap or reset witness (an EVT3 or AEDAT4 replayed or backward segment). Events stay delivered; no exact lost-event count is established | `Decode` | no |
| `DroppedColumn` | A non-event text column the caller dropped (`drop_columns`). Counts rows and discarded value bytes; events exactly zero; declared with its name and index | `Decode` | no |

`Filter` and `IntentionalFilter` exist in the enums, but the filters in
`unievent-filter-k` keep their own counts and do not write ledger records. See
[Filtering events](../guides/filters.md).

## Counter cause codes

A backend declares its counters in its contract (`Observation::counters`): an
id, a cause code, a name, a unit, a bit width and whether it saturates. Each
packet can carry readings of them (`Evidence`): the counter id, copies of its
cause code and unit, and a value that is **cumulative since the boot**, so a
lost packet loses no count. A reading with no value means the counter could
not be read. `saturated` means the increase is a lower bound; `wrapped` means
it is known only modulo `2^bits`.

Codes are `u16`:

| Range | Meaning |
|---|---|
| 0 | Never valid. A reading with cause 0 fails to encode or decode (`BadField("evidence")`) |
| `0x0001` to `0x7FFF` | The shared registry below. Every backend uses the same meaning, so a consumer recognises a cause across backends. It can grow without a wire version change |
| `0x8000` to `0xFFFF` | Backend-local: the meaning is the counter's declaration (its name and unit) |

### The registry

| Code | Constant | Meaning |
|---|---|---|
| `0x0001` | `RECEIVER_DISCARD` | A receiver dropped data (CSI-2 discard counters) |
| `0x0002` | `QUEUE_OVERFLOW` | A bounded queue or FIFO was full |
| `0x0003` | `SEQUENCE_GAP` | Units missing from a receiver's own sequence numbers |
| `0x0004` | `MISSING_FRAME_MARKER` | A buffer without its end-of-frame marker |
| `0x0005` | `BUFFER_ERROR` | A buffer the driver flagged as errored |
| `0x0006` | `LINK_ERROR` | Units corrupted on a link (CRC, parity or framing error) |
| `0x0007` | `FILTERED` | Removed on purpose by a declared filter |
| `0x0008` | `DISCONTINUITY` | The producer's decoder lost its time base before this packet's bytes. Unit: boundaries counted. A consumer decoding the bytes clears its own time base where the reading rises (`Evt21Decoder::gap`) |
| `0x0009` | `POSSIBLE_DISCONTINUITY` | As `DISCONTINUITY`, for a boundary the producer could not vouch for (`Evt21Decoder::possible_gap`) |
| `0x000A` | `WITHHELD` | Bytes received at the acquisition boundary and not published that may be data: possibly lost |
| `0x000B` | `PLANTED_DROP` | Drops intentionally planted by a synthetic source for testing |
| `0x8000` | `LOCAL` | The first backend-local code |

Codes 4 to 7 are registered reservations; no backend in the SDK declares
them. Shared codes 1 to 11 and backend-local codes 0x8000 to 0xFFFF are
accepted by packet validation. Zero and unassigned shared codes (such as
0x0042) fail with `BadField("evidence")`.

### What each backend declares

| Backend | Id | Cause | Unit | Counts |
|---|---|---|---|---|
| GenX320 | 1 `SEQUENCE_GAP` | `0x0003` | frames | Frames missing from the receiver's sequence numbers |
| GenX320 | 2 `TIME_BASE_BREAKS` | `0x0008` | frames | Frames the capture decoded from a cleared time base |
| GenX320 | 3 `WITHHELD_BYTES` | `0x000A` | bytes | Bytes not published that may be the sensor's. May exceed what was lost |
| GenX320 | 4 `TIME_BASE_DOUBTS` | `0x0009` | frames | Frames the capture decoded from a doubted time base |
| GenX320 with the receiver (`with_receiver`, `with_receiver_from`) | 5 `RECEIVER_DISCARDS` | `0x0001` | packets | CSI-2 packets the receiver discarded, read about every 100 ms. Saturates |
| Synthetic | 1 `DROPPED` | `0x000B` | events | Events dropped by `Faults::drop_every` (planted drops) |
| Replay | none | | | The replay backend declares no counters |

All GenX320 counters are 64 bits wide. Index them by id, not by position:
`COUNTERS` has 4 entries and `COUNTERS_WITH_RECEIVER` 5.

### What a consumer does with a code

- **The wire** validates cause codes: registered shared codes (1 to 11) and
  backend-local codes (0x8000 to 0xFFFF) are accepted. Zero and unassigned
  shared codes fail with `BadField("evidence")`.
- **Admission** validates the packet first (so an unregistered shared cause
  produces `Violation::Invalid(WireError::BadField("evidence"))`). It then
  checks each reading against the declaration: the counter id must be
  declared, with that cause code and unit. A valid code that disagrees with
  the declaration refuses the packet with `Violation::Contract`.
- **`unievent_backend::Follow`**, which keeps a consumer's decoder in step with
  the producer's, acts only on codes 8 and 9: when the reading differs from the
  last one it saw (0 at a boot's start), or when the reading has no value. It
  ignores every other code.

### Example: the codes, a reading in its native unit, and unknown codes

```rust,ignore
{{#include ../../examples/src/cause_codes_1.rs}}
```

Source: `docs/examples/src/cause_codes_1.rs`. It runs the synthetic backend
with every 4th event dropped, then relabels one reading with other codes.

```bash
cargo run --manifest-path docs/examples/Cargo.toml --release --bin cause_codes_1
```

Output:

```text
1. The shared registry (unievent_contract::cause):
  0x0001 RECEIVER_DISCARD
  0x0002 QUEUE_OVERFLOW
  0x0003 SEQUENCE_GAP
  0x0004 MISSING_FRAME_MARKER
  0x0005 BUFFER_ERROR
  0x0006 LINK_ERROR
  0x0007 FILTERED
  0x0008 DISCONTINUITY
  0x0009 POSSIBLE_DISCONTINUITY
  0x000a WITHHELD
  0x000b PLANTED_DROP
  0x8000 LOCAL (first backend-local)
2. Counters the GenX320 backend declares (with the receiver's):
  id 1 cause 0x0003 unit Frames bits 64 saturates false: frames missing from the receiver's sequence numbers...
  id 2 cause 0x0008 unit Frames bits 64 saturates false: frames the capture decoded from a cleared time base (a seque...
  id 3 cause 0x000a unit Bytes bits 64 saturates false: bytes the capture received and did not publish that may be t...
  id 4 cause 0x0009 unit Frames bits 64 saturates false: frames the capture decoded from a doubted time base (an unpr...
  id 5 cause 0x0001 unit Packets bits 64 saturates true: CSI-2 packets the receiver discarded (rp1-cfe overflow, inac...
3. Counters the synthetic backend declares:
  id 1 cause 0x000b unit Events name "dropped"
4. Its readings, cumulative since the boot, in the declared unit (events):
  seq 18: counter 1 cause 0x000b Events value Some(30)
  seq 35: counter 1 cause 0x000b Events value Some(60)
  seq 37: counter 1 cause 0x000b Events value Some(60)
  the generator's own count: (dropped, generated) = (60, 240)
5. One reading relabelled with other codes:
  cause 0x000b: encode/decode Ok(Some(11)); admission Admitted; Follow None
  cause 0x0002: encode/decode Ok(Some(2)); admission Refused(Contract); Follow None
  cause 0x0042: encode/decode Err("BadField(\"evidence\")"); admission -; Follow -
  cause 0x8001: encode/decode Ok(Some(32769)); admission Refused(Contract); Follow None
  cause 0x0000: encode/decode Err("BadField(\"evidence\")"); admission -; Follow -
  a DISCONTINUITY reading rising 0 -> 1: Follow Gap; the same reading again: None
6. Loss causes (unievent_evidence::Cause) and whether each witnesses data that never reached the host:
  BeforeTimeBase         missing_data=false
  ReservedWord           missing_data=false
  OutOfGeometry          missing_data=false
  InvalidVectorBase      missing_data=false
  UnsupportedEventClass  missing_data=false
  TruncatedStream        missing_data=false
  ReceiverDiscard        missing_data=true
  MissingFrameMarker     missing_data=true
  MarkerMidFrame         missing_data=true
  MarkerUnresolved       missing_data=true
  BufferError            missing_data=true
  SequenceGap            missing_data=true
  FrameGap               missing_data=true
  SensorTimeHole         missing_data=true
  QueueOverflow          missing_data=false
  CorruptPacket          missing_data=false
  IntentionalFilter      missing_data=false
  OutsideTimeWindow      missing_data=false
  Unknown                missing_data=true
  SourceError            missing_data=false
  WriteError             missing_data=false
  InvalidLength          missing_data=false
  CoverageGap            missing_data=true
  DeclaredStartupGap     missing_data=true
  VerifiedEmptyTail      missing_data=false
  TimestampRegression    missing_data=false
  DroppedColumn          missing_data=false
  stages: [Capture, Transport, Decode, Filter, Represent, Io]
```

Part 4 shows the counter in its native unit, events. 6 windows of 40 events
make 240 generated; every 4th is dropped, so 60. The reading is cumulative:
30 after 3 windows, 60 after 6, and the final reading before End repeats 60. A
consumer that lost the packet at seq 18 still gets the total from seq 35.

## Refusal codes in the archive

The archive recorder stores every frame admission refused, with a `u16` code
in its envelope. `unievent_record::wire_code` gives the code of a
`WireError`, and `violation_code` the code of a `Violation`. A `Violation::Invalid`
keeps its wire error's code.

| Code | Refusal |
|---|---|
| `0x0101` | `WireError::TooShort` |
| `0x0102` | `WireError::BadMagic` |
| `0x0103` | `WireError::UnknownVersion` |
| `0x0104` | `WireError::HeaderLen` |
| `0x0105` | `WireError::PayloadLen` |
| `0x0106` | `WireError::CounterCount` |
| `0x0107` | `WireError::Crc` |
| `0x0108` | `WireError::UnknownCritical` |
| `0x0109` | `WireError::BadField` |
| `0x0201` | `Violation::Source` |
| `0x0202` | `Violation::Contract` |
| `0x0203` | `Violation::CrcCoverage` |
| `0x0204` | `Violation::Behind` |
| `0x0205` | `Violation::ClockEpoch` |
| `0x0206` | `Violation::Transaction` |
| `0x0207` | `Violation::Watermark` |
| `0x0208` | `Violation::End` |
| `0x0301` | `REFUSED_OVERSIZE`: a frame longer than the declared `max_packet` |

The reader refuses a refused-frame record whose code is 0. Codes 0x0101,
0x0102, 0x0103, 0x0107, 0x0201, 0x0202 and 0x0204 appear in the
[Runtime errors](errors-runtime.md#example-decode-admission-and-resume)
example output.

## See also

- [Loss ledger](../concepts/loss-ledger.md) for counts, incidents and overlap.
- [Contract wire format](formats/contract-wire.md) for the counter entry's
  16 bytes.
- [Archive and XDC1 format](formats/archive-xdc1.md) for the refused-frame
  envelope.
