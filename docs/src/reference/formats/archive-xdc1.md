# Archive and XDC1 format

The archive is the SDK's exact-storage format. It is an MCAP file (a general
file format for recorded messages) whose packets keep the bytes they arrived
with. XDC1 is the SDK's own coding for the payload of some of those packets.

## Archive (MCAP profile `event-vision-sdk` v1)

### Container

One MCAP file per recording. The profile name is `event-vision-sdk` and the
profile version is `"1"` (`PROFILE_VERSION`). The recorder writes the MCAP
framing itself, so it controls every chunk boundary and the bytes of every
record.

### Records

Every archive record (the four classes below) carries:

- An **ordinal**: consecutive from 1 over all record classes. A missing
  ordinal shows a lost record.
- A **CRC** (a checksum) over its own bytes that also covers the recording ID.
  A cut, a flipped byte or a block from another recording fails the check.
  For random damage, a damaged record passes with a probability of at most
  2^-32 for each record position the reader tries. The figure assumes the
  damage is random. A CRC does not protect against someone who edits the file
  on purpose. Which CRC is used, and which bytes it covers, depends on the
  record class (see Envelope).

There are four record classes:

| Class | Holds |
|---|---|
| Packet | An admitted packet: the header bytes as they arrived, plus a payload coded by one of the codecs below. An MCAP message |
| Refused frame | A frame that admission or the wire decoder refused, kept as the transport delivered it. An MCAP message |
| JSON | Evidence, clock mapping and recorder records (`recorder_gap`, `session_gap`, `termination`, `clock_map`, `durable_up_to`, `durability_failed`, `closed`) |
| Metadata | Profile metadata records (`event_vision_sdk.session`, `event_vision_sdk.source`) |

Recovery returns all four classes, not only packet messages.

### Payload codecs

A packet payload is not always XDC1-coded. The envelope names the codec:

| Codec | Payload |
|---|---|
| 0 | Stored as it arrived |
| 1 | XDC1 |
| 2 | zstd |
| 3 | XDC1 with stored (uncompressed) columns |

The recorder writes codecs 0, 1 and 2. The reader also accepts codec 3.

The recorder picks the codec for each packet from the packet's kind and the
format the source declared:

| Packet | Codec |
|---|---|
| Raw packet from a source whose format is `EVT21` | 1 (XDC1) |
| Any other raw packet, decoded packet or auxiliary packet | 2 (zstd) |
| Trigger packet or control packet (configuration, clock, progress, end) | 0 (stored) |

A coded body is kept only when it is strictly shorter than the payload.
Otherwise the payload is stored (codec 0). Refused frames are always stored as
delivered.

### Preservation

`PRESERVATION = ByteExact`: header bytes and payload are stored exactly
as they arrived, to the byte. This is stronger than EventExact (used by
RAW/DAT), which preserves event values but may re-encode the wire format.

### Envelope

The envelope and the CRC differ by record class. Each CRC is computed over
the 16 bytes of the recording ID first, then the bytes named here.

| Class | Envelope | CRC |
|---|---|---|
| Packet | 24 bytes (`ENVELOPE = 24`): version, codec, reserved, CRC, ordinal, arrival time. The packet's header bytes, the coded body and the packet's own 4-byte trailer follow | CRC-32C (Castagnoli) over envelope bytes 0 to 3 and 8 to 23, then the rebuilt packet without its trailer. The trailer is checked by the wire decoder and is outside this CRC |
| Refused frame | 32 bytes (`REFUSED_ENVELOPE = 32`): version, reserved, refusal code, CRC, ordinal, arrival time, transport stream, reserved. The frame follows as delivered | CRC-32/ISO-HDLC (zlib's) over envelope bytes 0 to 3, then bytes 8 to the end of the frame. A refused frame is not parsed, so a trailer inside it cannot be found and left out |
| JSON | None. One JSON object that ends with `,"crc32c":"<8 hex>"}` | CRC-32C over every byte before that suffix |
| Metadata | None. A string map with a `crc32c` entry | CRC-32C over the other entries, sorted by key |

The MCAP container adds its own CRC-32 (ISO-HDLC) on each chunk, on the data
section and on the summary section. The recovery modes use them differently:

- Every mode checks a chunk's CRC when it reads the chunk whole.
- `Salvage` reads a cut or damaged chunk up to its first bad record. It uses
  each record's own CRC for that and does not use the chunk's CRC.
- Only `Strict` checks the data-section CRC (stored in the end-of-data
  record), the footer's CRC over the summary section, and that the summary
  section agrees with the data section.

A `PointInTime` or `Salvage` result has not passed the data-section or
summary-section CRC. Corruption in either section can go unreported without
`Strict`.

## XDC1 codec

Lossless payload coding for archive records. Defined in `unievent-codec`.

### Encoding process

1. **Classify** each 64-bit word in the packet: an event word (type field 0
   or 1), a TIME_HIGH word (type 8 with the low 32 bits zero), or any other
   word.
2. **Split** the words into eight byte columns:

   | Column | Holds |
   |---|---|
   | tag | The word class. For an event word, also its type and 6-bit time field |
   | x low, x high | The x value. When the 32-bit mask has exactly one bit set and the base x is a multiple of 32, this is the base plus the bit position. Otherwise it is the base with bit 15 set, and the mask goes to the mask column |
   | y low, y high | The y value as the change from the previous event's y |
   | mask | The 32-bit masks that the x column could not fold in |
   | TIME_HIGH | The TIME_HIGH value as the change from the previous one, modulo 2^28 |
   | other | Words of any other class, stored as they are |

3. **Compress** each column with zstd (codec 1), or keep it as it is (codec 3).
4. **Assemble** a 72-byte header followed by the columns. The header holds the
   number of lead bytes, the word count, and the original and stored length of
   each of the eight columns.

Predictors (the previous y and the previous TIME_HIGH) start at zero in every
body. No state crosses packet boundaries.

Lead bytes (before the first whole word, at most 7) and any partial tail
(fewer than 8 bytes) are stored as they are, outside the columns.

### Decoding

The decoder reverses the process: decompress the columns, undo the changes,
and rebuild the 64-bit words. The result is byte-identical to the
original packet payload.

### XDC2

The archive writer codes EVT 2.1 packets as XDC2. Readers decode both XDC1
and XDC2, under the same codec numbers (1 and 3). An XDC2 body has XDC1's
header and columns, with header byte 1 set to 2 (XDC1 has 0 there; any other
value is refused). Three fields of each event word are also coded as changes
from the previous event word of the same body:

| Column | XDC2 holds |
|---|---|
| tag | The 6-bit time field as the change from the previous event's, modulo 64 |
| x low, x high | The x value (the event's own x for a one-bit word, the base x otherwise) as the change from the previous event's, modulo 2^11, zig-zag coded (0, -1, 1, -2 become 0, 1, 2, 3). Bit 15 still marks a word whose mask is in the mask column |
| y low, y high | The change of y, modulo 2^11, zig-zag coded |

These predictors also start at zero in every body. A decoded x or y change
above 11 bits is a range error.

### Error conditions

See [Storage errors](../errors-storage.md) for the codec's error variants.

## Recovery modes

The `recover()` function reads an archive and checks it. A mode sets how it
treats a file with defects:

| Mode | Behavior | Use case |
|---|---|---|
| `Strict` | Returns the whole file, or an error at the first defect | Files you wrote and want to verify |
| `PointInTime` | Reads records in order, stops at the first one that is cut or fails a check, and returns the records before it | Truncated recordings (power loss, interrupted write) |
| `Salvage` | Does what `PointInTime` does, then keeps the readable records of the chunk it stopped in and scans on for later valid records | Damaged files |

### Strict

`Strict` reads the file in order. It fails at the first defect with
`ReadError::Strict { offset, what }`. Defects are:

- a record that is cut or fails its checks;
- a record that fails a check against the other records;
- ordinals that do not run from 1 to the last record, or a missing closing
  record;
- a failed admission replay for any boot;
- a mismatch in the container's data-section CRC or summary section.

`Strict` does not fail on an uncertain boot, except when admission replay
fails. Read `Recovery::boots` for the rest.

### PointInTime

`PointInTime` walks the records from the start. It stops at the first record
that is cut (`Stop::Cut`) or fails a check (`Stop::Invalid`) and returns the
records before that point. It does not look past the damage. It reads a chunk
whole: a chunk that is cut, or that holds a record failing its own checks,
returns none of its records.

### Salvage

`Salvage` starts as `PointInTime` does. Where the walk stops, it keeps the
valid records of the chunk it stopped in, up to the first bad record. Then it
scans forward byte by byte for a place where valid records start: a chunk,
message, metadata or channel record that yields at least one valid record. It
reads on from the first such place and records the byte range from where the
walk stopped to that place in `holes`. When no later valid region is found, the
hole extends to the end of the input. Records kept from the chunk where the
walk stopped can lie inside that range. It repeats this to the end of the file.

`Salvage` does not return every record that might be valid on its own. It
cannot validate a record whose session or channel declaration it never saw. It
skips a record whose ordinal repeats one it already kept. A record that fails
a check against the other records is dropped. A candidate whose read does not
fit the decode budget is skipped and listed in `over_budget`.

### Checks across records

After the walk, every mode checks records against each other:

- a packet needs an `event_vision_sdk.source` record before it, with the same
  declaration digest;
- a `recorder_gap`, `session_gap`, `termination` or `clock_map` record needs a
  known source; the witnesses of a `recorder_gap` must be in order, and a
  `clock_map` must agree with the packets it names;
- a `durable_up_to` record must continue an unbroken chain of syncs, with no
  `durability_failed` record before it, and its list of streams must match the
  packets written up to its ordinal;
- the `closed` record's counts must match the records read, per topic.

In `PointInTime` and `Salvage`, a record that fails is dropped. In `Strict`, it
is an error. A record that depends on a missing earlier record cannot be
judged. It is kept with `unverified` set. A `clock_map` record whose clock epoch
or samples the admission replay did not confirm is also kept with `unverified`
set, in every mode.

### Errors in every mode

`ReadError::Profile` (the bytes are not an MCAP file of profile `event-vision-sdk`
version 1) and `ReadError::Budget` (a record, a chunk or the total does not fit
the [decode budget](#decodebudget)) can occur in every mode. `PointInTime` and
`Salvage` report all other damage in the `Recovery` instead of failing.

## What "complete" means

An archive has no single "complete" flag. Recovery reports four separate
things, and a file can pass one and fail another.

| Question | Answer in `Recovery` | Passes when |
|---|---|---|
| **Coverage completeness**: did every record survive? | `k`, and the `RecordsMissing` cause on a boot | Every ordinal from 1 to `k` is returned, with no hole below the boot's last returned record. Ordinals alone are not enough. A heartbeat repeats a sequence number it does not own, so recovery also checks per boot, when the End record says complete, that the last sequence number it commits is the highest one that a returned packet owns or a gap record accounts for. Otherwise the cause is `CommittedMissing` |
| **Source-tail completeness**: did the source deliver everything it had? | `BootLabel::uncertain` (`None` means complete) | Admission replay over the boot's records passes, and the boot's End record says its tail is complete, with an ordinal at or below `k`. Otherwise the boot is uncertain, with a cause: `EndUncertain`, `SourceDied`, `EndShed`, `Stopped`, `AdmissionFailed`, `RecordsMissing`, `CommittedMissing`, `Cut` or `InvalidRecord` |
| **File closure**: did the recorder close the file? | `closed` and `stop` | The `closed` record has ordinal `k`, and the walk ended at the footer, the last record (`Stop::End`). A cut file has `Stop::Cut`. A file with a record that fails a check has `Stop::Invalid` |
| **Durability**: does this byte string hold what each sync acknowledged? | [`DurabilityLabel`](../../concepts/completion.md#durable) | `Covered` when every ordinal up to each acknowledgment is returned. `AcknowledgedMissing` names the first absent ordinal. `None` when no acknowledgment exists. This is history only. It cannot prove that the storage kept its promise |

A boot is complete only through admission replay and a matching End:
recovery replays the boot's packets through the same admission rules the
live source met, and the End must agree with what was admitted.

With `PointInTime` or `Salvage`, read these fields along with `records`. The
mode does not remove the damage from the file.

## DecodeBudget

A `DecodeBudget` limits what one recovery may allocate. The default budget,
which `recover()` uses, limits each record and the temporary workspace but
not the total. With it, a small compressed file can still make a read retain
any amount. `DecodeBudget::bounded(retained)` also caps the total:

| Field | Default | Meaning |
|---|---|---|
| `per_record` | 64 MiB | Most bytes one returned record may hold |
| `workspace` | 256 MiB | Most temporary bytes held at once while one record or chunk decodes |
| `aggregate` | unlimited | Most bytes the whole read may retain |

`DecodeBudget::bounded(retained)` keeps the default per-record and workspace
limits and sets the aggregate limit. Use it for untrusted files. The aggregate
limit counts the returned records with their bookkeeping, the channel table and,
in `Strict`, copies of the data section. It does not count the byte string
passed to `recover()` or per-read state whose size follows the input, so it is
not a cap on process memory.
