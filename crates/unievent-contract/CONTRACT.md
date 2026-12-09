# OpenEvent contract, wire format v1.1

Every source (Linux board, microcontroller, FPGA fabric, file) publishes the records below as packets laid out in this table, and declares itself with a `BackendContract`. This table is the authority; `src/wire.rs` implements it and `fixtures/` holds one packet per record kind, written from this table. Encoders write minor 1; readers also implement legacy minor 0. The checked-in binary fixtures retain the original minor-0 layout and rules.

## Where each semantic lives

| Semantic | Wire home | Rule |
|---|---|---|
| Sequence and barrier (I5) | header `seq` | One number space per stream and boot, consecutive from 1. Every packet takes the next seq except a bare heartbeat (no counter entries, no extensions), which repeats the last seq published (0 before any). So a watermark or a counter reading that is lost leaves a gap, and watermarks keep their publication order. A control record (kinds 5 to 8) at seq N applies after every packet below N and before every packet above N. A missing number is a loss witness. Readers that split kinds into lanes (MCAP channels, a session's control lane) restore the order by seq; the T1 envelope's `barrier` (the seq of the last control record before a data packet) is set at admission. |
| Source span: sequence (I3) | header `seq` | A packet spans its own seq. The raw-seq range of data derived on the host is T1. |
| Source span: bytes (I1, I8) | extension 1 `source_offset`, RawPacket only | The payload holds source bytes `[offset, offset + payload_len)`, counted from the boot by the producer that reads the acquisition boundary, so two packets size the bytes lost between them (admission's byte witness, below). Optional. Bytes lost before that producer are its counters' to witness; a reader never derives offsets by counting admitted bytes, which cannot see them. Hardware-derived records (Decoded, Trigger, Aux) carry no byte span. |
| Source span: ticks (I3, I4) | header `clock_epoch`, `tick_lo`, `tick_hi`, flag bit 0 | Inclusive; raw ticks with wraps counted in, one unsigned domain for the header and every record. Every event and trigger tick lies inside the span when one is present. Optional, so a producer that streams its payload need not know the last tick when it writes the header; a source that declares a lateness bound gives it on every RawPacket and Aux, whose ticks admission cannot otherwise see. |
| Producer binding | header `contract` | The digest of the declaration the producer was built with (below). Admission refuses a packet whose digest differs from the declaration the host links, so firmware with other counter meanings or layouts cannot pass as syntactically valid. Every packet carries it, so no single loss unbinds a stream. Admission also holds each packet to the declaration: declared counters with their cause and unit, declared Aux channels. |
| Config reference (I5) | header `config`, flag bit 1 | `Confirmed(t)`: transaction t confirmed the configuration and no later one has started. `Transition(t)`: t is under way, or it left the device unconfirmed. `Transition(0)`: nothing confirmed yet in this boot. A transaction that confirms opens the epoch of its own number, so one u64 names both. |
| Transition outcome (I5) | Config record | Requested, validated, attempted and effective values, outcome, confidence. Its header names t and the state t leaves: confirmed after `Committed`; unconfirmed (faulted) after `PartiallyApplied` or `EffectiveUnknown`. `Failed` confirms only a state known unchanged or verified restored: confirmed when the effective values were read back (`Exact`), or when nothing was written (`attempted` empty) and the configuration before t was confirmed; otherwise unconfirmed. Data acquired during the attempt precede the record and carry `Transition(t)`. |
| Witness: counter reading (I1, I3) | counter entries | Counter id, cause, unit, value cumulative since the boot, per-entry absent, saturated and wrapped flags (below). |
| Incident or gap (I3) | T1 only | An incident joins witnesses across stages, branches and sources, which no single producer sees. The wire carries the witnesses: seq gaps, counter readings, End tails. |
| Trigger (I9) | Trigger record | From a source that decodes. In a RawPacket stream, triggers stay in the raw words. |
| Aux (I7) | Aux record | Channel declared in `BackendContract`. It shares the packet's clock epoch and ticks, so its alignment with events is exact. |
| Heartbeat (I2) | Progress record, variant 1 | Liveness; bare, it names the last published seq. Never "the sensor had nothing more". |
| Watermark (I5) | Progress record, variant 2 | Every data packet covering a tick below `tick` is published (events and triggers by their ticks, RawPacket and Aux by their span), on the declared lateness bound. Requires a clock; sent only by a source that declares a bound, which then spans every RawPacket and Aux. |
| End and tail (I2) | End record | Written only by the source, on an orderly stop: it handed every packet up to `last_committed_seq` to its transport; seq gaps below it are losses after the source, which admission witnesses. A supervisor that sees the source die owns no seq of it, so it writes no End: it records a T1 termination observation under its own identity, naming the source's stream, boot and last admitted seq, with the tail uncertain. |
| Clock epoch (I4) | Clock record opening reason, header `clock_epoch` and `tick_hz` | Epochs numbered from 1 per stream and boot; `clock_epoch` is 0 exactly when `tick_hz` is 0 (no clock). |
| Clock mapping to host time (I4) | T1 only | Estimated on the host from bracketed arrival samples (offset, skew, uncertainty, validity). A producer has no host clock. |
| Host arrival stamp (I4) | T1 only | Stamped at admission. A producer cannot know when the host received its packet. |
| BackendContract publication | T1 only | Published once by the backend that admits the source (session open, MCAP metadata). A T0 producer's declaration is a `static` that its host backend crate links; the header `contract` binds the two. |

Sequence numbers, epochs and transactions are u64, never wrapped or reused; a source that would pass `u64::MAX` starts a new boot. Since every header carries `config` and `clock_epoch`, a lost Config or Clock record shows: later packets name a transaction or epoch never announced, after a seq gap with one seq for each record they assume.

## Packet

`fixed header (80) | counter entries (16 × n) | extensions | payload (payload_len) | CRC-32C (4)`. Little-endian, unsigned unless stated. `header_len` spans the first three parts and is a multiple of 8, so every u64 and the payload start on an 8-byte offset.

| Offset | Size | Field | Meaning |
|---|---|---|---|
| 0 | 4 | magic | `89 55 45 50` (`\x89UEP`) |
| 4 | 1 | major version | 1 |
| 5 | 1 | kind | payload kind code (below) |
| 6 | 2 | header_len | `80 + 16 n` + extensions = offset of the payload |
| 8 | 4 | payload_len | payload bytes |
| 12 | 2 | flags | bit 0 ticks present; bit 1 config confirmed; bit 2 CRC covers the payload; others 0 |
| 14 | 1 | n | counter entries |
| 15 | 1 | minor version | 1 for new packets; 0 for legacy packets |
| 16 | 4 | stream_id | |
| 20 | 4 | tick_hz | ticks per second in the clock epoch; 0 = no clock |
| 24 | 8 | boot_id | new on every start of the source |
| 32 | 8 | seq | see the barrier rule; a bare heartbeat repeats the last seq published (0 before any) |
| 40 | 8 | clock_epoch | a Clock packet opens it; 0 = none |
| 48 | 8 | config | transaction t: `Confirmed(t)` with flag bit 1, else `Transition(t)` |
| 56 | 8 | tick_lo | first tick covered, wraps counted in (0 without bit 0) |
| 64 | 8 | tick_hi | last tick covered, inclusive (0 without bit 0) |
| 72 | 8 | contract | digest of the producer's declaration (`BackendContract::digest`) |

**Counter entry** (16 bytes, at `80 + 16 i`): 0 `value` u64 (0 when absent) · 8 `counter` u16, the id declared in `Observation::counters`, ascending within a packet · 10 `cause` u16 · 12 `unit` u8 · 13 flags u8 (bit 0 absent, bit 1 saturated, bit 2 wrapped) · 14 reserved u16 = 0.
- `value` is cumulative since the boot began (the reset domain is the boot), so a lost packet loses no count. The producer keeps the total: it adds each read of a counter that clears on read, and the difference between successive reads (modulo `2^bits`) of a narrower counter that does not. One that cannot carry a hardware reset across starts a new boot.
- Flags are relative to that counter's previous published reading, polls in between included. Saturated: the hardware stopped at its maximum at least once, so the increase is a lower bound. Wrapped: it may have wrapped uncounted, so the increase is known only modulo `2^bits` (declared). A reading takes a seq like any packet, so a lost one leaves a gap, and a reader knows the flags across it are unknown.
- `cause` and `unit` repeat the declaration, so a reader without it still accounts by cause in the native unit. Causes 1 to 0x7FFF belong to the shared registry (`cause` module): 1 receiver discard, 2 queue overflow, 3 sequence gap, 4 missing frame marker, 5 buffer error, 6 link error, 7 filtered, 8 discontinuity (clear the decoder time base before these bytes), 9 possible discontinuity (doubt the boundary before these bytes), 10 withheld bytes, 11 deliberately planted synthetic drops. Codes 4 to 7 remain registered and reserved for future producers; no current component publishes them. Unassigned shared codes are refused. Codes 0x8000 to 0xFFFF are backend-local, with their meaning in the declaration. `cause::registered` supplies the same rule to wire validation and backend declaration checks.
- The T1 taxonomy also reserves `Stage::Filter` and `Cause::IntentionalFilter` for future filter evidence. No current processing component publishes these values; their use in conformance models does not make them production evidence.

**Extension** (from `80 + 16 n` up to `header_len`): 0 `kind` u16 (never 0) · 2 flags u8 (bit 0 critical) · 3 reserved u8 = 0 · 4 `len` u32 · 8 body (`len` bytes) · zero padding to a multiple of 8. A reader keeps and skips an extension it does not know, unless it is critical; an unknown critical extension fails decode (`UnknownCritical`). Registered: 1 `source_offset`, optional, RawPacket only, body u64, with `offset + payload_len` within u64. A registered kind appears at most once.

**Payload by kind** (1 to 4 data, 5 to 8 control):

| Kind | Code | payload_len | Layout |
|---|---|---|---|
| RawPacket | 1 | any | the original bytes at the acquisition boundary, partial tails kept |
| Decoded | 2 | 16 × events | per event: 0 x u16 · 2 y u16 · 4 p i16 · 6 pad u16 = 0 · 8 t u64 (raw tick of the clock epoch, at most `i64::MAX` so it converts into OpenEB's signed `EventCD`) |
| Trigger | 3 | 16 × edges | per edge: 0 id u8 · 1 value u8 (1 rising, 0 falling) · 2 reserved 6 · 8 t u64 (raw tick) |
| Aux | 4 | 8 + data | 0 channel u16 (never 0) · 2 reserved 6 · 8 the channel's bytes |
| Config | 5 | 20 + values | 0 outcome u8 · 1 confidence u8 · 2 reserved u16 · 4, 8, 12, 16 lengths u32 of requested, validated, attempted, effective · 20 the four values back to back |
| Clock | 6 | 8 | 0 wrap_bits u8 (1 to 64) · 1 reason u8 (0 unknown, 1 declared, 2 sensor reset, 3 source restart) · 2 reserved 6. Minor 0 has seven reserved zero bytes after wrap_bits and decodes with reason unknown. |
| Progress | 7 | 24 | 0 variant u8 (1 heartbeat, 2 watermark) · 1 reserved 7 · 8 tick u64 · 16 lateness u64 (both 0 for a heartbeat) |
| End | 8 | 32 | 0 last_committed_seq u64 · 8 tail u8 (1 complete, 2 uncertain) · 9 unit u8 · 10 hi present u8 · 11 reserved 5 · 16 lo u64 · 24 hi u64 (unit, lo, hi 0 when complete) |

Kind, unit, outcome and confidence codes start at 1, so zero is invalid for those fields. Clock reason 0 explicitly means unknown. Unit: 1 events, 2 words, 3 bytes, 4 frames, 5 packets. Outcome: 1 committed, 2 partially applied, 3 failed, 4 effective unknown. Confidence: 1 exact (read back), 2 bounded (inferred by a declared method), 3 unknown.

**CRC-32C** (Castagnoli: reflected polynomial `0x82F63B78`, init and final XOR `0xFFFFFFFF`; `"123456789"` gives `0xE3069283`) is a trailer, so a producer seals a packet after writing it. The header needs `payload_len` before the payload, so a producer that streams (FPGA fabric) holds each packet, at most the declared `Resources::max_packet` bytes, before sending it. In minor 1 every kind sets flag bit 2 and covers bytes `[0, header_len + payload_len)`, including the payload. New encoders refuse `Coverage::Header`, including the unsealed encoder. A DMA producer can write the header last, then compute the CRC over the complete packet.

Legacy minor 0 keeps its original integrity rule: RawPacket and Decoded may clear bit 2, covering only `[0, header_len)` (header, counters, extensions), as the original backend `Integrity` declares. All other kinds require bit 2. Readers retain these packets' coverage for admission; re-encoding requires an explicit change to `Coverage::Packet` and writes minor 1. Clock reason 0 also permits forwarding an unavailable legacy reason without inventing one. Current sources explicitly publish declared, reset or restart reasons.

**A decoder refuses** (and the encoder will not write):
- framing: a buffer shorter than 84 bytes; counters past the buffer; `header_len` short of the counters, past the buffer, or not ending where an extension ends; `payload_len` that disagrees with the buffer or the kind's layout. A buffer holds exactly one packet; transports frame packets and refuse a frame longer than the declared `max_packet` (`Resources::fits`), which neither the decoder nor admission sees.
- values: unsupported major or minor version; missing payload coverage in minor 1; reserved bytes, padding or unknown flag bits not zero; unknown codes; seq 0 except on a bare heartbeat; `clock_epoch` 0 without `tick_hz` 0 or the reverse; ticks without a clock, or `tick_lo > tick_hi`; `Confirmed(0)`.
- counters and extensions: counter id 0 or not ascending; cause 0 or an unassigned shared cause; an absent counter with a value or a flag; extension kind 0; an unknown critical extension; a registered one with the wrong length, flag or kind, repeated, or (`source_offset`) ending past u64.
- records: event or trigger ticks without a clock or outside the span; an event tick above `i64::MAX`; a watermark without a clock; confidence unknown unless the outcome is effective unknown, which has no effective values; a Config header naming transaction 0 or disagreeing with the outcome (Committed confirmed; PartiallyApplied and EffectiveUnknown unconfirmed; Failed confirmed when `Exact`, unconfirmed when something was written without a read-back); a Clock record with `clock_epoch` 0; Aux channel 0; trigger value other than 0 or 1; `last_committed_seq >= seq` on End.

## Admission

The packet decoder sees one packet and checks the single-packet rules; admission checks them again (`Packet::validate`, which also accepts legacy Header coverage that new encoders refuse) and refuses a packet that breaks them `Invalid`, since an in-process packet reaches it without a wire round trip. `Admission` (T0, a few words of state and the borrowed declaration, no allocation) checks the rules across packets of one stream and boot, fed in arrival order; `admit` returns `Admitted { lost, bytes }` or `Refused(violation)`, and only an admitted packet changes the state, so a refused one counts as lost.
- Sequence: a packet takes the next seq, a bare heartbeat the last one published. A larger seq is admitted with the seqs skipped named as lost: a loss witness, never an error. A seq at or below the last admitted (repeated or reordered) is refused (`Behind`).
- Gaps: each lost seq hides at most one record. The records a packet assumes unseen (Clock records of the epochs it opens without one, conclusions of the transactions it skips or names as confirmed) must fit in the seqs lost just before it, Clock records counted first.
- Source: stream and boot are the declaration's (`Source`); the header `contract` is its digest, every counter reading names a declared counter with its declared cause and unit, and every Aux record a declared channel (`Contract`); RawPacket and Decoded carry the declared CRC coverage (`CrcCoverage`).
- Clock epochs: never below the current one; a Clock record opens the next epoch, never one already opened; any other epoch opened needs a lost seq per missing Clock record; the tick rate is constant inside an epoch (`ClockEpoch`).
- Transactions: a reference names the current transaction in the state it is in (under way, confirmed or faulted) or starts the next one; a Config record concludes the current one once, or the next one at once; a concluded outcome never changes; a skipped transaction, or a confirmed reference outside a Config record, needs a lost seq per conclusion it assumes; a `Failed` without a read-back that wrote nothing is confirmed exactly when the state before it was, unless a gap hides that state (`Transaction`). A transaction referenced as under way after a gap with a seq to spare may have concluded unconfirmed in it; admission keeps both readings, and admits what follows either, until a Config record, a confirmed reference or the next transaction settles it.
- Watermarks: only on the declared lateness bound, never moving back within an epoch; no later data packet covers a tick below one; a source that declares a bound spans every RawPacket and Aux (`Watermark`). Data below a watermark is refused from the ordered stream, whose consumers rely on the promise; the archive keeps it as it arrived, and the violation is recorded at once, since a later gap that would show it may never come.
- End: nothing is admitted after it, and its `last_committed_seq` is not below the last seq admitted (`End`).
- Bytes: a RawPacket's source extent is compared with the furthest end of the extents admitted before it. Bytes between that end and its start are `Missing`; an extent that starts before that end is an `Overlap`, which never moves the end back. A RawPacket without an extent holds bytes somewhere past that end, before the next extent that starts at or past it, which therefore reports no `Missing`. A boot's first extent follows byte 0. The byte and seq witnesses describe the same losses and are never added together.

## BackendContract

Declared once per source, built as a `static` on a microcontroller: identity (stream, boot, sensor, serial, component versions); acquisition (boundary `SensorWords | ReceiverFrames | FpgaOutput | McuFiltered{ops}`, format name, preservation `ByteExact | EventExact | Derived`, never upgraded silently, aux channels with id, name and format); observation (counters with id, cause, name, unit, bit width, saturates; blind spots); clock (nominal tick rate, what opens an epoch, lateness bound or none, host-stamp provenance); configuration facilities (name, confirmation certainty, apply `Atomic | Interval | Stopped`); resources (max rate, scratch per algorithm, bus, memory and copy rules, largest packet in bytes); integrity (CRC coverage of RawPacket and Decoded; Header is retained for legacy minor-0 declarations, while new producers declare Packet).

**Digest** (`BackendContract::digest`, the header `contract`): FNV-1a 64 (offset basis `0xCBF29CE484222325`, prime `0x100000001B3`, one byte at a time) over this walk, in this order: sensor · versions (component, version) · boundary · format · preservation · aux (id, name, format) · counters (id, cause, name, unit, bits, saturates) · tick_hz · lateness · configuration (name, confirm, apply) · max_rate (rate, unit) · scratch (algorithm, bytes) · bus · max_packet · raw coverage · decoded coverage. A field written `name (a, b)` is a list of those tuples.
- An integer or a boolean (0 false, 1 true) is its u64 little-endian; a string its UTF-8 byte length as a u64, then those bytes as written, with no normalization; a list its item count as a u64, then each item; a tuple its items in order, with nothing between; an `Option` (lateness, max_rate) a u64 0, or a u64 1 then the value; an enum its fixed index as a u64, then its fields.
- Indices, fixed here and not by any language's declaration order: boundary SensorWords 0, ReceiverFrames 1, FpgaOutput 2, McuFiltered 3 (then ops, a list of strings); preservation ByteExact 0, EventExact 1, Derived 2; unit Events 0, Words 1, Bytes 2, Frames 3, Packets 4; confirm Exact 0, Bounded 1, Unknown 2; apply Atomic 0, Interval 1, Stopped 2; coverage Header 0, Packet 1.
- Left out: what a host fills at run time (stream, boot, serial) and the notes in words (blind spots, epoch causes, host-stamp provenance, memory rules), which change no byte's meaning, so editing a sentence never forces a fabric rebuild. Names, formats and versions stay in, since consumers key on them.

A producer computes it once from its `static` (a fabric build bakes it in as a constant); any change to a hashed field changes it, so admission refuses a producer built from another declaration.

## Versioning

The magic never changes. Major version is byte 4; minor version is byte 15, formerly reserved as zero. This implementation reads major 1 with minors 0 and 1 and writes major 1 minor 1. Other majors are `UnknownVersion`; other minors are `BadField("minor_version")`. Readers never guess. Minor 1 assigns Clock's existing byte 1 to the opening reason and requires payload CRC coverage; its fixed header and payload lengths do not grow. A minor-0 Clock reason remains unknown.

New optional extensions and new registry causes need no version change. A new critical extension makes readers that do not know it refuse packets carrying it. Other changes to tables or rules require an implemented version with explicit compatibility rules. Legacy bytes retain their original meaning.
