# Contract wire format

Every source in event-vision-sdk publishes its data as **packets**. A Linux
camera backend, a file replay, a synthetic generator and, later, a
microcontroller or FPGA all use the same packet layout. A source also
publishes a **declaration** of itself, a `BackendContract`. The host checks
every packet against that declaration before any consumer sees it. That
check is called **admission**.

This page specifies wire format v1. It is a draft: the crate says v1 may
still change until cross-backend fixtures pass and the format is frozen.

The crate is `unievent-contract`. It is `no_std` and allocates nothing, so
the same code runs on a host and on a small device. The byte table it
implements is `crates/unievent-contract/CONTRACT.md`. The fixtures in
`crates/unievent-contract/fixtures/` hold one packet of each kind.

## The parts of a packet

```text
fixed header (80) | counter entries (16 x n) | extensions | payload | CRC-32C (4)
```

All integers are little-endian and unsigned unless a row says otherwise.
`header_len` covers the first three parts. It is a multiple of 8, so every
64-bit field and the payload start on an 8-byte boundary.

### Fixed header

| Offset | Size | Field | Meaning |
|---:|---:|---|---|
| 0 | 4 | magic | `89 55 45 50` (`\x89UEP`). It never changes |
| 4 | 1 | version | 1 |
| 5 | 1 | kind | The record kind, 1 to 8 (table below) |
| 6 | 2 | header_len | `80 + 16 n` plus the extensions: where the payload starts |
| 8 | 4 | payload_len | Payload bytes |
| 12 | 2 | flags | Bit 0: ticks present. Bit 1: configuration confirmed. Bit 2: the CRC covers the payload. Other bits 0 |
| 14 | 1 | n | Number of counter entries |
| 15 | 1 | minor | Wire minor version. Writers emit 1; readers accept 0 and 1 |
| 16 | 4 | stream_id | Which stream |
| 20 | 4 | tick_hz | Ticks per second in this clock epoch. 0 means the source has no clock |
| 24 | 8 | boot_id | New each time the source starts |
| 32 | 8 | seq | Position in the stream, from 1 |
| 40 | 8 | clock_epoch | The clock epoch of the ticks. 0 exactly when `tick_hz` is 0 |
| 48 | 8 | config | A configuration transaction number `t`: `Confirmed(t)` when flag bit 1 is set, else `Transition(t)` |
| 56 | 8 | tick_lo | First tick the packet covers (0 without flag bit 0) |
| 64 | 8 | tick_hi | Last tick it covers, inclusive (0 without flag bit 0) |
| 72 | 8 | contract | The digest of the source's declaration |

A **clock epoch** is a stretch of sensor time with one continuous clock. A
reset opens a new one. Ticks are raw sensor ticks with the clock wraps
counted in. See [Clocks and epochs](../../concepts/clocks-epochs.md).

### Counter entry

A counter entry is one reading of a counter the source declared, for
example a receiver's discard counter. Each entry is 16 bytes, at offset
`80 + 16 i`:

| Offset | Size | Field | Meaning |
|---:|---:|---|---|
| 0 | 8 | value | The reading, cumulative since the boot. 0 when absent |
| 8 | 2 | counter | The counter's declared id. Ids ascend within a packet; 0 is invalid |
| 10 | 2 | cause | The declared cause code (below) |
| 12 | 1 | unit | 1 events, 2 words, 3 bytes, 4 frames, 5 packets |
| 13 | 1 | flags | Bit 0 absent (the counter could not be read). Bit 1 saturated. Bit 2 wrapped |
| 14 | 2 | reserved | 0 |

Readings are cumulative, so losing a packet loses no count. Saturated means
the hardware counter stopped at its maximum at least once since the
previous published reading, so the increase is a lower bound. Wrapped means
it may have wrapped without being counted, so the increase is known only
modulo `2^bits`.

The entry repeats the cause and unit of the declaration, so a reader
without the declaration can still account by cause. Cause codes 1 to
0x7FFF are a shared registry. Codes 0x8000 to 0xFFFF are local to one
backend, and their meaning is the counter's declaration. The registry in
the code (`unievent_contract::cause`) holds:

| Code | Name | Meaning |
|---:|---|---|
| 1 | `RECEIVER_DISCARD` | A receiver dropped data |
| 2 | `QUEUE_OVERFLOW` | A bounded queue or FIFO was full |
| 3 | `SEQUENCE_GAP` | Units missing from a receiver's own sequence numbers |
| 4 | `MISSING_FRAME_MARKER` | A buffer without its end-of-frame marker |
| 5 | `BUFFER_ERROR` | A buffer the driver flagged as errored |
| 6 | `LINK_ERROR` | Units corrupted on a link |
| 7 | `FILTERED` | Removed on purpose by a declared filter |
| 8 | `DISCONTINUITY` | The producer's decoder lost its time base before this packet's bytes. A consumer that decodes the bytes clears its own time base there |
| 9 | `POSSIBLE_DISCONTINUITY` | As 8, for a boundary the producer could not vouch for |
| 10 | `WITHHELD` | Bytes the producer received and did not publish, that may be data |
| 11 | `PLANTED_DROP` | Drops intentionally planted by a synthetic source for testing |

[Cause codes](../cause-codes.md) lists how each code maps to the loss
ledger.

### Extensions

Extensions sit between the counter entries and `header_len`. Each one is:
`kind` (u16, never 0), flags (u8, bit 0 critical), a reserved byte, `len`
(u32), the body of `len` bytes, then zero padding to a multiple of 8.

A reader keeps and skips an extension it does not know. If an unknown
extension is marked critical, the reader refuses the packet. v1 registers
one kind:

- **1, `source_offset`**: RawPacket only, 8-byte body. The offset of the
  payload's first byte in the source's byte stream, counted from the boot.
  The payload holds source bytes `[offset, offset + payload_len)`, so two
  packets show how many bytes were lost between them.

### Payload by kind

Kinds 1 to 4 are data. Kinds 5 to 8 are control records: a control record
at seq N applies after every packet below N and before every packet above
N.

| Kind | Code | payload_len | Layout |
|---|---:|---|---|
| RawPacket | 1 | any | The original bytes at the acquisition boundary, a partial last word included |
| Decoded | 2 | 16 x events | Per event: x u16, y u16, p i16, pad u16 = 0, t u64 (raw tick, at most `i64::MAX`) |
| Trigger | 3 | 16 x edges | Per edge: id u8, value u8 (1 rising, 0 falling), 6 reserved, t u64 |
| Aux | 4 | 8 + data | channel u16 (never 0), 6 reserved, then the channel's bytes |
| Config | 5 | 20 + values | outcome u8, confidence u8, reserved u16, four u32 lengths (requested, validated, attempted, effective), then the four values |
| Clock | 6 | 8 | wrap_bits u8 (1 to 64) at byte 0, reason u8 at byte 1 (0 Unknown, 1 Declared, 2 Reset, 3 Restart), 6 reserved. Minor 0 has 7 reserved bytes after wrap_bits and decodes with reason Unknown. Opens the header's clock epoch |
| Progress | 7 | 24 | variant u8 (1 heartbeat, 2 watermark), 7 reserved, tick u64, lateness u64 (both 0 for a heartbeat) |
| End | 8 | 32 | last_committed_seq u64, tail u8 (1 complete, 2 uncertain), unit u8, hi present u8, 5 reserved, lo u64, hi u64 |

Config outcome: 1 committed, 2 partially applied, 3 failed, 4 effective
unknown. Confidence: 1 exact (read back), 2 bounded, 3 unknown. Codes start
at 1, so a zeroed byte is never valid.

### Sequence numbers and heartbeats

Every packet takes the next seq, with one exception. A **bare heartbeat**
(a Progress heartbeat with no counter entries and no extensions) repeats
the last seq published, or 0 before any. So losing a bare heartbeat opens
no gap, and losing any other packet does. A heartbeat that carries a
counter reading takes the next seq like any packet.

A heartbeat says only that the source is alive. It never means the sensor
had nothing more to send.

### CRC-32C

The last 4 bytes are a CRC-32C (Castagnoli: reflected polynomial
`0x82F63B78`, initial value and final XOR `0xFFFFFFFF`). It covers bytes
`[0, header_len)`, or `[0, header_len + payload_len)` when flag bit 2 is
set. Minor 1 requires `Coverage::Packet` (flag bit 2 set) for every kind.
Legacy minor-zero RawPacket and Decoded packets may leave the payload out
when the source declares header-only coverage; the supplied `extension.bin`
fixture is such a packet.

## Annotated packet

`contract_wire_1` prints a packet field by field. It recomputes the CRC
bit by bit, decodes the packet with `Packet::decode`, and then shows what
the decoder does with three changes.

Source: `docs/examples/src/contract_wire_1.rs`

```rust,ignore
{{#include ../../../examples/src/contract_wire_1.rs}}
```

Run it from the repository root:

```bash
cargo run --manifest-path docs/examples/Cargo.toml --release --bin contract_wire_1 -- crates/unievent-contract/fixtures/extension.bin
```

**Output** (`extension.bin`, a RawPacket with an unknown extension and a
`source_offset`):

```text
crates/unievent-contract/fixtures/extension.bin: 124 bytes
off len  bytes                      field          meaning
   0   4  89 55 45 50                magic          \x89UEP
   4   1  01                         version        1
   5   1  01                         kind           1 = RawPacket
   6   2  70 00                      header_len     112: payload starts here
   8   4  08 00 00 00                payload_len    8
  12   2  03 00                      flags          ticks yes, config confirmed yes, CRC covers payload no
  14   1  00                         n              0 counter entries
  15   1  00                         reserved       must be 0
  16   4  02 00 00 00                stream_id      2
  20   4  40 42 0f 00                tick_hz        1000000
  24   8  08 07 06 05 04 03 02 01    boot_id        0x102030405060708
  32   8  09 00 00 00 01 00 00 00    seq            4294967305
  40   8  03 00 00 00 03 00 00 00    clock_epoch    12884901891
  48   8  05 00 00 00 05 00 00 00    config         Confirmed(21474836485)
  56   8  10 00 00 00 00 00 00 00    tick_lo        16
  64   8  20 00 00 00 01 00 00 00    tick_hi        4294967328
  72   8  13 12 11 10 0f 0e 0d 0c    contract       0x0c0d0e0f10111213
  80   2  01 7f                        ext kind     0x7f01 (not registered in v1)
  82   1  00                           ext flags    critical false
  83   1  00                           reserved     must be 0
  84   4  03 00 00 00                  ext len      3 body bytes
  88   3  aa bb cc                     ext body     kept, not interpreted
  91   5  00 00 00 00 00               padding      zeros to a multiple of 8
  96   2  01 00                        ext kind     0x0001 (source_offset)
  98   1  00                           ext flags    critical false
  99   1  00                           reserved     must be 0
 100   4  08 00 00 00                  ext len      8 body bytes
 104   8  00 04 00 00 01 00 00 00      ext body     offset 4294968320
 112   8  01 00 00 00 00 00 00 00    payload        8 bytes
 120   4  65 2c 02 16                crc32c         0x16022c65

CRC-32C over bytes 0..112 (header only):
  stored 0x16022c65, bit by bit 0x16022c65, crc32c() 0x16022c65

Packet::decode: seq 4294967305, coverage Header, 0 counter readings
  extension kind 0x7f01, critical false, 3 body bytes
  extension kind 0x0001, critical false, 8 body bytes
  RawPacket of 8 bytes, source bytes Some(4294968320..4294968328)

last payload byte changed, not resealed: Ok(4294967305)
seq byte changed, not resealed:          Err(Crc { stored: 369241189, computed: 507003529 })
unknown extension marked critical:       Err(UnknownCritical(32513))
```

The fixtures use values above 2^32 in selected 64-bit fields (seq,
clock_epoch, config, tick_hi, contract, source_offset), so a reader that
swaps bytes or truncates a field shows it at once.

Three lines at the end are worth reading closely:

- This packet's CRC covers the header only. A changed payload byte
  therefore still decodes. Header-only coverage is a declared choice for
  RawPacket and Decoded: it lets a DMA producer seal a packet without
  reading the payload back. Choose `Coverage::Packet` when the payload must
  be protected on the link.
- A changed header byte fails with `WireError::Crc`.
- The decoder keeps the unknown extension 0x7f01. Marked critical and
  resealed, the same packet fails with `UnknownCritical(32513)` (0x7f01).

`raw.bin` has two counter entries. The second is a backend-local cause
(0x8001) whose reading is absent. Its output from offset 80 to the CRC
line:

```text
  80   8  0c 00 00 00 00 00 00 00      value        counter entry 0: 12
  88   2  01 00                        counter      1
  90   2  01 00                        cause        0x0001
  92   1  05                           unit         5 (1 events, 2 words, 3 bytes, 4 frames, 5 packets)
  93   1  04                           flags        absent false, saturated false, wrapped true
  94   2  00 00                        reserved     must be 0
  96   8  00 00 00 00 00 00 00 00      value        counter entry 1: absent
 104   2  02 00                        counter      2
 106   2  01 80                        cause        0x8001
 108   1  03                           unit         3 (1 events, 2 words, 3 bytes, 4 frames, 5 packets)
 109   1  01                           flags        absent true, saturated false, wrapped false
 110   2  00 00                        reserved     must be 0
 112   3  11 22 33                   payload        3 bytes
 115   4  83 64 2a c5                crc32c         0xc52a6483

CRC-32C over bytes 0..115 (header and payload):
  stored 0xc52a6483, bit by bit 0xc52a6483, crc32c() 0xc52a6483
```

Its CRC covers the payload, so the same one-byte payload change fails:
`Err(Crc { stored: 3307889795, computed: 1750546386 })`.

## What a decoder refuses

`Packet::decode` reads exactly one packet. Trailing bytes are an error,
because transports frame packets. Every input gives a packet or a typed
`WireError`, never a panic. The decoder refuses:

- **Framing:** a buffer shorter than 84 bytes (`TooShort`); counter entries
  past the buffer (`CounterCount`); a `header_len` that is not a multiple
  of 8, runs past the buffer or does not end where an extension ends
  (`HeaderLen`); a `payload_len` that disagrees with the buffer or the
  kind's layout (`PayloadLen`); a wrong magic (`BadMagic`); another version
  (`UnknownVersion`); a CRC mismatch (`Crc`).
- **Values** (`BadField`): reserved bytes, padding or unknown flag bits not
  zero; unknown codes; seq 0 except on a bare heartbeat; `clock_epoch` 0
  without `tick_hz` 0, or the reverse; ticks without a clock, or
  `tick_lo > tick_hi`; `Confirmed(0)`.
- **Counters and extensions:** counter id 0 or not ascending; cause 0; an
  absent reading with a value or a flag; extension kind 0; a repeated or
  malformed registered extension; an unknown critical extension
  (`UnknownCritical`).
- **Records:** event or trigger ticks outside the span or without a clock;
  an event tick above `i64::MAX`; a watermark without a clock; a Config
  record whose header disagrees with its outcome; a Clock record in epoch
  0; Aux channel 0; a trigger value other than 0 or 1; an End whose
  `last_committed_seq` is not below its own seq.

`Packet::encode` writes only what `decode` accepts and requires
`Coverage::Packet` for every kind. `Packet::validate` checks the
single-packet rules: it accepts legacy header-only RawPacket and Decoded
packets that a minor-zero wire produced, but a packet that validates does
not necessarily satisfy the current encoder's coverage requirement. A
packet that is too long for the source's declared `max_packet` is the
transport's to refuse (`Resources::fits`): neither the decoder nor
admission sees the frame size.

## Admission

Admission checks the rules that span packets of one stream and boot. You
feed it packets in arrival order. `Admission::admit` returns
`Admitted { lost, bytes }` or `Refused(violation)`. Only an admitted packet
changes the state, so a refused packet counts as lost.

- **Sequence:** a larger seq than expected is admitted, and the skipped
  seqs are reported in `lost`. A gap is a loss witness, not an error. A bare
  heartbeat may repeat the last admitted seq. A lower seq, or a non-bare
  packet that repeats the last, is refused `Behind`.
- **Source:** stream and boot must be the declaration's (`Source`). The
  header `contract` must be the declaration's digest, and every counter
  reading must name a declared counter with its declared cause and unit
  (`Contract`). RawPacket and Decoded must carry the declared CRC coverage
  (`CrcCoverage`).
- **Clock epochs** never go back, a Clock record opens an epoch, and the
  tick rate is constant inside an epoch (`ClockEpoch`). A packet may jump
  to a higher epoch when the lost sequence numbers before it can account
  for the skipped Clock records.
- **Configuration transactions** follow their order (`Transaction`).
- **Watermarks** appear only when the source declares a lateness bound, and
  never move back (`Watermark`).
- **End:** nothing is admitted after it (`End`).
- **Bytes:** a RawPacket's `source_offset` is compared with the furthest
  byte admitted before it. Bytes between are `Missing`, unless a previous
  RawPacket had no `source_offset` and those bytes may belong to it; an
  extent that starts earlier is an `Overlap`. The byte witness and the seq
  witness describe the same loss. Never add them together.

`contract_wire_2` declares a source, then sends a short stream through the
wire and admission.

Source: `docs/examples/src/contract_wire_2.rs`

```rust,ignore
{{#include ../../../examples/src/contract_wire_2.rs}}
```

**Output:**

```text
declaration digest 0x4431b02e0e0dd027 over 227 bytes
seq 1 Clock opens epoch 1         92 bytes  Admitted { lost: None, bytes: None }
seq 2 RawPacket, bytes 0..16     116 bytes  Admitted { lost: None, bytes: None }
seq 4 RawPacket, bytes 40..56    132 bytes  Admitted { lost: Some((3, 3)), bytes: Some(Missing { start: 16, end: 40 }) }
seq 4 bare heartbeat             108 bytes  Admitted { lost: None, bytes: None }
seq 4 again, with a reading      124 bytes  Refused(Behind)
seq 5 undeclared counter         124 bytes  Refused(Contract)
seq 5 other declaration          124 bytes  Refused(Contract)
seq 5 heartbeat with a reading   124 bytes  Admitted { lost: None, bytes: None }
seq 6 End, last committed 5      116 bytes  Admitted { lost: None, bytes: None }
seq 7 after End                  124 bytes  Refused(End)
state: seq 6, epoch 1, furthest byte 56, ended true
a 4096-byte frame fits max_packet: true, a 4097-byte one: false
```

Read it line by line:

- Seq 3 never arrives. Seq 4 is admitted with `lost: Some((3, 3))`, and
  its source offset shows the same loss in bytes: 16 to 40.
- The bare heartbeat repeats seq 4 and is admitted.
- A heartbeat with a counter reading is not bare, so it must take seq 5.
  At seq 4 it is refused `Behind`.
- Counter 2 is not declared, and the other packet carries a different
  digest. Both are refused `Contract`. Neither changed the state, so seq 5
  is still free for the next packet.
- After End, nothing is admitted.

## The declaration and its digest

A `BackendContract` says what a source is and what it can see:

- **identity:** stream, boot, sensor name, serial, component versions;
- **acquisition:** where the exact bytes are taken (`SensorWords`,
  `ReceiverFrames`, `FpgaOutput`, `McuFiltered { ops }`), their format name
  (`EVT21`), how exact they are (`ByteExact`, `EventExact`, `Derived`), and
  auxiliary channels;
- **observation:** the counters it can read, and its blind spots in words;
- **clock:** the nominal tick rate, what opens an epoch, the lateness
  bound, and where host stamps come from;
- **configuration:** its facilities, each with how a change is confirmed
  and when it applies (`Atomic`, `Interval`, `Stopped`);
- **resources:** maximum rate, scratch memory, bus, memory rules and the
  largest packet;
- **integrity:** the CRC coverage of RawPacket and Decoded.

Every field borrows, so a microcontroller can declare itself as a `static`.

`BackendContract::digest` is FNV-1a 64 (offset basis
`0xCBF29CE484222325`, prime `0x100000001B3`) over a fixed walk of the
declaration. `walk` hands you those bytes, so an archive can store them and
a reader can recheck the digest without the producer's build. The walk
leaves out what a host fills in at run time (stream, boot, serial) and the
notes in words (blind spots, epoch causes, host-stamp provenance, memory
rules). Editing a sentence therefore never changes the digest. Every enum
is hashed by a fixed index, so reordering variants in Rust changes
nothing. The example's declaration walks 227 bytes.

## Rust API

| Item | Use |
|---|---|
| `Packet::encode(&mut buf)` | Writes the packet and its CRC. With an empty buffer it returns `TooShort { needed }`, which sizes one |
| `Packet::wire_len()` | The length with the CRC, after checking the rules once |
| `Packet::decode(&buf)` | A zero-copy view of one packet from a link, every rule checked |
| `Packet::validate()` | The single-packet rules for a packet built in memory |
| `Packet::encode_unsealed` / `Packet::sealing_crc` | Write a checked packet without its CRC, then compute the CRC later: for a holder that keeps packets in its own memory and seals only those that cross a link |
| `Packet::decode_trusted` / `decode_unsealed` | Parse bytes this process wrote itself. Neither the CRC nor the rules are checked again. Never use them on bytes from a link |
| `Packet::source_bytes()` | The source byte range of a RawPacket, from its `source_offset` |
| `Admission::new(&decl)`, `admit(&packet)`, `state()` | Cross-packet rules, one call per packet in arrival order |
| `Admission::resume(state, shed, lost, bare)` | Continue from a stored state after a recorder shed packets |
| `BackendContract::digest()`, `walk()` | The binding between producer and host |
| `Resources::fits(len)` | The transport's frame-size check |
| `crc32c(&bytes)` | The CRC the trailer uses |

## Versioning

The magic never changes. A reader accepts only major versions it implements
and refuses others with `UnknownVersion(value)`. Unsupported minor versions
are refused with `BadField("minor_version")`. New optional extensions and new
registry causes need no new version. A new critical extension makes older
readers refuse the packets that carry it. Any other change to the tables
or rules is a new version.

## See also

- [Archive and XDC1 format](archive-xdc1.md): how the archive stores these
  packets byte for byte.
- [Runtime errors](../errors-runtime.md): `WireError` and `Violation` with
  their causes and remedies.
- [Completion](../../concepts/completion.md): what End's `tail` means for
  a stream.
- [Rust API](../rust-api.md): an entry point for every crate.
