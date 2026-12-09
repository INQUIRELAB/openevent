# RAW, DAT and EVCD formats

Binary specifications for two Prophesee-origin file formats, RAW and DAT,
which the SDK reads and writes, and for the 16-byte EVCD record layout, which
it writes.

## RAW format

### Header

Lines of the form `% key value`. The reader takes `%` lines until it meets
`% end` or the first line that does not start with `%`, so a `% end` line
(with `\n` or `\r\n`) is accepted but not required. A header longer than
1 MiB is refused with `RawError::Io`.

The header keys the reader uses:

| Key | Example | Meaning |
|---|---|---|
| `format` | `EVT3;height=720;width=1280` | Wire encoding and parameters. Decides the format when present |
| `evt` | `2.0` | Format of older files that have no `format` line: `2.0`, `2.1` or `3.0` |
| `geometry` | `1280x720` | Sensor size (`WxH`), used when the `format` line gives none |
| `endianness` | `legacy` | A separate line; selects the legacy word order of EVT2.1 |
| `system_ID` | `28` | Decimal id looked up in a built-in table when nothing else gives the format or size |
| `integrator_name`, `plugin_integrator_name`, `camera_integrator_name` | `Prophesee` | Restrict the `system_ID` fallback |

A standalone `Width` or `Height` line is not a RAW geometry source. (The DAT
reader does read those two keys; see below.)

The reader resolves the format and geometry in this order.

1. **A `format` line.** Its value is `NAME;key=value;...`, for example
   `EVT3;height=720;width=1280` or
   `EVT21;height=320;width=320;endianness=legacy`.
   - `NAME` is `EVT2`, `EVT21` or `EVT3`. Any other name is
     `UnsupportedFormat`.
   - `width` and `height` are `u16` values. An unreadable value is
     `BadHeader`.
   - `endianness=legacy` is accepted for `EVT21` only. It swaps the two 32-bit
     halves of every 64-bit word. `endianness=little` is the normal order. Any
     other value, including `legacy` on `EVT2` or `EVT3`, is
     `UnsupportedFormat`.
   - A separate `endianness legacy` line also selects the legacy order for
     `EVT21`.
   - When the value gives no complete `width` and `height`, the reader takes
     the size from the `geometry` line, and failing that from the
     `system_ID` table.
2. **No `format` line (older files).** The `evt` line gives the format; any
   value other than `2.0`, `2.1` or `3.0` is `UnsupportedFormat`. The
   `geometry` line gives the size, and an `endianness legacy` line selects the
   legacy word order (only EVT2.1 uses it). If there is no `evt` line
   either, the format comes from `system_ID`; if that gives none, the error is
   `NoFormat`.
3. **The `system_ID` fallback.** The header value is read as a decimal number
   and looked up in a built-in table. Each known id maps to a format and to a
   size of 640 x 480 or 1280 x 720; an id not in the table gives nothing. The
   fallback applies only when none of the three integrator lines names an
   integrator other than `Prophesee`.

With no size from any source the reader uses 2048 x 2048
(`Geometry::MAX_EVT`).

`write_raw` writes any extra header fields you pass, then `evt`, `format`
(with `height` and `width` inline), `geometry`, for EVT2.1 an `endianness`
line (`little` or `legacy`), and `% end`.

### Body

After the header: raw EVT byte stream, decoded according to the declared
format.

### EVT2 (4-byte words)

Each word is a 32-bit little-endian value. The top 4 bits are the type:

| Type | Name | Fields |
|---|---|---|
| 0x0 | CD_OFF | timestamp_low[27:22], x[21:11], y[10:0] |
| 0x1 | CD_ON | timestamp_low[27:22], x[21:11], y[10:0] |
| 0x8 | EVT_TIME_HIGH | timestamp_high[27:0] (timestamp bits 33 to 6) |
| 0xA | EXT_TRIGGER | timestamp_low[27:22], id[12:8], value[0] |
| 0xD | IMU | Not decoded. Counted as a reserved word |
| 0xE | OTHERS | timestamp_low[27:22], class[16], subtype[15:0] |
| 0xF | CONTINUED | payload[27:0]. Optional word after an OTHERS word |

Other type values (0x2 to 0x7, 0x9, 0xB, 0xC) are reserved. The decoder
counts them and drops them.

Tick rate: 1 MHz (`EVT_TICK_HZ = 1_000_000`).

### EVT2.1 (8-byte words)

A plain stream of 64-bit little-endian words. There is no frame header and
no payload framing in the format itself. The top 4 bits (63:60) are the
type:

| Type | Name | Fields |
|---|---|---|
| 0x0 | CD_OFF | timestamp_low[59:54], x[53:43] (32-pixel aligned base), y[42:32], valid_mask[31:0] |
| 0x1 | CD_ON | timestamp_low[59:54], x[53:43] (32-pixel aligned base), y[42:32], valid_mask[31:0] |
| 0x8 | EVT_TIME_HIGH | timestamp_high[59:32] |
| 0xA | EXT_TRIGGER | timestamp_low[59:54], id[44:40], value[32] |
| 0xE | OTHERS | timestamp_low[59:54], class[48], subtype[47:32], payload[31:0] |
| 0xF | CONTINUED | Skipped by the decoder |

One CD word carries up to 32 events of the same row, polarity and
timestamp: bit `k` of the mask is the pixel at `x + k`. A RAW header can
declare `endianness=legacy`, which swaps the two 32-bit halves of every
word.

A live camera on Linux can deliver these words in capture buffers that end
with a marker word. That is a capture transport. The SDK's capture code reads
it; the file format has no such framing.

### EVT3 (2-byte words)

Each word is 16-bit little-endian. The top 4 bits are the type; the low
12 bits are the content. The decoder is stateful: y, the vector base and
the time words set state that later words use.

| Type | Name | Bits |
|---|---|---|
| 0x0 | EVT_ADDR_Y | y[10:0], orig[11]. The decoder takes all 12 bits as the row |
| 0x2 | EVT_ADDR_X | x[10:0], polarity[11]. One event at the current y and time |
| 0x3 | VECT_BASE_X | x[10:0], polarity[11]. Sets the base of the next vector |
| 0x4 | VECT_12 | valid_mask[11:0] |
| 0x5 | VECT_8 | valid_mask[7:0] |
| 0x6 | EVT_TIME_LOW | time bits 11:0 |
| 0x8 | EVT_TIME_HIGH | time bits 23:12 |
| 0xA | EXT_TRIGGER | id[11:8], value[0] |
| 0xE | OTHERS | subtype[11:0]. Optional CONTINUED words follow |
| 0x7 | CONTINUED_4 | payload[3:0] |
| 0xF | CONTINUED_12 | payload[11:0] |

A vector is a group of three words, VECT_12, VECT_12, VECT_8. Together they
carry a 32-bit mask (12 + 12 + 8 bits). Bit `k` is the pixel at the base
plus `k`, then the base advances by 32. An OTHERS word takes the payload of
the CONTINUED words that follow it (12, 12 and 4 bits). A type 0x1
word (EM_ADDR_Y) is not a CD row: the decoder skips address words and vectors
until the next EVT_ADDR_Y and counts their events as `UnsupportedEventClass`
losses. A row word whose value is at or beyond the height makes the decoder
drop the single events and vectors that follow it, up to the next row word,
and count them as `OutOfGeometry` losses. A row word with the orig bit set has
a value of 2048 or more, so it is dropped when the height is 2048 or less.

### Writer

`write_raw(path, &FormatSpec, &EventSlice, extra)` encodes an `EventSlice` to
a RAW file with the appropriate header and returns the payload size in bytes.
The events must be sorted by time, with no negative timestamp and with x and
y below 2048 and inside the slice's geometry; the writer refuses anything else
with an `Encode` error. Preservation: **EventExact**: every event value
round-trips, but the wire encoding may differ from the original. Read the file back with
the `Absolute` time base to get the written timestamps. See
[Written file formats](../written-formats.md) for the conditions.

## DAT format

### Header

Same `% key value` format as RAW, read the same way. The DAT reader uses
these keys:

| Key | Meaning |
|---|---|
| `Width`, `Height` | Sensor size. The reader uses it only when both are present and readable as `u16`; otherwise it uses 16384 x 16384, the full 14-bit address space |
| `Version` | Optional. A present value must be `2` |

Coordinates outside the declared size are delivered and counted in the
`out_of_geometry` anomaly. `write_dat` writes a description line, then
`Version`, `Date`, `Height` and `Width`.

### Record prefix

2 bytes after the header: `type` (u8) and `size` (u8, must be 8). The type
applies to every record in the file.

### Records (64-bit LE)

| Type | Kind | Bit layout |
|---|---|---|
| 0x00 | Event2d | ts[31:0], x[45:32], y[59:46], p[63:60] |
| 0x0C | CD | ts[31:0], x[45:32], y[59:46], p[63:60] |
| 0x0E | Trigger | ts[31:0], p[35:32], id[63:58] |

Types 0x00 and 0x0C use the same layout and the reader treats them alike.

- **Timestamps:** 32-bit microsecond counter, read as stored. It wraps
  after 2^32 µs (about 71 min 35 s over the full unsigned range). A longer
  recording shows a backward step, which the reader counts as a time
  regression.
- **Coordinates:** x is 14 bits (max 16383), y is 14 bits.
- **Polarity:** 4 bits for CD records, but only 0 (off) and 1 (on) are
  standard. The reader delivers any other value unchanged and counts it in
  the `polarity_not_binary` anomaly. For trigger records the 4-bit value is
  converted to a boolean (`value != 0`) and does not increment
  `polarity_not_binary`.
- **Version:** a missing `Version` header line is accepted. A present one
  must be `2`. Record **size** must be 8.

### Writer

`write_dat(path, &EventSlice, date)` encodes CD events into DAT format and
returns the payload size in bytes.
Limitations: 14-bit x/y (larger values are refused before the file is
created), binary polarity, times from 0 to 2^32 - 1 µs (others are refused).

## EVCD (EventCD binary layout)

`EventCD` is the in-memory struct. It is used for zero-copy interchange
with code that expects the memory layout of Prophesee's OpenEB library:

```rust,ignore
#[repr(C)]
pub struct EventCD {
    pub x: u16,     // offset 0
    pub y: u16,     // offset 2
    pub p: i16,     // offset 4
                    // offset 6: 2 padding bytes (repr(C), no field)
    pub t: i64,     // offset 8
}   // total: 16 bytes, align 8
```

The struct has no `pad` field. The two bytes at offset 6 are padding that
`repr(C)` inserts so that `t` is 8-byte aligned. That library's `EventCD`
struct has the same layout, byte for byte.

When the SDK writes events as 16-byte records, it zeroes the padding.
`EventCD::to_le_bytes()` does this, and so does the CLI command:

```text
event-vision-sdk dump-evcd FILE OUT [--stream NAME]
```

`dump-evcd` reads a RAW, DAT, AEDAT 4 or HDF5 file and writes every CD
event as one 16-byte record (x, y, p, 2 zero bytes, t; little-endian),
with no header. `--stream` names the AEDAT 4 event stream. It prints the
event count and the loss ledger summary. It refuses an `OUT` that names
`FILE`, and writes through a temporary file, so a failed run leaves no
partial `OUT`.
