# Your first file

This page reads a RAW recording from Rust in bounded memory, and then reads
what the SDK says it could not deliver. The file is the 96 KiB GenX320 slice
that ships with the repository, so you can run everything straight after
building.

## The program

Source: `docs/examples/src/first_file_1.rs`

```rust
{{#include ../../examples/src/first_file_1.rs}}
```

What it does, step by step:

1. `RawReader::open` reads the header and picks the encoding (EVT2, EVT 2.1
   or EVT3) and the sensor size. It refuses a file whose encoding it cannot
   find; it never guesses.
2. `next_chunk` reads up to 256 KiB of the file, decodes it, and appends the
   events to the batch. It returns `false` at the end of the file. The
   program empties the batch after each chunk, so memory stays bounded however
   large the file is. It also handles the batch from the last call, because
   the end-of-file step can still deliver events.
3. Triggers, OTHERS words (monitoring words that are not events) and the
   start of each clock epoch (a stretch with one continuous sensor clock) are
   **marks**, kept beside the events in `batch.marks()`. `clear()` removes
   them too, so the program counts them first.
4. `reader.ledger()` is the **loss ledger**: one record per stage and cause
   of loss, each with a lower and an upper bound on the events it stands for.

The `count` helper prints a bound in words: "exactly 5 events",
"5 to 9 events", or "at least 0 events, no upper bound".

## Run it

```bash
cargo run --manifest-path docs/examples/Cargo.toml --release --bin first_file_1 -- crates/unievent-backend-genx320/fixtures/hand_wave2_slice.raw
```

**Output:**

```text
format:   Evt21, 320x320
events:   11269, from 0 to 16219 us
marks:    0 triggers, 0 OTHERS words, 1 clock epochs
shift:    2686400 us (event time = sensor time - shift)
record:   Io / Unknown: at least 0 events, no upper bound
tail:     unknown, from sensor time 2702592 us (event time 16192 us) on
lost:     at least 0 events, no upper bound
clean:    false
```

## Reading the output

- **`format`.** The file is EVT 2.1 from a 320x320 sensor.
- **`events`.** 11,269 contrast-detection (CD) events, over 16,219 µs.
- **`marks`.** One clock epoch, opened by the first TIME_HIGH word. A
  TIME_HIGH word carries the upper bits of the sensor clock; the other words
  carry only the lower bits.
- **`shift`.** By default the reader subtracts the time of the first
  TIME_HIGH word from every event, so the recording starts near 0. Within
  a single epoch this is a constant offset; a clock reset can rebase the
  origin. The ledger keeps sensor time, the camera's own clock. To read
  sensor time in the events too, open the file with
  `RawReader::open_with(path, TimeBase::Absolute)`; see
  [Reading RAW files](../guides/read-raw.md#time-base).
- **No `Decode / BeforeTimeBase` record.** The file starts with words that
  come before its first TIME_HIGH word. They held 5 CD events with no time
  reference. The decoder drops them and counts them exactly in a ledger note,
  not a loss, because the acquisition begins at the first time word (the [live path](first-live.md) records the same 5 events as a loss of exactly 5). The slice was cut out of
  a longer recording, which is why it starts mid-stream.
- **`Io / Unknown`.** The end of the file. See the next section.
- **`lost`.** All records together: at least 0 events, no upper bound. This
  total is not always the sum of the records: two records that may describe
  the same events are never added.
- **`clean`.** `false`. `is_clean()` is true only for a ledger with no
  incident and no anomaly. The unknown tail is an incident, so a RAW file read
  to its end is never clean. Read the records, not this flag.

### The unknown tail

A RAW file has no end marker. A file cut between two words leaves no trace in
its bytes, so the reader cannot tell a complete file from a truncated one.
Once the reader reaches the end of the file, the ledger holds one
`Io / Unknown` record for it: at least 0 events, no upper bound. It does not
mean an I/O error happened. Lower bound 0 means no loss was proven; the open
upper bound means a cut cannot be ruled out.

For EVT 2.1 the record has a position: it starts at the last TIME_HIGH word
of the file. Here that is sensor time 2,702,592 µs, which is 16,192 µs in
event time, 27 µs before the last event. Anything the file may have lost lies
after that time. For EVT2 and EVT3 the tail has no position.

The tail is a record of the file, not of the decoder. `event-vision-sdk info`,
`event-vision-sdk hash` and `read_all()` all include it, because they decode
through the reader that adds the tail.

## A larger file

The same program on `hand_spinner.raw`, one of Prophesee's published RAW
samples (EVT2, 640x480, about 12 million events; not in the repository, see
[Sample recordings](../index.md#sample-recordings)):

```text
format:   Evt2, 640x480
events:   11965597, from 16 to 4999999 us
marks:    0 triggers, 0 OTHERS words, 1 clock epochs
shift:    0 us (event time = sensor time - shift)
record:   Io / Unknown: at least 0 events, no upper bound
tail:     unknown, no position
lost:     at least 0 events, no upper bound
clean:    false
```

Its first TIME_HIGH word is at sensor time 0, so the shift is 0. The decoder
found no loss. Only the end of the file stays open, and in EVT2 it has no
position.

## The same from the command line

`event-vision-sdk info` reads the file, prints its header, counts and first and last
events, and prints the ledger as JSON:

```bash
event-vision-sdk info crates/unievent-backend-genx320/fixtures/hand_wave2_slice.raw
```

```text
file=crates/unievent-backend-genx320/fixtures/hand_wave2_slice.raw
header.camera_integrator_name=rp1-cfe
header.date=2026-10-07 13:42:47
header.format=EVT21;height=320;width=320
header.generation=320.0
header.plugin_integrator_name=Prophesee
header.plugin_name=hal_plugin_prophesee
header.sensor_name=GenX320
header.serial_number=genx320 10-003c
format=Evt21 geometry=Some(Geometry { width: 320, height: 320 }) word_order=Native
header_bytes=245 payload_bytes=98304
events=11269 on_events=5924 triggers=0 time_shift_us=Some(2686400)
first_txyp=Some((0, 123, 239, 0)) last_txyp=Some((16219, 41, 18, 1))
decode_wall_s=0.000 ev_per_s=74347995
lost_lo=5 lost_hi=unbounded (a file cut on a word boundary leaves no trace in its bytes, so its end stands as Io/Unknown)
ledger={"records":[{"stage":"Decode","cause":"BeforeTimeBase","frames":0,"packets":0,"words":5,"bytes":0,"events":5,"events_hi":5,"events_kind":"exact","first_offset":null},{"stage":"Io","cause":"Unknown","frames":0,"packets":0,"words":0,"bytes":0,"events":0,"events_hi":null,"events_kind":"at_least","first_offset":98304}],"anomalies":[],"overlaps":[]}
```

The numbers match the program's: 11,269 events, a shift of 2,686,400 µs,
5 events lost before the first TIME_HIGH, and the open tail. The timing
values (`decode_wall_s`, `ev_per_s`) change from run to run. `overlaps` is
empty: the two records are disjoint (one is at the start, the other at the
end), so summing their lower bounds gives the total.

## Next

- [Loss ledger](../concepts/loss-ledger.md): counts, incidents, witnesses and
  overlaps.
- [Reading RAW files](../guides/read-raw.md): time bases, chunk sizes, legacy
  word order and every ledger record a RAW file can carry.
- Other formats: [DAT](../guides/read-dat.md), [AEDAT 4](../guides/read-aedat4.md),
  [HDF5](../guides/read-hdf5.md).
- [Your first live capture](first-live.md).
