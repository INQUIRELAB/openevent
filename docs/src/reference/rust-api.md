# Rust API

event-vision-sdk is a Cargo workspace with the SDK crates, Studio and the `xtask` helper. This page tells you which crate to start from for each job,
and shows one complete, compiled program for every library crate you are
meant to use. Each program's output below is the output it printed when it
ran.

The crates are not on crates.io (`publish = false`). Depend on them by
path, as the book's examples crate does:

```toml
[dependencies]
unievent-core = { path = "../../crates/unievent-core" }
unievent-raw = { path = "../../crates/unievent-raw" }
```

For the full item-by-item reference, build the API documentation:

```bash
cargo doc --no-deps --workspace --exclude xtask --open
```

This documents the workspace packages, including Studio, except `xtask`. Some documentation links
reference private items and produce warnings; the warnings do not stop the
build.

## Which crate to start from

| You want to | Start from | Shown in |
|---|---|---|
| Hold events, geometry and counts, or write a decoder sink | `unievent-core` | [below](#unievent-core) |
| Number clock epochs, or map sensor ticks to host time | `unievent-clock` | [below](#unievent-clock) |
| Keep decoded events as columns, with triggers and epochs in order | `unievent-stream` | [below](#unievent-stream) |
| Account for lost data | `unievent-evidence` | [below](#unievent-evidence), [Loss ledger](../concepts/loss-ledger.md) |
| Decode or encode EVT 2, EVT 2.1 and EVT 3 bytes | `unievent-evt` | [below](#unievent-evt) |
| Read RAW or DAT files, write RAW or DAT | `unievent-raw` | [Reading RAW files](../guides/read-raw.md), [Reading DAT files](../guides/read-dat.md) |
| Read AEDAT 4 files | `unievent-aedat` | [Reading AEDAT 4 files](../guides/read-aedat4.md) |
| Read Prophesee HDF5/ECF files | `unievent-hdf5` | [Reading HDF5/ECF files](../guides/read-hdf5.md) |
| Build event counts, time surfaces and voxel grids | `unievent-repr` | [Building representations](../guides/representations.md) |
| Filter by region, mask and background activity | `unievent-filter-k` | [Filtering events](../guides/filters.md) |
| Exchange packets between a source and a host | `unievent-contract` | [Contract wire format](formats/contract-wire.md) |
| Write or recover an archive | `unievent-record` | [Recovering archives](../guides/read-archive.md), [below](#unievent-session) |
| Code an archive payload | `unievent-codec` | [below](#unievent-codec) |
| Decode an LZ4 block | `unievent-lz4` | [below](#unievent-lz4) |
| Check a configuration profile | `unievent-profile` | [below](#unievent-profile), [Configuration](configuration.md) |
| Decode capture frames and account for receiver faults | `unievent-capture` | [below](#unievent-capture) |
| Implement or test a packet source | `unievent-backend` | [below](#unievent-backend), [Writing a backend](../contributing/backend.md) |
| Replay a recording as a live source | `unievent-backend-replay` | [below](#unievent-backend-replay), [Replay](../guides/replay.md) |
| Drive a GenX320 sensor | `unievent-backend-genx320` | [below](#unievent-backend-genx320), [Live camera](../guides/live-camera.md) |
| Generate a seeded test source | `unievent-backend-synthetic` | [below](#unievent-session) |
| Run a live session with bounded storage and a recorder | `unievent-session` | [below](#unievent-session) |

`unievent-cli` builds the `event-vision-sdk` command ([CLI](cli.md)), `unievent-py`
builds the Python extension ([Python API](python-api.md)),
`event-vision-sdk-studio` builds Studio ([Studio](../guides/studio.md)), and `xtask`
runs the test gate ([Test gate](../contributing/test-gate.md)). `unievent-conformance` is the
test suite's support code: reference decoders, generators and plants. It
is public so the tests can use it, and it is not an API to build on.

[Feature flags and platform gates](features.md) lists what each crate
builds without `std` or `alloc`, and what builds on Linux only.

## Running the examples

Every program is in `docs/examples/src/`, with a `[[bin]]` entry in
`docs/examples/Cargo.toml`. Build and run one from the repository root:

```bash
cargo run --manifest-path docs/examples/Cargo.toml --release --bin rust_api_1
```

The programs that read a file take it as their first argument. The
outputs below use `crates/unievent-backend-genx320/fixtures/hand_wave2_slice.raw`,
a 96 KiB EVT 2.1 recording from a GenX320 that is in the repository. No
program takes a camera.

## unievent-core

The shared vocabulary: `EventCD` (OpenEB's 16-byte event), `Geometry`,
`Count` (a count as an interval with its unit), the identifiers
(`StreamId`, `BootId`, `ClockEpochId`, `ConfigEpochId`), and the `Sink`
trait every decoder writes into. `no_std`.

A decoder calls `Sink::cd_vector(x0, y, p, t, mask)` for up to 32 events on
one row: bit `i` of `mask` is the event at `x0 + i`. `cd` (one event) has a
default that calls `cd_vector`. Triggers, OTHERS words, clock epochs and
`flush` have their own methods. `Each` hands every CD event to a closure
and counts the other classes; `CountSink` counts without expanding the
masks.

Source: `docs/examples/src/rust_api_1.rs`

```rust,ignore
{{#include ../../examples/src/rust_api_1.rs}}
```

**Output:**

```text
EventCD bytes: 03 00 02 00 01 00 00 00 e8 03 00 00 00 00 00 00
geometry 320x320: contains (319, 0) true, contains (320, 0) false
exact 5: Count { unit: Events, lo: 5, hi: Some(5) }, contains 5 true
at least 0: Unknown, hi None
between 9 and 3: None
Each delivered [(32, 7, 1, 100), (33, 7, 1, 100), (35, 7, 1, 100)]
Each set aside: Excluded { triggers: 1, others: 0, epochs: 1 }
CountSink: events 33, on 1, calls 2, others 1
```

`Count::between(Unit::Events, 9, 3)` returns `None`: an interval whose
lower bound is above its upper bound does not exist. `at_least(..., 0)` is
the honest "unknown": no loss proven, no upper bound.

## unievent-clock

Clock epochs and host-time mappings. A clock epoch is a stretch of sensor
time with one tick unit and no jump; a reset opens a new one. `Epochs`
issues their ids and never issues one twice. `HostMapping::fit` relates
ticks to host time from samples. `no_std`, no allocation.

A sample with `before_ns` brackets its tick between two host times. With
brackets, the fit has a finite uncertainty. With arrival stamps alone, it
cannot bound the transport delay, so the uncertainty is `None`
(unbounded). A mapping holds only between its first and last sample.

Source: `docs/examples/src/rust_api_2.rs`

```rust,ignore
{{#include ../../examples/src/rust_api_2.rs}}
```

**Output:**

```text
epochs: ClockEpoch { id: ClockEpochId(1), tick_hz: 1000000, opening: Start } then ClockEpoch { id: ClockEpochId(2), tick_hz: 1000000, opening: Reset }, last ClockEpochId(2)
bracketed:    offset 1000200 ns, skew 0 ppb, uncertainty Some(300) ns, basis Bracketed, valid (0, 1000000)
  tick 250000 -> Some(251000200) ns, tick 2000000 -> None
arrival only: offset 1000300 ns, skew 0 ppb, uncertainty None, basis ArrivalOnly
```

Tick 2,000,000 lies past the last sample, so `host_ns` returns `None`. It
never extrapolates.

## unievent-stream

`EventBatch` keeps decoded events as four columns (`x`, `y`, `p`, `t`) and
keeps the other word classes as `Mark`s placed between rows. `SoaSink`
fills a batch from any decoder. `EventSlice` is a borrowed view that the
encoders and representations take. The background-activity filter takes
`&[EventCD]` and a caller-owned `&mut [bool]` mask
(`Filter::run(&mut self, events: &[EventCD], keep: &mut [bool])`); convert
columns to `EventCD` records, or decode into an `AosBatch` callback.

Source: `docs/examples/src/rust_api_3.rs`

```rust,ignore
{{#include ../../examples/src/rust_api_3.rs}}
```

**Output:**

```text
rows 3: x [0, 2, 9] y [5, 5, 9] p [1, 1, 0] t [10, 10, 15]
  mark after 0 rows: epoch 1 (Start) from 0
  mark after 2 rows: trigger id 0 rising true at 12
epoch of row 2: Some(ClockEpochId(1))
from_columns with 1 polarity for 2 rows: Some(LengthMismatch { x: 2, y: 2, t: 2, p: 1 })
try_from_wide_columns, times 5 then 3, sorted required: Some("event 1: time earlier than the event before it")
try_from_wide_columns, x = 4 in a 4-wide geometry: Some("event 1: x = 4 outside the geometry")
slice rows 1..3: x [2, 9] t [10, 15], validate Ok(())
```

A mark's `row` is the number of CD rows before it: the epoch mark comes
before every row, and the trigger comes after the first two. Watch the
argument orders: `from_columns` takes `(x, y, t, p)`, and `try_from_wide_columns`
takes `(x, y, t, p)` (the deprecated `try_from_wide` takes `(t, x, y, p)`). `from_columns` checks only that the columns have
equal lengths; call `validate` to check the values.

## unievent-evidence

The loss ledger. A `LossLedger` holds **witnesses**: records of a loss,
each with the spans (sequence numbers, ticks, poll times) it covers.
Witnesses whose spans overlap join one **incident**, since they may count
the same events. A **branch** view (a filter, a representation) shares
the trunk's incidents and numbers its own. `union` combines views by
incident identity. [Loss ledger](../concepts/loss-ledger.md) explains the
model.

Source: `docs/examples/src/rust_api_4.rs`

```rust,ignore
{{#include ../../examples/src/rust_api_4.rs}}
```

**Output:**

```text
incident ids: source:000000000000002a/branch:0/incident:1 source:000000000000002a/branch:0/incident:1 source:000000000000002a/branch:0/incident:2
  incident 1: 2 witnesses, events Count { unit: Events, lo: 25, hi: None }
  incident 2: 1 witnesses, events Count { unit: Events, lo: 5, hi: Some(5) }
trunk events_lost Count { unit: Events, lo: 30, hi: None }
union: 3 incidents, events_lost Count { unit: Events, lo: 100, hi: None }
union again with the trunk: 3 incidents
overlapping pairs: [(1, 1), (2, 1)]
durable id 2^63: acquisition id 9223372036854775808 lies in the minted range [2^63, 2^64); a durable id lies in [0, 2^63)
{"records":[{"stage":"Transport","cause":"SequenceGap","frames":2,"packets":0,"words":0,"bytes":0,"events":10,"events_hi":40,"events_kind":"between","first_offset":null},{"stage":"Capture","cause":"ReceiverDiscard","frames":0,"packets":3,"words":0,"bytes":0,"events":25,"events_hi":null,"events_kind":"at_least","first_offset":null},{"stage":"Decode","cause":"BeforeTimeBase","frames":0,"packets":0,"words":0,"bytes":0,"events":5,"events_hi":5,"events_kind":"exact","first_offset":null},{"stage":"Filter","cause":"IntentionalFilter","frames":0,"packets":0,"words":0,"bytes":0,"events":100,"events_hi":100,"events_kind":"exact","first_offset":null}],"anomalies":[],"overlaps":[["source:000000000000002a/branch:0/incident:1","source:000000000000002a/branch:1/incident:1"],["source:000000000000002a/branch:0/incident:2","source:000000000000002a/branch:1/incident:1"]]}
```

Witnesses `a` and `b` overlap in sequence numbers 11, so they join
incident 1, whose lower bound is the larger of their two (25), not their
sum. The union's total is at least 100, not 130: the filter record carries
no span, so it may count the same events as either trunk incident, as the
`overlaps` list says. `to_json` is the summary form described in
[Reports and ledger files](formats/reports.md).

## unievent-evt

Push decoders for EVT 2 (`Evt2Decoder`), EVT 2.1 (`Evt21Decoder`) and
EVT 3 (`Evt3Decoder`), all behind the `Decoder` trait, and the encoders in
`unievent_evt::encode`. You feed a decoder bytes in pieces of any size. It
keeps the incomplete word between calls, so where the pieces were cut does
not change the result. `finish` counts the bytes that never completed a
word.

Source: `docs/examples/src/rust_api_5.rs`

```rust,ignore
{{#include ../../examples/src/rust_api_5.rs}}
```

**Output:**

```text
encoded 1000 events into 9632 bytes (1204 words)
absolute time base: 1000 events, equal to the input true, first t 5000
  time shift Some(0), pending bytes 0
first-TIME_HIGH time base: first t 8, time shift Some(4992)
with 3 extra bytes: bytes_in 9635, truncated_bytes 3
unsorted input: Err("event 1: time earlier than the event before it")
```

With the default `FirstTimeHigh` time base, the decoder subtracts the time
of the first TIME_HIGH word (4,992 us here: TIME_HIGH counts 64 us units),
so the first event reads 8 instead of 5,000. `Absolute` keeps sensor time.
[Reading RAW files](../guides/read-raw.md#time-base) explains both.

## unievent-contract

The portable packet records, the source declaration (`BackendContract`),
wire format v1 and admission. `no_std`, no allocation.
[Contract wire format](formats/contract-wire.md) specifies the bytes and
has two complete programs, `contract_wire_1` (an annotated packet with
its CRC) and `contract_wire_2` (admission of a short stream).

## unievent-raw, unievent-aedat, unievent-hdf5

The file readers. Each returns events through a sink or as an
`EventBatch`, with a `LossLedger`. The guides hold a complete program
each: [RAW](../guides/read-raw.md) (`RawReader`, `write_raw`),
[DAT](../guides/read-dat.md) (`DatReader`, `write_dat`),
[AEDAT 4](../guides/read-aedat4.md) (`Aedat4Reader`) and
[HDF5/ECF](../guides/read-hdf5.md) (`Hdf5Reader`).
[Reader errors](errors-readers.md) lists their errors.

## unievent-repr, unievent-filter-k

`unievent-repr` builds dense and sparse representations (`represent`,
`represent_into`); see [Building representations](../guides/representations.md).
`unievent-filter-k` filters by region of interest, pixel mask and
background activity in caller-owned buffers, with no allocation; see
[Filtering events](../guides/filters.md).

## unievent-codec

XDC1, the archive's payload coding. It splits EVT 2.1 words into byte
columns and compresses each with zstd. It is lossless on any byte string,
partial last word included. `DecodeBudget` and `Workspace` bound what one
decode may allocate, so a small hostile file cannot expand without limit.

Source: `docs/examples/src/rust_api_6.rs`

```rust,ignore
{{#include ../../examples/src/rust_api_6.rs}}
```

**Output** (`hand_wave2_slice.raw`):

```text
payload 98304 bytes: XDC1 36070 bytes with zstd columns, 61512 bytes with stored columns
decoded back equal: true
98301 bytes (a cut word at the end) equal: true
wrong payload length: Some(Length)
last byte changed:    Some(Column)
1 KiB record limit:   Some(Budget)
```

XDC1 brings the 98,304 payload bytes down to 36,070 (37%). A body that
does not hold the stated length, or whose zstd column is damaged, is
refused with a typed `Error`. `Budget` is the one error that is not a
defect of the input: the caller's limit was too small.

## unievent-lz4

LZ4 block decoding through LZ4 1.10's C decoder, compiled from the
crate's own copy of `lz4.c`. The AEDAT 4 reader walks LZ4 frames itself
and hands this crate one block at a time. It is on by default through the
`unievent-aedat` feature `native-lz4`; without that feature, a Rust
decoder decodes and refuses the same blocks.

Source: `docs/examples/src/rust_api_7.rs`

```rust,ignore
{{#include ../../examples/src/rust_api_7.rs}}
```

**Output:**

```text
first block:  Some((14, 0)) -> "abcabcabchello"
second block, no history:   None
second block, with history: Some((13, 0)) -> "abcabcabchellohellohelworld"
first block, max 8: None, 0 bytes in the vector
offset 0:     Some((14, 1)) -> [97, 98, 99, 0, 0, 0, 0, 0, 0, 104, 101, 108, 108, 111]
```

`decode_block` returns the bytes appended and the number of offset-0
matches, or `None` when the block is refused; then the vector is
unchanged. The second block refers 5 bytes back, so it decodes only when
the vector's last bytes are given as its history. The LZ4 format forbids
offset 0. The C decoder writes zeros for such a match, the crate counts
it, and the AEDAT 4 reader reports the count in its ledger as the anomaly
`lz4_zero_offset_matches`.

## unievent-profile

Typed TOML profiles. `resolve` checks a profile against a device table
(`genx320()` is the GenX320's), fills in defaults and presets, and
returns a `Resolved` request. `to_toml` writes its canonical text, and
`hash` is the SHA-256 of its values. `Session` keeps the request beside
the values a caller observed. The crate reads and writes no device.

Source: `docs/examples/src/rust_api_8.rs`

```rust,ignore
{{#include ../../examples/src/rust_api_8.rs}}
```

**Output:**

```text
sensor.stc_ms = Some(Int(20)), 19 settings resolved
hash a0077cbd2dd60201468cbdf8e24bed4d720689252b80167897a38f1f419c7a27
--- canonical text
schema_version = 1
name = "lab"

[device]
backend = "genx320"

[sensor]
bias_diff = 51
bias_diff_on = 25
bias_diff_off = 28
bias_fo = 34
bias_hpf = 40
bias_refr = 10
mask = ""
stc = "trail"
stc_ms = 20
afk = false
afk_low_hz = 50
afk_high_hz = 520
afk_duty_pct = 50
afk_start = 6
afk_stop = 4
afk_band_stop = true
erc = false
erc_kev_s = 10000

[transport]
v4l2_heap = "vidbuf_cached"

[provenance]
defaults_version = 1
hash = "a0077cbd2dd60201468cbdf8e24bed4d720689252b80167897a38f1f419c7a27"

[provenance.origins]
"sensor.bias_diff" = "default"
"sensor.bias_diff_on" = "default"
"sensor.bias_diff_off" = "default"
"sensor.bias_fo" = "default"
"sensor.bias_hpf" = "default"
"sensor.bias_refr" = "default"
"sensor.mask" = "default"
"sensor.stc" = "profile"
"sensor.stc_ms" = "profile"
"sensor.afk" = "default"
"sensor.afk_low_hz" = "default"
"sensor.afk_high_hz" = "default"
"sensor.afk_duty_pct" = "default"
"sensor.afk_start" = "default"
"sensor.afk_stop" = "default"
"sensor.afk_band_stop" = "default"
"sensor.erc" = "default"
"sensor.erc_kev_s" = "default"
"transport.v4l2_heap" = "default"
---
read back equal: true, same hash: true
stc_ms = 200: Some(Range { key: "sensor.stc_ms", value: 200, min: 1, max: 100 })
unknown key:  Some(Absent { key: "sensor.stc_sec" })
sensor.bias_diff: requested Int(51), observed Unconfirmed
sensor.bias_diff_on: requested Int(25), observed Unconfirmed
sensor.bias_diff_off: requested Int(28), observed Unconfirmed
sensor.bias_fo: requested Int(34), observed Unconfirmed
sensor.bias_hpf: requested Int(40), observed Unconfirmed
sensor.bias_refr: requested Int(10), observed Unconfirmed
sensor.mask: requested Mask { name: "", sha256: None }, observed Unconfirmed
sensor.stc: requested Text("trail"), observed Value(Text("trail"))
sensor.stc_ms: requested Int(20), observed Value(Int(10))
sensor.afk: requested Bool(false), observed Unconfirmed
sensor.afk_low_hz: requested Int(50), observed Unconfirmed
sensor.afk_high_hz: requested Int(520), observed Unconfirmed
sensor.afk_duty_pct: requested Int(50), observed Unconfirmed
sensor.afk_start: requested Int(6), observed Unconfirmed
sensor.afk_stop: requested Int(4), observed Unconfirmed
sensor.afk_band_stop: requested Bool(true), observed Unconfirmed
sensor.erc: requested Bool(false), observed Unconfirmed
sensor.erc_kev_s: requested Int(10000), observed Unconfirmed
transport.v4l2_heap: requested Text("vidbuf_cached"), observed Unconfirmed
disagreements: ["sensor.stc_ms"]
```

The callback is asked only about settings the table marks as
confirmable (by read-back or by an effect probe). Here it answered only
for `sensor.stc` and `sensor.stc_ms`, so the others stay `Unconfirmed`. The observed
`stc_ms = 10` disagrees with the request.

The profile describes settings; it does not apply them. The GenX320
backend applies only the STC filter facilities, and the CLI takes only
the capture heap (`transport.v4l2_heap`) from a profile; it rejects
any other setting that the profile supplies explicitly.
Biases, AFK, ERC, masks and the software pipeline in a profile are not
applied to the sensor. [Configuration](configuration.md) has the full
table.

## unievent-capture

Frame capture with loss accounting. A `FrameSource` hands out frames;
`Capture` decodes each frame with the EVT 2.1 decoder into any sink and
records every frame it could not deliver in the ledger, with its stage
and cause. `replay::ReplaySource` cuts a recording into frames and can
plant receiver faults with known truth, which is how this example runs
without a camera.

Source: `docs/examples/src/rust_api_9.rs`

```rust,ignore
{{#include ../../examples/src/rust_api_9.rs}}
```

**Output** (`hand_wave2_slice.raw`):

```text
run ended Finished: 94 frames taken, 10820 events delivered
  Capture / BufferError: frames 1, words 0, events Count { unit: Events, lo: 0, hi: None }
  Transport / SequenceGap: frames 1, words 0, events Count { unit: Events, lo: 0, hi: None }
  Capture / SensorTimeHole: frames 0, words 0, events Count { unit: Events, lo: 0, hi: None }
  Decode / BeforeTimeBase: frames 0, words 17, events Count { unit: Events, lo: 17, hi: Some(17) }
  Io / Unknown: frames 0, words 0, events Count { unit: Events, lo: 0, hi: None }
events lost Count { unit: Events, lo: 17, hi: None }, clean false
```

Each planted fault reaches the ledger: the frame lost with its sequence
number skipped as `Transport / SequenceGap`, the errored frame as
`Capture / BufferError` (withheld whole, never decoded). Neither count of
events is known, so both stay "at least 0". After each gap the decoder
drops the words before the next TIME_HIGH rather than place them at a
stale time; they add to `Decode / BeforeTimeBase` (17 here, against 5 for
the same file read whole).

`Capture::run` writes the recording on the acquisition thread, so a slow
writer stalls capture. For recording, use a session with a recorder lane
([below](#unievent-session)).

## unievent-backend

The interface every packet source implements. `Backend` has six methods:

| Method | What it does |
|---|---|
| `contract()` | The declaration of the current boot |
| `poll(deadline)` | `Poll::Packet`, `Poll::Pending` once the deadline passed, or `Poll::Ended` after End. An error fails the boot |
| `control()` | A `Control` handle that requests configuration changes from any thread |
| `stop()` | An orderly stop: publish what was read, conclude transactions, then End |
| `finished()` | Whether a finite stimulus is naturally exhausted. Supervision treats it as terminal even when End reports uncertainty. Default: `false` |
| `restart()` | A new boot, its sequence from 1 |

`Control::configure(facility, value)` refuses a request with a
`ConfigError` before anything is written: `Absent` (no such facility),
`Invalid` (value refused), `Busy` (a transaction is under way),
`HistoryFull` (the accepted-configuration history has no room; create a
new backend) or `Ended`.
`Follow` keeps a consumer's decoder in step with the producer's at the
time-base breaks the producer announces. `harness::certify_process` checks a
source against independent truth in an executable worker; [Writing a backend](../contributing/backend.md)
uses it. The next three sections each run a backend.

## unievent-backend-replay

A RAW recording published as contract packets: a Clock record, then the
file's bytes as RawPackets with their source offsets and tick spans, each
followed by a watermark, then End. `Mode::Freewheel` publishes as fast as
you poll; `Mode::SensorTime` releases each packet when its sensor time has
elapsed.

Source: `docs/examples/src/rust_api_10.rs`

```rust,ignore
{{#include ../../examples/src/rust_api_10.rs}}
```

**Output** (`hand_wave2_slice.raw`):

```text
declares EVT21 ByteExact at SensorWords, lateness Some(0) ticks, 15 origins
Clock: seq 1, epoch 1 (Declared), 1000000 ticks/s, wraps at 2^34
first RawPacket: seq 2, 7352 bytes, source bytes Some(0..7352), ticks Some((2686400, 2687422))
first Progress: seq 3, Watermark { tick: 2687422, lateness: 0 }
End: seq 34, last committed 33, tail Uncertain(Count { unit: Events, lo: 0, hi: None })
packets {"Clock": 1, "End": 1, "Progress": 16, "RawPacket": 16}, 0 refused
98304 payload bytes published, 98304 in the file after its header
```

Every payload byte is published, byte for byte, and every packet passes
admission against the replay's own declaration. 15 of the 16 RawPackets
start at a TIME_HIGH word; those are declared origins, points
`Replay::resume` can restart from. The first packet starts with the words
before the file's first TIME_HIGH.

Note the End record: the replay says the tail is
`Uncertain(Count { unit: Events, lo: 0, hi: None })`. A RAW file has no
end marker and a cut file looks whole, so the replay reports uncertainty
about how many events might be missing at the tail.
[Completion](../concepts/completion.md) explains what uncertainty means
for a session.

## unievent-backend-genx320

The GenX320 sensor behind a V4L2 receiver and its I2C registers. On Linux
it owns the capture path (`v4l2`): DMA-BUF buffers, the sensor's registers
and their configuration transactions (`tx`). Any `Device` serves it, so it
also runs over `fake::FakeDevice`: recorded frames and an emulated
register file. That is how this example runs.

Every V4L2 opener clears each buffer on the host before it is queued
again (`DmabufStream::open`, `Clearing::default`). Timing tools can opt
out with `DmabufStream::open_without_clearing`. The fake declares
clearing with `.clearing()`.

Source: `docs/examples/src/rust_api_11.rs`

```rust,ignore
{{#include ../../examples/src/rust_api_11.rs}}
```

**Output** (`hand_wave2_slice.raw`):

```text
52 frames; facilities ["sensor.stc", "sensor.stc_ms"]; 4 counters declared
request sensor.bias_fo:     Err(Absent)
request stc_ms = 500:       Err(Invalid)
request stc = stc_cut_trail: Ok(())
request stc_ms = 20 now:    Err(Busy)
Clock at seq 1: epoch 1
Config at seq 2: Committed, confidence Exact, header Confirmed(ConfigEpochId(1))
End at seq 55: last committed 54, tail Uncertain(Count { unit: Bytes, lo: 0, hi: Some(416) })
52 RawPackets, 98304 of 98304 payload bytes published
ledger: 2 records, events lost Count { unit: Events, lo: 5, hi: Some(5) }
```

The backend declares two facilities, `sensor.stc` and `sensor.stc_ms`.
A request for any other setting is refused `Absent`, an out-of-range value
`Invalid`. The first valid request is queued, so the next one is `Busy`.
The transaction runs on the next poll between frames: the registers are
read, written and read back, and the Config record says `Committed` with
`Exact` confidence. Its header names transaction 1 as confirmed.

End's tail is uncertain from 0 to 416 bytes: 8 bytes for each of the 52
frames. The backend never publishes a frame's end-of-frame word, and it
counts those bytes as withheld, since nothing proves they are not sensor
data. A GenX320 stream therefore never ends `Complete`.
[Completion](../concepts/completion.md) explains what that means for a
session.

On the Pi 5 the host clearing behind this default was checked on
1,000,000 frames, in five segments of 200,000, with 0 violations in each.
A control segment with the clearing's closing sync left out showed 279,052
violations, so the check can fail. A 1-hour unattended session on the same
tree, with two forced source failures, restarted the source twice and
admitted 899,570 packets. These are recorded runs of 2026-10-21 (a
pre-release tree on the Pi), not output of this page's example.

## unievent-session

The session runtime. One capture thread polls a `Backend`, admits every
packet, copies each admitted packet once into a fixed set of owned slots,
and hands it to every **lane** in sequence order. A lane is one consumer's
queue with its own budget (`Lane { credits, control, policy }`). A
display lane can drop packets (`DropOldest`, `DropNewest`); a recorder
lane is `Required`. A recorder lane feeds a `Recorder` on its own thread,
so a slow or failed disk ends that lane only. Health keeps source
completion, stored completion and each lane's delivered completion apart.

This example runs the seeded `unievent-backend-synthetic` source through
a session with a display lane and a recorder lane. The recorder is
`unievent-record`'s `SessionRecorder`, which writes an MCAP archive. The
example then recovers the archive and compares it with the session's
health.

Source: `docs/examples/src/rust_api_12.rs`

```rust,ignore
{{#include ../../examples/src/rust_api_12.rs}}
```

**Output:**

```text
view: 56 sequence positions, 400 decoded events, 0 lost, then Ended(SourceEnded)
admitted 56, refused 0, source lost 0, last seq 56
source tail Complete { last: 55 }, stored tail Complete { last: 55 }
lane view: delivered 48, lost 0, tail Complete { last: 55 }
lane archive: delivered 48, lost 0, tail Complete { last: 55 }
branch archive: written 56, unwritten 0, failed None
archive: 20781 bytes, 60 records, 56 packets, closed true, stop End
archive boot 1/1: uncertain None
```

`admitted` is 56, the same as last seq: bare heartbeats are skipped before
admission. The view loop accounts for all 56 sequence positions. A lane's
`delivered` counts data packets only, so both lanes report 48. The view lane
is `Policy::DropOldest`: when its reader falls behind, a newer progress
record can replace an older queued one. `Item::Skipped` then covers the
replaced positions with zero loss. This is correct progress coalescing:
the newer record carries the cumulative progress, and no data is lost.

The loop checks that every packet or skipped range starts at the next
sequence position, that skipped ranges have zero loss, and that the total
matches the session's admitted count and final sequence. It rejects loss
and uncertainty and checks all 400 decoded events from the seeded source's
eight windows of 50 events. The summary therefore validates complete
coverage across reader schedules, whether progress was coalesced or not.
Each lane's tail is `Complete { last: 55 }`. The archive stores the disk rate its probe
measured, so its byte count can differ by a few bytes from run to run.
The archive holds all 56 packets plus the Clock, End, Progress and
Config records (60 total), closed cleanly at End.

Two names to keep apart: `unievent_session::PacketRecorder` is the trait a
recorder lane feeds, and `unievent_record::Recorder` is the archive writer
struct (also exported as `ArchiveRecorder`). `SessionRecorder` connects
the two.

[Live buffers](../concepts/live-buffers.md) explains slots, credits and
overflow, and [Runtime errors](errors-runtime.md) lists `Refused`,
`RecvError` and `Reason`.

## See also

- [Python API](python-api.md): the same SDK from Python.
- [Crate map](../architecture/crate-map.md): how the crates depend on each
  other.
