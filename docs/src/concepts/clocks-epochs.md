# Clocks and epochs

An event's timestamp is **sensor time**: a count of the sensor's clock ticks.
It is not wall time, and it is not the host computer's clock. This page
explains how event-vision-sdk keeps sensor time honest when the clock wraps, resets
or restarts, and what it can and cannot say about host time.

Five ideas carry the page:

- **Tick.** One step of the sensor clock. Every EVT format counts
  microseconds, so a tick is 1 µs there. `tick_hz` gives the rate.
- **Wrap.** The sensor's time field is narrow and rolls over to zero. The SDK
  counts each wrap and keeps time growing, inside the same epoch.
- **Reset.** The sensor clock falls back without a wrap. Time from before and
  after a reset cannot be compared, so a reset opens a new clock epoch.
- **Clock epoch.** A stretch of sensor time with one tick rate and no
  discontinuity. Timestamps compare only within one epoch.
- **Host mapping.** A fitted relation from ticks of one epoch to host time,
  with its uncertainty. Without evidence that brackets each tick, that
  uncertainty is unbounded.

## Clock epochs

The types live in `unievent-clock` (`no_std`, no allocation), and
`unievent-core` re-exports `ClockEpoch` and `Opening`:

```rust,ignore
pub struct ClockEpochId(pub u64);   // from 1 per stream and boot; 0: no epoch opened yet

pub struct ClockEpoch {
    pub id: ClockEpochId,
    pub tick_hz: u32,               // ticks per second in this epoch
    pub opening: Opening,
}

pub enum Opening {
    Start,                  // the first epoch of a stream and boot
    Reset,                  // the sensor clock fell back without a wrap
    Restart,                // the source restarted (a new decoder or driver) in the same stream and boot
    Declared(&'static str), // a condition the backend declares, named as in its ClockContract
}
```

A wrap never opens an epoch. It is counted inside the epoch it happens in.

`Epochs` hands out epoch ids in increasing order and never issues one twice. A
decoder that replaces another continues its allocator
(`Evt21Decoder::with_epochs`), so its first epoch opens as `Restart` with the
next id.

A decoder announces each epoch to its sink with `Sink::clock_epoch(epoch, t)`,
before the first event of that epoch. An `EventBatch` keeps the announcement as
a mark among its rows (see [Events and sinks](events.md#non-cd-word-classes)).

## Wraps and resets, by format

The SDK must decide, each time the time field falls back, whether the clock
wrapped or reset. The rule depends on the format and the decoder:

| Decoder | Time field | Read as a wrap | Read as a reset |
|---|---|---|---|
| EVT 2.0 | 34 bits (about 4 h 46 min) | A fall of at least 2^34 − 64 − 10,000 µs | Any smaller fall |
| EVT 2.1, tolerant rule (the default) | 34 bits | A fall of at least 2^33 µs | Any smaller fall |
| EVT 2.1, strict rule (`with_tolerant_wrap(false)`) | 34 bits | Only a fall from the highest TIME_HIGH value to 0 | Any other fall |
| EVT 3.0 | 24 bits (about 16.8 s) | A fall of at least 2048 TIME_HIGH units, half the 12-bit range | Any smaller fall |

The classification depends on the **difference** between the previous and
new TIME_HIGH values, not on whether the absolute sensor time exceeds a
threshold. A small fall back is a reset even when the previous sensor time
exceeds 2^33 µs.

A reset increments the decoder counter `time_high_discrepancies`. A file
reader adds it to its ledger as an anomaly of that name. A wrap increments
`time_loops`.

File readers, the live GenX320 path and the session's `Batcher` all use
the tolerant rule (the default). `with_tolerant_wrap(false)` selects the
strict legacy OpenEB classifier. The tolerant rule keeps time growing when
frames are lost across a wrap. Its cost is a declared blind spot: a
TIME_HIGH fall of at least 2^33 µs is read as a wrap.

The DAT, AEDAT 4 and HDF5 readers each announce one epoch per file
(`Start`, 1 MHz) before the first delivered record (DAT) or event (AEDAT 4,
HDF5), and open no other. An empty file, or an AEDAT 4 / HDF5 traversal
that delivers no events, produces no announcement.

## The time base

`TimeBase` decides the origin of decoded timestamps:

| `TimeBase` | Timestamps are |
|---|---|
| `FirstTimeHigh` (the default) | Sensor time minus the epoch's origin TIME_HIGH, as OpenEB does for files and cameras |
| `Absolute` | Sensor time as encoded, plus the counted wraps |

`RawReader::open` uses `FirstTimeHigh`. `RawReader::open_with` takes either.
The live GenX320 path uses `Absolute`.

A reset chooses a fresh origin from the reset TIME_HIGH value and clears
the previous epoch's accumulated wrap offset. Under `FirstTimeHigh`,
timestamps in the new epoch start at 0 for EVT2 and EVT 2.1. For EVT3 they
start at 4,096 µs when the reset TIME_HIGH is nonzero, or at 0 when it is
zero (the decoder subtracts `max(H − 1, 0) << 12`). The example below
shows a reset.

## Example: a reset opens an epoch, a wrap does not

Source: `docs/examples/src/clocks_epochs_1.rs`. It writes EVT 2.1 words by
hand, one CD event after each TIME_HIGH, and decodes them with
`Evt21Decoder` into a sink that prints what it receives.

```rust,ignore
{{#include ../../examples/src/clocks_epochs_1.rs}}
```

```bash
cargo run --manifest-path docs/examples/Cargo.toml --release --bin clocks_epochs_1
```

Output:

```text
reset, absolute time base
    epoch 1 opens at t=960: Start, 1000000 ticks per second
    event x=1 y=1 t=1000
    event x=2 y=2 t=2000
    epoch 2 opens at t=128: Reset, 1000000 ticks per second
    event x=3 y=3 t=128
    time_high_discrepancies=1 time_loops=0
reset, default time base (first TIME_HIGH subtracted)
    epoch 1 opens at t=0: Start, 1000000 ticks per second
    event x=1 y=1 t=40
    event x=2 y=2 t=1040
    epoch 2 opens at t=0: Reset, 1000000 ticks per second
    event x=3 y=3 t=0
    time_high_discrepancies=1 time_loops=0
wrap, absolute time base
    epoch 1 opens at t=17179869120: Start, 1000000 ticks per second
    event x=4 y=4 t=17179869125
    event x=5 y=5 t=17179869191
    time_high_discrepancies=0 time_loops=1
fall back by 3 x 2^32 us, default rule
    epoch 1 opens at t=12884901888: Start, 1000000 ticks per second
    event x=6 y=6 t=12884901888
    event x=7 y=7 t=17179869248
    time_high_discrepancies=0 time_loops=1
fall back by 3 x 2^32 us, tolerant wrap
    epoch 1 opens at t=12884901888: Start, 1000000 ticks per second
    event x=6 y=6 t=12884901888
    event x=7 y=7 t=17179869248
    time_high_discrepancies=0 time_loops=1
```

Read it like this:

- An epoch opens at its TIME_HIGH, which has a 64 µs unit: the first epoch of
  the first run opens at 960 µs, the unit that holds the event at 1000 µs.
- When the clock falls from 2000 µs to 128 µs, epoch 2 opens with `Reset`.
  The event at 128 µs belongs to epoch 2. It is not earlier than the event at
  2000 µs; the two simply do not compare.
- Under the default time base, the reset chooses a fresh origin, so epoch 2
  opens at 0 and the event after the reset reads 0.
- At the wrap, time goes on growing: 17,179,869,191 µs is 2^34 + 7. No epoch
  opens, and `time_loops` counts the wrap.
- A fall of 3 × 2^32 µs is at least 2^33, so both the default (tolerant) and
  the strict-off rules read it as a wrap. The default is the tolerant rule;
  `with_tolerant_wrap(false)` would treat falls smaller than `MAX_TIME_HIGH`
  to zero as resets.

## Clock epochs on a live stream

On a live stream, every packet header carries `clock_epoch` (an epoch id) and
`tick_hz`. A source opens each epoch with a
`Clock { wrap_bits, reason }` record: ticks of that epoch wrap at
2^`wrap_bits`, and `reason` says why the epoch opened (`Declared` at boot,
`Reset` at a sensor clock reset, `Restart` when a decoder replaces another).
Legacy minor-zero Clock records decode with reason `Unknown`. The GenX320
backend declares `wrap_bits: 34`. Packet ticks are raw sensor ticks with the
wraps counted in, as `u64`, so they are never negative.

Admission refuses a packet, with `Violation::ClockEpoch`, when its epoch is
below the current one, when a `Clock` record opens an epoch already open, when
the tick rate changes inside an epoch, or when the packet's epoch skips more
epochs than the sequence numbers lost before it could hold. Each lost seq can
hide at most one `Clock` record.

A source says in its `ClockContract` what opens an epoch. The GenX320 backend
declares two conditions: the boot, and a sensor clock reset, "a TIME_HIGH below
the one before by less than 2^33 us". It publishes a `Clock` record at each
reset it finds in a frame, up to 4 per frame. Past the 4th reset in one frame,
the words after it stay in that last epoch (the 5th when the frame starts in
epoch 1); this is one of its declared blind spots.

A `Batcher` never puts packets of two epochs in one batch. Watermarks
(`Progress::Watermark { tick, lateness }`) count ticks of the packet's epoch
and restart at each new epoch.

## Example: epochs in a session

Source: `docs/examples/src/clocks_epochs_3.rs`. The synthetic source resets its
clock at window 15 of 24 by default. The program prints each `Clock` record,
then the tick range of the `Decoded` packets of each epoch.

```rust,ignore
{{#include ../../examples/src/clocks_epochs_3.rs}}
```

```bash
cargo run --manifest-path docs/examples/Cargo.toml --release --bin clocks_epochs_3
```

Output:

```text
seq 1: Clock record opens epoch 1 (Declared, 1000000 ticks per second, wraps at 2^64)
seq 103: Clock record opens epoch 2 (Reset, 1000000 ticks per second, wraps at 2^64)
epoch 1: 30 Decoded packets, ticks 0 to 14984
epoch 2: 18 Decoded packets, ticks 0 to 8978
```

The 15 windows of epoch 1 cover ticks 0 to 14,999, and the 9 windows of epoch 2
start again from 0. A consumer that sorted all events by tick without the epoch
would interleave the two.

## Host time

The session stamps every delivery with `Delivery::arrived`, the host
`Instant` at which the capture thread received the packet. That is an arrival
time. It includes every transport and scheduling delay, and nothing bounds
them.

`unievent-clock` defines how to relate ticks to host time with known error:

```rust,ignore
pub struct Sample {
    pub tick: u64,
    pub after_ns: i64,           // a host time no earlier than the tick: the arrival stamp
    pub before_ns: Option<i64>,  // when known, a host time no later than the tick
}

pub struct HostMapping {
    pub epoch: ClockEpochId,
    pub tick_hz: u32,
    pub offset_ns: i64,
    pub skew_ppb: i64,
    pub uncertainty_ns: Option<u64>, // None: unbounded
    pub provenance: Provenance,      // basis (Bracketed or ArrivalOnly) and sample count
    pub valid: (u64, u64),           // first and last tick the fit used
}
```

`HostMapping::fit(&epoch, &samples)` fits one mapping per epoch. A host time is
`offset_ns + ns(tick) × (1 + skew_ppb / 10^9)`, within `uncertainty_ns`.

- A sample is **bracketed** when it has `before_ns` and `before_ns <= after_ns`.
  When any sample qualifies, the fit uses only the bracketed ones. It first
  tries zero skew: when every bracket's nominal-rate offset interval
  intersects, the skew is 0. Otherwise it constrains the skew with every pair
  of brackets, requires a nonnegative rate, clamps the endpoint-midpoint
  estimate to that feasible range, and derives the offset. The uncertainty
  covers every bracket.
- With **arrival stamps only**, the offset is their lower envelope (the
  smallest arrival minus tick), the skew is 0 and the uncertainty is `None`.
  An arrival stamp only says the tick happened before it.
- `host_ns(tick)` returns `None` outside `valid`. A mapping never extrapolates.

In this tree no backend publishes host stamps (`ClockContract::host_stamps` is
`None` for the GenX320, replay and synthetic sources), and the session fits no
mapping. The archive format can store a fitted mapping as a `clock_map`
record (see [Archive and XDC1 format](../reference/formats/archive-xdc1.md)).
So today, treat `Delivery::arrived` as arrival time only.

## Example: an arrival-only mapping has unbounded uncertainty

Source: `docs/examples/src/clocks_epochs_2.rs`. A tick of *t* µs is latched at
host time 5 ms + *t* µs. Three samples arrive 300, 120 and 800 µs later. The
program fits them first as arrival stamps only, then with a host time 50 µs
before each tick as the lower end of a bracket.

```rust,ignore
{{#include ../../examples/src/clocks_epochs_2.rs}}
```

```bash
cargo run --manifest-path docs/examples/Cargo.toml --release --bin clocks_epochs_2
```

Output:

```text
arrival stamps only:
  offset_ns=5120000 skew_ppb=0 uncertainty_ns=None
  basis=ArrivalOnly samples=3 valid ticks=(0, 1000000)
  host_ns(500000)=Some(505120000) host_ns(2000000)=None
bracketed samples:
  offset_ns=5035000 skew_ppb=0 uncertainty_ns=Some(765000)
  basis=Bracketed samples=3 valid ticks=(0, 1000000)
  host_ns(500000)=Some(505035000) host_ns(2000000)=None
```

- The arrival-only offset is 5.12 ms, from the fastest sample (120 µs late).
  The true offset is 5 ms. The fit cannot know how fast the fastest sample
  was, so it claims no bound: `uncertainty_ns=None`.
- With brackets the uncertainty is finite: ±765 µs, which covers every
  bracket. The fit found zero skew because all nominal-rate offset intervals
  intersect, and placed the offset at their midpoint.
- Neither mapping answers for tick 2,000,000, outside the ticks it was fitted
  on.

## What sensor time cannot prove

- Two timestamps of different epochs cannot be ordered or subtracted.
- A wrap and a reset look alike when the clock falls back far enough. Each
  rule above picks one, and the blind spot is stated per source.
- A gap in sensor time can mean lost data or a quiet sensor. The EVT 2.1
  decoder counts a forward TIME_HIGH step past its 64 µs unit in its anomalies.
  In a live capture, those jumps contribute to witnesses that report sensor time
  holes, after accounting for injected drops and recovery. See
  [Loss ledger](loss-ledger.md#live-capture).
- Arrival time is not acquisition time.

See also [Completion](completion.md), [Live buffers](live-buffers.md) and the
[portable packet contract](../reference/formats/contract-wire.md).
