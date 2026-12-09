# Replaying recordings

The SDK has three different things called replay. Pick by what you want to
test:

| Kind | Call | What it gives | Runs in a session? |
|---|---|---|---|
| Payload replay | `unievent_backend_replay::Replay` | A RAW file's words as the packets of a backend, as fast as polled or in sensor time | It can, when its borrowed data and pacer are `Send` and `'static` (see below) |
| Simulated capture | `unievent_backend_genx320::fake::FakeDevice` (Rust), `event_vision_sdk.live.replay` (Python) | A recording cut into receiver frames and fed to the real GenX320 backend, with planted faults | Yes |
| Recorded deliveries | `unievent_backend_replay::RecordedReplay`, `unievent_record::recover` | The packets an archive recorded, exactly as they were admitted, with their gaps | No: an iterator over records |

## Payload replay

`Replay` is a backend over the words of a recording:

```rust,ignore
use unievent_backend_replay::{Mode, Options, Replay};
use unievent_core::{BootId, StreamId};

let o = Options { stream: StreamId(1), boot: BootId(1), sensor: "GenX320", window: 1_000, max_packet: 1 << 16, mode: Mode::SensorTime };
let mut replay = Replay::open_raw(&file_bytes, o)?;
```

Three openers:

- `Replay::open_raw(file, o)` reads a RAW file's header and uses its declared
  format (EVT2, EVT 2.1 or EVT3) and geometry.
- `Replay::open(payload, o)` takes EVT 2.1 words with no header.
- `Replay::open_format(payload, spec, o)` takes words in the `FormatSpec` you
  give.

Each refuses the legacy EVT 2.1 word order, and `open` refuses an MCAP
archive. Errors are `OpenError`: `MaxPacket` (`max_packet` cannot hold a
header, an offset extension and one word), `Window` (`window` is 0), and
`Format` (an unreadable header).

What it publishes:

1. A Clock record.
2. The recording's bytes in order as `RawPacket`s. A packet starts at a
   TIME_HIGH word and holds the 64 µs units that begin within `window` ticks
   of its first one, as many as `max_packet` holds. Each carries its source
   offset and its tick span.
3. A watermark after each packet: the highest tick published, less the
   declared lateness.
4. End. `open_raw` ends with an uncertain tail. Natural exhaustion of
   caller-declared payloads supplied to `open` or `open_format` can end
   [complete](../concepts/completion.md#complete).

The declaration has no counters and no configuration facility: a request is
`ConfigError::Absent`. Its one blind spot is "losses before the recording
was written". The **lateness** (how far a later packet's first tick may lie
below the highest tick already published) is measured over the whole file at
open, so the declared bound holds.

### Freewheel and sensor time

- `Mode::Freewheel` publishes each packet as soon as it is polled.
- `Mode::SensorTime` releases each packet when its first tick, counted from
  the first packet's, has passed since the run started. A poll whose deadline
  comes first returns `Pending`. The default clock is wall time; give your own
  with `with_pacer(Box<dyn Pacer>)`.

The packets are the same in both modes. Only their release time differs.

### Origins

An **origin** is a packet that starts at a TIME_HIGH word of an EVT 2.1
recording. That word's tick, with the wraps counted before it, is the whole
decoder state there. `origins()` lists them, and `origins_iter()` walks them
without building a list. `resume(&origin)` restarts publication at that
packet: what follows is exactly what the full run published from that point,
seqs included. An origin the recording does not declare is
`OpenError::NotAnOrigin`. EVT2 and EVT3 recordings declare none.

### Stop, restart and failures

- `stop()` sets a flag; the next poll produces an uncertain End. If stopped
  before the initial Clock, the Clock is published first.
- `restart()` starts a new boot from the first byte.
- `tapped(tap)` reports each packet's bytes through a counting hook. A read
  the hook fails ends the boot: the poll returns the error, later polls fail,
  and `resume` is refused with `OpenError::Failed` until `restart`.

### It does not run in a session

`Builder::start` needs a backend that is `Send` and borrows nothing. `Replay`
requires `Pacer: Send`, which the default wall-time pacer satisfies. It still
borrows the recording's bytes, so the compiler refuses
`builder.start(replay)` unless the data lives long enough. Poll it in your
own loop, as the example does, or supply `'static` owned input. To replay a
GenX320 recording through a session, use the simulated capture below.

### Example

Source: `docs/examples/src/replay_1.rs`

```rust,ignore
{{#include ../../examples/src/replay_1.rs}}
```

```bash
cargo run --manifest-path docs/examples/Cargo.toml --release --bin replay_1 -- crates/unievent-backend-genx320/fixtures/hand_wave2_slice.raw
```

**Output** (times differ a little between runs):

```text
Freewheel: 34 packets, 16 raw, ticks Some((2686400, 2702619)), lateness Some(0), took 0 ms
SensorTime: 34 packets, 16 raw, ticks Some((2686400, 2702619)), lateness Some(0), took 15 ms
origins: 15 declared; resuming at seq 18, offset 50728, tick 2694592
resumed: 17 packets, identical to the full run from seq 18: true
```

- Both modes publish the same 34 packets: the Clock, 16 raw packets with a
  watermark each, and End. The recording spans 16.2 ms of sensor time.
- `took` is the wall-clock time of the replay. SensorTime paces the packets
  by their ticks, so it takes about as long as the recording spans (15 ms in
  the run above). Freewheel publishes as fast as it can and took under 1 ms.
- The lateness is 0: this recording's time never steps back.
- The first packet starts before the file's first TIME_HIGH word, so 15 of the
  16 raw packets are origins.

## Simulated capture

The GenX320 backend reads frames through a device layer, and
`unievent_backend_genx320::fake::FakeDevice` is one that serves recorded
frames. With it, the real backend, the session, the capture accounting and the
ledger all run on a recording. This is how the examples of
[Operating a live camera](live-camera.md), [Recording](record.md) and
[Unattended operation](unattended.md) run without a camera.

```rust,ignore
use unievent_backend_genx320::fake::{cut, FakeDevice, FakeFaults};

let frames = cut(&payload, 5, 128, |_| 4000);   // seed, max words a frame, period in µs
let device = FakeDevice::new(frames.into(), FakeFaults { lose: Some(100), ..FakeFaults::default() })
    .clearing()
    .declaring(SourceGuarantees { startup_continuous: false, unwritten_zero: true });
```

`cut(payload, seed, max_words, period)` cuts EVT 2.1 words into frames of
seeded random length, 1 to `max_words` words, each closed by the
end-of-frame marker the receiver writes. Frames are numbered one after
another and stamped `period(i)` µs apart, from 1 s. A ragged tail ends the
last frame in place of its marker.

The builder methods say what the device declares:

| Method | Effect |
|---|---|
| `.clearing()` | Its buffers are cleared before each fill, as the V4L2 device's are by default |
| `.declaring(g)` | It declares `g`; `unwritten_zero: true` is what the real GenX320 declares |
| `.on_control_thread()` | It hands its registers to the backend's control thread, as the V4L2 device does |
| `.restart_from(i)` | A restart serves from frame `i` (default 0) |

The planted faults, in `FakeFaults`:

| Field | Fault |
|---|---|
| `lose: Some(i)` | Frame `i` is never delivered, and its sequence number is skipped |
| `vanish_after: Some(n)` | After `n` frames in a boot, every read fails `ENODEV`, as an unplugged device does |
| `stall_after: Some(n)` | After `n` frames in a boot, nothing arrives |
| `ignore_writes`, `refuse_writes`, `unreadable`, `goes_unreadable`, `lost_reads`, `after_writes`, `stuck_init` | Register faults, for configuration transactions |
| `slow_bus` | Every register access takes this long |

A restart brings a vanished or stalled device back.

The fake device serves frames as fast as they are asked for. To pace it like a
sensor, wrap it in your own device layer, as `live_camera_1` does.

### Example: an injected gap

Source: `docs/examples/src/replay_2.rs`

```rust,ignore
{{#include ../../examples/src/replay_2.rs}}
```

```bash
cargo run --manifest-path docs/examples/Cargo.toml --release --bin replay_2 -- crates/unievent-backend-genx320/fixtures/hand_wave2_slice.raw
```

**Output:**

```text
199 frames
every frame delivered:
  lane: 201 packets, 0 losses, ended SourceEnded; source lost 0 seqs
  frames 199; ledger:
    Capture / DeclaredStartupGap: frames 1, words 0, events Count { unit: Events, lo: 0, hi: None }
    Decode / BeforeTimeBase: frames 0, words 5, events Count { unit: Events, lo: 5, hi: Some(5) }
frame 100 lost, its sequence number skipped:
  seq 102: counter 1 rose to 1
  seq 102: counter 2 rose to 1
  lane: 200 packets, 0 losses, ended SourceEnded; source lost 0 seqs
  frames 198; ledger:
    Transport / SequenceGap: frames 1, words 0, events Count { unit: Events, lo: 0, hi: None }
    Capture / DeclaredStartupGap: frames 1, words 0, events Count { unit: Events, lo: 0, hi: None }
    Capture / SensorTimeHole: frames 0, words 0, events Count { unit: Events, lo: 0, hi: None }
    Decode / BeforeTimeBase: frames 0, words 8, events Count { unit: Events, lo: 8, hi: Some(8) }
```

- The lost frame never reaches the session, so the lane loses nothing and
  admission sees no missing seq. The gap travels as evidence instead: on seq
  102, the first packet after it, counter 1 (`SEQUENCE_GAP`) and counter 2
  (`TIME_BASE_BREAKS`) rise to 1. Counter 2 counts cleared time bases; the
  planted sequence gap forces a clear. The declared startup doubt is
  separate.
- The ledger records it as `Transport / SequenceGap`: one frame, its events
  unknown. The decoder cleared its time base there, so 3 more words before the
  next TIME_HIGH are counted under `BeforeTimeBase` (8 instead of 5) rather
  than placed at a stale time. A `SensorTimeHole` marks the sensor time the
  frame covered.
- Both ledgers hold one `Capture / DeclaredStartupGap`. The GenX320 declares
  `startup_continuous: false`: the receiver does not vouch that no frame was
  lost between the first two frames of a boot. The startup boundary carries
  the producer's declaration. Every GenX320 ledger holds this record, and
  none is [clean](../concepts/completion.md#clean), but a ledger with only
  declared gaps is
  [clean except declared](../concepts/completion.md#clean-except-declared).

### A finite device in a supervised session

A recording ends. The GenX320 backend sends an End that is uncertain, because
every frame withholds its stopping word. Natural exhaustion of a finite
device is terminal under supervision even when End is uncertain, so the
session does not restart the source. Stop the session yourself, as
`live_camera_1` and `unattended_1` do.

### In Python

`event_vision_sdk.live.replay(path, ...)` runs a RAW file through the same session
path as `event_vision_sdk.live.Camera`: the GenX320 backend over a fake device. See
[Live capture in Python](python-live.md).

- Only EVT 2.1 files are accepted.
- The file is cut into frames of up to `max_words` words (default 4096), with
  seed 7.
- `speed` paces by the recording's sensor time: a frame is handed over when
  the recording's elapsed time at its last event, divided by `speed`, has
  passed, so `speed=1` takes the recording's span. A backward clock reset
  keeps the time elapsed before it. `speed=0` does not wait. A speed so small
  that a wait would pass 2^32 s raises `ValueError`.
- **Behaviour change.** Replay used to hand over one frame every 4 ms divided
  by `speed`, whatever the frame held: 1.87x the span of a dense recording,
  0.06x of a sparse one. `pacing="frames"` keeps that cadence.
- A replay never ends for silence: a quiet stretch, a forward time jump, a
  slow speed or a paused loop is a wait, not a device gone. The camera's
  limits (500 ms between frames, 5 s before the first) apply to the camera
  only.
- At any speed the replay waits for your loop: no frame is handed over while
  the lane is half full, so a slow loop slows the replay and loses nothing.
  `backpressure=False` hands frames over on the pace alone, as a camera does,
  and the lane's `policy` decides what a slow loop misses.
- `lose_frame=k` plants a lost frame, as `lose` does above.
- The fake device does not declare cleared buffers, so End is uncertain and
  `clean` is `False` even when every frame arrived.

Every event of the file is either delivered or inside the ledger. On
`hand_wave2_slice.raw` (11,269 events, plus 5 before the first TIME_HIGH),
`speed=0` delivered all 11,269 events at every frame size tried (`max_words`
32, 128, 4096 and 100000). Each ledger held the same two records: the 5 events
before the time base, counted exactly (`Decode / BeforeTimeBase`), and
`Capture / Unknown` with no upper bound, because Python reads no receiver
counters.

## Recorded deliveries

`RecordedReplay` streams what an archive recorded: each packet's wire bytes as
admission saw them, with its ordinal and arrival stamp, the refused frames, and
the gap and termination evidence. It never makes packets up.

```rust,ignore
use unievent_backend_replay::{RecordedReplay, ReplayLimits};

for rec in RecordedReplay::open(&bytes, ReplayLimits::default())? {
    let rec = rec?;   // an error is terminal
    // rec.ord, rec.arrival_ns, rec.body (Packet, Refused, Json or Meta), rec.unverified
}
```

- Memory is bounded by `ReplayLimits`, whatever the file's length: 1 MiB of
  metadata, 8 MiB for one stored record, 32 MiB of records kept from one
  chunk, and 128 MiB of codec scratch by default. Past a limit, the reader
  fails.
- Each packet is admitted again against its stored declaration. Ordinals must
  follow on, and a packet must not repeat a seq that a gap record already
  passed.
- A cut archive returns its valid prefix, then an `UnexpectedEof` error. It
  never invents an End. Truncation confined to the summary/footer area after
  `DataEnd` is not detected by the streaming iterator.
- `uncertain(stream, boot)` is `Some(true)` once the records seen leave that
  boot uncertain. A terminal iterator error marks every known source
  uncertain, including sources whose End was already returned.
- `durable_up_to` and `closed` records carry an `unverified` flag when the
  streaming reader cannot check them against the rest of the file. A region
  with all required preceding records can return either record verified. For
  the full labels (durability, boot completion, holes), use `recover` (see
  [Recovering archives](read-archive.md)).

`RecordedReplay` is an iterator, not a backend: it does not feed a session.

### Example

The example reads the archive fixture that ships with the repository, whole,
then cut to two thirds of its length.

Source: `docs/examples/src/replay_3.rs`

```rust,ignore
{{#include ../../examples/src/replay_3.rs}}
```

```bash
cargo run --manifest-path docs/examples/Cargo.toml --release --bin replay_3 -- crates/unievent-conformance/fixtures/archive_v1.mcap
```

**Output:**

```text
whole archive (13407 bytes):
    1. metadata event_vision_sdk.session
    2. metadata event_vision_sdk.source
    3. metadata event_vision_sdk.source
    4. metadata event_vision_sdk.source
    5. packet 1/7 seq 1: RawPacket, 100 bytes
    6. packet 1/7 seq 1: Progress, 108 bytes
    7. packet 2/1 seq 1: RawPacket, 101 bytes
    8. packet 1/3 seq 1: RawPacket, 105 bytes
    9. packet 1/7 seq 2: RawPacket, 108 bytes
   10. packet 2/1 seq 2: RawPacket, 113 bytes
   11. packet 2/1 seq 2: Progress, 108 bytes
   12. packet 1/3 seq 2: RawPacket, 163 bytes
   13. packet 1/7 seq 3: RawPacket, 164 bytes
   14. packet 2/1 seq 3: RawPacket, 201 bytes
   15. packet 1/3 seq 3: RawPacket, 350 bytes
   16. evidence durable_up_to (unverified)
   17. packet 1/3 seq 3: Progress, 108 bytes
   18. packet 1/7 seq 5: RawPacket, 107 bytes
   19. packet 2/1 seq 4: RawPacket, 102 bytes
   20. packet 1/3 seq 4: RawPacket, 1000 bytes
   21. evidence durable_up_to (unverified)
   22. packet 1/7 seq 6: RawPacket, 103 bytes
   23. packet 1/7 seq 6: Progress, 108 bytes
   24. packet 2/1 seq 5: RawPacket, 104 bytes
   25. packet 1/3 seq 5: RawPacket, 106 bytes
   26. evidence durable_up_to (unverified)
   27. refused frame, code 0x0108, 116 bytes
   28. refused frame, code 0x0204, 116 bytes
   29. refused frame, code 0x0101, 12 bytes
   30. refused frame, code 0x0107, 124 bytes
   31. packet 1/7 seq 7: End, 116 bytes
   32. packet 1/3 seq 6: End, 116 bytes
   33. packet 2/1 seq 6: End, 116 bytes
   34. evidence durable_up_to (unverified)
   35. evidence closed (unverified)
  35 records, the last one ord 35
  boot 1/7: uncertain Some(false)
  boot 2/1: uncertain Some(false)
  boot 1/3: uncertain Some(false)
the first 8485 bytes only:
  stopped: UnexpectedEof: cut MCAP archive
  24 records, the last one ord 24
  boot 1/7: uncertain Some(true)
  boot 2/1: uncertain Some(true)
  boot 1/3: uncertain Some(true)
```

The fixture holds three sources and four refused frames. The cut copy stops
with `UnexpectedEof` after 24 records. Its three boots read `Some(true)`:
the cut removed the End records that the whole archive has, so each boot
is uncertain.
