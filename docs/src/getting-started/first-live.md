# Your first live capture

This page captures events through the **session**, the SDK's live runtime.
The program runs without a camera: the GenX320 backend reads the shipped
recording slice through the SDK's fake device. Everything after the device
line is the code of a camera run.

## How live data flows

1. The **backend** owns the device. For the GenX320 it takes each frame from
   the V4L2 receiver, decodes and accounts it, and publishes it as packets:
   a Clock record, then each frame's sensor bytes as `RawPacket`s, then an
   End record when it stops.
2. The **session** runs one capture thread. It checks every packet and its
   sequence number (seq), which the source assigns. It copies each admitted
   packet once into storage the session owns, and hands it to every lane in
   seq order. A missing seq becomes a loss item on every lane.
3. A **lane** is one consumer's queue, with its own budget. Its policy says
   what happens when the consumer falls behind: drop the oldest or the newest
   packet, or, for a **required** lane, end loudly or record a gap.
4. A **batcher** on your side of the lane decodes the raw packets into event
   batches, and passes every other item (a control record, a loss, the end)
   through in order.

[Live buffers](../concepts/live-buffers.md) explains the copies, credits and
ownership in full.

## The program

Source: `docs/examples/src/first_live_1.rs`

```rust
{{#include ../../examples/src/first_live_1.rs}}
```

The parts to notice:

- **The device.** `cut` slices the file's EVT 2.1 words into frames of at
  most 128 words, 4 ms apart, each closed by the end-of-frame marker.
  `clearing()` and `declaring(...)` make the fake declare what the real
  device declares: its buffers are cleared before each fill, and bytes never
  written read as zero.
- **The required lane.** `Policy::Required { fail: true }` with 512 credits:
  the lane may hold 512 data packets at once. If the consumer falls that far
  behind, the lane ends with `Reason::Full` instead of skipping packets.
  `control: 64` is its budget for control records and losses.
- **The bounded receive.** `batches.next(50 ms)` applies its timeout to each
  `recv` inside the batcher. Once a batch opens, each recv waits for the
  smaller of 50 ms and the remaining batch age (default 50 ms), so the call
  can return later than one timeout. On `RecvError::Timeout` the loop checks
  the clock and waits again, so a silent camera never hangs it.
- **The orderly stop.** `session.stop()` asks the source to stop. The source
  publishes what it already acquired, then its End record. The lane ends
  after End, with `Reason::SourceEnded`.
- **The final health.** `session.finish(5 s)` waits for the capture thread,
  then returns the session's health: per lane, and for the source.
- **The ledger.** The backend hands its accounting out at End. `build_ledger`
  turns it into a loss ledger, the same kind a file read gives.

## Run it

```bash
cargo run --manifest-path docs/examples/Cargo.toml --release --bin first_live_1 -- crates/unievent-backend-genx320/fixtures/hand_wave2_slice.raw
```

The fake device has 199 frames. It runs out long before the default 10 s
stop, so the source ends by itself:

```text
device:   199 frames from crates/unievent-backend-genx320/fixtures/hand_wave2_slice.raw
end:      last committed seq 200, tail Uncertain(Count { unit: Bytes, lo: 0, hi: Some(1592) })
received: 11269 events; stop called: false; lane ended: SourceEnded
time:     2686400 .. 2702619 us sensor time
lane:     delivered 199, lost 0, tail Uncertain { last_committed: 200 }
source:   admitted 201, source lost 0, restarts 0, tail Uncertain { last_committed: 200 }
record:   Capture / DeclaredStartupGap: at least 0 events, no upper bound
record:   Decode / BeforeTimeBase: exactly 5 events
lost:     exactly 5 events
```

Pass a stop time in milliseconds as the second argument. With `0`, the
program calls `stop()` before its first receive:

```bash
cargo run --manifest-path docs/examples/Cargo.toml --release --bin first_live_1 -- crates/unievent-backend-genx320/fixtures/hand_wave2_slice.raw 0
```

```text
device:   199 frames from crates/unievent-backend-genx320/fixtures/hand_wave2_slice.raw
end:      last committed seq 2, tail Uncertain(Count { unit: Bytes, lo: 0, hi: Some(8) })
received: 59 events; stop called: true; lane ended: SourceEnded
time:     2686400 .. 2686494 us sensor time
lane:     delivered 1, lost 0, tail Uncertain { last_committed: 2 }
source:   admitted 3, source lost 0, restarts 0, tail Uncertain { last_committed: 2 }
record:   Decode / BeforeTimeBase: exactly 5 events
lost:     exactly 5 events
```

The source had taken one frame when the stop arrived. It published that frame
and then End. The stop races the capture thread, so on another machine the
number of frames before End can differ.

## Reading the output

- **`end`.** The End record: the last seq the source committed, and its
  verdict on the stream's tail. `Uncertain` with 0 to 1,592 bytes means up to
  1,592 bytes may be missing at the end: 8 bytes for each of the 199 frames.
  The next section explains why.
- **`received`.** All 11,269 events of the slice reached the program, the same
  count as the [file read](first-file.md). The 5 events before the first
  TIME_HIGH word are missing here too.
- **`time`.** Live batches carry **sensor time**: 2,686,400 µs is the first
  TIME_HIGH word's time, the shift a file read subtracts.
- **`lane`.** 199 data records delivered: the 199 frames' data packets.
  None lost to this lane. `delivered` counts data records only; Config,
  Clock, Progress and End do not contribute.
- **`source`.** 201 packets admitted: one Clock, 199 data packets and one
  End. None lost before the session, no restarts. The source tail is the
  End record's verdict.
- **`Capture / DeclaredStartupGap`.** The step between the first two frames.
  The device does not promise that no frame is lost at start-up
  (`startup_continuous: false`), and nothing would count such a frame. The
  ledger records that an unknown number of events may be missing there, as
  a declared startup boundary. With one frame only, as in the second run,
  there is no such step.
- **`Decode / BeforeTimeBase`.** The same 5 events as in the file read, but
  counted differently. The file read keeps them in a ledger note and records
  no loss for them, so its `lost` line is "at least 0 events". The live
  path has no file start to tell it that these words open a slice cut out of
  a longer recording, so it records them as a loss of exactly 5 events, and
  its `lost` line is "exactly 5 events".

### Why the end is uncertain

The GenX320 backend publishes each frame's words up to the first word that
passes the end-of-frame test. It never publishes that word or anything after
it, because no content proves those bytes are the frame's own. It counts them
as withheld: possibly lost. So End's tail is uncertain, bounded by the bytes
withheld. A normal nonempty capture with withheld bytes ends `Uncertain` with a small
bound. `Complete` is possible only when no bytes were withheld and no other
uncertainty condition applies.

On a real GenX320 the bound is about 12 bytes per frame on average: 8 bytes
for the frame's own marker, and about half of real frames carry a second
marker-like word. That is 0.233% of the bytes, in the recorded Raspberry Pi 5
runs of 2026-10-21. See [Completion](../concepts/completion.md) for every
`Complete`, `Uncertain` and clean label.

## On a camera

On Linux, replace the fake device with the V4L2 device. The rest of the
program stays the same:

```rust,ignore
use unievent_backend_genx320::v4l2::{I2c, V4l2Device, I2C_BUS};
use unievent_backend_genx320::{heap_path, Genx320, Options};

let i2c = I2c::open(I2C_BUS).ok(); // None: register access returns `Unsupported` with `no register access`
let device = V4l2Device::open("/dev/video0", 32, &heap_path("vidbuf_cached"), i2c)?;
let backend = Genx320::new(device, Options::default())?;
```

`V4l2Device::open` starts streaming, with host clearing on. On a machine
without a camera it fails at once:

```text
Error: Custom { kind: NotFound, error: "open /dev/video0: No such file or directory (os error 2)" }
```

[Raspberry Pi 5](install-pi5.md) lists the device nodes and their access.

### Recorded camera run

No camera was used for this page. The longest recorded run of this code path
on a camera: a Raspberry Pi 5 with a GenX320, 2026-10-21, 05:31 to 06:31 CDT,
one hour through the session with clearing on and the receiver counters read.
Two device errors were forced, at 20 and 40 minutes, and the session was
supervised, so it restarted the source each time:

- exit 0, 2 restarts, 3 boots;
- 899,570 packets on the recording lane, 0 lost by the lane, 0 out of order;
- 2 source losses, one at each restart;
- a new viewer lane every 5 minutes: 12 viewers, each received its packets in
  order.

That run used a test program, not this example. For restarts and unattended
operation, see [Unattended operation](../guides/unattended.md).

## The same from the command line

On a camera, `event-vision-sdk capture` records for a set time and builds the ledger:

```bash
event-vision-sdk capture --secs 10 --out rec.raw
```

It reads one required lane, writes the raw bytes to `rec.raw` under a RAW
header, prints a report, and writes the same report to `rec.raw.ledger.txt`.
`event-vision-sdk bench --secs 10` does the same without a file. Options:
`--dev`, `--nbuf`, `--profile`, `--i2c`, `--csi2-regs`, and three
fault-injection flags; see the [CLI reference](../reference/cli.md).

Read the report, not the exit status:

- The command exits with status 0 when the capture qualifies as
  [clean except declared](../concepts/completion.md#clean-except-declared):
  the session, the lane, the accounting and the ledger all pass. A GenX320
  capture with clearing on must also have announced withheld bytes equal to
  the measured stopping-suffix bound and `verified_empty_bytes`, with
  `unproven_withheld_bytes=0`. Its ledger can qualify while
  `ledger_clean=false` and the source tail is `Uncertain`. All other
  completion checks must pass. An unqualified capture exits with status 1.
- `ledger_clean` is `false` on a GenX320, because the startup boundary and
  the withheld stopping words are incidents. `clean_except_declared` is
  `true` when those incidents carry valid declarations and no anomaly or
  undeclared loss was recorded.
- Check `lane_lost=0` and `source_lost=0` on the `session` line, the
  `withheld_bytes` line, and the records in `ledger=`.

Two more things to know before you point `--out` at a file:

- The camera is opened before the output file is created. If the camera does
  not open, the command writes no RAW file. With a `--out` path, it writes a
  ledger sidecar (`rec.raw.ledger.txt`) that records `session_started=false`
  and the failure. Recording uses a sibling temporary file and publishes it
  after flushing and syncing, so a failed write does not leave a truncated
  destination.
- The RAW header holds the date in UTC, the format, the sensor name and the
  recorder version. It names no camera integrator, since the receiver cannot
  tell which one built the camera.

On a machine without a camera, with the receiver counters and I2C off:

```bash
event-vision-sdk capture --secs 1 --out cap.raw --csi2-regs none --i2c none
```

```text
error: dmabuf stream on /dev/video0 (/dev/dma_heap/vidbuf_cached): open /dev/video0: No such file or directory (os error 2)
```

It exited with status 1 and wrote no `cap.raw`. If `--out` was given, a
ledger sidecar at `cap.raw.ledger.txt` records the failure.

## Next

- [Live camera guide](../guides/live-camera.md): preflight, configuration
  requests, disconnects and restarts.
- [Recording](../guides/record.md): recording without silently losing data.
- [Live capture from Python](../guides/python-live.md).
