# Raspberry Pi 5

This page sets up live capture from a GenX320 sensor on a Raspberry Pi 5. The
SDK is not specific to this board: the Pi 5 is the board with recorded live
runs, and a few defaults name its devices. Each default is listed below with
the option that changes it.

## What has been run on a Pi 5

Recorded runs on a Raspberry Pi 5 with a GenX320, on pre-release code
(2026-10-21):

| Run | Result |
|---|---|
| Host clearing proof: 1,000,000 frames in five segments of 200,000, 02:11 to 05:30 CDT | 0 violations (no frame held bytes from an earlier use of its buffer); 0 sequence gaps; bytes withheld past each frame's stopping word: 0.078% of the bytes published |
| Its control: 100,000 frames with one cache step left out on purpose | 279,052 violations: the check detects what it is meant to |
| 1 h unattended capture, 05:31 to 06:31 CDT: clearing on, receiver counters on, two forced device errors, a new viewer every 5 minutes | Exit 0; 2 restarts over 3 boots; 899,570 packets on the recording lane, 0 lost by the lane, 0 out of order; 2 source losses, one at each restart |

These runs used test programs built on the SDK, not the `event-vision-sdk` command.
[Your first live capture](first-live.md) explains packets, lanes and boots.

## 1. Requirements

- **A 64-bit OS** on the Pi (aarch64 Linux). On aarch64 the event batches use
  NEON (Arm's vector instructions) to unpack events.
- **Rust 1.91 or newer and a C compiler**, as in
  [Installing on x86 Linux](install-x86.md#1-install-the-build-tools).
- **A GenX320 kernel driver** that presents the sensor as a V4L2 capture
  device on the Pi's camera receiver (`rp1-cfe`). The SDK does not ship a
  driver. It reads the frame size the driver has set (`VIDIOC_G_FMT`) and does
  not change the video format.
- **A DMA-BUF heap**: a device under `/dev/dma_heap/` that hands out buffer
  memory. The default is `vidbuf_cached`, the heap OpenEB's Raspberry Pi
  patch uses. The SDK maps those buffers through the CPU cache and syncs them
  around each frame.

## 2. Build on the board

Build and install as on x86, on the Pi itself:

```bash
cargo build --release -p unievent-cli
cargo install --locked --path crates/unievent-cli
```

This puts `event-vision-sdk` in `~/.cargo/bin`, which rustup adds to your `PATH`.
See [Installing on x86 Linux](install-x86.md#4-install-the-command) for
other install locations.

Building on another machine for the Pi needs an aarch64 C cross-compiler and
linker as well as the Rust target. Without the cross-compiler, the build
stops at the first crate with C code. On an x86 machine with the
`aarch64-unknown-linux-gnu` Rust target but no cross-compiler:

```text
$ cargo check --release --target aarch64-unknown-linux-gnu -p unievent-cli
warning: unievent-lz4@1.0.0: Compiler family detection failed due to error: ToolNotFound: failed to find tool "aarch64-linux-gnu-gcc": No such file or directory (os error 2)
error: failed to run custom build command for `unievent-lz4 v1.0.0 (/path/to/openevent/crates/unievent-lz4)`
```

The live-capture crates alone have no C code. They check for that target
without a cross-compiler:

```bash
cargo check --release --target aarch64-unknown-linux-gnu -p unievent-backend-genx320 -p unievent-session -p unievent-capture -p unievent-profile
```

This finished without error on x86-64.

## 3. The devices live capture opens

`event-vision-sdk capture` and `event-vision-sdk bench --secs N` open these, in this order:

| What | Default | Option | Access needed | If it is missing |
|---|---|---|---|---|
| Receiver's discard counters | the first `/sys/kernel/debug/rp1-cfe*/csi2_regs`, else `/sys/kernel/debug/rp1-cfe:1f00110000.csi/csi2_regs` | `--csi2-regs PATH` or `none` | read; debugfs is normally root-only | The ledger records `Capture / Unknown` (see below) |
| Sensor registers (I2C) | `/dev/i2c-10`, the Pi 5 camera connector's bus | `--i2c PATH` or `none` | read and write | Configuration requests are refused; capture still runs |
| V4L2 capture device | `/dev/video0` | `--dev PATH` | read and write | Capture does not start |
| DMA-BUF heap | `/dev/dma_heap/vidbuf_cached` | a profile's `transport.v4l2_heap` (`--profile FILE`) | read | Capture does not start |

Notes:

- **Which video node.** The receiver can create several `/dev/video*` nodes.
  The program in step 4 prints each node's driver name, from
  `/sys/class/video4linux/<node>/name`, so you can pick the right one for
  `--dev`.
- **Permissions.** Run `ls -l /dev/video0 /dev/dma_heap/* /dev/i2c-10` and
  check that your user has the access in the table. On many images the video
  node belongs to the `video` group and the I2C node to the `i2c` group. That
  is an assumption about your OS image, not something the SDK sets up.
- **The heap by profile.** `--profile` reads a profile file, and the command
  uses one setting from it: `transport.v4l2_heap`. A heap is named under
  `/dev/dma_heap/`, or by a path starting with `/`. A minimal profile:

  ```toml
  schema_version = 1
  [device]
  backend = "genx320"
  [transport]
  v4l2_heap = "system"
  ```

  The other settings of a profile (biases, filters) are refused by name.
  See [Configuration](../reference/configuration.md).

### Choose how receiver drops are counted

The Pi's receiver counts the CSI-2 packets it discards (overflow, inactive,
unmatched and length-limit counters). These counters are the only witness of
data the receiver dropped before any frame reached memory. Decide how the
command reads them:

| Choice | How | What the ledger can say |
|---|---|---|
| Direct read | Make `csi2_regs` readable by the process (for example, run as root) | Discards counted between reads at known times. The command reads about every 20 ms while frames arrive. When no two reads are more than 0.0536 s apart, a counter wrap is ruled out and a run without discards adds no receiver record |
| `sudo` helper | Pass `--receiver-helper` when the file cannot be opened directly: the command starts one `sudo -n` shell that reads the file on request. `-n` never asks for a password; it fails instead. Without `--receiver-helper`, an unopenable file disables the counter reader | Discards are counted, but the read times are not known, so a counter wrap cannot be ruled out. Every run then records `Capture / Unknown` |
| Off | `--csi2-regs none` | Nothing about receiver drops: every run records `Capture / Unknown` |

`Capture / Unknown` means an unknown number of events (at least 0, no upper
bound) may be missing. It does not mean something was lost. The command never
reports receiver drops as zero when it could not read the counters.

## 4. Check the device nodes

This program checks what `event-vision-sdk capture` needs, without streaming. It
takes the CLI's own options, opens each device node as the CLI opens it, and
closes it again. It configures nothing and starts no `sudo`.

Source: `docs/examples/src/install_pi5_1.rs`

```rust
{{#include ../../examples/src/install_pi5_1.rs}}
```

Run it on the Pi:

```bash
cargo run --manifest-path docs/examples/Cargo.toml --release --bin install_pi5_1 -- --dev /dev/video0
```

It prints one line per device node and exits with status 1 when a required
node does not open. On an x86-64 machine with no camera it printed:

```text
os        linux x86_64
found     no V4L2 device (/sys/class/video4linux)
found     no DMA-BUF heap (/dev/dma_heap)
video     MISSING  /dev/video0: No such file or directory (os error 2) (required: the V4L2 capture device, --dev)
heap      MISSING  /dev/dma_heap/vidbuf_cached: No such file or directory (os error 2) (required: the DMA-BUF heap, a profile's transport.v4l2_heap)
i2c       MISSING  /dev/i2c-10: No such file or directory (os error 2) (optional: without it, configuration requests are refused)
receiver  MISSING  /sys/kernel/debug/rp1-cfe:1f00110000.csi/csi2_regs: No such file or directory (os error 2) (optional: pass --receiver-helper to permit sudo -n, or --csi2-regs none)
result    2 required item(s) missing: live capture cannot start
```

It exited with status 1. With `--csi2-regs none --i2c none`, the last two
checks are skipped:

```text
i2c       off      --i2c none: configuration requests are refused
receiver  off      --csi2-regs none: receiver drops are recorded as Capture / Unknown
```

## 5. Host clearing

A receiver buffer is reused for later frames. A short frame can leave the
words of a longer earlier frame behind it. So the SDK clears each buffer on
the CPU, up to its last non-zero byte, before handing it back to the driver.
This is **on by default** for every public way of opening the device. The
SDK's latency tool is the one user that turns it off, for raw timing, and it
says so in its output (`stream: uncleared`).

Cost, from the recorded
[clearing proof](../platforms/linux-live.md#the-clearing-proof-1000000-frames):
the clear took 0.85 to 0.90 ms per frame while the proof put the Pi's memory
under load.

The camera's buffers end each frame with an end-of-frame marker word. The
capture never publishes the word that stops a frame, or anything after it,
and counts those bytes as withheld. An End after any withheld bytes is
uncertain, never complete. So a clean capture of real frames ends
**uncertain by a few bytes per frame**: 8 bytes for the marker itself, about
12 bytes per frame on average in the recorded Pi runs (0.233% of the bytes in
the [clearing proof](../platforms/linux-live.md#the-clearing-proof-1000000-frames)),
because about half of real frames carry a second marker-like word. See
[Your first live capture](first-live.md#why-the-end-is-uncertain).

## Next

- [Your first live capture](first-live.md)
- [Linux live capture](../platforms/linux-live.md), for V4L2, DMA heaps, I2C
  and the receiver in depth
- [Live camera guide](../guides/live-camera.md)
