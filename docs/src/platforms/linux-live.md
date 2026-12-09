# Live capture on Linux

The GenX320 backend reads the sensor through four Linux kernel interfaces.
This page says what each one is, what the SDK assumes about it, and what
happens when it is missing.

It is the platform reference. For a first capture, see
[Your first live capture](../getting-started/first-live.md). For the backend's
controls and restarts, see [Live camera](../guides/live-camera.md).

## The four interfaces

| Interface | Default | Change it with | Needed? | Without it |
|---|---|---|---|---|
| **V4L2 capture device**: the receiver that writes frames into memory | `/dev/video0` | CLI `--dev PATH`; Python `Camera(dev=...)` | yes | Opening fails, and the command exits 1 |
| **DMA-BUF heap**: the kernel allocator for the frame buffers | `/dev/dma_heap/vidbuf_cached` | a profile's `[transport] v4l2_heap`, passed with `--profile FILE`; Python `Camera(heap=...)` | yes | Opening fails, and the command exits 1 |
| **I2C bus**: the sensor's registers | `/dev/i2c-10`, address `0x3C` | CLI `--i2c PATH` or `--i2c none`; Python `Camera(i2c=...)` | no | Every configuration request is refused |
| **Receiver counters**: rp1-cfe's discard registers in debugfs | the first `/sys/kernel/debug/rp1-cfe*/csi2_regs` | CLI `--csi2-regs PATH` or `--csi2-regs none` | no | The ledger records receiver losses as unknown |

A few terms:

- **V4L2** (Video4Linux2) is the Linux interface for capture devices.
- A **DMA-BUF heap** hands out memory that a device can write to directly.
  `vidbuf_cached` is the heap OpenEB's Raspberry Pi patch uses: the CPU reads
  the frames through its cache.
- **rp1-cfe** is the camera receiver of the Raspberry Pi 5. The receiver
  counters exist only there.
- **debugfs** is a kernel file system for diagnostics. Reading it usually needs
  root.

The defaults are the Raspberry Pi 5's. On another board, pass the device, the
heap and the bus explicitly.

### The heap name

`transport.v4l2_heap` takes a heap name or an absolute path. A name is looked
up under `/dev/dma_heap/`. A value that starts with `/` is used as it is. For
example, this profile picks the heap `/dev/dma_heap/system`:

```toml
schema_version = 1
[device]
backend = "genx320"
[transport]
v4l2_heap = "system"
```

The CLI reads only this setting from a profile. Any other setting supplied
explicitly by the profile is rejected, see
[Configuration](../reference/configuration.md).

### I2C and receiver-helper flags

The CLI's `--i2c PATH|none` picks the I2C bus or turns register access
off. The CLI first tries to open the receiver-counter file directly.
`--receiver-helper` permits the `sudo -n` helper fallback when direct access
fails; the helper is disabled by default.

## How the SDK uses V4L2

`V4l2Device::open` (and the CLI and Python on top of it) does this, in order:

1. Opens the device non-blocking.
2. Verifies GenX320 identity, then reads the current format with
   `VIDIOC_G_FMT` and takes its `sizeimage`.
   It never sets a format: the driver must already be configured for the
   sensor.
3. Asks for `nbuf` DMA-BUF buffers (`VIDIOC_REQBUFS`; the CLI asks for 32).
   Each is `sizeimage` rounded up to 4,096 bytes.
4. Allocates each buffer from the heap (`DMA_HEAP_IOCTL_ALLOC`), maps it into
   memory and queues it (`VIDIOC_QBUF`).
5. Starts streaming (`VIDIOC_STREAMON`).

While streaming, each frame is dequeued with `VIDIOC_DQBUF`. CPU access to the
buffer is bracketed by `DMA_BUF_IOCTL_SYNC` calls. The frame is decoded where
it lies, without a copy. The buffer goes back to the driver only at the next
frame, so the bytes cannot change while they are in use.

These assumptions are built in:

- **Single-planar capture.** The buffer type is `V4L2_BUF_TYPE_VIDEO_CAPTURE`
  with `V4L2_MEMORY_DMABUF`. A receiver that offers only multi-planar buffers
  is not supported.
- **Target-derived types.** The V4L2 ABI structures use `libc::c_long` and
  `libc::c_ulong` for the target, so the ioctl sizes match the kernel on
  both 32-bit and 64-bit Linux.
- **Sensor identity verification.** Before streaming, `verify_sensor` queries
  capabilities and inspects the media graph associated with the opened video
  device. One unambiguous connected GenX320 sensor is sufficient. Contradictory
  graph evidence rejects the device. Otherwise, a GenX320 token in the driver,
  card or bus string, or a supported I2C chip ID (`0xb0602003` or
  `0x30501c01`), can establish identity. Failure returns `InvalidData`.
  `IdentityPolicy::BringUpUnchecked` skips the check for explicit bring-up.
  `open_with_identity_policy` and `open_clearing_with_identity_policy` accept a
  policy.
- **End-of-frame marker.** A frame ends at the first word that passes the
  end-of-frame test, `(w & 0xE00000FF00000000) == 0xE000001900000000`. This is
  the word rp1-cfe buffers end with under the driver setting
  `PSEE_VAR_V4L2_BSIZE=1`. Nothing after it is published.
- **Clock.** Buffer timestamps are taken as `CLOCK_MONOTONIC` microseconds.
- **Device loss.** An error `ENODEV`, `ENXIO`, `EIO` or `ESHUTDOWN` means the
  device is gone. So does `POLLERR` or `POLLHUP` on the device. The source then
  ends with an uncertain tail, and a supervised session can restart it.
- **Silence.** No frame for 500 ms while streaming, or for 5 s before a boot's
  first frame, also ends the source (`Options::silence`, `Options::startup`).
- **Interrupted calls** are retried up to 10,000 times, and never past the
  caller's deadline. The teardown at drop retries for at most 500 ms.

## Host clearing

A receiver can reuse a buffer and write a shorter frame into it. The end of the
buffer then still holds an earlier frame's words: a **stale tail**. Read as
events, those words would be old data at wrong times.

So every buffer is **cleared** on the CPU before it goes back to the driver:
zeroed up to its last non-zero byte. A later frame that writes less then leaves
zeros, never old words. A buffer whose cache sync fails is taken out of
rotation (**quarantined**), never queued uncleared.

Clearing is on by default for every opener: `V4l2Device::open`,
`DmabufStream::open`, `genx320_stream`, the CLI's `capture` and `bench --secs`,
and Python's `Camera`. Two openers turn it off:
`DmabufStream::open_without_clearing` and `genx320_stream_without_clearing`.
The latency tool `event-vision-sdk latency` uses the second, because the clear costs
time on the capture thread. It says so on stderr:

```text
stream: uncleared (host stale-tail clearing disabled)
```

Clearing has one cost you will see in every result. The word that stops a
frame's publication is always counted as withheld, so a clean stream never ends
[complete](../appendix/glossary.md). Its End is `Uncertain`, within the withheld bytes.
`event-vision-sdk capture` and `event-vision-sdk bench --secs` succeed on
[clean except declared](../appendix/glossary.md): the only losses are those the
producer declared and bounded. With host clearing, announced withheld bytes
must equal the backend's measured stopping-suffix bound and
`verified_empty_bytes`, and `unproven_withheld_bytes` must be zero. Every
other completion check must pass too. This follows from `clean_except_declared` in
`cli/src/live.rs`.

## Receiver counters (rp1-cfe)

The rp1-cfe receiver counts the CSI-2 packets it discards in four registers:
`OVERFLOW`, `INACTIVE`, `UNMATCHED` and `LEN_LIMIT`. CSI-2 is the camera link
between the sensor and the receiver. Each register holds a 24-bit count, the
data type of the last discarded packet (6 bits) and its virtual channel
(2 bits). The registers are never cleared, so the SDK compares two readings:

- The new discards are the count difference modulo 2^24.
- If the count did not change but the data type or channel did, at least one
  packet was discarded.
- A count at `0xFFFFFF` cannot prove that nothing new was discarded. The reading
  is marked **saturated**, and the ledger records it as unknown, never as zero.

Source: `docs/examples/src/linux_live_2.rs`

```rust
{{#include ../../examples/src/linux_live_2.rs}}
```

```bash
cargo run --manifest-path docs/examples/Cargo.toml --release --bin linux_live_2
```

**Output** (the register values are written into the program; none came from a
device):

```text
count rose by 3:
  OVERFLOW  new 3   count_delta 3   dt_vc_changed false saturated false at_least 0
count wrapped past 2^24:
  OVERFLOW  new 21  count_delta 21  dt_vc_changed false saturated false at_least 0
count unchanged, data type changed:
  UNMATCHED new 1   count_delta 0   dt_vc_changed true  saturated false at_least 0
count stuck at 0xFFFFFF:
  OVERFLOW  new 15  count_delta 15  dt_vc_changed false saturated true  at_least 15
a reading without LEN_LIMIT: Err(Missing("LEN_LIMIT"))
```

How the counters are read:

- **Access.** If the file opens, each reading reads it directly. If not, and
  the CLI was started with `--receiver-helper`, it starts one helper process,
  `sudo -n sh`, that prints the file on request. `-n` means sudo fails
  instead of asking for a password. Without `--receiver-helper` (the default),
  the helper is not started. If neither path succeeds, every reading is an
  error and the counters stay unknown.
- **The CLI** reads the counters beside the stream: before streaming, at the
  first frame, about every 20 ms, at the stop and after it. It prints them on
  its `csi2=` line and adds them to the ledger.
- **A Rust program** attaches a reader to the backend with
  `Genx320::with_receiver_from(reader, before)`, where `before` is a reading
  taken before streaming started. The counts then cover the whole boot.
  `Genx320::with_receiver(reader)` has no reading from before streaming, so
  discards before its first reading are not counted, and that boot's End is
  uncertain.
- **Python** never reads them. `Camera(csi2_regs=...)` with any value other
  than `None` raises `NotImplementedError`.

## The I2C bus

The sensor's registers sit at I2C address `0x3C`. Each register has a 16-bit
address and a 32-bit big-endian value. A read is one `I2C_RDWR` call with two
messages. It counts as done only when the kernel reports both messages
transferred.

- The default bus, `/dev/i2c-10`, is the Raspberry Pi 5 camera connector's.
- `event-vision-sdk capture` and `bench --secs` request no configuration. The bus
  can supply a chip-ID fallback for identity verification when media-graph
  evidence permits it. Its access status appears on the `session` line:
  `i2c=open`, or `i2c=unavailable (...): configuration requests are refused`.
- Python's `Camera(i2c="auto")` (the default) opens `/dev/i2c-10` if it can.
  If it cannot, the error is propagated. Pass `i2c="none"` to disable I2C.

## Check a machine

This program asks the SDK's own openers what they reach and prints each
answer. On a machine with a camera, it starts streaming for a moment and stops
again. It never starts the `sudo` helper: it only looks for the counters' file.

Source: `docs/examples/src/linux_live_1.rs`

```rust
{{#include ../../examples/src/linux_live_1.rs}}
```

```bash
cargo run --manifest-path docs/examples/Cargo.toml --release --bin linux_live_1 -- --dev /dev/video0 --dev /dev/null
```

**Output excerpt** on a Linux x86_64 machine with no camera, no heap
and no I2C bus (2026-10-21):

```text
heap, default profile:      /dev/dma_heap/vidbuf_cached (exists: false)
heap, v4l2_heap = "system": /dev/dma_heap/system
video /dev/video0: open /dev/video0: No such file or directory (os error 2) [NotFound]
video /dev/null: GenX320 identity required before streaming: driver="", card="", bus="" (query: Err(Os { code: 25, kind: Uncategorized, message: "Inappropriate ioctl for device" })); media graph: MediaIdentity { sensors: [], attempts: ["FD/sysfs discovery: No such file or directory (os error 2)"], contradictory: false }; chip ID: None (skipped if connected sensor contradicts GenX320, otherwise supplied I2C address 0x3c register 0x14); use IdentityPolicy::BringUpUnchecked only for explicit bring-up [InvalidData]
i2c /dev/i2c-10: /dev/i2c-10: No such file or directory (os error 2) [NotFound]
receiver counters: /sys/kernel/debug/rp1-cfe:1f00110000.csi/csi2_regs (exists: false)
```

The example also prints an outdated helper notice. The CLI first tries direct
access and permits the `sudo -n` fallback only with `--receiver-helper`.
Pass `--csi2-regs none` to skip the counters.

Each failure is explicit:

- A missing device fails at `open`, with the path in the message.
- A node that is not a GenX320 fails the identity check: the `VIDIOC_QUERYCAP`
  query returns empty strings (or fails with `ENOTTY`), and no I2C chip ID is
  found. The message names the driver, card, bus and media-graph discovery
  result, plus whether it attempted the I2C chip-ID read.
- The receiver path printed is the fallback the SDK uses when debugfs cannot be
  listed.

The CLI gives the same answers:

```console
$ event-vision-sdk bench --secs 1 --csi2-regs none --i2c none
error: dmabuf stream on /dev/video0 (/dev/dma_heap/vidbuf_cached): open /dev/video0: No such file or directory (os error 2)
```

Using `/dev/null` fails GenX320 identity verification before streaming. The
diagnostic includes capability-query results, media-graph discovery and
chip-ID status. This command also exits 1:

```bash
event-vision-sdk bench --secs 1 --dev /dev/null --csi2-regs none --i2c none
```

Both commands exit 1. Two more behaviours of `event-vision-sdk capture` to know:

- It opens the device **before** creating the recording output. A capture that
  fails to open leaves no output file.
- If the output path cannot be created, the error names the destination:
  `error: creating output <path>: <reason>`.

## Recorded runs on the Raspberry Pi 5

The camera was not used for this book. These are recorded runs from pre-release
work, on a Raspberry Pi 5 with a GenX320 on rp1-cfe. They ran a pre-release
tree, which already had clearing on by default in `V4l2Device::open`.
That tree is older than the revision this book describes, in which every
opener clears.

### The clearing proof: 1,000,000 frames

2026-10-21, 01:57 to 05:30 CDT. The proof program captured five segments of
200,000 frames with clearing on. Four threads put pressure on the CPU caches,
CPU access was delayed by up to 2 ms, and the sensor's STC filter was switched
on and off every 10,000 frames. Every frame's whole buffer was checked: no zero
word before the marker, and nothing but zeros after the first zero word.

| Run | Frames | Violations | Sequence gaps | Quarantined buffers | Clear time per frame |
|---|---|---|---|---|---|
| Clearing on, 5 segments | 1,000,000 | 0 | 0 | 0 | 0.85 to 0.90 ms |
| Control: the sync that ends CPU access skipped | 100,000 | 279,052 | 0 | 0 | 0.87 ms |

The control shows that the check can see stale bytes when clearing is done
wrong. With clearing on, the five segments withheld 3,996,896 bytes against
5,143,856,880 published, 0.078%. The run report gives 0.233% when the
stopping word is counted as withheld too, and 27.92% under the rule before
clearing. Without the cache pressure, an earlier run measured the clear at
about 155 µs more per frame on the capture thread, with no change in frame
rate.

### Unattended for 1 hour

2026-10-21, 05:31 to 06:31 CDT. A supervised session ran for 3,601 s with the
receiver counters attached. The device layer forced an `EIO` at 20 and 40
minutes. A viewer lane disconnected and reconnected every 5 minutes.

| Result | Value |
|---|---|
| Exit status | 0 |
| Restarts | 2 (one per forced error) |
| Boots | 3 |
| Packets on the lossless ledger lane | 899,570 |
| Lane losses, out of order | 0, 0 |
| Source losses | 2 (one per restart) |
| Viewer connections | 12, about 75,000 packets each, none out of order |
| Session tail at the end | `Uncertain { last_committed: 899571 }` |
