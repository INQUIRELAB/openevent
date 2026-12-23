# Jetson

This page covers NVIDIA Jetson boards (aarch64 Linux). OpenEvent has been built
and benchmarked on a clock-locked 25 W NVIDIA Jetson Orin Nano Super (918 MHz,
aarch64 Linux) for file decoding, continuous-streaming S5-ViT-S inference
(47.80 AP reset-free with the compiled 0.5 s radial cap across 20 held-out Gen1
captures) and live 65 s Sony IMX636 streaming (6.53 ms median latency, 8.12 W
mean board power). Direct V4L2 GenX320
sensor capture remains verified only on Raspberry Pi 5; this page gives the
build steps, file-mode check and hardware requirements for live V4L2 capture on
Jetson.

## What to expect

| Use | Status on Jetson | Why |
|---|---|---|
| Build | Verified on Jetson Orin Nano Super | Builds natively with Rust 1.91+ and a C compiler, as on any Linux |
| Reading files, CLI, Rust and Python serving | Verified on Jetson Orin Nano Super | Native aarch64 NEON event batches plus CUDA/TensorRT inference and Bit-Deficit serving |
| Python package | Verified on Jetson Orin Nano Super | Build from source with `maturin` (`[zoo]` / `[torch]` extras for CUDA/TensorRT), see [Installing the Python package](../guides/python-install.md) |
| Live GenX320 V4L2 capture | Unverified; requirements below | The backend's defaults name Raspberry Pi 5 devices, and the receiver counters exist only for the Pi's receiver |

## Build

Build and install on the board, as on x86 Linux:

```bash
cargo build --release -p unievent-cli
cargo install --locked --path crates/unievent-cli
```

Cross-compiling from another machine needs an aarch64 C cross-compiler,
because two dependencies compile C code. See
[Raspberry Pi 5](install-pi5.md#2-build-on-the-board) for the error you get
without one.

## File-mode check

`event-vision-sdk hash` decodes a RAW file once whole, then again in many random
splits, and checks that every split gives the same events. `--sink soa` takes
the live decoding path: the batches the live pipeline builds, with NEON on
aarch64. It exits with status 1 if any split differs. Run it on the file that
ships with the repository:

```bash
./target/release/event-vision-sdk hash crates/unievent-backend-genx320/fixtures/hand_wave2_slice.raw --seeds 4 --sink soa
```

On x86-64 it printed:

```text
file=crates/unievent-backend-genx320/fixtures/hand_wave2_slice.raw format=Evt21 payload_bytes=98304 sink=soa arch=x86_64
soa_dense_words=0 (words with more than 4 events: SoaSink table path, NEON on aarch64)
sums n=11269 sum_x=1853727 sum_y=1745122 sum_p=5924 sum_t=89573543
whole hash=f13d6d28e1f3532a ledger={"records":[{"stage":"Decode","cause":"BeforeTimeBase","frames":0,"packets":0,"words":5,"bytes":0,"events":5,"events_hi":5,"events_kind":"exact","first_offset":null},{"stage":"Io","cause":"Unknown","frames":0,"packets":0,"words":0,"bytes":0,"events":0,"events_hi":null,"events_kind":"at_least","first_offset":98304}],"anomalies":[],"overlaps":[]}
time_high_jumps=0 time_high_jump_us=0 (TIME_HIGH steps past 64 us: holes in sensor time)
split seed=0 max_chunk=2097152 calls=1 n=11269 hash=f13d6d28e1f3532a IDENTICAL
split seed=1 max_chunk=64 calls=3029 n=11269 hash=f13d6d28e1f3532a IDENTICAL
split seed=2 max_chunk=65536 calls=3 n=11269 hash=f13d6d28e1f3532a IDENTICAL
split seed=3 max_chunk=64 calls=3005 n=11269 hash=f13d6d28e1f3532a IDENTICAL
```

On a Jetson the first line should say `arch=aarch64`. The event count, the
four sums and the hash depend only on the file. If they differ from the
lines above, the build is wrong; please report it.

`hash` decodes through the same reader as `info`, so its ledger includes
the file's uncertain-end record. See
[Your first file](first-file.md#the-unknown-tail).

## What live capture needs

The GenX320 backend reads frames from a V4L2 capture device into DMA-BUF
buffers (buffers the receiver writes into directly), and talks to the sensor
over I2C. On a Jetson, each of these must hold:

1. **A GenX320 driver** that presents the sensor as a V4L2 capture device
   delivering EVT 2.1 frames, each ending in the format's end-of-frame
   marker. The SDK reads the frame size the driver has set and does not change
   the video format. Whether such a driver exists for your Jetson is outside
   the SDK.
2. **A DMA-BUF heap** under `/dev/dma_heap/`. The default name is
   `vidbuf_cached`, the Raspberry Pi kernel's. On a Jetson, list
   `/dev/dma_heap/` and name a heap in a profile:

   ```toml
   schema_version = 1
   [device]
   backend = "genx320"
   [transport]
   v4l2_heap = "system"
   ```

   Pass it with `--profile FILE`. `system` is an example name; use one your
   kernel lists.
3. **The I2C bus**, for sensor configuration and identity. The default
   `/dev/i2c-10` is the Raspberry Pi 5 camera connector's bus. Pass
   `--i2c PATH` with your board's bus, or `--i2c none`.
4. **Receiver discard counters: not available.** The SDK reads them only from
   the Raspberry Pi 5 receiver (`rp1-cfe`). Pass `--csi2-regs none`.
   Without `--receiver-helper`, an unopenable file disables the counter
   reader. Either way every run's ledger then holds `Capture / Unknown`:
   receiver drops cannot be ruled out.

A recording made with `event-vision-sdk capture` gets a RAW header with the date,
the EVT 2.1 format and sensor geometry, the generation, the sensor name
and the recorder version. It does not name the receiver or camera
integrator.

## Live-capture check

The device-node check from the Raspberry Pi 5 page takes the same options as
the CLI and reports what is missing. Run it with your board's settings:

```bash
cargo run --manifest-path docs/examples/Cargo.toml --release --bin install_pi5_1 -- --dev /dev/video0 --profile jetson.toml --i2c none --csi2-regs none
```

Source and full description: [Raspberry Pi 5, step 4](install-pi5.md#4-check-the-device-nodes).

Here `jetson.toml` is the profile above. On a machine without a camera
(x86-64), with that profile in the current folder, it printed:

```text
os        linux x86_64
found     no V4L2 device (/sys/class/video4linux)
found     no DMA-BUF heap (/dev/dma_heap)
video     MISSING  /dev/video0: No such file or directory (os error 2) (required: the V4L2 capture device, --dev)
heap      MISSING  /dev/dma_heap/system: No such file or directory (os error 2) (required: the DMA-BUF heap, a profile's transport.v4l2_heap)
i2c       off      --i2c none: configuration requests are refused
receiver  off      --csi2-regs none: receiver drops are recorded as Capture / Unknown
result    2 required item(s) missing: live capture cannot start
```

The heap line shows the profile's heap: `system` under `/dev/dma_heap/`.
A profile without `schema_version` stops the program after the two `found`
lines, before the device checks, with exit status 1:
`Error: "profile: Missing { key: \"schema_version\" }"`.

It exited with status 1. When every required line says `ok`, the device
nodes open. That does not prove the driver delivers GenX320 frames: run
[Your first live capture](first-live.md) next, and read the ledger.

See [Platform support](../platforms/support.md) for the tested and untested
combinations.
