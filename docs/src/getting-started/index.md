# Getting started

event-vision-sdk has three kinds of use. Pick yours, then follow the pages in order.

## Which path is yours?

1. **You have recorded files** (RAW, DAT, AEDAT 4, HDF5) and want to read,
   check, filter or convert them.
   - Any 64-bit Linux machine works. The file readers have no operating-system
     gate, but `unievent-core` refuses i686 at compile time (an alignment
     restriction on `EventCD`).
   - Install: [Installing on x86 Linux](install-x86.md), or build on an Arm
     board as in [Raspberry Pi 5](install-pi5.md) and
     [Jetson](install-jetson.md).
   - Then: [Your first file](first-file.md).
   - From Python instead of Rust: [Installing the Python package](../guides/python-install.md).
2. **You want to stream from a camera.**
   - Live capture needs Linux. The only camera backend is the GenX320 behind a
     V4L2 receiver (Linux's video capture interface), with its frames in
     DMA-BUF buffers (memory the receiver writes into directly).
   - Install: [Raspberry Pi 5](install-pi5.md). That is the only board with
     recorded live runs.
   - [Jetson](install-jetson.md) covers building and serving on NVIDIA Jetson
     Orin Nano Super (verified for file decoding, streaming inference and
     multi-camera serving) and lists what direct V4L2 camera capture requires.
   - Then: [Your first file](first-file.md), then
     [Your first live capture](first-live.md). The live program runs without a
     camera too, over the SDK's fake device.
3. **You want the decoding and filtering kernels on a microcontroller, an
   FPGA host or WebAssembly.**
   - Seven crates build without the standard library and without an allocator
     (`no_std`): `unievent-clock`, `unievent-core`, `unievent-stream`,
     `unievent-evidence`, `unievent-evt`, `unievent-contract` and
     `unievent-filter-k`, with default features off.
   - The acceptance gate builds them for `thumbv7em-none-eabihf` (a Cortex-M4F
     or M7 microcontroller) and `wasm32-unknown-unknown`.
   - Go to [Embedded and FPGA](../platforms/embedded-fpga.md) and
     [Feature flags and platform gates](../reference/features.md).

## What each path needs

| Need | Files | Live camera | Embedded kernels |
|---|:---:|:---:|:---:|
| Linux | only Linux was tested | yes | no |
| Rust toolchain, 1.91 or newer | yes | yes | yes |
| A C compiler | yes | yes | no |
| A V4L2 GenX320 driver | no | yes | no |
| A DMA-BUF heap under `/dev/dma_heap` | no | yes | no |
| Read and write access to the video device | no | yes | no |
| The sensor's I2C bus | no | only to change sensor settings | no |
| The receiver's discard counters | no | optional, Raspberry Pi 5 only | no |

Notes on the table:

- **Rust 1.91.** The SDK crates declare `rust-version = "1.91.0"`. The gate
  checks the declaration against every locked dependency. See
  [Status](../index.md#status).
- **C compiler.** Two dependencies compile C code when they build: `zstd-sys`
  (behind `unievent-aedat`, `unievent-codec` and `unievent-record`) and
  `unievent-lz4` (behind `unievent-aedat`'s default `native-lz4` feature).
  Without a C compiler, the CLI and the Python package do not build.
- **Linux for live capture.** The file readers and Python bindings build on
  Linux, macOS and Windows; live V4L2 capture and the `cargo xtask ci`
  acceptance gate require Linux. This book's command transcripts were run on Linux.
- **I2C.** Plain capture requests no sensor setting, so it runs without the
  I2C bus. See [Your first live capture](first-live.md).

## The pages in this part

| Page | What you finish with |
|---|---|
| [Installing on x86 Linux](install-x86.md) | The `event-vision-sdk` command built and installed; a sample file read |
| [Raspberry Pi 5](install-pi5.md) | The SDK built on the board; a check of the device nodes live capture opens |
| [Jetson](install-jetson.md) | Build and file-mode verification on Jetson Orin, plus live V4L2 requirements |
| [Your first file](first-file.md) | A RAW file read in bounded memory, with its loss accounting explained |
| [Your first live capture](first-live.md) | A capture through the session: a required lane, bounded receives, an orderly stop, the final health and the loss ledger |
