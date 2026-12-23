# Platform support

| Platform | Target | Built | Ran | Status |
|---|---|---|---|---|
| Linux x86_64 (glibc 2.28 baseline) | `x86_64-unknown-linux-gnu` | SDK libraries, CLI, `manylinux_2_28` wheel | CLI, Python wheel, GPU tensor kernels and model zoo on Ubuntu Linux; 18 format variants | verified |
| Jetson Orin Nano Super (aarch64 Linux) | `aarch64-unknown-linux-gnu` | SDK libraries, CLI, Python wheel from source | File decoding, 25 W continuous S5 inference, 20-capture Gen1 replay and live 65 s Sony IMX636 streaming | verified (V4L2 GenX320 live capture unverified) |
| Raspberry Pi 5 (aarch64, glibc 2.28) | `aarch64-unknown-linux-gnu` | SDK libraries, CLI, `manylinux_2_28` wheel | CLI, wheel and live GenX320 V4L2 capture | verified |
| Windows x86_64 | `x86_64-pc-windows-gnu` / `msvc` | SDK libraries, CLI, abi3 wheel | Python wheel on Windows (EVT3, DAT, AEDAT4, HDF5); file counts and digests match Linux | verified (file mode) |
| macOS ARM (13.0+) | `aarch64-apple-darwin` | SDK libraries, CLI, abi3 wheel (cross-compiled) | Source build / wheel cross-check | built; runtime unverified |
| macOS Intel (13.0+) | `x86_64-apple-darwin` | SDK libraries, CLI, abi3 wheel (cross-compiled) | Source build / wheel cross-check | built; runtime unverified |
| ARM MCU | `thumbv7em-none-eabihf` | Seven portable `no_std` crates, without default features | Cross-compile check | built; runtime unverified |
| RISC-V MCU | `riscv32imac-unknown-none-elf` | Same seven portable crates, without default features | Cross-compile check | built; runtime unverified |
| WebAssembly | `wasm32-unknown-unknown` | Same seven portable crates, without default features | Cross-compile check | built; runtime unverified |

## What each part needs

| Part | Crates | Operating system | C compiler |
|---|---|---|---|
| Portable kernels | `unievent-clock`, `unievent-core`, `unievent-stream`, `unievent-evidence`, `unievent-evt`, `unievent-contract`, `unievent-filter-k` | any; `no_std` | no |
| RAW, DAT and HDF5 readers, representations | `unievent-raw`, `unievent-hdf5`, `unievent-repr` | any with `std` | no |
| AEDAT 4 reader | `unievent-aedat` | any with `std` | yes: `zstd` always; LZ4 through `unievent-lz4` by default |
| Archive | `unievent-codec`, `unievent-record` | any with `std` | yes: `zstd` |
| Session, backend interface, synthetic source | `unievent-session`, `unievent-backend`, `unievent-backend-synthetic` | any with `std` | no |
| Replay source | `unievent-backend-replay` | any with `std` | yes: it depends on `unievent-record` |
| GenX320 backend | `unievent-backend-genx320`, `unievent-capture` | the device layer and the fake device on any OS; the V4L2 module on Linux only | no |
| CLI, Python package | `unievent-cli`, `unievent-py` | live commands and `event_vision_sdk.live` on Linux only | yes |
| Acceptance gate | `xtask` | Linux only | yes |

Two notes on the C compiler:

- The AEDAT 4 reader's default feature `native-lz4` compiles LZ4's C decoder
  from source. Without it (`--no-default-features`) a Rust decoder takes its
  place. `zstd` still needs a C compiler either way.
- A cross build needs a C compiler for the target, not only the Rust target.
  The measured cross builds above include the C dependencies.

Rust versions:

- The workspace declares `rust-version = "1.91.0"`.
- This book's examples were built with Rust 1.98.1.

## Live sources

A live source is a backend that the session polls. Only one talks to hardware.

| Source | Crate | Platform | What it is |
|---|---|---|---|
| GenX320 | `unievent-backend-genx320` (`v4l2` module) | Linux | The sensor behind a V4L2 receiver, with its I2C registers |
| Fake device | `unievent-backend-genx320` (`fake` module) | any | Recorded frames over an emulated register file, with planted faults |
| Synthetic | `unievent-backend-synthetic` | any | Seeded generated events and faults |
| Replay | `unievent-backend-replay` | any | A recorded EVT 2.0, 2.1 or 3.0 stream, published as a live source |

In Python, `event_vision_sdk.live.Camera` and `event_vision_sdk.live.replay` both live in the
`event_vision_sdk.live` submodule. The `live` module is registered on every platform;
`Camera(...)` raises `NotImplementedError` on non-Linux. `replay` is
available on every platform.

## Check a build yourself

Source: `docs/examples/src/support_1.rs`

```rust
{{#include ../../examples/src/support_1.rs}}
```

```bash
cargo run --manifest-path docs/examples/Cargo.toml --release --bin support_1 -- crates/unievent-backend-genx320/fixtures/hand_wave2_slice.raw
```

**Output** on Linux x86_64 (2026-10-21):

```text
target:     linux x86_64, 64-bit pointers, little-endian
EventCD:    16 bytes, alignment 8
live V4L2:  compiled in (unievent_backend_genx320::v4l2)
file read:  Evt21, 11269 events, lost Count { unit: Events, lo: 0, hi: None }
```

The last line is the same read as in [Reading RAW files](../guides/read-raw.md):
5 events came before the first TIME_HIGH word and are a note, not a loss, and the end of the file stays
uncertain.

The cross-target checks below can be run on a Linux x86-64 workstation:

```bash
T0="-p unievent-clock -p unievent-core -p unievent-stream -p unievent-evidence -p unievent-evt -p unievent-contract -p unievent-filter-k"
cargo build --no-default-features --target thumbv7em-none-eabihf $T0   # exit 0
cargo build --no-default-features --target wasm32-unknown-unknown $T0  # exit 0
cargo check --target aarch64-unknown-linux-gnu -p unievent-raw -p unievent-hdf5 \
  -p unievent-backend-genx320 -p unievent-session -p unievent-backend-synthetic   # exit 0
cargo check --target aarch64-unknown-linux-gnu -p unievent-cli          # exit 101: no aarch64-linux-gnu-gcc
cargo check --target x86_64-pc-windows-gnu -p unievent-cli              # exit 0
```

Each `--target` needs its standard library installed first, for example
`rustup target add thumbv7em-none-eabihf`.
