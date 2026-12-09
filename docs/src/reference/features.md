# Feature flags and platform gates

The workspace uses Cargo features for `no_std` support, for `core::error::Error`
implementations (available without `std` at the declared Rust version) and for
two test hooks. Differences between operating systems are not features: they
are `cfg(target_os)` gates in the code.

## Workspace defaults

- **Edition:** 2021
- **Declared Rust version:** `rust-version = "1.91.0"`.
  The book's examples were run with Rust 1.98.1
- **Resolver:** 2
- **Version:** 1.0.0

## Per-crate features

### unievent-core

No feature flags. The crate is always `no_std` and allocation-free. Its
only dependency is `unievent-clock`.

### unievent-evt

| Feature | Crate default | Effect |
|---|---|---|
| `alloc` | yes | Enables the EVT encoders (they need `Vec` for output buffers) and turns on `alloc` in `unievent-evidence` and `unievent-stream` |
| `std` | no | Implies `alloc`. `core::error::Error` impls are available without this feature at Rust 1.91+ |

The crate itself defaults to `alloc`. The workspace dependency
(`[workspace.dependencies]` in the root `Cargo.toml`) sets
`default-features = false`, so a member that writes `workspace = true`
gets the `no_std` decoders only, unless it asks for more. `unievent-raw`
asks for `std`. `unievent-capture`, `unievent-cli`, `unievent-py`,
`unievent-session`, `unievent-backend-synthetic`, `unievent-backend-replay`,
`unievent-backend-genx320` and `unievent-conformance` ask for `alloc`. A
crate outside the workspace that depends on `unievent-evt` directly gets
`alloc` unless it turns defaults off.

### unievent-filter-k

`no_std`, `forbid(unsafe_code)`, no allocation. No feature flags; the
crate is always allocation-free. The caller provides all buffers.

### unievent-clock

`no_std`, no allocation. Provides clock-epoch management and host-mapping
without any feature flags.

### unievent-stream

| Feature | Default | Effect |
|---|---|---|
| `alloc` | yes | Owned `EventBatch`, `Mark`, `Placed` and `SoaSink` |
| `std` | no | Implies `alloc`. `core::error::Error` impls are available without this feature at Rust 1.91+ |

Without `alloc`, the borrowed `EventSlice` and the `BatchError` type are
available. The owned types are not.

### unievent-evidence

| Feature | Default | Effect |
|---|---|---|
| `alloc` | yes | Enables the loss ledger (`LossLedger` and its incident types) |
| `std` | no | Implies `alloc`. `core::error::Error` impls are available without this feature at Rust 1.91+ |

Without `alloc`, the loss taxonomy (`Stage`, `Cause`) and the decoder
counters (`DecodeCounters`) are available. The ledger is not.

### unievent-raw

Depends on `unievent-core`, `unievent-stream`, `unievent-evidence`,
`unievent-evt` and `unievent-contract`. Requires `std` (file I/O).

### unievent-aedat

Depends on `unievent-core`, `unievent-stream` and `unievent-evidence`, and
on `lz4_flex` and `zstd` for decompression. Requires `std`.

| Feature | Default | Effect |
|---|---|---|
| `native-lz4` | yes | Decodes LZ4 blocks with LZ4 1.10's C decoder through `unievent-lz4`. Without it, a Rust decoder decodes and refuses the same blocks |

The default build needs a C compiler for the target: `unievent-lz4` compiles
`lz4.c` with the `cc` crate, and `zstd` builds `zstd-sys` from C source.

### unievent-lz4

LZ4 block decoding through its own copy of LZ4 1.10's `lz4.c` (BSD
2-Clause), compiled from source by its build script. It also counts matches
with offset 0. No features. Requires `std` and a C compiler for the target.

### unievent-hdf5

Depends on `unievent-core`, `unievent-stream` and `unievent-evidence`. It has
no compression-library dependency: the ECF decoder is part of the crate. It
has no `libhdf5` dependency either; the crate reads the HDF5 structure
directly. Requires `std`.

### unievent-repr

Depends on `unievent-core`, `unievent-stream` and `unievent-evidence`.
Requires `std`: it builds its output tensors in heap memory.

### unievent-codec

XDC1 payload coding. Depends on `zstd` to compress XDC1's byte columns, and
on `zstd-sys` so that the decoder's memory use is counted against a budget.

### unievent-record

The archive writer and recovery reader (MCAP profile `event-vision-sdk` v1). The
MCAP framing is part of the crate. Depends on `unievent-core`,
`unievent-contract`, `unievent-codec` and `unievent-session`, and on `zstd`
(payloads that XDC1 does not code), `crc32fast`, `serde`, `serde_json` and
`tempfile`.

### unievent-contract

The session contract: portable records, `BackendContract` and wire format
version 1. `no_std`, no allocation, no feature flags. Its only direct
dependency is `unievent-core`.

### unievent-session

| Feature | Default | Effect |
|---|---|---|
| `seam` | no | Enables a test hook (`seam::set`) for the conformance tests. It is not a transport |

### unievent-backend-genx320

| Feature | Default | Effect |
|---|---|---|
| `seam` | no | Enables a test hook (`seam::set`) for the conformance tests. It is not a transport |

**Platform:** the crate's `v4l2` module (the V4L2 DMA-BUF capture path and
the sensor's I2C registers) and its `libc` dependency exist only on Linux. The
portable device layer (`device`, `tx`) and the fake device (`fake`) have no
operating-system gate. Capturing from a camera needs Linux.

### unievent-py

Python bindings, built as a native extension module with `maturin`. Declares
17 workspace crates as dependencies: `unievent-core`, `unievent-stream`,
`unievent-evidence`, `unievent-evt`, `unievent-contract`, `unievent-raw`,
`unievent-aedat`, `unievent-hdf5`, `unievent-repr`, `unievent-filter-k`,
`unievent-codec`, `unievent-record`, `unievent-capture`, `unievent-backend`,
`unievent-backend-genx320`, `unievent-session` and `unievent-profile`. That is
not every crate in the workspace; `unievent-clock` comes in through
`unievent-core`. It does not link `unievent-backend-synthetic`,
`unievent-backend-replay`, the CLI, the conformance suite or `xtask`. Runtime
dependency: NumPy (`numpy>=1.23`).

### unievent-cli

The command-line tool (the `event-vision-sdk` binary). Depends on the three
file-reader crates (`unievent-raw`, `unievent-aedat`, `unievent-hdf5`),
`unievent-capture`, `unievent-session`, `unievent-record`,
`unievent-profile`, `unievent-backend` and `unievent-backend-genx320`,
on the shared vocabulary crates (`unievent-core`, `unievent-stream`,
`unievent-evidence`, `unievent-evt`, `unievent-contract`), and on
`toml` and `libc` (Linux only).

## Operating-system gates

Differences between operating systems are `cfg(target_os = "linux")` gates in
the source. These parts need Linux:

| Part | What is Linux-only |
|---|---|
| `unievent-backend-genx320` | The `v4l2` module and the `libc` dependency, and its test `tests/live.rs` |
| `unievent-cli` | Live capture and live latency: `event-vision-sdk capture`, `event-vision-sdk bench --secs`, `event-vision-sdk latency calibrate` and `event-vision-sdk latency run`. On other systems these commands return an error |
| `unievent-py` | `Camera` construction in `event_vision_sdk.live`. The `live` module is registered on every platform; `Camera(...)` raises `NotImplementedError` on non-Linux |
| `unievent-conformance` | Some of its tests and its `libc` dev-dependency |
| `xtask` | `cargo xtask ci`, the acceptance gate, runs on Linux hosts only |

`unievent-stream`'s `huge.rs` kernel inspection and huge-page advice are gated
on `#[cfg(all(feature = "std", target_os = "linux"))]`. No other crate outside
this list has a Linux gate. The examples in this book were built and run on
Linux.

## Dependency trees

Direct workspace dependencies for the two entry-point crates, from
`cargo tree --depth 1`:

**unievent-cli:**

```text
unievent-cli v1.0.0
├── libc v0.2.190
├── toml v1.1.8+spec-1.1.0
├── unievent-aedat v1.0.0
├── unievent-backend v1.0.0
├── unievent-backend-genx320 v1.0.0
├── unievent-capture v1.0.0
├── unievent-contract v1.0.0
├── unievent-core v1.0.0
├── unievent-evidence v1.0.0
├── unievent-evt v1.0.0
├── unievent-hdf5 v1.0.0
├── unievent-profile v1.0.0
├── unievent-raw v1.0.0
├── unievent-record v1.0.0
├── unievent-session v1.0.0
└── unievent-stream v1.0.0
```

**unievent-py:**

```text
unievent-py v1.0.0
├── numpy v0.30.0
├── pyo3 v0.30.1
├── serde v1.0.229
├── serde_json v1.0.151
├── unievent-aedat v1.0.0
├── unievent-backend v1.0.0
├── unievent-backend-genx320 v1.0.0
├── unievent-capture v1.0.0
├── unievent-codec v1.0.0
├── unievent-contract v1.0.0
├── unievent-core v1.0.0
├── unievent-evidence v1.0.0
├── unievent-evt v1.0.0
├── unievent-filter-k v1.0.0
├── unievent-hdf5 v1.0.0
├── unievent-profile v1.0.0
├── unievent-raw v1.0.0
├── unievent-record v1.0.0
├── unievent-repr v1.0.0
├── unievent-session v1.0.0
└── unievent-stream v1.0.0
```

### With and without default features

Turning default features off removes no crate from a tree; it changes the
features turned on in the crates below. `unievent-evt` shows it, from
`cargo tree --offline -p unievent-evt --depth 1 -f "{p} [{f}]"`
(path suffixes removed):

```text
unievent-evt v1.0.0 [alloc,default]
├── unievent-clock v1.0.0 []
├── unievent-core v1.0.0 []
├── unievent-evidence v1.0.0 [alloc]
└── unievent-stream v1.0.0 [alloc]
```

With `--no-default-features`:

```text
unievent-evt v1.0.0 []
├── unievent-clock v1.0.0 []
├── unievent-core v1.0.0 []
├── unievent-evidence v1.0.0 []
└── unievent-stream v1.0.0 []
```

### Test-only dependencies

Dev-dependencies appear only in test and bench builds. The workspace edges are
listed in the [crate map](../architecture/crate-map.md#dev-dependencies).
`unievent-conformance` also pulls external crates for its tests, from
`cargo tree --offline -p unievent-conformance -e dev --depth 1`:

```text
unievent-conformance v1.0.0
[dev-dependencies]
├── criterion v0.5.1
├── libc v0.2.190
├── twox-hash v2.1.5
├── unievent-backend v1.0.0
├── unievent-backend-genx320 v1.0.0
├── unievent-backend-replay v1.0.0
├── unievent-backend-synthetic v1.0.0
├── unievent-capture v1.0.0
├── unievent-clock v1.0.0
├── unievent-profile v1.0.0
├── unievent-session v1.0.0
└── zstd v0.13.3
```
