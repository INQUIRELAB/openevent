# Crate map

The workspace holds 42 members (40 crates, Studio and the `xtask` helper) in six
groups. Each group serves a distinct role in the pipeline from raw sensor
data to user-facing output.

## Groups

### Portable vocabulary and kernels

Foundation crates that define types, traits and algorithms. Most are
`no_std`-compatible.

| Crate | Role |
|---|---|
| `unievent-clock` | Clock epochs, host-time mapping, `no_std` |
| `unievent-core` | `EventCD`, `Geometry`, `Sink` trait, `Timestamp`, `Count`, stream and boot IDs |
| `unievent-stream` | `EventBatch`, `EventSlice`, `SoaSink`: SoA event storage |
| `unievent-evidence` | `LossLedger`, `Stage`, `Cause`, `DecodeCounters` (re-exports `Count`) |
| `unievent-contract` | Packet wire format, source declarations (`BackendContract`) and admission rules |
| `unievent-evt` | EVT2/2.1/3 push decoders and encoders, `Decoder` trait |
| `unievent-filter-k` | Allocation-free ROI + mask + BAF filtering |

### File readers and transformations

Read event files and transform events into dense representations.

| Crate | Role |
|---|---|
| `unievent-raw` | RAW and DAT readers/writers |
| `unievent-aedat` | AEDAT 4 reader (LZ4/Zstd) |
| `unievent-lz4` | LZ4 block decoding through LZ4 1.10's C decoder, compiled from source; used by `unievent-aedat` |
| `unievent-hdf5` | HDF5/ECF reader (no libhdf5) |
| `unievent-repr` | Event count, time surface, voxel grid |
| `unievent-datasets` | Readers for dataset files: legacy AEDAT, ATIS, NumPy, HDF5 and ROS bags |
| `unievent-open` | One opener for every event file and source: content detection, the format and source registries |
| `unievent-parallel` | Finite-task worker pools used by the event-file decoders |
| `unievent-ros2` | ROS 2 bag and live topic reader/writer |
| `unievent-gpu` | CUDA/GPU detector-tensor and streaming representation kernels |
| `unievent-rvt-cpu` | CPU RVT stacked-histogram representation and detection helpers |
| `unievent-corners` | Fast event corner detection |
| `unievent-sim-gpu` | GPU event-camera simulator |

### Acquisition and orchestration

Live camera capture and session management.

| Crate | Role |
|---|---|
| `unievent-backend` | `Backend` trait for packet sources, and the harness that tests a source |
| `unievent-backend-synthetic` | Synthetic event generator |
| `unievent-backend-replay` | File replay as a live source |
| `unievent-backend-genx320` | Backend for the GenX320 sensor. The V4L2 capture path builds on Linux only; a fake device runs elsewhere |
| `unievent-backend-imx636` | Backend for the Prophesee IMX636 USB3 sensor |
| `unievent-usb-host` | USB host transport layer for event-camera backends |
| `unievent-backend-net` | Network event sources (UDP and TCP in the sequenced framing, AEStream) and their sender |
| `unievent-backend-video` | Events simulated from a video file or an image sequence (ESIM and v2e pixel models) |
| `unievent-capture` | Frame capture with loss accounting: frame sources, CSI-2 receiver counters, file replay, fault injection |
| `unievent-session` | Session runtime: capture thread, packet admission, bounded storage, recorder branch |

### Configuration and storage

Archive recording and codec.

| Crate | Role |
|---|---|
| `unievent-profile` | Configuration profiles |
| `unievent-codec` | XDC1 payload coding |
| `unievent-record` | MCAP archive recorder and recovery |
| `unievent-store` | OESTORE6 lossless compressed event archive |

### User interfaces

| Crate | Role |
|---|---|
| `unievent-cli` | Command-line tool |
| `unievent-py` | Python bindings, built as a native extension module |
| `unievent-c` | C interface: one header, `event_vision_sdk.h`, with opaque handles over open, stream, read, write, convert and the loss ledger |
| `unievent-show` | Studio's polarity picture of an event stream through Studio's colour tables; `openevent.show` and `openevent.to_frames` draw with it |
| `event-vision-sdk-studio` (`apps/studio`) | Browser viewer for live capture and RAW playback |

### Development tooling

| Crate | Role |
|---|---|
| `unievent-conformance` | Conformance test suite |
| `unievent-perf` | Speed step of the gate: native decode paths timed against a frozen reference loop |
| `xtask` | Build and development tasks |

## Dependency diagram

The diagram shows the direct normal dependencies each `Cargo.toml` declares,
read from the manifests at the head this book describes. It leaves out
dev-dependencies, `unievent-conformance` (the test suite, which depends on
most crates), `xtask` and Studio. Studio combines the SDK readers, capture
session, filters, representations and recorder behind its HTTP server.

```mermaid
graph TD
    clock[unievent-clock]
    core[unievent-core]
    stream[unievent-stream]
    evidence[unievent-evidence]
    contract[unievent-contract]
    evt[unievent-evt]
    filterk[unievent-filter-k]
    raw[unievent-raw]
    aedat[unievent-aedat]
    lz4[unievent-lz4]
    hdf5[unievent-hdf5]
    repr[unievent-repr]
    backend[unievent-backend]
    synthetic[unievent-backend-synthetic]
    replay[unievent-backend-replay]
    genx320[unievent-backend-genx320]
    capture[unievent-capture]
    session[unievent-session]
    profile[unievent-profile]
    codec[unievent-codec]
    record[unievent-record]
    cli[unievent-cli]
    py[unievent-py]

    core --> clock
    stream --> core
    evidence --> core
    contract --> core
    evt --> clock
    evt --> core
    evt --> evidence
    evt --> stream
    filterk --> core
    raw --> contract
    raw --> core
    raw --> evidence
    raw --> evt
    raw --> stream
    aedat --> core
    aedat --> evidence
    aedat --> stream
    aedat --> lz4
    hdf5 --> core
    hdf5 --> evidence
    hdf5 --> stream
    repr --> core
    repr --> evidence
    repr --> stream
    backend --> contract
    backend --> core
    synthetic --> backend
    synthetic --> contract
    synthetic --> core
    synthetic --> evt
    synthetic --> stream
    replay --> backend
    replay --> contract
    replay --> core
    replay --> evt
    replay --> raw
    replay --> record
    genx320 --> backend
    genx320 --> capture
    genx320 --> contract
    genx320 --> core
    genx320 --> evidence
    genx320 --> evt
    capture --> contract
    capture --> core
    capture --> evidence
    capture --> evt
    capture --> stream
    session --> backend
    session --> contract
    session --> core
    session --> evidence
    session --> evt
    session --> stream
    profile --> filterk
    record --> codec
    record --> contract
    record --> core
    record --> session
    cli --> aedat
    cli --> backend
    cli --> genx320
    cli --> capture
    cli --> contract
    cli --> core
    cli --> evidence
    cli --> evt
    cli --> hdf5
    cli --> profile
    cli --> raw
    cli --> record
    cli --> session
    cli --> stream
    py --> aedat
    py --> backend
    py --> genx320
    py --> capture
    py --> codec
    py --> contract
    py --> core
    py --> evidence
    py --> evt
    py --> filterk
    py --> hdf5
    py --> profile
    py --> raw
    py --> record
    py --> repr
    py --> session
    py --> stream
```

The diagram reads top-to-bottom: an arrow from A to B means A depends on B.

### Dev-dependencies

The diagram above omits dev-dependencies. These edges appear only in test
and bench builds, never in a release binary.

| From | To | Notes |
|---|---|---|
| `unievent-capture` | `unievent-raw` | |
| `unievent-backend-genx320` | `unievent-raw` | |
| `unievent-backend-genx320` | `unievent-session` | |
| `unievent-backend-replay` | `unievent-stream` | |
| `unievent-backend-replay` | `unievent-session` | |
| `unievent-record` | `unievent-backend` | |
| `unievent-conformance` | `unievent-clock` | |
| `unievent-conformance` | `unievent-capture` | |
| `unievent-conformance` | `unievent-profile` | |
| `unievent-conformance` | `unievent-backend` | |
| `unievent-conformance` | `unievent-backend-synthetic` | |
| `unievent-conformance` | `unievent-backend-replay` | |
| `unievent-conformance` | `unievent-backend-genx320` | with `seam` feature |
| `unievent-conformance` | `unievent-session` | with `seam` feature |

`unievent-conformance` also has external test dependencies (`criterion`, `libc`,
`twox-hash`, `zstd`); see
[Feature flags](../reference/features.md#test-only-dependencies).
