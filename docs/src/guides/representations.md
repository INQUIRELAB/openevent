# Building representations

Event cameras produce asynchronous sparse events. For algorithms that
expect dense tensors (CNNs, visualization, classical CV), the
`unievent-repr` crate converts event streams into three standard
representations.

## Representations

| Type | Split polarity | Signed or Merged polarity | What it computes |
|---|---|---|---|
| **Event count** | `[2, H, W]` | `[H, W]` | Accumulated event counts per pixel |
| **Time surface** | `[2, H, W]` | Merged: `[1, H, W]` (Signed is rejected) | Decayed timestamp of most recent event per pixel |
| **Voxel grid** | `[2, B, H, W]` | `[B, H, W]` | Temporal histogram of events in *B* bins |

Split polarity gives two channels: channel 0 for OFF events and channel 1 for
ON events. Event counts and voxel grids drop the channel dimension for Signed
and Merged polarity. A merged time surface keeps one channel, `[1, H, W]`.
`H` and `W` come from the sensor geometry.

Polarity bytes are not validated. Split polarity uses the low bit of the byte.
Signed polarity treats every nonzero byte as positive.

## Quick start

```rust,ignore
use unievent_repr::{represent, Repr, EventCountCfg};

let repr = Repr::EventCount(EventCountCfg::default());
let (tensor, report) = represent(&batch.as_slice(), &repr).unwrap();
println!("shape: {:?}", tensor.shape);
println!("used: {}, out_of_geometry: {}", report.used, report.out_of_geometry);
```

The geometry comes from the `EventSlice` (via `batch.as_slice()`), not as
a separate argument.

## Tensor

`Tensor` holds a shape and a flat `Vec<f32>` in C (row-major) order:

```rust,ignore
pub struct Tensor {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}
```

To reuse the allocation across frames, use `represent_into`. It overwrites
the tensor and returns the `ReprReport`:

```rust,ignore
use unievent_repr::{represent_into, Tensor};

let mut tensor = Tensor::default();
let report = represent_into(&batch.as_slice(), &repr, &mut tensor).unwrap();
```

## ReprReport

Every successful `represent` call returns a `ReprReport`. Its three counts are
disjoint and sum to the number of input events:

- `used`: events that contributed to the tensor.
- `out_of_geometry`: events with coordinates outside `[0, W) x [0, H)`.
- `outside_window`: in-geometry events excluded by the configured time
  window or, for a time surface, by a `TimeRef::At(t)` cutoff (events after
  `t`).

`ReprError` implements `Display` and `core::error::Error`, so it can be
printed with `{}` and propagated with `?`.

### Recording rejections in a ledger

Call `report.record(&mut ledger)` to add the rejected events to a
`LossLedger`:

```rust,ignore
use unievent_evidence::LossLedger;

let mut ledger = LossLedger::new();
report.record(&mut ledger);
println!("lost: {:?}", ledger.events_lost());
```

`record` writes one record per nonzero cause at the `Represent` stage:
`OutOfGeometry` and `OutsideTimeWindow`. Each carries an exact event count.
Used events produce no record.

Two things follow from how the ledger counts:

- The ledger holds nothing that proves the two categories share no events, so
  `events_lost()` is a bound, not necessarily the sum of the two counts. With 1
  out-of-geometry event and 2 outside-window events it returns a count between
  2 (the larger of the two) and 3 (their sum), not exactly 3.
- `record` does not clear or deduplicate. Calling it twice with the same report
  adds the same counts again. Record each report once.

## Event count

```rust,ignore
EventCountCfg {
    polarity: Polarity::Split,  // Split, Signed or Merged
    window: TimeWindow::All,    // All or Range { t0, t1 }
}
```

`EventCountCfg::default()` is split polarity over all timestamps.
`TimeWindow::Range { t0, t1 }` keeps events with `t0 <= t < t1`. A range with
`t1 <= t0` is rejected with `ReprError::BadParam`.

- **Split** → shape `[2, H, W]`: channel 0 for OFF (negative), channel 1 for ON (positive).
- **Signed** → shape `[H, W]`: +1 for positive, -1 for negative, accumulated.
- **Merged** → shape `[H, W]`: all events counted regardless of polarity.

## Time surface

```rust,ignore
TimeSurfaceCfg {
    tau_us: 30_000.0,              // decay constant (microseconds, f64)
    t_ref: TimeRef::LastEvent,     // or TimeRef::At(timestamp)
    decay: Decay::Exponential,     // or Decay::Linear
    polarity: Polarity::Split,     // Split or Merged (Signed rejected)
    window: TimeWindow::All,
}
```

Each pixel tracks the timestamp of its most recent event, with `i64::MIN`
as the unseen sentinel (a pixel with no event produces 0.0). The output value
is `exp(-(t_ref - t_pixel) / tau_us)` (exponential) or
`max(0, 1 - (t_ref - t_pixel) / tau_us)` (linear).

- `TimeRef::LastEvent` uses the latest timestamp among the events that pass
  the geometry and window checks as reference.
- `TimeRef::At(t)` uses a fixed reference time. Events after `t` are
  excluded and counted in `outside_window`.

`tau_us` must be finite and greater than 0, or `represent` returns
`ReprError::BadParam`. `TimeSurfaceCfg::default()` is a 30,000 us exponential
decay with split polarity, the latest event as reference and all timestamps.

## Voxel grid

```rust,ignore
VoxelCfg {
    bins: 5,                        // temporal bins
    interp: Interp::Bilinear,      // or Interp::Nearest
    normalize: Normalize::None,     // None, MeanStdNonZero, MaxAbs
    polarity: Polarity::Split,
    window: TimeWindow::All,
}
```

`VoxelCfg::default()` is 5 bilinear bins with signed polarity, no
normalization and all timestamps. `bins` is 1 to 65,535; 0 is rejected.

The time span is divided into `bins` equal intervals. With
`TimeWindow::All` the span runs from the earliest to the latest in-geometry
event; with `TimeWindow::Range { t0, t1 }` it is that range. Each event adds
to the bin(s) at its temporal position: +1, or -1 for an OFF event under
Signed polarity.

- **Nearest**: clamped integer binning. The event goes to bin
  `clamp((t - t0) * bins / max(t1 - t0, 1), 0, bins - 1)`, computed with
  integer division, so an event at the maximum timestamp lands in the last
  bin. This is not rounding to the closest bin center.
- **Bilinear**: the event is split between two adjacent bins proportionally,
  at the position `(bins - 1) * (t - t0) / (t1 - t0)`. Its scale uses
  `bins - 1`, where Nearest scales by `bins`.

Normalization:

| Mode | Effect |
|---|---|
| `None` | Raw counts |
| `MeanStdNonZero` | Subtract mean, divide by std (non-zero voxels only; unchanged when no nonzero cells exist or their std is zero) |
| `MaxAbs` | Divide by the maximum absolute value |

Shape: Split → `[2, bins, H, W]` (OFF before ON), Signed or Merged →
`[bins, H, W]`.

## Sparse voxels

`represent_voxel_sparse` builds a sparse voxel tensor directly from event
columns, without building the dense grid first. It returns a `SparseTensor`
(flat indices, flat values and a shape) and a `ReprReport`. For the same
input and configuration, densifying the sparse result matches `represent_into`
with `Repr::Voxel` cell for cell.

`SparseTensor::to_dense_into` expands a sparse tensor into a dense `Tensor`,
reusing the output allocation when its capacity is sufficient.

For downstream conversion, `voxel_to_sparse_v0()` converts a dense split
voxel grid to coordinate and feature arrays. Each coordinate is `[bin, y, x]`
and each feature is `[off, on]`. A cell is emitted when either channel is
nonzero.

### Example: dense and sparse agreement, buffer reuse

Source: `docs/examples/src/repr_sparse_1.rs`

```rust,ignore
{{#include ../../examples/src/repr_sparse_1.rs}}
```

```bash
cargo run --manifest-path docs/examples/Cargo.toml --release --bin repr_sparse_1
```

```text
dense shape: [2, 3, 4, 4], used: 5
sparse shape: [2, 3, 4, 4], nnz: 5, used: 5
dense == sparse.to_dense: true
capacity reused: true
sparse to_dense_into reused: true
```

The dense and sparse paths agree on every cell. Both `represent_into` and
`to_dense_into` reuse the existing allocation when the shape has not grown.

## Full example

Source: `docs/examples/src/build_repr.rs`

```rust,ignore
{{#include ../../examples/src/build_repr.rs}}
```

Run it from the repository root. It needs no recording; it builds the three
representations from five events that the program creates:

```bash
cargo run --manifest-path docs/examples/Cargo.toml --release --bin build_repr
```

**Output** (synthetic events):

```text
event_count shape: [2, 4, 4], used: 5
time_surface shape: [1, 4, 4], used: 5
voxel shape: [2, 3, 4, 4], used: 5
```
