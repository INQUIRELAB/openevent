//! Event count images, time surfaces, and voxel grids from borrowed event columns.
//!
//! [`Repr`] pairs each representation with its typed configuration. [`represent`]
//! returns an owned C-order [`Tensor`] and a [`ReprReport`] that accounts for every
//! input event. [`represent_into`] overwrites a caller-owned tensor and retains its
//! vector capacities. Time surfaces also create a temporary latest-timestamp vector
//! on every call, even when the output buffers have enough capacity.
//!
//! Coordinates are zero-based pixels. Timestamps, time windows, reference times,
//! and decay constants use microseconds. Input timestamps need not be sorted.
//! Coordinates outside the supplied geometry are reported before time filtering;
//! those events are counted only as [`ReprReport::out_of_geometry`]. Polarity bytes
//! are not validated; see [`Polarity`] for their interpretation.
//!
//! [`represent_voxel_sparse`] produces an owned [`SparseTensor`] using the same
//! voxel contributions and accumulation order as the dense path. Its dense values
//! and report match [`represent`] for the same configuration. [`ReprReport::record`]
//! records rejected-event counts in a [`LossLedger`].
//!
//! # Example
//!
//! ```
//! use unievent_core::Geometry;
//! use unievent_repr::{represent, EventCountCfg, Repr};
//! use unievent_stream::EventBatch;
//!
//! let mut events = EventBatch::new(Geometry::new(2, 1));
//! events.push(0, 0, 1, 10); // ON at 10 microseconds.
//! events.push(1, 0, 0, 20); // OFF at 20 microseconds.
//! let request = Repr::EventCount(EventCountCfg::default());
//! let (image, report) = represent(&events.as_slice(), &request).unwrap();
//! assert_eq!(image.shape, [2, 1, 2]); // [OFF/ON, height, width].
//! assert_eq!(image.data, [0.0, 1.0, 1.0, 0.0]);
//! assert_eq!(report.used, 2);
//! ```

#![deny(missing_docs)]
#![warn(rustdoc::broken_intra_doc_links)]

use unievent_core::count::{Count, Unit};
use unievent_core::Timestamp;
use unievent_stream::EventSlice;
use unievent_evidence::{Cause, LossLedger, Stage};

mod sparse;
mod band;
#[cfg(test)]
mod band_tests;
pub use sparse::{represent_voxel_sparse, SparseTensor, MAX_THREADS};
mod fused;
#[allow(missing_docs)]
pub mod ops;
pub use fused::{ReprScratch, ReprSink};
#[allow(missing_docs)]
mod certify;
pub use certify::{enclose, Enclosure, Gap};
mod count;
#[allow(missing_docs)]
pub mod flow;
pub use flow::{NormalFlow, FLOW_INVALID, FLOW_Q};
pub use count::CountImageSink;

/// How an event's polarity byte contributes to a representation.
///
/// For conventional inputs, `0` means OFF and `1` means ON. Representation builders
/// do not reject other bytes. Split channels use the byte's low bit; signed output
/// treats every nonzero byte as positive.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Polarity {
    /// Separate OFF and ON channels, in that order; each event adds `+1` to
    /// channel `p & 1`. Time surfaces retain the latest time in each channel.
    Split,
    /// One channel with `-1` for `p == 0` and `+1` otherwise.
    /// Time surfaces reject this choice with [`ReprError::BadParam`].
    Signed,
    /// One channel that ignores polarity; each count or voxel event adds `+1`.
    /// Time surfaces retain the latest event across both polarities.
    Merged,
}

/// Timestamp filter, expressed in microseconds in the input's time domain.
///
/// Builders reject a range whose upper bound is not greater than its lower bound.
/// The filter is independent of input order and runs after the geometry check.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TimeWindow {
    /// Accept every timestamp. Voxel binning uses the minimum and maximum timestamps
    /// of in-geometry events, or `(0, 0)` when there are none.
    All,
    /// Accept `t0 <= t < t1`; voxel binning also uses these bounds as its time span.
    Range {
        /// Inclusive start timestamp, in microseconds.
        t0: Timestamp,
        /// Exclusive end timestamp, in microseconds; must be greater than `t0`.
        t1: Timestamp
    },
}

/// Configuration for an image that sums accepted events at each pixel.
///
/// Split polarity produces shape `[2, H, W]`; signed and merged polarity produce
/// `[H, W]`. Counts are exact and rounded once to `f32` (accumulated in `f32` when the input
/// has at most 2^24 events, so no cell can pass 2^24, and in `f64` otherwise), without
/// normalization. Empty inputs produce zeros. The default is split polarity over all timestamps.
///
/// ```
/// use unievent_repr::{EventCountCfg, Polarity, TimeWindow};
/// let cfg = EventCountCfg::default();
/// assert_eq!(cfg.polarity, Polarity::Split);
/// assert_eq!(cfg.window, TimeWindow::All);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EventCountCfg {
    /// Channel arrangement and sign of each accepted event; defaults to split.
    pub polarity: Polarity,
    /// Timestamp filter; defaults to all timestamps.
    pub window: TimeWindow,
}

impl EventCountCfg {
    /// Return signed event counts over all timestamps, with shape `[H, W]`.
    ///
    /// This compatibility configuration adds `+1` per ON and `-1` per OFF event.
    ///
    /// ```
    /// use unievent_repr::{EventCountCfg, Polarity};
    /// assert_eq!(EventCountCfg::event_vision_sdk_v0().polarity, Polarity::Signed);
    /// ```
    pub fn event_vision_sdk_v0() -> Self {
        Self { polarity: Polarity::Signed, window: TimeWindow::All }
    }
}

impl Default for EventCountCfg {
    /// Return split event counts over all timestamps.
    fn default() -> Self {
        Self { polarity: Polarity::Split, window: TimeWindow::All }
    }
}

/// Reference timestamp used to decay a time surface.
///
/// The reference and input timestamps share the same microsecond time domain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TimeRef {
    /// Use the maximum timestamp among events that pass geometry and window checks.
    /// An empty selection produces an all-zero surface.
    LastEvent,
    /// Use the supplied query timestamp. Events strictly after it are excluded and
    /// counted in [`ReprReport::outside_window`]; an event at the query is included
    /// when it also passes the configured window.
    At(
        /// Query timestamp in microseconds.
        Timestamp
    ),
}

/// Decay function applied to a time surface's most recent event at each cell.
///
/// Here `dt` is the nonnegative age `t_ref - t_last` in microseconds and `tau`
/// is [`TimeSurfaceCfg::tau_us`]. Cells without a stored event remain zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Decay {
    /// Return `exp(-dt / tau)`, rounded to `f32`; large ages may underflow to zero.
    Exponential,
    /// Return `max(0, 1 - dt / tau)`, rounded to `f32`; ages at least `tau` give zero.
    Linear,
}

/// Configuration for the latest-event timestamp at each pixel, decayed to a reference.
///
/// The maximum accepted timestamp wins regardless of input order. Split polarity
/// produces `[2, H, W]`, and merged polarity produces `[1, H, W]`. Values are in
/// `[0, 1]` when `1 / tau_us` is finite; untouched cells and empty inputs produce
/// zero. Each call creates a temporary `i64` vector and a `bool` vector with one
/// entry per output cell, in addition to the output.
///
/// `tau_us` must be finite and at least `f64::MIN_POSITIVE`; subnormal constants
/// are rejected so reciprocal overflow cannot turn a zero-age event into `NaN`.
///
/// Every `i64` timestamp populates its cell, `i64::MIN` included: a cell's flag
/// records an event at `i64::MIN`, the value the latest-time vector starts from.
///
/// The default is a 30,000-microsecond exponential decay, split polarity, the latest
/// accepted event as reference, and no time filter.
///
/// ```
/// use unievent_core::Geometry;
/// use unievent_repr::{represent, Decay, Repr, TimeRef, TimeSurfaceCfg};
/// use unievent_stream::EventBatch;
/// let mut events = EventBatch::new(Geometry::new(1, 1));
/// events.push(0, 0, 1, 4_500);
/// let cfg = TimeSurfaceCfg {
///     tau_us: 1_000.0,
///     t_ref: TimeRef::At(5_000),
///     decay: Decay::Linear,
///     ..TimeSurfaceCfg::default()
/// };
/// let (surface, report) = represent(&events.as_slice(), &Repr::TimeSurface(cfg)).unwrap();
/// assert_eq!(surface.data, [0.0, 0.5]); // ON event is 500 microseconds old.
/// assert_eq!(report.used, 1);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TimeSurfaceCfg {
    /// Decay constant in microseconds; finite and at least `f64::MIN_POSITIVE`.
    /// Defaults to `30_000.0` (30 milliseconds).
    pub tau_us: f64,
    /// Reference timestamp rule; defaults to the latest accepted event.
    pub t_ref: TimeRef,
    /// Decay function; defaults to exponential.
    pub decay: Decay,
    /// Channel arrangement; split (the default) or merged. Signed polarity is rejected.
    pub polarity: Polarity,
    /// Timestamp filter applied before the reference-time cutoff; defaults to all.
    pub window: TimeWindow,
}

impl TimeSurfaceCfg {
    /// Return the default split time surface with a 30-millisecond exponential decay.
    ///
    /// Uses all timestamps and the latest accepted event as its reference.
    ///
    /// ```
    /// use unievent_repr::TimeSurfaceCfg;
    /// assert_eq!(TimeSurfaceCfg::event_vision_sdk_v0(), TimeSurfaceCfg::default());
    /// ```
    pub fn event_vision_sdk_v0() -> Self {
        Self { tau_us: 30_000.0, t_ref: TimeRef::LastEvent, decay: Decay::Exponential, polarity: Polarity::Split, window: TimeWindow::All }
    }
}

impl Default for TimeSurfaceCfg {
    /// Return a split exponential time surface with a 30,000-microsecond decay constant.
    fn default() -> Self {
        Self::event_vision_sdk_v0()
    }
}

/// Temporal binning rule for a voxel grid; spatial coordinates are never interpolated.
///
/// The span comes from [`VoxelCfg::window`]. A single bin places every accepted
/// event in bin zero. With [`TimeWindow::All`], identical in-geometry timestamps
/// also put every accepted event in bin zero; an explicit range supplies its own span.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Interp {
    /// Add to integer bin `clamp((t - t0) * bins / max(t1 - t0, 1), 0, bins - 1)`.
    /// Division uses integer arithmetic. An event at an inferred maximum timestamp
    /// lands in the last bin.
    Nearest,
    /// Split an event between adjacent temporal bins at
    /// `tn = (bins - 1) * (t - t0) / (t1 - t0)`. Each contribution uses `f32`
    /// weights; a zero span uses `tn = 0`.
    Bilinear,
}

/// Normalization applied to all voxel cells together after accumulation.
///
/// Statistics span every channel and bin. Cells that are zero before normalization
/// remain zero, and an empty grid is unchanged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Normalize {
    /// Keep accumulated `f32` values unchanged.
    None,
    /// Replace nonzero values with `(v - mean) / std`, using the population standard
    /// deviation and `f64` statistics. If the standard deviation is zero, values stay
    /// unchanged. A stored value equal to the mean can become zero.
    MeanStdNonZero,
    /// Divide by the largest absolute cell value when it is positive; an all-zero grid is unchanged.
    MaxAbs,
}

/// Configuration for accumulation into temporal bins at each pixel.
///
/// Split polarity gives shape `[2, bins, H, W]` with OFF before ON. Signed or
/// merged polarity gives `[bins, H, W]`. Each event's `f32` contributions are added in
/// input order to an `f64` accumulator, which is rounded once to `f32`; nearest bins over at most
/// 2^24 events add their integer contributions in `f32`, which gives the same values. Signed events can cancel. The default is five bilinear bins, signed polarity, no
/// normalization, and all timestamps. Empty inputs produce zeros.
///
/// ```
/// use unievent_repr::{Interp, VoxelCfg};
/// let cfg = VoxelCfg { bins: 8, ..VoxelCfg::default() };
/// assert_eq!(cfg.bins, 8);
/// assert_eq!(cfg.interp, Interp::Bilinear);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VoxelCfg {
    /// Number of temporal bins, in `1..=65535`; zero is rejected. Defaults to five.
    pub bins: u16,
    /// Temporal contribution rule; defaults to bilinear interpolation.
    pub interp: Interp,
    /// Channel arrangement and event signs; defaults to signed polarity.
    pub polarity: Polarity,
    /// Normalization after all contributions; defaults to none.
    pub normalize: Normalize,
    /// Timestamp filter and binning span; defaults to the in-geometry time extent.
    pub window: TimeWindow,
}

impl VoxelCfg {
    /// Return 16 nearest bins, split OFF/ON counts, no normalization, and all timestamps.
    ///
    /// [`voxel_to_sparse_v0`] converts the resulting dense tensor to paired coordinate
    /// and OFF/ON feature arrays.
    ///
    /// ```
    /// use unievent_repr::{Interp, Polarity, VoxelCfg};
    /// let cfg = VoxelCfg::event_vision_sdk_v0();
    /// assert_eq!((cfg.bins, cfg.interp, cfg.polarity), (16, Interp::Nearest, Polarity::Split));
    /// ```
    pub fn event_vision_sdk_v0() -> Self {
        Self { bins: 16, interp: Interp::Nearest, polarity: Polarity::Split, normalize: Normalize::None, window: TimeWindow::All }
    }
}

impl Default for VoxelCfg {
    /// Return five bilinear bins with signed polarity, no normalization, and all timestamps.
    fn default() -> Self {
        Self { bins: 5, interp: Interp::Bilinear, polarity: Polarity::Signed, normalize: Normalize::None, window: TimeWindow::All }
    }
}

/// A representation request containing its complete configuration.
///
/// Pass a borrowed request to [`represent`] or [`represent_into`]. Configuration
/// validation occurs when the request is evaluated.
///
/// ```
/// use unievent_core::Geometry;
/// use unievent_repr::{represent, EventCountCfg, Repr};
/// use unievent_stream::EventBatch;
/// let mut events = EventBatch::new(Geometry::new(1, 1));
/// events.push(0, 0, 0, 10);
/// let request = Repr::EventCount(EventCountCfg::event_vision_sdk_v0());
/// let (image, _) = represent(&events.as_slice(), &request).unwrap();
/// assert_eq!(image.shape, [1, 1]);
/// assert_eq!(image.data, [-1.0]);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Repr {
    /// Sum accepted events into a pixel image.
    EventCount(
        /// Count-image parameters.
        EventCountCfg
    ),
    /// Decay the most recent accepted event at each pixel and channel.
    TimeSurface(
        /// Time-surface parameters.
        TimeSurfaceCfg
    ),
    /// Accumulate accepted events into temporal bins at each pixel.
    Voxel(
        /// Voxel-grid parameters.
        VoxelCfg
    ),
}

/// Configuration or input-shape failure returned by representation builders.
///
/// This type supports debug formatting and equality. It does not implement
/// [`std::fmt::Display`] or [`std::error::Error`]. Geometry and time rejections are
/// reported in [`ReprReport`] rather than returned as errors.
///
/// ```
/// use unievent_core::Geometry;
/// use unievent_repr::{represent, Repr, ReprError, VoxelCfg};
/// use unievent_stream::EventBatch;
/// let events = EventBatch::new(Geometry::new(1, 1));
/// let request = Repr::Voxel(VoxelCfg { bins: 0, ..VoxelCfg::default() });
/// assert!(matches!(represent(&events.as_slice(), &request), Err(ReprError::BadParam(_))));
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ReprError {
    /// A parameter is outside its accepted range or unsupported for the requested representation.
    BadParam(
        /// Static explanation of the rejected configuration.
        &'static str
    ),
    /// Input columns have unequal lengths, or a conversion receives an unsupported tensor shape.
    BadInput(
        /// Owned explanation, including column lengths when applicable.
        String
    ),
    /// The output tensor cannot be allocated, as for a huge declared geometry.
    OutOfMemory {
        /// Cells requested; `usize::MAX` when their count overflows.
        cells: usize,
    },
}

/// Owned dense `f32` tensor in C order, with the last dimension varying fastest.
///
/// Builders return representation-specific shapes documented on their configuration
/// types and store exactly the product of those dimensions. The public fields permit
/// other layouts without validation; [`voxel_to_sparse_v0`] assumes a matching data
/// length. [`represent_into`] replaces any existing shape and values while retaining
/// the vectors' capacities. The default has empty shape and data vectors and is an
/// output placeholder.
///
/// ```
/// use unievent_repr::Tensor;
/// let tensor = Tensor { shape: vec![1, 2], data: vec![3.0, 4.0] };
/// assert_eq!(tensor.data[1], 4.0); // Row zero, column one.
/// ```
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Tensor {
    /// Dimension lengths in outermost-to-innermost order; spatial dimensions are `[H, W]`.
    pub shape: Vec<usize>,
    /// Owned contiguous cell values; normally has length `shape.iter().product()`.
    pub data: Vec<f32>,
}

impl Tensor {
    fn reset(&mut self, shape: &[usize]) -> Result<(), ReprError> {
        self.shape.clear();
        self.data.clear();
        let n = cells(shape)?;
        reserve(&mut self.data, n)?;
        self.shape.extend_from_slice(shape);
        self.data.resize(n, 0.0);
        Ok(())
    }
}

fn cells(shape: &[usize]) -> Result<usize, ReprError> {
    shape.iter().try_fold(1usize, |n, &d| n.checked_mul(d)).ok_or(ReprError::OutOfMemory { cells: usize::MAX })
}

fn filled<T: Clone>(n: usize, value: T) -> Result<Vec<T>, ReprError> {
    filled_within(n, value, mem_available)
}

fn filled_within<T: Clone>(n: usize, value: T, available: impl FnOnce() -> Option<u64>) -> Result<Vec<T>, ReprError> {
    let mut v = Vec::new();
    reserve_within(&mut v, n, available)?;
    v.resize(n, value);
    Ok(v)
}

fn reserve<T>(v: &mut Vec<T>, n: usize) -> Result<(), ReprError> {
    reserve_within(v, n, mem_available)
}

fn reserve_within<T>(v: &mut Vec<T>, n: usize, available: impl FnOnce() -> Option<u64>) -> Result<(), ReprError> {
    let oom = || ReprError::OutOfMemory { cells: n };
    let bytes = n.checked_mul(core::mem::size_of::<T>()).ok_or_else(oom)? as u64;
    if bytes > 1 << 26 && !fits(bytes, available()) {
        return Err(oom());
    }
    v.try_reserve_exact(n).map_err(|_| oom())
}

fn fits(bytes: u64, available: Option<u64>) -> bool {
    available.is_none_or(|a| bytes <= a)
}

fn mem_available() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let info = std::fs::read_to_string("/proc/meminfo").ok()?;
        let kb = info.lines().find_map(|l| l.strip_prefix("MemAvailable:"))?.trim().strip_suffix("kB")?.trim().parse::<u64>().ok()?;
        kb.checked_mul(1024)
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

#[cfg(test)]
mod memory_tests {
    use super::*;

    #[test]
    fn today_an_output_larger_than_available_memory_is_refused_before_it_is_filled() {
        assert!(!fits(2 << 30, Some(1 << 30)), "REPR_MUST_CHECK_MEM_AVAILABLE");
        assert!(fits(1 << 20, Some(1 << 30)) && fits(u64::MAX, None));
        #[cfg(target_os = "linux")]
        {
            let a = mem_available().expect("Linux reports MemAvailable");
            let n = usize::try_from(a / 4 + 1).unwrap();
            assert!(matches!(reserve_within(&mut Vec::<f32>::new(), n, || Some(a)), Err(ReprError::OutOfMemory { .. })), "an output past MemAvailable must be refused");
            let far = usize::try_from(a).unwrap();
            assert!(matches!(reserve(&mut Vec::<f32>::new(), far), Err(ReprError::OutOfMemory { .. })), "an output four times MemAvailable must be refused by the live reading");
        }
    }
}

#[cfg(test)]
mod accumulation_tests {
    use super::*;
    use unievent_core::Geometry;

    #[test]
    fn today_counts_and_voxels_accumulate_exactly_then_round_once() {
        let n = (1usize << 24) + 3;
        let (x, t, p) = (vec![0u16; n], vec![1i64; n], vec![1u8; n]);
        let ev = EventSlice { x: &x, y: &x, t: &t, p: &p, geometry: Geometry::new(1, 1) };
        let (c, _) = represent(&ev, &Repr::EventCount(EventCountCfg::default())).unwrap();
        let (v, _) = represent(&ev, &Repr::Voxel(VoxelCfg { bins: 2, interp: Interp::Nearest, polarity: Polarity::Merged, ..VoxelCfg::default() })).unwrap();
        assert!(c.data == [0.0, 16_777_220.0] && v.data == [16_777_220.0, 0.0], "REPR_COUNTS_MUST_NOT_SATURATE");
        let k = 10_000;
        let s = EventSlice { x: &x[..k], y: &x[..k], t: &t[..k], p: &p[..k], geometry: Geometry::new(1, 1) };
        let cfg = VoxelCfg { bins: 2, window: TimeWindow::Range { t0: 0, t1: 3 }, ..VoxelCfg::default() };
        let (v, _) = represent(&s, &Repr::Voxel(cfg)).unwrap();
        let tn = 1.0 / 3.0f64;
        let wr = (tn - tn.floor()) as f32;
        assert_eq!(v.data, [((1.0 - wr) as f64 * k as f64) as f32, (wr as f64 * k as f64) as f32], "REPR_VOXEL_MUST_ROUND_ONCE");
        let (sparse, _) = represent_voxel_sparse(&s, &cfg, 1).unwrap();
        assert_eq!(sparse.to_dense().data, v.data);
    }
}

#[cfg(test)]
mod surface_tests {
    use super::*;
    use unievent_core::{Geometry, Sink};

    #[test]
    fn today_time_surface_sees_a_minimum_timestamp() {
        let geometry = Geometry::new(2, 1);
        let (x, y, t, p) = ([1u16], [0u16], [i64::MIN], [1u8]);
        let ev = EventSlice { x: &x, y: &y, t: &t, p: &p, geometry };
        for polarity in [Polarity::Split, Polarity::Merged] {
            let req = Repr::TimeSurface(TimeSurfaceCfg { polarity, ..TimeSurfaceCfg::default() });
            let (dense, report) = represent(&ev, &req).unwrap();
            let mut fused = Tensor::default();
            let mut scratch = ReprScratch::default();
            let mut sink = ReprSink::new(&req, geometry, &mut fused, &mut scratch).unwrap();
            sink.cd(1, 0, 1, i64::MIN);
            sink.finish().unwrap();
            let want: &[f32] = if polarity == Polarity::Split { &[0.0, 0.0, 0.0, 1.0] } else { &[0.0, 1.0] };
            assert!(report.used == 1 && dense.data == want, "REPR_TIME_SURFACE_MINIMUM_MUST_BE_SEEN {polarity:?}: {:?}", dense.data);
            assert_eq!(fused.data, dense.data, "FUSED_TIME_SURFACE_MINIMUM_MUST_BE_SEEN {polarity:?}");
        }
    }
}

/// Event accounting for one successful representation call.
///
/// The three counts are disjoint and sum to the number of input events, including
/// when signed contributions cancel. Counts measure events rather than voxel
/// contributions; a bilinear event is used once. The default contains three zeros.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct ReprReport {
    /// Events passing all filters, including events whose contributions cancel or decay to zero.
    pub used: u64,
    /// Events with `x >= width` or `y >= height`, counted before time filtering.
    pub out_of_geometry: u64,
    /// In-geometry events excluded by the configured window or a time-surface query cutoff.
    pub outside_window: u64,
}

impl ReprReport {
    /// Record nonzero rejection counts at [`Stage::Represent`] in `ledger`.
    ///
    /// Geometry losses use [`Cause::OutOfGeometry`], and time losses use
    /// [`Cause::OutsideTimeWindow`]. Each cause receives an exact event count, zero
    /// word and byte counts, and no source offset or disjoint source-span witness.
    /// Used events produce no record. Although this report's rejection categories
    /// are disjoint, the ledger lacks witnesses proving that separation. Its
    /// [`LossLedger::events_lost`] result therefore bounds the unique total rather
    /// than necessarily summing the two counts exactly.
    ///
    /// The ledger may allocate when creating per-cause aggregates. Repeated calls
    /// add the same counts again; this method does not clear or deduplicate reports.
    ///
    /// ```
    /// use unievent_core::count::{Count, Unit};
    /// use unievent_evidence::LossLedger;
    /// use unievent_repr::ReprReport;
    /// let mut report = ReprReport::default();
    /// (report.used, report.out_of_geometry, report.outside_window) = (3, 1, 2);
    /// let mut ledger = LossLedger::new();
    /// report.record(&mut ledger);
    /// // Without disjoint witnesses, the unique total is between max(1, 2) and 1 + 2.
    /// assert_eq!(ledger.events_lost(), Count::between(Unit::Events, 2, 3).unwrap());
    /// ```
    pub fn record(&self, ledger: &mut LossLedger) {
        if self.out_of_geometry > 0 {
            ledger.record(Stage::Represent, Cause::OutOfGeometry, 0, 0, Count::exact(Unit::Events, self.out_of_geometry), None);
        }
        if self.outside_window > 0 {
            ledger.record(Stage::Represent, Cause::OutsideTimeWindow, 0, 0, Count::exact(Unit::Events, self.outside_window), None);
        }
    }
}

/// Build a new owned dense tensor and an event-accounting report from borrowed columns.
///
/// The input and request are borrowed only for the duration of the call; the result
/// does not borrow them. The output vectors allocate as needed. Time surfaces also
/// allocate latest-timestamp scratch storage for nonempty grids. Output shapes,
/// defaults, and empty-input behavior are described by the configuration types.
///
/// # Errors
///
/// Returns [`ReprError::BadInput`] for unequal column lengths, or
/// [`ReprError::BadParam`] for a reversed or empty range, zero voxel bins, a
/// nonpositive or nonfinite decay constant, or signed time-surface polarity.
/// Out-of-geometry and excluded-time events are reported rather than errors.
///
/// # Panics
///
/// Dimension products or vector capacity calculations can panic if they exceed
/// platform limits; these are not converted to [`ReprError`].
///
/// ```
/// use unievent_core::Geometry;
/// use unievent_repr::{represent, EventCountCfg, Repr};
/// use unievent_stream::EventBatch;
/// let mut events = EventBatch::new(Geometry::new(1, 1));
/// events.push(0, 0, 1, 100);
/// let (image, report) = represent(&events.as_slice(), &Repr::EventCount(EventCountCfg::default())).unwrap();
/// assert_eq!(image.data, [0.0, 1.0]);
/// assert_eq!(report.used, 1);
/// ```
pub fn represent(ev: &EventSlice, repr: &Repr) -> Result<(Tensor, ReprReport), ReprError> {
    let mut t = Tensor::default();
    let r = represent_into(ev, repr, &mut t)?;
    Ok((t, r))
}

/// Overwrite `out` with a dense representation and return its event-accounting report.
///
/// Both output vectors retain their capacities and grow when needed. Existing values
/// are cleared, so repeated calls replace rather than accumulate results. Event-count
/// and voxel builders create an `f64` accumulator with one entry per output cell, and
/// time surfaces a latest-timestamp vector, on every call. Sufficient output capacity
/// therefore does not make these paths allocation-free. Input timestamps may be unsorted.
///
/// # Errors
///
/// Returns the same validation errors as [`represent`]. Column and configuration
/// validation occurs before the output is reset, so these errors preserve `out`.
///
/// # Panics
///
/// As with [`represent`], dimension products or vector capacity calculations can
/// panic when platform limits are exceeded. The output may then be partly reset.
///
/// ```
/// use unievent_core::Geometry;
/// use unievent_repr::{represent_into, EventCountCfg, Repr, Tensor};
/// use unievent_stream::EventBatch;
/// let mut events = EventBatch::new(Geometry::new(1, 1));
/// events.push(0, 0, 1, 10);
/// let request = Repr::EventCount(EventCountCfg::default());
/// let mut output = Tensor::default();
/// represent_into(&events.as_slice(), &request, &mut output).unwrap();
/// let capacity = output.data.capacity();
/// represent_into(&events.as_slice(), &request, &mut output).unwrap();
/// assert_eq!(output.data, [0.0, 1.0]);
/// assert_eq!(output.data.capacity(), capacity);
/// ```
pub fn represent_into(ev: &EventSlice, repr: &Repr, out: &mut Tensor) -> Result<ReprReport, ReprError> {
    let n = ev.t.len();
    if ev.x.len() != n || ev.y.len() != n || ev.p.len() != n {
        return Err(ReprError::BadInput(format!("column lengths x={} y={} t={} p={}", ev.x.len(), ev.y.len(), n, ev.p.len())));
    }
    match repr {
        Repr::EventCount(c) => event_count(ev, c, out),
        Repr::TimeSurface(c) => time_surface(ev, c, out),
        Repr::Voxel(c) => voxel(ev, c, out),
    }
}

#[inline(always)]
fn in_window(w: &TimeWindow, t: Timestamp) -> bool {
    match *w {
        TimeWindow::All => true,
        TimeWindow::Range { t0, t1 } => t >= t0 && t < t1,
    }
}

fn check_window(w: &TimeWindow) -> Result<(), ReprError> {
    match *w {
        TimeWindow::Range { t0, t1 } if t1 <= t0 => Err(ReprError::BadParam("window: t1 must be > t0")),
        _ => Ok(()),
    }
}

fn event_count(ev: &EventSlice, c: &EventCountCfg, out: &mut Tensor) -> Result<ReprReport, ReprError> {
    check_window(&c.window)?;
    let (w, h) = (ev.geometry.width as usize, ev.geometry.height as usize);
    match c.polarity {
        Polarity::Split => out.reset(&[2, h, w])?,
        _ => out.reset(&[h, w])?,
    }
    let mut r = ReprReport::default();
    let n = ev.t.len();
    if matches!(c.window, TimeWindow::All) && n <= i32::MAX as usize {
        let plane = w * h;
        let (xs, ys, ps) = (ev.x, ev.y, ev.p);
        let mut oob = 0u64;
        match c.polarity {
            Polarity::Merged => {
                let mut acc = filled(plane, 0u32)?;
                let mut mx = 0u16;
                let mut my = 0u16;
                for i in 0..n {
                    mx = mx.max(unsafe { *xs.get_unchecked(i) });
                    my = my.max(unsafe { *ys.get_unchecked(i) });
                }
                if (mx as usize) < w && (my as usize) < h {
                    let mut i = 0usize;
                    let end = n & !3;
                    while i < end {
                        unsafe {
                            let k0 = *ys.get_unchecked(i) as usize * w + *xs.get_unchecked(i) as usize;
                            let k1 = *ys.get_unchecked(i + 1) as usize * w + *xs.get_unchecked(i + 1) as usize;
                            let k2 = *ys.get_unchecked(i + 2) as usize * w + *xs.get_unchecked(i + 2) as usize;
                            let k3 = *ys.get_unchecked(i + 3) as usize * w + *xs.get_unchecked(i + 3) as usize;
                            *acc.get_unchecked_mut(k0) += 1;
                            *acc.get_unchecked_mut(k1) += 1;
                            *acc.get_unchecked_mut(k2) += 1;
                            *acc.get_unchecked_mut(k3) += 1;
                        }
                        i += 4;
                    }
                    while i < n {
                        unsafe {
                            let k = *ys.get_unchecked(i) as usize * w + *xs.get_unchecked(i) as usize;
                            *acc.get_unchecked_mut(k) += 1;
                        }
                        i += 1;
                    }
                } else {
                    for i in 0..n {
                        let x = unsafe { *xs.get_unchecked(i) } as usize;
                        let y = unsafe { *ys.get_unchecked(i) } as usize;
                        if x < w && y < h {
                            unsafe { *acc.get_unchecked_mut(y * w + x) += 1; }
                        } else {
                            oob += 1;
                        }
                    }
                }
                for (o, &a) in out.data.iter_mut().zip(acc.iter()) {
                    *o = a as f32;
                }
            }
            Polarity::Split => {
                let mut acc = filled(2 * plane, 0u32)?;
                for i in 0..n {
                    let x = unsafe { *xs.get_unchecked(i) } as usize;
                    let y = unsafe { *ys.get_unchecked(i) } as usize;
                    if x < w && y < h {
                        let p = (unsafe { *ps.get_unchecked(i) } as usize) & 1;
                        unsafe { *acc.get_unchecked_mut(p * plane + y * w + x) += 1; }
                    } else {
                        oob += 1;
                    }
                }
                for (o, &a) in out.data.iter_mut().zip(acc.iter()) {
                    *o = a as f32;
                }
            }
            Polarity::Signed => {
                let mut acc = filled(plane, 0i32)?;
                for i in 0..n {
                    let x = unsafe { *xs.get_unchecked(i) } as usize;
                    let y = unsafe { *ys.get_unchecked(i) } as usize;
                    if x < w && y < h {
                        let d = if unsafe { *ps.get_unchecked(i) } != 0 { 1i32 } else { -1i32 };
                        unsafe { *acc.get_unchecked_mut(y * w + x) += d; }
                    } else {
                        oob += 1;
                    }
                }
                for (o, &a) in out.data.iter_mut().zip(acc.iter()) {
                    *o = a as f32;
                }
            }
        }
        r.out_of_geometry = oob;
        r.used = n as u64 - oob;
        return Ok(r);
    }
    if n <= EXACT_F32 {
        count_block(ev, c, &mut out.data, &mut r);
    } else {
        let mut acc = filled(out.data.len(), 0f64)?;
        count_block(ev, c, &mut acc, &mut r);
        round_into(&acc, &mut out.data);
    }
    Ok(r)
}

const EXACT_F32: usize = 1 << 24;

pub(crate) trait Cell: Copy {
    fn add(&mut self, v: f32);
}

impl Cell for f32 {
    #[inline(always)]
    fn add(&mut self, v: f32) {
        *self += v;
    }
}

impl Cell for f64 {
    #[inline(always)]
    fn add(&mut self, v: f32) {
        *self += v as f64;
    }
}

#[inline(always)]
fn diff_f64(a: i64, b: i64) -> f64 {
    match a.checked_sub(b) {
        Some(d) => d as f64,
        None => (a as i128 - b as i128) as f64,
    }
}

fn round_into(acc: &[f64], d: &mut [f32]) {
    d.iter_mut().zip(acc).for_each(|(o, a)| *o = *a as f32);
}

#[inline]
fn count_block<T: Cell>(ev: &EventSlice, c: &EventCountCfg, d: &mut [T], r: &mut ReprReport) {
    let (w, h) = (ev.geometry.width as usize, ev.geometry.height as usize);
    let plane = w * h;
    for i in 0..ev.t.len() {
        let (x, y, p) = (ev.x[i] as usize, ev.y[i] as usize, ev.p[i]);
        if x >= w || y >= h {
            r.out_of_geometry += 1;
            continue;
        }
        if !in_window(&c.window, ev.t[i]) {
            r.outside_window += 1;
            continue;
        }
        let k = y * w + x;
        match c.polarity {
            Polarity::Split => d[(p as usize & 1) * plane + k].add(1.0),
            Polarity::Signed => d[k].add(if p != 0 { 1.0 } else { -1.0 }),
            Polarity::Merged => d[k].add(1.0),
        }
        r.used += 1;
    }
}

fn surface_channels(c: &TimeSurfaceCfg) -> Result<usize, ReprError> {
    check_window(&c.window)?;
    if !(c.tau_us >= f64::MIN_POSITIVE && c.tau_us.is_finite()) {
        return Err(ReprError::BadParam("tau_us must be finite and at least f64::MIN_POSITIVE"));
    }
    match c.polarity {
        Polarity::Split => Ok(2),
        Polarity::Merged => Ok(1),
        Polarity::Signed => Err(ReprError::BadParam("time surface: polarity must be Split or Merged")),
    }
}

fn time_surface(ev: &EventSlice, c: &TimeSurfaceCfg, out: &mut Tensor) -> Result<ReprReport, ReprError> {
    let ch = surface_channels(c)?;
    let (h, plane) = (ev.geometry.height as usize, ev.geometry.width as usize * ev.geometry.height as usize);
    let threads = band::workers(ev.t.len(), h);
    if threads <= 1 {
        return time_surface_serial(ev, c, out);
    }
    band::surface_banded(ev, c, ch, out, threads)
}

#[allow(dead_code)]
fn time_surface_serial(ev: &EventSlice, c: &TimeSurfaceCfg, out: &mut Tensor) -> Result<ReprReport, ReprError> {
    let ch = surface_channels(c)?;
    let (w, h) = (ev.geometry.width as usize, ev.geometry.height as usize);
    let mut r = ReprReport::default();
    // Latest time per cell, explicit max (never "last write wins").
    let (mut last, mut at_min) = band::surface_scratch(ch * w * h);
    let mut t_max = i64::MIN;
    surface_block(ev, c, ch, &mut last, &mut at_min, &mut t_max, &mut r);
    let done = surface_finish(c, ch, (w, h), &last, &at_min, t_max, out);
    band::surface_return(last, at_min);
    done?;
    Ok(r)
}

#[inline]
fn surface_block(ev: &EventSlice, c: &TimeSurfaceCfg, ch: usize, last: &mut [i64], at_min: &mut [bool], t_max: &mut i64, r: &mut ReprReport) {
    let (w, h) = (ev.geometry.width as usize, ev.geometry.height as usize);
    let plane = w * h;
    for i in 0..ev.t.len() {
        let (x, y, t) = (ev.x[i] as usize, ev.y[i] as usize, ev.t[i]);
        if x >= w || y >= h {
            r.out_of_geometry += 1;
            continue;
        }
        if !in_window(&c.window, t) {
            r.outside_window += 1;
            continue;
        }
        if let TimeRef::At(tr) = c.t_ref {
            if t > tr {
                r.outside_window += 1;
                continue;
            }
        }
        let k = if ch == 2 { (ev.p[i] as usize & 1) * plane } else { 0 } + y * w + x;
        if t > last[k] {
            last[k] = t;
        } else if t == i64::MIN {
            at_min[k] = true;
        }
        if t > *t_max {
            *t_max = t;
        }
        r.used += 1;
    }
}

fn surface_finish(c: &TimeSurfaceCfg, ch: usize, (w, h): (usize, usize), last: &[i64], at_min: &[bool], t_max: i64, out: &mut Tensor) -> Result<(), ReprError> {
    let t_ref = match c.t_ref {
        TimeRef::LastEvent => t_max,
        TimeRef::At(tr) => tr,
    };
    out.reset(&[ch, h, w])?;
    let inv_tau = 1.0 / c.tau_us;
    for ((o, &tl), &m) in out.data.iter_mut().zip(last.iter()).zip(at_min) {
        if tl != i64::MIN || m {
            let dt = (t_ref as i128 - tl as i128) as f64; // widened: i64 timestamps can be 2^64 apart
            *o = match c.decay {
                Decay::Exponential => (-dt * inv_tau).exp() as f32,
                Decay::Linear => (1.0 - dt * inv_tau).max(0.0) as f32,
            };
        }
    }
    Ok(())
}

/// Everything a voxel grid needs besides the events: shape, time span and the per-event contribution rule.
/// Shared by the dense and the sparse path so both add the same `f32` values to the same cells.
struct VoxelPlan {
    w: usize,
    plane: usize,
    bins: usize,
    cfg: VoxelCfg,
    t0: i64,
    span: i128,
    /// `span * bins` fits `u64`, so nearest binning can use 64-bit division (exact for t >= t0).
    fast_nearest: bool,
    scale: f64,
}

/// At most two cells per event (bilinear), in the order the dense grid adds them. A cell is
/// `plane * (w * h) + pixel`, where `plane = channel * bins + bin` and `pixel = y * w + x`.
struct Contrib {
    n: usize,
    plane: [u32; 2],
    pixel: usize,
    val: [f32; 2],
}

impl VoxelPlan {
    fn check(c: &VoxelCfg) -> Result<(), ReprError> {
        check_window(&c.window)?;
        if c.bins == 0 {
            return Err(ReprError::BadParam("bins must be >= 1"));
        }
        Ok(())
    }

    fn channels(c: &VoxelCfg) -> usize {
        if c.polarity == Polarity::Split {
            2
        } else {
            1
        }
    }

    fn new(ev: &EventSlice, c: &VoxelCfg, span_override: Option<(i64, i64)>) -> Result<Self, ReprError> {
        Self::check(c)?;
        let bins = c.bins as usize;
        let (w, h) = (ev.geometry.width as usize, ev.geometry.height as usize);
        // Span: the window, or [min t, max t] of the in-geometry events.
        let (t0, t1) = match (c.window, span_override) {
            (TimeWindow::Range { t0, t1 }, _) => (t0, t1),
            (TimeWindow::All, Some(s)) => s,
            (TimeWindow::All, None) => {
                let (mut lo, mut hi) = (i64::MAX, i64::MIN);
                for i in 0..ev.t.len() {
                    if (ev.x[i] as usize) < w && (ev.y[i] as usize) < h {
                        lo = lo.min(ev.t[i]);
                        hi = hi.max(ev.t[i]);
                    }
                }
                if lo > hi {
                    (0, 0)
                } else {
                    (lo, hi)
                }
            }
        };
        // Time differences are taken in i128: two valid i64 timestamps can be up to 2^64 - 1 apart.
        let span = (t1 as i128 - t0 as i128).max(1);
        Ok(Self {
            w,
            plane: w * h,
            bins,
            cfg: *c,
            t0,
            span,
            fast_nearest: span * (bins as i128) <= u64::MAX as i128,
            scale: if t1 > t0 { (bins - 1) as f64 / (t1 as i128 - t0 as i128) as f64 } else { 0.0 },
        })
    }

    /// Planes and values one in-geometry, in-window event adds. `t >= t0` holds for every such event.
    #[inline(always)]
    fn contrib(&self, x: usize, y: usize, t: i64, p: u8) -> Contrib {
        let (chan, val) = match self.cfg.polarity {
            Polarity::Split => (p as usize & 1, 1.0f32),
            Polarity::Signed => (0, if p != 0 { 1.0 } else { -1.0 }),
            Polarity::Merged => (0, 1.0),
        };
        let first = (chan * self.bins) as u32;
        let pixel = y * self.w + x;
        match self.cfg.interp {
            Interp::Nearest => {
                let b = if self.fast_nearest && t >= self.t0 {
                    ((t.abs_diff(self.t0) * self.bins as u64) / self.span as u64).min(self.bins as u64 - 1) as u32
                } else {
                    (((t as i128 - self.t0 as i128) * self.bins as i128) / self.span).clamp(0, self.bins as i128 - 1) as u32
                };
                Contrib { n: 1, plane: [first + b, 0], pixel, val: [val, 0.0] }
            }
            Interp::Bilinear => {
                let tn = diff_f64(t, self.t0) * self.scale;
                let lb = tn as usize;
                let left = lb as f64;
                let wr = (tn - left) as f32;
                let mut c = Contrib { n: 0, plane: [0; 2], pixel, val: [0.0; 2] };
                if lb < self.bins {
                    c.plane[c.n] = first + lb as u32;
                    c.val[c.n] = val * (1.0 - wr);
                    c.n += 1;
                }
                if wr > 0.0 && lb + 1 < self.bins {
                    c.plane[c.n] = first + lb as u32 + 1;
                    c.val[c.n] = val * wr;
                    c.n += 1;
                }
                c
            }
        }
    }
}

fn voxel(ev: &EventSlice, c: &VoxelCfg, out: &mut Tensor) -> Result<ReprReport, ReprError> {
    VoxelPlan::check(c)?;
    let threads = band::workers(ev.t.len(), ev.geometry.height as usize);
    if c.interp == Interp::Nearest && ev.t.len() <= EXACT_F32 {
        band::voxel_banded::<f32>(ev, c, out, threads)
    } else {
        band::voxel_banded::<f64>(ev, c, out, threads)
    }
}

#[allow(dead_code)]
fn voxel_serial(ev: &EventSlice, c: &VoxelCfg, out: &mut Tensor) -> Result<ReprReport, ReprError> {
    VoxelPlan::check(c)?;
    let bins = c.bins as usize;
    let (w, h) = (ev.geometry.width as usize, ev.geometry.height as usize);
    if c.polarity == Polarity::Split {
        out.reset(&[2, bins, h, w])?;
    } else {
        out.reset(&[bins, h, w])?;
    }
    let plan = VoxelPlan::new(ev, c, None)?;
    let mut r = ReprReport::default();
    if c.interp == Interp::Nearest && ev.t.len() <= EXACT_F32 {
        voxel_block(ev, c, &plan, &mut out.data, &mut r);
    } else {
        let mut acc = filled(out.data.len(), 0f64)?;
        voxel_block(ev, c, &plan, &mut acc, &mut r);
        round_into(&acc, &mut out.data);
    }
    normalize(&mut out.data, c.normalize);
    Ok(r)
}

fn voxel_shape(c: &VoxelCfg, (w, h): (usize, usize), out: &mut Tensor) -> Result<(), ReprError> {
    VoxelPlan::check(c)?;
    let bins = c.bins as usize;
    if c.polarity == Polarity::Split {
        out.reset(&[2, bins, h, w])
    } else {
        out.reset(&[bins, h, w])
    }
}

#[inline]
fn voxel_block<T: Cell>(ev: &EventSlice, c: &VoxelCfg, plan: &VoxelPlan, d: &mut [T], r: &mut ReprReport) {
    let (w, h) = (ev.geometry.width as usize, ev.geometry.height as usize);
    for i in 0..ev.t.len() {
        let (x, y, t, p) = (ev.x[i] as usize, ev.y[i] as usize, ev.t[i], ev.p[i]);
        if x >= w || y >= h {
            r.out_of_geometry += 1;
            continue;
        }
        if !in_window(&c.window, t) {
            r.outside_window += 1;
            continue;
        }
        let k = plan.contrib(x, y, t, p);
        for j in 0..k.n {
            d[k.plane[j] as usize * plan.plane + k.pixel].add(k.val[j]);
        }
        r.used += 1;
    }
}

fn normalize(d: &mut [f32], n: Normalize) {
    match n {
        Normalize::None => {}
        Normalize::MaxAbs => {
            let m = d.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
            if m > 0.0 {
                d.iter_mut().for_each(|v| *v /= m);
            }
        }
        Normalize::MeanStdNonZero => {
            let (mut s, mut s2, mut k) = (0.0f64, 0.0f64, 0u64);
            for &v in d.iter() {
                if v != 0.0 {
                    s += v as f64;
                    s2 += (v as f64) * (v as f64);
                    k += 1;
                }
            }
            if k > 0 {
                let mean = s / k as f64;
                let std = (s2 / k as f64 - mean * mean).max(0.0).sqrt();
                if std > 0.0 {
                    d.iter_mut().filter(|v| **v != 0.0).for_each(|v| *v = ((*v as f64 - mean) / std) as f32);
                }
            }
        }
    }
}

/// Convert a split-polarity dense voxel tensor to coordinate and OFF/ON feature arrays.
///
/// Returns parallel owned vectors. Each coordinate is `[bin, y, x]`, sorted in that
/// order; its feature is `[off, on]`. A cell is emitted when either channel is
/// nonzero, including negative or nonfinite values. The input is borrowed and the
/// output vectors allocate as active cells are appended. Any split voxel tensor is
/// accepted; the values are not required to be integer counts.
///
/// # Errors
///
/// Returns [`ReprError::BadInput`] unless `shape` is exactly `[2, bins, H, W]`.
/// Rejects dimension overflow, coordinates beyond `i32::MAX`, and data lengths
/// different from the shape product. A zero spatial extent returns empty vectors.
///
/// ```
/// use unievent_core::Geometry;
/// use unievent_repr::{represent, voxel_to_sparse_v0, Repr, VoxelCfg};
/// use unievent_stream::EventBatch;
/// let mut events = EventBatch::new(Geometry::new(1, 1));
/// events.push(0, 0, 1, 10);
/// let (dense, _) = represent(&events.as_slice(), &Repr::Voxel(VoxelCfg::event_vision_sdk_v0())).unwrap();
/// let (coords, features) = voxel_to_sparse_v0(&dense).unwrap();
/// assert_eq!(coords, [[0, 0, 0]]);
/// assert_eq!(features, [[0.0, 1.0]]);
/// ```
pub fn voxel_to_sparse_v0(t: &Tensor) -> Result<(Vec<[i32; 3]>, Vec<[f32; 2]>), ReprError> {
    let [c, bins, h, w] = t.shape[..] else { return Err(ReprError::BadInput("expected (2, bins, H, W)".into())) };
    if c != 2 {
        return Err(ReprError::BadInput("expected split polarity".into()));
    }
    let stride = bins.checked_mul(h).and_then(|n| n.checked_mul(w)).ok_or_else(|| ReprError::BadInput("voxel dimensions overflow".into()))?;
    if stride.checked_mul(2) != Some(t.data.len()) || [bins, h, w].iter().any(|&v| v > i32::MAX as usize) {
        return Err(ReprError::BadInput("voxel data length or dimensions are invalid".into()));
    }
    let (mut coords, mut feats) = (Vec::new(), Vec::new());
    for k in 0..stride {
        let (off, on) = (t.data[k], t.data[stride + k]);
        if off != 0.0 || on != 0.0 {
            let (b, rem) = (k / (h * w), k % (h * w));
            coords.push([b as i32, (rem / w) as i32, (rem % w) as i32]);
            feats.push([off, on]);
        }
    }
    Ok((coords, feats))
}


impl core::fmt::Display for ReprError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::BadParam(reason) => write!(f, "invalid representation parameter: {reason}"),
            Self::BadInput(reason) => write!(f, "invalid representation input: {reason}"),
            Self::OutOfMemory { cells } => write!(f, "cannot allocate the {cells}-cell output"),
        }
    }
}
impl core::error::Error for ReprError {}
