//! Allocation-free region, mask, and background-activity filtering of contrast-detection events.
//!
//! Use [`Filter`] when the caller owns event storage and can provide a reusable mutable state buffer. The crate
//! is `no_std`, performs no allocation, and applies three stages in order: [`Roi`], an optional pixel mask, and an
//! optional background-activity filter ([`Baf`]). [`Filter::run`] writes one Boolean per event without modifying
//! the events. Event polarity is ignored. [`Counts`] assigns every event to exactly one outcome.
//!
//! For events from `unievent-evt`, timestamps and all temporal parameters are in microseconds. The kernel performs
//! no unit conversion; callers supplying another time base must scale every temporal parameter consistently with
//! [`EventCD::t`]. In this documentation, a tick means one timestamp unit. Every `i64` timestamp is accepted. A BAF
//! stores only the low bits selected by [`Tick`], while its high-water clock uses full timestamps and compares
//! differences in `i128`. Choose `u16`, `u32`, or `u64` state
//! according to the maximum window ([`Tick::LIMIT`]) and tolerated backward step ([`Filter::back`]).
//!
//! For each event that passes the ROI and mask, the BAF checks the last event at each neighboring pixel. A valid
//! neighbor supports the event when its signed wrapped age is **at most** the current window, including equality.
//! Negative ages also qualify: a neighbor newer than a tolerated out-of-order event can support it. The event's
//! own pixel is never its neighbor. The BAF updates that pixel's timestamp even when support is insufficient.
//! Coordinates within an ROI use `u16` wrapping subtraction; see [`Roi`] for boundary behavior.
//!
//! ```
//! use unievent_core::EventCD;
//! use unievent_filter_k::{Baf, Config, Filter, Neighbourhood, Roi, Window};
//!
//! let roi = Roi { x: 0, y: 0, width: 3, height: 1 };
//! assert_eq!(Filter::<u16>::state_len(roi), Some(16));
//! let mut state = [0u16; 16];
//! let cfg = Config {
//!     roi,
//!     mask: None,
//!     baf: Some(Baf {
//!         neighbourhood: Neighbourhood::Cross,
//!         min_support: 1,
//!         window: Window::Fixed { dt: 10 },
//!     }),
//! };
//! let mut filter = Filter::new(cfg, &mut state).unwrap();
//! let events = [
//!     EventCD { x: 0, y: 0, p: 1, t: 100 },
//!     EventCD { x: 1, y: 0, p: -1, t: 105 },
//!     EventCD { x: 2, y: 0, p: 1, t: 120 },
//! ];
//! let mut keep = [false; 3];
//! filter.run(&events, &mut keep).unwrap();
//! assert_eq!(keep, [false, true, false]);
//! assert_eq!(filter.counts().kept, 1);
//! assert!(filter.counts().closes());
//! ```
//!
//! With a BAF enabled, every input event is checked against the clock before ROI and mask checks. Thus an excluded
//! event can reveal an undeclared reset or open an adaptive window. Only events that reach the BAF feed the
//! adaptive event counts. [`Window::Adaptive`] changes `dt` when a logical sensor-time window opens, using complete
//! closed windows; transport batch boundaries have no effect. Late events in earlier windows count in no window
//! and remove their own closed window from the current clock epoch's history.
//!
//! State contains padded per-pixel ticks followed by validity bits; [`Filter::state_len`] sizes the buffer.
//! Border pixels and pixels that have not fired since a clear never support an event. Initialization and clearing
//! are lazy: the first event after a clear unsets the validity words. A gap retains pixel state, a reset starts a
//! new clock epoch, and configuration changes retain or discard state as described by [`STATE_CONTRACT`]. Counts
//! accumulate across all these operations. Unsupported events whose window extends before the first event after
//! construction, a gap, reset, or clear count as [`Counts::unsupported_uncertain`].
//!
//! For the built-in tick types, each event touches at most 20 state entries outside a clear or sweep. The first
//! event after a clear writes every validity word. After at least [`Filter::sweep_period`] ticks of forward progress
//! since the last sweep, one event sweeps the padded cells once, expiring ticks too old to support any permitted
//! later event. A sweep touches fewer than four times the state-buffer requirement. The adaptive history has at
//! most [`MAX_HISTORY`] entries; advancing windows or removing a late window can shift those entries. No
//! wall-clock latency bound is specified.
#![no_std]
#![forbid(unsafe_code)]
#![deny(missing_docs)]
#![warn(rustdoc::broken_intra_doc_links)]

use unievent_core::EventCD;

/// Storage for low timestamp bits and packed pixel-validity bits.
///
/// Implemented for `u16`, `u32`, and `u64`. Use the same type for the whole state buffer. Custom implementations
/// must provide an unsigned `BITS`-bit representation with `3 <= BITS <= 64`, the constants defined below, and
/// the modular conversion and subtraction semantics of those built-in implementations. The filter relies on
/// these requirements for indexing, shifts, and expiration; it does not validate a custom implementation.
///
/// ```
/// use unievent_filter_k::Tick;
/// assert_eq!(<u16 as Tick>::wrap(65_537), 1);
/// assert_eq!(<u16 as Tick>::wrap(-1), u16::MAX);
/// assert_eq!(<u16 as Tick>::age(2, 65_534), 4);
/// assert_eq!(<u16 as Tick>::age(10, 12), -2);
/// ```
pub trait Tick: Copy {
    /// Number of stored bits, also the number of validity flags in one state word.
    const BITS: u32;
    /// Largest supported inclusive BAF window in ticks: `2^(BITS - 2) - 1`.
    ///
    /// This is 16,383 for `u16`; wider configurations return [`Error::WindowTooWide`].
    const LIMIT: i64;
    /// Width-dependent backward tolerance in ticks: `2^(BITS - 3) - 1`.
    ///
    /// The filter further caps this at [`REWIND`]; see [`Filter::back`]. Together with [`Self::LIMIT`] and
    /// [`Filter::sweep_period`], this keeps valid stored ages within the signed range of the tick width.
    const BACK: i64;
    /// Keeps the low [`Self::BITS`] bits of `t`, including for negative timestamps or validity-bit patterns.
    fn wrap(t: i64) -> Self;
    /// Returns `(now - then) mod 2^BITS`, interpreted as a signed `BITS`-bit integer in tick units.
    ///
    /// Negative results represent a newer `then` within the signed range. This operation does not recover the
    /// full elapsed time after arbitrary wraps; the filter's clock and sweeps maintain that invariant.
    fn age(now: Self, then: Self) -> i64;
    /// Returns the unsigned low-bit representation, with all bits above [`Self::BITS`] zero.
    fn bits(self) -> u64;
}

macro_rules! tick {
    ($($t:ty, $s:ty);*) => {$(
        impl Tick for $t {
            const BITS: u32 = <$t>::BITS;
            const LIMIT: i64 = (1i64 << (<$t>::BITS - 2)) - 1;
            const BACK: i64 = (1i64 << (<$t>::BITS - 3)) - 1;
            #[inline(always)]
            fn wrap(t: i64) -> Self {
                t as $t
            }
            #[inline(always)]
            fn age(now: Self, then: Self) -> i64 {
                now.wrapping_sub(then) as $s as i64
            }
            #[inline(always)]
            fn bits(self) -> u64 {
                self as u64
            }
        }
    )*};
}
tick!(u16, i16; u32, i32; u64, i64);

/// Global backward-time tolerance: 1,000,000 timestamp ticks (one second with microsecond timestamps).
///
/// With a BAF enabled, an event strictly more than [`Filter::back`] ticks behind the highest timestamp triggers
/// an undeclared reset. The effective tolerance is `min(REWIND, Tick::BACK)`; equality does not reset. Without a
/// BAF, timestamps do not drive reset detection.
pub const REWIND: i64 = 1_000_000;
/// Maximum number of closed logical windows retained by an adaptive estimator: 16.
pub const MAX_HISTORY: usize = 16;

/// Rectangular admission region in sensor-pixel coordinates.
///
/// An event is inside when `event.x.wrapping_sub(x) < width` and the analogous test holds for `y` and `height`.
/// The upper edges are excluded. Origins plus extents may cross 65,535: membership then wraps modulo 65,536;
/// no sensor dimensions or non-wrapping bounds are validated. The padded BAF layout treats opposite ROI edges
/// as separate edges, even for a coordinate-wrapping ROI. Zero width or height is rejected by [`Filter::new`]
/// and [`Filter::configure`]. There is no default ROI.
///
/// ```
/// use unievent_filter_k::{Filter, Roi};
/// let roi = Roi { x: 10, y: 20, width: 3, height: 2 };
/// assert_eq!(Filter::<u16>::mask_len(roi), 1);
/// assert_eq!(Filter::<u16>::state_len(roi), Some(22));
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Roi {
    /// First admitted x coordinate; horizontal membership uses wrapping subtraction from this origin.
    pub x: u16,
    /// First admitted y coordinate; vertical membership uses wrapping subtraction from this origin.
    pub y: u16,
    /// Number of columns, from 1 through 65,535 for a valid configuration.
    pub width: u16,
    /// Number of rows, from 1 through 65,535 for a valid configuration.
    pub height: u16,
}

/// Neighbor positions examined by a [`Baf`], excluding the event's own pixel.
///
/// Positions outside the ROI never support an event. Neither choice wraps between opposite ROI edges.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Neighbourhood {
    /// Four edge-adjacent pixels: left, right, above, and below.
    Cross,
    /// All eight surrounding positions in a 3-by-3 block, including diagonals.
    Block,
}

/// Selection of the BAF's inclusive signed-age threshold in timestamp ticks.
///
/// A zero threshold is allowed: equal-time and newer valid neighbors can still support an event. There is no
/// default window. [`Baf::check`] validates the largest configured threshold against [`Tick::LIMIT`].
///
/// ```
/// use unievent_filter_k::{Baf, Neighbourhood, Window};
/// let baf = Baf { neighbourhood: Neighbourhood::Cross, min_support: 1,
///                 window: Window::Fixed { dt: 100 } };
/// assert_eq!(baf.check::<u16>(), Ok(()));
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Window {
    /// Uses the same threshold for every event until reconfigured.
    Fixed {
        /// Maximum signed neighbor age, inclusive, in ticks; must not exceed [`Tick::LIMIT`].
        dt: u32
    },
    /// Derives the threshold from complete closed sensor-time windows using these parameters.
    Adaptive(Adaptive),
}

/// Parameters for a sensor-time adaptive BAF threshold; all fields must be supplied explicitly.
///
/// Logical window `i` covers `i * period <= t < (i + 1) * period`, with Euclidean division for negative times.
/// Only complete windows observed under one configuration are retained; the first window and windows tainted
/// by a gap, reset, or configuration record are discarded. Empty intervening complete windows are retained.
/// Events that pass the ROI and mask count whether or not the BAF keeps them. Late events in an earlier window
/// count in no window and remove a matching retained window from the current clock epoch.
///
/// The quietest retained window minimizes `events / active`, compared by integer cross multiplication. On a tie,
/// the first equally quiet entry is selected. For a nonempty selected window, the threshold is
/// `k * active / events`, using integer division, clamped to `dt_min..=dt_max`. It is `dt_max` when history is empty
/// or the selected window has zero events. `period` is not a factor in this formula. The threshold is re-derived
/// when a forward window opens and on configuration, rather than after each event or history removal.
///
/// ```
/// use unievent_filter_k::{Adaptive, Baf, Neighbourhood, Window};
/// let adaptive = Adaptive { period: 1_000, history: 10, k: 50, dt_min: 5, dt_max: 50 };
/// let baf = Baf { neighbourhood: Neighbourhood::Block, min_support: 2,
///                 window: Window::Adaptive(adaptive) };
/// baf.check::<u16>().unwrap();
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Adaptive {
    /// Logical window length in timestamp ticks; must be nonzero.
    pub period: u32,
    /// Maximum retained closed windows, from 1 through [`MAX_HISTORY`] inclusive.
    pub history: u8,
    /// Nonzero scale in ticks in `k * active / events`; not automatically scaled by [`Self::period`].
    pub k: u32,
    /// Inclusive minimum threshold in ticks; zero is allowed and this must not exceed [`Self::dt_max`].
    pub dt_min: u32,
    /// Inclusive maximum and initial threshold in ticks; must not exceed [`Tick::LIMIT`].
    pub dt_max: u32,
}

/// Background-activity filter configuration, validated for a tick width by [`Self::check`].
///
/// A passing ROI/mask event is kept if enough distinct neighboring pixels have a valid last event with signed
/// wrapped age at most the window. Negative ages count. The current event updates its own pixel after support
/// is checked, including when rejected. There are no default parameters.
///
/// ```
/// use unievent_filter_k::{Baf, Neighbourhood, Window};
/// let baf = Baf { neighbourhood: Neighbourhood::Cross, min_support: 1,
///                 window: Window::Fixed { dt: 10 } };
/// baf.check::<u16>().unwrap();
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Baf {
    /// Four edge neighbors or all eight surrounding pixels; the event's own pixel is excluded.
    pub neighbourhood: Neighbourhood,
    /// Required supporting pixels: 1 through 4 for [`Neighbourhood::Cross`], or 1 through 8 for [`Neighbourhood::Block`].
    pub min_support: u8,
    /// Fixed or adaptive signed-age threshold in timestamp ticks.
    pub window: Window,
}

/// Admission stages for a [`Filter`], with a mask borrowed for lifetime `'m`.
///
/// The mask has one bit per ROI pixel, row-major relative to the ROI origin: pixel `i` uses bit `i % 32` of word
/// `i / 32`. A set bit excludes the pixel before the BAF, so its event does not update pixel state or estimator
/// event counts. Extra mask words and unused high bits in the final required word are ignored. Even when all
/// pixels are masked, the configuration remains valid. Neither mask nor events are owned or modified.
///
/// ```
/// use unievent_core::EventCD;
/// use unievent_filter_k::{Config, Filter, Roi};
/// let mask = [0b10]; // Exclude the second ROI pixel.
/// let cfg = Config { roi: Roi { x: 5, y: 6, width: 2, height: 1 },
///                    mask: Some(&mask), baf: None };
/// let mut state: [u16; 0] = []; // A BAF-free filter needs no state entries.
/// let mut filter = Filter::new(cfg, &mut state).unwrap();
/// let events = [EventCD { x: 5, y: 6, p: 1, t: 0 }, EventCD { x: 6, y: 6, p: 1, t: 1 }];
/// let mut keep = [false; 2];
/// filter.run(&events, &mut keep).unwrap();
/// assert_eq!(keep, [true, false]);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config<'m> {
    /// Nonempty rectangular admission region in sensor coordinates.
    pub roi: Roi,
    /// Optional borrowed exclusion bits; requires at least [`Filter::mask_len`] words when present.
    pub mask: Option<&'m [u32]>,
    /// Optional BAF; `None` keeps every event that passes the ROI and mask, without inspecting timestamps.
    pub baf: Option<Baf>,
}

/// Configuration or output-buffer validation failure.
///
/// [`Filter::new`], [`Filter::configure`], [`Filter::run`], and [`Baf::check`] return these errors rather than
/// resizing caller buffers. Failed configuration validation and an undersized keep buffer leave filter state
/// unchanged. Buffer sizes count elements of their respective slices, rather than bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// The ROI width or height is zero.
    EmptyRoi,
    /// Padded ticks plus validity words overflow this target's `usize`; checked only with a BAF enabled.
    RoiTooLarge,
    /// The caller's tick/validity buffer is shorter than a BAF requires.
    StateBuffer {
        /// Minimum number of [`Tick`] entries for the configured ROI and tick width.
        need: usize,
        /// Number of entries supplied by the caller.
        got: usize
    },
    /// The exclusion mask is shorter than the ROI requires.
    MaskBuffer {
        /// Minimum number of `u32` words, as returned by [`Filter::mask_len`].
        need: usize,
        /// Number of `u32` words supplied by the caller.
        got: usize
    },
    /// The keep-output slice is shorter than the input event slice.
    KeepBuffer {
        /// Number of input events and therefore required Boolean flags.
        need: usize,
        /// Number of Boolean flags supplied by the caller.
        got: usize
    },
    /// Required support is zero or exceeds the chosen neighborhood's size.
    Support {
        /// Rejected required-support value.
        min_support: u8,
        /// Available positions: 4 for a cross, or 8 for a block.
        neighbours: u8
    },
    /// A fixed threshold or adaptive maximum exceeds [`Tick::LIMIT`].
    WindowTooWide {
        /// Rejected threshold in timestamp ticks.
        dt: u32,
        /// Inclusive maximum supported by the selected tick width, in ticks.
        limit: i64
    },
    /// Adaptive period or scale is zero, history is outside `1..=MAX_HISTORY`, or minimum exceeds maximum.
    Adaptive,
}

/// Cumulative per-filter event outcomes, initialized to zero by [`Default`].
///
/// Each processed event increments `admitted` and exactly one of `kept` or the four exclusion counters. Records
/// and successful reconfiguration never clear these counters. Arithmetic uses ordinary `u64` operations:
/// exceeding their range panics with overflow checks enabled and wraps when checks are disabled.
///
/// ```
/// use unievent_filter_k::Counts;
/// let mut counts = Counts::default();
/// (counts.admitted, counts.kept, counts.outside_roi, counts.masked) = (3, 1, 1, 1);
/// assert_eq!(counts.excluded(), 2);
/// assert!(counts.closes());
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct Counts {
    /// Total input events processed, including those outside the ROI or masked.
    pub admitted: u64,
    /// Events retained after every enabled stage.
    pub kept: u64,
    /// Events outside the ROI, counted before any mask or support exclusion.
    pub outside_roi: u64,
    /// In-ROI events excluded by a set mask bit, counted before support testing.
    pub masked: u64,
    /// Events with insufficient support whose threshold window does not cross the uncertainty boundary.
    pub unsupported: u64,
    /// Insufficient-support events for which `t - dt` is strictly before the first event after construction,
    /// a gap, reset, or pixel-state clear; possibly missing supporting events make these exclusions uncertain.
    ///
    /// Equality with that first timestamp is certain. With a BAF enabled, even an ROI/mask exclusion can set
    /// the boundary timestamp. This counter is disjoint from [`Self::unsupported`].
    pub unsupported_uncertain: u64,
    /// Events strictly more than [`Filter::back`] ticks behind the clock high water, handled as resets.
    ///
    /// This is supplementary, rather than an exclusion; the event still receives one ordinary outcome.
    /// Timestamps are not checked when the BAF is disabled.
    pub undeclared_resets: u64,
}

impl Counts {
    /// Sums the four mutually exclusive exclusion counters, without including undeclared resets.
    ///
    /// # Panics
    ///
    /// Panics if the sum overflows `u64` with overflow checks enabled; otherwise the sum wraps.
    pub fn excluded(&self) -> u64 {
        self.outside_roi + self.masked + self.unsupported + self.unsupported_uncertain
    }
    /// Tests whether admitted events equal retained events plus all exclusions.
    ///
    /// This holds for filter-produced counts before arithmetic overflow. Manually constructed counts need not
    /// satisfy it. The additions have the same overflow behavior as [`Self::excluded`].
    pub fn closes(&self) -> bool {
        self.admitted == self.kept + self.excluded()
    }
}

/// One complete closed adaptive window retained by [`Filter::history`].
///
/// History is ordered by retention time; indices can repeat or decrease across clock resets. A snapshot keeps
/// the active-pixel count from the configuration under which it was observed. [`Default`] sets all fields to
/// zero and does not by itself represent an observed window.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Closed {
    /// Logical index `floor(t / period)`, using Euclidean division, within the window's clock epoch.
    pub index: i64,
    /// Events that passed the ROI and mask during the window, including those rejected by the BAF.
    pub events: u64,
    /// Number of unmasked ROI pixels for this window; zero is allowed for a fully masked ROI.
    pub active: u64,
}

/// Base action a record applies to one state component; see [`StateContract::note`] for conditions.
///
/// These values describe behavior and do not themselves apply records to a filter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OnRecord {
    /// Retains the component, subject to the configuration-specific exceptions in the contract's note.
    Keep,
    /// Restores the initial logical state; pixel validity is cleared lazily by the next BAF event.
    Clear,
    /// Discards the partial open window and any intervening windows through the one opened by the next event.
    Discard,
}

/// Descriptive state-retention contract for one filter component.
///
/// The strings are static documentation labels, rather than identifiers for querying or mutating live state.
/// [`STATE_CONTRACT`] lists the BAF ticks, adaptive history, and open adaptive window. Counts are separate and
/// always retained by records.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StateContract {
    /// Human-readable component name.
    pub state: &'static str,
    /// Initial logical state after construction or a component clear.
    pub init: &'static str,
    /// Base action for [`Filter::gap`].
    pub on_gap: OnRecord,
    /// Base action for declared or detected [`Filter::reset`].
    pub on_reset: OnRecord,
    /// Base action for successful [`Filter::configure`], with exceptions described by [`Self::note`].
    pub on_config: OnRecord,
    /// Conditions, deferred effects, and exceptions that qualify the three base actions.
    pub note: &'static str,
}

/// State-retention rules for BAF pixel ticks, closed adaptive history, and the open adaptive window.
///
/// A reset keeps closed history but starts a new clock epoch, preventing late events in that epoch from removing
/// earlier epochs' entries. Configuration clears pixel validity for a changed ROI or when the old BAF was off;
/// it clears history unless both configurations are adaptive with the same period. Retained history is trimmed
/// to a reduced history capacity. All record types leave cumulative [`Counts`] unchanged.
pub const STATE_CONTRACT: [StateContract; 3] = [
    StateContract {
        state: "baf.last_tick",
        init: "never fired",
        on_gap: OnRecord::Keep,
        on_reset: OnRecord::Clear,
        on_config: OnRecord::Keep,
        note: "per-pixel time of the last event that reached the BAF, with a validity bit (never fired: unset); \
               cleared by a new ROI or by switching the BAF on; exclusions whose window reaches back across a gap, \
               reset, clear or the first event count as unsupported_uncertain",
    },
    StateContract {
        state: "adaptive.history",
        init: "empty (dt = dt_max)",
        on_gap: OnRecord::Keep,
        on_reset: OnRecord::Keep,
        on_config: OnRecord::Keep,
        note: "closed complete windows; cleared when the window period changes or the adaptive window is switched on; \
               a window closed since the last reset that an event arrives late for leaves it; dt is re-derived from it \
               only where a window opens and at a configuration",
    },
    StateContract {
        state: "adaptive.open_window",
        init: "the first window is partial: discarded",
        on_gap: OnRecord::Discard,
        on_reset: OnRecord::Discard,
        on_config: OnRecord::Discard,
        note: "a window counts only if the stream was observed through all of it under one configuration; windows \
               with no event between two complete ones count as empty",
    },
];

#[derive(Clone, Copy)]
enum Uncertain {
    /// Until the first event after construction or a record.
    Pending,
    /// The first tick after the record.
    From(i64),
}

#[derive(Clone, Copy)]
struct Clock {
    /// The highest tick seen.
    hw: i64,
    swept: i64,
}

/// Stateful filter borrowing mutable tick storage for `'s` and an optional read-only mask for `'m`.
///
/// Construction and configuration validate buffer lengths but never allocate or initialize pixel ticks eagerly.
/// After construction or a pixel-state clear, the next BAF event unsets validity before any tick is read. Storage is
/// `(width + 2) * (height + 2)` row-major padded ticks followed by packed validity words; [`Self::state_len`]
/// includes both. The caller must not treat leftover tick values as current state after the filter is dropped.
/// Extra supplied entries are outside the required layout and remain untouched.
///
/// Processing is deterministic across batch boundaries for the same events and calls to [`Self::gap`],
/// [`Self::reset`], and [`Self::configure`]. Counts are cumulative and have no clearing method. No internal
/// synchronization is provided; mutation requires exclusive access. See the crate example for a fixed-window
/// BAF and [`Config`] for a mask-only filter.
///
/// ```
/// use unievent_core::EventCD;
/// use unievent_filter_k::{Baf, Config, Filter, Neighbourhood, Roi, Window};
/// let cfg = Config {
///     roi: Roi { x: 0, y: 0, width: 1, height: 1 }, mask: None,
///     baf: Some(Baf { neighbourhood: Neighbourhood::Cross, min_support: 1,
///                     window: Window::Fixed { dt: 10 } }),
/// };
/// let mut state = [0u16; 10];
/// let mut filter = Filter::new(cfg, &mut state).unwrap();
/// let mut keep = [true];
/// filter.run(&[EventCD { x: 0, y: 0, p: 1, t: 100 }], &mut keep).unwrap();
/// assert_eq!(keep, [false]); // No neighboring pixel has fired.
/// ```
pub struct Filter<'s, 'm, T: Tick> {
    cfg: Config<'m>,
    state: &'s mut [T],
    active: u64,
    counts: Counts,
    clock: Option<Clock>,
    uncertain: Uncertain,
    dt: u32,
    win: Option<i64>,
    win_events: u64,
    win_tainted: bool,
    taint_next: bool,
    hist: [Closed; MAX_HISTORY],
    hist_len: usize,
    /// The kept windows closed since the last reset: the last `epoch` of the history.
    epoch: usize,
}

impl<'s, 'm, T: Tick> Filter<'s, 'm, T> {
    /// Returns the required number of `T` entries for a BAF over `roi`, including the one-pixel border.
    ///
    /// For `c = (width + 2) * (height + 2)`, this is `c + ceil(c / T::BITS)`: ticks followed by validity words.
    /// Returns `None` on checked `usize` overflow, including sufficiently large ROIs on 32-bit targets. This
    /// computes a size even for a zero extent; configuration validation separately rejects empty ROIs. The
    /// origin has no effect. With no BAF, [`Self::new`] accepts an empty state buffer regardless of this result.
    ///
    /// ```
    /// use unievent_filter_k::{Filter, Roi};
    /// let roi = Roi { x: 0, y: 0, width: 3, height: 1 };
    /// assert_eq!(Filter::<u16>::state_len(roi), Some(16));
    /// ```
    pub const fn state_len(roi: Roi) -> Option<usize> {
        match Self::cells(roi) {
            Some(c) => c.checked_add(c.div_ceil(T::BITS as usize)),
            None => None,
        }
    }
    const fn cells(roi: Roi) -> Option<usize> {
        (roi.width as usize + 2).checked_mul(roi.height as usize + 2)
    }
    /// Maximum backward displacement from the timestamp high water without a reset, in ticks.
    ///
    /// Equal to `min(REWIND, T::BACK)`; the threshold is inclusive. For `u16` it is 8,191, and for the built-in
    /// wider types it is 1,000,000. Only enabled BAFs perform clock/reset tracking.
    pub const fn back() -> i64 {
        if T::BACK < REWIND { T::BACK } else { REWIND }
    }
    /// Minimum forward high-water progress between expiration sweeps, in timestamp ticks.
    ///
    /// Equal to `2^(T::BITS - 1) - 1 - T::LIMIT - back()`. A forward event reaching this distance from the
    /// previous sweep triggers one sweep, even after a much larger jump. Resets restart the sweep schedule.
    pub const fn sweep_period() -> i64 {
        (i64::MAX >> (64 - T::BITS)) - T::LIMIT - Self::back()
    }
    /// Returns `ceil(width * height / 32)`, the minimum number of `u32` exclusion-mask words.
    ///
    /// Origin and tick width do not affect the result. A zero extent returns zero, although a filter rejects
    /// empty ROIs. The full `u16` extent product fits `usize` on the supported 32-bit and 64-bit targets.
    pub const fn mask_len(roi: Roi) -> usize {
        (roi.width as usize * roi.height as usize).div_ceil(32)
    }

    /// Validates `cfg` and borrows caller storage for a filter with zero counts and no prior pixel events.
    ///
    /// The supplied state contents are ignored logically; validity is cleared lazily on the first BAF event.
    /// A fixed BAF starts at its configured threshold, an adaptive BAF at `dt_max`, and a disabled BAF at zero.
    /// Extra buffer entries are allowed. The mutable state borrow and optional shared mask borrow last for
    /// the filter's corresponding lifetimes.
    ///
    /// ```
    /// use unievent_filter_k::{Config, Filter, Roi};
    /// let cfg = Config { roi: Roi { x: 0, y: 0, width: 2, height: 2 }, mask: None, baf: None };
    /// let mut state: [u32; 0] = [];
    /// let filter = Filter::new(cfg, &mut state).unwrap();
    /// assert_eq!(filter.dt(), 0);
    /// assert_eq!(filter.counts().admitted, 0);
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`Error::EmptyRoi`], [`Error::MaskBuffer`], or, with BAF enabled, [`Error::RoiTooLarge`],
    /// [`Error::StateBuffer`], or any error from [`Baf::check`]. Checks occur in that order. On failure, the
    /// storage contents are unchanged and no filter is returned.
    pub fn new(cfg: Config<'m>, state: &'s mut [T]) -> Result<Self, Error> {
        let active = check::<T>(&cfg, state.len())?;
        let mut f = Filter {
            cfg,
            state,
            active,
            counts: Counts::default(),
            clock: None,
            uncertain: Uncertain::Pending,
            dt: 0,
            win: None,
            win_events: 0,
            win_tainted: false,
            taint_next: true,
            hist: [Closed::default(); MAX_HISTORY],
            hist_len: 0,
            epoch: 0,
        };
        f.dt = f.derive();
        Ok(f)
    }

    /// Processes events in slice order and writes their decisions into `keep[..events.len()]`.
    ///
    /// An empty input is a no-op; extra keep entries are untouched. State and counts carry over between calls,
    /// so splitting a slice across calls gives the same results. Input events, including polarity, are unchanged.
    /// With a BAF enabled, clock tracking happens before ROI and mask exclusion. Rejected BAF events still
    /// update their pixel's last tick.
    ///
    /// ```
    /// use unievent_core::EventCD;
    /// use unievent_filter_k::{Config, Filter, Roi};
    /// let cfg = Config { roi: Roi { x: 0, y: 0, width: 1, height: 1 }, mask: None, baf: None };
    /// let mut state: [u16; 0] = [];
    /// let mut filter = Filter::new(cfg, &mut state).unwrap();
    /// let events = [EventCD { x: 0, y: 0, p: 1, t: 0 }, EventCD { x: 1, y: 0, p: 1, t: 1 }];
    /// let mut keep = [false; 3];
    /// filter.run(&events, &mut keep).unwrap();
    /// assert_eq!(keep, [true, false, false]); // Extra output entry is unchanged.
    /// assert!(filter.counts().closes());
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`Error::KeepBuffer`] before processing any event if `keep` is too short. Neither output nor
    /// filter state changes on this error.
    ///
    /// # Panics
    ///
    /// Cumulative counters and adaptive open-window counts use ordinary `u64` addition; overflow panics when
    /// overflow checks are enabled and wraps otherwise. Custom [`Tick`] implementations must obey its contract.
    pub fn run(&mut self, events: &[EventCD], keep: &mut [bool]) -> Result<(), Error> {
        if keep.len() < events.len() {
            return Err(Error::KeepBuffer { need: events.len(), got: keep.len() });
        }
        for (e, k) in events.iter().zip(keep.iter_mut()) {
            *k = self.one(e);
        }
        Ok(())
    }

    /// Records lost input between the last processed event and the next.
    ///
    /// Retains pixel ticks, validity, clock high water, closed adaptive history, current threshold, and counts.
    /// It marks the current adaptive window incomplete and also discards intervening windows through the one
    /// the next event opens. Unsupported outcomes remain uncertain when their threshold reaches before that
    /// next BAF event's timestamp. Calling repeatedly before another event has no further effect.
    pub fn gap(&mut self) {
        self.uncertain = Uncertain::Pending;
        self.win_tainted = true;
        self.taint_next = true;
    }

    /// Starts a new clock epoch after a timestamp restart.
    ///
    /// Forgets the clock high water and open adaptive window, and clears pixel validity on the next BAF event.
    /// Closed adaptive history, current threshold, configuration, and counts survive. The next adaptive window
    /// is partial and discarded. History entries retained from earlier epochs cannot be removed by late events
    /// in this new epoch. Calling this method does not increment [`Counts::undeclared_resets`].
    ///
    /// ```
    /// use unievent_filter_k::{Config, Filter, Roi};
    /// let mut state: [u16; 0] = [];
    /// let mut filter = Filter::new(Config {
    ///     roi: Roi { x: 0, y: 0, width: 1, height: 1 }, mask: None, baf: None,
    /// }, &mut state).unwrap();
    /// filter.reset();
    /// assert_eq!(filter.counts().undeclared_resets, 0);
    /// ```
    pub fn reset(&mut self) {
        self.clock = None;
        self.uncertain = Uncertain::Pending;
        self.win = None;
        self.taint_next = true;
        self.epoch = 0;
    }

    /// Validates and installs a configuration for subsequent events using the same borrowed state buffer.
    ///
    /// A changed ROI, or any change from a configuration whose BAF was disabled, forgets the clock and makes
    /// the next BAF event clear pixel validity. Otherwise ticks and clock are retained, including changes to
    /// mask, support requirement, neighborhood, or window. Closed history survives only when both old and new
    /// windows are adaptive with the same period; shrinking its capacity retains the newest entries. Every
    /// successful change marks the current window incomplete and taints the window occupied by the next
    /// event, then immediately re-derives the threshold. If that event stays in the current window, only that
    /// window is tainted.
    /// Counts always survive. A retained history entry keeps its original active-pixel count. Same-period adaptive
    /// reconfiguration retains the open window index even when a changed ROI clears the clock; it does not start
    /// a new adaptive clock epoch as [`Self::reset`] does.
    ///
    /// # Errors
    ///
    /// Returns the same validation errors, in the same order, as [`Self::new`]. A failure leaves all filter
    /// state and storage unchanged. A configuration requiring more state cannot grow the borrowed buffer.
    ///
    /// ```
    /// use unievent_filter_k::{Config, Error, Filter, Roi};
    /// let cfg = Config { roi: Roi { x: 0, y: 0, width: 1, height: 1 }, mask: None, baf: None };
    /// let mut state: [u16; 0] = [];
    /// let mut filter = Filter::new(cfg, &mut state).unwrap();
    /// let empty = Config { roi: Roi { width: 0, ..cfg.roi }, ..cfg };
    /// assert_eq!(filter.configure(empty), Err(Error::EmptyRoi));
    /// filter.configure(cfg).unwrap();
    /// ```
    pub fn configure(&mut self, cfg: Config<'m>) -> Result<(), Error> {
        self.active = check::<T>(&cfg, self.state.len())?;
        let old = core::mem::replace(&mut self.cfg, cfg);
        if old.roi != cfg.roi || old.baf.is_none() {
            self.clock = None;
            self.uncertain = Uncertain::Pending;
        }
        match (adaptive(&old), adaptive(&cfg)) {
            (Some(p), Some(n)) if p.period == n.period => {
                let (len, h) = (self.hist_len, n.history as usize);
                if len > h {
                    self.hist.copy_within(len - h..len, 0);
                    self.hist_len = h;
                    self.epoch = self.epoch.min(h);
                }
            }
            _ => {
                self.hist_len = 0;
                self.epoch = 0;
                self.win = None;
            }
        }
        self.win_tainted = true;
        self.taint_next = true;
        self.dt = self.derive();
        Ok(())
    }

    /// Returns a copied snapshot of cumulative outcomes since construction, without clearing them.
    pub fn counts(&self) -> Counts {
        self.counts
    }
    /// Returns the currently stored BAF threshold in ticks, or zero with the BAF disabled.
    ///
    /// An adaptive event that opens a later logical window can re-derive this value before its support check,
    /// so this is not a guarantee of the threshold the next event will receive. Reset and gap retain it.
    pub fn dt(&self) -> u32 {
        self.dt
    }
    /// Borrows the retained complete adaptive windows in oldest-to-newest retention order.
    ///
    /// This is empty without an adaptive configuration. Resets can leave entries from earlier clock epochs,
    /// so indices need not be increasing or unique. The slice cannot outlive the shared borrow of the filter;
    /// subsequent processing or configuration may append, remove, trim, or clear entries.
    pub fn history(&self) -> &[Closed] {
        &self.hist[..self.hist_len]
    }

    fn one(&mut self, e: &EventCD) -> bool {
        self.counts.admitted += 1;
        let r = self.cfg.roi;
        let (x, y) = (e.x.wrapping_sub(r.x) as usize, e.y.wrapping_sub(r.y) as usize);
        // Sensor time first, from every admitted event: an excluded event still moves the clock and shows a reset.
        if let Some(b) = self.cfg.baf {
            self.tick(e.t);
            if let Window::Adaptive(a) = b.window {
                self.window(a);
            }
            if let Uncertain::Pending = self.uncertain {
                self.uncertain = Uncertain::From(e.t);
            }
        }
        if x >= r.width as usize || y >= r.height as usize {
            self.counts.outside_roi += 1;
            return false;
        }
        if let Some(m) = self.cfg.mask {
            let i = y * r.width as usize + x;
            if m[i / 32] >> (i % 32) & 1 == 1 {
                self.counts.masked += 1;
                return false;
            }
        }
        let Some(b) = self.cfg.baf else {
            self.counts.kept += 1;
            return true;
        };
        if let Window::Adaptive(a) = b.window {
            // Only events that reach the BAF feed the estimator; one late for its window counts in no window, and
            // the window it belongs to leaves the history.
            let own = e.t.div_euclid(a.period as i64);
            match self.win {
                Some(open) if own < open => self.forget(own),
                _ => self.win_events += 1,
            }
        }
        let (now, dt, pw) = (T::wrap(e.t), self.dt as i64, r.width as usize + 2);
        let i = (y + 1) * pw + x + 1;
        let (ticks, valid) = self.state.split_at_mut(Self::cells(r).unwrap_or(0));
        let near = |j: usize| (valid_at(valid, j) && T::age(now, ticks[j]) <= dt) as u8;
        let mut n = near(i - 1) + near(i + 1) + near(i - pw) + near(i + pw);
        if b.neighbourhood == Neighbourhood::Block {
            n += near(i - pw - 1) + near(i - pw + 1) + near(i + pw - 1) + near(i + pw + 1);
        }
        ticks[i] = now;
        set_valid(valid, i, true);
        if n >= b.min_support {
            self.counts.kept += 1;
            return true;
        }
        match self.uncertain {
            Uncertain::From(g) if (e.t as i128) - (dt as i128) < g as i128 => self.counts.unsupported_uncertain += 1,
            _ => self.counts.unsupported += 1,
        }
        false
    }

    /// Keeps every valid tick readable: the first tick after a clear unsets every validity bit; once per
    /// [`Self::sweep_period`], a tick no later event can count (older than `LIMIT + back` at the new high water, while
    /// every later event is at most `back` before that) loses its bit.
    fn tick(&mut self, t: i64) {
        if let Some(c) = self.clock {
            if (t as i128) < c.hw as i128 - Self::back() as i128 {
                self.counts.undeclared_resets += 1;
                self.reset();
                self.uncertain = Uncertain::From(t);
            }
        }
        let cells = Self::cells(self.cfg.roi).unwrap_or(0);
        let (ticks, valid) = self.state[..Self::state_len(self.cfg.roi).unwrap_or(0)].split_at_mut(cells);
        match self.clock {
            None => {
                valid.fill(T::wrap(0));
                self.clock = Some(Clock { hw: t, swept: t });
            }
            Some(c) if t > c.hw => {
                let mut swept = c.swept;
                if t as i128 - c.swept as i128 >= Self::sweep_period() as i128 {
                    let (hw, step, far) = (T::wrap(c.hw), t as i128 - c.hw as i128, (T::LIMIT + Self::back()) as i128);
                    for (j, s) in ticks.iter().enumerate() {
                        if valid_at(valid, j) && step + T::age(hw, *s) as i128 > far {
                            set_valid(valid, j, false);
                        }
                    }
                    swept = t;
                }
                self.clock = Some(Clock { hw: t, swept });
            }
            Some(_) => {}
        }
    }

    fn window(&mut self, a: Adaptive) {
        let hw = self.clock.map_or(0, |c| c.hw);
        let w = hw.div_euclid(a.period as i64);
        match self.win {
            Some(cur) if w <= cur => {}
            Some(cur) => {
                if !self.win_tainted {
                    self.push(a, Closed { index: cur, events: self.win_events, active: self.active });
                }
                if !self.taint_next {
                    for k in (cur + 1).max(w.saturating_sub(a.history as i64))..w {
                        self.push(a, Closed { index: k, events: 0, active: self.active });
                    }
                }
                self.open(w);
                self.dt = self.derive();
            }
            None => self.open(w),
        }
        if self.taint_next {
            self.win_tainted = true;
            self.taint_next = false;
        }
    }

    fn open(&mut self, w: i64) {
        self.win = Some(w);
        self.win_events = 0;
        self.win_tainted = false;
    }

    /// Removes the window `index` of the current epoch: indices restart with the clock, so an earlier epoch's window
    /// of the same index stays.
    fn forget(&mut self, index: i64) {
        let from = self.hist_len - self.epoch;
        if let Some(j) = self.hist[from..self.hist_len].iter().position(|c| c.index == index) {
            self.hist.copy_within(from + j + 1..self.hist_len, from + j);
            self.hist_len -= 1;
            self.epoch -= 1;
        }
    }

    fn push(&mut self, a: Adaptive, c: Closed) {
        if self.hist_len >= a.history as usize {
            let n = self.hist_len;
            self.hist.copy_within(n + 1 - a.history as usize..n, 0);
            self.hist_len = a.history as usize - 1;
        }
        self.hist[self.hist_len] = c;
        self.hist_len += 1;
        self.epoch = (self.epoch + 1).min(self.hist_len);
    }

    fn derive(&self) -> u32 {
        match self.cfg.baf.map(|b| b.window) {
            None => 0,
            Some(Window::Fixed { dt }) => dt,
            Some(Window::Adaptive(a)) => {
                let per_pixel = |c: &&Closed| (c.events as u128, c.active as u128);
                let quiet = self.history().iter().min_by(|p, q| {
                    let ((pe, pa), (qe, qa)) = (per_pixel(p), per_pixel(q));
                    (pe * qa).cmp(&(qe * pa))
                });
                match quiet {
                    Some(c) if c.events > 0 => (a.k as u64 * c.active / c.events).clamp(a.dt_min as u64, a.dt_max as u64) as u32,
                    _ => a.dt_max,
                }
            }
        }
    }
}

fn valid_at<T: Tick>(valid: &[T], j: usize) -> bool {
    valid[j / T::BITS as usize].bits() >> (j % T::BITS as usize) & 1 == 1
}

fn set_valid<T: Tick>(valid: &mut [T], j: usize, on: bool) {
    let (w, b) = (j / T::BITS as usize, 1u64 << (j % T::BITS as usize));
    let v = valid[w].bits();
    valid[w] = T::wrap((if on { v | b } else { v & !b }) as i64);
}

fn adaptive(cfg: &Config) -> Option<Adaptive> {
    match cfg.baf?.window {
        Window::Adaptive(a) => Some(a),
        Window::Fixed { .. } => None,
    }
}

/// Validates `cfg` against a state buffer of `state` entries; returns the active (unmasked) ROI pixels.
fn check<T: Tick>(cfg: &Config, state: usize) -> Result<u64, Error> {
    let r = cfg.roi;
    if r.width == 0 || r.height == 0 {
        return Err(Error::EmptyRoi);
    }
    let pixels = r.width as u64 * r.height as u64;
    let mut active = pixels;
    if let Some(m) = cfg.mask {
        let need = Filter::<T>::mask_len(r);
        if m.len() < need {
            return Err(Error::MaskBuffer { need, got: m.len() });
        }
        let tail = (pixels % 32) as u32;
        let masked: u64 = m[..need].iter().enumerate().map(|(i, w)| {
            let w = if i + 1 == need && tail != 0 { w & ((1u32 << tail) - 1) } else { *w };
            w.count_ones() as u64
        }).sum();
        active -= masked;
    }
    let Some(b) = cfg.baf else { return Ok(active) };
    let need = Filter::<T>::state_len(r).ok_or(Error::RoiTooLarge)?;
    if state < need {
        return Err(Error::StateBuffer { need, got: state });
    }
    b.check::<T>().map(|_| active)
}

impl Baf {
    /// Validates the support requirement and window for tick-storage type `T`, independently of any ROI.
    ///
    /// This reads only the configuration and has no side effects. It does not check ROI or buffer sizes.
    /// Fixed zero thresholds and adaptive zero minimum/maximum thresholds are accepted.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Support`] first when support is outside the neighborhood's inclusive range. Then
    /// returns [`Error::Adaptive`] for a zero period or scale, history outside `1..=MAX_HISTORY`, or minimum
    /// above maximum. Finally returns [`Error::WindowTooWide`] when fixed `dt` or adaptive `dt_max` exceeds
    /// [`Tick::LIMIT`]. Adaptive period itself is not restricted by that limit.
    ///
    /// ```
    /// use unievent_filter_k::{Baf, Error, Neighbourhood, Window};
    /// let baf = Baf { neighbourhood: Neighbourhood::Cross, min_support: 5,
    ///                 window: Window::Fixed { dt: 10 } };
    /// assert_eq!(baf.check::<u16>(), Err(Error::Support { min_support: 5, neighbours: 4 }));
    /// ```
    pub fn check<T: Tick>(&self) -> Result<(), Error> {
        let neighbours = match self.neighbourhood {
            Neighbourhood::Cross => 4,
            Neighbourhood::Block => 8,
        };
        if self.min_support == 0 || self.min_support > neighbours {
            return Err(Error::Support { min_support: self.min_support, neighbours });
        }
        let widest = match self.window {
            Window::Fixed { dt } => dt,
            Window::Adaptive(a) => {
                if a.period == 0 || a.history == 0 || a.history as usize > MAX_HISTORY || a.k == 0 || a.dt_min > a.dt_max {
                    return Err(Error::Adaptive);
                }
                a.dt_max
            }
        };
        if widest as i64 > T::LIMIT {
            return Err(Error::WindowTooWide { dt: widest, limit: T::LIMIT });
        }
        Ok(())
    }
}

// The largest ROI's state overflows a 32-bit `usize`: sizing reports it instead of wrapping (evaluated by the T0
// builds for thumbv7em and wasm32).
const _: () = assert!(usize::BITS > 32 || Filter::<u16>::state_len(Roi { x: 0, y: 0, width: u16::MAX, height: u16::MAX }).is_none());


impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::EmptyRoi => f.write_str("filter ROI is empty"),
            Self::RoiTooLarge => f.write_str("filter ROI exceeds the target address space"),
            Self::StateBuffer { need, got } => write!(f, "filter state buffer needs {need} entries, got {got}"),
            Self::MaskBuffer { need, got } => write!(f, "filter mask buffer needs {need} words, got {got}"),
            Self::KeepBuffer { need, got } => write!(f, "filter keep buffer needs {need} flags, got {got}"),
            Self::Support { min_support, neighbours } => write!(f, "filter support {min_support} is outside 1..={neighbours}"),
            Self::WindowTooWide { dt, limit } => write!(f, "filter window {dt} exceeds the tick limit {limit}"),
            Self::Adaptive => f.write_str("invalid adaptive filter parameters"),
        }
    }
}
impl core::error::Error for Error {}
