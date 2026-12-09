//! Event Vision SDK core types.
//!
//! - [`Sink`]: the one interface every decoder pushes into (32-pixel CD vectors, triggers, OTHERS words, clock
//!   epochs); every sink states what it does with each.
//! - [`EventCD`], [`Geometry`]: plain event and sensor types.
//! - Loss accounting (taxonomy, decoder counters, ledger) lives in `unievent-evidence`; owned event batches in
//!   `unievent-stream`; clock epochs and host-time mappings in `unievent-clock`.
//! - [`count`]: [`Unit`], [`Certainty`] and the interval [`count::Count`] of invariant I1; [`ids`]: stream, boot and
//!   epoch identifiers and [`ConfigRef`]. These are the T0 vocabulary of `unievent-contract`.
//!
//! `no_std`, no allocation.
#![no_std]
#![forbid(unsafe_op_in_unsafe_fn)]

pub mod count;
pub mod event;
pub mod ids;
pub mod sink;

pub use count::{Certainty, Unit};
pub use event::{EventCD, Geometry, Timestamp};
pub use ids::{BootId, ClockEpochId, ConfigEpochId, ConfigRef, StreamId};
pub use sink::{put_cd, AosBatch, AosInline, CdSpare, CountSink, Each, Excluded, Filled, RowMark, RowRange, RowRanges, Sink, SpareRows, AOS_BATCH};
pub use unievent_clock::{ClockEpoch, Opening};

#[cfg(test)]
extern crate std;

#[cfg(test)]
mod tests {
    use crate::sink::next_id;
    use core::sync::atomic::{AtomicUsize, Ordering::Relaxed};

    /// `CdSpare::ranges` identities come from a counter that refuses at its end instead
    /// of wrapping, so no identity is handed out twice and a stale proof never matches a later spare. Falsifies: "a
    /// range identity can repeat".
    #[test]
    fn today_s1_range_identities_never_wrap() {
        let c = AtomicUsize::new(7);
        let (a, b) = (next_id(&c), next_id(&c));
        assert_eq!((a, b, c.load(Relaxed)), (7, 8, 9), "identities in order");
        let c = AtomicUsize::new(usize::MAX - 1);
        assert_eq!(next_id(&c), usize::MAX - 1, "the last identity");
        let again = std::panic::catch_unwind(|| next_id(&c));
        assert!(again.is_err() && c.load(Relaxed) == usize::MAX, "an exhausted counter handed out {again:?}, then holds {}", c.load(Relaxed));
    }
}
