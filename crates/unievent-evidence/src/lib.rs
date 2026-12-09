//! Event Vision SDK evidence: what was lost, where, why, and how sure (invariants I1 and I3).
//!
//! - [`taxonomy`] (`no_std`, no allocation): [`Stage`], [`Cause`] and the [`DecodeCounters`] decoders keep.
//! - [`ledger`] (feature `alloc`): the [`LossLedger`] of incidents. A witness (a receiver counter, a sequence gap, a
//!   hole in sensor time, a decoder violation) carries its spans in the correlation domains it can place (source
//!   sequence, ticks of a clock epoch, poll interval of one poller) and joins an incident only when their spans
//!   overlap in the first domain both carry in one scope. A witness bounds only the events in its own windows: neither
//!   overlapping nor equal windows make one population. Witnesses are apart only when they share a domain in one scope
//!   and are disjoint there; those not apart may share events, so their incidents are marked as possibly overlapping
//!   and total as an interval, never a sum, and a total counts unique source events. Incidents have identity within an
//!   acquisition ([`AcquisitionId`]), so branch views that share history are combined by reference
//!   ([`LossLedger::union`]), never re-added. Two acquisitions stay apart only under two ids: a durable id (a
//!   recording's, below 2^63) names one acquisition, the caller's to guarantee; without one, the id is minted (distinct,
//!   not stable), and no caller can name a minted id ([`AcquisitionId::durable`]). An id reused for two recordings
//!   makes them one acquisition: their union merges incidents of equal id and contents into one, so equal losses of
//!   the two count once, and refuses unequal ones as a conflict.
//!   A boundary the receiver cannot vouch for is a [`Cause::CoverageGap`]: an unknown missing population. An
//!   initial gap explicitly declared in its observed host interval is [`Cause::DeclaredStartupGap`], still with
//!   unknown event loss. An
//!   aggregating stage names its input with spans and reads its [`Coverage`]: the incidents inside it or unplaced.
#![no_std]
#![forbid(unsafe_code)]

#[cfg(feature = "alloc")]
extern crate alloc;
#[cfg(feature = "std")]
extern crate std;

pub mod taxonomy;
#[cfg(feature = "alloc")]
pub mod ledger;

pub use taxonomy::{Cause, DecodeCounters, Stage};
pub use unievent_core::count::{Certainty, Count, Unit};
#[cfg(feature = "alloc")]
pub use ledger::{AcquisitionId, BranchId, Coverage, Declaration, Incident, IncidentId, LedgerState, LossLedger, LossRecord, Note, PollerId, ReservedAcquisition, RestoreError, Scoped, Site, Spans, Witness};
