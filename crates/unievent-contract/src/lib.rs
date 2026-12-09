//! The Event Vision SDK session contract (T0: `no_std`, no allocation). Every source, whether a Linux board, a
//! microcontroller, FPGA fabric or a file, publishes the same records and declares itself the same way:
//!
//! - [`Packet`] and [`Record`]: `RawPacket`, `Decoded`, [`Trigger`], `Aux`, [`Config`], `Clock`, [`Progress`],
//!   `End`, each with the [`Evidence`] read alongside it and its [`Extensions`]. Records borrow their bytes.
//! - [`BackendContract`]: what a source is, where it acquires, what it can observe, and how it keeps time, takes
//!   configuration and protects its packets. It builds as a `static` from static slices.
//! - Wire format v1 (draft, not frozen): [`Packet::encode`] into a caller buffer and [`Packet::decode`] as a
//!   zero-copy view; [`Packet::validate`] holds a packet built in memory to the same single-packet rules. `CONTRACT.md`
//!   holds the byte table.
//! - [`Admission`]: the rules that span packets against the declaration (sequence and byte gaps as loss witnesses,
//!   epoch and transaction order, watermarks, End, declared counters, channels and CRC coverage), one
//!   [`Admission::admit`] call per packet in arrival order, each decoded or validated first.
#![no_std]
#![deny(unsafe_code)]

mod admit;
mod backend;
mod crc;

pub use crc::crc32c;
mod record;
mod wire;

pub use admit::{Admission, AdmissionState, ByteWitness, TxState, Unreachable, Verdict, Violation};
pub use backend::{
    fnv1a, Acquisition, Apply, AuxChannel, BackendContract, Boundary, ClockContract, Counter, Facility, Identity, Integrity,
    Observation, Preservation, Resources,
};
pub use record::{
    ClockReason, Config, ConfigOutcome, Coverage, Entries, Evidence, Extension, Extensions, Packet, Progress, Record, StreamTail, Trigger,
};
pub use wire::WireError;
/// Compatibility name for the source's end-of-stream status.
#[deprecated(since = "1.0.0", note = "use StreamTail; session lane completion is unievent_session::Tail")]
pub use record::StreamTail as Tail;

/// Cause codes of counters (`Counter::cause`, `Evidence::cause`). 1 to 0x7FFF: this registry, which every backend
/// shares so consumers recognise a cause across backends; it grows without a wire version change. 0x8000 to 0xFFFF:
/// backend-local, meaning given by the counter's declaration. 0 is never valid.
pub mod cause {
    /// A receiver dropped data (CSI-2 discard counters).
    pub const RECEIVER_DISCARD: u16 = 1;
    /// A bounded queue or FIFO was full.
    pub const QUEUE_OVERFLOW: u16 = 2;
    /// Units missing from a receiver's own sequence numbers.
    pub const SEQUENCE_GAP: u16 = 3;
    /// Reserved: a buffer without its end-of-frame marker; no current backend publishes this cause.
    pub const MISSING_FRAME_MARKER: u16 = 4;
    /// Reserved: a buffer the driver flagged as errored; no current backend publishes this cause.
    pub const BUFFER_ERROR: u16 = 5;
    /// Reserved: units corrupted on a link (CRC, parity or framing error).
    pub const LINK_ERROR: u16 = 6;
    /// Reserved: removed on purpose by a declared filter; no current backend publishes this cause.
    pub const FILTERED: u16 = 7;
    /// A producer's decoder lost its time base before the bytes of the packet where this reading rises (a gap it
    /// saw, a frame cut or dropped): a consumer decoding the packets' bytes clears its own time base there
    /// (`Evt21Decoder::gap`), so no word after it is placed at a time from before. Unit: the boundaries counted.
    pub const DISCONTINUITY: u16 = 8;
    /// As [`DISCONTINUITY`], for a boundary the producer could not vouch for: a consumer places the words before the
    /// next time reference only where the producer could (`Evt21Decoder::possible_gap`).
    pub const POSSIBLE_DISCONTINUITY: u16 = 9;
    /// Bytes the producer received at its acquisition boundary and did not publish, that may be data: possibly lost.
    pub const WITHHELD: u16 = 10;
    /// Drops intentionally planted by a synthetic source for testing.
    pub const PLANTED_DROP: u16 = 11;
    /// Whether a cause belongs to the shared registry or the backend-local range. Reserved shared causes remain
    /// registered; unused shared numbers are refused by packet validation and backend declaration checks.
    pub const fn registered(code: u16) -> bool {
        (code >= RECEIVER_DISCARD && code <= PLANTED_DROP) || code >= LOCAL
    }
    /// The first backend-local code.
    pub const LOCAL: u16 = 0x8000;
}
