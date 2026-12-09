//! The portable session records. Each borrows its bytes; [`Packet::encode`] and [`Packet::decode`] carry them on
//! the wire. Rust layout is not the wire format: `CONTRACT.md` is.

use core::fmt;
use unievent_core::count::Count;
use unievent_core::{BootId, Certainty, ClockEpochId, ConfigRef, EventCD, StreamId, Unit};

/// One packet: the header every record kind shares, the evidence read with it, its extensions, and the record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Packet<'a> {
    pub stream: StreamId,
    pub boot: BootId,
    /// [`BackendContract::digest`](crate::BackendContract::digest) of the declaration the producer was built with,
    /// so admission refuses a producer whose declaration differs from the one the host links.
    pub contract: u64,
    /// Position in the stream, counted from 1; it is the barrier of a control record. Only a bare heartbeat (no
    /// counter entries, no extensions) repeats the last number published (0 before any), so losing one opens no
    /// sequence gap; every packet that carries anything else takes the next number, so its loss shows.
    pub seq: u64,
    /// The clock epoch of `ticks`; 0 exactly when `tick_hz` is 0. A `Clock` record opens the epoch it names here.
    pub clock_epoch: ClockEpochId,
    /// Ticks per second in `clock_epoch`; 0 when the source has no clock.
    pub tick_hz: u32,
    /// First and last tick the payload covers, inclusive; every event and trigger tick of the record lies inside.
    /// Ticks are raw sensor ticks with wraps counted in, one unsigned domain for the header and every record, so the
    /// raw value and the wrap count both follow from the epoch's `wrap_bits` (I4). Optional, so a producer that
    /// streams its payload need not know the last tick when it writes the header; a source that declares a lateness
    /// bound gives it on every `RawPacket` and `Aux`, whose ticks admission cannot otherwise see.
    pub ticks: Option<(u64, u64)>,
    /// The configuration this data was acquired under. On a `Config` record: the transaction it concludes and the
    /// state it leaves (see [`ConfigOutcome`]).
    pub config: ConfigRef,
    pub coverage: Coverage,
    pub evidence: Entries<'a, Evidence>,
    pub extensions: Extensions<'a>,
    pub record: Record<'a>,
}

/// What the packet CRC-32C covers. New encoders require `Packet`; legacy wire v1.0 RawPacket and Decoded
/// records may still decode as `Header` and be admitted against their original declaration.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Coverage {
    Header,
    Packet,
}

/// Data records first, then control records (`Config` on), whose `seq` is a barrier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Record<'a> {
    /// Original bytes at the backend's acquisition boundary, in its declared format, before decoding (I8).
    RawPacket(&'a [u8]),
    /// Events derived from raw data; `t` is the raw tick in the packet's clock epoch, never negative (u64 on the
    /// wire, converted checked).
    Decoded(Entries<'a, EventCD>),
    /// External trigger edges from a source that decodes; in a `RawPacket` stream they stay in the raw words.
    Trigger(Entries<'a, Trigger>),
    /// Bytes of an auxiliary channel the backend declares (IMU, monitoring), on the packet's clock (I7).
    Aux { channel: u16, data: &'a [u8] },
    Config(Config<'a>),
    /// Opens the packet's `clock_epoch`. Raw ticks wrap at `2^wrap_bits` (1 to 64).
    Clock { wrap_bits: u8, reason: ClockReason },
    Progress(Progress),
    /// The source stopped in order: it handed every packet up to `last_committed_seq` to its transport, and `tail`
    /// says whether anything after it may have been lost, without relying on a later packet (I2). Only the source
    /// writes it; a supervisor that sees the source die records that at T1 under its own identity.
    End { last_committed_seq: u64, tail: StreamTail },
}

/// Why a source opens a clock epoch. v1.0 did not carry this field and decodes as `Unknown`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ClockReason {
    Unknown = 0,
    Declared = 1,
    Reset = 2,
    Restart = 3,
}

/// An external trigger edge.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Trigger {
    /// Raw tick in the packet's clock epoch.
    pub t: u64,
    pub id: u8,
    /// Rising edge.
    pub value: bool,
}

/// A configuration transition (I5). The four value sets are canonical encoded configurations, opaque here: what
/// was asked, what the device accepted, what was written, and what was observed in effect.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config<'a> {
    pub requested: &'a [u8],
    pub validated: &'a [u8],
    pub attempted: &'a [u8],
    /// Empty when the outcome is `EffectiveUnknown`.
    pub effective: &'a [u8],
    pub outcome: ConfigOutcome,
    /// How `effective` was observed: `Exact` read back, `Bounded` inferred by a declared method, `Unknown` exactly
    /// when the outcome is `EffectiveUnknown`.
    pub confidence: Certainty,
}

/// The state a transaction leaves: `Committed` confirms; `PartiallyApplied` and `EffectiveUnknown` leave the device
/// unconfirmed (faulted); `Failed` confirms only a state known unchanged or verified restored.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ConfigOutcome {
    /// The change is in effect.
    Committed,
    /// Part of the change stayed in effect and was not rolled back.
    PartiallyApplied,
    /// The change is not in effect: refused, or rolled back. It confirms when the effective values were read back
    /// (`Exact`), or when nothing was written (`attempted` empty) and the configuration before it was confirmed;
    /// otherwise it leaves the device unconfirmed.
    Failed,
    EffectiveUnknown,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Progress {
    /// Liveness. Bare (no counter entries, no extensions), its `seq` is the last one published; with counter readings
    /// it takes the next seq like any packet. It never says the sensor had nothing more.
    Heartbeat,
    /// Every data packet covering a tick below `tick` (in the packet's clock epoch, which it requires) has been
    /// published: events and triggers by their ticks, `RawPacket` and `Aux` by their span. On the backend's declared
    /// lateness bound of `lateness` ticks (0: published in tick order).
    Watermark { tick: u64, lateness: u64 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StreamTail {
    Complete,
    /// What may have been lost after the last committed packet.
    Uncertain(Count),
}

/// One counter reading (I1, I3). Readings are cumulative since the boot began, so a lost packet loses no count. The
/// producer keeps the total: it adds each read of a counter that clears on read, and the difference between
/// successive reads (modulo `2^bits`) of a narrower counter that does not.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Evidence {
    /// The id of the counter in the backend's `Observation::counters`; ascending within a packet, never 0.
    pub counter: u16,
    /// Copies of the declared cause code and unit, so a reader without the declaration still accounts by cause in
    /// the native unit. Never 0; see [`crate::cause`].
    pub cause: u16,
    pub unit: Unit,
    /// The cumulative reading; `None` when the counter could not be read, a coverage gap and never zero.
    pub value: Option<u64>,
    /// Since this counter's previous published reading, the hardware counter stopped at its maximum at least once
    /// (unpublished polls included): the increase is a lower bound.
    pub saturated: bool,
    /// Since this counter's previous published reading, it may have wrapped uncounted: the increase is known only
    /// modulo `2^bits`. A lost reading shows as a seq gap, so a reader knows when these flags are unknown.
    pub wrapped: bool,
}

/// A header extension. Unknown optional extensions are kept and skipped; an unknown critical one fails decode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Extension<'a> {
    /// Never 0; v1 defines [`Extension::SOURCE_OFFSET`].
    pub kind: u16,
    /// A reader that does not know `kind` must refuse the packet.
    pub critical: bool,
    pub body: &'a [u8],
}

impl Extension<'_> {
    /// Optional, `RawPacket` only, 8-byte body: the offset (u64) of the payload's first byte in the byte stream at
    /// the acquisition boundary, counted from the start of the boot by the producer that reads that boundary. The
    /// payload spans `[offset, offset + payload_len)`, so two packets size the bytes lost between them.
    pub const SOURCE_OFFSET: u16 = 1;
}

/// A packet's extensions: the slice an encoder was given, or the validated wire bytes a decoder borrowed.
#[derive(Clone, Copy)]
pub struct Extensions<'a>(pub(crate) Repr<'a, Extension<'a>>);

impl<'a> From<&'a [Extension<'a>]> for Extensions<'a> {
    fn from(s: &'a [Extension<'a>]) -> Self {
        Extensions(Repr::Slice(s))
    }
}

impl<'a> Extensions<'a> {
    pub const NONE: Extensions<'static> = Extensions(Repr::Slice(&[]));

    /// Extensions in their wire form, borrowed: what a producer that lends its packets keeps in its own memory, since
    /// an [`Extension`] borrows a body the producer would otherwise have to lend apart. `None` unless `wire` is a run
    /// of whole, well-formed extensions ([`Extensions::source_offset`] writes one).
    pub fn wire(wire: &'a [u8]) -> Option<Self> {
        crate::wire::extensions_ok(wire).then_some(Extensions(Repr::Wire(wire)))
    }

    /// The wire form of one [`Extension::SOURCE_OFFSET`] at `offset`, for [`Extensions::wire`].
    pub fn source_offset(offset: u64) -> [u8; 16] {
        crate::wire::source_offset_wire(offset)
    }

    pub fn iter(&self) -> impl Iterator<Item = Extension<'a>> + 'a {
        let (s, mut w): (&'a [Extension<'a>], &'a [u8]) = match self.0 {
            Repr::Slice(s) => (s, &[]),
            Repr::Wire(w) => (&[], w),
        };
        s.iter().copied().chain(core::iter::from_fn(move || {
            let (e, rest) = crate::wire::next_extension(w)?;
            w = rest;
            Some(e)
        }))
    }
    pub fn is_empty(&self) -> bool {
        self.iter().next().is_none()
    }
}

impl PartialEq for Extensions<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.iter().eq(other.iter())
    }
}

impl Eq for Extensions<'_> {}

impl fmt::Debug for Extensions<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
}

impl Packet<'_> {
    /// The source bytes a `RawPacket` holds, from its [`Extension::SOURCE_OFFSET`]: `offset..offset + payload_len`.
    pub fn source_bytes(&self) -> Option<core::ops::Range<u64>> {
        let Record::RawPacket(b) = self.record else { return None };
        let e = self.extensions.iter().find(|e| e.kind == Extension::SOURCE_OFFSET)?;
        let start = u64::from_le_bytes(e.body.try_into().ok()?);
        Some(start..start.checked_add(b.len() as u64)?)
    }

    /// A heartbeat that carries nothing else: the one packet that repeats the last seq.
    pub(crate) fn is_bare_heartbeat(&self) -> bool {
        self.record == Record::Progress(Progress::Heartbeat) && self.evidence.is_empty() && self.extensions.is_empty()
    }
}

/// A run of fixed-size entries: the slice an encoder was given, or the validated wire bytes a decoder borrowed.
#[derive(Clone, Copy)]
pub struct Entries<'a, T>(pub(crate) Repr<'a, T>);

#[derive(Clone, Copy)]
pub(crate) enum Repr<'a, T> {
    Slice(&'a [T]),
    Wire(&'a [u8]),
}

impl<'a, T> From<&'a [T]> for Entries<'a, T> {
    fn from(s: &'a [T]) -> Self {
        Entries(Repr::Slice(s))
    }
}

impl<'a, T: crate::wire::Entry> Entries<'a, T> {
    pub fn len(&self) -> usize {
        match self.0 {
            Repr::Slice(s) => s.len(),
            Repr::Wire(w) => w.len() / crate::wire::ENTRY,
        }
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub fn iter(&self) -> impl Iterator<Item = T> + 'a {
        let (s, w): (&'a [T], &'a [u8]) = match self.0 {
            Repr::Slice(s) => (s, &[]),
            Repr::Wire(w) => (&[], w),
        };
        s.iter().copied().chain(w.chunks_exact(crate::wire::ENTRY).filter_map(T::read))
    }
}

impl<T: crate::wire::Entry + PartialEq> PartialEq for Entries<'_, T> {
    fn eq(&self, other: &Self) -> bool {
        self.len() == other.len() && self.iter().eq(other.iter())
    }
}

impl<T: crate::wire::Entry + Eq> Eq for Entries<'_, T> {}

impl<T: crate::wire::Entry + fmt::Debug> fmt::Debug for Entries<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
}
