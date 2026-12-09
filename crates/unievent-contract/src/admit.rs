//! Admission: the rules that span packets, checked in arrival order on a few words of state (T0, no allocation).
//! Admission checks each packet alone first ([`Packet::validate`], which a decoded packet has already met), since an
//! in-process packet reaches it without a wire round trip; then against the borrowed declaration and the packets
//! admitted before it.

use crate::backend::BackendContract;
use crate::record::{ConfigOutcome, Coverage, Packet, Progress, Record};
use crate::wire::WireError;
use core::cmp::Ordering;
use unievent_core::{Certainty, ConfigRef};

/// What admission says about one packet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    /// Admitted. `lost` names the seqs `first..=last` missing just before it: a loss witness in packets (I3), never
    /// an error. `bytes` is what consecutive source extents say about the same losses in bytes; the two witness one
    /// loss and are never added together.
    Admitted { lost: Option<(u64, u64)>, bytes: Option<ByteWitness> },
    /// Not admitted, and the state is unchanged, so its seq counts as lost to the admitted stream.
    Refused(Violation),
}

/// The source bytes between the furthest end of the extents admitted before this `RawPacket` in its boot and its own
/// extent ([`Packet::source_bytes`]); a boot's first extent follows byte 0. A `RawPacket` without an extent holds
/// bytes somewhere past that end, before the next extent that starts at or past it, so that extent gets no `Missing`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ByteWitness {
    /// Bytes `start..end` were read at the acquisition boundary and are in no admitted packet.
    Missing { start: u64, end: u64 },
    /// This extent starts at `start`, before an earlier one ended at `end`: the producer counted bytes twice.
    Overlap { start: u64, end: u64 },
}

/// The rule across packets that a refused packet breaks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Violation {
    /// A packet that breaks the single-packet rules ([`Packet::validate`]): one no decoder accepts.
    Invalid(WireError),
    /// Another stream or boot than the declaration's.
    Source,
    /// A declaration digest other than the linked declaration's ([`BackendContract::digest`]), a counter reading
    /// whose id, cause or unit the declaration does not give, or an Aux channel it does not declare.
    Contract,
    /// CRC coverage other than the declaration's `Integrity` for the packet's kind.
    CrcCoverage,
    /// A seq at or below the last admitted: repeated or reordered. Only a bare heartbeat repeats the last one.
    Behind,
    /// A clock epoch below the current one or opened twice, a tick rate changed inside an epoch, or more Clock
    /// records assumed than the seqs lost before the packet can hold.
    ClockEpoch,
    /// A configuration reference out of transaction order or against an outcome already concluded, more
    /// conclusions assumed than the lost seqs left over from the Clock records can hold, or a `Failed` transaction
    /// that wrote nothing and read nothing back naming a state other than the known one before it.
    Transaction,
    /// A watermark the declaration does not allow (no lateness bound, or another one), a watermark moving back,
    /// data below a published watermark, or a `RawPacket` or `Aux` without a span from a source that declares a
    /// bound.
    Watermark,
    /// A packet after End, or an End committing less than was admitted.
    End,
}

/// The admission state of one stream and boot; a new boot starts a new `Admission`.
#[derive(Clone, Copy, Debug)]
pub struct Admission<'a> {
    declaration: &'a BackendContract<'a>,
    contract: u64,
    /// Last admitted seq (for a bare heartbeat, the last one published).
    seq: u64,
    epoch: u64,
    tick_hz: u32,
    /// The watermark in `epoch`, 0 before any.
    watermark: u64,
    /// The latest transaction and how far it is known to have got.
    config: u64,
    tx: Tx,
    /// Concluded: whether `config` left the configuration confirmed (always known). Otherwise: whether the one
    /// before it was, `None` when a gap hid that conclusion: either reading is admitted, none refused on a guess.
    confirmed: Option<bool>,
    /// Furthest end of the source extents admitted in this boot.
    end: u64,
    /// A `RawPacket` without an extent was admitted, and no extent starting at or past `end` since.
    unplaced: bool,
    ended: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Tx {
    Open,
    /// Under way, or concluded unconfirmed in a gap: its reference read the same either way. A Config record for
    /// it, a confirmed reference after a gap, or the next transaction resolves it.
    OpenOrFaulted,
    Concluded,
}

/// Admission's state between packets, by field: the archive stores it in a `recorder_gap` (see the archive format reference) so that
/// replay resumes after packets the recorder shed, whose verdicts changed it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdmissionState {
    pub seq: u64,
    pub epoch: u64,
    pub tick_hz: u32,
    pub watermark: u64,
    pub config: u64,
    pub tx: TxState,
    pub confirmed: Option<bool>,
    pub end: u64,
    pub unplaced: bool,
    pub ended: bool,
}

/// The rule a stored state breaks against the state before its episode ([`Admission::resume`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unreachable {
    /// The seq goes back, or with no seq passed something other than the transaction moves.
    Seq,
    /// More seqs owned by shed packets than the shed records not witnessed as bare heartbeats, or more witnessed
    /// as bare than records shed.
    Shed,
    /// The epoch goes back, opens more epochs than seqs passed, or changes tick rate or lowers the watermark inside one.
    Epoch,
    /// The transaction goes back, needs more conclusions than the passed seqs left over from the Clock records can
    /// hold, becomes ambiguous with no lost seq left to hide the conclusion, or a concluded one changes its outcome.
    Transaction,
    /// The furthest source byte goes back.
    Bytes,
    /// `ended` cleared, set by no shed packet, or anything moving after End.
    End,
}

impl core::fmt::Display for Unreachable {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Self::Seq => "stored admission sequence cannot follow the preceding state",
            Self::Shed => "stored shed counts contradict the missing packet sequences",
            Self::Epoch => "stored clock epoch cannot follow the preceding state",
            Self::Transaction => "stored configuration transaction cannot follow the preceding state",
            Self::Bytes => "stored source byte position precedes the admitted byte position",
            Self::End => "stored completion state cannot follow the preceding state",
        })
    }
}
impl core::error::Error for Unreachable {}

/// How far the latest transaction is known to have got (`AdmissionState::tx`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TxState {
    Open,
    OpenOrFaulted,
    Concluded,
}

impl<'a> Admission<'a> {
    /// The state after the packets admitted so far.
    pub fn state(&self) -> AdmissionState {
        let tx = match self.tx {
            Tx::Open => TxState::Open,
            Tx::OpenOrFaulted => TxState::OpenOrFaulted,
            Tx::Concluded => TxState::Concluded,
        };
        let s = self;
        AdmissionState { seq: s.seq, epoch: s.epoch, tick_hz: s.tick_hz, watermark: s.watermark, config: s.config, tx, confirmed: s.confirmed, end: s.end, unplaced: s.unplaced, ended: s.ended }
    }

    /// Admission continuing at `state`, the state a recorder stored after an episode that shed `shed` records (any
    /// lane, refused frames and bare heartbeats included), among which `lost` seqs were lost before admission and
    /// `bare` records are witnessed to own no seq (bare heartbeats); else the first necessary condition the step
    /// breaks, and this state stands. The conditions are necessary, not sufficient: a state that passes is one no
    /// rule here excludes. Every seq the episode passes is lost or owned by a shed packet other than the `bare`
    /// ones, so the owned seqs are at most `shed - bare`; each epoch it opens takes an owned or a lost seq (its Clock
    /// record); each conclusion it needs (the current transaction's when it was open and another follows, each one
    /// skipped, and the last one's when it ends concluded) takes another passed seq, a Config record or a lost one, so
    /// a bare heartbeat, a Clock record and a lost seq that hid one carry none; a step that ends in the ambiguity
    /// "under way, or concluded unconfirmed in a gap" without having started in it needs one lost seq more, which
    /// holds the conclusion it hides (inherited ambiguity needs none); with no seq passed only the
    /// transaction can move, and it concludes nothing; the watermark of an epoch, the byte end, a concluded
    /// transaction's outcome and `ended` never go back; after End nothing moves.
    pub fn resume(&self, state: AdmissionState, shed: u64, lost: u64, bare: u64) -> Result<Self, Unreachable> {
        let rule = |ok: bool, e| if ok { Ok(()) } else { Err(e) };
        let now = self.state();
        let passed = state.seq.checked_sub(now.seq).ok_or(Unreachable::Seq)?;
        let owned = passed.checked_sub(lost).ok_or(Unreachable::Seq)?;
        let owners = shed.checked_sub(bare).ok_or(Unreachable::Shed)?;
        rule(owned <= owners, Unreachable::Shed)?;
        rule(!now.ended || state == now, Unreachable::End)?;
        let still = AdmissionState { config: now.config, tx: now.tx, confirmed: now.confirmed, ..state };
        rule(passed > 0 || still == now, Unreachable::Seq)?;
        rule(!state.ended || now.ended || owned > 0, Unreachable::End)?;
        let epochs = state.epoch.checked_sub(now.epoch).ok_or(Unreachable::Epoch)?;
        rule(epochs <= passed && (epochs > 0 || (state.tick_hz == now.tick_hz && state.watermark >= now.watermark)), Unreachable::Epoch)?;
        let txs = state.config.checked_sub(now.config).ok_or(Unreachable::Transaction)?;
        let kept = txs > 0 || now.tx != TxState::Concluded || (state.tx == TxState::Concluded && state.confirmed == now.confirmed);
        // opening a transaction takes no seq of its own; concluding one does, and no seq holds two records
        let ends = state.tx == TxState::Concluded && (txs > 0 || now.tx != TxState::Concluded);
        let conclusions = (txs > 0 && now.tx == TxState::Open) as u64 + txs.saturating_sub(1) + ends as u64;
        rule(conclusions <= passed - epochs && kept, Unreachable::Transaction)?;
        // Ambiguity the step introduces (a transaction under way, or concluded unconfirmed in a gap) is a conclusion
        // only a lost seq can hide, besides the records above; ambiguity carried in from before is kept apart.
        let introduces = state.tx == TxState::OpenOrFaulted && (txs > 0 || now.tx != TxState::OpenOrFaulted);
        rule(!introduces || (lost > 0 && conclusions < passed - epochs), Unreachable::Transaction)?;
        rule(state.end >= now.end, Unreachable::Bytes)?;
        let tx = match state.tx {
            TxState::Open => Tx::Open,
            TxState::OpenOrFaulted => Tx::OpenOrFaulted,
            TxState::Concluded => Tx::Concluded,
        };
        let AdmissionState { seq, epoch, tick_hz, watermark, config, tx: _, confirmed, end, unplaced, ended } = state;
        Ok(Admission { seq, epoch, tick_hz, watermark, config, tx, confirmed, end, unplaced, ended, ..*self })
    }

    pub fn new(declaration: &'a BackendContract<'a>) -> Self {
        Admission {
            declaration,
            contract: declaration.digest(),
            seq: 0,
            epoch: 0,
            tick_hz: 0,
            watermark: 0,
            config: 0,
            tx: Tx::Concluded,
            confirmed: Some(false),
            end: 0,
            unplaced: false,
            ended: false,
        }
    }

    /// Judges the next packet in arrival order; only an admitted packet changes the state.
    pub fn admit(&mut self, p: &Packet) -> Verdict {
        match self.next(p) {
            Ok((next, verdict)) => {
                *self = next;
                verdict
            }
            Err(v) => Verdict::Refused(v),
        }
    }

    fn next(&self, p: &Packet) -> Result<(Self, Verdict), Violation> {
        use Violation::*;
        let rule = |ok: bool, v| if ok { Ok(()) } else { Err(v) };
        let d = self.declaration;
        let mut s = *self;
        p.validate().map_err(Invalid)?;
        rule(!self.ended, End)?;
        rule(p.stream == d.identity.stream && p.boot == d.identity.boot, Source)?;
        rule(p.contract == self.contract, Contract)?;
        for e in p.evidence.iter() {
            let declared = d.observation.counters.iter().any(|c| (c.id, c.cause, c.unit) == (e.counter, e.cause, e.unit));
            rule(declared, Contract)?;
        }
        if let Record::Aux { channel, .. } = p.record {
            rule(d.acquisition.aux.iter().any(|a| a.id == channel), Contract)?;
        }
        let coverage = match p.record {
            Record::RawPacket(_) => d.integrity.raw,
            Record::Decoded(_) => d.integrity.decoded,
            _ => Coverage::Packet,
        };
        rule(p.coverage == coverage, CrcCoverage)?;

        // A bare heartbeat names the last seq published, every other packet the next one.
        let bare = p.is_bare_heartbeat();
        let expected = if bare { self.seq } else { self.seq.saturating_add(1) };
        rule(p.seq >= expected && (bare || p.seq > self.seq), Behind)?;
        let lost = (p.seq > expected).then(|| (self.seq + 1, if bare { p.seq } else { p.seq - 1 }));
        s.seq = p.seq;
        // Each lost seq hides at most one record: first the Clock records the packet assumes, then the conclusions.
        let mut spare = p.seq - expected;

        let epoch = p.clock_epoch.0;
        let opens = matches!(p.record, Record::Clock { .. });
        if epoch == self.epoch {
            rule(!opens && p.tick_hz == self.tick_hz, ClockEpoch)?;
        } else {
            rule(epoch > self.epoch, ClockEpoch)?;
            // The Clock records of the epochs it skips, and of its own unless it is one.
            let hidden = epoch - self.epoch - opens as u64;
            rule(hidden <= spare, ClockEpoch)?;
            spare -= hidden;
            (s.epoch, s.tick_hz, s.watermark) = (epoch, p.tick_hz, 0);
        }

        let (t, confirmed) = match p.config {
            ConfigRef::Confirmed(t) => (t.0, true),
            ConfigRef::Transition(t) => (t.0, false),
        };
        let concludes = matches!(p.record, Record::Config(_));
        rule(t >= self.config, Transaction)?;
        let current = t == self.config;
        // A confirmed reference outside a Config record assumes t's conclusion.
        let assumed = (confirmed && !concludes) as u64;
        let hidden = match self.tx {
            // Concluded once; afterwards referenced in the state it left.
            Tx::Concluded if current => {
                rule(!concludes && Some(confirmed) == self.confirmed, Transaction)?;
                0
            }
            _ if current => assumed,
            // The current one's conclusion if it is surely under way, one for each skipped, and t's if assumed.
            tx => ((tx == Tx::Open) as u64).saturating_add(t - self.config - 1).saturating_add(assumed),
        };
        rule(hidden <= spare, Transaction)?;
        spare -= hidden;
        // Whether the configuration before t was confirmed: known when t follows a conclusion no gap could hide.
        let before = match self.tx {
            _ if current => self.confirmed,
            _ if t != self.config + 1 => None,
            Tx::Concluded => self.confirmed,
            // Under way, it would need one more lost seq to conclude: so it concluded unconfirmed.
            Tx::OpenOrFaulted if spare == 0 => Some(false),
            _ => None,
        };
        if let Record::Config(c) = p.record {
            // Failed without a read-back, having written nothing, leaves the state before it. (Having written
            // something, the decoder has held it unconfirmed.)
            if c.outcome == ConfigOutcome::Failed && c.confidence != Certainty::Exact && c.attempted.is_empty() {
                rule(before.map_or(true, |b| b == confirmed), Transaction)?;
            }
        }
        s.config = t;
        (s.tx, s.confirmed) = if concludes || confirmed {
            (Tx::Concluded, Some(confirmed))
        } else if current && self.tx == Tx::Concluded {
            (Tx::Concluded, Some(false))
        } else if spare > 0 || (current && self.tx == Tx::OpenOrFaulted) {
            (Tx::OpenOrFaulted, before)
        } else {
            (Tx::Open, before)
        };

        let bound = d.clock.lateness;
        let low = match p.record {
            Record::Progress(Progress::Watermark { tick, lateness }) => {
                rule(bound == Some(lateness) && tick >= s.watermark, Watermark)?;
                s.watermark = tick;
                None
            }
            // Admission sees these ticks only through the span, so a source that promises watermarks gives one.
            Record::RawPacket(_) | Record::Aux { .. } => {
                rule(bound.is_none() || p.ticks.is_some(), Watermark)?;
                p.ticks.map(|(lo, _)| lo)
            }
            // Judged by their own ticks: a span need only contain them.
            Record::Decoded(e) => e.iter().map(|ev| ev.t as u64).min(),
            Record::Trigger(e) => e.iter().map(|tr| tr.t).min(),
            _ => None,
        };
        rule(low.map_or(true, |lo| lo >= s.watermark), Watermark)?;

        if let Record::End { last_committed_seq, .. } = p.record {
            rule(last_committed_seq >= self.seq, End)?;
            s.ended = true;
        }

        let mut bytes = None;
        if let Record::RawPacket(_) = p.record {
            match p.source_bytes() {
                None => s.unplaced = true,
                Some(r) => {
                    bytes = match r.start.cmp(&self.end) {
                        Ordering::Less => Some(ByteWitness::Overlap { start: r.start, end: self.end }),
                        Ordering::Equal => None,
                        Ordering::Greater => (!self.unplaced).then_some(ByteWitness::Missing { start: self.end, end: r.start }),
                    };
                    // An overlap neither moves the end back nor places the unplaced bytes, so `Missing` names only
                    // bytes no admitted packet can hold.
                    s.unplaced &= r.start < self.end;
                    s.end = self.end.max(r.end);
                }
            }
        }
        Ok((s, Verdict::Admitted { lost, bytes }))
    }
}


impl core::fmt::Display for Violation {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Invalid(e) => write!(f, "invalid packet: {e}"),
            Self::Source => f.write_str("packet stream or boot differs from the declaration"),
            Self::Contract => f.write_str("packet contradicts its backend declaration"),
            Self::CrcCoverage => f.write_str("packet CRC coverage differs from the declaration"),
            Self::Behind => f.write_str("packet sequence is repeated or behind the admitted sequence"),
            Self::ClockEpoch => f.write_str("packet clock epoch is inconsistent with the admitted stream"),
            Self::Transaction => f.write_str("configuration transaction is inconsistent with the admitted stream"),
            Self::Watermark => f.write_str("packet violates the declared watermark"),
            Self::End => f.write_str("packet follows End or commits less than the admitted sequence"),
        }
    }
}
impl core::error::Error for Violation {
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
        match self { Self::Invalid(e) => Some(e), _ => None }
    }
}
