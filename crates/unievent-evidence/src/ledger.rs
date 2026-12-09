//! The ledger of incidents (I1, I3). Every event a stage receives is delivered or stands in an incident with its
//! stage and cause. An incident has an identity ([`IncidentId`], numbered by the branch that opened it within its
//! acquisition) and one or more witnesses, each with its native counts and its [`Spans`]. A witness bounds the events
//! inside its own windows and nothing more: equal windows are not one population. Two witnesses hold no event in
//! common only when they share a domain in one scope and their windows are disjoint there ([`Spans::disjoint`]), for
//! data set aside as for data missing. Spans relate only within one acquisition, so independent histories never meet.
//!
//! Records without spans ([`LossLedger::record`]) are per-cause aggregates: repeated records of one stage and cause
//! in one branch add into one incident, which keeps the ledger's size independent of the run's length. Records with
//! spans ([`LossLedger::witness`]) follow I3's join rule. Branches: [`LossLedger::branch`] starts a branch view that
//! references every incident before it and numbers its own; [`LossLedger::union`] combines views by identity.

use crate::taxonomy::{Cause, DecodeCounters, Stage};
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::cmp::Reverse;
use core::fmt::Write;
use core::sync::atomic::{AtomicU64, Ordering};
use unievent_core::count::{Count, Unit};
use unievent_core::ids::{BootId, ClockEpochId, StreamId};

static NEXT: AtomicU64 = AtomicU64::new(1);

/// One branch of processing. 0 is the trunk (capture and decode).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BranchId(pub u32);

/// One acquisition: a capture or recording with its own history. Its incidents and its correlation scopes (sequence
/// streams, clock epochs, pollers) are its own: equal scopes of two acquisitions never relate, and their incidents are
/// never one loss. Below 2^63 an id is the caller's durable identity (a recording's), which must name one acquisition;
/// at or above it, one minted in this process ([`AcquisitionId::mint`]). Content is never an identity. The two
/// constructors are the only ones, so no caller can name an id in the minted range.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct AcquisitionId(u64);

/// A caller's id in the minted range `[2^63, 2^64)`: durable ids lie in `[0, 2^63)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReservedAcquisition(pub u64);

impl core::fmt::Display for ReservedAcquisition {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "acquisition id {} lies in the minted range [2^63, 2^64); a durable id lies in [0, 2^63)", self.0)
    }
}

impl core::error::Error for ReservedAcquisition {}

#[cfg(test)]
mod persistence_ownership_tests {
    use super::*;

    #[test]
    fn verified_empty_declaration_requires_exact_zero() {
        let base = LossRecord { stage: Stage::Capture, cause: Cause::VerifiedEmptyTail,
            frames: 0, packets: 0, words: 0, bytes: 8,
            events: Count::exact(Unit::Events, 0), first_offset: None };
        let check = |record| {
            let mut ledger = LossLedger::new();
            let id = ledger.witness(record, Spans::default());
            ledger.declare(id, Declaration::StoppingBytes { max_bytes: 8 })
        };
        assert!(check(base));
        for invalid in [
            LossRecord { events: Count::at_least(Unit::Events, 0), ..base },
            LossRecord { events: Count::exact(Unit::Events, 1), ..base },
            LossRecord { frames: 1, ..base }, LossRecord { packets: 1, ..base },
            LossRecord { words: 1, ..base }, LossRecord { bytes: 9, ..base },
            LossRecord { first_offset: Some(0), ..base }, LossRecord { stage: Stage::Decode, ..base },
        ] { assert!(!check(invalid), "invalid empty-tail declaration accepted: {invalid:?}"); }
        assert!(!check(LossRecord { stage: Stage::Decode, cause: Cause::MarkerUnresolved,
            events: Count::at_least(Unit::Events, 0), ..base }), "unproven legacy stopping bytes were declared clean");
    }

    #[test]
    fn dropped_column_is_a_declared_loss_of_zero_events() {
        let mut ledger = LossLedger::new();
        let label = ledger.drop_column(Stage::Decode, "label", 4, 5, 5).expect("DROPPED_COLUMN_IS_DECLARED");
        let extra = ledger.drop_column(Stage::Decode, "extra", 5, 5, 9).expect("DROPPED_COLUMN_IS_DECLARED");
        assert_ne!(label, extra, "DROPPED_COLUMNS_STAY_APART");
        assert!(ledger.is_clean_except_declared() && !ledger.is_clean(), "DROPPED_COLUMN_CLEAN_EXCEPT_DECLARED");
        assert_eq!(ledger.events_lost(), Count::exact(Unit::Events, 0), "DROPPED_COLUMN_LOSES_NO_EVENT");
        assert!(ledger.anomalies().is_empty());
        assert_eq!(ledger.declaration_records()[0].1, Declaration::DroppedColumn { name: "label".into(), index: 4, rows: 5, bytes: 5 });
        let restored = LossLedger::restore_with_declarations(ledger.acquisition(), ledger.branch_id(), ledger.next_number(), ledger.incidents().to_vec(),
            ledger.anomaly_records().to_vec(), ledger.partition_records().to_vec(), ledger.declaration_records().to_vec()).unwrap();
        assert_eq!(restored, ledger);
        let base = LossRecord { stage: Stage::Decode, cause: Cause::DroppedColumn, frames: 0, packets: 0, words: 5, bytes: 5,
            events: Count::exact(Unit::Events, 0), first_offset: None };
        let check = |record| {
            let mut l = LossLedger::new();
            let id = l.witness(record, Spans::default());
            l.declare(id, Declaration::DroppedColumn { name: "label".into(), index: 4, rows: 5, bytes: 5 })
        };
        assert!(check(base));
        for invalid in [
            LossRecord { events: Count::exact(Unit::Events, 1), ..base }, LossRecord { events: Count::at_least(Unit::Events, 0), ..base },
            LossRecord { words: 4, ..base }, LossRecord { bytes: 6, ..base }, LossRecord { bytes: 4, ..base },
            LossRecord { frames: 1, ..base }, LossRecord { packets: 1, ..base }, LossRecord { first_offset: Some(0), ..base },
            LossRecord { stage: Stage::Io, ..base }, LossRecord { cause: Cause::Unknown, ..base },
        ] { assert!(!check(invalid), "DROPPED_COLUMN_DECLARATION_IS_EXACT: {invalid:?}"); }
        ledger.record(Stage::Decode, Cause::DroppedColumn, 1, 1, Count::exact(Unit::Events, 0), None);
        assert!(!ledger.is_clean_except_declared(), "a grown dropped column loses its declaration");
    }

    #[test]
    fn anomaly_names_live_only_as_long_as_their_ledgers() {
        let name: Arc<str> = Arc::from("request-specific owned anomaly");
        let weak = Arc::downgrade(&name);
        let mut ledger = LossLedger::new();
        ledger.anomaly(Stage::Decode, name.clone(), 1);
        drop(name);
        let other = ledger.clone();
        drop(ledger);
        assert!(weak.upgrade().is_some());
        drop(other);
        assert!(weak.upgrade().is_none());
    }
}

impl AcquisitionId {
    /// An id never given before in this process, and never a durable one: distinct, not stable.
    pub fn mint() -> Self {
        Self(1 << 63 | NEXT.fetch_add(1, Ordering::Relaxed))
    }

    /// Restore a persisted identity, reserving its minted number against future process-local minting.
    pub fn restore(n: u64) -> Self {
        if n >= 1 << 63 {
            NEXT.fetch_max((n & !(1 << 63)).saturating_add(1), Ordering::Relaxed);
        }
        Self(n)
    }

    /// The caller's durable id `n` (a recording's); refused in the minted range.
    pub fn durable(n: u64) -> Result<Self, ReservedAcquisition> {
        Self(n).checked_durable()
    }

    /// This id, if it is a durable one; refused if it was minted. Every entry taking a caller's id checks it here.
    pub fn checked_durable(self) -> Result<Self, ReservedAcquisition> {
        if self.0 >= 1 << 63 {
            return Err(ReservedAcquisition(self.0));
        }
        Ok(self)
    }

    /// A stable fingerprint of one file generation at its canonical path, derived from file metadata, never
    /// content. Repeated opens of an unchanged file retain it; independent equal-content files remain distinct.
    /// Renaming, replacing or modifying the file may change it. Use an explicit durable recording id when the
    /// identity must survive those changes. `metadata` describes the file opened at `path`.
    /// File readers call this from their path opener; generic byte streams
    /// retain a minted id unless the caller supplies a durable override.
    #[cfg(feature = "std")]
    pub fn for_file(path: impl AsRef<std::path::Path>, metadata: &std::fs::Metadata) -> Self {
        let mut hash = 0xcbf29ce484222325u64;
        let mut add = |bytes: &[u8]| {
            for &byte in bytes { hash = (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3); }
        };
        add(b"event_vision_sdk.file.source.v1\0");
        let canonical = path.as_ref().canonicalize().unwrap_or_else(|_| path.as_ref().to_path_buf());
        add(canonical.as_os_str().as_encoded_bytes());
        add(&metadata.len().to_le_bytes());
        for time in [metadata.created().ok(), metadata.modified().ok()] {
            match time.and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()) {
                Some(t) => { add(&[1]); add(&t.as_nanos().to_le_bytes()); }
                None => add(&[0]),
            }
        }
        #[cfg(unix)] {
            use std::os::unix::fs::MetadataExt;
            add(&metadata.dev().to_le_bytes());
            add(&metadata.ino().to_le_bytes());
        }
        Self::durable(hash & !(1 << 63)).expect("file fingerprint is outside the process-local range")
    }

    pub fn get(self) -> u64 {
        self.0
    }
}

/// An incident's identity: its acquisition, the branch that opened it and its number there, from 1. Never reused.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct IncidentId {
    pub acq: AcquisitionId,
    pub branch: BranchId,
    pub n: u64,
}

/// A producer's explicit declaration about an incident. These describe known boundaries, never arbitrary
/// capture losses. [`LossLedger::declare`] validates their recorded bounds; a declaration cannot hide an anomaly.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Declaration {
    /// Withheld stopping-tail bytes proven empty by capture, within this declared byte ceiling.
    /// Every witness must be `Capture` / `VerifiedEmptyTail` with exactly zero events.
    StoppingBytes { max_bytes: u64 },
    /// The source declared its unproven initial boundary within an observed, increasing host interval.
    StartupBoundary,
    /// A RAW or DAT reader consumed its entire payload, whose physical end does not prove acquisition completion.
    RawEof { payload_bytes: u64 },
    SenderScope,
    /// A text reader dropped the non-event column `name` at physical (0-based) `index` on request: its one witness is
    /// `Decode` / `DroppedColumn` with exactly `rows` rows (`words`), exactly `bytes` discarded value bytes and exactly
    /// zero events.
    DroppedColumn { name: Arc<str>, index: u64, rows: u64, bytes: u64 },
    /// Events the sensor removed on purpose (a pixel mask of `pixels` pixels programmed at start): their count is
    /// unknown and never inferred from the data. The witness must be `Capture` / `IntentionalFilter`, events unknown.
    SensorFilter { pixels: u32 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LedgerState { Clean, CleanExceptDeclared, Unproven, LossyDeclared, Lossy }

pub const BENIGN_ANOMALIES: &[&str] = &["time_loops", "cd_subunit_regressions"];

pub const SUSPECT_ANOMALIES: &[&str] = &["evt3_time_low_repeat", "evt3_short_gap_loss"];

impl LedgerState {
    pub fn as_str(self) -> &'static str {
        match self {
            LedgerState::Clean => "clean",
            LedgerState::CleanExceptDeclared => "clean except declared",
            LedgerState::Unproven => "unproven",
            LedgerState::LossyDeclared => "lossy, declared",
            LedgerState::Lossy => "lossy",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Note {
    BeforeFirstTimeBase { words: u64, events: Count },
    EndRecorded { payload_bytes: u64 },
}

impl core::fmt::Display for AcquisitionId {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        if self.0 >= 1 << 63 { write!(f, "process:{:x}", self.0 & !(1 << 63)) }
        else { write!(f, "source:{:016x}", self.0) }
    }
}
impl core::fmt::Debug for AcquisitionId {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result { core::fmt::Display::fmt(self, f) }
}
impl core::fmt::Display for IncidentId {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{}/branch:{}/incident:{}", self.acq, self.branch.0, self.n)
    }
}
// Also the error payload of LossLedger::union: the conflicting incident identity.
impl core::error::Error for IncidentId {}
impl core::fmt::Debug for IncidentId {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result { core::fmt::Display::fmt(self, f) }
}

/// An observer that stamps or reads counters on its own clock (the V4L2 dequeue timestamps, a CSI-2 counter reader).
/// Two pollers share no domain unless they are one poller.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct PollerId(pub u32);

/// The half-open range `[start, end)` in one scope of one domain.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Scoped<S> {
    pub scope: S,
    pub start: u64,
    pub end: u64,
}

/// Where a witness places its loss, per correlation domain, in the order the domains are tried.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Spans {
    /// Source sequence numbers of one stream and boot.
    pub seq: Option<Scoped<(StreamId, BootId)>>,
    /// Sensor ticks of one clock epoch.
    pub ticks: Option<Scoped<ClockEpochId>>,
    /// Poll interval (microseconds on the poller's clock) of one poller.
    pub poll: Option<Scoped<PollerId>>,
}

impl Spans {
    pub fn is_empty(&self) -> bool {
        self.seq.is_none() && self.ticks.is_none() && self.poll.is_none()
    }

    /// Both windows in the first domain both carry in one scope.
    fn first(&self, other: &Spans) -> Option<((u64, u64), (u64, u64))> {
        fn pair<S: PartialEq>(a: &Option<Scoped<S>>, b: &Option<Scoped<S>>) -> Option<((u64, u64), (u64, u64))> {
            match (a, b) {
                (Some(a), Some(b)) if a.scope == b.scope => Some(((a.start, a.end), (b.start, b.end))),
                _ => None,
            }
        }
        pair(&self.seq, &other.seq).or_else(|| pair(&self.ticks, &other.ticks)).or_else(|| pair(&self.poll, &other.poll))
    }

    /// I3's witness rule: `Some(overlap)` from the first domain both carry in one scope, `None` when they share none.
    pub fn joins(&self, other: &Spans) -> Option<bool> {
        self.first(other).map(|((a0, a1), (b0, b1))| a0 < b1 && b0 < a1)
    }

    /// Whether the windows prove their events apart: some domain both carry in one scope where they are disjoint.
    pub fn disjoint(&self, other: &Spans) -> bool {
        fn apart<S: PartialEq>(a: &Option<Scoped<S>>, b: &Option<Scoped<S>>) -> bool {
            matches!((a, b), (Some(a), Some(b)) if a.scope == b.scope && (a.end <= b.start || b.end <= a.start))
        }
        apart(&self.seq, &other.seq) || apart(&self.ticks, &other.ticks) || apart(&self.poll, &other.poll)
    }

    /// Whether these windows lie wholly within `outer`: every domain `outer` carries (at least one) is carried here in
    /// its scope, inside its window.
    pub fn within(&self, outer: &Spans) -> bool {
        fn inside<S: PartialEq>(a: &Option<Scoped<S>>, o: &Option<Scoped<S>>) -> bool {
            match (a, o) {
                (_, None) => true,
                (Some(a), Some(o)) => a.scope == o.scope && o.start <= a.start && a.end <= o.end,
                (None, Some(_)) => false,
            }
        }
        !outer.is_empty() && inside(&self.seq, &outer.seq) && inside(&self.ticks, &outer.ticks) && inside(&self.poll, &outer.poll)
    }
}

/// One witness's counts, in the units it observes. A receiver discard and a frame-level record can be two witnesses
/// of one loss: their frames and packets are never added to each other.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LossRecord {
    pub stage: Stage,
    pub cause: Cause,
    /// Whole capture frames (buffers) involved, or boundaries for [`Cause::CoverageGap`] and [`Cause::DeclaredStartupGap`]; 0 below frame level.
    pub frames: u64,
    /// Receiver packets (CSI-2 discard counters); 0 elsewhere.
    pub packets: u64,
    pub words: u64,
    pub bytes: u64,
    /// Events, in [`Unit::Events`].
    pub events: Count,
    pub first_offset: Option<u64>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Site {
    pub stage: Stage,
    pub name: Arc<str>,
    pub bytes: (u64, u64),
    pub events: Option<(u64, u64)>,
}

/// A witness: its counts and where it places them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Witness {
    pub record: LossRecord,
    pub spans: Spans,
}

/// What an aggregating stage's output was computed from (I1): its input's place in the domains it can name (lineage)
/// and the incidents that may lie in that input (coverage). The output covers its input completely only when no
/// incident is placed inside it and none is left unplaced. An incident lies outside only when every witness that may
/// hold an event (high bound not 0) is disjoint from the input ([`Spans::disjoint`]); it lies inside when a witness
/// holding at least one event lies wholly within the input ([`Spans::within`]); else it is unplaced.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Coverage {
    pub lineage: Spans,
    /// Incidents with a witness of at least one event wholly within the input.
    pub inside: Vec<IncidentId>,
    /// Incidents not inside with a witness that may hold an event and is not disjoint from the input.
    pub unplaced: Vec<IncidentId>,
}

impl Coverage {
    pub fn complete(&self) -> bool {
        self.inside.is_empty() && self.unplaced.is_empty()
    }
}

/// Whether witness `w` of incident `a` and witness `x` of incident `b` are proven to hold no event in common: of two
/// acquisitions, disjoint in a domain both carry in one scope ([`Spans::disjoint`]), or in two incidents of one
/// branch's partition (its disjoint aggregates, [`LossLedger::record_disjoint`]).
fn apart(a: IncidentId, w: &Witness, b: IncidentId, x: &Witness, partition: &[IncidentId]) -> bool {
    a.acq != b.acq || w.spans.disjoint(&x.spans) || (a != b && a.branch == b.branch && partition.contains(&a) && partition.contains(&b))
}

/// The events of witnesses `ws` (with their incidents), each lost event attested by at least one: at least the sum of
/// low bounds over witnesses pairwise proven apart ([`apart`]), taken largest first (saturating: honest disjoint lows
/// never pass a u64 truth); at most the sum of every high bound, unbounded when it passes u64.
fn bound<'a>(ws: impl Iterator<Item = (IncidentId, &'a Witness)>, partition: &[IncidentId]) -> Count {
    let mut ws: Vec<(IncidentId, &Witness)> = ws.collect();
    ws.sort_by_key(|w| Reverse(w.1.record.events.lo()));
    let (mut chosen, mut lo) = (Vec::<(IncidentId, &Witness)>::new(), 0u64);
    for &(a, w) in &ws {
        if w.record.events.lo() > 0 && chosen.iter().all(|&(b, x)| apart(a, w, b, x, partition)) {
            chosen.push((a, w));
            lo = lo.saturating_add(w.record.events.lo());
        }
    }
    span(lo, ws.iter().try_fold(0u64, |s, w| w.1.record.events.hi().and_then(|h| s.checked_add(h))))
}

/// `[lo, hi]` in events, or at least `lo`.
fn span(lo: u64, hi: Option<u64>) -> Count {
    hi.and_then(|h| Count::between(Unit::Events, lo, h)).unwrap_or(Count::at_least(Unit::Events, lo))
}

/// One loss (or exclusion), seen by one or more witnesses.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Incident {
    pub id: IncidentId,
    pub witnesses: Vec<Witness>,
}

impl Incident {
    /// The events lost, bounded from its witnesses' counts and proven disjointness.
    pub fn events(&self) -> Count {
        bound(self.witnesses.iter().map(|w| (self.id, w)), &[])
    }

    /// Whether this incident and `other` may share events: a pair of their witnesses not proven apart ([`apart`]: of
    /// one acquisition, not disjoint, not in one partition).
    fn may_share(&self, other: &Incident, partition: &[IncidentId]) -> bool {
        self.witnesses.iter().any(|x| other.witnesses.iter().any(|y| !apart(self.id, x, other.id, y, partition)))
    }
}

/// `a + b`: lows saturate, a high past u64 is unbounded.
fn add(a: Count, b: Count) -> Count {
    let lo = a.lo().saturating_add(b.lo());
    a.hi().zip(b.hi()).and_then(|(x, y)| Count::between(a.unit(), lo, x.checked_add(y)?)).unwrap_or(Count::at_least(a.unit(), lo))
}

/// The ledger of one branch view of one acquisition: its incidents, and anomalies that lose nothing but make time
/// suspect.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LossLedger {
    acq: AcquisitionId,
    branch: BranchId,
    /// Highest incident number this branch has given.
    next: u64,
    incidents: Vec<Incident>,
    anomalies: Vec<(IncidentId, Stage, Arc<str>, u64)>,
    /// Aggregates made only of disjoint records ([`LossLedger::record_disjoint`]): two of one branch hold no event in
    /// common.
    partition: Vec<IncidentId>,
    declarations: Vec<(IncidentId, Declaration)>,
    notes: Vec<Note>,
    sites: Vec<Site>,
}

impl Default for LossLedger {
    fn default() -> Self {
        Self::new()
    }
}

/// Invalid persisted ledger state. No I/O occurs while restoring in-memory state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum RestoreError { Identity, Witness, Partition, Declaration }
impl RestoreError {
    /// Stable diagnostic used by the legacy string-returning persistence adapter.
    pub const fn message(self) -> &'static str {
        match self {
            Self::Identity => "invalid or duplicate incident identity / numbering cursor",
            Self::Witness => "invalid witness",
            Self::Partition => "partition names no incident of the ledger",
            Self::Declaration => "invalid or duplicate incident declaration",
        }
    }
}
impl core::fmt::Display for RestoreError { fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result { f.write_str(self.message()) } }
impl core::error::Error for RestoreError {}

impl LossLedger {
    /// The trunk's ledger of a new acquisition ([`AcquisitionId::mint`]).
    pub fn new() -> Self {
        Self::for_acquisition(AcquisitionId::mint())
    }

    /// The trunk's ledger of acquisition `acq`.
    pub fn for_acquisition(acq: AcquisitionId) -> Self {
        Self { acq, branch: BranchId(0), next: 0, incidents: Vec::new(), anomalies: Vec::new(), partition: Vec::new(), declarations: Vec::new(), notes: Vec::new(), sites: Vec::new() }
    }

    pub fn note(&mut self, note: Note) {
        if !self.notes.contains(&note) { self.notes.push(note); }
    }

    pub fn notes(&self) -> &[Note] {
        &self.notes
    }

    pub fn with_notes(mut self, notes: Vec<Note>) -> Self {
        for n in notes { self.note(n); }
        self
    }

    pub fn acquisition(&self) -> AcquisitionId {
        self.acq
    }

    /// A branch view with every incident so far, numbering its own under `branch`. Each branch needs its own id;
    /// two views opened under one id give [`LossLedger::union`] a conflict, never a silent double count.
    pub fn branch(&self, branch: BranchId) -> Self {
        Self { branch, next: if branch == self.branch { self.next } else { 0 }, ..self.clone() }
    }

    /// Combines branch views by incident identity: an incident in several views counts once, and views of independent
    /// acquisitions keep each one's incidents. Totals over the union count unique source events: records of one event
    /// in two branches are two witnesses that may share it ([`LossLedger::events_lost`]). `Err(id)` when one id carries different contents in two views (one
    /// count seen two ways is never resolved by picking one).
    pub fn union(views: &[&LossLedger]) -> Result<LossLedger, IncidentId> {
        let Some((first, rest)) = views.split_first() else { return Ok(LossLedger::new()) };
        let mut out = (*first).clone();
        for v in rest {
            for i in &v.incidents {
                match out.incidents.iter().find(|o| o.id == i.id) {
                    Some(o) if o != i => return Err(i.id),
                    Some(_) => {}
                    None => out.incidents.push(i.clone()),
                }
            }
            for a in &v.anomalies {
                match out.anomalies.iter().find(|o| o.0 == a.0) {
                    Some(o) if o != a => return Err(a.0),
                    Some(_) => {}
                    None => out.anomalies.push(a.clone()),
                }
            }
            for n in &v.notes { out.note(n.clone()); }
            for s in &v.sites { if !out.sites.contains(s) { out.sites.push(s.clone()); } }
            if (v.acq, v.branch) == (out.acq, out.branch) {
                out.next = out.next.max(v.next);
            }
        }
        // an aggregate stays disjoint only where every view that holds it says so
        let mut partition: Vec<IncidentId> = views.iter().flat_map(|v| v.partition.iter().copied()).collect();
        partition.sort_unstable();
        partition.dedup();
        partition.retain(|id| views.iter().all(|v| v.partition.contains(id) || !v.incidents.iter().any(|i| i.id == *id)));
        out.partition = partition;
        // A declaration survives a join only if every view containing the incident agrees on it.
        out.declarations = views.iter().flat_map(|v| v.declarations.iter().cloned()).collect();
        out.declarations.retain(|(id, declaration)| views.iter().all(|v|
            !v.incidents.iter().any(|i| i.id == *id) || v.declarations.iter().any(|(i, d)| i == id && d == declaration)));
        out.declarations.sort_unstable_by_key(|d| d.0);
        out.declarations.dedup();
        Ok(out)
    }

    pub fn branch_id(&self) -> BranchId {
        self.branch
    }

    fn open(&mut self) -> IncidentId {
        self.next += 1;
        IncidentId { acq: self.acq, branch: self.branch, n: self.next }
    }

    pub fn record(&mut self, stage: Stage, cause: Cause, words: u64, bytes: u64, events: Count, offset: Option<u64>) {
        self.record_frames(stage, cause, 0, words, bytes, events, offset);
    }

    /// As [`LossLedger::record`], with a count of whole capture frames.
    #[allow(clippy::too_many_arguments)]
    pub fn record_frames(&mut self, stage: Stage, cause: Cause, frames: u64, words: u64, bytes: u64, events: Count, offset: Option<u64>) {
        let id = self.aggregate(LossRecord { stage, cause, frames, packets: 0, words, bytes, events, first_offset: offset });
        self.partition.retain(|p| *p != id);
    }

    /// A loss counted in receiver packets.
    pub fn record_packets(&mut self, stage: Stage, cause: Cause, packets: u64, events: Count) {
        let id = self.aggregate(LossRecord { stage, cause, frames: 0, packets, words: 0, bytes: 0, events, first_offset: None });
        self.partition.retain(|p| *p != id);
    }

    /// As [`LossLedger::record`], for a branch's stages that set each event of the branch's input aside under one
    /// cause at most (a decoder classifies each word once; a file reader each packet or record): aggregates made only
    /// of such records hold disjoint events, so their exact counts add in [`LossLedger::events_lost`]. The caller
    /// guarantees it: two decoders that both read the same bytes in one branch are not disjoint. A plain record of
    /// the same stage and cause makes the aggregate an ordinary one.
    pub fn record_disjoint(&mut self, stage: Stage, cause: Cause, words: u64, bytes: u64, events: Count, offset: Option<u64>) {
        let before = self.next;
        let id = self.aggregate(LossRecord { stage, cause, frames: 0, packets: 0, words, bytes, events, first_offset: offset });
        if self.next != before {
            self.partition.push(id);
        }
    }

    /// Adds a spanless record into this branch's aggregate incident of its stage and cause.
    fn aggregate(&mut self, n: LossRecord) -> IncidentId {
        debug_assert_eq!(n.events.unit(), Unit::Events);
        let own = (self.acq, self.branch);
        let agg = self.incidents.iter_mut().find(|i| {
            (i.id.acq, i.id.branch) == own && i.witnesses.len() == 1 && i.witnesses[0].spans.is_empty() && i.witnesses[0].record.stage == n.stage && i.witnesses[0].record.cause == n.cause
        });
        if let Some(i) = agg {
            let r = &mut i.witnesses[0].record;
            r.frames = r.frames.saturating_add(n.frames);
            r.packets = r.packets.saturating_add(n.packets);
            r.words = r.words.saturating_add(n.words);
            r.bytes = r.bytes.saturating_add(n.bytes);
            r.events = add(r.events, n.events);
            r.first_offset = match (r.first_offset, n.first_offset) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (a, b) => a.or(b),
            };
            let id = i.id;
            self.recheck_declarations();
            return id;
        }
        let id = self.open();
        self.incidents.push(Incident { id, witnesses: alloc::vec![Witness { record: n, spans: Spans::default() }] });
        id
    }

    /// A witness with its spans (I3). It joins every incident of this branch it overlaps in the first domain they
    /// share (several such incidents are one loss and become one), else opens an incident. Without spans it is a
    /// per-cause aggregate ([`LossLedger::record`]). Whether incidents may be one loss is read from their witnesses
    /// when asked ([`LossLedger::overlaps`]), so the order of witnesses never changes it.
    pub fn witness(&mut self, record: LossRecord, spans: Spans) -> IncidentId {
        if spans.is_empty() {
            let id = self.aggregate(record);
            self.partition.retain(|p| *p != id);
            return id;
        }
        let w = Witness { record, spans };
        let own = (self.acq, self.branch);
        let mut target = None::<usize>;
        let mut k = 0;
        while k < self.incidents.len() {
            let i = &self.incidents[k];
            if (i.id.acq, i.id.branch) != own || !i.witnesses.iter().any(|x| spans.joins(&x.spans) == Some(true)) {
                k += 1;
                continue;
            }
            match target {
                None => {
                    target = Some(k);
                    k += 1;
                }
                // a witness joining two incidents makes them one
                Some(t) => {
                    let gone = self.incidents.remove(k);
                    self.incidents[t].witnesses.extend(gone.witnesses);
                }
            }
        }
        let id = match target {
            Some(t) => {
                self.incidents[t].witnesses.push(w);
                self.incidents[t].id
            }
            None => {
                let id = self.open();
                self.incidents.push(Incident { id, witnesses: alloc::vec![w] });
                id
            }
        };
        self.recheck_declarations();
        id
    }

    /// A witness from a source partition whose populations do not overlap other disjoint records of this branch.
    /// The caller guarantees that partition, as for [`Self::record_disjoint`]. Span placement is retained.
    pub fn witness_disjoint(&mut self, record: LossRecord, spans: Spans) -> IncidentId {
        let before = self.next;
        let id = self.witness(record, spans);
        if self.next != before { self.partition.push(id); }
        id
    }

    /// Declares the nature of an existing incident after checking its bounds. Every witness must match; the
    /// predicate rechecks them, so a later aggregate cannot grow past a previously declared ceiling.
    pub fn declare(&mut self, id: IncidentId, declaration: Declaration) -> bool {
        if !self.declaration_valid(id, &declaration) { return false; }
        if let Some((_, old)) = self.declarations.iter_mut().find(|(i, _)| *i == id) { *old = declaration; }
        else { self.declarations.push((id, declaration)); }
        true
    }

    /// A dropped column of `rows` rows and `bytes` discarded value bytes: its own incident, declared, never merged
    /// with another column's. Returns its incident, or `None` when `rows` is 0 (nothing was dropped).
    pub fn drop_column(&mut self, stage: Stage, name: impl Into<Arc<str>>, index: u64, rows: u64, bytes: u64) -> Option<IncidentId> {
        if rows == 0 { return None; }
        let id = self.open();
        let record = LossRecord { stage, cause: Cause::DroppedColumn, frames: 0, packets: 0, words: rows, bytes, events: Count::exact(Unit::Events, 0), first_offset: None };
        self.incidents.push(Incident { id, witnesses: alloc::vec![Witness { record, spans: Spans::default() }] });
        self.partition.push(id);
        self.declare(id, Declaration::DroppedColumn { name: name.into(), index, rows, bytes }).then_some(id)
    }

    fn declaration_valid(&self, id: IncidentId, declaration: &Declaration) -> bool {
        self.incidents.iter().find(|i| i.id == id).is_some_and(|i| {
            if let Declaration::DroppedColumn { name, rows, bytes, .. } = declaration {
                return !name.is_empty() && *rows > 0 && i.witnesses.len() == 1 && i.witnesses[0].spans.is_empty() && {
                    let r = i.witnesses[0].record;
                    r.stage == Stage::Decode && r.cause == Cause::DroppedColumn && r.frames == 0 && r.packets == 0 &&
                        r.words == *rows && r.bytes == *bytes && r.events == Count::exact(Unit::Events, 0) && r.first_offset.is_none()
                };
            }
            if let Declaration::StoppingBytes { max_bytes } = *declaration {
                if !i.witnesses.iter().try_fold(0u64, |n, w| n.checked_add(w.record.bytes)).is_some_and(|sum| sum <= max_bytes) { return false; }
            }
            !i.witnesses.is_empty() && i.witnesses.iter().all(|w| {
            let r = w.record;
            if r.packets != 0 || r.words != 0 || r.events.unit() != Unit::Events || r.events.lo() != 0 { return false; }
            let verified_empty = r.cause == Cause::VerifiedEmptyTail && r.events == Count::exact(Unit::Events, 0);
            if !verified_empty && r.events.hi().is_some() { return false; }
            match *declaration {
                Declaration::StoppingBytes { .. } => r.stage == Stage::Capture && verified_empty &&
                    r.frames == 0 && r.bytes > 0 && r.first_offset.is_none(),
                Declaration::StartupBoundary => r.stage == Stage::Capture && r.cause == Cause::DeclaredStartupGap &&
                    i.witnesses.len() == 1 && r.frames == 1 && r.bytes == 0 && r.first_offset.is_none() &&
                    w.spans.seq.is_none() && w.spans.ticks.is_none() && w.spans.poll.is_some_and(|p|
                        p.scope == PollerId(0) && p.start < p.end && p.end <= i64::MAX as u64),
                Declaration::RawEof { payload_bytes } => r.stage == Stage::Io && r.cause == Cause::Unknown &&
                    r.frames == 0 && r.bytes == 0 && r.first_offset == Some(payload_bytes),
                Declaration::SenderScope => r.stage == Stage::Capture && r.cause == Cause::Unknown && i.witnesses.len() == 1 &&
                    r.frames == 0 && r.bytes == 0 && r.first_offset.is_none(),
                Declaration::DroppedColumn { .. } => false,
                Declaration::SensorFilter { pixels } => pixels > 0 && r.stage == Stage::Capture && r.cause == Cause::IntentionalFilter &&
                    i.witnesses.len() == 1 && r.frames == 0 && r.bytes == 0 && r.first_offset.is_none(),
            }
        }) })
    }

    fn recheck_declarations(&mut self) {
        let declarations = core::mem::take(&mut self.declarations);
        self.declarations = declarations.into_iter().filter(|(id, declaration)| self.declaration_valid(*id, declaration)).collect();
    }

    /// Explicit producer declarations, included in complete persistence state.
    pub fn declaration_records(&self) -> &[(IncidentId, Declaration)] { &self.declarations }

    pub fn incidents(&self) -> &[Incident] {
        &self.incidents
    }

    /// Pairs of incidents that may share events, in incident order: a pair of their witnesses is not proven apart (a
    /// witness without spans shares no domain; two disjoint aggregates of one branch are apart). Incidents of two
    /// acquisitions never share one.
    pub fn overlaps(&self) -> Vec<(IncidentId, IncidentId)> {
        let mut v = Vec::new();
        for (k, a) in self.incidents.iter().enumerate() {
            for b in &self.incidents[k + 1..] {
                if a.may_share(b, &self.partition) {
                    v.push((a.id, b.id));
                }
            }
        }
        v
    }

    /// The coverage of an output computed from the input at `lineage` of this view's acquisition, over its incidents
    /// (another acquisition's input holds none of them).
    pub fn coverage(&self, lineage: Spans) -> Coverage {
        let mut c = Coverage { lineage, inside: Vec::new(), unplaced: Vec::new() };
        for i in self.incidents.iter().filter(|i| i.id.acq == self.acq) {
            let may_hold = || i.witnesses.iter().filter(|w| w.record.events.hi() != Some(0));
            if may_hold().any(|w| w.record.events.lo() > 0 && w.spans.within(&lineage)) {
                c.inside.push(i.id);
            } else if may_hold().any(|w| !w.spans.disjoint(&lineage)) {
                c.unplaced.push(i.id);
            }
        }
        c
    }

    pub fn site(&mut self, stage: Stage, name: impl Into<Arc<str>>, bytes: (u64, u64), events: Option<(u64, u64)>) {
        let s = Site { stage, name: name.into(), bytes, events };
        if !self.sites.contains(&s) {
            self.sites.push(s);
        }
    }

    pub fn sites(&self) -> &[Site] {
        &self.sites
    }

    pub fn place(&mut self, stage: Stage, cause: Cause, offset: u64) {
        let declared: Vec<IncidentId> = self.declarations.iter().map(|d| d.0).collect();
        for i in self.incidents.iter_mut().filter(|i| !declared.contains(&i.id)) {
            for w in i.witnesses.iter_mut().filter(|w| w.record.stage == stage && w.record.cause == cause) {
                w.record.first_offset = Some(w.record.first_offset.map_or(offset, |o| o.min(offset)));
            }
        }
    }

    pub fn anomaly(&mut self, stage: Stage, name: impl Into<Arc<str>>, n: u64) {
        if n == 0 {
            return;
        }
        let own = (self.acq, self.branch);
        let name = name.into();
        if let Some(a) = self.anomalies.iter_mut().find(|a| (a.0.acq, a.0.branch) == own && a.1 == stage && a.2 == name) {
            a.3 = a.3.saturating_add(n);
        } else {
            let id = self.open();
            self.anomalies.push((id, stage, name, n));
        }
    }

    /// Anomalies per (stage, name), summed over the branches that saw them.
    pub fn anomalies(&self) -> Vec<(Stage, &str, u64)> {
        let mut v: Vec<(Stage, &str, u64)> = Vec::new();
        for (_, s, name, n) in &self.anomalies {
            match v.iter_mut().find(|a| a.0 == *s && a.1 == name.as_ref()) {
                Some(a) => a.2 = a.2.saturating_add(*n),
                None => v.push((*s, name.as_ref(), *n)),
            }
        }
        v
    }

    /// Complete persistence state, including identities of anomalies and the numbering cursor.
    pub fn anomaly_records(&self) -> &[(IncidentId, Stage, Arc<str>, u64)] {
        &self.anomalies
    }

    pub fn next_number(&self) -> u64 {
        self.next
    }

    /// The disjoint aggregates ([`LossLedger::record_disjoint`]), part of the complete persistence state.
    pub fn partition_records(&self) -> &[IncidentId] {
        &self.partition
    }

    /// Restores complete state without re-aggregating witnesses or minting replacement identities. `partition` names
    /// the disjoint aggregates ([`LossLedger::partition_records`]); each must be one of `incidents`.
    pub fn restore(acq: AcquisitionId, branch: BranchId, next: u64, incidents: Vec<Incident>, anomalies: Vec<(IncidentId, Stage, Arc<str>, u64)>, partition: Vec<IncidentId>) -> Result<Self, RestoreError> {
        Self::try_restore_with_declarations(acq, branch, next, incidents, anomalies, partition, Vec::new())
    }

    /// Restores complete state including declarations. Legacy state without declarations remains valid through
    /// [`Self::restore`] and retains its conservative clean status.
    pub fn restore_with_declarations(acq: AcquisitionId, branch: BranchId, next: u64, incidents: Vec<Incident>, anomalies: Vec<(IncidentId, Stage, Arc<str>, u64)>, partition: Vec<IncidentId>, declarations: Vec<(IncidentId, Declaration)>) -> Result<Self, &'static str> {
        Self::try_restore_with_declarations(acq, branch, next, incidents, anomalies, partition, declarations).map_err(RestoreError::message)
    }

    /// Typed restoration of complete state, including declarations.
    pub fn try_restore_with_declarations(acq: AcquisitionId, branch: BranchId, next: u64, incidents: Vec<Incident>, anomalies: Vec<(IncidentId, Stage, Arc<str>, u64)>, partition: Vec<IncidentId>, declarations: Vec<(IncidentId, Declaration)>) -> Result<Self, RestoreError> {
        let mut ids = Vec::new();
        for id in incidents.iter().map(|i| i.id).chain(anomalies.iter().map(|a| a.0)) {
            if id.n == 0 || ids.contains(&id) || ((id.acq, id.branch) == (acq, branch) && id.n > next) {
                return Err(RestoreError::Identity);
            }
            ids.push(id);
        }
        for i in &incidents {
            if i.witnesses.is_empty() || i.witnesses.iter().any(|w| w.record.events.unit() != Unit::Events ||
                w.spans.seq.is_some_and(|s| s.start >= s.end) || w.spans.ticks.is_some_and(|s| s.start >= s.end) || w.spans.poll.is_some_and(|s| s.start >= s.end)) {
                return Err(RestoreError::Witness);
            }
        }
        if partition.iter().any(|p| !incidents.iter().any(|i| i.id == *p)) {
            return Err(RestoreError::Partition);
        }
        let mut ledger = Self { acq, branch, next, incidents, anomalies, partition, declarations: Vec::new(), notes: Vec::new(), sites: Vec::new() };
        for (id, declaration) in declarations {
            if ledger.declarations.iter().any(|(i, _)| *i == id) || !ledger.declare(id, declaration) {
                return Err(RestoreError::Declaration);
            }
        }
        Ok(ledger)
    }

    /// Adds a decoder's counters under [`Stage::Decode`], as disjoint records ([`LossLedger::record_disjoint`]): a
    /// decoder sets each word aside under one cause at most. The counters of a stream's successive decoder lifetimes
    /// may be added here; a second decoder of the same bytes belongs to another branch.
    pub fn add_decoder(&mut self, c: &DecodeCounters, evt3: bool) {
        c.losses(evt3, |cause, words, bytes, events| self.record_disjoint(Stage::Decode, cause, words, bytes, events, None));
        if c.cd_time_regressions > 0 || c.time_high_discrepancies > 0 {
            self.record(Stage::Decode, Cause::TimestampRegression, 0, 0, Count::at_least(Unit::Events, 0), None);
        }
        self.anomaly(Stage::Decode, "time_high_discrepancies", c.time_high_discrepancies);
        self.anomaly(Stage::Decode, "x_beyond_width_delivered", c.x_beyond_width_events);
    }

    /// The per-cause view: every witness's counts summed by stage and cause, in first-seen order. Two causes may
    /// witness one loss (see [`LossRecord`]); use [`LossLedger::events_lost`] for the total.
    pub fn records(&self) -> Vec<LossRecord> {
        let mut v: Vec<LossRecord> = Vec::new();
        for w in self.incidents.iter().flat_map(|i| &i.witnesses) {
            let n = w.record;
            match v.iter_mut().find(|r| r.stage == n.stage && r.cause == n.cause) {
                Some(r) => {
                    r.frames = r.frames.saturating_add(n.frames);
                    r.packets = r.packets.saturating_add(n.packets);
                    r.words = r.words.saturating_add(n.words);
                    r.bytes = r.bytes.saturating_add(n.bytes);
                    r.events = add(r.events, n.events);
                    r.first_offset = match (r.first_offset, n.first_offset) {
                        (Some(a), Some(b)) => Some(a.min(b)),
                        (a, b) => a.or(b),
                    };
                }
                None => v.push(n),
            }
        }
        v
    }

    /// Unique events lost over all incidents (bounds over every witness): records of one event in several
    /// witnesses or branches never add up past it, and the disjoint aggregates of one branch add.
    pub fn events_lost(&self) -> Count {
        bound(self.losses().flat_map(|i| i.witnesses.iter().map(move |w| (i.id, w))), &self.partition)
    }

    fn startup_note(&self, i: &Incident) -> bool {
        self.declarations.iter().any(|(id, d)| *id == i.id && matches!(d, Declaration::StartupBoundary) && self.declaration_valid(*id, d))
    }

    fn losses(&self) -> impl Iterator<Item = &Incident> + '_ {
        self.incidents.iter().filter(move |i| !self.startup_note(i))
    }

    pub fn events_lost_by_cause(&self) -> Vec<(Cause, Count)> {
        let mut causes: Vec<Cause> = Vec::new();
        for w in self.losses().flat_map(|i| &i.witnesses) {
            if !causes.contains(&w.record.cause) { causes.push(w.record.cause); }
        }
        causes.into_iter().map(|c| (c, bound(self.losses().flat_map(|i| i.witnesses.iter().filter(move |w| w.record.cause == c).map(move |w| (i.id, w))), &self.partition))).collect()
    }

    fn anomalies_benign(&self) -> bool {
        self.anomalies.iter().all(|a| BENIGN_ANOMALIES.contains(&&*a.2))
    }

    fn anomalies_unsettled(&self) -> bool {
        self.anomalies.iter().all(|a| BENIGN_ANOMALIES.contains(&&*a.2) || SUSPECT_ANOMALIES.contains(&&*a.2))
    }

    fn valid_declaration(&self, i: &Incident) -> Option<&Declaration> {
        self.declarations.iter().find(|(id, d)| *id == i.id && self.declaration_valid(*id, d)).map(|(_, d)| d)
    }

    pub fn is_clean(&self) -> bool {
        self.incidents.is_empty() && self.anomalies_benign()
    }

    pub fn is_declared(&self) -> bool {
        self.anomalies_benign() && self.incidents.iter().all(|i| self.valid_declaration(i).is_some())
    }

    pub fn is_unproven(&self) -> bool {
        self.anomalies_unsettled() && self.losses().all(|i| {
            let e = i.events();
            match self.valid_declaration(i) {
                Some(Declaration::RawEof { .. }) => true,
                Some(_) => e.lo() == 0 && e.hi() == Some(0),
                None => e.lo() == 0 && e.hi().is_some() && i.witnesses.iter().all(|w| w.record.stage == Stage::Decode && w.record.cause == Cause::TruncatedStream),
            }
        })
    }

    pub fn is_clean_except_declared(&self) -> bool {
        self.is_declared() && self.losses().all(|i| { let e = i.events(); e.lo() == 0 && e.hi() == Some(0) })
    }

    pub fn state(&self) -> LedgerState {
        if self.is_clean() { LedgerState::Clean }
        else if self.is_clean_except_declared() { LedgerState::CleanExceptDeclared }
        else if self.is_unproven() { LedgerState::Unproven }
        else if self.is_declared() { LedgerState::LossyDeclared }
        else { LedgerState::Lossy }
    }

    /// JSON without a serde dependency: the per-cause records, the anomalies, and the incident pairs that may overlap.
    pub fn to_json(&self) -> String {
        let mut s = String::from("{\"records\":[");
        for (i, r) in self.records().iter().enumerate() {
            let kind = match r.events.certainty() {
                unievent_core::Certainty::Exact => "exact",
                unievent_core::Certainty::Bounded => "between",
                unievent_core::Certainty::Unknown => "at_least",
            };
            let off = r.first_offset.map_or(String::from("null"), |o| alloc::format!("{o}"));
            let hi = r.events.hi().map_or(String::from("null"), |h| alloc::format!("{h}"));
            let _ = write!(
                s,
                "{}{{\"stage\":\"{:?}\",\"cause\":\"{:?}\",\"frames\":{},\"packets\":{},\"words\":{},\"bytes\":{},\"events\":{},\"events_hi\":{},\"events_kind\":\"{}\",\"first_offset\":{}}}",
                if i > 0 { "," } else { "" },
                r.stage,
                r.cause,
                r.frames,
                r.packets,
                r.words,
                r.bytes,
                r.events.lo(),
                hi,
                kind,
                off
            );
        }
        s.push_str("],\"anomalies\":[");
        for (i, a) in self.anomalies().iter().enumerate() {
            let _ = write!(s, "{}{{\"stage\":\"{:?}\",\"name\":\"", if i > 0 { "," } else { "" }, a.0);
            for c in a.1.chars() {
                match c {
                    '"' => s.push_str("\\\""),
                    '\\' => s.push_str("\\\\"),
                    c if c <= '\u{1f}' => { let _ = write!(s, "\\u{:04x}", c as u32); }
                    c => s.push(c),
                }
            }
            let _ = write!(s, "\",\"count\":{}}}", a.2);
        }
        s.push_str("],\"overlaps\":[");
        for (i, (a, b)) in self.overlaps().iter().enumerate() {
            let _ = write!(s, "{}[\"{}\",\"{}\"]", if i > 0 { "," } else { "" }, a, b);
        }
        s.push(']');
        if !self.notes.is_empty() {
            s.push_str(",\"notes\":[");
            for (i, n) in self.notes.iter().enumerate() {
                let sep = if i > 0 { "," } else { "" };
                let _ = match n {
                    Note::BeforeFirstTimeBase { words, events } => write!(s, "{sep}{{\"kind\":\"before_first_time_base\",\"stage\":\"Decode\",\"words\":{words},\"events\":[{},{}]}}",
                        events.lo(), events.hi().map_or(String::from("null"), |h| alloc::format!("{h}"))),
                    Note::EndRecorded { payload_bytes } => write!(s, "{sep}{{\"kind\":\"end_recorded\",\"stage\":\"Io\",\"payload_bytes\":{payload_bytes}}}"),
                };
            }
            s.push(']');
        }
        s.push('}');
        s
    }
}
