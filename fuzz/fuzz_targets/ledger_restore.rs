//! A persisted loss ledger (the state a ledger file restores): incidents, witnesses, spans, anomalies, declarations.
#![no_main]
use libfuzzer_sys::fuzz_target;
use std::sync::Arc;
use unievent_core::count::{Count, Unit};
use unievent_core::{BootId, ClockEpochId, StreamId};
use unievent_evidence::{
    AcquisitionId, BranchId, Cause, Declaration, Incident, IncidentId, LossLedger, LossRecord, PollerId, Scoped, Spans, Stage, Witness,
};

struct Bytes<'a>(&'a [u8]);

impl Bytes<'_> {
    fn u8(&mut self) -> u8 {
        let (b, rest) = self.0.split_first().map_or((0, self.0), |(b, r)| (*b, r));
        self.0 = rest;
        b
    }
    fn small(&mut self) -> u64 {
        self.u8() as u64 & 7
    }
    fn big(&mut self) -> u64 {
        match self.u8() & 3 {
            0 => self.u8() as u64,
            1 => u64::MAX - self.u8() as u64,
            2 => (self.u8() as u64) << 32 | self.u8() as u64,
            _ => 1 << (self.u8() % 64),
        }
    }
    fn id(&mut self) -> IncidentId {
        IncidentId { acq: AcquisitionId::restore(self.small() % 3), branch: BranchId(self.small() as u32 % 3), n: self.small() }
    }
    fn span<S>(&mut self, scope: impl FnOnce(&mut Self) -> S) -> Option<Scoped<S>> {
        (self.u8() & 1 != 0).then(|| {
            let scope = scope(self);
            let (a, b) = (self.big(), self.big());
            Scoped { scope, start: a, end: b }
        })
    }
}

const STAGES: [Stage; 6] = [Stage::Capture, Stage::Transport, Stage::Decode, Stage::Filter, Stage::Represent, Stage::Io];
const CAUSES: [Cause; 27] = [
    Cause::BeforeTimeBase, Cause::ReservedWord, Cause::OutOfGeometry, Cause::InvalidVectorBase, Cause::UnsupportedEventClass,
    Cause::TruncatedStream, Cause::ReceiverDiscard, Cause::MissingFrameMarker, Cause::MarkerMidFrame, Cause::MarkerUnresolved,
    Cause::BufferError, Cause::SequenceGap, Cause::FrameGap, Cause::SensorTimeHole, Cause::QueueOverflow, Cause::CorruptPacket,
    Cause::IntentionalFilter, Cause::OutsideTimeWindow, Cause::Unknown, Cause::SourceError, Cause::WriteError, Cause::InvalidLength,
    Cause::CoverageGap, Cause::DeclaredStartupGap, Cause::VerifiedEmptyTail, Cause::TimestampRegression, Cause::DroppedColumn,
];

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let (acq, branch, next) = (AcquisitionId::restore(b.small() % 3), BranchId(b.small() as u32 % 3), b.small());
    let mut incidents = Vec::new();
    for _ in 0..b.small() {
        let id = b.id();
        let mut witnesses = Vec::new();
        for _ in 0..1 + b.small() % 3 {
            let lo = b.big();
            let events = if b.u8() & 1 == 0 { Count::at_least(Unit::Events, lo) } else { Count::between(Unit::Events, lo, b.big()).unwrap_or(Count::exact(Unit::Events, lo)) };
            let record = LossRecord {
                stage: STAGES[b.u8() as usize % STAGES.len()],
                cause: CAUSES[b.u8() as usize % CAUSES.len()],
                frames: b.big(),
                packets: b.big(),
                words: b.big(),
                bytes: b.big(),
                events,
                first_offset: (b.u8() & 1 != 0).then(|| b.big()),
            };
            let spans = Spans {
                seq: b.span(|b| (StreamId(b.small() as u32 % 2), BootId(b.small() % 2))),
                ticks: b.span(|b| ClockEpochId(b.small() % 2)),
                poll: b.span(|b| PollerId(b.small() as u32 % 2)),
            };
            witnesses.push(Witness { record, spans });
        }
        incidents.push(Incident { id, witnesses });
    }
    let mut anomalies = Vec::new();
    for _ in 0..b.small() % 3 {
        anomalies.push((b.id(), STAGES[b.u8() as usize % STAGES.len()], Arc::<str>::from(["a", "b\"c", "\\"][b.small() as usize % 3]), b.big()));
    }
    let partition: Vec<IncidentId> = (0..b.small() % 3).map(|_| b.id()).collect();
    let mut declarations = Vec::new();
    for _ in 0..b.small() % 3 {
        let d = match b.u8() % 4 {
            0 => Declaration::StoppingBytes { max_bytes: b.big() },
            1 => Declaration::StartupBoundary,
            2 => Declaration::DroppedColumn { name: Arc::<str>::from("label"), index: b.small(), rows: b.big(), bytes: b.big() },
            _ => Declaration::RawEof { payload_bytes: b.big() },
        };
        declarations.push((b.id(), d));
    }
    let Ok(l) = LossLedger::restore_with_declarations(acq, branch, next, incidents.clone(), anomalies, partition, declarations) else { return };
    assert_eq!(l.incidents(), &incidents[..], "restore changed the incidents");
    let _ = (l.records(), l.events_lost(), l.overlaps(), l.anomalies(), l.is_clean(), l.is_clean_except_declared(), l.to_json());
    let lineage = Spans { ticks: b.span(|_| ClockEpochId(1)), seq: b.span(|_| (StreamId(0), BootId(0))), poll: None };
    let _ = l.coverage(lineage);
    let view = l.branch(BranchId(b.small() as u32));
    if let Ok(u) = LossLedger::union(&[&l, &view]) {
        let _ = (u.events_lost(), u.overlaps(), u.to_json());
    }
    let mut m = l.clone();
    m.record(Stage::Decode, Cause::Unknown, 1, 1, Count::at_least(Unit::Events, 0), None);
    m.anomaly(Stage::Io, "x", b.big());
    let _ = m.events_lost();
});
