//! unievent-evidence: witnesses with spans, incidents that join where spans overlap, branch views and their union.

use unievent_core::count::{Count, Unit};
use unievent_core::{BootId, StreamId};
use unievent_evidence::{AcquisitionId, BranchId, Cause, LossLedger, LossRecord, Scoped, Spans, Stage};

/// A record of `events` lost at `stage` for `cause`, counted in `frames` or `packets`.
fn rec(stage: Stage, cause: Cause, frames: u64, packets: u64, events: Count) -> LossRecord {
    LossRecord { stage, cause, frames, packets, words: 0, bytes: 0, events, first_offset: None }
}

/// Sequence numbers `start..end` of stream 1, boot 1.
fn seqs(start: u64, end: u64) -> Spans {
    Spans { seq: Some(Scoped { scope: (StreamId(1), BootId(1)), start, end }), ..Spans::default() }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut trunk = LossLedger::for_acquisition(AcquisitionId::durable(42).map_err(|e| e.to_string())?);

    // Two witnesses whose sequence windows overlap join one incident: they may count the same events.
    let a = trunk.witness(rec(Stage::Transport, Cause::SequenceGap, 2, 0, Count::between(Unit::Events, 10, 40).unwrap()), seqs(10, 12));
    let b = trunk.witness(rec(Stage::Capture, Cause::ReceiverDiscard, 0, 3, Count::at_least(Unit::Events, 25)), seqs(11, 13));
    // A witness in a window apart from both opens its own incident; its events add.
    let c = trunk.witness(rec(Stage::Decode, Cause::BeforeTimeBase, 0, 0, Count::exact(Unit::Events, 5)), seqs(20, 21));
    println!("incident ids: {a:?} {b:?} {c:?}");
    for i in trunk.incidents() {
        println!("  incident {}: {} witnesses, events {:?}", i.id.n, i.witnesses.len(), i.events());
    }
    println!("trunk events_lost {:?}", trunk.events_lost());

    // A branch view shares the trunk's incidents and numbers its own.
    let mut filter = trunk.branch(BranchId(1));
    filter.record(Stage::Filter, Cause::IntentionalFilter, 0, 0, Count::exact(Unit::Events, 100), None);
    let all = LossLedger::union(&[&trunk, &filter]).map_err(|id| format!("conflict at {id:?}"))?;
    println!("union: {} incidents, events_lost {:?}", all.incidents().len(), all.events_lost());
    println!("union again with the trunk: {} incidents", LossLedger::union(&[&all, &trunk]).map_err(|id| format!("{id:?}"))?.incidents().len());
    println!("overlapping pairs: {:?}", all.overlaps().iter().map(|(x, y)| (x.n, y.n)).collect::<Vec<_>>());

    println!("durable id 2^63: {}", AcquisitionId::durable(1 << 63).unwrap_err());
    println!("{}", all.to_json());
    Ok(())
}
