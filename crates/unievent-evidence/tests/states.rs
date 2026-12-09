use unievent_core::count::{Count, Unit};
use unievent_evidence::{Cause, Declaration, LedgerState, LossLedger, LossRecord, PollerId, Scoped, Spans, Stage};

fn raw_eof(payload: u64) -> LossLedger {
    let mut l = LossLedger::new();
    let record = LossRecord { stage: Stage::Io, cause: Cause::Unknown, frames: 0, packets: 0, words: 0, bytes: 0,
        events: Count::at_least(Unit::Events, 0), first_offset: Some(payload) };
    let id = l.witness(record, Spans::default());
    assert!(l.declare(id, Declaration::RawEof { payload_bytes: payload }));
    l
}

#[test]
fn each_ledger_has_one_of_five_states() {
    assert_eq!(LossLedger::new().state(), LedgerState::Clean);
    let mut column = LossLedger::new();
    column.drop_column(Stage::Decode, "label", 4, 5, 5).unwrap();
    assert_eq!(column.state(), LedgerState::CleanExceptDeclared);
    assert!(column.is_clean_except_declared() && column.is_declared());
    let mut lossy = LossLedger::new();
    lossy.record(Stage::Decode, Cause::TruncatedStream, 1, 4, Count::exact(Unit::Events, 2), None);
    assert_eq!(lossy.state(), LedgerState::Lossy);
    assert!(!lossy.is_declared() && !lossy.is_clean_except_declared());
    let names: Vec<&str> = [LedgerState::Clean, LedgerState::CleanExceptDeclared, LedgerState::Unproven, LedgerState::LossyDeclared, LedgerState::Lossy]
        .iter().map(|s| s.as_str()).collect();
    assert_eq!(names, ["clean", "clean except declared", "unproven", "lossy, declared", "lossy"]);
}

#[test]
fn time_loops_alone_read_clean_and_other_anomalies_are_evidence() {
    let mut l = LossLedger::new();
    l.anomaly(Stage::Decode, "time_loops", 7);
    assert_eq!(l.state(), LedgerState::Clean, "TIME_LOOPS_ARE_BENIGN");
    let mut e = raw_eof(4096);
    e.anomaly(Stage::Decode, "time_loops", 2);
    assert_eq!(e.state(), LedgerState::Unproven, "TIME_LOOPS_KEEP_A_RAW_EOF_UNPROVEN");
    e.anomaly(Stage::Decode, "time_high_discrepancies", 1);
    assert_eq!(e.state(), LedgerState::Lossy, "A_NON_BENIGN_ANOMALY_IS_EVIDENCE");
}

#[test]
fn a_declared_unbounded_end_is_unproven_never_clean_except_declared() {
    let l = raw_eof(4096);
    assert!(l.is_declared(), "RAW_EOF_IS_DECLARED");
    assert!(!l.is_clean_except_declared(), "A_DECLARED_UNBOUNDED_LOSS_IS_NOT_CLEAN_EXCEPT_DECLARED");
    assert_eq!(l.state(), LedgerState::Unproven, "A_DECLARED_RAW_EOF_IS_UNPROVEN");
}

#[test]
fn a_declared_startup_boundary_is_a_note_not_a_loss() {
    let mut l = LossLedger::new();
    let startup = LossRecord { stage: Stage::Capture, cause: Cause::DeclaredStartupGap, frames: 1, packets: 0, words: 0, bytes: 0,
        events: Count::at_least(Unit::Events, 0), first_offset: None };
    let id = l.witness(startup, Spans { poll: Some(Scoped { scope: PollerId(0), start: 1000, end: 1240 }), ..Spans::default() });
    assert!(l.declare(id, Declaration::StartupBoundary));
    let tail = LossRecord { stage: Stage::Capture, cause: Cause::VerifiedEmptyTail, frames: 0, packets: 0, words: 0, bytes: 8,
        events: Count::exact(Unit::Events, 0), first_offset: None };
    let id = l.witness(tail, Spans::default());
    assert!(l.declare(id, Declaration::StoppingBytes { max_bytes: 8 }));
    assert_eq!(l.state(), LedgerState::CleanExceptDeclared, "STARTUP_BOUNDARY_AND_EMPTY_TAIL_READ_CLEAN_EXCEPT_DECLARED");
    assert_eq!(l.events_lost(), Count::exact(Unit::Events, 0), "THE_STARTUP_BOUNDARY_LOSES_NO_ACQUIRED_EVENT");
    assert!(l.events_lost_by_cause().iter().all(|(c, _)| *c != Cause::DeclaredStartupGap));
}
