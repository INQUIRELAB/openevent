use unievent_capture::{add_csi2, csi2::Snapshot, Csi2Read, Csi2Reads};
use unievent_evidence::{Cause, LossLedger};

fn read(at_s: f64, counter: u32) -> Csi2Read {
    Csi2Read { at_s, snap: Ok(Snapshot([counter, 0, 0, 0])) }
}
fn reads() -> Csi2Reads {
    Csi2Reads { pre: read(0.0, 0), on: read(0.01, 0), first: read(0.05, 10),
        mid: vec![read(0.03, 5)], last: read(0.07, 15), post: read(0.08, 15), timed: true }
}
#[test]
fn independent_mid_before_first_counts_in_actual_time_order() {
    let mut ledger = LossLedger::new();
    let report = add_csi2(&mut ledger, &reads());
    assert!(report.contains("\"OVERFLOW\":{\"new\":15,"), "ACTUAL_COUNTER_ORDER: {report}");
    assert!(!ledger.records().iter().any(|r| r.cause == Cause::Unknown), "{report}");
}
#[test]
fn failed_intermediate_read_remains_unknown_even_between_close_successes() {
    let mut r = reads();
    r.first = read(0.05, 0);
    r.mid = vec![read(0.03, 0)];
    r.last = read(0.07, 0);
    r.post = read(0.08, 0);
    r.mid.push(Csi2Read { at_s: 0.04, snap: Err("injected receiver read failure".into()) });
    let mut ledger = LossLedger::new();
    let report = add_csi2(&mut ledger, &r);
    assert!(ledger.records().iter().any(|r| r.cause == Cause::Unknown),
        "FAILED_READ_MUST_REMAIN_UNKNOWN: {report}");
}
#[test]
fn out_of_acquisition_samples_cannot_fill_a_wrap_gap() {
    let mut r = reads();
    r.first = read(0.11, 0);
    r.mid = vec![read(0.03, 0), read(0.05, 0), read(0.07, 0), read(0.09, 0)];
    r.last = read(0.02, 0);
    r.post = read(0.12, 0);
    let mut ledger = LossLedger::new();
    let report = add_csi2(&mut ledger, &r);
    assert!(ledger.records().iter().any(|r| r.cause == Cause::Unknown),
        "OUT_OF_WINDOW_READ_MUST_REMAIN_UNKNOWN: {report}");
}
