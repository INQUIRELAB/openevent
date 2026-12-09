use unievent_core::count::{Count, Unit};
use unievent_evidence::{Cause, LossLedger, Stage};
use unievent_open::loss_chain;

fn cause(v: &serde_json::Value, c: &str) -> (u64, Option<u64>) {
    let row = v["by_cause"].as_array().and_then(|rs| rs.iter().find(|r| r["cause"] == c).cloned()).unwrap_or_default();
    (row["lo"].as_u64().unwrap_or(u64::MAX), row["hi"].as_u64())
}

#[test]
fn two_stages_of_injected_loss_add_per_cause() {
    let mut first = LossLedger::new();
    first.record(Stage::Decode, Cause::TruncatedStream, 1, 4, Count::exact(Unit::Events, 5), None);
    first.record(Stage::Io, Cause::TruncatedStream, 0, 4, Count::exact(Unit::Events, 5), None);
    first.record(Stage::Decode, Cause::BeforeTimeBase, 2, 8, Count::between(Unit::Events, 1, 2).unwrap(), None);
    let mut second = LossLedger::new();
    second.record(Stage::Decode, Cause::TruncatedStream, 1, 4, Count::exact(Unit::Events, 3), None);
    let one = loss_chain::extend(None, Some(&first)).unwrap().unwrap();
    let two = loss_chain::extend(Some(&one), Some(&second)).unwrap().unwrap();
    let v: serde_json::Value = serde_json::from_str(&two).unwrap();
    let composed = &v["composed"];
    assert_eq!(cause(composed, "TruncatedStream"), (8, Some(13)), "STAGES_ADD_PER_CAUSE_AND_A_SHARED_WITNESS_COUNTS_ONCE: {composed}");
    assert_eq!(cause(composed, "BeforeTimeBase"), (1, Some(2)), "A_ONE_STAGE_CAUSE_KEEPS_ITS_BOUND: {composed}");
    assert_eq!((composed["events_lost"]["lo"].as_u64(), composed["events_lost"]["hi"].as_u64()), (Some(8), Some(15)), "STAGES_ADD_IN_TOTAL: {composed}");
}

#[test]
fn an_unbounded_stage_makes_the_composed_cause_unbounded() {
    let mut first = LossLedger::new();
    first.record(Stage::Decode, Cause::TruncatedStream, 1, 4, Count::exact(Unit::Events, 5), None);
    let mut second = LossLedger::new();
    second.record(Stage::Decode, Cause::TruncatedStream, 1, 4, Count::at_least(Unit::Events, 2), None);
    let one = loss_chain::extend(None, Some(&first)).unwrap().unwrap();
    let two = loss_chain::extend(Some(&one), Some(&second)).unwrap().unwrap();
    let v: serde_json::Value = serde_json::from_str(&two).unwrap();
    assert_eq!(cause(&v["composed"], "TruncatedStream"), (7, None), "AN_INFINITE_HI_MAKES_THE_SUM_INFINITE: {}", v["composed"]);
}
