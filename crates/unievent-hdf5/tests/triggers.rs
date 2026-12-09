use unievent_core::count::{Count, Unit};
use unievent_evidence::{Cause, Stage};
use unievent_hdf5::Hdf5Reader;

fn fixture(name: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures").join(name)
}

#[test]
fn today_hdf5_trigger_events_are_counted_in_the_ledger() {
    let (plain, plain_ledger) = Hdf5Reader::open(fixture("tiny_1.hdf5")).unwrap().read_all().unwrap();
    let (batch, ledger) = Hdf5Reader::open(fixture("tiny_1_triggers.hdf5")).unwrap().read_all().unwrap();
    assert_eq!(batch.t(), plain.t(), "the CD events are unchanged by a trigger dataset");
    assert!(plain_ledger.is_clean(), "{}", plain_ledger.to_json());
    let triggers: Vec<_> = ledger.records().into_iter().filter(|r| (r.stage, r.cause) == (Stage::Decode, Cause::UnsupportedEventClass)).collect();
    assert!(triggers.len() == 1 && triggers[0].events == Count::exact(Unit::Events, 3), "HDF5_TRIGGERS_MUST_BE_COUNTED: {}", ledger.to_json());
}
