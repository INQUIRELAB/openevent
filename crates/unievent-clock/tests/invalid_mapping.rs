use unievent_clock::{HostMapping, ClockEpoch, Sample};
#[test]
fn today_host_mapping_rejects_zero_tick_rate() {
    let epoch = ClockEpoch { id: unievent_clock::ClockEpochId(1), tick_hz: 1_000_000, opening: unievent_clock::Opening::Start };
    let mut mapping = HostMapping::fit(&epoch, &[Sample { tick: 0, before_ns: None, after_ns: 1 }]).unwrap();
    mapping.tick_hz = 0;
    let result = std::panic::catch_unwind(|| mapping.host_ns(0));
    assert!(matches!(result, Ok(None)), "zero tick rate panicked or yielded a host time");
}
