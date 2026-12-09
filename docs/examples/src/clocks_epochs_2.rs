// Host mappings: sensor ticks related to host time. Arrival stamps alone give an offset with no finite uncertainty;
// samples bracketed by a host time before the tick give a bound. Neither holds outside the ticks it was fitted on.
use unievent_clock::{Epochs, HostMapping, Opening, Sample};

fn show(name: &str, m: &HostMapping) {
    println!("{name}:");
    println!("  offset_ns={} skew_ppb={} uncertainty_ns={:?}", m.offset_ns, m.skew_ppb, m.uncertainty_ns);
    println!("  basis={:?} samples={} valid ticks={:?}", m.provenance.basis, m.provenance.samples, m.valid);
    println!("  host_ns(500000)={:?} host_ns(2000000)={:?}", m.host_ns(500_000), m.host_ns(2_000_000));
}

fn main() {
    let epoch = Epochs::new().open(1_000_000, Opening::Start).expect("first epoch");
    // A tick of t us is latched at host time 5 ms + t us; each sample arrives after a transport delay.
    let latched = |tick: u64| 5_000_000 + tick as i64 * 1000;
    let delays = [(0, 300_000), (500_000, 120_000), (1_000_000, 800_000)];

    let arrival: Vec<Sample> = delays.iter().map(|&(tick, d)| Sample { tick, after_ns: latched(tick) + d, before_ns: None }).collect();
    show("arrival stamps only", &HostMapping::fit(&epoch, &arrival).expect("samples"));

    // The same samples, each with a request sent 50 us before the sensor latched its tick.
    let bracketed: Vec<Sample> = arrival.iter().map(|s| Sample { before_ns: Some(latched(s.tick) - 50_000), ..*s }).collect();
    show("bracketed samples", &HostMapping::fit(&epoch, &bracketed).expect("samples"));
}
