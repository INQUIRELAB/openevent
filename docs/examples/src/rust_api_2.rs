//! unievent-clock: clock epochs, and a mapping from sensor ticks to host time with its uncertainty.

use unievent_clock::{Epochs, HostMapping, Opening, Sample};

fn main() {
    let mut epochs = Epochs::new();
    let first = epochs.open(1_000_000, Opening::Start).expect("an epoch id");
    let after_reset = epochs.open(1_000_000, Opening::Reset).expect("an epoch id");
    println!("epochs: {:?} then {:?}, last {:?}", first, after_reset, epochs.last());

    // Each sample says: tick `tick` was latched no earlier than `before_ns` and arrived at `after_ns` (host time).
    let bracketed = [
        Sample { tick: 0, before_ns: Some(1_000_000), after_ns: 1_000_400 },
        Sample { tick: 500_000, before_ns: Some(501_000_000), after_ns: 501_000_300 },
        Sample { tick: 1_000_000, before_ns: Some(1_001_000_100), after_ns: 1_001_000_500 },
    ];
    let m = HostMapping::fit(&first, &bracketed).expect("a mapping");
    println!("bracketed:    offset {} ns, skew {} ppb, uncertainty {:?} ns, basis {:?}, valid {:?}", m.offset_ns, m.skew_ppb, m.uncertainty_ns, m.provenance.basis, m.valid);
    println!("  tick 250000 -> {:?} ns, tick 2000000 -> {:?}", m.host_ns(250_000), m.host_ns(2_000_000));

    // Arrival stamps alone cannot bound the transport delay, so the uncertainty is unbounded.
    let arrivals: Vec<Sample> = bracketed.iter().map(|s| Sample { before_ns: None, ..*s }).collect();
    let a = HostMapping::fit(&first, &arrivals).expect("a mapping");
    println!("arrival only: offset {} ns, skew {} ppb, uncertainty {:?}, basis {:?}", a.offset_ns, a.skew_ppb, a.uncertainty_ns, a.provenance.basis);
}
