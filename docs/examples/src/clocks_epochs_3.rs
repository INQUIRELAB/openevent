#[path="support/checked.rs"]
mod checked;
// Clock epochs in a live session: the synthetic source resets its clock at window 15. A Clock record opens epoch 2,
// and the ticks of the data after it start again from 0.
use std::collections::BTreeMap;
use std::time::Duration;
use unievent_backend_synthetic::{Options, Synthetic};
use unievent_contract::Record;
use unievent_session::{Builder, Config, Item, Lane, Policy};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut b = Builder::new(Config::default()).map_err(|e| format!("{e:?}"))?;
    checked::freeze(&mut b);
    let lane = b.subscribe("all", Lane { credits: 400, control: 64, policy: Policy::Required { fail: false } }).map_err(|e| format!("{e:?}"))?;
    let session = b.start(Synthetic::new(Options::default())?);
    // per epoch: data packets, lowest and highest event tick
    let mut epochs: BTreeMap<u64, (u64, u64, u64)> = BTreeMap::new();
    while let Ok(item) = lane.recv(Duration::from_secs(5)) {
        match item {
            Item::Packet(d) => d.with(|p| match p.record {
                Record::Clock { wrap_bits, reason } => println!("seq {}: Clock record opens epoch {} ({reason:?}, {} ticks per second, wraps at 2^{wrap_bits})", d.seq, p.clock_epoch.0, p.tick_hz),
                Record::Decoded(events) => {
                    let e = epochs.entry(d.clock_epoch.0).or_insert((0, u64::MAX, 0));
                    e.0 += 1;
                    for ev in events.iter() {
                        e.1 = e.1.min(ev.t as u64);
                        e.2 = e.2.max(ev.t as u64);
                    }
                }
                _ => {}
            }),
            Item::Ended(_) => break,
            _ => {}
        }
    }
    for (epoch, (n, lo, hi)) in &epochs {
        println!("epoch {epoch}: {n} Decoded packets, ticks {lo} to {hi}");
    }
    session.finish(Duration::from_secs(5)).map_err(|e| format!("{e:?}"))?;
    Ok(())
}
