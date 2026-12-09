//! A configuration request is refused before anything is written (`ConfigError`), or accepted and then concluded by
//! a Config record whose outcome may still be a failure. A session budget is refused before it starts (`Refused`).
//! Runs on the synthetic backend; no camera.

#[path="support/checked.rs"]
mod checked;
use std::time::Instant;
use unievent_backend::{Backend, Poll};
use unievent_backend_synthetic::{Faults, Options, Synthetic, RATE};
use unievent_contract::{ConfigOutcome, Record};
use unievent_core::ConfigRef;
use unievent_session::{Builder, Config, Lane, Policy};

fn rate(v: u32) -> [u8; 4] {
    v.to_le_bytes()
}

fn tx(r: ConfigRef) -> String {
    match r {
        ConfigRef::Confirmed(t) => format!("Confirmed({})", t.0),
        ConfigRef::Transition(t) => format!("Transition({})", t.0),
    }
}

/// Polls until the Config record of transaction 2 and prints what it says.
fn conclude(s: &mut Synthetic) -> Result<(), Box<dyn std::error::Error>> {
    let mut during = 0;
    loop {
        match s.poll(Instant::now())? {
            Poll::Packet(p) => {
                if matches!(p.config, ConfigRef::Transition(t) if t.0 == 2) && !matches!(p.record, Record::Config(_)) {
                    during += 1;
                }
                if let Record::Config(c) = p.record {
                    let id = match p.config {
                        ConfigRef::Confirmed(t) | ConfigRef::Transition(t) => t.0,
                    };
                    if id == 2 {
                        let eff = <[u8; 4]>::try_from(c.effective).map(u32::from_le_bytes).ok();
                        println!(
                            "  Config record: outcome {:?}, confidence {:?}, requested {}, effective {:?}, leaves {}",
                            c.outcome,
                            c.confidence,
                            u32::from_le_bytes(c.requested.try_into()?),
                            eff,
                            tx(p.config)
                        );
                        println!("  packets acquired during the attempt (marked Transition(2)): {during}");
                        return Ok(());
                    }
                }
            }
            Poll::Pending => {}
            Poll::Ended => return Err("ended before the transaction concluded".into()),
        }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let o = Options { windows: 6, reset_at: None, ..Options::default() };

    println!("1. Requests refused before anything is written (ConfigError):");
    let mut s = Synthetic::new(o)?;
    let control = s.control();
    println!("  facility \"gain\":          {:?}", control.configure("gain", &rate(8)));
    println!("  rate as 2 bytes:          {:?}", control.configure(RATE, &[8, 0]));
    println!("  rate 0:                   {:?}", control.configure(RATE, &rate(0)));
    println!("  rate 200000:              {:?}", control.configure(RATE, &rate(200_000)));
    println!("  rate 8:                   {:?}", control.configure(RATE, &rate(8)));
    println!("  rate 9, while 8 pending:  {:?}", control.configure(RATE, &rate(9)));

    println!("2. Accepted requests and how their transactions concluded:");
    println!("  rate 40 -> 8, committed:");
    conclude(&mut s)?;
    s.stop();
    println!("  after stop(): rate 9:     {:?}", control.configure(RATE, &rate(9)));

    for outcome in [ConfigOutcome::Failed, ConfigOutcome::PartiallyApplied, ConfigOutcome::EffectiveUnknown] {
        let mut s = Synthetic::new(Options { faults: Faults { config: Some(outcome), ..Faults::default() }, ..o })?;
        let r = s.control().configure(RATE, &rate(8));
        println!("  rate 40 -> 8, planted {outcome:?}: request {r:?}");
        conclude(&mut s)?;
    }

    println!("3. Session budgets refused before the session starts (Refused):");
    println!("  reserve 0:                {:?}", Builder::new(Config { reserve: 0, ..Config::default() }).err());
    println!("  slot_bytes > max_bytes:   {:?}", Builder::new(Config { slot_bytes: 1 << 17, ..Config::default() }).err());
    let mut b = Builder::new(Config { slots: 64, ..Config::default() }).map_err(|e| format!("{e:?}"))?;
    checked::freeze(&mut b);
    let lane = |credits, control| Lane { credits, control, policy: Policy::DropNewest };
    println!("  lane with 0 credits:      {:?}", b.subscribe("a", lane(0, 8)).err());
    println!("  lane with control 1:      {:?}", b.subscribe("a", lane(16, 1)).err());
    println!("  lane of 40 + 8 slots:     {:?}", b.subscribe("a", lane(40, 8)).err().map_or("accepted".to_string(), |e| format!("{e:?}")));
    println!("  second lane of 16 + 8:    {:?}", b.subscribe("b", lane(16, 8)).err());
    Ok(())
}
