//! Three ways a lane's stream can be incomplete, on the synthetic backend (no camera):
//! 1. a gap: the lane ran out of credit and missed packets, reported in place as `Item::Lost`;
//! 2. a terminal suffix: the source failed, so nothing after the last packet received is accounted:
//!    `Item::Uncertain`, then `Ended(SourceFailed)`;
//! 3. a required lane that would rather end than skip: `Ended(Full)`.

#[path="support/checked.rs"]
mod checked;
use std::time::Duration;
use unievent_backend::Meter;
use unievent_backend_synthetic::{Options, Synthetic};
use unievent_session::{Builder, Config, Item, Lane, Policy, RecvError, Session, Subscription};

/// Receives every item and prints a compact transcript: runs of packets, then each loss, suffix and end.
fn drain(sub: &Subscription) {
    let mut run: Option<(u64, u64)> = None;
    let flush = |run: &mut Option<(u64, u64)>| {
        if let Some((a, b)) = run.take() {
            println!("    packets seq {a}..={b}");
        }
    };
    loop {
        match sub.recv(Duration::from_secs(5)) {
            Ok(Item::Packet(d)) => {
                run = Some(run.map_or((d.seq, d.seq), |(a, _)| (a, d.seq)));
            }
            Ok(Item::Lost { first, last, by }) => {
                flush(&mut run);
                println!("    Lost {{ first: {first}, last: {last}, by: {by:?} }}");
            }
            Ok(Item::Skipped { first, last, lost }) => {
                flush(&mut run);
                println!("    Skipped {{ first: {first}, last: {last}, lost: {lost} }}");
            }
            Ok(Item::Uncertain { after }) => {
                flush(&mut run);
                println!("    Uncertain {{ after: {after} }}");
            }
            Ok(Item::Ended(why)) => {
                flush(&mut run);
                println!("    Ended({why:?})");
                break;
            }
            Err(RecvError::Timeout) => println!("    (timeout)"),
            Err(_) => break,
        }
    }
    println!("    a further recv: {:?}", sub.recv(Duration::from_millis(1)).err());
}

fn report(session: Session) -> Result<(), Box<dyn std::error::Error>> {
    let h = session.finish(Duration::from_secs(5)).map_err(|s| format!("still running: {:?}", s.0.tail))?;
    let l = &h.lanes[0];
    println!("    health: source tail {:?}, stored {:?}, source_lost {}, refused {}", h.tail, h.stored, h.source_lost, h.refused);
    println!("    lane:   delivered {}, lost {}, tail {:?}, cause {:?}", l.delivered, l.lost, l.tail, l.cause);
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let o = Options { windows: 6, reset_at: None, ..Options::default() };

    println!("1. Gap: a DropNewest lane with 2 data credits, read only after the source ended");
    let mut b = Builder::new(Config::default()).map_err(|e| format!("{e:?}"))?;
    checked::freeze(&mut b);
    let sub = b.subscribe("viewer", Lane { credits: 2, control: 64, policy: Policy::DropNewest }).map_err(|e| format!("{e:?}"))?;
    let session = b.start(Synthetic::new(o)?);
    #[cfg(not(feature="test-seams"))]
    std::thread::sleep(Duration::from_millis(300));
    report(session)?;
    drain(&sub);

    println!("2. Terminal suffix: the source's 4th window read fails");
    let meter = Meter::default();
    meter.fail_at(3);
    let mut b = Builder::new(Config::default()).map_err(|e| format!("{e:?}"))?;
    checked::freeze(&mut b);
    let sub = b.subscribe("recorder", Lane { credits: 512, control: 64, policy: Policy::Required { fail: false } }).map_err(|e| format!("{e:?}"))?;
    let session = b.start(Synthetic::new(o)?.tapped(meter.tap()));
    drain(&sub);
    report(session)?;

    println!("3. A Required {{ fail: true }} lane with 2 data credits, read only after the source ended");
    let mut b = Builder::new(Config::default()).map_err(|e| format!("{e:?}"))?;
    checked::freeze(&mut b);
    let sub = b.subscribe("recorder", Lane { credits: 2, control: 64, policy: Policy::Required { fail: true } }).map_err(|e| format!("{e:?}"))?;
    let session = b.start(Synthetic::new(o)?);
    #[cfg(not(feature="test-seams"))]
    std::thread::sleep(Duration::from_millis(300));
    report(session)?;
    drain(&sub);
    Ok(())
}
