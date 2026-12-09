#[path="support/checked.rs"]
mod checked;
// Completion labels on the synthetic source: a source that ends Complete although events were dropped before its
// acquisition boundary, a lane that missed packets, and storage too small for some packets.
use std::thread;
use std::time::Duration;
use unievent_backend_synthetic::{Faults, Options, Synthetic, DROPPED};
use unievent_contract::{Record, Tail};
use unievent_session::{Builder, Config, Health, Item, Lane, Policy, Subscription};

/// Reads a lane to its end: packets received, seqs reported lost, the End record's tail, the last dropped-event reading.
fn drain(sub: Subscription) -> (u64, u64, Option<Tail>, Option<u64>) {
    let (mut packets, mut lost, mut end, mut dropped) = (0, 0, None, None);
    loop {
        match sub.recv(Duration::from_secs(5)) {
            Ok(Item::Packet(d)) => {
                packets += 1;
                d.with(|p| {
                    if let Record::End { tail, .. } = p.record {
                        end = Some(tail);
                    }
                    if let Some(e) = p.evidence.iter().find(|e| e.counter == DROPPED) {
                        dropped = e.value;
                    }
                });
            }
            Ok(Item::Lost { first, last, .. }) => lost += last - first + 1,
            Ok(Item::Skipped { lost: n, .. }) => lost += n,
            Ok(Item::Uncertain { .. }) => {}
            Ok(Item::Ended(_)) | Err(_) => return (packets, lost, end, dropped),
        }
    }
}

fn print(h: &Health) {
    println!("  source tail: {:?}", h.tail);
    println!("  stored tail: {:?}", h.stored);
    println!("  oversize packets: {}", h.oversize);
    for l in &h.lanes {
        println!("  lane {:?}: delivered={} lost={} tail={:?}", l.name, l.delivered, l.lost, l.tail);
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Run 1: every 10th generated event is dropped before the acquisition boundary.
    let source = Synthetic::new(Options { faults: Faults { drop_every: Some(10), ..Faults::default() }, ..Options::default() })?;
    let mut b = Builder::new(Config::default()).map_err(|e| format!("{e:?}"))?;
    checked::freeze(&mut b);
    let keep = b.subscribe("keep", Lane { credits: 400, control: 64, policy: Policy::Required { fail: false } }).map_err(|e| format!("{e:?}"))?;
    let view = b.subscribe("view", Lane { credits: 2, control: 64, policy: Policy::DropNewest }).map_err(|e| format!("{e:?}"))?;
    let session = b.start(source);
    // "keep" is read while the source runs; "view" only after the source ended, so its 2 credits run out.
    let (_, _, end, dropped) = thread::spawn(move || drain(keep)).join().unwrap();
    drain(view);
    let h = session.finish(Duration::from_secs(5)).map_err(|e| format!("{e:?}"))?;
    println!("run 1: synthetic source, every 10th event dropped before the acquisition boundary");
    print(&h);
    println!("  End record tail: {end:?}");
    println!("  dropped-event counter: {dropped:?}");

    // Run 2: no drops, but slots of 256 bytes, so packets larger than that cannot be stored.
    let source = Synthetic::new(Options::default())?;
    let cfg = Config { slot_bytes: 256, max_bytes: 256, ..Config::default() };
    let mut b = Builder::new(cfg).map_err(|e| format!("{e:?}"))?;
    checked::freeze(&mut b);
    let keep = b.subscribe("keep", Lane { credits: 400, control: 64, policy: Policy::Required { fail: false } }).map_err(|e| format!("{e:?}"))?;
    let session = b.start(source);
    let (_, lost, end, _) = thread::spawn(move || drain(keep)).join().unwrap();
    let h = session.finish(Duration::from_secs(5)).map_err(|e| format!("{e:?}"))?;
    println!("run 2: synthetic source, 256-byte slots");
    print(&h);
    println!("  End record tail: {end:?}, seqs the lane was told it lost: {lost}");
    Ok(())
}
