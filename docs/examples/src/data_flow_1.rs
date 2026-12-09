//! The live path with the synthetic source: one session, a lossless lane read as batches,
//! and a small viewer lane that is read only at the end. It prints where data was copied,
//! where it was lost, and who lost it.

#[path="support/checked.rs"]
mod checked;
use std::time::Duration;
use unievent_backend_synthetic::{Faults, Options, Synthetic, DROPPED, SIZE};
use unievent_core::Geometry;
use unievent_session::{Batched, Batcher, Builder, Config, Item, Lane, Limits, LostBy, Policy};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Every 7th generated event is dropped before the acquisition boundary, and counted.
    let options = Options { faults: Faults { drop_every: Some(7), ..Faults::default() }, ..Options::default() };
    let source = Synthetic::new(options)?;

    let mut b = Builder::new(Config { slots: 512, ..Config::default() }).map_err(|e| format!("{e:?}"))?;

    checked::freeze(&mut b);
    let archive = b
        .subscribe("archive", Lane { credits: 256, control: 128, policy: Policy::Required { fail: false } })
        .map_err(|e| format!("{e:?}"))?;
    let viewer = b
        .subscribe("viewer", Lane { credits: 2, control: 4, policy: Policy::DropOldest })
        .map_err(|e| format!("{e:?}"))?;
    let session = b.start(source);

    // The archive lane, read as batches of decoded events.
    let mut batches = Batcher::new(archive, Geometry::new(SIZE, SIZE), Limits::default(), session.copies());
    let (mut events, mut dropped) = (0, None);
    loop {
        match batches.next(Duration::from_secs(5)).map_err(|e| format!("{e:?}"))? {
            Batched::Events(batch) => events += batch.events.len(),
            Batched::Item(Item::Packet(d)) => {
                if let Some(e) = d.packet().evidence.iter().find(|e| e.counter == DROPPED) {
                    dropped = e.value;
                }
            }
            Batched::Item(Item::Lost { first, last, by }) => println!("archive: seqs {first}..={last} lost by {by:?}"),
            Batched::Item(Item::Skipped { first, last, lost }) => println!("archive: seqs {first}..={last} skipped, {lost} lost"),
            Batched::Item(Item::Uncertain { after }) => println!("archive: uncertain after seq {after}"),
            Batched::Item(Item::Ended(why)) => {
                println!("archive: {events} decoded events, source counter dropped = {dropped:?}, ended {why:?}");
                break;
            }
        }
    }

    // The viewer lane, read only now: what it could not hold is its own loss.
    let (mut got, mut lost_here) = (0, 0);
    loop {
        match viewer.recv(Duration::from_secs(5)).map_err(|e| format!("{e:?}"))? {
            Item::Packet(_) => got += 1,
            Item::Lost { first, last, by: LostBy::Lane } => lost_here += last - first + 1,
            Item::Skipped { lost, .. } => lost_here += lost,
            Item::Lost { .. } | Item::Uncertain { .. } => {}
            Item::Ended(why) => {
                println!("viewer: {got} packets received, {lost_here} seqs lost by the lane, ended {why:?}");
                break;
            }
        }
    }

    let copies = session.copies();
    let h = session.finish(Duration::from_secs(5)).map_err(|e| format!("{:?}", e.0))?;
    println!("source: admitted {}, seqs lost before the session {}, tail {:?}, stored {:?}", h.admitted, h.source_lost, h.tail, h.stored);
    for l in &h.lanes {
        println!("lane {}: delivered {}, lost {}, tail {:?}", l.name, l.delivered, l.lost, l.tail);
    }
    for (point, n) in copies.counts() {
        println!("copy point {point:?}: {n}");
    }
    println!("CRC trailers computed: {}", h.crcs);
    Ok(())
}
