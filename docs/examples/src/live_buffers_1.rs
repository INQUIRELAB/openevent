#[path="support/checked.rs"]
mod checked;
// Live buffers: a budget the builder refuses, exports that hold a lane's credits past their delivery, the gaps a
// lane is told of when its credits run out, and a required lane that ends when it is full.
use std::thread;
use std::time::Duration;
use unievent_backend_synthetic::{Options, Synthetic};
use unievent_session::{Builder, Config, Export, Item, Lane, Policy, Subscription, Tail};

/// Reads a lane to its end. Exports the first `keep` data packets and returns them with a log of what came.
fn drain(sub: &Subscription, keep: usize) -> (Vec<Export>, Vec<String>) {
    let (mut exports, mut log, mut data) = (Vec::new(), Vec::new(), 0);
    loop {
        match sub.recv(Duration::from_secs(5)) {
            Ok(Item::Packet(d)) => {
                if !d.control {
                    data += 1;
                    if exports.len() < keep {
                        exports.push(d.export());
                    }
                }
            } // the Delivery `d` is dropped here; an export keeps its slot and its credit
            Ok(Item::Lost { first, last, by }) => log.push(format!("lost {first}..={last} by {by:?}")),
            Ok(Item::Skipped { first, last, lost }) => log.push(format!("skipped {first}..={last}, {lost} lost")),
            Ok(Item::Uncertain { after }) => log.push(format!("uncertain after {after}")),
            Ok(Item::Ended(why)) => {
                log.push(format!("ended {why:?}"));
                break;
            }
            Err(e) => {
                log.push(format!("recv error {e:?}"));
                break;
            }
        }
    }
    log.insert(0, format!("data packets delivered: {data}"));
    (exports, log)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 1. Every lane's credits plus the capture reserve must fit the slots.
    let mut b = Builder::new(Config { slots: 16, reserve: 8, ..Config::default() }).map_err(|e| format!("{e:?}"))?;
    checked::freeze(&mut b);
    println!("16 slots, reserve 8, lane of 6 + 4 credits: {:?}", b.subscribe("big", Lane { credits: 6, control: 4, policy: Policy::DropNewest }).err());

    // 2. Two lanes with 4 data credits each; neither is read until the source has ended.
    let mut b = Builder::new(Config::default()).map_err(|e| format!("{e:?}"))?;
    checked::freeze(&mut b);
    let hold = b.subscribe("hold", Lane { credits: 4, control: 64, policy: Policy::DropNewest }).map_err(|e| format!("{e:?}"))?;
    let must = b.subscribe("must", Lane { credits: 4, control: 64, policy: Policy::Required { fail: true } }).map_err(|e| format!("{e:?}"))?;
    let source = Synthetic::new(Options::default())?;
    #[cfg(feature="test-seams")]
    let (source, completed) = checked::completed(source);
    let session = b.start(source);
    #[cfg(feature="test-seams")]
    completed.recv()?;
    #[cfg(not(feature="test-seams"))]
    while session.health().tail == Tail::Running {
        thread::sleep(Duration::from_millis(1));
    }
    let (exports, log) = drain(&hold, 4);
    println!("lane \"hold\":");
    log.iter().for_each(|l| println!("  {l}"));
    let (_, log) = drain(&must, 0);
    println!("lane \"must\":");
    log.iter().for_each(|l| println!("  {l}"));

    let h = session.health();
    println!("credits held by \"hold\" with its 4 exports alive: {}", h.lanes[0].held);
    println!("CRC trailers computed so far: {}", session.crcs());
    let e = &exports[0];
    println!("first export, read after its delivery was dropped: seq {} in a {}-byte wire packet", e.packet().seq, e.bytes().len());
    println!("CRC trailers computed now: {}", session.crcs());
    println!("copies: {:?}", session.copies().counts());
    let last = exports.into_iter().last();
    println!("credits held after dropping 3 exports: {}", session.health().lanes[0].held);
    let h = session.finish(Duration::from_secs(5)).map_err(|e| format!("{e:?}"))?;
    println!("after finish: hold lost {}, must lost {} ended {:?}", h.lanes[0].lost, h.lanes[1].lost, h.lanes[1].ended);
    let last = last.ok_or("no export")?;
    println!("an export outlives its session: seq {} still readable", last.packet().seq);
    Ok(())
}
