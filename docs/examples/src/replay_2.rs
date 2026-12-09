#[path="support/checked.rs"]
mod checked;
use std::sync::Arc;
use std::time::Duration;
use unievent_backend_genx320::fake::{cut, FakeDevice, FakeFaults, Recorded};
use unievent_backend_genx320::{Genx320, Options, SEQUENCE_GAP, TIME_BASE_BREAKS};
use unievent_capture::{build_ledger, SourceGuarantees};
use unievent_raw::RawHeader;
use unievent_session::{Builder, Config, Item, Lane, Policy, RecvError};

/// Runs the GenX320 backend over recorded frames, with `faults` planted, and prints what a lane and the ledger see.
fn run(frames: &Arc<[Recorded]>, faults: FakeFaults) -> Result<(), Box<dyn std::error::Error>> {
    let device = FakeDevice::new(Arc::clone(frames), faults)
        .clearing()
        .declaring(SourceGuarantees { startup_continuous: false, unwritten_zero: true });
    let backend = Genx320::new(device, Options::default())?;
    #[cfg(feature="test-seams")]
    let backend = backend.with_clock(checked::Clock::default().reader());
    let accounts = backend.accounts();
    let mut builder = Builder::new(Config::default()).map_err(|e| format!("session: {e:?}"))?;
    checked::freeze(&mut builder);
    let sub = builder.subscribe("all", Lane { credits: 512, control: 64, policy: Policy::Required { fail: true } }).map_err(|e| format!("lane: {e:?}"))?;
    let session = builder.start(backend);

    let (mut packets, mut lane_losses, mut last) = (0u64, 0u64, [0u64; 2]);
    let ended = loop {
        match sub.recv(Duration::from_millis(100)) {
            Ok(Item::Packet(d)) => {
                packets += 1;
                // The frame-boundary counters ride on the first packet of a frame; a rise is news.
                for e in d.packet().evidence.iter() {
                    let i = match e.counter {
                        SEQUENCE_GAP => 0,
                        TIME_BASE_BREAKS => 1,
                        _ => continue,
                    };
                    let v = e.value.unwrap_or(0);
                    if v != last[i] {
                        println!("  seq {}: counter {} rose to {v}", d.seq, e.counter);
                        last[i] = v;
                    }
                }
            }
            Ok(Item::Lost { .. }) => lane_losses += 1,
            Ok(Item::Skipped { lost, .. }) => lane_losses += u64::from(lost > 0),
            Ok(Item::Ended(why)) => break why,
            Ok(Item::Uncertain { .. }) | Err(RecvError::Timeout) => {}
            Err(_) => return Err("the lane was closed".into()),
        }
    };
    let health = session.finish(Duration::from_secs(5)).map_err(|s| format!("session still running: {:?}", s.0))?;
    println!("  lane: {packets} packets, {lane_losses} losses, ended {ended:?}; source lost {} seqs", health.source_lost);
    let acc = accounts.lock().map_err(|_| "accounts lock poisoned")?.take().ok_or("no accounting")?;
    let (ledger, _) = build_ledger(&acc.decoder, &acc.acct);
    println!("  frames {}; ledger:", acc.acct.frames);
    for r in ledger.records() {
        println!("    {:?} / {:?}: frames {}, words {}, events {:?}", r.stage, r.cause, r.frames, r.words, r.events);
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args().nth(1).unwrap_or_else(|| {
        eprintln!("usage: replay_2 <genx320.raw>");
        std::process::exit(1);
    });
    let file = std::fs::read(&path)?;
    let header = RawHeader::read(&mut &file[..])?;
    // The recording cut into frames of at most 128 words, 4 ms apart, numbered as the receiver numbers them.
    let frames: Arc<[Recorded]> = cut(&file[header.header_bytes as usize..], 5, 128, |_| 4000).into();
    println!("{} frames", frames.len());
    println!("every frame delivered:");
    run(&frames, FakeFaults::default())?;
    println!("frame 100 lost, its sequence number skipped:");
    run(&frames, FakeFaults { lose: Some(100), ..FakeFaults::default() })?;
    Ok(())
}
