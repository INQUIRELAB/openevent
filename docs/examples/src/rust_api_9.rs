//! unievent-capture: frames cut from a recording with two planted receiver faults, decoded and accounted. Each
//! fault reaches the loss ledger with its stage and cause.
//!
//! usage: rust_api_9 <file.raw>   (an EVT 2.1 RAW file, for example the GenX320 fixture)

use unievent_capture::replay::{ReplayFaults, ReplaySource};
use unievent_capture::Capture;
use unievent_core::CountSink;
use unievent_raw::RawHeader;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args().nth(1).ok_or("usage: rust_api_9 <file.raw>")?;
    let file = std::fs::read(&path)?;
    let header = RawHeader::read(&mut &file[..])?;
    let payload = &file[header.header_bytes as usize..];

    // Frames of at most 256 words, each closed by the end-of-frame marker. Frame 3 is lost and its sequence number
    // skipped; frame 10 arrives flagged as errored.
    let mut source = ReplaySource::new(payload, 7, 256);
    source.faults = ReplayFaults { lose_counted: Some(3), error_at: Some(10), ..ReplayFaults::default() };
    let mut capture = Capture::new(source);
    let mut sink = CountSink::default();
    let end = capture.run(&mut sink, None::<&mut Vec<u8>>, |_| true);
    println!("run ended {end:?}: {} frames taken, {} events delivered", capture.acct.frames, sink.events);

    let (ledger, _timing) = capture.ledger();
    for r in ledger.records() {
        println!("  {:?} / {:?}: frames {}, words {}, events {:?}", r.stage, r.cause, r.frames, r.words, r.events);
    }
    println!("events lost {:?}, clean {}", ledger.events_lost(), ledger.is_clean());
    Ok(())
}
