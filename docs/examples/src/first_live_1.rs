#[path="support/checked.rs"]
mod checked;
use std::time::{Duration, Instant};
use unievent_backend_genx320::fake::{cut, FakeDevice, FakeFaults};
use unievent_backend_genx320::{Genx320, Options};
use unievent_capture::{build_ledger, SourceGuarantees, GENX320};
use unievent_contract::Record;
use unievent_evidence::{Certainty, Count};
use unievent_raw::RawHeader;
use unievent_session::{Batched, Batcher, Builder, Config, Item, Lane, Limits, Policy, RecvError};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let path = args.next().unwrap_or_else(|| {
        eprintln!("usage: first_live_1 <file.raw> [stop_after_ms]");
        std::process::exit(1);
    });
    let stop_after = Duration::from_millis(args.next().map_or(Ok(10_000), |v| v.parse())?);

    // The camera is replaced by the fake device: the file's EVT 2.1 words cut into frames of at most 128 words,
    // 4 ms apart, each closed by the end-of-frame marker. It declares what the camera declares: buffers cleared
    // before each fill, and bytes never written read as zero.
    let file = std::fs::read(&path)?;
    let header = RawHeader::read(&mut &file[..])?;
    let frames = cut(&file[header.header_bytes as usize..], 5, 128, |_| 4000);
    println!("device:   {} frames from {path}", frames.len());
    let device = FakeDevice::new(frames.into(), FakeFaults::default())
        .clearing()
        .declaring(SourceGuarantees { startup_continuous: false, unwritten_zero: true });

    // From here on, the code is the code of a camera run.
    let backend = Genx320::new(device, Options::default())?;
    #[cfg(feature="test-seams")]
    let backend = backend.with_clock(checked::Clock::default().reader());
    let accounts = backend.accounts();
    let mut builder = Builder::new(Config::default()).map_err(|e| format!("session: {e:?}"))?;
    checked::freeze(&mut builder);
    // A required lane: if it runs out of credit, it ends loudly instead of skipping packets.
    let lane = Lane { credits: 512, control: 64, policy: Policy::Required { fail: true } };
    let sub = builder.subscribe("events", lane).map_err(|e| format!("lane: {e:?}"))?;
    let session = builder.start(backend);
    let mut batches = Batcher::new(sub, GENX320, Limits::default(), session.copies()).decoding_raw();

    let t0 = Instant::now();
    let (mut events, mut stopped, mut span) = (0u64, false, None::<(i64, i64)>);
    let ended = loop {
        if !stopped && checked::elapsed(t0) >= stop_after {
            session.stop(); // orderly: the source publishes what it acquired, then its End record
            stopped = true;
        }
        // A bounded receive: each recv waits at most 50 ms; once a batch opens, the wait is the
        // smaller of 50 ms and the remaining batch age (default 50 ms). The loop then checks the clock.
        match batches.next(Duration::from_millis(50)) {
            Ok(Batched::Events(b)) => {
                events += b.events.len() as u64;
                // Batches carry sensor time: the camera's own clock, not shifted to start at zero.
                if let (Some(&first), Some(&last)) = (b.events.t().first(), b.events.t().last()) {
                    span = Some((span.map_or(first, |s| s.0), last));
                }
            }
            Ok(Batched::Item(Item::Packet(d))) => {
                if let Record::End { last_committed_seq, tail } = d.packet().record {
                    println!("end:      last committed seq {last_committed_seq}, tail {tail:?}");
                }
            }
            Ok(Batched::Item(Item::Lost { first, last, by })) => println!("lost:     seqs {first} to {last}, by {by:?}"),
            Ok(Batched::Item(Item::Skipped { first, last, lost })) => println!("skipped:  seqs {first} to {last}, {lost} lost"),
            Ok(Batched::Item(Item::Uncertain { after })) => println!("uncertain after seq {after}"),
            Ok(Batched::Item(Item::Ended(why))) => break why,
            Err(RecvError::Timeout) => {}
            Err(_) => return Err("the lane was already closed".into()),
        }
    };
    println!("received: {events} events; stop called: {stopped}; lane ended: {ended:?}");
    if let Some((first, last)) = span {
        println!("time:     {first} .. {last} us sensor time");
    }

    // Wait at most 5 s for the capture thread to finish, then read the final health.
    let health = session.finish(Duration::from_secs(5)).map_err(|s| format!("session still running: {:?}", s.0))?;
    let l = &health.lanes[0];
    println!("lane:     delivered {}, lost {}, tail {:?}", l.delivered, l.lost, l.tail);
    println!("source:   admitted {}, source lost {}, restarts {}, tail {:?}", health.admitted, health.source_lost, health.restarts, health.tail);

    // The capture's own accounting, handed out at End, gives the loss ledger.
    let acc = accounts.lock().map_err(|_| "accounts lock poisoned")?.take().ok_or("the backend left no accounting")?;
    let (ledger, _timing) = build_ledger(&acc.decoder, &acc.acct);
    for r in ledger.records() {
        println!("record:   {:?} / {:?}: {}", r.stage, r.cause, count(r.events));
    }
    println!("lost:     {}", count(ledger.events_lost()));
    Ok(())
}

/// An event count as words: exact, between two bounds, or a lower bound only.
fn count(c: Count) -> String {
    match (c.certainty(), c.hi()) {
        (Certainty::Exact, _) => format!("exactly {} events", c.lo()),
        (_, Some(hi)) => format!("{} to {hi} events", c.lo()),
        (_, None) => format!("at least {} events, no upper bound", c.lo()),
    }
}
