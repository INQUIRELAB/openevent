use unievent_evidence::{Cause, Certainty, Count};
use unievent_evt::Decoder;
use unievent_raw::RawReader;
use unievent_stream::{EventBatch, Mark, SoaSink};

/// An event count as words: exact, between two bounds, or a lower bound only.
fn count(c: Count) -> String {
    match (c.certainty(), c.hi()) {
        (Certainty::Exact, _) => format!("exactly {} events", c.lo()),
        (_, Some(hi)) => format!("{} to {hi} events", c.lo()),
        (_, None) => format!("at least {} events, no upper bound", c.lo()),
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args().nth(1).unwrap_or_else(|| {
        eprintln!("usage: first_file_1 <file.raw>");
        std::process::exit(1);
    });
    let mut reader = RawReader::open(&path)?;
    let geometry = reader.geometry();
    println!("format:   {:?}, {}x{}", reader.spec.format, geometry.width, geometry.height);

    // Read chunk by chunk into one batch, emptied after each chunk, so memory stays bounded.
    let mut batch = EventBatch::new(geometry);
    let (mut events, mut triggers, mut others, mut epochs) = (0u64, 0u64, 0u64, 0u64);
    let (mut t_first, mut t_last) = (None, None);
    loop {
        let more = reader.next_chunk(&mut SoaSink::new(&mut batch))?;
        events += batch.len() as u64;
        if t_first.is_none() {
            t_first = batch.t().first().copied();
        }
        if let Some(&t) = batch.t().last() {
            t_last = Some(t);
        }
        // Triggers, OTHERS words and clock epochs are marks, not CD events: count them before the clear.
        for placed in batch.marks() {
            match placed.mark {
                Mark::Trigger { .. } => triggers += 1,
                Mark::Others { .. } => others += 1,
                Mark::Epoch { .. } => epochs += 1,
            }
        }
        batch.clear();
        if !more {
            break;
        }
    }
    let (Some(t0), Some(t1)) = (t_first, t_last) else { return Err("the file holds no CD event".into()) };
    println!("events:   {events}, from {t0} to {t1} us");
    println!("marks:    {triggers} triggers, {others} OTHERS words, {epochs} clock epochs");
    // Event times start near 0: the reader subtracts the first TIME_HIGH. The ledger keeps sensor time.
    let shift = reader.decoder.time_shift().unwrap_or(0);
    println!("shift:    {shift} us (event time = sensor time - shift)");

    // The accounting: one line per stage and cause.
    let ledger = reader.ledger();
    for r in ledger.records() {
        println!("record:   {:?} / {:?}: {}", r.stage, r.cause, count(r.events));
    }

    // The end of the file is an unknown loss. For EVT 2.1 it is placed after the last TIME_HIGH.
    for incident in ledger.incidents() {
        for w in incident.witnesses.iter().filter(|w| w.record.cause == Cause::Unknown) {
            match w.spans.ticks {
                Some(s) => println!("tail:     unknown, from sensor time {} us (event time {} us) on", s.start, s.start - shift),
                None => println!("tail:     unknown, no position"),
            }
        }
    }
    println!("lost:     {}", count(ledger.events_lost()));
    println!("clean:    {}", ledger.is_clean());
    Ok(())
}
