use unievent_raw::RawReader;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args().nth(1).unwrap_or_else(|| {
        eprintln!("usage: count_events <file.raw>");
        std::process::exit(1);
    });
    let mut reader = RawReader::open(&path)?;
    let (batch, ledger) = reader.read_all()?;

    println!("events:       {}", batch.len());
    println!("marks:        {}", batch.marks().len());
    println!("lost events:  {:?}", ledger.events_lost());

    if batch.len() > 0 {
        let duration_us = batch.t()[batch.len() - 1] - batch.t()[0];
        let duration_s = duration_us as f64 / 1_000_000.0;
        let rate = batch.len() as f64 / duration_s;
        println!("duration:     {:.3} s", duration_s);
        println!("event rate:   {:.0} ev/s", rate);
    }
    Ok(())
}
