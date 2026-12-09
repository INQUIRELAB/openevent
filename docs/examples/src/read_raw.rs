use unievent_raw::RawReader;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args().nth(1).unwrap_or_else(|| {
        eprintln!("usage: read_raw <file.raw>");
        std::process::exit(1);
    });
    let mut reader = RawReader::open(&path)?;
    println!("format:   {:?}", reader.spec.format);
    println!("geometry: {}x{}", reader.geometry().width, reader.geometry().height);

    let (batch, ledger) = reader.read_all()?;
    println!("events:   {}", batch.len());
    println!("lost:     {:?}", ledger.events_lost());
    if batch.len() > 0 {
        println!("t range:  {} .. {} us", batch.t()[0], batch.t()[batch.len() - 1]);
    }
    Ok(())
}
