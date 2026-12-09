use unievent_raw::dat::DatReader;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args().nth(1).unwrap_or_else(|| {
        eprintln!("usage: read_dat <file.dat>");
        std::process::exit(1);
    });
    let mut reader = DatReader::open(&path)?;
    let geo = reader.geometry();
    println!("geometry: {}x{}", geo.width, geo.height);

    let (batch, ledger) = reader.read_all()?;
    println!("events:   {}", batch.len());
    println!("lost:     {:?}", ledger.events_lost());
    if batch.len() > 0 {
        println!("t range:  {} .. {} us", batch.t()[0], batch.t()[batch.len() - 1]);
    }
    Ok(())
}
