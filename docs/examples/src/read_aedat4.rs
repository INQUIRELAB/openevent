use unievent_aedat::Aedat4Reader;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args().nth(1).unwrap_or_else(|| {
        eprintln!("usage: read_aedat4 <file.aedat4>");
        std::process::exit(1);
    });
    let mut reader = Aedat4Reader::open(&path)?;

    println!("streams:");
    for info in &reader.streams {
        println!("  {}: type_id={}", info.name, info.type_id);
    }

    let (batch, ledger) = reader.read_all(None)?;
    println!("events:   {}", batch.len());
    println!("geometry: {}x{}", batch.geometry.width, batch.geometry.height);
    println!("lost:     {:?}", ledger.events_lost());
    if batch.len() > 0 {
        println!("t range:  {} .. {} us", batch.t()[0], batch.t()[batch.len() - 1]);
    }
    Ok(())
}
