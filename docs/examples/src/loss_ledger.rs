use unievent_raw::RawReader;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args().nth(1).unwrap_or_else(|| {
        eprintln!("usage: loss_ledger <file.raw>");
        std::process::exit(1);
    });
    let mut reader = RawReader::open(&path)?;
    let (_batch, ledger) = reader.read_all()?;

    println!("events lost: {:?}", ledger.events_lost());
    println!("{}", ledger.to_json());
    Ok(())
}
