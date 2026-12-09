//! The ledger state of a file read: `state()`, and the `is_clean()`, `is_clean_except_declared()` and
//! `is_declared()` checks behind it. A RAW reader that reads to the physical end of the file declares that end.

use unievent_raw::RawReader;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args().nth(1).ok_or("usage: completion_3 <file.raw>")?;
    let (batch, ledger) = RawReader::open(&path)?.read_all()?;
    println!("events read:             {}", batch.len());
    for r in ledger.records() {
        println!("record:                  {:?} / {:?}, events {:?}, first_offset {:?}", r.stage, r.cause, r.events, r.first_offset);
    }
    for n in ledger.notes() {
        println!("note:                    {n:?}");
    }
    println!("declarations:            {:?}", ledger.declaration_records());
    println!("is_clean:                {}", ledger.is_clean());
    println!("is_clean_except_declared: {}", ledger.is_clean_except_declared());
    println!("is_declared:             {}", ledger.is_declared());
    println!("state:                   {}", ledger.state().as_str());
    Ok(())
}
