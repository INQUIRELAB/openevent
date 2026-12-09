use std::io::Cursor;
use unievent_raw::dat::DatReader;

fn cd_record(t: u32, x: u16, y: u16, p: u8) -> [u8; 8] {
    let v = (t as u64) | ((x as u64) << 32) | ((y as u64) << 46) | ((p as u64) << 60);
    v.to_le_bytes()
}

fn trigger_record(t: u32, p: u8, id: u8) -> [u8; 8] {
    let v = (t as u64) | ((p as u64) << 32) | ((id as u64) << 58);
    v.to_le_bytes()
}

fn dat_file(kind: u8, width: u16, height: u16, records: &[[u8; 8]]) -> Vec<u8> {
    let mut b = format!(
        "% Data file containing events.\n% Version 2\n% Height {height}\n% Width {width}\n"
    )
    .into_bytes();
    b.extend_from_slice(&[kind, 8]);
    for r in records {
        b.extend_from_slice(r);
    }
    b
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 1. Trigger file (type 0x0E): three trigger records on two channels.
    println!("=== Trigger file ===");
    let bytes = dat_file(
        0x0E,
        640,
        480,
        &[
            trigger_record(1000, 1, 0),
            trigger_record(2000, 0, 0),
            trigger_record(3000, 1, 1),
        ],
    );
    let mut reader = DatReader::new(Cursor::new(bytes))?;
    println!("kind:   {:?}", reader.kind);
    let (batch, ledger) = reader.read_all()?;
    println!("events: {}", batch.len());
    println!("marks:  {}", batch.marks().len());
    for m in batch.marks() {
        println!("  {:?}", m);
    }
    println!("lost:   {:?}", ledger.events_lost());
    println!("{:?}", reader.counters);

    // 2. Timestamp wrap: the 32-bit counter rolls over after ~71 min 35 s.
    println!("\n=== Timestamp wrap ===");
    let bytes = dat_file(
        0x0C,
        640,
        480,
        &[
            cd_record(4_294_967_290, 10, 20, 1),
            cd_record(4_294_967_295, 11, 21, 0),
            cd_record(5, 12, 22, 1),
        ],
    );
    let mut reader = DatReader::new(Cursor::new(bytes))?;
    let (batch, _ledger) = reader.read_all()?;
    println!("events:           {}", batch.len());
    println!("t values:         {:?}", batch.t());
    println!("time_regressions: {}", reader.counters.time_regressions);
    println!("{:?}", reader.counters);

    // 3. Truncated record: one whole CD record then 3 leftover bytes.
    println!("\n=== Truncated record ===");
    let mut bytes = dat_file(0x0C, 640, 480, &[cd_record(100, 5, 10, 0)]);
    bytes.extend_from_slice(&[0xAA, 0xBB, 0xCC]);
    let mut reader = DatReader::new(Cursor::new(bytes))?;
    let (batch, ledger) = reader.read_all()?;
    println!("events:         {}", batch.len());
    println!("truncated_bytes: {}", reader.counters.truncated_bytes);
    println!("{:?}", reader.counters);
    println!("lost:           {:?}", ledger.events_lost());
    for r in ledger.records() {
        println!("  {:?} / {:?}: {:?}", r.stage, r.cause, r.events);
    }

    Ok(())
}
