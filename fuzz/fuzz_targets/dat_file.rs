//! Legacy .dat files through the streaming reader.
#![no_main]
use libfuzzer_sys::fuzz_target;
use unievent_fuzz::{chunk_size, ctl, norm};
use unievent_raw::dat::DatReader;

fuzz_target!(|data: &[u8]| {
    let Some(([cl, ch], file)) = ctl::<2>(data) else { return };
    let Ok(mut whole) = DatReader::new(file) else { return };
    let Ok((events, ledger)) = whole.read_all() else { return };
    let json = norm(&ledger.to_json());
    let _ = ledger.events_lost();
    let c = whole.counters;
    // Every full record is delivered: records counted equal records in the payload.
    let payload = file.len() as u64 - whole.header.header_bytes.min(file.len() as u64);
    assert_eq!(c.records, payload / 8);
    assert_eq!(c.truncated_bytes, payload % 8);
    assert!(events.len() as u64 <= c.records);

    let chunk = chunk_size(cl, ch, false);
    let mut split = DatReader::new(file).unwrap().with_chunk_size(chunk);
    let (events2, ledger2) = split.read_all().unwrap();
    assert_eq!(events, events2, "events differ at chunk size {chunk}");
    assert_eq!(json, norm(&ledger2.to_json()), "ledger differs at chunk size {chunk}");
    assert_eq!(whole.counters, split.counters);
});
