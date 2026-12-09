//! RAW files through the streaming reader: any chunk size gives the same events and ledger; ledger consistency.
#![no_main]
use libfuzzer_sys::fuzz_target;
use unievent_evt::TimeBase;
use unievent_fuzz::{chunk_size, ctl, norm};
use unievent_raw::RawReader;

fuzz_target!(|data: &[u8]| {
    let Some(([flags, cl, ch], file)) = ctl::<3>(data) else { return };
    let tb = if flags & 1 == 0 { TimeBase::FirstTimeHigh } else { TimeBase::Absolute };
    let Ok(mut whole) = RawReader::new(file, tb) else { return };
    let (events, ledger) = match whole.read_all() {
        Ok(v) => v,
        Err(_) => return,
    };
    let json = norm(&ledger.to_json());
    let _ = ledger.events_lost();
    let _ = ledger.is_clean_except_declared();
    assert_eq!(whole.payload_bytes_read(), file.len() as u64 - whole.header.header_bytes.min(file.len() as u64));

    let chunk = chunk_size(cl, ch, false);
    let mut split = RawReader::new(file, tb).unwrap().with_chunk_size(chunk);
    let (events2, ledger2) = split.read_all().unwrap();
    assert_eq!(events, events2, "events differ at chunk size {chunk}");
    assert_eq!(json, norm(&ledger2.to_json()), "ledger differs at chunk size {chunk}");
    assert!(events.len() as u64 <= file.len() as u64 / whole.spec.format.word_bytes() as u64 * 32 + 32);
});
