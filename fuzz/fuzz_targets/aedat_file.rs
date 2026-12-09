//! AEDAT 4 files: header, data table, packets, flatbuffers, XML info; serial against parallel decode.
#![no_main]
use libfuzzer_sys::fuzz_target;
use std::io::Cursor;
use unievent_aedat::Aedat4Reader;
use unievent_fuzz::{ctl, norm};
use unievent_stream::{EventBatch, SoaSink};

fuzz_target!(|data: &[u8]| {
    let Some(([flags], file)) = ctl::<1>(data) else { return };
    let Ok(mut r) = Aedat4Reader::new(Cursor::new(file)) else { return };
    let Ok(stream) = r.event_stream(None).map(|s| s.clone()) else { return };
    let mut batch = EventBatch::new(stream.size.unwrap_or(unievent_core::Geometry::MAX_EVT));
    let serial = r.decode_stream(&stream, &mut SoaSink::new(&mut batch));
    let json = norm(&r.ledger().to_json());
    let _ = r.ledger().events_lost();
    if serial.is_err() {
        return;
    }
    // The same file, decoded by two to four workers, gives the same events and the same ledger.
    let workers = 2 + (flags as usize & 3);
    let mut p = Aedat4Reader::new(Cursor::new(file)).unwrap().with_workers(workers);
    let mut batch2 = EventBatch::new(stream.size.unwrap_or(unievent_core::Geometry::MAX_EVT));
    let ps = p.decode_stream(&stream, &mut SoaSink::new(&mut batch2));
    assert!(ps.is_ok(), "parallel decode failed where serial decode did not: {ps:?}");
    assert_eq!(batch, batch2, "events differ between serial and {workers} workers");
    assert_eq!(json, norm(&p.ledger().to_json()), "ledger differs between serial and {workers} workers");
});
