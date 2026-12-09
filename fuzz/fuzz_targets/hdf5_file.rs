//! Prophesee HDF5 files: superblock, object headers, B-trees, the chunk index, the ECF filter path.
#![no_main]
use libfuzzer_sys::fuzz_target;
use std::io::Cursor;
use unievent_fuzz::norm;
use unievent_hdf5::Hdf5Reader;
use unievent_stream::{EventBatch, SoaSink};

fuzz_target!(|data: &[u8]| {
    let Ok(mut r) = Hdf5Reader::new(Cursor::new(data)) else { return };
    let chunks = r.dataset.chunks.len();
    for i in [0, 1, chunks / 2, chunks.saturating_sub(1), chunks] {
        let _ = r.raw_chunk(i);
    }
    let _ = (r.len(), r.is_empty(), r.geometry());
    let Ok((batch, ledger)) = r.read_all() else { return };
    let _ = ledger.to_json();
    let _ = ledger.events_lost();
    // Delivered events never exceed what the chunks can hold: at most 65535 per chunk.
    assert!(batch.len() as u64 <= chunks as u64 * unievent_hdf5::ecf::MAX_EVENTS as u64);
    assert_eq!(batch.len() as u64, r.counters.events);

    // The pipeline of several workers delivers what the serial reference path delivers.
    let mut serial = Hdf5Reader::new(Cursor::new(data)).unwrap();
    let mut a = EventBatch::new(serial.geometry());
    let ra = serial.decode_all(&mut SoaSink::new(&mut a));
    let mut parallel = Hdf5Reader::new(Cursor::new(data)).unwrap();
    let mut c = EventBatch::new(parallel.geometry());
    let rc = parallel.decode_all_parallel(&mut SoaSink::new(&mut c), 3);
    assert_eq!(ra.is_ok(), rc.is_ok(), "serial {ra:?}, parallel {rc:?}");
    assert_eq!(a, c, "events differ between the serial reader and three workers");
    assert_eq!(serial.counters, parallel.counters, "counters differ between the serial reader and three workers");
    assert_eq!(norm(&serial.ledger().to_json()), norm(&parallel.ledger().to_json()), "ledger differs between the serial reader and three workers");
});
