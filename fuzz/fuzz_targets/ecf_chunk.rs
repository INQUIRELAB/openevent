//! One ECF-compressed HDF5 chunk (the filter path), alone.
#![no_main]
use libfuzzer_sys::fuzz_target;
use unievent_hdf5::ecf::{decode_chunk, event_count, Scratch, MAX_EVENTS};

fuzz_target!(|chunk: &[u8]| {
    let _ = event_count(chunk);
    let mut out = Vec::new();
    let a = decode_chunk(chunk, &mut out);
    let mut s = Scratch::default();
    let b = s.decode(chunk);
    assert_eq!(a.is_ok(), b.is_ok());
    if let Ok(n) = a {
        assert!(n <= MAX_EVENTS);
        assert_eq!(n, out.len());
        assert_eq!(b, Ok(n));
        assert_eq!(s.len(), n);
        assert_eq!(Ok(n), event_count(chunk));
    } else {
        assert!(s.is_empty(), "a failed decode must publish nothing");
    }
    // The scratch decodes a second chunk after a failure or a success without keeping the first.
    let again = s.decode(chunk);
    assert_eq!(again.is_ok(), b.is_ok());
});
