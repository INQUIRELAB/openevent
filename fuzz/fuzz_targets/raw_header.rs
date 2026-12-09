//! RAW header parser and the `format` line parser.
#![no_main]
use libfuzzer_sys::fuzz_target;
use std::io::{BufReader, Cursor};
use unievent_fuzz::ctl;
use unievent_raw::{FormatSpec, RawHeader, MAX_HEADER_BYTES};

fuzz_target!(|data: &[u8]| {
    let Some(([cap], rest)) = ctl::<1>(data) else { return };
    // A tiny buffer capacity makes every line cross a buffer boundary.
    let mut r = BufReader::with_capacity(1 + cap as usize % 64, Cursor::new(rest));
    if let Ok(h) = RawHeader::read(&mut r) {
        assert!(h.header_bytes <= rest.len() as u64 && h.header_bytes <= MAX_HEADER_BYTES);
        let _ = h.format_spec();
        let mut out = Vec::new();
        h.write(&mut out).unwrap();
    }
    if let Ok(s) = std::str::from_utf8(rest) {
        if let Ok(f) = FormatSpec::parse(s) {
            let again = FormatSpec::parse(&f.to_header_value()).expect("a parsed format value must print to one that parses");
            assert_eq!(again, f);
        }
    }
});
