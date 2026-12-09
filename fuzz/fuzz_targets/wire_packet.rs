//! Contract wire packets: the CRC-checked decoder, the trusted decoders, and the encode round trip.
#![no_main]
use libfuzzer_sys::fuzz_target;
use unievent_contract::{Coverage, Packet, Record, WireError};
use unievent_fuzz::ctl;

fn touch(p: &Packet) {
    for _ in p.evidence.iter() {}
    for e in p.extensions.iter() {
        let _ = (e.kind, e.critical, e.body.len());
    }
    let _ = p.source_bytes();
    match p.record {
        Record::Decoded(e) => {
            for _ in e.iter() {}
        }
        Record::Trigger(e) => {
            for _ in e.iter() {}
        }
        _ => {}
    }
}

fuzz_target!(|data: &[u8]| {
    let Some(([mode], rest)) = ctl::<1>(data) else { return };
    let mut buf = rest.to_vec();
    // Most mutations break the CRC trailer; half of the inputs get a valid one so the checks behind it run.
    if mode & 1 != 0 && buf.len() >= 84 {
        let body = buf.len() - 4;
        if let Ok(crc) = Packet::sealing_crc(&buf[..body]) {
            buf[body..].copy_from_slice(&crc.to_le_bytes());
        }
    }
    if let Ok(p) = Packet::decode(&buf) {
        touch(&p);
        if p.coverage == Coverage::Header {
            // wire v1.0 read compatibility: admitted, never written again
            assert_eq!(p.wire_len(), Err(WireError::BadField("coverage")));
        } else {
            assert!(p.validate().is_ok(), "a decoded packet must validate");
            let n = p.wire_len().expect("a decoded packet has a wire length");
            let mut out = vec![0u8; n];
            let w = p.encode(&mut out).expect("a decoded packet encodes");
            assert_eq!(w, n);
            let again = Packet::decode(&out).expect("an encoded packet decodes");
            assert_eq!(again, p, "decode(encode(p)) differs from p");
        }
    }
    if let Ok(p) = Packet::decode_trusted(&buf) {
        touch(&p);
        let _ = p.validate();
        let _ = p.wire_len();
    }
    if let Ok(p) = Packet::decode_unsealed(&buf) {
        touch(&p);
    }
    let _ = Packet::sealing_crc(&buf);
});
