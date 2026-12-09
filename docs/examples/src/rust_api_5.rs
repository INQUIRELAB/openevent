//! unievent-evt: encode events as EVT 2.1, then decode the bytes in pieces of any size; the result does not depend on
//! where the pieces were cut, and bytes left at the end are counted.

use unievent_core::Geometry;
use unievent_evt::encode::encode_evt21;
use unievent_evt::{Decoder, Evt21Decoder, TimeBase, WordOrder};
use unievent_stream::{EventBatch, SoaSink};

/// Decodes `bytes` cut into pieces of 1, 2, 3, ... 7 bytes, over and over, with the time base given.
fn decode_in_pieces(bytes: &[u8], base: TimeBase) -> (EventBatch, Evt21Decoder) {
    let mut out = EventBatch::new(Geometry::new(320, 320));
    let mut decoder = Evt21Decoder::new().with_geometry(320, 320).with_time_base(base);
    let (mut at, mut size) = (0, 1);
    {
        let mut sink = SoaSink::new(&mut out);
        while at < bytes.len() {
            let end = (at + size).min(bytes.len());
            decoder.decode(&bytes[at..end], &mut sink);
            at = end;
            size = size % 7 + 1;
        }
        decoder.finish(&mut sink);
    }
    (out, decoder)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut events = EventBatch::new(Geometry::new(320, 320));
    for i in 0..1000u16 {
        events.push(i % 320, (i * 7) % 320, (i % 2) as u8, 5_000 + 13 * i as i64);
    }
    let mut bytes = encode_evt21(&events.as_slice(), WordOrder::Native).map_err(|e| e.to_string())?;
    println!("encoded {} events into {} bytes ({} words)", events.len(), bytes.len(), bytes.len() / 8);

    let (absolute, d) = decode_in_pieces(&bytes, TimeBase::Absolute);
    println!("absolute time base: {} events, equal to the input {}, first t {}", absolute.len(), absolute.as_slice().t == events.t(), absolute.t()[0]);
    println!("  time shift {:?}, pending bytes {}", d.time_shift(), d.pending_bytes());

    let (shifted, d) = decode_in_pieces(&bytes, TimeBase::FirstTimeHigh);
    println!("first-TIME_HIGH time base: first t {}, time shift {:?}", shifted.t()[0], d.time_shift());

    // Three stray bytes at the end never complete a word: `finish` counts them.
    bytes.extend_from_slice(&[0xAA, 0xBB, 0xCC]);
    let (_, d) = decode_in_pieces(&bytes, TimeBase::Absolute);
    let c = d.counters();
    println!("with 3 extra bytes: bytes_in {}, truncated_bytes {}", c.bytes_in, c.truncated_bytes);

    // The encoder refuses what the format cannot hold.
    let mut bad = EventBatch::new(Geometry::new(320, 320));
    bad.push(1, 1, 1, 20);
    bad.push(2, 2, 1, 10);
    println!("unsorted input: {:?}", encode_evt21(&bad.as_slice(), WordOrder::Native).map_err(|e| e.to_string()));
    Ok(())
}
