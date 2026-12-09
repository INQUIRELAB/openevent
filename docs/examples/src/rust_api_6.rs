//! unievent-codec: XDC1, the archive's lossless payload coding, on the EVT 2.1 words of a RAW file, and the
//! budget that bounds what one decode may allocate.
//!
//! usage: rust_api_6 <file.raw>   (for example crates/unievent-backend-genx320/fixtures/hand_wave2_slice.raw)

use unievent_codec::{decode, decode_within, encode, lead};
use unievent_raw::RawHeader;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args().nth(1).ok_or("usage: rust_api_6 <file.raw>")?;
    let file = std::fs::read(&path)?;
    let header = RawHeader::read(&mut &file[..])?;
    let payload = &file[header.header_bytes as usize..];

    // The payload starts at source offset 0, so no lead bytes come before its first whole 8-byte word.
    let packed = encode(payload, lead(Some(0), payload.len()), false, 3);
    let stored = encode(payload, 0, true, 0);
    println!("payload {} bytes: XDC1 {} bytes with zstd columns, {} bytes with stored columns", payload.len(), packed.len(), stored.len());
    println!("decoded back equal: {}", decode(&packed, payload.len(), false)? == payload);

    // Any byte string round-trips, a partial last word included.
    let cut = &payload[..payload.len() - 3];
    println!("{} bytes (a cut word at the end) equal: {}", cut.len(), decode(&encode(cut, 0, false, 3), cut.len(), false)? == cut);

    // The reader states the payload length; a body that does not hold it is refused, never padded or cut.
    println!("wrong payload length: {:?}", decode(&packed, payload.len() + 8, false).err());
    let mut damaged = packed.clone();
    let last = damaged.len() - 1;
    damaged[last] ^= 0xFF;
    println!("last byte changed:    {:?}", decode(&damaged, payload.len(), false).err());
    println!("1 KiB record limit:   {:?}", decode_within(&packed, payload.len(), false, 1024).err());
    Ok(())
}
