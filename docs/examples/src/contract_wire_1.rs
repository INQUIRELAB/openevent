//! Annotates one wire packet field by field, recomputes its CRC-32C by hand, and shows what a decoder does with damage
//! and with an extension it does not know.
//!
//! usage: contract_wire_1 <packet.bin>   (for example crates/unievent-contract/fixtures/extension.bin)

use unievent_contract::{crc32c, Packet, Record};

const KINDS: [&str; 8] = ["RawPacket", "Decoded", "Trigger", "Aux", "Config", "Clock", "Progress", "End"];

/// A little-endian unsigned integer.
fn le(b: &[u8]) -> u64 {
    b.iter().rev().fold(0, |v, &x| v << 8 | x as u64)
}

/// CRC-32C from its definition, one bit at a time: reflected polynomial 0x82F63B78, initial value and final XOR
/// 0xFFFFFFFF. The crate's `crc32c` computes the same value eight bytes at a time.
fn crc32c_bitwise(bytes: &[u8]) -> u32 {
    let mut c = !0u32;
    for &b in bytes {
        c ^= b as u32;
        for _ in 0..8 {
            c = if c & 1 != 0 { (c >> 1) ^ 0x82F6_3B78 } else { c >> 1 };
        }
    }
    !c
}

/// The bytes the trailer covers: the header alone, or the header and the payload when flag bit 2 is set.
fn covered(buf: &[u8]) -> usize {
    let header_len = le(&buf[6..8]) as usize;
    if le(&buf[12..14]) & 4 != 0 {
        buf.len() - 4
    } else {
        header_len
    }
}

/// Writes a new trailer over the covered bytes, as a producer seals a packet.
fn reseal(buf: &mut [u8]) {
    let crc = crc32c(&buf[..covered(buf)]);
    let n = buf.len();
    buf[n - 4..].copy_from_slice(&crc.to_le_bytes());
}

fn row(buf: &[u8], at: usize, len: usize, field: &str, meaning: String) {
    let shown: Vec<String> = buf[at..at + len.min(8)].iter().map(|b| format!("{b:02x}")).collect();
    let more = if len > 8 { " .." } else { "" };
    println!("{at:>4} {len:>3}  {:<26} {field:<14} {meaning}", shown.join(" ") + more);
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args().nth(1).ok_or("usage: contract_wire_1 <packet.bin>")?;
    let buf = std::fs::read(&path)?;
    println!("{path}: {} bytes", buf.len());
    println!("off len  bytes                      field          meaning");

    let kind = buf[5] as usize;
    let header_len = le(&buf[6..8]) as usize;
    let payload_len = le(&buf[8..12]) as usize;
    let flags = le(&buf[12..14]);
    let n = buf[14] as usize;
    let on = |bit: u64| if flags & bit != 0 { "yes" } else { "no" };
    row(&buf, 0, 4, "magic", "\\x89UEP".into());
    row(&buf, 4, 1, "version", format!("{}", buf[4]));
    row(&buf, 5, 1, "kind", format!("{kind} = {}", KINDS.get(kind.wrapping_sub(1)).unwrap_or(&"unknown")));
    row(&buf, 6, 2, "header_len", format!("{header_len}: payload starts here"));
    row(&buf, 8, 4, "payload_len", format!("{payload_len}"));
    row(&buf, 12, 2, "flags", format!("ticks {}, config confirmed {}, CRC covers payload {}", on(1), on(2), on(4)));
    row(&buf, 14, 1, "n", format!("{n} counter entries"));
    row(&buf, 15, 1, "reserved", "must be 0".into());
    row(&buf, 16, 4, "stream_id", format!("{}", le(&buf[16..20])));
    row(&buf, 20, 4, "tick_hz", format!("{}", le(&buf[20..24])));
    row(&buf, 24, 8, "boot_id", format!("{:#x}", le(&buf[24..32])));
    row(&buf, 32, 8, "seq", format!("{}", le(&buf[32..40])));
    row(&buf, 40, 8, "clock_epoch", format!("{}", le(&buf[40..48])));
    let t = le(&buf[48..56]);
    row(&buf, 48, 8, "config", if flags & 2 != 0 { format!("Confirmed({t})") } else { format!("Transition({t})") });
    row(&buf, 56, 8, "tick_lo", format!("{}", le(&buf[56..64])));
    row(&buf, 64, 8, "tick_hi", format!("{}", le(&buf[64..72])));
    row(&buf, 72, 8, "contract", format!("{:#018x}", le(&buf[72..80])));

    for i in 0..n {
        let at = 80 + 16 * i;
        let f = buf[at + 13];
        row(&buf, at, 8, "  value", format!("counter entry {i}: {}", if f & 1 != 0 { "absent".into() } else { le(&buf[at..at + 8]).to_string() }));
        row(&buf, at + 8, 2, "  counter", format!("{}", le(&buf[at + 8..at + 10])));
        row(&buf, at + 10, 2, "  cause", format!("{:#06x}", le(&buf[at + 10..at + 12])));
        row(&buf, at + 12, 1, "  unit", format!("{} (1 events, 2 words, 3 bytes, 4 frames, 5 packets)", buf[at + 12]));
        row(&buf, at + 13, 1, "  flags", format!("absent {}, saturated {}, wrapped {}", f & 1 != 0, f & 2 != 0, f & 4 != 0));
        row(&buf, at + 14, 2, "  reserved", "must be 0".into());
    }

    let mut at = 80 + 16 * n;
    let mut unknown_at = None;
    while at < header_len {
        let ext = le(&buf[at..at + 2]);
        let len = le(&buf[at + 4..at + 8]) as usize;
        let name = if ext == 1 { "source_offset" } else { "not registered in v1" };
        row(&buf, at, 2, "  ext kind", format!("{ext:#06x} ({name})"));
        row(&buf, at + 2, 1, "  ext flags", format!("critical {}", buf[at + 2] & 1 != 0));
        row(&buf, at + 3, 1, "  reserved", "must be 0".into());
        row(&buf, at + 4, 4, "  ext len", format!("{len} body bytes"));
        let body = if ext == 1 { format!("offset {}", le(&buf[at + 8..at + 16])) } else { "kept, not interpreted".into() };
        row(&buf, at + 8, len, "  ext body", body);
        let size = (8 + len + 7) & !7;
        if size > 8 + len {
            row(&buf, at + 8 + len, size - 8 - len, "  padding", "zeros to a multiple of 8".into());
        }
        if ext != 1 && unknown_at.is_none() {
            unknown_at = Some(at);
        }
        at += size;
    }
    row(&buf, header_len, payload_len, "payload", format!("{payload_len} bytes"));
    let end = buf.len() - 4;
    let stored = le(&buf[end..]) as u32;
    row(&buf, end, 4, "crc32c", format!("{stored:#010x}"));

    let cover = covered(&buf);
    println!();
    println!("CRC-32C over bytes 0..{cover} ({}):", if cover == header_len { "header only" } else { "header and payload" });
    println!("  stored {stored:#010x}, bit by bit {:#010x}, crc32c() {:#010x}", crc32c_bitwise(&buf[..cover]), crc32c(&buf[..cover]));

    let p = Packet::decode(&buf).map_err(|e| format!("{e:?}"))?;
    println!();
    println!("Packet::decode: seq {}, coverage {:?}, {} counter readings", p.seq, p.coverage, p.evidence.len());
    for e in p.extensions.iter() {
        println!("  extension kind {:#06x}, critical {}, {} body bytes", e.kind, e.critical, e.body.len());
    }
    if let Record::RawPacket(bytes) = p.record {
        println!("  RawPacket of {} bytes, source bytes {:?}", bytes.len(), p.source_bytes());
    }

    println!();
    let mut damaged = buf.clone();
    damaged[end - 1] ^= 0xFF;
    println!("last payload byte changed, not resealed: {:?}", Packet::decode(&damaged).map(|p| p.seq));
    let mut damaged = buf.clone();
    damaged[32] ^= 0x01;
    println!("seq byte changed, not resealed:          {:?}", Packet::decode(&damaged).map(|p| p.seq));
    if let Some(at) = unknown_at {
        let mut critical = buf.clone();
        critical[at + 2] |= 1;
        reseal(&mut critical);
        println!("unknown extension marked critical:       {:?}", Packet::decode(&critical).map(|p| p.seq));
    }
    Ok(())
}
