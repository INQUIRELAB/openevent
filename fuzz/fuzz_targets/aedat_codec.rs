//! AEDAT4 packet decompression: LZ4 frames and Zstd frames, with the output limit, on a reused decoder.
#![no_main]
use libfuzzer_sys::fuzz_target;
use unievent_aedat::codec::Codecs;
use unievent_aedat::Compression;
use unievent_fuzz::ctl;

fuzz_target!(|data: &[u8]| {
    let Some(([comp, ll, lh, scale, split], raw)) = ctl::<5>(data) else { return };
    let compression = [Compression::None, Compression::Lz4, Compression::Lz4High, Compression::Zstd, Compression::ZstdHigh][comp as usize % 5];
    let mut limit = u16::from_le_bytes([ll, lh]) as u64;
    if scale & 1 != 0 {
        limit <<= 8;
    }
    if scale & 2 != 0 {
        limit += 1 << 22;
    }
    let mid = raw.len() * split as usize / 256;
    let mut codecs = Codecs::default();
    let mut out = Vec::new();
    // The same decoder reads two inputs in a row: no state may leak from a failed or half-read frame.
    for part in [&raw[..mid], &raw[mid..], raw] {
        match codecs.expand(compression, part, &mut out, limit) {
            Ok(()) => assert!(out.len() as u64 <= limit, "{} bytes out over the limit {limit}", out.len()),
            Err(_) => {}
        }
        let _ = codecs.zero_offsets();
    }
    // A fresh decoder agrees with the reused one.
    let mut fresh = Codecs::default();
    let mut a = Vec::new();
    let ra = fresh.expand(compression, raw, &mut a, limit);
    let mut b = Vec::new();
    let rb = codecs.expand(compression, raw, &mut b, limit);
    assert_eq!(ra.is_ok(), rb.is_ok(), "reused decoder disagrees with a fresh one: {ra:?} vs {rb:?}");
    if ra.is_ok() {
        assert_eq!(a, b);
        assert_eq!(fresh.zero_offsets(), codecs.zero_offsets());
    }
});
