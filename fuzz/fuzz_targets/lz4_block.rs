//! LZ4 block decoding: the C decoder and the Rust decoder accept the same blocks and write the same bytes.
#![no_main]
use libfuzzer_sys::fuzz_target;
use unievent_fuzz::ctl;

fuzz_target!(|data: &[u8]| {
    let Some(([ml, mh, scale, prefix, hist], rest)) = ctl::<5>(data) else { return };
    let mut max = u16::from_le_bytes([ml, mh]) as usize;
    if scale & 1 != 0 {
        max <<= 6;
    }
    if scale & 2 != 0 {
        max = max.saturating_add(1 << 24);
    }
    let prefix_len = (prefix as usize).min(rest.len());
    let (prefix, src) = rest.split_at(prefix_len);
    let history = if scale & 4 != 0 { hist as usize * 300 } else { hist as usize };

    let mut a = prefix.to_vec();
    let mut b = prefix.to_vec();
    let ra = unievent_lz4::decode_block(src, &mut a, max, history);
    let rb = unievent_aedat::lz4block::decode_block(src, &mut b, max, history);
    assert_eq!(ra, rb, "C and Rust decoders disagree on the result (max {max}, history {history}, src {} bytes)", src.len());
    assert_eq!(a, b, "C and Rust decoders wrote different bytes");
    if let Some((n, zeros)) = ra {
        assert_eq!(a.len(), prefix_len + n);
        assert!(n <= max);
        assert!(zeros as usize <= n);
        assert_eq!(&a[..prefix_len], prefix);
    } else {
        assert_eq!(a, prefix, "a refused block must leave the output unchanged");
    }
});
