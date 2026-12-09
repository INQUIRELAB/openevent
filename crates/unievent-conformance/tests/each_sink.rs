//! `Each` expands a CD mask into per-event calls. Its full-mask fast path must produce exactly the events, in the same
//! order, as the bit-by-bit expansion (lowest bit first), for every mask shape and x0 including u16 wrap-around.
//! Falsifies: "Each(f).cd_vector(x0, y, p, t, mask) calls f once per set bit, ascending".

use unievent_core::{Each, Sink};

fn reference(x0: u16, mask: u32) -> Vec<u16> {
    (0..32u16).filter(|b| mask >> b & 1 == 1).map(|b| x0.wrapping_add(b)).collect()
}

#[test]
fn each_expands_masks_like_the_bit_loop() {
    let mut seed = 0x1234_5678_9ABC_DEF0u64;
    let mut masks = vec![0u32, 1, 0x8000_0000, u32::MAX, u32::MAX - 1, 0x7FFF_FFFF, 0xAAAA_AAAA, 0x5555_5555, 0xFFFF_0000, 0x0000_FFFF];
    for _ in 0..2000 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        masks.push((seed >> 32) as u32);
    }
    for &mask in &masks {
        for x0 in [0u16, 31, 32, 2016, 65504, 65535] {
            let mut got = Vec::new();
            Each(|x: u16, y: u16, p: u8, t: i64| {
                assert_eq!((y, p, t), (7, 1, -5));
                got.push(x);
            })
            .cd_vector(x0, 7, 1, -5, mask);
            assert_eq!(got, reference(x0, mask), "mask {mask:#010x} x0 {x0}");
        }
    }
}

/// `SoaSink` has a bit-scan path (<= 4 events) and a table/NEON path (> 4 events) that writes scratch slots past
/// the word's events. Falsifies: "SoaSink appends exactly the events of each mask, ascending, with y/p/t, and
/// leaves earlier events untouched", at unaligned batch offsets and across consecutive calls.
#[test]
fn soa_sink_expands_masks_like_the_bit_loop() {
    use unievent_core::Geometry;
    use unievent_stream::{EventBatch, SoaSink};
    let mut seed = 0x0F0E_0D0C_0B0A_0908u64;
    let mut masks = vec![0u32, 1, 0xF, 0x1F, 0x8000_0000, u32::MAX, u32::MAX - 1, 0x7FFF_FFFF, 0xAAAA_AAAA, 0x5555_5555, 0xFFFF_0000, 0x0000_FFFF, 0x00FF_FF00, 0x8000_0001];
    for _ in 0..3000 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        masks.push((seed >> 32) as u32 & (seed >> 7) as u32 | (seed as u32 & 0x0101_0101));
        masks.push((seed >> 32) as u32);
    }
    for pre in [0usize, 1, 3, 7, 4093] {
        let mut b = EventBatch::new(Geometry::MAX_EVT);
        for i in 0..pre {
            b.push(i as u16, 9, 0, i as i64);
        }
        let mut want: Vec<(u16, u16, u8, i64)> = (0..pre).map(|i| (i as u16, 9, 0, i as i64)).collect();
        for (i, &mask) in masks.iter().enumerate() {
            let x0 = [0u16, 31, 32, 2016, 65504, 65535][i % 6];
            let (y, p, t) = ((i % 2048) as u16, (i % 2) as u8, i as i64 * 3 - 7);
            SoaSink::new(&mut b).cd_vector(x0, y, p, t, mask);
            want.extend(reference(x0, mask).into_iter().map(|x| (x, y, p, t)));
        }
        let got: Vec<_> = (0..b.len()).map(|i| (b.x()[i], b.y()[i], b.p()[i], b.t()[i])).collect();
        assert_eq!(got.len(), want.len(), "pre {pre}");
        assert!(got == want, "pre {pre}: first difference at {:?}", got.iter().zip(&want).position(|(a, b)| a != b));
    }
}
