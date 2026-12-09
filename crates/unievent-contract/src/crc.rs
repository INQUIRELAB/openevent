//! CRC-32C (Castagnoli): reflected polynomial 0x82F63B78, initial value and final XOR 0xFFFFFFFF. Slice-by-8: eight
//! 1 KiB tables built at compile time, so it runs on any target with no allocation. Every payload byte is checked
//! several times on its way to a subscriber (encode, the backend's view, the session's slot, the reader), and a
//! GenX320 buffer kept whole is 1.6 MB: the bytewise loop cost the Pi 5 about 10 ms per such frame, past the
//! sensor's 4 ms window.

const TABLES: [[u32; 256]; 8] = {
    let mut t = [[0u32; 256]; 8];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 != 0 { (c >> 1) ^ 0x82F6_3B78 } else { c >> 1 };
            k += 1;
        }
        t[0][i] = c;
        i += 1;
    }
    let mut s = 1;
    while s < 8 {
        let mut i = 0;
        while i < 256 {
            let p = t[s - 1][i];
            t[s][i] = (p >> 8) ^ t[0][(p & 0xFF) as usize];
            i += 1;
        }
        s += 1;
    }
    t
};

/// CRC-32C of `bytes` (the wire format's trailer).
pub fn crc32c(bytes: &[u8]) -> u32 {
    #[cfg(all(target_arch = "aarch64", target_feature = "crc"))]
    {
        hw(bytes)
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "crc")))]
    {
        soft(bytes)
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "crc"))]
#[allow(unsafe_code)]
fn hw(bytes: &[u8]) -> u32 {
    use core::arch::aarch64::{__crc32cb, __crc32cd};
    let mut c = !0u32;
    let mut words = bytes.chunks_exact(8);
    for w in &mut words {
        c = unsafe { __crc32cd(c, u64::from_le_bytes([w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]])) };
    }
    for &b in words.remainder() {
        c = unsafe { __crc32cb(c, b) };
    }
    !c
}

#[cfg_attr(all(target_arch = "aarch64", target_feature = "crc"), allow(dead_code))]
fn soft(bytes: &[u8]) -> u32 {
    let t = &TABLES;
    let mut c = !0u32;
    let mut words = bytes.chunks_exact(8);
    for w in &mut words {
        let lo = c ^ u32::from_le_bytes([w[0], w[1], w[2], w[3]]);
        c = t[7][(lo & 0xFF) as usize]
            ^ t[6][((lo >> 8) & 0xFF) as usize]
            ^ t[5][((lo >> 16) & 0xFF) as usize]
            ^ t[4][(lo >> 24) as usize]
            ^ t[3][w[4] as usize]
            ^ t[2][w[5] as usize]
            ^ t[1][w[6] as usize]
            ^ t[0][w[7] as usize];
    }
    for &b in words.remainder() {
        c = t[0][((c ^ b as u32) & 0xFF) as usize] ^ (c >> 8);
    }
    !c
}

#[cfg(test)]
mod tests {
    use super::crc32c;

    /// The CRC catalogue check value, plus the RFC 3720 (iSCSI) appendix B.4 vectors.
    #[test]
    fn standard_vectors() {
        assert_eq!(crc32c(b"123456789"), 0xE306_9283);
        assert_eq!(crc32c(&[0u8; 32]), 0x8A91_36AA);
        assert_eq!(crc32c(&[0xFFu8; 32]), 0x62A8_AB43);
        let ascending: [u8; 32] = core::array::from_fn(|i| i as u8);
        assert_eq!(crc32c(&ascending), 0x46DD_794E);
        assert_eq!(crc32c(b""), 0);
    }

    /// The sliced loop equals the bytewise definition at every length and alignment of the remainder.
    #[test]
    fn sliced_equals_bytewise() {
        fn bytewise(bytes: &[u8]) -> u32 {
            let mut c = !0u32;
            for &b in bytes {
                c ^= b as u32;
                for _ in 0..8 {
                    c = if c & 1 != 0 { (c >> 1) ^ 0x82F6_3B78 } else { c >> 1 };
                }
            }
            !c
        }
        let data: [u8; 300] = core::array::from_fn(|i| (i as u32).wrapping_mul(2_654_435_761).rotate_left(7) as u8);
        for start in 0..9 {
            for end in start..data.len() {
                assert_eq!(crc32c(&data[start..end]), bytewise(&data[start..end]), "{start}..{end}");
                assert_eq!(super::soft(&data[start..end]), bytewise(&data[start..end]), "{start}..{end}");
            }
        }
    }
}
