//! LZ4 frames read block by block, as `lz4_flex`'s `FrameDecoder` reads them (one frame, the bytes after its end mark
//! ignored), each block through LZ4 1.10's C block decoder (feature `native-lz4`, on by default) or, without it, the
//! Rust decoder that decodes and refuses the same blocks ([`crate::lz4block`]): a file decodes the same either way,
//! a match with offset 0 included. The walk takes only the frames whose every part it can judge (the standard magic,
//! no dictionary, no block or content checksum, whole blocks that each decode to at least one byte, at most `limit`
//! bytes in all); for any other input it returns `None` and the caller's `lz4_flex` path decides, refusals included.
#[cfg(not(feature = "native-lz4"))]
use crate::lz4block::decode_block;
use twox_hash::XxHash32;
#[cfg(feature = "native-lz4")]
use unievent_lz4::decode_block;

/// The frame `raw` into `out`, or `None` for `lz4_flex` to decide; a frame decoded gives its matches with offset 0.
pub(crate) fn frame(raw: &[u8], out: &mut Vec<u8>, limit: usize) -> Option<Result<u64, String>> {
    let head = raw.get(..7)?;
    if u32::from_le_bytes(head[0..4].try_into().unwrap()) != 0x184D_2204 {
        return None;
    }
    let (flg, bd) = (head[4], head[5]);
    // version 01; reserved bits clear; no block checksum (0x10), content checksum (0x04) or dictionary (0x01)
    if flg & 0xC0 != 0x40 || flg & (0x10 | 0x04 | 0x02 | 0x01) != 0 || bd & 0x8F != 0 {
        return None;
    }
    let max = match bd >> 4 {
        4 => 64 << 10,
        5 => 256 << 10,
        6 => 1 << 20,
        7 => 4 << 20,
        _ => return None,
    };
    let (content, mut at) = if flg & 0x08 != 0 { (Some(u64::from_le_bytes(raw.get(6..14)?.try_into().unwrap())), 14) } else { (None, 6) };
    if (XxHash32::oneshot(0, &raw[4..at]) >> 8) as u8 != *raw.get(at)? {
        return None;
    }
    at += 1;
    let linked = flg & 0x20 == 0;
    out.clear();
    let mut zeros = 0u64;
    loop {
        let word = u32::from_le_bytes(raw.get(at..at + 4)?.try_into().unwrap());
        at += 4;
        if word == 0 {
            break;
        }
        let len = (word & 0x7FFF_FFFF) as usize;
        if len == 0 || len > max {
            return None;
        }
        let block = raw.get(at..at + len)?;
        at += len;
        if word & 0x8000_0000 != 0 {
            out.extend_from_slice(block);
        } else {
            let history = if linked { out.len().min(64 << 10) } else { 0 };
            let (n, z) = decode_block(block, out, max, history)?;
            if n == 0 {
                return None;
            }
            zeros += z;
        }
        if out.len() > limit {
            return None;
        }
    }
    if content.is_some_and(|c| c != out.len() as u64) {
        return None;
    }
    Some(Ok(zeros))
}

#[cfg(feature = "native-lz4")]
pub(crate) fn blocks<'a>(raw: &'a [u8], out: &mut Vec<unievent_lz4::Block<'a>>) -> Option<(usize, bool, Option<u64>)> {
    let head = raw.get(..7)?;
    if u32::from_le_bytes(head[0..4].try_into().unwrap()) != 0x184D_2204 {
        return None;
    }
    let (flg, bd) = (head[4], head[5]);
    if flg & 0xC0 != 0x40 || flg & (0x10 | 0x04 | 0x02 | 0x01) != 0 || bd & 0x8F != 0 {
        return None;
    }
    let max = match bd >> 4 {
        4 => 64 << 10,
        5 => 256 << 10,
        6 => 1 << 20,
        7 => 4 << 20,
        _ => return None,
    };
    let (content, mut at) = if flg & 0x08 != 0 { (Some(u64::from_le_bytes(raw.get(6..14)?.try_into().unwrap())), 14) } else { (None, 6) };
    if (XxHash32::oneshot(0, &raw[4..at]) >> 8) as u8 != *raw.get(at)? {
        return None;
    }
    at += 1;
    loop {
        let word = u32::from_le_bytes(raw.get(at..at + 4)?.try_into().unwrap());
        at += 4;
        if word == 0 {
            break;
        }
        let len = (word & 0x7FFF_FFFF) as usize;
        if len == 0 || len > max {
            return None;
        }
        out.push(unievent_lz4::Block::new(raw.get(at..at + len)?, word & 0x8000_0000 != 0)?);
        at += len;
    }
    Some((max, flg & 0x20 == 0, content))
}
