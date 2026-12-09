//! LZ4 block decoding in Rust, for builds without the C decoder (feature `native-lz4` off): the block the C library's
//! `LZ4_decompress_safe_usingDict` (LZ4 1.10) decodes, with a dictionary right below the output, decodes here to the
//! same bytes, and a block it refuses is refused here, so a file never decodes differently by feature. A match with
//! offset 0, which the LZ4 format forbids, is decoded as the C library decodes it, as zero bytes, and counted.
//!
//! The C decoder has a fast loop and a safe loop; they accept the same blocks and write the same bytes (the fast loop
//! runs only far from the output's end, where the safe loop's end rules cannot fire, and hands over to the safe rules
//! wherever they could), so this follows the safe loop alone, its checks in its order.

const MINMATCH: usize = 4;
const LASTLITERALS: isize = 5;
const MFLIMIT: isize = 12;
/// `MATCH_SAFEGUARD_DISTANCE` (2 x 8 - 4).
const MATCH_SAFEGUARD: isize = 12;
const RUN_MASK: usize = 15;
const ML_MASK: usize = 15;

/// Decodes the LZ4 block `src` after the contents of `out`, at most `max` bytes, with the last `history` bytes of
/// `out` as the history the block may refer to (0 for an independent block): the bytes appended and the matches with
/// offset 0 among them, or `None` for a block the C decoder refuses, `out` then unchanged.
pub fn decode_block(src: &[u8], out: &mut Vec<u8>, max: usize, history: usize) -> Option<(usize, u64)> {
    let base = out.len();
    let history = history.min(base);
    if max == 0 {
        // an empty output buffer takes only the block of one zero token
        return (src == [0]).then_some((0, 0));
    }
    if src.is_empty() || max > i32::MAX as usize || src.len() > i32::MAX as usize {
        return None;
    }
    out.resize(base + max, 0);
    let r = decode(src, out, base, base - history, max);
    out.truncate(base + r.map_or(0, |(n, _)| n));
    r
}

/// The C decoder's `read_variable_length`: bytes of 255 continue the length; a read past `limit` (or, with `initial`, a
/// first byte at or past it) refuses the block.
fn more(src: &[u8], ip: &mut isize, limit: isize, initial: bool) -> Option<usize> {
    if initial && *ip >= limit {
        return None;
    }
    let mut length = 0usize;
    loop {
        let s = *src.get(usize::try_from(*ip).ok()?)?;
        *ip += 1;
        length += s as usize;
        if *ip > limit {
            return None;
        }
        if s != 255 {
            return Some(length);
        }
    }
}

/// The block into `o[base..base + max]`, matches reaching down to `low`.
fn decode(src: &[u8], o: &mut [u8], base: usize, low: usize, max: usize) -> Option<(usize, u64)> {
    let iend = src.len() as isize;
    let oend = (base + max) as isize;
    // the shortcut's bounds: 14 literals and an offset; 14 literals and an 18-byte match
    let (shortiend, shortoend) = (iend - 14 - 2, oend - 14 - 18);
    let (mut ip, mut op) = (0isize, base as isize);
    let mut zeros = 0u64;
    let lit = |o: &mut [u8], op: isize, ip: isize, n: usize| o[op as usize..op as usize + n].copy_from_slice(&src[ip as usize..ip as usize + n]);
    loop {
        let token = *src.get(usize::try_from(ip).ok()?)? as usize;
        ip += 1;
        let mut length = token >> 4;
        let (offset, mut ml);
        if length != RUN_MASK && ip < shortiend && op <= shortoend {
            // the shortcut: up to 14 literals, then a match of up to 18 bytes at an offset of 8 or more
            lit(o, op, ip, length);
            op += length as isize;
            ip += length as isize;
            ml = token & ML_MASK;
            offset = u16::from_le_bytes([src[ip as usize], src[ip as usize + 1]]) as usize;
            ip += 2;
            zeros += (offset == 0) as u64;
            if ml != ML_MASK && offset >= 8 && op - offset as isize >= low as isize {
                copy_match(o, op as usize, offset, ml + MINMATCH);
                op += (ml + MINMATCH) as isize;
                continue;
            }
        } else {
            if length == RUN_MASK {
                length += more(src, &mut ip, iend - RUN_MASK as isize, true)?;
            }
            let cpy = op + length as isize;
            if cpy > oend - MFLIMIT || ip + length as isize > iend - (2 + 1 + LASTLITERALS) {
                // the last literals: exactly to the block's end, inside the output
                if ip + length as isize != iend || cpy > oend {
                    return None;
                }
                lit(o, op, ip, length);
                op = cpy;
                break;
            }
            lit(o, op, ip, length);
            ip += length as isize;
            op = cpy;
            offset = u16::from_le_bytes([src[ip as usize], src[ip as usize + 1]]) as usize;
            ip += 2;
            zeros += (offset == 0) as u64;
            ml = token & ML_MASK;
        }
        if ml == ML_MASK {
            ml += more(src, &mut ip, iend - LASTLITERALS + 1, false)?;
        }
        let length = ml + MINMATCH;
        if op - (offset as isize) < low as isize {
            return None;
        }
        let cpy = op + length as isize;
        if cpy > oend - MATCH_SAFEGUARD && cpy > oend - LASTLITERALS {
            return None;
        }
        copy_match(o, op as usize, offset, length);
        op = cpy;
    }
    Some(((op as usize) - base, zeros))
}

/// `length` bytes at `op` from `offset` bytes back, byte by byte forward (a match may overlap itself); offset 0, which
/// the C decoder reads as the bytes it is writing, gives zeros there.
fn copy_match(o: &mut [u8], op: usize, offset: usize, length: usize) {
    if offset == 0 {
        o[op..op + length].fill(0);
        return;
    }
    for i in op..op + length {
        o[i] = o[i - offset];
    }
}
