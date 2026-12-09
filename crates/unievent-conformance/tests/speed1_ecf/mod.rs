//! A model of the ECF chunk codec and an encoder for test chunks. The model is the decoder
//! before its speed rewrite (`ecf.rs`), one bounds-checked read per byte; the encoder writes the three
//! layouts the codec reads (ys, xs and ps packed together; ys runs with xs and ps packed; ys runs, x masks and p runs)
//! from events, as `ecf_codec.cpp` of prophesee-ai/hdf5_ecf lays them out.
#![allow(dead_code)]

#[derive(Debug, PartialEq, Eq)]
pub struct EcfError(pub &'static str);
type R<T> = Result<T, EcfError>;

/// The model's decode of one chunk: its events as (x, y, p, t), or an error.
pub fn model_decode(chunk: &[u8]) -> Result<Vec<(u16, u16, u8, i64)>, EcfError> {
    let h = u32_at(chunk, 0)?;
    let n = (h >> 2) as usize;
    if n > 65535 {
        return Err(EcfError("too many events in chunk"));
    }
    let mut ts = vec![0i64; n];
    let (mut ys, mut xs, mut ps) = (vec![0u16; n + 5], vec![0u16; n + 5], vec![0u8; n + 5]);
    let mut p = 4;
    p += decode_ts(&chunk[p..], &mut ts)?;
    if h & 2 != 0 {
        decode_ys_xs_ps_packed(&chunk[p..], n, &mut ys, &mut xs, &mut ps)?;
    } else {
        p += decode_ys(&chunk[p..], n, &mut ys)?;
        if h & 1 != 0 {
            decode_xs_ps_packed(&chunk[p..], n, &mut xs, &mut ps)?;
        } else {
            p += decode_xs_masked(&chunk[p..], n, &mut xs)?;
            decode_ps(&chunk[p..], n, &mut ps)?;
        }
    }
    Ok((0..n).map(|i| (xs[i], ys[i], ps[i], ts[i])).collect())
}

/// The layouts of a chunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    YsXsPsPacked,
    XsPsPacked,
    Masked,
}

/// One chunk of `ev` (times never decreasing) in `layout`.
pub fn encode(ev: &[(u16, u16, u8, i64)], layout: Layout) -> Vec<u8> {
    let n = ev.len();
    let bits = match layout { Layout::YsXsPsPacked => 2, Layout::XsPsPacked => 1, Layout::Masked => 0 };
    let mut out = ((n as u32) << 2 | bits).to_le_bytes().to_vec();
    // timestamps: the first, then runs of (delta, count); a delta past 14 is an escape of 4-bit digits
    let t0 = ev.first().map_or(0, |e| e.3);
    out.extend_from_slice(&t0.to_le_bytes());
    let (mut cur, mut i) = (t0, 0);
    while i < n {
        let t = ev[i].3;
        let c = ev[i..].iter().take_while(|e| e.3 == t).count();
        let mut d = (t - cur) as u64;
        if d > 14 {
            while d > 0 {
                out.push(0xF0 | (d & 15) as u8);
                d >>= 4;
            }
        }
        let d = d as u8;
        if c < 15 {
            out.push(d << 4 | c as u8);
        } else {
            out.push(d << 4 | 15);
            out.extend_from_slice(&(c as u16).to_le_bytes());
        }
        cur = t;
        i += c;
    }
    let runs = |out: &mut Vec<u8>, key: &dyn Fn(usize) -> u16, shift: u32, max: usize, wide: bool| {
        let mut i = 0;
        while i < n {
            let k = key(i);
            let c = (i..n).take_while(|&j| key(j) == k).count();
            if c < max {
                if wide { out.extend_from_slice(&(k << shift | c as u16).to_le_bytes()); } else { out.push((k << shift) as u8 | c as u8); }
            } else if wide {
                out.extend_from_slice(&(k << shift | max as u16).to_le_bytes());
                out.extend_from_slice(&(c as u16).to_le_bytes());
            } else {
                out.push((k << shift) as u8 | max as u8);
                out.extend_from_slice(&(c as u16).to_le_bytes());
            }
            i += c;
        }
    };
    match layout {
        Layout::YsXsPsPacked => {
            for g in ev.chunks(4) {
                let v: Vec<u32> = (0..4).map(|j| g.get(j).map_or(0, |e| (e.1 as u32) << 12 | (e.0 as u32) << 1 | e.2 as u32)).collect();
                let a = v[0] << 8 | (v[1] & 0xFF);
                let c = (v[1] >> 8) << 16 | (v[2] & 0xFFFF);
                let d = (v[2] >> 16) << 24 | v[3];
                for w in [a, c, d] {
                    out.extend_from_slice(&w.to_le_bytes());
                }
            }
        }
        Layout::XsPsPacked => {
            runs(&mut out, &|i| ev[i].1, 5, 31, true);
            for g in ev.chunks(4) {
                let v: Vec<u16> = (0..4).map(|j| g.get(j).map_or(0, |e| e.0 << 1 | e.2 as u16)).collect();
                let a = v[0] << 4 | (v[1] & 0xF);
                let c = (v[1] >> 4) << 8 | (v[2] & 0xFF);
                let d = (v[2] >> 8) << 12 | v[3];
                for w in [a, c, d] {
                    out.extend_from_slice(&w.to_le_bytes());
                }
            }
        }
        Layout::Masked => {
            runs(&mut out, &|i| ev[i].1, 5, 31, true);
            // x masks: an x, then the following events at x + 1 to x + 5, in order
            let mut i = 0;
            while i < n {
                let x = ev[i].0;
                let (mut m, mut last, mut k) = (0u16, 0u16, i + 1);
                while k < n && ev[k].0 > x + last && ev[k].0 <= x + 5 {
                    last = ev[k].0 - x;
                    m |= 1 << (5 - last);
                    k += 1;
                }
                out.extend_from_slice(&(x << 5 | m).to_le_bytes());
                i = k;
            }
            runs(&mut out, &|i| ev[i].2 as u16, 7, 127, false);
        }
    }
    out
}

fn u8_at(b: &[u8], p: usize) -> R<u8> {
    b.get(p).copied().ok_or(EcfError("read past end of chunk"))
}
fn u16_at(b: &[u8], p: usize) -> R<u16> {
    Ok(u16::from_le_bytes([u8_at(b, p)?, u8_at(b, p + 1)?]))
}
fn u32_at(b: &[u8], p: usize) -> R<u32> {
    Ok(u32::from_le_bytes([u8_at(b, p)?, u8_at(b, p + 1)?, u8_at(b, p + 2)?, u8_at(b, p + 3)?]))
}

fn decode_ts(b: &[u8], ts: &mut [i64]) -> R<usize> {
    let n = ts.len();
    let mut cur_t = i64::from_le_bytes(b.get(0..8).ok_or(EcfError("read past end of chunk"))?.try_into().unwrap());
    let mut p = 8;
    let mut i = 0;
    while i < n {
        let v = u8_at(b, p)?;
        let mut t = v >> 4;
        let mut c = (v & 15) as usize;
        if t != 15 {
            cur_t = cur_t.wrapping_add(t as i64);
            if c == 15 {
                c = u8_at(b, p + 1)? as usize | (u8_at(b, p + 2)? as usize) << 8;
                p += 2;
            }
            if c > n - i {
                return Err(EcfError("timestamp run past the event count"));
            }
            ts[i..i + c].fill(cur_t);
            i += c;
            p += 1;
        } else {
            // Escape: 4-bit digits of a large delta, little-endian, until a byte whose high nibble is not 15.
            let mut dt = 0u64;
            let mut j = 0;
            while t == 15 {
                if j >= 16 {
                    return Err(EcfError("timestamp delta too long"));
                }
                dt |= (c as u64) << (4 * j);
                p += 1;
                let v = u8_at(b, p)?;
                t = v >> 4;
                c = (v & 15) as usize;
                j += 1;
            }
            cur_t = cur_t.wrapping_add(dt as i64);
        }
    }
    Ok(p)
}

fn decode_ys(b: &[u8], n: usize, ys: &mut [u16]) -> R<usize> {
    let (mut p, mut i) = (0, 0);
    while i < n {
        let v = u16_at(b, p)?;
        let (y, mut c) = (v >> 5, (v & 31) as usize);
        if c == 31 {
            p += 2;
            c = u16_at(b, p)? as usize;
        }
        if c > n - i {
            return Err(EcfError("y run past the event count"));
        }
        ys[i..i + c].fill(y);
        i += c;
        p += 2;
    }
    Ok(p)
}

fn decode_ps(b: &[u8], n: usize, ps: &mut [u8]) -> R<usize> {
    let (mut p, mut i) = (0, 0);
    while i < n {
        let v = u8_at(b, p)?;
        let (pol, mut c) = (v >> 7, (v & 0x7F) as usize);
        if c == 0x7F {
            c = u8_at(b, p + 1)? as usize | (u8_at(b, p + 2)? as usize) << 8;
            p += 2;
        }
        if c > n - i {
            return Err(EcfError("polarity run past the event count"));
        }
        ps[i..i + c].fill(pol);
        i += c;
        p += 1;
    }
    Ok(p)
}

fn decode_xs_masked(b: &[u8], n: usize, xs: &mut [u16]) -> R<usize> {
    let (mut p, mut i) = (0, 0);
    while i < n {
        let v = u16_at(b, p)?;
        let (x, m) = (v >> 5, v & 31);
        xs[i] = x;
        i += 1;
        for j in 0..5u16 {
            if m & (1 << (4 - j)) != 0 {
                xs[i] = x.wrapping_add(j + 1);
                i += 1;
            }
        }
        p += 2;
    }
    Ok(p)
}

fn decode_xs_ps_packed(b: &[u8], n: usize, xs: &mut [u16], ps: &mut [u8]) -> R<usize> {
    let mut p = 0;
    for i in (0..n).step_by(4) {
        let (a, c, d) = (u16_at(b, p)?, u16_at(b, p + 2)?, u16_at(b, p + 4)?);
        let vs = [a >> 4, (a & 0xF) | ((c >> 8) << 4), (c & 0xFF) | ((d >> 12) << 8), d & 0xFFF];
        for (j, v) in vs.iter().enumerate() {
            xs[i + j] = v >> 1;
            ps[i + j] = (v & 1) as u8;
        }
        p += 6;
    }
    Ok(p)
}

fn decode_ys_xs_ps_packed(b: &[u8], n: usize, ys: &mut [u16], xs: &mut [u16], ps: &mut [u8]) -> R<usize> {
    let mut p = 0;
    for i in (0..n).step_by(4) {
        let (a, c, d) = (u32_at(b, p)?, u32_at(b, p + 4)?, u32_at(b, p + 8)?);
        let vs = [a >> 8, (a & 0xFF) | ((c >> 16) << 8), (c & 0xFFFF) | ((d >> 24) << 16), d & 0xFF_FFFF];
        for (j, v) in vs.iter().enumerate() {
            ys[i + j] = ((v >> 12) & 0x7FF) as u16;
            xs[i + j] = ((v >> 1) & 0x7FF) as u16;
            ps[i + j] = (v & 1) as u8;
        }
        p += 12;
    }
    Ok(p)
}
