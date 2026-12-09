//! Binding-local copies of the canonical encoders with bounded signal checkpoints.
//! Keep byte parity with unievent_evt::encode; the parity test includes wrap and vector boundaries.

//! Encoders: CD events to EVT 2.0 / 2.1 / 3.0 byte streams that this crate's decoders (and OpenEB) read back
//! exactly. Input must be time-sorted with `t >= 0`, inside the geometry, with x and y below 2048 (the 11-bit
//! address fields of every EVT format); anything else is refused. Decoding the output with `TimeBase::Absolute`
//! returns the input events in the same order. EVT 2.x write one max -> 0 TIME_HIGH pair per 2^34 us wrap crossed,
//! including the wraps before the first event, so time is kept across any number of wraps up to [`MAX_WRAPS`]. EVT 3.0
//! steps TIME_HIGH up from 0 before the first event, so times below [`MAX_EVT3_TIME`] are kept.

use unievent_evt::WordOrder;
use std::vec::Vec;
use unievent_core::Geometry;
use unievent_stream::EventSlice;

pub use unievent_evt::encode::{EncodeError, MAX_EVT3_TIME};

/// Largest number of EVT 2.x 2^34 us wraps (one TIME_HIGH pair each) an encoder writes, about 9 years of time.
pub const MAX_WRAPS: u64 = 1 << 14;
/// Coordinates must be below this: every EVT address field is 11 bits.
const FIELD: u16 = 1 << 11;

fn check(ev: &EventSlice) -> Result<(), EncodeError> {
    for i in 0..ev.len() {
        if i & 4095 == 0 { crate::signals::checkpoint(); }
        if ev.x[i] >= FIELD || ev.y[i] >= FIELD {
            return Err(EncodeError::Unrepresentable { index: i });
        }
        if ev.t[i] < 0 {
            return Err(EncodeError::NegativeTime { index: i });
        }
        if i > 0 && ev.t[i] < ev.t[i - 1] {
            return Err(EncodeError::NotSorted { index: i });
        }
        if !ev.geometry.contains(ev.x[i], ev.y[i]) || ev.p[i] > 1 {
            return Err(EncodeError::OutOfGeometry { index: i });
        }
    }
    Ok(())
}

/// EVT 2.0: one TIME_HIGH per change of `t >> 6` (plus the max -> 0 TIME_HIGH pair at a 2^34 us wrap), one
/// 32-bit CD word per event.
pub fn encode_evt2(ev: &EventSlice) -> Result<Vec<u8>, EncodeError> {
    check(ev)?;
    let mut out = Vec::with_capacity(ev.len() * 4 + 64);
    let mut th: Option<u64> = None;
    for i in 0..ev.len() {
        if i & 4095 == 0 { crate::signals::checkpoint(); }
        let t = ev.t[i] as u64;
        let hi = t >> 6;
        if th != Some(hi) {
            // Every 2^34 us wrap crossed (from 0 before the first event): the max -> 0 TIME_HIGH step a sensor emits.
            for _ in 0..wraps(th, hi, i)? {
                out.extend_from_slice(&((0x8u32 << 28) | 0x0FFF_FFFF).to_le_bytes());
                out.extend_from_slice(&(0x8u32 << 28).to_le_bytes());
            }
            out.extend_from_slice(&((0x8u32 << 28) | (hi & 0x0FFF_FFFF) as u32).to_le_bytes());
            th = Some(hi);
        }
        let w = (ev.p[i] as u32) << 28 | ((t & 63) as u32) << 22 | (ev.x[i] as u32) << 11 | ev.y[i] as u32;
        out.extend_from_slice(&w.to_le_bytes());
    }
    Ok(out)
}

/// 2^34 us wraps between the previous TIME_HIGH (`None`: time 0) and `hi` (both in 64 us units).
fn wraps(prev: Option<u64>, hi: u64, index: usize) -> Result<u64, EncodeError> {
    let n = (hi >> 28) - prev.map_or(0, |p| p >> 28);
    if n > MAX_WRAPS {
        return Err(EncodeError::Unrepresentable { index });
    }
    Ok(n)
}

/// EVT 2.1: consecutive events with the same (t, y, p) and the same 32-pixel block, in increasing x, share one
/// vector word. Order is preserved exactly.
pub fn encode_evt21(ev: &EventSlice, order: WordOrder) -> Result<Vec<u8>, EncodeError> {
    check(ev)?;
    let mut out = Vec::with_capacity(ev.len() * 8 + 64);
    let put = |out: &mut Vec<u8>, w: u64| {
        let w = if order == WordOrder::Legacy { w.rotate_left(32) } else { w };
        out.extend_from_slice(&w.to_le_bytes());
    };
    let mut th: Option<u64> = None;
    // Current vector: (t, y, p, x0, mask)
    let mut cur: Option<(u64, u16, u8, u16, u32)> = None;
    let flush = |out: &mut Vec<u8>, c: (u64, u16, u8, u16, u32)| {
        let (t, y, p, x0, mask) = c;
        put(out, (p as u64) << 60 | (t & 63) << 54 | (x0 as u64) << 43 | (y as u64) << 32 | mask as u64);
    };
    for i in 0..ev.len() {
        if i & 4095 == 0 { crate::signals::checkpoint(); }
        let (t, x, y, p) = (ev.t[i] as u64, ev.x[i], ev.y[i], ev.p[i]);
        let x0 = x & !31;
        let bit = 1u32 << (x - x0);
        if let Some(c) = cur.as_mut() {
            if c.0 == t && c.1 == y && c.2 == p && c.3 == x0 && bit > c.4 && (c.4 == 0 || bit > (1u32 << (31 - c.4.leading_zeros()))) {
                c.4 |= bit;
                continue;
            }
            let done = *c;
            flush(&mut out, done);
        }
        let hi = t >> 6;
        if th != Some(hi) {
            // Every 2^34 us wrap crossed (from 0 before the first event): OpenEB's EVT 2.1 rule counts a wrap only on
            // the max -> 0 step, which a sensor always emits (TIME_HIGH is continuous).
            for _ in 0..wraps(th, hi, i)? {
                put(&mut out, (0x8u64 << 60) | 0x0FFF_FFFFu64 << 32);
                put(&mut out, 0x8u64 << 60);
            }
            put(&mut out, (0x8u64 << 60) | (hi & 0x0FFF_FFFF) << 32);
            th = Some(hi);
        }
        cur = Some((t, y, p, x0, bit));
    }
    if let Some(c) = cur {
        flush(&mut out, c);
    }
    Ok(out)
}

/// EVT 3.0 with vectors: runs of events with the same (t, y, p) and increasing x become VECT_BASE_X + VECT_12,
/// VECT_12, VECT_8 groups when two or more fall in one 32-pixel window, otherwise EVT_ADDR_X words. TIME_HIGH
/// advances in steps of at most 2047, from 0 when the first time is 2^24 us or later, so a decoder detects every
/// 24-bit wrap.
pub fn encode_evt3(ev: &EventSlice) -> Result<Vec<u8>, EncodeError> {
    check(ev)?;
    let late = ev.t.partition_point(|&t| (t as u64) < MAX_EVT3_TIME);
    if late < ev.len() {
        return Err(EncodeError::TimeOutOfRange { index: late, limit: MAX_EVT3_TIME });
    }
    let g: Geometry = ev.geometry;
    let mut out: Vec<u8> = Vec::with_capacity(ev.len() * 4 + 64);
    let put = |out: &mut Vec<u8>, ty: u16, content: u32| out.extend_from_slice(&((ty << 12) | (content & 0xFFF) as u16).to_le_bytes());
    let mut high: Option<u64> = None; // absolute t >> 12
    let mut low = 0u64;
    let mut y_state: Option<u16> = None;
    let mut vb_state: Option<u32> = None; // decoder's VECT_BASE_X state (pol bit | base)
    let n = ev.len();
    let mut i = 0;
    while i < n {
        crate::signals::checkpoint();
        let (t, y, p) = (ev.t[i] as u64, ev.y[i], ev.p[i]);
        let target = t >> 12;
        let mut h = match high {
            Some(h) => h,
            None => {
                let start = if target < 4096 { target } else { 0 };
                put(&mut out, 0x8, start as u32);
                low = 0;
                start
            }
        };
        while h < target {
            crate::signals::checkpoint();
            h += (target - h).min(2047);
            put(&mut out, 0x8, (h & 0xFFF) as u32);
            low = 0;
        }
        high = Some(h);
        if t & 0xFFF != low {
            low = t & 0xFFF;
            put(&mut out, 0x6, low as u32);
        }
        if y_state != Some(y) {
            put(&mut out, 0x0, y as u32);
            y_state = Some(y);
        }
        // The run: same t, y, p and strictly increasing x.
        let mut j = i + 1;
        while j < n && ev.t[j] as u64 == t && ev.y[j] == y && ev.p[j] == p && ev.x[j] > ev.x[j - 1] {
            if j & 4095 == 0 { crate::signals::checkpoint(); }
            j += 1;
        }
        let mut k = i;
        while k < j {
            let x = ev.x[k] as u32;
            let width = g.width as u32;
            let mut m = k + 1;
            let base = if width >= 32 { x.min(width - 32) } else { x };
            while width >= 32 && m < j && (ev.x[m] as u32) < base + 32 {
                m += 1;
            }
            if width >= 32 && m - k >= 2 {
                let mut mask = 0u32;
                for e in k..m {
                    mask |= 1 << (ev.x[e] as u32 - base);
                }
                let vb = (p as u32) << 11 | base;
                if vb_state != Some(vb) {
                    put(&mut out, 0x3, vb);
                }
                put(&mut out, 0x4, mask & 0xFFF);
                put(&mut out, 0x4, (mask >> 12) & 0xFFF);
                put(&mut out, 0x5, (mask >> 24) & 0xFF);
                vb_state = Some(vb + 32);
                k = m;
            } else {
                put(&mut out, 0x2, (p as u32) << 11 | x);
                k += 1;
            }
        }
        i = j;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use unievent_evt::encode as native;

    fn compare(x: &[u16], y: &[u16], p: &[u8], t: &[i64], geometry: Geometry, evt3: bool) {
        let events = EventSlice { x, y, p, t, geometry };
        assert_eq!(encode_evt2(&events), native::encode_evt2(&events), "INTERRUPTIBLE_EVT2_MUST_MATCH_NATIVE");
        for order in [WordOrder::Native, WordOrder::Legacy] {
            assert_eq!(encode_evt21(&events, order), native::encode_evt21(&events, order), "INTERRUPTIBLE_EVT21_MUST_MATCH_NATIVE");
        }
        if evt3 { assert_eq!(encode_evt3(&events), native::encode_evt3(&events), "INTERRUPTIBLE_EVT3_MUST_MATCH_NATIVE"); }
    }

    #[test]
    fn today_interruptible_encoders_match_native() {
        let geometry = Geometry::new(2048, 2048);
        // Strictly increasing x runs include all EVT3 vector widths, repeated x and polarity changes.
        let x: Vec<u16> = (0..20_000).map(|i| (i % 93) as u16).collect();
        let y: Vec<u16> = (0..x.len()).map(|i| ((i / 93) % 3) as u16).collect();
        let p: Vec<u8> = (0..x.len()).map(|i| ((i / 186) % 2) as u8).collect();
        for start in [0, (1 << 24) - 64, 1 << 24] {
            let t: Vec<i64> = (0..x.len()).map(|i| start + i as i64 / 93).collect();
            compare(&x, &y, &p, &t, geometry, true);
        }
        for start in [(1 << 34) - 64, 1 << 34, (3 << 34) + 2] {
            let t: Vec<i64> = (0..x.len()).map(|i| start + i as i64 / 93).collect();
            compare(&x, &y, &p, &t, geometry, false);
        }
        compare(&[], &[], &[], &[], geometry, true);
        compare(&[1, 1, 1], &[1, 1, 1], &[1, 1, 1], &[1, 1, 2], geometry, true);
        compare(&[1, 2], &[1, 1], &[1, 1], &[0, (1 << 24) + 1], geometry, true);
        // Invalid arguments retain the native error and event index.
        for (x, y, p, t) in [(vec![1, 2], vec![1, 1], vec![1, 1], vec![2, 1]), (vec![1], vec![1], vec![1], vec![-1]), (vec![2048], vec![1], vec![1], vec![1]), (vec![1], vec![1], vec![2], vec![1]), (vec![1], vec![1], vec![1], vec![i64::MAX])] {
            compare(&x, &y, &p, &t, geometry, true);
        }
    }
}
