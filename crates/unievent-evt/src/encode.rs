//! Encoders: CD events to EVT 2.0 / 2.1 / 3.0 byte streams that this crate's decoders (and OpenEB) read back
//! exactly. Input must be time-sorted with `t >= 0`, inside the geometry, with x and y below 2048 (the 11-bit
//! address fields of every EVT format); anything else is refused. Decoding the output with `TimeBase::Absolute`
//! returns the input events in the same order. EVT 2.x write one max -> 0 TIME_HIGH pair per 2^34 us wrap crossed,
//! including the wraps before the first event, so time is kept across any number of wraps up to [`MAX_WRAPS`]. EVT 3.0
//! steps TIME_HIGH up from 0 before the first event, so times below [`MAX_EVT3_TIME`] are kept.

use crate::evt21::WordOrder;
use alloc::vec::Vec;
use unievent_core::Geometry;
use unievent_stream::EventSlice;

#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum EncodeError {
    /// The event columns do not have equal lengths.
    ColumnLengths,
    NotSorted { index: usize },
    NegativeTime { index: usize },
    OutOfGeometry { index: usize },
    /// A value the format cannot hold: x or y >= 2048, or (EVT 2.x) more than [`MAX_WRAPS`] time wraps.
    Unrepresentable { index: usize },
    TimeOutOfRange { index: usize, limit: u64 },
}

impl core::fmt::Display for EncodeError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            EncodeError::ColumnLengths => write!(f, "event columns have different lengths"),
            EncodeError::NotSorted { index } => write!(f, "event {index}: time earlier than the event before it"),
            EncodeError::NegativeTime { index } => write!(f, "event {index}: negative time"),
            EncodeError::OutOfGeometry { index } => write!(f, "event {index}: pixel outside the geometry or polarity not 0 or 1"),
            EncodeError::Unrepresentable { index } => write!(f, "event {index}: a value the format cannot hold (x or y >= 2048, or too many time wraps)"),
            EncodeError::TimeOutOfRange { index, limit } => write!(f, "event {index}: time at or past {limit} us, which this format cannot reach from time 0"),
        }
    }
}

impl core::error::Error for EncodeError {}

/// Largest number of EVT 2.x 2^34 us wraps (one TIME_HIGH pair each) an encoder writes, about 9 years of time.
pub const MAX_WRAPS: u64 = 1 << 14;
pub const MAX_EVT3_TIME: u64 = 1 << 44;
/// Coordinates must be below this: every EVT address field is 11 bits.
const FIELD: u16 = 1 << 11;

pub fn time_origin(format: crate::EvtFormat, order: WordOrder, ev: &EventSlice) -> &'static [u8] {
    let Some(&t) = ev.t.first() else { return &[] };
    let t = t.max(0) as u64;
    match format {
        crate::EvtFormat::Evt2 if t >> 6 != 0 => &[0, 0, 0, 0x80],
        crate::EvtFormat::Evt21 if t >> 6 != 0 && order == WordOrder::Legacy => &[0, 0, 0, 0x80, 0, 0, 0, 0],
        crate::EvtFormat::Evt21 if t >> 6 != 0 => &[0, 0, 0, 0, 0, 0, 0, 0x80],
        crate::EvtFormat::Evt3 if (1..4096).contains(&(t >> 12)) => &[0, 0x80],
        _ => &[],
    }
}

fn check(ev: &EventSlice) -> Result<(), EncodeError> {
    if ev.x.len() != ev.len() || ev.y.len() != ev.len() || ev.p.len() != ev.len() {
        return Err(EncodeError::ColumnLengths);
    }
    for i in 0..ev.len() {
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
    let mut out = Vec::new();
    encode_evt2_into(ev, &mut out)?;
    Ok(out)
}

pub fn encode_evt2_into(ev: &EventSlice, out: &mut Vec<u8>) -> Result<(), EncodeError> {
    check(ev)?;
    out.clear();
    out.reserve(ev.len() * 4 + 64);
    let mut th: Option<u64> = None;
    for i in 0..ev.len() {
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
    Ok(())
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
    let mut out = Vec::new();
    encode_evt21_into(ev, order, &mut out)?;
    Ok(out)
}

pub fn encode_evt21_into(ev: &EventSlice, order: WordOrder, buf: &mut Vec<u8>) -> Result<(), EncodeError> {
    check(ev)?;
    let mut out = core::mem::take(buf);
    out.clear();
    out.reserve(ev.len() * 8 + 64);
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
    *buf = out;
    Ok(())
}

/// EVT 3.0 with vectors: runs of events with the same (t, y, p) and increasing x become VECT_BASE_X + VECT_12,
/// VECT_12, VECT_8 groups when two or more fall in one 32-pixel window, otherwise EVT_ADDR_X words. TIME_HIGH
/// advances in steps of at most 2047, from 0 when the first time is 2^24 us or later, so a decoder detects every
/// 24-bit wrap.
pub fn encode_evt3(ev: &EventSlice) -> Result<Vec<u8>, EncodeError> {
    let mut encoder = Evt3Encoder::new(ev)?;
    let mut out: Vec<u8> = Vec::with_capacity(ev.len() * 4 + 64);
    encoder.encode_into(&mut out, usize::MAX);
    Ok(out)
}

pub struct Evt3Encoder<'s, 'a> {
    ev: &'s EventSlice<'a>,
    i: usize,
    high: Option<u64>,
    low: u64,
    y_state: Option<u16>,
    vb_state: Option<u32>,
}

impl<'s, 'a> Evt3Encoder<'s, 'a> {
    pub fn new(ev: &'s EventSlice<'a>) -> Result<Self, EncodeError> {
        check(ev)?;
        let late = ev.t.partition_point(|&t| (t as u64) < MAX_EVT3_TIME);
        if late < ev.len() {
            return Err(EncodeError::TimeOutOfRange { index: late, limit: MAX_EVT3_TIME });
        }
        Ok(Self { ev, i: 0, high: None, low: 0, y_state: None, vb_state: None })
    }

    pub fn encode_into(&mut self, mut out: &mut Vec<u8>, limit: usize) -> bool {
        let ev = self.ev;
        let g: Geometry = ev.geometry;
        let put = |out: &mut Vec<u8>, ty: u16, content: u32| out.extend_from_slice(&((ty << 12) | (content & 0xFFF) as u16).to_le_bytes());
        let (mut high, mut low, mut y_state, mut vb_state) = (self.high, self.low, self.y_state, self.vb_state);
        let n = ev.len();
        let mut i = self.i;
        while i < n && out.len() < limit {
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
        (self.high, self.low, self.y_state, self.vb_state, self.i) = (high, low, y_state, vb_state, i);
        i < n
    }
}
