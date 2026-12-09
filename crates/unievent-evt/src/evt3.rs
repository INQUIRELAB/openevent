//! EVT 3.0 push decoder (16-bit little-endian words, stateful).
//!
//! Layout (docs.prophesee.ai/stable/data/encoding_formats/evt3.html; OpenEB `evt3_event_types.h`):
//!   type = bits 15..12, content = bits 11..0
//!   0x0 EVT_ADDR_Y   y = 10..0, orig = 11           0x2 EVT_ADDR_X   x = 10..0, pol = 11 (one event)
//!   0x3 VECT_BASE_X  x = 10..0, pol = 11            0x4 VECT_12 / 0x5 VECT_8: validity masks
//!   0x6 EVT_TIME_LOW time bits 11..0                0x8 EVT_TIME_HIGH time bits 23..12
//!   0xA EXT_TRIGGER  value = 0, id = 11..8          0xE OTHERS subtype = 11..0, then CONTINUED_12/12/4 payload
//!   (an OTHERS whose next word is not CONTINUED_12 carries no payload; a payload cut by another word is dropped and
//!   counted, OTHERS word included, and decoding resumes at that word, as OpenEB's `GrammarValidator` does)
//!   0x7 CONTINUED_4, 0xF CONTINUED_12
//!
//! Semantics follow OpenEB's default `EVT3Decoder<BasicCheckValidator>`:
//! - words before the first TIME_HIGH are dropped; the time shift is `(first TIME_HIGH - 1) << 12` (so shifted
//!   time starts at 4096 + TIME_LOW when the first TIME_HIGH is nonzero);
//! - a VECT_12 word starts a 3-word VECT_12, VECT_12, VECT_8 group (32-bit mask: 12 + 12 + 8 bits); it is dropped
//!   when no VECT_BASE_X was seen or base + 32 > width; the base then advances by 32. A VECT_12 or VECT_8 outside
//!   that pattern is decoded by the EVT 3.0 word table: its 12 or 8 mask bits at the base, which then advances by 12
//!   or 8 (dropped when no base was seen or base + 12 or 8 > width);
//! - events on rows with `y >= height` (incl. the orig bit) or after an EM address (type 0x1) are skipped;
//! - single ADDR_X events with `x >= width` are delivered (OpenEB does not check them) and counted as an anomaly;
//! - a wrap is counted when TIME_HIGH falls back by at least 2048 (half its 12-bit range); a smaller fall opens a
//!   clock epoch (a reset that lands 2048 or more units back is indistinguishable from a wrap in 24-bit time).
//!   Deliberate differences: (1) OpenEB decodes a group completed across two buffers in a separate pass and ignores a
//!   second incomplete group inside it; this decoder treats the stream as contiguous (chunk-independent). (2) A VECT_12
//!   not followed by VECT_12 and VECT_8 is one word of the word table, never the head of a group: OpenEB drops it
//!   (`GrammarValidator`) or reads the next words as its masks (default decoder); this decoder emits its 12 events,
//!   so a TIME_HIGH or an event after it is never read as a mask. Equal to OpenEB on 12-12-8 streams.

use crate::carry::{feed, Carry, Runner};
use crate::{open_epoch, Decoder, Epochs, EvtFormat, TimeBase};
use unievent_core::{EventCD, Geometry, Sink};
use unievent_evidence::DecodeCounters;

#[inline]
pub fn high_free_prefix(words: &[u8]) -> usize {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use core::arch::aarch64::*;
        let mut at = 0;
        let want = vdupq_n_u16(0x8);
        while at + 32 <= words.len() {
            let p = words.as_ptr().add(at);
            let a = vshrq_n_u16::<12>(vreinterpretq_u16_u8(vld1q_u8(p)));
            let b = vshrq_n_u16::<12>(vreinterpretq_u16_u8(vld1q_u8(p.add(16))));
            if vmaxvq_u16(vorrq_u16(vceqq_u16(a, want), vceqq_u16(b, want))) != 0 {
                break;
            }
            at += 32;
        }
        at
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let _ = words;
        0
    }
}

const POL: u32 = 1 << 11;
const NOT_POL: u32 = 0xF7FF;

#[derive(Clone, Debug)]
pub struct Evt3Decoder {
    base_set: bool, prefix: Option<(u64, u64)>,
    pre_y: bool, pre_vb: bool, orphan: bool, at_end: bool,
    shift: u64,
    shift_enabled: bool,
    loops: u64,
    high: u64,
    low: u64,
    y: u32,
    vect_base: u32,
    has_vect_base: bool,
    is_cd: bool,
    is_valid: bool,
    width: u32,
    height: u32,
    carry: Carry,
    counters: DecodeCounters,
    /// Last emitted CD time per master/slave source, before time shifting, in the current epoch.
    last_cd: [Option<u64>; 2],
    epochs: Epochs,
    wide: bool,
    backoff: usize,
    pending: isize,
    delivered: u64,
}

impl Evt3Decoder {
    pub fn prefix(&self) -> Option<(u64, u64)> { self.prefix }
    pub fn delivered(&self) -> u64 { self.delivered }
    pub fn prefix_orphaned(&self) -> bool { self.orphan }
    /// `geometry` is the header's sensor size (OpenEB needs it too: vectors are checked against the width,
    /// rows against the height).
    pub fn new(geometry: Geometry) -> Self {
        Self {
            base_set: false, prefix: None,
            pre_y: false, pre_vb: false, orphan: false, at_end: false,
            shift: 0,
            shift_enabled: true,
            loops: 0,
            high: 0,
            low: 0,
            y: 0,
            vect_base: 0,
            has_vect_base: false,
            is_cd: false,
            is_valid: false,
            width: geometry.width as u32,
            height: geometry.height as u32,
            carry: Carry::default(),
            counters: DecodeCounters::default(),
            last_cd: [None; 2],
            epochs: Epochs::new(),
            #[cfg(target_arch = "x86_64")]
            wide: wide::usable(),
            #[cfg(target_arch = "aarch64")]
            wide: true,
            #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
            wide: false,
            backoff: 0,
            pending: 0,
            delivered: 0,
        }
    }
    pub fn with_time_base(mut self, tb: TimeBase) -> Self {
        self.shift_enabled = tb == TimeBase::FirstTimeHigh;
        self
    }
    /// Continues the epochs of the decoder this one replaces: its first epoch opens as a restart.
    pub fn with_epochs(mut self, epochs: Epochs) -> Self {
        self.epochs = epochs;
        self
    }
    #[doc(hidden)]
    pub fn without_wide(mut self) -> Self {
        self.wide = false;
        self
    }
    #[doc(hidden)]
    pub fn wide(&self) -> bool {
        self.wide
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Evt3Highs {
    pub first: Option<u64>,
    pub last: u64,
    pub wraps: u64,
    pub serial: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Evt3Seam {
    time: (u64, u64, u64, u64),
    row: (u32, u32, bool, bool, bool),
    last_cd: [Option<u64>; 2],
    carry: ([u8; crate::carry::CARRY], usize),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VectorBase {
    Untouched,
    Set,
    Read,
}

impl Evt3Seam {
    pub fn equal_but_vector_base(&self, other: &Evt3Seam) -> bool {
        self.time == other.time && (self.row.0, self.row.3, self.row.4) == (other.row.0, other.row.3, other.row.4) && self.last_cd == other.last_cd && self.carry == other.carry
    }

    pub fn vector_base_use(&self, words: &[u8]) -> VectorBase {
        let (carry, n) = &self.carry;
        if n % 2 != 0 {
            return VectorBase::Read;
        }
        for w in carry[..*n].chunks_exact(2).chain(words.chunks_exact(2)) {
            match w[1] >> 4 {
                0x3 => return VectorBase::Set,
                0x4 | 0x5 => return VectorBase::Read,
                _ => {}
            }
        }
        VectorBase::Untouched
    }

    pub const WORDS: usize = 10;

    pub fn to_words(&self) -> [u64; Self::WORDS] {
        let (high, low, loops, shift) = self.time;
        let (y, vb, has_vb, is_cd, is_valid) = self.row;
        let mut c = [0u64; 2];
        for (i, b) in self.carry.0.iter().enumerate() {
            c[i / 8] |= (*b as u64) << (8 * (i % 8));
        }
        let flags = has_vb as u64 | (is_cd as u64) << 1 | (is_valid as u64) << 2 | (self.last_cd[0].is_some() as u64) << 3 | (self.last_cd[1].is_some() as u64) << 4 | (self.carry.1 as u64) << 8;
        [high, low, loops, shift, y as u64 | (vb as u64) << 32, flags, self.last_cd[0].unwrap_or(0), self.last_cd[1].unwrap_or(0), c[0], c[1]]
    }

    pub fn from_words(w: &[u64; Self::WORDS]) -> Option<Self> {
        let n = (w[5] >> 8) as usize;
        if n > crate::carry::CARRY || w[5] & !0xFF1F != 0 {
            return None;
        }
        let mut carry = [0u8; crate::carry::CARRY];
        for (i, b) in carry.iter_mut().enumerate() {
            *b = (w[8 + i / 8] >> (8 * (i % 8))) as u8;
        }
        Some(Self {
            time: (w[0], w[1], w[2], w[3]),
            row: (w[4] as u32, (w[4] >> 32) as u32, w[5] & 1 != 0, w[5] & 2 != 0, w[5] & 4 != 0),
            last_cd: [(w[5] & 8 != 0).then_some(w[6]), (w[5] & 16 != 0).then_some(w[7])],
            carry: (carry, n),
        })
    }
}

impl Evt3Decoder {
    pub fn highs(words: &[u8]) -> Evt3Highs {
        Self::scan_highs(words, true)
    }

    pub fn highs_through_marks(words: &[u8]) -> Evt3Highs {
        Self::scan_highs(words, false)
    }

    fn scan_highs(words: &[u8], marks_serial: bool) -> Evt3Highs {
        const LO: u64 = 0x000F_000F_000F_000F;
        const B4: u64 = 0x0010_0010_0010_0010;
        fn one(w: &[u8], h: &mut Evt3Highs, prev: &mut Option<u64>, marks_serial: bool) {
            let w = u16::from_le_bytes([w[0], w[1]]) as u32;
            match w >> 12 {
                0x8 => {
                    let new = (w & 0xFFF) as u64;
                    match *prev {
                        None => h.first = Some(new),
                        Some(p) if p >= 2048 + new => h.wraps += 1,
                        Some(p) if new < p => h.serial = true,
                        _ => {}
                    }
                    *prev = Some(new);
                    h.last = new;
                }
                0xA | 0xE => h.serial |= marks_serial,
                _ => {}
            }
        }
        let mut h = Evt3Highs::default();
        let mut prev: Option<u64> = None;
        let mut rest = words;
        while !rest.is_empty() {
            if !marks_serial {
                rest = &rest[high_free_prefix(rest)..];
            }
            let (head, tail) = rest.split_at(rest.len().min(32));
            rest = tail;
            let mut quads = head.chunks_exact(8);
            for c in &mut quads {
                let n = (u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) >> 12) & LO;
                let hit = |k: u64| (n ^ (k * 0x0001_0001_0001_0001)).wrapping_add(LO) & B4 != B4;
                if hit(0x8) || (marks_serial && (hit(0xA) || hit(0xE))) {
                    for w in c.chunks_exact(2) {
                        one(w, &mut h, &mut prev, marks_serial);
                    }
                }
            }
            for w in quads.remainder().chunks_exact(2) {
                one(w, &mut h, &mut prev, marks_serial);
            }
        }
        h
    }

    pub fn after_highs(at: (u64, u64), h: &Evt3Highs) -> Option<(u64, u64)> {
        if h.serial {
            return None;
        }
        let Some(first) = h.first else { return Some(at) };
        let wrap = at.0 >= 2048 + first;
        if !wrap && first < at.0 {
            return None;
        }
        Some((h.last, at.1 + wrap as u64 + h.wraps))
    }

    pub fn high_loops(&self) -> Option<(u64, u64)> {
        self.base_set.then_some((self.high, self.loops))
    }

    pub fn seam(&self) -> Evt3Seam {
        let mut carry = [0u8; crate::carry::CARRY];
        carry[..self.carry.len].copy_from_slice(&self.carry.buf[..self.carry.len]);
        Evt3Seam {
            time: (self.high, self.low, self.loops, self.shift),
            row: (self.y, self.vect_base, self.has_vect_base, self.is_cd, self.is_valid),
            last_cd: self.last_cd,
            carry: (carry, self.carry.len),
        }
    }

    pub fn fork_at(&self, (high, loops): (u64, u64)) -> Self {
        Self { high, loops, low: 0, y: 0, vect_base: 0, has_vect_base: false, is_cd: false, is_valid: false, carry: Carry::default(), counters: DecodeCounters::default(), last_cd: [None; 2], epochs: self.epochs.clone(), delivered: 0, ..*self }
    }

    pub fn resume(&self, s: &Evt3Seam) -> Self {
        let (high, low, loops, shift) = s.time;
        let (y, vect_base, has_vect_base, is_cd, is_valid) = s.row;
        let carry = Carry { buf: s.carry.0, len: s.carry.1 };
        Self { base_set: true, high, low, loops, shift, y, vect_base, has_vect_base, is_cd, is_valid, last_cd: s.last_cd, carry, counters: DecodeCounters::default(), epochs: self.epochs.clone(), delivered: 0, ..*self }
    }

    pub fn unread_carry(&mut self) -> usize {
        let n = self.carry.len;
        self.carry.len = 0;
        self.counters.bytes_in -= n as u64;
        n
    }

    pub fn keep_vector_base(&mut self, seam: &Evt3Seam) {
        (self.vect_base, self.has_vect_base) = (seam.row.1, seam.row.2);
    }

    pub fn restart_counters(&mut self) {
        self.counters = DecodeCounters::default();
        self.delivered = 0;
    }

    pub fn absorb(&mut self, range: &Evt3Decoder) {
        (self.high, self.low, self.loops, self.shift) = (range.high, range.low, range.loops, range.shift);
        (self.y, self.vect_base, self.has_vect_base, self.is_cd, self.is_valid) = (range.y, range.vect_base, range.has_vect_base, range.is_cd, range.is_valid);
        (self.last_cd, self.carry) = (range.last_cd, range.carry);
        self.counters.add(&range.counters);
        self.delivered += range.delivered;
    }
}

enum Others {
    /// The words seen so far are a prefix of a CONTINUED_12, CONTINUED_12, CONTINUED_4 payload: wait for more.
    Wait,
    /// A payload cut by another word after this many words (the OTHERS word included), counted.
    Malformed(usize),
    /// An event of this many words and its payload.
    Event(usize, u32),
}

/// An OTHERS word at `rest[0..2]`: payloadless when the next word is not CONTINUED_12; otherwise each continuation
/// word must have its type (OpenEB `GrammarValidator::validate_continue_12_12_4_pattern_impl`), and a cut payload is
/// dropped up to the first word of another type. Looks ahead only as far as the words decide.
#[cold]
#[inline(never)]
fn others(c: &mut DecodeCounters, rest: &[u8]) -> Others {
    let w = |i: usize| rest.get(2 * i..2 * i + 2).map(|b| u16::from_le_bytes([b[0], b[1]]) as u32);
    let want = [0xF, 0xF, 0x7];
    let mut payload = 0;
    for (k, ty) in want.into_iter().enumerate() {
        let Some(v) = w(k + 1) else { return Others::Wait };
        if v >> 12 != ty {
            if k == 0 {
                return Others::Event(1, 0);
            }
            c.malformed_continuation_words += k as u64 + 1;
            c.truncated_events_max += 1;
            return Others::Malformed(k + 1);
        }
        payload |= (v & if ty == 0x7 { 0xF } else { 0xFFF }) << (12 * k);
    }
    Others::Event(4, payload)
}

/// LOW may interleave between CD and other sources. Compare only emitted CD of one camera,
/// using full counted-wrap time; equal timestamps and repeated event content are valid.
#[inline]
fn observe_cd(previous: &mut Option<u64>, timestamp: u64, counters: &mut DecodeCounters) {
    if previous.is_some_and(|last| timestamp < last) {
        counters.cd_time_regressions += 1;
    }
    *previous = Some(timestamp);
}

const STAGE: usize = 1024;
const RUN_CLASSES: u32 = 1 << 0x0 | 1 << 0x2 | 1 << 0x3 | 1 << 0x6 | 1 << 0x8;
const RUN_STARTS: u32 = RUN_CLASSES | 1 << 0x4;
const NO_BASE: u32 = 1 << 31;
const SHORT_RUN: usize = 64;
const MAX_BACKOFF: usize = 1 << 15;

#[derive(Clone, Copy)]
struct Cols {
    x: *mut u16,
    y: *mut u16,
    p: *mut u8,
    t: *mut i64,
}

#[derive(Clone, Copy)]
struct Hot {
    y: u32,
    vb: u32,
    time: u64,
    last: u64,
    counts: u64,
}

#[inline(always)]
fn sel<T>(c: bool, a: T, b: T) -> T {
    core::hint::select_unpredictable(c, a, b)
}

/// # Safety
/// `stage` is valid for writes of `cap.min(STAGE)` records, and `wide` is true only where [`wide::usable`] is.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn cd_run(rest: &mut &[u8], h: &mut Hot, offset: u64, width: u32, height: u32, stage: *mut EventCD, cap: usize, wide: bool, cols: Option<Cols>) -> (usize, bool) {
    let out = stage.cast::<[u64; 2]>();
    let cap = cap.min(STAGE);
    let mut n = 0usize;
    #[cfg(target_arch = "x86_64")]
    if wide {
        let room = match cols {
            Some(c) => unsafe { wide::run::<true>(rest, h, offset, width, height, out, cap, &mut n, c) },
            None => unsafe { wide::run::<false>(rest, h, offset, width, height, out, cap, &mut n, Cols { x: core::ptr::null_mut(), y: core::ptr::null_mut(), p: core::ptr::null_mut(), t: core::ptr::null_mut() }) },
        };
        if room && n > 0 {
            return (n, true);
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = wide;
    let n_w = n;
    let Hot { mut y, mut vb, mut time, mut last, mut counts } = *h;
    let mut r = *rest;
    let mut full = true;
    while n < cap {
        full = false;
        let Some((head, tail)) = r.split_first_chunk::<2>() else { break };
        let w = u16::from_le_bytes(*head) as u32;
        let (ty, c) = (w >> 12, w & 0xFFF);
        if RUN_CLASSES >> ty & 1 == 0 {
            if ty != 0x4 || cap - n < 32 {
                full = ty == 0x4;
                break;
            }
            let [_, _, b0, b1, c0, c1, tail3 @ ..] = r else { break };
            let (b, d) = (u16::from_le_bytes([*b0, *b1]) as u32, u16::from_le_bytes([*c0, *c1]) as u32);
            let base = vb & (NO_BASE | NOT_POL);
            if (b & 0xF000 | (d & 0xF000) << 4) != 0x5_4000 || base + 32 > width {
                break;
            }
            let mut m = c | (b & 0xFFF) << 12 | (d & 0xFF) << 24;
            let any = m != 0;
            counts += (any & (time < last)) as u64;
            last = sel(any, time, last);
            let lo = (base as u64) | (y as u64) << 16 | ((vb >> 11 & 1) as u64) << 32;
            let t = time.wrapping_add(offset);
            while m != 0 {
                unsafe { out.add(n).write([lo + m.trailing_zeros() as u64, t]) };
                m &= m - 1;
                n += 1;
            }
            vb = vb.wrapping_add(32);
            r = tail3;
            continue;
        }
        let (is_y, is_x, is_vb, is_tl, is_th) = (ty == 0x0, ty == 0x2, ty == 0x3, ty == 0x6, ty == 0x8);
        let c64 = c as u64;
        if (is_y & (c >= height)) | (is_th & (c64 < time >> 12)) {
            break;
        }
        y = sel(is_y, c, y);
        vb = sel(is_vb, c, vb);
        time = sel(is_th & (c64 != time >> 12), c64 << 12, time);
        time = sel(is_tl, time & !0xFFF | c64, time);
        let x = c & 0x7FF;
        unsafe { out.add(n).write([x as u64 | (y as u64) << 16 | ((c >> 11) as u64) << 32, time.wrapping_add(offset)]) };
        n += is_x as usize;
        counts += (is_x & (time < last)) as u64 | ((is_x & (x >= width)) as u64) << 32;
        last = sel(is_x, time, last);
        r = tail;
    }
    *rest = r;
    *h = Hot { y, vb, time, last, counts };
    #[cfg(target_arch = "x86_64")]
    if let Some(c) = cols.filter(|_| n > n_w) {
        unsafe { wide::columns(out.add(n_w), n - n_w, c.x.add(n_w), c.y.add(n_w), c.p.add(n_w), c.t.add(n_w)) };
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (cols, n_w);
    (n, full || n == cap)
}

#[inline(never)]
fn lend_run<S: Sink>(sink: &mut S, rest: &mut &[u8], h: &mut Hot, offset: u64, width: u32, height: u32, wide: bool) -> Option<(usize, bool)> {
    let mut stage = core::mem::MaybeUninit::<[EventCD; STAGE]>::uninit();
    let st = stage.as_mut_ptr().cast::<EventCD>();
    if let Some(slots) = sink.cd_slots(STAGE).filter(|s| !s.is_empty()) {
        let (j, full) = unsafe { cd_run(rest, h, offset, width, height, st, slots.len(), wide, None) };
        slots[..j].copy_from_slice(unsafe { core::slice::from_raw_parts(st, j) });
        unsafe { sink.cd_commit_written(j, h.counts as u32 == 0) };
        Some((j, full))
    } else if let Some(mut sp) = sink.cd_spare(STAGE) {
        #[cfg(target_arch = "aarch64")]
        if wide {
            let (x, y, p, t) = sp.next_rows();
            let (j, full) = unsafe { neon::run(rest, h, offset, width, height, Cols { x, y, p, t }, sp.room()) };
            unsafe { sp.assume_pushed(j) };
            return Some((j, full));
        }
        #[cfg(target_arch = "x86_64")]
        if wide {
            let (x, y, p, t) = sp.next_rows();
            let (j, full) = unsafe { cd_run(rest, h, offset, width, height, st, sp.room(), wide, Some(Cols { x, y, p, t })) };
            unsafe { sp.assume_pushed(j) };
            return Some((j, full));
        }
        let (j, full) = unsafe { cd_run(rest, h, offset, width, height, st, sp.room(), wide, None) };
        let rows = unsafe { core::slice::from_raw_parts(st, j) };
        sp.fill(j, |i| (rows[i].x, rows[i].y, rows[i].p as u8, rows[i].t));
        Some((j, full))
    } else {
        None
    }
}

#[cfg(target_arch = "aarch64")]
#[path = "evt3_neon.rs"]
mod neon;

#[cfg(target_arch = "x86_64")]
mod wide {
    use super::{Cols, Hot, NOT_POL, NO_BASE};
    use core::arch::x86_64::*;
    use core::sync::atomic::{AtomicU8, Ordering};

    static STATE: AtomicU8 = AtomicU8::new(0);

    #[cfg(test)]
    extern crate std;
    #[cfg(test)]
    std::thread_local! {
        pub(super) static WINDOWS: core::cell::Cell<[usize; 2]> = const { core::cell::Cell::new([0; 2]) };
    }

    #[cfg(test)]
    fn tally(kind: usize) {
        WINDOWS.with(|c| {
            let mut v = c.get();
            v[kind] += 1;
            c.set(v);
        });
    }

    pub(super) fn usable() -> bool {
        if cfg!(miri) {
            return false;
        }
        match STATE.load(Ordering::Relaxed) {
            1 => false,
            2 => true,
            _ => {
                let u = detect();
                STATE.store(if u { 2 } else { 1 }, Ordering::Relaxed);
                u
            }
        }
    }

    fn detect() -> bool {
        #[cfg(miri)]
        return false;
        #[cfg(not(miri))]
        unsafe {
            if __cpuid(0).eax < 7 {
                return false;
            }
            let l1 = __cpuid(1).ecx;
            if l1 & (1 << 27) == 0 || l1 & (1 << 23) == 0 || _xgetbv(0) & 0xE6 != 0xE6 {
                return false;
            }
            let l7 = __cpuid_count(7, 0);
            l7.ebx & (1 << 16) != 0 && l7.ebx & (1 << 30) != 0 && l7.ecx & (1 << 12) != 0 && l7.ecx & (1 << 6) != 0
        }
    }

    static PAIR: [[u64; 8]; 2] = [[0, 8, 1, 9, 2, 10, 3, 11], [4, 12, 5, 13, 6, 14, 7, 15]];
    static IOTA16: [u16; 32] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31];
    static IOTA: [[u64; 8]; 2] = [[0, 1, 2, 3, 4, 5, 6, 7], [8, 9, 10, 11, 12, 13, 14, 15]];

    #[target_feature(enable = "avx512f,avx512bw,popcnt")]
    #[inline]
    unsafe fn up<const S: u32>(v: __m512i) -> __m512i {
        let z = _mm512_setzero_si512();
        match S {
            1 => _mm512_alignr_epi8::<14>(v, _mm512_alignr_epi64::<6>(v, z)),
            2 => _mm512_alignr_epi32::<15>(v, z),
            4 => _mm512_alignr_epi64::<7>(v, z),
            8 => _mm512_alignr_epi64::<6>(v, z),
            _ => _mm512_alignr_epi64::<4>(v, z),
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,popcnt")]
    #[inline]
    unsafe fn fill(v: __m512i, k: u32) -> (__m512i, u32) {
        unsafe {
            let (mut v, mut f) = (v, k);
            v = _mm512_mask_mov_epi16(v, !f, up::<1>(v));
            f |= f << 1;
            v = _mm512_mask_mov_epi16(v, !f, up::<2>(v));
            f |= f << 2;
            v = _mm512_mask_mov_epi16(v, !f, up::<4>(v));
            f |= f << 4;
            v = _mm512_mask_mov_epi16(v, !f, up::<8>(v));
            f |= f << 8;
            v = _mm512_mask_mov_epi16(v, !f, up::<16>(v));
            (v, f | f << 16)
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,popcnt")]
    #[inline]
    unsafe fn lane(v: __m512i, i: u32) -> u32 {
        _mm_cvtsi128_si32(_mm512_castsi512_si128(_mm512_permutexvar_epi16(_mm512_set1_epi16(i as i16), v))) as u32 & 0xFFFF
    }

    #[target_feature(enable = "avx512f,avx512bw,popcnt")]
    #[inline]
    unsafe fn descents(hv: __m512i, lv: __m512i, ke: u32, kl: u32, time: u64, last: u64) -> u32 {
        let k16 = |k: i16| _mm512_set1_epi16(k);
        let below = |a: __m512i, b: __m512i, p: __m512i, q: __m512i| _mm512_cmplt_epu16_mask(a, p) | _mm512_cmpeq_epi16_mask(a, p) & _mm512_cmplt_epu16_mask(b, q);
        unsafe {
            let th = _mm512_mask_mov_epi16(k16((time >> 12) as i16), !1u32, up::<1>(hv));
            let tl = _mm512_mask_mov_epi16(k16((time & 0xFFF) as i16), !1u32, up::<1>(lv));
            if below(hv, lv, th, tl) & kl == 0 && time >= last {
                return 0;
            }
            let (hx, fx) = fill(hv, ke);
            let (lx, _) = fill(lv, ke);
            let hx = _mm512_mask_mov_epi16(k16((last >> 12) as i16), fx, hx);
            let lx = _mm512_mask_mov_epi16(k16((last & 0xFFF) as i16), fx, lx);
            let hp = _mm512_mask_mov_epi16(k16((last >> 12) as i16), !1u32, up::<1>(hx));
            let lp = _mm512_mask_mov_epi16(k16((last & 0xFFF) as i16), !1u32, up::<1>(lx));
            below(hv, lv, hp, lp)
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,popcnt")]
    #[inline]
    unsafe fn tables<const J: i32>(basel: __m512i, yv: __m512i, pl: __m512i, hv: __m512i, lv: __m512i) -> (__m512i, __m512i) {
        let w = |v: __m512i| _mm512_cvtepu16_epi64(_mm512_extracti32x4_epi32::<J>(v));
        let lo = _mm512_or_si512(_mm512_or_si512(w(basel), _mm512_slli_epi64::<16>(w(yv))), _mm512_slli_epi64::<32>(w(pl)));
        (lo, _mm512_or_si512(_mm512_slli_epi64::<12>(w(hv)), w(lv)))
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512bitalg,avx512vbmi2,popcnt")]
    #[inline]
    #[allow(clippy::too_many_arguments)]
    unsafe fn octet<const J: i32>(c: __m512i, yv: __m512i, hv: __m512i, lv: __m512i, ke: u32, offset: __m512i, pair: (__m512i, __m512i), out: *mut [u64; 2], n: &mut usize) {
        unsafe {
            let m = (ke >> (8 * J)) as u8;
            let w = |v: __m512i| _mm512_cvtepu16_epi64(_mm512_extracti32x4_epi32::<J>(v));
            let (cx, y, hi, lo) = (w(c), w(yv), w(hv), w(lv));
            let rec = _mm512_or_si512(_mm512_or_si512(_mm512_and_si512(cx, _mm512_set1_epi64(0x7FF)), _mm512_slli_epi64::<16>(y)), _mm512_slli_epi64::<32>(_mm512_srli_epi64::<11>(cx)));
            let t = _mm512_maskz_compress_epi64(m, _mm512_add_epi64(_mm512_or_si512(_mm512_slli_epi64::<12>(hi), lo), offset));
            let rec = _mm512_maskz_compress_epi64(m, rec);
            let at = out.add(*n).cast::<__m512i>();
            _mm512_storeu_si512(at, _mm512_permutex2var_epi64(rec, pair.0, t));
            _mm512_storeu_si512(at.add(1), _mm512_permutex2var_epi64(rec, pair.1, t));
            *n += m.count_ones() as usize;
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512bitalg,avx512vbmi2,popcnt")]
    #[inline]
    #[allow(clippy::too_many_arguments)]
    unsafe fn spread(b: u64, m: u32, yp: u64, tm: u64, offset: u64, iota: (__m512i, __m512i), pair: (__m512i, __m512i), out: *mut [u64; 2], n: &mut usize) {
        unsafe {
            let lo = _mm512_set1_epi64((b | yp) as i64);
            let tv = _mm512_set1_epi64(tm.wrapping_add(offset) as i64);
            let a = _mm512_maskz_compress_epi64(m as u8, _mm512_add_epi64(lo, iota.0));
            let at = out.add(*n).cast::<__m512i>();
            _mm512_storeu_si512(at, _mm512_permutex2var_epi64(a, pair.0, tv));
            _mm512_storeu_si512(at.add(1), _mm512_permutex2var_epi64(a, pair.1, tv));
            *n += (m as u8).count_ones() as usize;
            let b2 = _mm512_maskz_compress_epi64((m >> 8) as u8, _mm512_add_epi64(lo, iota.1));
            _mm512_storeu_si512(out.add(*n).cast(), _mm512_permutex2var_epi64(b2, pair.0, tv));
            *n += (m >> 8).count_ones() as usize;
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vbmi2")]
    #[inline]
    unsafe fn tgroup<const G: i32>(hs: __m512i, ls: __m512i, off: __m512i, t: *mut i64, cnt: usize) {
        if cnt > 8 * G as usize {
            let w = |v: __m512i| _mm512_cvtepu16_epi64(_mm512_extracti32x4_epi32::<G>(v));
            let tv = _mm512_add_epi64(_mm512_or_si512(_mm512_slli_epi64::<12>(w(hs)), w(ls)), off);
            let m = (u32::MAX >> (32 - (cnt - 8 * G as usize).min(8))) as u8;
            unsafe { _mm512_mask_storeu_epi64(t.add(8 * G as usize), m, tv) };
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vbmi2")]
    #[inline]
    unsafe fn direct(c: __m512i, yv: __m512i, hv: __m512i, lv: __m512i, ke: u32, off: __m512i, o: Cols, j: usize) {
        let cnt = ke.count_ones() as usize;
        if cnt == 0 {
            return;
        }
        let live = u32::MAX >> (32 - cnt);
        unsafe {
            _mm512_mask_storeu_epi16(o.x.add(j).cast(), live, _mm512_maskz_compress_epi16(ke, _mm512_and_si512(c, _mm512_set1_epi16(0x7FF))));
            _mm512_mask_storeu_epi16(o.y.add(j).cast(), live, _mm512_maskz_compress_epi16(ke, yv));
            let ps = _mm512_cvtepi16_epi8(_mm512_maskz_compress_epi16(ke, _mm512_srli_epi16::<11>(c)));
            _mm512_mask_storeu_epi8(o.p.add(j).cast(), live as u64, _mm512_castsi256_si512(ps));
            let (hs, ls) = (_mm512_maskz_compress_epi16(ke, hv), _mm512_maskz_compress_epi16(ke, lv));
            let t = o.t.add(j);
            tgroup::<0>(hs, ls, off, t, cnt);
            tgroup::<1>(hs, ls, off, t, cnt);
            tgroup::<2>(hs, ls, off, t, cnt);
            tgroup::<3>(hs, ls, off, t, cnt);
        }
    }

    /// # Safety
    /// The CPU has AVX-512 F ([`usable`]), `rows` holds `n` records, and each column is valid for `n` writes.
    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn columns(rows: *const [u64; 2], n: usize, x: *mut u16, y: *mut u16, p: *mut u8, t: *mut i64) {
        unsafe {
            let (lo_at, t_at) = (_mm512_set_epi64(14, 12, 10, 8, 6, 4, 2, 0), _mm512_set_epi64(15, 13, 11, 9, 7, 5, 3, 1));
            let mut i = 0;
            while i + 8 <= n {
                let (a, b) = (_mm512_loadu_si512(rows.add(i).cast()), _mm512_loadu_si512(rows.add(i + 4).cast()));
                let lo = _mm512_permutex2var_epi64(a, lo_at, b);
                _mm512_storeu_si512(t.add(i).cast(), _mm512_permutex2var_epi64(a, t_at, b));
                _mm_storeu_si128(x.add(i).cast(), _mm512_cvtepi64_epi16(lo));
                _mm_storeu_si128(y.add(i).cast(), _mm512_cvtepi64_epi16(_mm512_srli_epi64::<16>(lo)));
                _mm_storel_epi64(p.add(i).cast(), _mm512_cvtepi64_epi8(_mm512_srli_epi64::<32>(lo)));
                i += 8;
            }
            while i < n {
                let [lo, tm] = rows.add(i).read();
                x.add(i).write(lo as u16);
                y.add(i).write((lo >> 16) as u16);
                p.add(i).write((lo >> 32) as u8);
                t.add(i).write(tm as i64);
                i += 1;
            }
        }
    }

    /// # Safety
    /// The CPU has AVX-512 F, BW, BITALG, VBMI2 and POPCNT ([`usable`]), and `out` is valid for writes of `cap` records.
    #[target_feature(enable = "avx512f,avx512bw,avx512bitalg,avx512vbmi2,popcnt")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn run<const C: bool>(rest: &mut &[u8], h: &mut Hot, offset: u64, width: u32, height: u32, out: *mut [u64; 2], cap: usize, n: &mut usize, oc: Cols) -> bool {
        let Hot { mut y, mut vb, mut time, mut last, mut counts } = *h;
        let mut room = false;
        let mut r = *rest;
        let mut j = *n;
        let off = _mm512_set1_epi64(offset as i64);
        let k16 = |k: i16| _mm512_set1_epi16(k);
        let (hgt, wid) = (k16(height.min(0xFFFF) as i16), k16(width.min(0xFFFF) as i16));
        let iota = (_mm512_loadu_si512(IOTA[0].as_ptr().cast()), _mm512_loadu_si512(IOTA[1].as_ptr().cast()));
        let pair = (_mm512_loadu_si512(PAIR[0].as_ptr().cast()), _mm512_loadu_si512(PAIR[1].as_ptr().cast()));
        let iota16 = _mm512_loadu_si512(IOTA16.as_ptr().cast());
        let mut ids = core::mem::MaybeUninit::<[u16; 32 * 12 + 32]>::uninit();
        let ids = ids.as_mut_ptr().cast::<u16>();
        let mut skip = 0u32;
        loop {
            if r.len() < 68 || cap - j < 48 {
                room = cap - j < 48;
                r = &r[2 * skip as usize..];
                break;
            }
            let v = unsafe { _mm512_loadu_si512(r.as_ptr().cast()) };
            let wa = u16::from_le_bytes([r[64], r[65]]) as u32;
            let wb = u16::from_le_bytes([r[66], r[67]]) as u32;
            let ty = _mm512_srli_epi16::<12>(v);
            let c = _mm512_and_si512(v, k16(0xFFF));
            let is = |k: i16| _mm512_cmpeq_epi16_mask(ty, k16(k));
            let sk = (1u32 << skip) - 1;
            let (ky, kx, kvb, ktl, kth) = (is(0x0), is(0x2), is(0x3), is(0x6), is(0x8));
            let (kv12, kv8) = (is(0x4) & !sk, is(0x5) & !sk);
            let (high, low) = ((time >> 12) as u32, (time & 0xFFF) as u32);
            let (yv, fy) = unsafe { fill(c, ky) };
            let yv = _mm512_mask_mov_epi16(k16(y as i16), fy, yv);
            let (hv0, fh) = unsafe { fill(c, kth) };
            let hv = _mm512_mask_mov_epi16(k16(high as i16), fh, hv0);
            let hprev = _mm512_mask_mov_epi16(k16(high as i16), !1u32, unsafe { up::<1>(hv) });
            let first = kth & kth.wrapping_neg();
            let kchg = kth & !first & _mm512_cmpneq_epi16_mask(c, unsafe { up::<1>(hv0) });
            let src = ktl | kchg;
            let (lv, fl) = unsafe { fill(_mm512_maskz_mov_epi16(ktl, c), src) };
            let lv = _mm512_mask_mov_epi16(k16(low as i16), fl, lv);
            let from = !first.wrapping_sub(1) & if first == 0 { 0 } else { !0 };
            let next = src & from;
            let upto = if next == 0 { !0u32 } else { next.wrapping_sub(1) & !next };
            let reset = if first & _mm512_cmpneq_epi16_mask(c, k16(high as i16)) != 0 { from & upto } else { 0 };
            let lv = _mm512_mask_mov_epi16(lv, reset, _mm512_setzero_si512());
            let ks = kv12 & !(kv12 << 1);
            let mut mm = (kv12 ^ (ks | ks << 1)) | (kv8 ^ (ks << 2));
            if ks >> 31 != 0 && (wa >> 12 != 0x4 || wb >> 12 != 0x5) {
                mm |= 1 << 31;
            }
            if ks >> 30 & 1 != 0 && wa >> 12 != 0x5 {
                mm |= 1 << 30;
            }
            let anyv = (kv12 | kv8 | kvb) != 0;
            let (g32, vbf, vbg, basev, badg) = if anyv {
                let mut gv = _mm512_maskz_mov_epi16(ks, k16(1));
                unsafe {
                    gv = _mm512_add_epi16(gv, up::<1>(gv));
                    gv = _mm512_add_epi16(gv, up::<2>(gv));
                    gv = _mm512_add_epi16(gv, up::<4>(gv));
                    gv = _mm512_add_epi16(gv, up::<8>(gv));
                    gv = _mm512_add_epi16(gv, up::<16>(gv));
                }
                let g32 = _mm512_slli_epi16::<5>(gv);
                let (vbf, fvb) = unsafe { fill(_mm512_sub_epi16(c, g32), kvb) };
                let vbf = _mm512_mask_mov_epi16(k16(vb as i16), fvb, vbf);
                let vbg = _mm512_sub_epi16(_mm512_add_epi16(vbf, g32), k16(32));
                let basev = _mm512_and_si512(vbg, k16(NOT_POL as i16));
                let nobase = if vb & NO_BASE != 0 { !fvb } else { 0 };
                let badg = ks & (_mm512_cmpgt_epu16_mask(_mm512_add_epi16(basev, k16(32)), wid) | nobase);
                (g32, vbf, vbg, basev, badg)
            } else {
                let z = _mm512_setzero_si512();
                (z, k16(vb as i16), z, z, 0)
            };
            let mut stop = !(ky | kx | kvb | kv12 | kv8 | ktl | kth | sk) | ky & _mm512_cmpge_epu16_mask(c, hgt) | kth & _mm512_cmplt_epu16_mask(c, hprev) | badg;
            if mm != 0 {
                let f = mm.trailing_zeros();
                let g = ks & (u32::MAX >> (31 - f));
                stop |= 1 << match 31u32.checked_sub(g.leading_zeros()) {
                    Some(s) if s + 2 >= f => s,
                    _ => f,
                };
            }
            let len = stop.trailing_zeros();
            if len == 0 {
                break;
            }
            let kl = u32::MAX >> (32 - len);
            let tail = if len == 32 { ks >> 30 } else { 0 };
            if (kv12 | kv8) & kl == 0 {
                #[cfg(test)]
                tally(0);
                let ke = kx & kl;
                let down = unsafe { descents(hv, lv, ke, kl, time, last) };
                counts += (ke & down).count_ones() as u64 | ((ke & _mm512_cmpge_epu16_mask(_mm512_and_si512(c, k16(0x7FF)), wid)).count_ones() as u64) << 32;
                if ke != 0 {
                    let e = 31 - ke.leading_zeros();
                    last = (unsafe { lane(hv, e) } as u64) << 12 | unsafe { lane(lv, e) } as u64;
                }
                if C {
                    unsafe { direct(c, yv, hv, lv, ke, off, oc, j) };
                    j += ke.count_ones() as usize;
                } else {
                    unsafe {
                        octet::<0>(c, yv, hv, lv, ke, off, pair, out, &mut j);
                        octet::<1>(c, yv, hv, lv, ke, off, pair, out, &mut j);
                        octet::<2>(c, yv, hv, lv, ke, off, pair, out, &mut j);
                        octet::<3>(c, yv, hv, lv, ke, off, pair, out, &mut j);
                    }
                }
            } else {
                let offv = _mm512_or_si512(_mm512_maskz_mov_epi16(ks << 1, k16(12)), _mm512_maskz_mov_epi16(ks << 2, k16(24)));
                let basel = _mm512_mask_blend_epi16(kx, _mm512_add_epi16(basev, offv), _mm512_and_si512(c, k16(0x7FF)));
                let maskl = _mm512_maskz_mov_epi16(kl, _mm512_or_si512(_mm512_or_si512(_mm512_maskz_mov_epi16(kv12, c), _mm512_maskz_mov_epi16(kv8, _mm512_and_si512(c, k16(0xFF)))), _mm512_maskz_mov_epi16(kx, k16(1))));
                let more = match tail {
                    2 => (wa & 0xFFF).count_ones() + (wb & 0xFF).count_ones(),
                    1 => (wa & 0xFF).count_ones(),
                    _ => 0,
                };
                let inner = _mm512_reduce_add_epi32(_mm512_madd_epi16(_mm512_popcnt_epi16(maskl), k16(1))) as usize;
                if inner + more as usize + 16 > cap - j {
                    room = true;
                    r = &r[2 * skip as usize..];
                    break;
                }
                #[cfg(test)]
                tally(1);
                let pl = _mm512_mask_blend_epi16(kx, _mm512_and_si512(_mm512_srli_epi16::<11>(vbg), k16(1)), _mm512_srli_epi16::<11>(c));
                let kev = _mm512_test_epi16_mask(maskl, maskl);
                let down = unsafe { descents(hv, lv, kev, kl, time, last) };
                counts += (kev & down).count_ones() as u64 | ((kx & kl & _mm512_cmpge_epu16_mask(_mm512_and_si512(c, k16(0x7FF)), wid)).count_ones() as u64) << 32;
                if kev != 0 {
                    let e = 31 - kev.leading_zeros();
                    last = (unsafe { lane(hv, e) } as u64) << 12 | unsafe { lane(lv, e) } as u64;
                }
                let t0 = unsafe { tables::<0>(basel, yv, pl, hv, lv) };
                let t1 = unsafe { tables::<1>(basel, yv, pl, hv, lv) };
                let t2 = unsafe { tables::<2>(basel, yv, pl, hv, lv) };
                let t3 = unsafe { tables::<3>(basel, yv, pl, hv, lv) };
                let mut nz = _mm512_test_epi32_mask(maskl, maskl);
                let mut cnt = 0usize;
                while nz != 0 {
                    let ch = nz.trailing_zeros();
                    nz &= nz - 1;
                    let m = _mm512_cvtsi512_si32(_mm512_permutexvar_epi32(_mm512_set1_epi32(ch as i32), maskl)) as u32;
                    let v = _mm512_maskz_compress_epi16(m, _mm512_add_epi16(iota16, k16((32 * ch) as i16)));
                    unsafe { _mm512_storeu_si512(ids.add(cnt).cast(), v) };
                    cnt += m.count_ones() as usize;
                }
                let mut k = 0;
                while k < cnt {
                    let idv = _mm512_cvtepu16_epi64(unsafe { _mm_loadu_si128(ids.add(k).cast()) });
                    let ln = _mm512_srli_epi64::<4>(idv);
                    let hi = _mm512_test_epi64_mask(ln, _mm512_set1_epi64(16));
                    let lo = _mm512_mask_blend_epi64(hi, _mm512_permutex2var_epi64(t0.0, ln, t1.0), _mm512_permutex2var_epi64(t2.0, ln, t3.0));
                    let lo = _mm512_add_epi64(lo, _mm512_and_si512(idv, _mm512_set1_epi64(15)));
                    let t = _mm512_mask_blend_epi64(hi, _mm512_permutex2var_epi64(t0.1, ln, t1.1), _mm512_permutex2var_epi64(t2.1, ln, t3.1));
                    let t = _mm512_add_epi64(t, off);
                    if C {
                        let i = j + k;
                        unsafe {
                            if cnt - k >= 8 {
                                _mm512_storeu_si512(oc.t.add(i).cast(), t);
                                _mm_storeu_si128(oc.x.add(i).cast(), _mm512_cvtepi64_epi16(lo));
                                _mm_storeu_si128(oc.y.add(i).cast(), _mm512_cvtepi64_epi16(_mm512_srli_epi64::<16>(lo)));
                                _mm_storel_epi64(oc.p.add(i).cast(), _mm512_cvtepi64_epi8(_mm512_srli_epi64::<32>(lo)));
                            } else {
                                let m = ((1u32 << (cnt - k)) - 1) as u8;
                                _mm512_mask_storeu_epi64(oc.t.add(i).cast(), m, t);
                                _mm512_mask_cvtepi64_storeu_epi16(oc.x.add(i).cast(), m, lo);
                                _mm512_mask_cvtepi64_storeu_epi16(oc.y.add(i).cast(), m, _mm512_srli_epi64::<16>(lo));
                                _mm512_mask_cvtepi64_storeu_epi8(oc.p.add(i).cast(), m, _mm512_srli_epi64::<32>(lo));
                            }
                        }
                    } else {
                        let at = unsafe { out.add(j + k) }.cast::<__m512i>();
                        unsafe {
                            _mm512_storeu_si512(at, _mm512_permutex2var_epi64(lo, pair.0, t));
                            _mm512_storeu_si512(at.add(1), _mm512_permutex2var_epi64(lo, pair.1, t));
                        }
                    }
                    k += 8;
                }
                j += cnt;
                let j0 = j;
                if tail != 0 {
                    let pick = |v: __m512i| _mm_cvtsi128_si64(_mm512_castsi512_si128(_mm512_permutexvar_epi64(_mm512_set1_epi64(5 + tail as i64), v))) as u64;
                    let (b, tm) = (pick(t3.0), pick(t3.1));
                    let cont = if tail == 2 { [(12, wa & 0xFFF), (24, wb & 0xFF)] } else { [(24, wa & 0xFF), (0, 0)] };
                    for (o, m) in cont {
                        if m != 0 {
                            counts += (tm < last) as u64;
                            last = tm;
                            unsafe { spread(b + o, m, 0, tm, offset, iota, pair, out, &mut j) };
                        }
                    }
                }
                if C && j > j0 {
                    unsafe { columns(out.add(j0), j - j0, oc.x.add(j0), oc.y.add(j0), oc.p.add(j0), oc.t.add(j0)) };
                }
            }
            let e = len - 1;
            y = unsafe { lane(yv, e) };
            time = (unsafe { lane(hv, e) } as u64) << 12 | unsafe { lane(lv, e) } as u64;
            if anyv {
                vb = unsafe { lane(_mm512_add_epi16(vbf, g32), e) } | if vb & NO_BASE != 0 && kvb & kl == 0 { NO_BASE } else { 0 };
            }
            if len < 32 {
                r = &r[2 * len as usize..];
                break;
            }
            r = &r[64..];
            skip = tail;
        }
        *rest = r;
        *n = j;
        *h = Hot { y, vb, time, last, counts };
        room
    }
}

impl Runner for Evt3Decoder {
    #[inline(always)]
    fn run<S: Sink>(&mut self, bytes: &[u8], sink: &mut S) -> usize {
        let n = bytes.len() & !1;
        let rd = |i: usize| u16::from_le_bytes([bytes[i], bytes[i + 1]]) as u32;
        let mut i = 0;
        if !self.base_set {
            while i < n {
                let w = rd(i);
                if w >> 12 == 0x8 {
                    let mut t = (w & 0xFFF) as u64;
                    if t > 0 {
                        t -= 1;
                    }
                    self.shift = t << 12;
                    self.high = t;
                    self.base_set = true; self.prefix.get_or_insert((self.counters.words_before_base, self.counters.events_before_base));
                    let shift = if self.shift_enabled { self.shift } else { 0 };
                    open_epoch(&mut self.epochs, false, ((w as u64 & 0xFFF) << 12).wrapping_sub(shift) as i64, sink);
                    break; // the TIME_HIGH word itself is decoded below
                }
                match w >> 12 {
                    0x0 => self.pre_y = true,
                    0x2 => self.orphan |= !self.pre_y,
                    0x3 => { self.orphan |= !self.pre_y; self.pre_vb = true; }
                    0x4 | 0x5 => self.orphan |= !self.pre_vb,
                    _ => {}
                }
                self.counters.words_before_base += 1;
                self.counters.events_before_base += match w >> 12 {
                    0x2 => 1,
                    0x4 => (w & 0xFFF).count_ones() as u64,
                    0x5 => (w & 0xFF).count_ones() as u64,
                    _ => 0,
                };
                i += 2;
            }
            if !self.base_set {
                return i;
            }
        }
        // Hot state in locals (registers), written back at the end; the timestamp is recomputed only when
        // TIME_HIGH or TIME_LOW changes it. Slice patterns read words without bounds checks.
        let (mut y, mut vb, mut has_vb, mut is_cd, mut is_valid) = (self.y, self.vect_base, self.has_vect_base, self.is_cd, self.is_valid);
        let (mut high, mut low, mut loops) = (self.high, self.low, self.loops);
        let mut last_cd = self.last_cd;
        let mut shift = if self.shift_enabled { self.shift } else { 0 };
        let (width, height) = (self.width, self.height);
        let now = |loops: u64, high: u64, low: u64, shift: u64| ((loops << 24) | (high << 12) | low).wrapping_sub(shift) as i64;
        let mut t = now(loops, high, low, shift);
        let mut rest = &bytes[i..n];
        let mut out = 0u64;
        let mut retry = if height <= 2048 { rest.len() as isize - self.pending } else { isize::MIN };
        macro_rules! single {
            ($mask:expr, $bits:expr) => {{
                let mask: u32 = $mask;
                if !is_valid {
                    if is_cd {
                        self.counters.out_of_range_words += 1;
                        self.counters.out_of_range_events += mask.count_ones() as u64;
                    } else {
                        self.counters.unsupported_class_events += mask.count_ones() as u64;
                    }
                } else {
                    let base = vb & NOT_POL;
                    if !has_vb || base + $bits > width {
                        has_vb = false;
                        self.counters.invalid_vector_words += 1;
                        self.counters.invalid_vector_events += mask.count_ones() as u64;
                    } else {
                        if mask != 0 {
                            observe_cd(&mut last_cd[(y >> 11) as usize], (loops << 24) | (high << 12) | low, &mut self.counters);
                        }
                        sink.cd_vector(base as u16, y as u16, (vb & POL != 0) as u8, t, mask);
                    }
                    vb = vb.wrapping_add($bits);
                }
            }};
        }
        'run: loop {
            let lt = last_cd[0].unwrap_or(0);
            if rest.len() as isize <= retry && is_valid && lt >> 24 <= loops && rest.len() >= 2 && RUN_STARTS >> (rest[1] >> 4) & 1 != 0 {
                let before = rest.len();
                let last = if lt >> 24 == loops { lt & 0xFF_FFFF } else { 0 };
                let mut h = Hot { y, vb: vb & 0xFFFF | if has_vb { 0 } else { NO_BASE }, time: high << 12 | low, last, counts: 0 };
                let mut r = rest;
                let ran = lend_run(sink, &mut r, &mut h, (loops << 24).wrapping_sub(shift), width, height, self.wide);
                rest = r;
                if let Some((j, full)) = ran {
                    out += j as u64;
                    (y, vb, has_vb, high, low) = (h.y, h.vb & 0xFFFF, h.vb & NO_BASE == 0, h.time >> 12, h.time & 0xFFF);
                    if j > 0 {
                        last_cd[0] = Some(loops << 24 | h.last);
                    }
                    self.counters.cd_time_regressions += h.counts & 0xFFFF_FFFF;
                    self.counters.x_beyond_width_events += h.counts >> 32;
                    t = now(loops, high, low, shift);
                    if full && j > 0 {
                        self.backoff = 0;
                        continue 'run;
                    }
                }
                if ran.is_none() || before - rest.len() < 2 * SHORT_RUN {
                    self.backoff = (2 * self.backoff).clamp(8, MAX_BACKOFF);
                    retry = rest.len() as isize - 2 * self.backoff as isize;
                } else {
                    self.backoff = 0;
                }
            }
            loop {
                let (w, tail) = match rest {
                    [a, b, tail @ ..] => (u16::from_le_bytes([*a, *b]) as u32, tail),
                    _ => break 'run,
                };
                let content = w & 0xFFF;
                let ty = w >> 12;
                // An if-chain ordered by frequency (ADDR_X, TIME_LOW, ADDR_Y, VECT_12, VECT_BASE_X) predicts better
                // than a jump table on the type nibble.
                if ty == 0x2 {
                    if is_valid {
                        // OpenEB delivers x beyond the width (rows and vectors are checked, single events are not);
                        // kept for parity, counted as an anomaly.
                        let x = content & 0x7FF;
                        if x >= width {
                            self.counters.x_beyond_width_events += 1;
                        }
                        observe_cd(&mut last_cd[(y >> 11) as usize], (loops << 24) | (high << 12) | low, &mut self.counters);
                        out += 1;
                        sink.cd(x as u16, y as u16, ((content >> 11) & 1) as u8, t);
                    } else if is_cd {
                        self.counters.out_of_range_words += 1;
                        self.counters.out_of_range_events += 1;
                    } else {
                        self.counters.unsupported_class_events += 1;
                    }
                    rest = tail;
                } else if ty == 0x6 {
                    low = content as u64;
                    t = now(loops, high, low, shift);
                    rest = tail;
                } else if ty == 0x0 {
                    y = content;
                    is_cd = true;
                    is_valid = y < height;
                    rest = tail;
                    if is_valid && rest.len() as isize <= retry {
                        continue 'run;
                    }
                    // Most rows hold one event: an ADDR_X right after its ADDR_Y is decoded here, one trip through the
                    // type chain for both words (the ADDR_X branch above, word for word).
                    if let [a, b, tail2 @ ..] = rest {
                        if *b >> 4 == 0x2 && is_valid {
                            let content = u16::from_le_bytes([*a, *b]) as u32 & 0xFFF;
                            let x = content & 0x7FF;
                            if x >= width {
                                self.counters.x_beyond_width_events += 1;
                            }
                            observe_cd(&mut last_cd[(y >> 11) as usize], (loops << 24) | (high << 12) | low, &mut self.counters);
                            sink.cd(x as u16, y as u16, ((content >> 11) & 1) as u8, t);
                            out += 1;
                            rest = tail2;
                        }
                    }
                } else if ty == 0x4 {
                    let grouped = match rest {
                        [_, _, b0, b1, c0, c1, ..] => (u16::from_le_bytes([*b0, *b1]) as u32 & 0xF000 | (u16::from_le_bytes([*c0, *c1]) as u32 & 0xF000) << 4) == 0x5_4000,
                        [_, _, _, b1] if *b1 >> 4 != 0x4 => false,
                        _ if self.at_end => false,
                        _ => break 'run,
                    };
                    if !grouped {
                        single!(content, 12);
                        rest = tail;
                        continue;
                    }
                    let [_, _, b0, b1, c0, c1, tail3 @ ..] = rest else { break 'run };
                    let (b, c) = (u16::from_le_bytes([*b0, *b1]) as u32, u16::from_le_bytes([*c0, *c1]) as u32);
                    let mask = content | (b & 0xFFF) << 12 | (c & 0xFF) << 24;
                    rest = tail3;
                    if !is_valid {
                        if is_cd {
                            self.counters.out_of_range_words += 1;
                            self.counters.out_of_range_events += mask.count_ones() as u64;
                        } else {
                            self.counters.unsupported_class_events += mask.count_ones() as u64;
                        }
                        continue;
                    }
                    let base = vb & NOT_POL;
                    if !has_vb || base + 32 > width {
                        has_vb = false;
                        self.counters.invalid_vector_words += 1;
                        self.counters.invalid_vector_events += mask.count_ones() as u64;
                    } else {
                        if mask != 0 {
                            observe_cd(&mut last_cd[(y >> 11) as usize], (loops << 24) | (high << 12) | low, &mut self.counters);
                        }
                        sink.cd_vector(base as u16, y as u16, (vb & POL != 0) as u8, t, mask);
                        out += mask.count_ones() as u64;
                    }
                    vb = vb.wrapping_add(32);
                } else if ty == 0x3 {
                    vb = content;
                    has_vb = true;
                    rest = tail;
                } else if ty == 0x8 {
                    let new = content as u64;
                    let prev = high;
                    // OpenEB BasicCheckValidator: report a non-monotonic TIME_HIGH that is not a wrap.
                    if !(prev == 0xFFF && new == 0) && new < prev && (new as i64 - prev as i64 + 0xFFF) >= 0xFF {
                        self.counters.time_high_discrepancies += 1;
                    }
                    if prev >= 2048 + new {
                        loops += 1;
                        self.counters.time_loops += 1;
                    } else if new < prev {
                        last_cd = [None; 2];
                        loops = 0;
                        self.shift = new.saturating_sub(1) << 12;
                        shift = if self.shift_enabled { self.shift } else { 0 };
                        open_epoch(&mut self.epochs, true, now(loops, new, 0, shift), sink);
                    }
                    if prev != new {
                        low = 0;
                    }
                    high = new;
                    t = now(loops, high, low, shift);
                    rest = tail;
                } else if ty == 0xA {
                    sink.trigger(t, ((content >> 8) & 0xF) as u8, content & 1 == 1);
                    rest = tail;
                } else if ty == 0xE {
                    if content <= 9 {
                        rest = tail;
                        continue;
                    }
                    match others(&mut self.counters, rest) {
                        Others::Wait => break 'run,
                        Others::Malformed(words) => rest = &rest[2 * words..],
                        Others::Event(words, payload) => {
                            sink.others(t, content as u16, payload);
                            rest = &rest[2 * words..];
                        }
                    }
                } else {
                    // EM ADDR_Y (0x1) leaves CD mode; VECT_8 and CONTINUED outside a group (0x5, 0x7, 0xF) are stored
                    // and ignored by OpenEB (a VECT_8's mask counted as an invalid vector); 0x9 and 0xB-0xD are reserved
                    // or not decoded.
                    if ty == 0x1 {
                        is_cd = false;
                        is_valid = false;
                    } else if ty == 0x5 {
                        single!(content & 0xFF, 8);
                    } else if !matches!(ty, 0x7 | 0xF) {
                        self.counters.reserved_words += 1;
                    }
                    rest = tail;
                }
            }
        }
        (self.y, self.vect_base, self.has_vect_base, self.is_cd, self.is_valid) = (y, vb, has_vb, is_cd, is_valid);
        self.last_cd = last_cd;
        (self.high, self.low, self.loops) = (high, low, loops);
        self.pending = (rest.len() as isize).saturating_sub(retry).max(0);
        self.delivered += out;
        n - rest.len()
    }
    #[inline(always)]
    fn carry(&mut self) -> &mut Carry {
        &mut self.carry
    }
}

impl Decoder for Evt3Decoder {
    #[inline]
    fn decode<S: Sink>(&mut self, bytes: &[u8], sink: &mut S) {
        self.counters.bytes_in += bytes.len() as u64;
        feed(self, bytes, sink);
    }
    fn finish<S: Sink>(&mut self, sink: &mut S) {
        let (buf, len) = (self.carry.buf, self.carry.len);
        self.at_end = true;
        let at = if len > 0 { self.run_cold(&buf[..len], sink) } else { 0 };
        self.at_end = false;
        self.counters.truncate((len - at) as u64, 2, 12);
        self.carry.len = 0;
        sink.flush();
    }
    fn counters(&self) -> &DecodeCounters {
        &self.counters
    }
    fn pending_bytes(&self) -> usize {
        self.carry.len
    }
    fn time_shift(&self) -> Option<u64> {
        (self.base_set && self.shift_enabled).then_some(self.shift)
    }
    fn epochs(&self) -> &Epochs {
        &self.epochs
    }
    fn format(&self) -> EvtFormat {
        EvtFormat::Evt3
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod wide_tests {
    extern crate std;
    use super::*;
    use alloc::vec::Vec;

    struct Slots(Vec<EventCD>, usize);

    impl Sink for Slots {
        fn cd_vector(&mut self, _: u16, _: u16, _: u8, _: i64, m: u32) {
            self.1 += m.count_ones() as usize;
        }
        fn cd(&mut self, _: u16, _: u16, _: u8, _: i64) {
            self.1 += 1;
        }
        fn cd_slots(&mut self, n: usize) -> Option<&mut [EventCD]> {
            let n = n.min(self.0.len());
            Some(&mut self.0[..n])
        }
        fn cd_commit(&mut self, k: usize) {
            self.1 += k;
        }
        fn trigger(&mut self, _: i64, _: u8, _: bool) {}
        fn others(&mut self, _: i64, _: u16, _: u32) {}
        fn clock_epoch(&mut self, _: unievent_core::ClockEpoch, _: i64) {}
        fn flush(&mut self) {}
    }

    #[test]
    fn today_evt3_wide_windows_run_where_the_cpu_has_avx512() {
        let want = std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx512bw") && std::is_x86_feature_detected!("popcnt") && std::is_x86_feature_detected!("avx512bitalg") && std::is_x86_feature_detected!("avx512vbmi2");
        let mut w = alloc::vec![0x8001u16];
        for i in 0..4000u16 {
            w.extend([i % 480, 0x2000 | (i * 7 % 640), 0x6000 | (i & 0xFFF)]);
            if i % 50 == 0 {
                w.extend([0x3000 | 64, 0x40F0, 0x400F, 0x5003]);
            }
        }
        let bytes: Vec<u8> = w.iter().flat_map(|w| w.to_le_bytes()).collect();
        wide::WINDOWS.with(|c| c.set([0; 2]));
        let mut d = Evt3Decoder::new(Geometry::new(640, 480));
        let mut s = Slots(alloc::vec![EventCD::default(); 4096], 0);
        d.decode(&bytes, &mut s);
        d.finish(&mut s);
        let [plain, vectors] = wide::WINDOWS.with(|c| c.get());
        assert!(s.1 > 4000, "only {} events", s.1);
        assert!(!want || plain > 0 && vectors > 0, "WIDE_EVT3_WINDOWS_MUST_RUN_WHERE_CPUID_REPORTS_AVX512: {plain} plain, {vectors} vector windows");
    }
}
