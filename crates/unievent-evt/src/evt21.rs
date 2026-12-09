//! EVT 2.1 push decoder (64-bit words). Algorithm from genx_rs `decode.rs` (bit-exact to OpenEB's
//! `EVT21GenericDecoder` on real recordings); the conformance crate checks it against genx_rs on random input.
//!
//! Word layout (64-bit little-endian, `WordOrder::Native`, as the GenX320 sends it):
//!   type = bits 63..60: 0x0 CD OFF, 0x1 CD ON, 0x8 TIME_HIGH, 0xA EXT_TRIGGER, 0xE OTHERS, 0xF CONTINUED
//!   CD:          ts6 = 59..54, x = 53..43 (32-aligned base), y = 42..32, valid mask = 31..0
//!   TIME_HIGH:   ts28 = 59..32 (timestamp bits 33..6)
//!   EXT_TRIGGER: ts6 = 59..54, id = 44..40, value = 32
//!   OTHERS:      ts6 = 59..54, class = 48, subtype = 47..32, payload = 31..0
//! `WordOrder::Legacy` (IMX636, OpenEB `endianness=legacy`) swaps the two 32-bit halves.

use crate::carry::{feed, Carry, Runner};
use crate::{open_epoch, Decoder, Epochs, EvtFormat, TimeBase};
use unievent_core::{put_cd, CdSpare, ClockEpochId, EventCD, Sink};
use unievent_evidence::DecodeCounters;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum WordOrder {
    #[default]
    Native,
    Legacy,
}

/// Most holes in sensor time placed between [`Evt21Decoder::take_holes`] calls; a later one in the last one's clock
/// epoch widens it, one after a clock reset is unplaced.
pub const HOLES: usize = 4;

/// Holes in sensor time (TIME_HIGH stepping past its 64 us unit) since the last [`Evt21Decoder::take_holes`], each
/// `(Some((start, end)), us)`: from the end of the unit of the TIME_HIGH just before the jump to the TIME_HIGH after it
/// (microseconds, wraps counted), and the time skipped; or `(None, us)` for those it could not place. A window is
/// never shortened.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Holes {
    at: [(u64, u64, u64); HOLES],
    /// The clock epoch whose ticks each placed window counts.
    epoch: [u64; HOLES],
    n: usize,
    /// Microseconds of holes past the buffer after a clock reset: no window holds them.
    unplaced: u64,
    /// The clock fell back since the last hole placed: a later hole is not in its epoch.
    reset: bool,
}

impl Holes {
    /// Out of line: a hole is rare, and the decode loop inlines `time_high`.
    #[cold]
    #[inline(never)]
    fn push(&mut self, start: u64, end: u64, us: u64, epochs: &Epochs) {
        if self.n < HOLES {
            self.at[self.n] = (start, end, us);
            self.epoch[self.n] = epochs.last().0;
            self.n += 1;
            self.reset = false;
        } else if !self.reset {
            let last = &mut self.at[HOLES - 1];
            *last = (last.0.min(start), last.1.max(end), last.2.saturating_add(us));
        } else {
            self.unplaced = self.unplaced.saturating_add(us);
        }
    }

    pub fn iter(&self) -> impl Iterator<Item = (Option<(u64, u64)>, u64)> + '_ {
        let placed = self.at[..self.n].iter().map(|&(a, b, us)| (Some((a, b)), us));
        placed.chain((self.unplaced > 0).then_some((None, self.unplaced)))
    }

    /// As [`Holes::iter`], with the clock epoch whose ticks each window counts: windows of two epochs never relate.
    pub fn iter_epochs(&self) -> impl Iterator<Item = (Option<(u64, u64, ClockEpochId)>, u64)> + '_ {
        let placed = self.at[..self.n].iter().zip(&self.epoch).map(|(&(a, b, us), &e)| (Some((a, b, ClockEpochId(e))), us));
        placed.chain((self.unplaced > 0).then_some((None, self.unplaced)))
    }
}

/// End of a V4L2 frame found by [`Evt21Decoder::decode_frame`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameEnd {
    pub valid_len: usize,
    pub marker: bool,
}

const LOW6: u64 = (1 << 6) - 1;
const TIME_HIGH_MASK: u64 = ((1u64 << 28) - 1) << 6;
const MAX_TIME_HIGH: u64 = TIME_HIGH_MASK;
const LOOP_SHIFT: u32 = 34;
/// Record slots asked of a sink at a time.
const LEND: usize = 4096;
/// Column rows asked of a sink at a time, at most one per word left: a whole-file sink sized by its capacity hint (one
/// row per word) is not grown by the asking.
const LEND_ROWS: usize = 1 << 16;

/// How a run of [`cd_run`] ended.
#[derive(Clone, Copy, PartialEq, Eq)]
enum RunEnd {
    /// At a word the general path takes (or at the end of the words).
    Word,
    /// The slots lent are full: lend again.
    Room,
}

/// The run of CD and forward TIME_HIGH words at the start of `words` (whole 8-byte words), each event handed to
/// `put(j, x, y, p, t)` with `j` counting from 0, at most `room` events; `last_ts` moves with the run. A CD word on one
/// pixel is taken when that pixel lies inside `width` x `height`, a CD word on more pixels when all 32 of its columns
/// do; a TIME_HIGH when it steps forward by at most one 64 us unit. Every other word ends the run, for the general
/// path and its counters. A CD word with no pixel is handed to `put` at the next event's index without counting
/// (`PUT_EMPTY`, for slots the next event overwrites) or not at all (for rows pushed in order). Returns the words and
/// events taken.
trait Rows {
    fn put(&mut self, j: usize, x: u16, y: u16, p: u8, t: i64);
    #[cfg(target_arch = "x86_64")]
    fn put4(&mut self, j: usize, x: [u16; 4], y: [u16; 4], p: [u8; 4], t: [i64; 4]);
}

struct Recs<'a>(&'a mut [EventCD]);
impl Rows for Recs<'_> {
    #[inline(always)]
    fn put(&mut self, j: usize, x: u16, y: u16, p: u8, t: i64) { put_cd(&mut self.0[j], x, y, p, t); }
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn put4(&mut self, j: usize, x: [u16; 4], y: [u16; 4], p: [u8; 4], t: [i64; 4]) {
        for (k, slot) in self.0[j..j + 4].iter_mut().enumerate() {
            put_cd(slot, x[k], y[k], p[k], t[k]);
        }
    }
}

impl Rows for CdSpare<'_> {
    #[inline(always)]
    fn put(&mut self, _: usize, x: u16, y: u16, p: u8, t: i64) { self.push(x, y, p, t); }
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn put4(&mut self, _: usize, x: [u16; 4], y: [u16; 4], p: [u8; 4], t: [i64; 4]) { self.extend_columns(x, y, p, t); }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn sse2_block<const LEGACY: bool>(bytes: &[u8; 32], lt: u64, last: &mut u64, back: &mut bool, shift: i64, (width, height): (u32, u32)) -> Result<([u16; 4], [u16; 4], [u8; 4], [i64; 4], u64), usize> {
    use core::arch::x86_64::*;
    unsafe {
        let a = _mm_castsi128_ps(_mm_loadu_si128(bytes.as_ptr().cast()));
        let b = _mm_castsi128_ps(_mm_loadu_si128(bytes.as_ptr().add(16).cast()));
        let (lo, hi) = (_mm_castps_si128(_mm_shuffle_ps::<0x88>(a, b)), _mm_castps_si128(_mm_shuffle_ps::<0xDD>(a, b)));
        let (mask, head) = if LEGACY { (hi, lo) } else { (lo, hi) };
        let x0 = _mm_and_si128(_mm_srli_epi32::<11>(head), _mm_set1_epi32(0x7ff));
        let y = _mm_and_si128(head, _mm_set1_epi32(0x7ff));
        let bit = _mm_srli_epi32::<23>(_mm_castps_si128(_mm_cvtepi32_ps(mask)));
        let x = _mm_add_epi32(x0, _mm_sub_epi32(_mm_and_si128(bit, _mm_set1_epi32(0xff)), _mm_set1_epi32(127)));
        let zero = _mm_setzero_si128();
        let cd = _mm_cmpeq_epi32(_mm_and_si128(head, _mm_set1_epi32(0xE000_0000u32 as i32)), zero);
        let one = _mm_andnot_si128(_mm_cmpeq_epi32(mask, zero), _mm_cmpeq_epi32(_mm_and_si128(mask, _mm_sub_epi32(mask, _mm_set1_epi32(1))), zero));
        let inside = _mm_and_si128(_mm_cmpgt_epi32(_mm_set1_epi32(width as i32), x), _mm_cmpgt_epi32(_mm_set1_epi32(height as i32), y));
        let ok = _mm_movemask_epi8(_mm_and_si128(_mm_and_si128(cd, one), inside)) as u32;
        if ok != 0xFFFF {
            return Err((31 - (!ok & 0xFFFF).leading_zeros() as usize) / 4 + 1);
        }
        let low = _mm_and_si128(_mm_srli_epi32::<22>(head), _mm_set1_epi32(0x3f));
        let high = lt & !LOW6;
        let base = _mm_set1_epi64x(high as i64 - shift);
        let t: [i64; 4] = core::mem::transmute([_mm_add_epi64(_mm_unpacklo_epi32(low, zero), base), _mm_add_epi64(_mm_unpackhi_epi32(low, zero), base)]);
        let lows: [u32; 4] = core::mem::transmute(low);
        *back |= _mm_movemask_epi8(_mm_cmplt_epi32(low, _mm_slli_si128::<4>(low))) != 0 || (high | lows[0] as u64) < *last;
        let lt = high | lows[3] as u64;
        *last = lt;
        let xy: [[u16; 4]; 2] = core::mem::transmute(_mm_packs_epi32(x, y));
        let p16 = _mm_packs_epi32(_mm_srli_epi32::<28>(head), zero);
        let p = (_mm_cvtsi128_si32(_mm_packus_epi16(p16, zero)) as u32).to_le_bytes();
        #[cfg(test)]
        BLOCK_HITS.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
        Ok((xy[0], xy[1], p, t, lt))
    }
}

type Gate = crate::BlockGate<5, 3, 40>;

#[cfg(all(test, target_arch = "x86_64"))]
static BLOCK_HITS: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);

#[cfg(all(test, target_arch = "x86_64"))]
static PLAIN_HITS: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);

const PLAIN_WORDS: usize = 4096;

#[inline(always)]
fn cd_word(w: u64) -> (u32, u16, u16) {
    (w as u32, ((w >> 43) & 0x7FF) as u16, ((w >> 32) & 0x7FF) as u16)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn plain_run<S: Sink, const LEGACY: bool>(bytes: &[u8], from: usize, to: usize, last_ts: &mut u64, last_cd: &mut u64, shift: i64, (width, height): (u32, u32), sink: &mut S) -> usize {
    let (mut lt, mut lc) = (*last_ts, *last_cd);
    let mut high = lt & !LOW6;
    let mut at = from;
    for c in bytes[8 * from..8 * to].chunks_exact(8) {
        let raw = u64::from_le_bytes(c.try_into().unwrap());
        let w = if LEGACY { raw.rotate_left(32) } else { raw };
        if (w >> 61) == 0 {
            let (mask, x0, y) = cd_word(w);
            if x0 as u32 + 32 > width || y as u32 >= height || mask == 0 {
                break;
            }
            let t = high | ((w >> 54) & LOW6);
            if t < lc {
                break;
            }
            (lt, lc) = (t, t);
            sink.cd_vector(x0, y, ((w >> 60) & 1) as u8, lt as i64 - shift, mask);
        } else if (w >> 60) == 0x8 {
            let t = ((w >> 32) & 0x0FFF_FFFF) << 6;
            let h = high & TIME_HIGH_MASK;
            if t < h || t - h > 64 {
                break;
            }
            if t != h {
                high = t | (high >> LOOP_SHIFT) << LOOP_SHIFT;
                lt = high;
            }
        } else {
            break;
        }
        at += 1;
    }
    #[cfg(all(test, target_arch = "x86_64"))]
    PLAIN_HITS.fetch_add(at - from, core::sync::atomic::Ordering::Relaxed);
    (*last_ts, *last_cd) = (lt, lc);
    at
}

#[inline(always)]
fn cd_run<const LEGACY: bool, const PUT_EMPTY: bool>(words: &[u8], last_ts: &mut u64, previous: &mut u64, regressions: &mut u64, shift: i64, (width, height): (u32, u32), room: usize, gate: &mut Gate, rows: &mut impl Rows) -> (usize, usize, RunEnd, bool) {
    let (mut last, mut back) = (*previous, false);
    let (mut lt, mut j, mut r) = (*last_ts, 0, words);
    let mut wait = gate.plain;
    let end = loop {
        #[cfg(target_arch = "x86_64")]
        if wait == 0 && room - j >= 4 {
            if let Some((c, tail)) = r.split_first_chunk::<32>() {
                match sse2_block::<LEGACY>(c, lt, &mut last, &mut back, shift, (width, height)) {
                    Ok((x, y, p, t, at)) => {
                        gate.taken();
                        rows.put4(j, x, y, p, t);
                        (lt, j, r) = (at, j + 4, tail);
                        continue;
                    }
                    Err(skip) => wait = if gate.refused() { gate.plain } else { skip },
                }
            }
        }
        let Some((c, tail)) = r.split_first_chunk::<8>() else { break RunEnd::Word };
        let raw = u64::from_le_bytes(*c);
        let w = if LEGACY { raw.rotate_left(32) } else { raw };
        if (w >> 61) == 0 {
            let mask = w as u32;
            let (x0, y) = (((w >> 43) & 0x7FF) as u32, ((w >> 32) & 0x7FF) as u32);
            let p = ((w >> 60) & 1) as u8;
            let t_low = (lt & !LOW6) | ((w >> 54) & LOW6);
            if mask & mask.wrapping_sub(1) == 0 {
                // one pixel, or none (the word's x0 then decides whether it counts as out of range)
                let x = if mask == 0 { x0 } else { x0 + mask.trailing_zeros() };
                if j >= room {
                    break RunEnd::Room;
                }
                if x >= width || y >= height {
                    break RunEnd::Word;
                }
                lt = t_low;
                let lit = mask != 0;
                back |= lit & (lt < last);
                last = if lit { lt } else { last };
                if PUT_EMPTY || mask != 0 {
                    rows.put(j, x as u16, y as u16, p, lt as i64 - shift);
                }
                j += (mask != 0) as usize;
                wait = wait.saturating_sub(1);
            } else {
                if room - j < 32 {
                    break RunEnd::Room;
                }
                if x0 + 32 > width || y >= height {
                    break RunEnd::Word;
                }
                lt = t_low;
                back |= lt < last;
                last = lt;
                let (t, mut m) = (lt as i64 - shift, mask);
                while m != 0 {
                    rows.put(j, (x0 + m.trailing_zeros()) as u16, y as u16, p, t);
                    m &= m - 1;
                    j += 1;
                }
                wait = wait.saturating_sub(1);
            }
        } else if (w >> 60) == 0x8 {
            let t = ((w >> 32) & 0x0FFF_FFFF) << 6;
            let last_high = lt & TIME_HIGH_MASK;
            if t < last_high || t - last_high > 64 {
                break RunEnd::Word;
            }
            if t != last_high {
                lt = t | (lt >> LOOP_SHIFT << LOOP_SHIFT);
            }
            wait = wait.saturating_sub(1).max(1);
        } else {
            break RunEnd::Word;
        }
        r = tail;
    };
    if back {
        // Count only a flagged run, once per nonempty vector, from the preceding emitted CD. Empty masks still
        // change the word decoder's LOW bits but never the CD predecessor.
        let (mut lt, mut last, mut count) = (*last_ts, *previous, 0);
        for c in words[..words.len() - r.len()].chunks_exact(8) {
            let raw = u64::from_le_bytes(c.try_into().unwrap());
            let w = if LEGACY { raw.rotate_left(32) } else { raw };
            if w >> 61 == 0 {
                lt = (lt & !LOW6) | ((w >> 54) & LOW6);
                if w as u32 != 0 {
                    count += (lt < last) as u64;
                    last = lt;
                }
            } else {
                let t = ((w >> 32) & 0x0FFF_FFFF) << 6;
                if t != lt & TIME_HIGH_MASK {
                    lt = t | (lt >> LOOP_SHIFT << LOOP_SHIFT);
                }
            }
        }
        *regressions += count;
    }
    *previous = last;
    *last_ts = lt;
    gate.plain = wait;
    ((words.len() - r.len()) / 8, j, end, !back)
}
/// OpenEB's V4L2 end-of-frame test (rpi-sensor-drivers openeb patch), on the word as stored.
const EOF_MASK: u64 = 0xE000_00FF_0000_0000;
const EOF_MARK: u64 = 0xE000_0019_0000_0000;

/// Whether one complete native EVT 2.1 word provably delivers no event in framed decoding.
/// The framed decoder stops at its EOF pattern before dispatch; CONTINUED (0xF) words are skipped.
/// All other words, including zero, reserved types and words that can change sensor time, remain unproven.
/// Callers must establish the word boundary and completeness, and any host-cleared allocation provenance.
pub fn framed_native_word_is_event_free(word: [u8; 8]) -> bool {
    let raw = u64::from_le_bytes(word);
    (raw & EOF_MASK) == EOF_MARK || raw >> 60 == 0xF
}

/// Most words judged after an end-of-frame marker, or looked through for a frame's first TIME_HIGH; past it the content
/// is undecided. 512 KiB: 16 us of the densest stream seen (the test pattern, 760 k events per 4 ms) is at most 3040
/// one-event words, and the sensor repeats TIME_HIGH every 16 us.
pub const MARKER_SCAN_WORDS: usize = 1 << 16;

#[derive(Clone, Debug)]
pub struct Evt21Decoder {
    base_time_set: bool, prefix: Option<(u64, u64)>,
    /// A gap was declared: words before the next TIME_HIGH have no time reference.
    resync: bool,
    /// A gap is possible before the next frame ([`Evt21Decoder::possible_gap`]).
    unsure: bool,
    /// The source declares an all-zero word never written ([`Evt21Decoder::with_unwritten_zero`]).
    zero_unwritten: bool,
    last_ts: u64,
    /// Full counted-wrap sensor time of the immediately previous emitted CD in this epoch; zero before any.
    last_cd: u64,
    shift: u64,
    shift_enabled: bool,
    order: WordOrder,
    tolerant_wrap: bool,
    width: u16,
    height: u16,
    carry: Carry,
    counters: DecodeCounters,
    /// The TIME_HIGH (us) at which the decoder last took up its time reference, until taken.
    regained: Option<u64>,
    holes: Holes,
    epochs: Epochs,
    /// Sensor bytes of the last frame `decode_frame` read ([`Evt21Decoder::frame_own_len`]).
    frame_own: usize,
    word_bytes: u64,
    first_reserved_offset: Option<u64>,
}

impl Default for Evt21Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Evt21Decoder {
    pub fn prefix(&self) -> Option<(u64, u64)> { self.prefix }
    /// OpenEB-identical decoding, GenX320 word order, no geometry check (2048 x 2048).
    pub fn new() -> Self {
        Self {
            base_time_set: false, prefix: None,
            resync: false,
            unsure: false,
            zero_unwritten: false,
            last_ts: 0,
            last_cd: 0,
            shift: 0,
            shift_enabled: true,
            order: WordOrder::Native,
            tolerant_wrap: true,
            width: 2048,
            height: 2048,
            carry: Carry::default(),
            counters: DecodeCounters::default(),
            regained: None,
            holes: Holes::default(),
            epochs: Epochs::new(),
            frame_own: 0,
            word_bytes: 0,
            first_reserved_offset: None,
        }
    }
    pub fn with_word_order(mut self, order: WordOrder) -> Self {
        self.order = order;
        self
    }
    /// Payload-relative byte offset of the first reserved word in the continuous decode path.
    pub fn first_reserved_offset(&self) -> Option<u64> {
        self.first_reserved_offset
    }
    /// Drop (and count) CD words whose pixels fall outside `width` x `height`.
    pub fn with_geometry(mut self, width: u16, height: u16) -> Self {
        self.width = width;
        self.height = height;
        self
    }
    /// Select the wrap threshold. The default, shared by file and frame decoding, counts a fall of at least half
    /// the range as a wrap, including data lost across the 4 h 46 min wrap. `false` retains the strict legacy
    /// OpenEB threshold for callers explicitly requesting it. Smaller falls reset the epoch and its time origin.
    pub fn with_tolerant_wrap(mut self, on: bool) -> Self {
        self.tolerant_wrap = on;
        self
    }
    pub fn with_time_base(mut self, tb: TimeBase) -> Self {
        self.shift_enabled = tb == TimeBase::FirstTimeHigh;
        self
    }
    /// Restores the decoder at a declared origin: `tick_us` is the time of the TIME_HIGH its input starts at
    /// (microseconds, wraps counted), so its times, [`last_time_high_us`](Self::last_time_high_us) and
    /// [`take_regained`](Self::take_regained) continue the run's across any wrap before it.
    pub fn with_origin(mut self, tick_us: u64) -> Self {
        self.last_ts = tick_us & !LOW6;
        self
    }
    /// Continues the epochs of the decoder this one replaces: its first epoch opens as a restart.
    pub fn with_epochs(mut self, epochs: Epochs) -> Self {
        self.epochs = epochs;
        self
    }
    /// The frame source's declaration that an all-zero word in a buffer was never written: buffer bytes no frame
    /// wrote read as zero, and the sensor never sends the all-zero word (an empty CD word to this decoder). Without
    /// it, a zero word after a marker is data like any other.
    pub fn with_unwritten_zero(mut self, declared: bool) -> Self {
        self.zero_unwritten = declared;
        self
    }

    /// Decode one V4L2 capture buffer: whole words up to OpenEB's end-of-frame marker (fused into the decode loop).
    /// Frames are self-contained: carried bytes from `decode` are discarded and counted in `truncated_bytes`.
    #[inline]
    pub fn decode_frame<S: Sink>(&mut self, buf: &[u8], sink: &mut S) -> FrameEnd {
        self.counters.bytes_in += buf.len() as u64;
        self.counters.truncate(self.carry.len as u64, 8, 32);
        self.carry.len = 0;
        let whole = buf.len() & !7;
        if self.unsure {
            self.unsure = false;
            if self.base_time_set && !self.resync && !self.repeats_unit(&buf[..whole]) {
                self.resync = true;
            }
        }
        // The time the frame began at: its first TIME_HIGH, or the decoder's last before the frame when none comes before
        // the word. (After a doubted boundary the frames between may be ones the decoder never saw, whose words the
        // buffer can hold: the frame's first TIME_HIGH is the earliest time it can vouch for.)
        let before = (!self.awaits_time_high()).then(|| self.last_ts & TIME_HIGH_MASK);
        let end = self.run_any::<S, true>(&buf[..whole], sink);
        sink.flush();
        match end {
            Some(i) => {
                let start = self.first_time_high(&buf[..i * 8]).or(before);
                // the partial word after the marker's words is judged with them: data until stale evidence says not
                self.frame_own = match self.check_after_marker(&buf[(i + 1) * 8..], start) {
                    0 => i * 8,
                    n => (i + 1) * 8 + n,
                };
                FrameEnd { valid_len: i * 8, marker: true }
            }
            None => {
                self.frame_own = buf.len();
                FrameEnd { valid_len: whole, marker: false }
            }
        }
    }

    /// Bytes after the marker are the frame's own when the marker was an OTHERS word inside the frame, else stale
    /// data of the buffer's earlier use (older sensor time) or, where the source declares it
    /// ([`Evt21Decoder::with_unwritten_zero`]), never-written zero words. The frame's own data runs on from the marker
    /// to the frame's real marker, so it holds no TIME_HIGH older than the frame, and under that declaration no zero
    /// word. Content decides, never position (a buffer can end at a stale marker):
    /// - a TIME_HIGH continuing the frame's time (its unit or the next, 64 us) that is later than the frame's first
    ///   TIME_HIGH (the last one before the frame, if none comes before the word), before any older one: the frame was
    ///   cut, `marker_mid_frame`. A TIME_HIGH of the unit the frame began in shows nothing, since the stale words of a
    ///   buffer reused for a frame in the same unit can be exactly that;
    /// - else the frame's own data, if any, ends at one of the markers before the first older TIME_HIGH or declared
    ///   zero word, or at the buffer's end if neither comes: data up to the last such end is `marker_unresolved` with
    ///   its bytes; none (only markers before it) is stale, nothing lost;
    /// - nothing decided within [`MARKER_SCAN_WORDS`] words: `marker_unresolved` with all the bytes, since the unread
    ///   rest may hold the frame's data.
    ///
    /// This judgement only names the cause of the loss and sizes the archive's share: nothing after the marker is
    /// decoded. It can be fooled, since nothing bounds the age of a reused buffer's words: a buffer last written a wrap
    /// (2^34 us) ago can hold a TIME_HIGH just after the frame's, which reads as a cut.
    ///
    /// Returns the bytes of `rest` that may be the frame's own (the archive keeps them, judged or not): up to the
    /// last marker after data before the first older TIME_HIGH or declared zero word, or all of `rest`. A partial
    /// word ending `rest` is data no content can judge: it counts as the frame's own unless stale data came first.
    /// `start` is the time (us, TIME_HIGH unit) the frame began at: a TIME_HIGH proves the cut only if it is later.
    fn check_after_marker(&mut self, rest: &[u8], start: Option<u64>) -> usize {
        let last_high = self.last_ts & TIME_HIGH_MASK;
        // `own`: bytes up to the last marker after data; `tail`: data after that marker
        let (mut own, mut tail, mut proven) = (0, false, false);
        for (k, c) in rest.chunks_exact(8).enumerate().take(MARKER_SCAN_WORDS) {
            let raw = u64::from_le_bytes(c.try_into().unwrap());
            let w = if self.order == WordOrder::Legacy { raw.rotate_left(32) } else { raw };
            if raw == 0 && self.zero_unwritten {
                return self.unresolved(own, proven);
            }
            if (raw & EOF_MASK) == EOF_MARK {
                if tail {
                    (own, tail) = (8 * k, false);
                }
                continue;
            }
            if self.base_time_set && (w >> 60) == 0x8 {
                let t = ((w >> 32) & 0x0FFF_FFFF) << 6;
                // the step from the frame's time, modulo the TIME_HIGH range: past half of it, a step back
                let ahead = t.wrapping_sub(last_high) & TIME_HIGH_MASK;
                if ahead >= 1 << 33 {
                    return self.unresolved(own, proven);
                }
                // later than the time the frame began at: a TIME_HIGH of that unit can be the buffer's earlier use
                let later = start.is_some_and(|s| matches!(t.wrapping_sub(s) & TIME_HIGH_MASK, 1..=0x1_FFFF_FFFF));
                if !proven && !self.resync && ahead <= 64 && later {
                    self.counters.marker_mid_frame += 1;
                    proven = true;
                }
            }
            tail = true;
        }
        let unread = rest.len() > 8 * MARKER_SCAN_WORDS;
        let partial = rest.len() % 8 != 0;
        self.unresolved(if tail || unread || partial { rest.len() } else { own }, proven)
    }

    /// Counts `bytes` after a marker as undecided unless the frame was proven cut; returns them.
    fn unresolved(&mut self, bytes: usize, proven: bool) -> usize {
        if bytes > 0 && !proven {
            self.counters.marker_unresolved += 1;
            self.counters.marker_unresolved_bytes += bytes as u64;
        }
        bytes
    }

    /// Sensor bytes of the last frame [`decode_frame`](Self::decode_frame) read, the archive's share of it: the
    /// words before its marker; when bytes after the marker are the frame's own or could not be judged, the marker
    /// word and those bytes too, up to the frame's partial tail (kept, so the archive loses nothing); the stale bytes
    /// after them left out, and the marker as well when nothing after it is kept.
    pub fn frame_own_len(&self) -> usize {
        self.frame_own
    }

    /// Whether the first TIME_HIGH of `frame` (before its marker, within [`MARKER_SCAN_WORDS`]) repeats the unit of the
    /// last one: the words before it then lie in that unit, whatever was lost before the frame.
    fn repeats_unit(&self, frame: &[u8]) -> bool {
        for c in frame.chunks_exact(8).take(MARKER_SCAN_WORDS) {
            let raw = u64::from_le_bytes(c.try_into().unwrap());
            let w = if self.order == WordOrder::Legacy { raw.rotate_left(32) } else { raw };
            if (raw & EOF_MASK) == EOF_MARK {
                return false;
            }
            if (w >> 60) == 0x8 {
                return ((w >> 32) & 0x0FFF_FFFF) << 6 == self.last_ts & TIME_HIGH_MASK;
            }
        }
        false
    }

    /// The time (us, TIME_HIGH unit) of the first TIME_HIGH among `frame`, the words before its first marker-like word.
    fn first_time_high(&self, frame: &[u8]) -> Option<u64> {
        frame.chunks_exact(8).find_map(|c| {
            let raw = u64::from_le_bytes(c.try_into().unwrap());
            let w = if self.order == WordOrder::Legacy { raw.rotate_left(32) } else { raw };
            ((w >> 60) == 0x8).then_some(((w >> 32) & 0x0FFF_FFFF) << 6)
        })
    }

    /// Data was lost before the next call (a lost or dropped capture frame, or the rest of a cut one). Words before
    /// the next TIME_HIGH have no time reference: they are dropped and counted as before the time base, never placed
    /// at the time of the data before the gap. Bytes carried from `decode` (part of a word) are dropped and counted in
    /// `truncated_bytes`: the data after a gap must start on a word boundary.
    pub fn gap(&mut self) {
        self.counters.truncate(self.carry.len as u64, 8, 32);
        self.carry.len = 0;
        self.resync = true;
    }

    /// Data may have been lost before the next `decode_frame` without notice (a receiver can drop whole frames and
    /// keep its sequence count): the caller cannot vouch for continuity. The frame's words before its first TIME_HIGH
    /// are placed only if that TIME_HIGH (within [`MARKER_SCAN_WORDS`]) repeats the last one's 64 us unit, which proves
    /// their time whatever was lost; else, a step of one unit included, they are counted as after a [`gap`](Self::gap).
    /// A frame without a TIME_HIGH is counted whole, and so are the next frames' words up to the next TIME_HIGH.
    pub fn possible_gap(&mut self) {
        self.unsure = true;
    }

    /// Whether words are being dropped for want of a time reference: before the first TIME_HIGH, or after a gap
    /// before the next one.
    pub fn awaits_time_high(&self) -> bool {
        !self.base_time_set || self.resync
    }

    /// The TIME_HIGH, in microseconds as [`last_time_high_us`](Self::last_time_high_us), at which the decoder last
    /// took up its time reference (the stream's first, or the first after a gap or a possible gap that did not prove
    /// continuity), once: the call clears it.
    pub fn take_regained(&mut self) -> Option<u64> {
        self.regained.take()
    }

    /// The holes in sensor time found since the last call ([`Holes`]); the call clears them.
    pub fn take_holes(&mut self) -> Holes {
        core::mem::take(&mut self.holes)
    }

    /// The last TIME_HIGH seen, in microseconds of sensor time including counted wraps (no time shift); `None`
    /// before the first TIME_HIGH.
    pub fn last_time_high_us(&self) -> Option<u64> {
        self.base_time_set.then_some(self.last_ts & !LOW6)
    }

    /// A TIME_HIGH inside the stream: a forward step past its 64 us unit, across a counted wrap too, is a hole in
    /// sensor time. Returns whether it fell back without a wrap (a clock reset).
    #[inline(always)]
    fn time_high(last_ts: &mut u64, t: u64, tolerant: bool, c: &mut DecodeCounters, holes: &mut Holes, epochs: &Epochs) -> bool {
        let last_high = *last_ts & TIME_HIGH_MASK;
        let from = (*last_ts & !LOW6) + 64;
        let (wrapped, back) = Self::set_last_high(last_ts, t, tolerant, c);
        if back {
            holes.reset = true;
        }
        let step = if wrapped { t + (1 << LOOP_SHIFT) - last_high } else { t.saturating_sub(last_high) };
        if step > 64 {
            c.time_high_jumps += 1;
            c.time_high_jump_us += step - 64;
            holes.push(from, *last_ts & !LOW6, step - 64, epochs);
        }
        back
    }

    /// Sets the last TIME_HIGH; returns whether it wrapped and whether it fell back without a wrap.
    #[inline(always)]
    fn set_last_high(last_ts: &mut u64, t: u64, tolerant: bool, c: &mut DecodeCounters) -> (bool, bool) {
        let last_high = *last_ts & TIME_HIGH_MASK;
        let mut n_loop = *last_ts >> LOOP_SHIFT;
        let (mut wrapped, mut back) = (false, false);
        if t < last_high {
            let threshold = if tolerant { 1u64 << 33 } else { MAX_TIME_HIGH };
            if last_high - t >= threshold {
                n_loop += 1;
                c.time_loops += 1;
                wrapped = true;
            } else {
                c.time_high_discrepancies += 1;
                n_loop = 0;
                back = true;
            }
        }
        if t != last_high {
            *last_ts = (t & TIME_HIGH_MASK) | (n_loop << LOOP_SHIFT);
        }
        (wrapped, back)
    }

    #[inline(always)]
    fn run_any<S: Sink, const FRAME: bool>(&mut self, bytes: &[u8], sink: &mut S) -> Option<usize> {
        match self.order {
            WordOrder::Native => self.run_order::<S, FRAME, false>(bytes, sink),
            WordOrder::Legacy => self.run_order::<S, FRAME, true>(bytes, sink),
        }
    }

    #[inline(always)]
    fn run_order<S: Sink, const FRAME: bool, const LEGACY: bool>(&mut self, bytes: &[u8], sink: &mut S) -> Option<usize> {
        let word_base = self.word_bytes;
        self.word_bytes = self.word_bytes.saturating_add((bytes.len() & !7) as u64);
        let word = |c: &[u8]| -> (u64, u64) {
            let raw = u64::from_le_bytes(c.try_into().unwrap());
            (raw, if LEGACY { raw.rotate_left(32) } else { raw })
        };
        let mut words = bytes.chunks_exact(8).enumerate();
        if !self.base_time_set || self.resync {
            // Drop everything before the first TIME_HIGH, as OpenEB does, or the first after a gap, and count it.
            loop {
                let Some((i, c)) = words.next() else { return None };
                let (raw, w) = word(c);
                if FRAME && (raw & EOF_MASK) == EOF_MARK {
                    return Some(i);
                }
                if (w >> 60) == 0x8 {
                    let t = ((w >> 32) & 0x0FFF_FFFF) << 6;
                    if self.base_time_set {
                        let us = self.counters.time_high_jump_us;
                        if Self::time_high(&mut self.last_ts, t, self.tolerant_wrap, &mut self.counters, &mut self.holes, &self.epochs) {
                            self.shift = if self.shift_enabled { t } else { 0 };
                            self.last_cd = 0;
                            open_epoch(&mut self.epochs, true, self.last_ts as i64 - self.shift as i64, sink);
                        }
                        if self.counters.time_high_jump_us > us {
                            self.counters.resync_jumps += 1;
                            self.counters.resync_jump_us += self.counters.time_high_jump_us - us;
                        }
                    } else {
                        Self::set_last_high(&mut self.last_ts, t, self.tolerant_wrap, &mut self.counters);
                        let at = self.last_ts & !LOW6;
                        self.shift = if self.shift_enabled { at } else { 0 };
                        self.base_time_set = true; self.prefix.get_or_insert((self.counters.words_before_base, self.counters.events_before_base));
                        open_epoch(&mut self.epochs, false, (at - self.shift) as i64, sink);
                    }
                    self.resync = false;
                    self.regained = Some(self.last_ts & !LOW6);
                    break;
                }
                self.counters.words_before_base += 1;
                if (w >> 61) == 0 {
                    self.counters.events_before_base += (w as u32).count_ones() as u64;
                }
            }
        }
        let mut last_ts = self.last_ts;
        let mut last_cd = self.last_cd;
        let mut shift = self.shift as i64;
        let (width, height) = (self.width as u32, self.height as u32);
        let mut found = None;
        let mut gate = Gate::default();
        let total = bytes.len() / 8;
        let mut next = total - words.len();
        let keep_tail = sink.cd_slots_keep_tail();
        while next < total {
            if !FRAME {
                // a loan lends again only once the words moved on, so no loan is asked for forever
                let at = next;
                let mut lent = false;
                if let Some(slots) = sink.cd_slots(LEND) {
                    let len = slots.len();
                    let run = &bytes[8 * next..8 * total];
                    let (k, j, end, ordered) = if keep_tail {
                        cd_run::<LEGACY, false>(run, &mut last_ts, &mut last_cd, &mut self.counters.cd_time_regressions, shift, (width, height), len, &mut gate, &mut Recs(slots))
                    } else {
                        cd_run::<LEGACY, true>(run, &mut last_ts, &mut last_cd, &mut self.counters.cd_time_regressions, shift, (width, height), len, &mut gate, &mut Recs(slots))
                    };
                    unsafe { sink.cd_commit_written(j, ordered) };
                    next += k;
                    // full slots lend again; a vector word that found fewer than 32 slots free goes the general way
                    if end == RunEnd::Room && next > at || next == total {
                        continue;
                    }
                    lent = true;
                } else if let Some(mut sp) = sink.cd_spare((total - next).min(LEND_ROWS)) {
                    // a sink that keeps columns takes the run's events straight into the rows it lends
                    let room = sp.room();
                    let (k, _, end, _) = cd_run::<LEGACY, false>(&bytes[8 * next..8 * total], &mut last_ts, &mut last_cd, &mut self.counters.cd_time_regressions, shift, (width, height), room, &mut gate, &mut sp);
                    drop(sp);
                    next += k;
                    // full rows lend again; a vector word that found fewer than 32 rows free goes the general way
                    if end == RunEnd::Room && next > at || next == total {
                        continue;
                    }
                    lent = true;
                }
                if !lent {
                    next = plain_run::<S, LEGACY>(bytes, next, total.min(next + PLAIN_WORDS), &mut last_ts, &mut last_cd, shift, (width, height), sink);
                    if next == total {
                        break;
                    }
                }
            }
            let i = next;
            next += 1;
            let (raw, w) = word(&bytes[8 * i..8 * i + 8]);
            if FRAME && LEGACY && (raw & EOF_MASK) == EOF_MARK {
                found = Some(i);
                break;
            }
            if (w >> 61) == 0 {
                last_ts = (last_ts & !LOW6) | ((w >> 54) & LOW6);
                let (mask, x0, y) = cd_word(w);
                if x0 as u32 + 32 > width || y as u32 >= height {
                    let top = x0 as u32 + 31 - (mask | 1).leading_zeros();
                    if top >= width || y as u32 >= height {
                        self.counters.out_of_range_words += 1;
                        self.counters.out_of_range_events += mask.count_ones() as u64;
                        continue;
                    }
                }
                if mask != 0 {
                    self.counters.cd_time_regressions += (last_ts < last_cd) as u64;
                    last_cd = last_ts;
                }
                sink.cd_vector(x0, y, ((w >> 60) & 1) as u8, last_ts as i64 - shift, mask);
            } else {
                match (w >> 60) as u8 {
                    0x8 => {
                        let t = ((w >> 32) & 0x0FFF_FFFF) << 6;
                        if Self::time_high(&mut last_ts, t, self.tolerant_wrap, &mut self.counters, &mut self.holes, &self.epochs) {
                            self.shift = if self.shift_enabled { t } else { 0 };
                            shift = self.shift as i64;
                            last_cd = 0;
                            open_epoch(&mut self.epochs, true, last_ts as i64 - shift, sink);
                        }
                    }
                    ty @ (0xA | 0xE | 0xF) => {
                        if FRAME && !LEGACY && (raw & EOF_MASK) == EOF_MARK {
                            found = Some(i);
                            break;
                        }
                        if ty == 0xF {
                            continue;
                        }
                        last_ts = (last_ts & !LOW6) | ((w >> 54) & LOW6);
                        let t = last_ts as i64 - shift;
                        if ty == 0xA {
                            sink.trigger(t, ((w >> 40) & 0x1F) as u8, (w >> 32) & 1 == 1);
                        } else {
                            sink.others(t, ((w >> 32) & 0xFFFF) as u16, w as u32);
                        }
                    }
                    _ => {
                        self.counters.reserved_words += 1;
                        self.first_reserved_offset.get_or_insert(word_base + (i * 8) as u64);
                    }
                }
            }
        }
        self.last_ts = last_ts;
        self.last_cd = last_cd;
        found
    }
}

impl Runner for Evt21Decoder {
    #[inline(always)]
    fn run<S: Sink>(&mut self, bytes: &[u8], sink: &mut S) -> usize {
        let whole = bytes.len() & !7;
        self.run_any::<S, false>(&bytes[..whole], sink);
        whole
    }
    #[inline(always)]
    fn carry(&mut self) -> &mut Carry {
        &mut self.carry
    }
}

impl Decoder for Evt21Decoder {
    #[inline]
    fn decode<S: Sink>(&mut self, bytes: &[u8], sink: &mut S) {
        self.counters.bytes_in += bytes.len() as u64;
        feed(self, bytes, sink);
    }
    fn finish<S: Sink>(&mut self, sink: &mut S) {
        self.counters.truncate(self.carry.len as u64, 8, 32);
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
        self.base_time_set.then_some(self.shift)
    }
    fn epochs(&self) -> &Epochs {
        &self.epochs
    }
    fn format(&self) -> EvtFormat {
        EvtFormat::Evt21
    }
}

/// OpenEB's V4L2 end-of-frame scan for EVT 2.1: valid bytes end at the first word with
/// `(w & 0xE00000FF00000000) == 0xE000001900000000` (that word excluded); with no marker, all whole words.
pub fn valid_len_evt21(buf: &[u8]) -> (usize, bool) {
    for (i, c) in buf.chunks_exact(8).enumerate() {
        let w = u64::from_le_bytes(c.try_into().unwrap());
        if (w & EOF_MASK) == EOF_MARK {
            return (i * 8, true);
        }
    }
    (buf.len() & !7, false)
}

#[cfg(all(test, feature = "alloc", target_arch = "x86_64"))]
mod simd_ledger_tests {
    use super::*;
    use alloc::vec::Vec;
    use core::sync::atomic::Ordering;
    use unievent_core::Geometry;
    use unievent_stream::{EventBatch, SoaSink};

    type Ev = (u16, u16, u8, i64);

    struct Scalar(Vec<Ev>);
    impl Sink for Scalar {
        fn cd_vector(&mut self, x: u16, y: u16, p: u8, t: i64, mask: u32) {
            (0..32).filter(|i| mask >> i & 1 == 1).for_each(|i| self.0.push((x + i, y, p, t)));
        }
        fn cd(&mut self, x: u16, y: u16, p: u8, t: i64) { self.0.push((x, y, p, t)); }
        fn trigger(&mut self, _: i64, _: u8, _: bool) {}
        fn others(&mut self, _: i64, _: u16, _: u32) {}
        fn clock_epoch(&mut self, _: unievent_core::ClockEpoch, _: i64) {}
        fn flush(&mut self) {}
    }

    struct Loan<'a> { sink: SoaSink<'a>, limit: usize }
    impl Sink for Loan<'_> {
        fn cd_vector(&mut self, x: u16, y: u16, p: u8, t: i64, mask: u32) { self.sink.cd_vector(x, y, p, t, mask); }
        fn cd(&mut self, x: u16, y: u16, p: u8, t: i64) { self.sink.cd(x, y, p, t); }
        fn cd_spare(&mut self, n: usize) -> Option<CdSpare<'_>> { self.sink.cd_spare(n.min(self.limit)) }
        fn trigger(&mut self, t: i64, id: u8, value: bool) { self.sink.trigger(t, id, value); }
        fn others(&mut self, t: i64, subtype: u16, payload: u32) { self.sink.others(t, subtype, payload); }
        fn clock_epoch(&mut self, epoch: unievent_core::ClockEpoch, t: i64) { self.sink.clock_epoch(epoch, t); }
        fn flush(&mut self) { self.sink.flush(); }
    }

    fn decoder(order: WordOrder) -> Evt21Decoder {
        Evt21Decoder::new().with_word_order(order).with_time_base(TimeBase::Absolute).with_geometry(64, 64)
    }

    fn check(words: &[u64], order: WordOrder, chunk: usize, limit: usize, case: &str) {
        let bytes: Vec<u8> = words.iter().flat_map(|&w| if order == WordOrder::Legacy { w.rotate_left(32) } else { w }.to_le_bytes()).collect();
        let plain = PLAIN_HITS.load(Ordering::Relaxed);
        let mut d = decoder(order);
        let mut scalar = Scalar(Vec::new());
        bytes.chunks(chunk).for_each(|c| d.decode(c, &mut scalar));
        d.finish(&mut scalar);
        let events = scalar.0;
        let count = events.windows(2).filter(|e| e[1].3 < e[0].3).count() as u64;
        assert_eq!(d.counters().cd_time_regressions, count, "SCALAR_LEDGER {case}");
        let common = chunk >= 64 && words.windows(2).any(|r| r.iter().all(|&w| w >> 61 == 0 && w as u32 != 0 && (w >> 32 & 0x7ff) < 64 && (w >> 43 & 0x7ff) + 32 <= 64));
        assert!(!common || PLAIN_HITS.load(Ordering::Relaxed) > plain, "A_SINK_WITHOUT_LOANS_MUST_TAKE_THE_PLAIN_RUN {case}");
        let blocks = chunk >= 128 && limit >= 8 && words.windows(24).any(|r| r.iter().all(|&w| w >> 61 == 0 && (w as u32).count_ones() == 1 && (w >> 32 & 0x7ff) < 64 && ((w >> 43 & 0x7ff) + (w as u32).trailing_zeros() as u64) < 64));

        let before = BLOCK_HITS.load(Ordering::Relaxed);
        let mut d = decoder(order);
        let mut batch = EventBatch::new(Geometry::new(64, 64));
        bytes.chunks(chunk).for_each(|c| d.decode(c, &mut Loan { sink: SoaSink::new(&mut batch), limit }));
        d.finish(&mut Loan { sink: SoaSink::new(&mut batch), limit });
        let cols: Vec<Ev> = (0..batch.len()).map(|i| (batch.x()[i], batch.y()[i], batch.p()[i], batch.t()[i])).collect();
        assert_eq!((&cols, d.counters().cd_time_regressions), (&events, count), "SIMD_COLUMN_LEDGER_MATCHES_SCALAR {case}");
        assert!(!blocks || BLOCK_HITS.load(Ordering::Relaxed) > before, "column decoder must exercise SIMD {case}");

        let before = BLOCK_HITS.load(Ordering::Relaxed);
        let mut d = decoder(order);
        let mut recs = Vec::new();
        {
            let buf = alloc::vec![EventCD::default(); 32 + limit.min(4096)];
            let mut aos = unievent_core::sink::AosBatch::with_buffer(|ev: &[EventCD]| recs.extend(ev.iter().map(|e| (e.x, e.y, e.p as u8, e.t))), buf);
            bytes.chunks(chunk).for_each(|c| d.decode(c, &mut aos));
            d.finish(&mut aos);
        }
        assert_eq!((&recs, d.counters().cd_time_regressions), (&events, count), "SIMD_RECORD_LEDGER_MATCHES_SCALAR {case}");
        assert!(!blocks || limit < 36 || BLOCK_HITS.load(Ordering::Relaxed) > before, "record decoder must exercise SIMD {case}");
    }

    fn cd(p: u64, low: u64, x0: u64, y: u64, mask: u32) -> u64 { (p << 60) | (low << 54) | (x0 << 43) | (y << 32) | mask as u64 }
    fn th(t: u64) -> u64 { (8 << 60) | (t << 32) }

    struct Rng(u64);
    impl Rng {
        fn next(&mut self, n: u64) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0 % n
        }
    }

    #[test]
    fn today_simd_and_scalar_evt21_ledgers_agree_on_planted_descents_at_every_block_offset() {
        for order in [WordOrder::Native, WordOrder::Legacy] {
            for lead in 1..=4 {
                for at in 0..13u64 {
                    for across in [false, true] {
                        let mut words: Vec<u64> = (0..lead).map(|_| th(100)).collect();
                        if at == 0 { words.push(cd(0, 50, 0, 1, 1 << 3)); }
                        for k in 0..40u64 {
                            if across && k == at { words.push(th(100)); }
                            let low = if k != at { k + 1 } else if k == 0 { 0 } else { k - 1 };
                            words.push(cd(k % 2, low, 32 * (k % 2), k % 64, 1 << (k % 32)));
                        }
                        for (chunk, limit) in [(usize::MAX, usize::MAX), (72, 7), (66, 5), (128, 4), (8, usize::MAX), (104, 40)] {
                            check(&words, order, chunk, limit, &alloc::format!("{order:?} lead={lead} at={at} across={across} chunk={chunk} limit={limit}"));
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn today_simd_and_scalar_evt21_ledgers_agree_on_random_streams() {
        let mut rng = Rng(0x2545_F491_4F6C_DD1D);
        for case in 0..600 {
            let order = if case % 2 == 0 { WordOrder::Native } else { WordOrder::Legacy };
            let (mut t, mut low) = (1000u64, 0u64);
            let mut words = alloc::vec![th(t)];
            let rate = if case % 3 == 0 { 10 } else { 2 };
            for _ in 0..(8 + rng.next(400)) {
                let k = rng.next(32);
                if k < rate {
                    let step = match rng.next(16) { 0 => 2 + rng.next(4), 1 | 2 => 0, _ => 1 };
                    t += step;
                    if step > 0 { low = rng.next(8); }
                    words.push(th(t));
                } else if k < rate + 2 {
                    low = low.saturating_sub(1 + rng.next(6));
                    words.push(cd(rng.next(2), low, 32 * rng.next(2), rng.next(64), 1 << rng.next(32)));
                } else if k == rate + 2 {
                    words.push(cd(rng.next(2), rng.next(64), 32 * rng.next(3), rng.next(70), rng.next(1 << 32) as u32));
                } else if k == rate + 3 {
                    words.push(cd(rng.next(2), rng.next(64), 32 * rng.next(2), rng.next(64), 0));
                } else {
                    low = (low + rng.next(3)).min(63);
                    let y = if rng.next(40) == 0 { 64 + rng.next(8) } else { rng.next(64) };
                    words.push(cd(rng.next(2), low, 32 * rng.next(2), y, 1 << rng.next(32)));
                }
            }
            let chunk = [usize::MAX, 8 * (1 + rng.next(40) as usize), 1 + rng.next(200) as usize][rng.next(3) as usize];
            let limit = [usize::MAX, 4 + rng.next(60) as usize][rng.next(2) as usize];
            check(&words, order, chunk, limit, &alloc::format!("random case={case} chunk={chunk} limit={limit}"));
        }
    }

    struct Witness {
        slots: Vec<EventCD>,
        ts: Vec<i64>,
        ordered: usize,
        unordered: usize,
    }
    impl Sink for Witness {
        fn cd_vector(&mut self, _: u16, _: u16, _: u8, t: i64, mask: u32) { (0..mask.count_ones()).for_each(|_| self.ts.push(t)); }
        fn cd(&mut self, _: u16, _: u16, _: u8, t: i64) { self.ts.push(t); }
        fn cd_slots(&mut self, n: usize) -> Option<&mut [EventCD]> {
            self.slots.clear();
            self.slots.resize(n.min(48), EventCD::default());
            Some(&mut self.slots[..])
        }
        fn cd_commit(&mut self, k: usize) {
            self.unordered += 1;
            self.ts.extend(self.slots[..k].iter().map(|e| e.t));
        }
        unsafe fn cd_commit_written(&mut self, k: usize, ordered: bool) {
            let rows = &self.slots[..k];
            if ordered {
                assert!(rows.windows(2).all(|w| w[0].t <= w[1].t), "ORDERED_COMMIT_MUST_NOT_DESCEND");
                self.ordered += 1;
            } else {
                self.unordered += 1;
            }
            self.ts.extend(rows.iter().map(|e| e.t));
        }
        fn trigger(&mut self, _: i64, _: u8, _: bool) {}
        fn others(&mut self, _: i64, _: u16, _: u32) {}
        fn clock_epoch(&mut self, _: unievent_core::ClockEpoch, _: i64) {}
        fn flush(&mut self) {}
    }

    #[test]
    fn today_evt21_record_commits_are_flagged_ordered_only_without_descents() {
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        let mut w = Witness { slots: Vec::new(), ts: Vec::new(), ordered: 0, unordered: 0 };
        for _ in 0..200 {
            let (mut t, mut low) = (1000u64, 0u64);
            let mut words = alloc::vec![th(t)];
            for _ in 0..(8 + rng.next(300)) {
                match rng.next(16) {
                    0 => {
                        t += 1;
                        low = rng.next(8);
                        words.push(th(t));
                    }
                    1 => {
                        low = low.saturating_sub(1 + rng.next(6));
                        words.push(cd(1, low, 32 * rng.next(2), rng.next(64), 1 << rng.next(32)));
                    }
                    _ => {
                        low = (low + rng.next(3)).min(63);
                        words.push(cd(rng.next(2), low, 32 * rng.next(2), rng.next(64), 1 << rng.next(32)));
                    }
                }
            }
            let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            let mut scalar = Scalar(Vec::new());
            decoder(WordOrder::Native).decode(&bytes, &mut scalar);
            w.ts.clear();
            decoder(WordOrder::Native).decode(&bytes, &mut w);
            assert_eq!(w.ts, scalar.0.iter().map(|e| e.3).collect::<Vec<_>>(), "EVT21_WITNESS_EVENTS");
        }
        assert!(w.ordered > 0 && w.unordered > 0, "both kinds of commit: {} ordered, {} not", w.ordered, w.unordered);
    }
}
