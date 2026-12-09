//! Independent EVT 2.1 format oracle used by conformance tests.
//! Decodes byte fields with a type table and a scalar state machine; known wire bytes in evt21_vs_genx.rs
//! pin both this oracle and the SDK. It intentionally shares no decode loop or timestamp representation
//! with the SDK. The adapter API remains available to the historical comparison benchmarks.

/// One contrast-detection event, laid out like OpenEB's `Metavision::EventCD` (16 bytes:
/// u16 x, u16 y, i16 p, i64 t), so a batch can be handed to C, C++ or numpy without conversion.
/// `t` is in microseconds, shifted so the first TIME_HIGH of the stream is time zero.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EventCD {
    pub x: u16,
    pub y: u16,
    pub p: i16,
    pub t: i64,
}

/// Order of the two 32-bit halves of each word as stored in the stream.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum WordOrder {
    /// The whole 64-bit word little-endian (GenX320).
    #[default]
    Native,
    /// Two little-endian 32-bit halves, most significant half first (IMX636; OpenEB `endianness=legacy`).
    Legacy,
}

/// Receives decoded events in stream order. Only `cd_vector` is required.
pub trait Sink {
    /// One CD word: events at (x0 + i, y) for every set bit i of `mask`, lowest bit first.
    fn cd_vector(&mut self, x0: u16, y: u16, p: i16, t: i64, mask: u32);
    /// EXT_TRIGGER: `id` 0 = EXTTRIG pin, 1 = pixel reset pin; `rising` is the edge polarity.
    fn trigger(&mut self, _t: i64, _id: u8, _rising: bool) {}
    /// OTHERS word (monitoring, ERC counters: subtype 0x0014 / 0x0016, count = payload & 0x3F_FFFF).
    fn others(&mut self, _t: i64, _subtype: u16, _payload: u32) {}
    /// End of a `decode` / `decode_frame` call: batching sinks deliver what they hold.
    fn flush(&mut self) {}
}

/// Calls `f(x, y, p, t)` once per CD event; inlined into the decode loop (fastest for folds).
pub struct Each<F>(pub F);

impl<F: FnMut(u16, u16, i16, i64)> Sink for Each<F> {
    #[inline(always)]
    fn cd_vector(&mut self, x0: u16, y: u16, p: i16, t: i64, mut mask: u32) {
        while mask != 0 {
            let b = mask.trailing_zeros() as u16;
            mask &= mask - 1;
            (self.0)(x0 + b, y, p, t);
        }
    }
}

/// CD events per batch. 2048 x 16 B = 32 KiB stays in a Cortex-A76 L1 data cache (64 KiB).
pub const BATCH: usize = 2048;

/// Collects CD events into OpenEB-layout arrays and calls `f(&[EventCD])` with 1..=BATCH events,
/// like OpenEB's 320-event forwarder. Triggers and OTHERS words are ignored (write a `Sink` for them).
pub struct Batch<F> {
    pub f: F,
    n: usize,
    sparse: bool,
    words: usize,
    events: usize,
    buf: [[u64; 2]; BATCH + 32],
}

impl<F: FnMut(&[EventCD])> Batch<F> {
    pub fn new(f: F) -> Self {
        Self { f, n: 0, sparse: true, words: 0, events: 0, buf: [[0; 2]; BATCH + 32] }
    }
}

impl<F: FnMut(&[EventCD])> Sink for Batch<F> {
    #[inline(always)]
    fn cd_vector(&mut self, x0: u16, y: u16, p: i16, t: i64, mask: u32) {
        // One bounds check per word; the 32-slot window holds any mask.
        let dst: &mut [[u64; 2]; 32] = (&mut self.buf[self.n..self.n + 32]).try_into().unwrap();
        // Each event is one 16-byte store: (x, y, p) packed in the first u64, t in the second.
        let base = pack(0, y, p);
        let k = mask.count_ones() as usize;
        let mut m = mask;
        let mut j = 0;
        if self.sparse {
            // About one event per word (real scenes at low rates): one step per event.
            while m != 0 {
                dst[j & 31] = [base | pack(x0 + m.trailing_zeros() as u16, 0, 0), t as u64];
                m &= m - 1;
                j += 1;
            }
        } else {
            // Dense: 4 events per step without testing the mask (slots past k are scratch,
            // overwritten later): ceil(k/4) steps, so the exit mispredicts at most once per word.
            while j < k {
                for s in 0..4 {
                    let x = x0.wrapping_add(m.trailing_zeros() as u16);
                    dst[(j + s) & 31] = [base | pack(x, 0, 0), t as u64];
                    m &= m.wrapping_sub(1);
                }
                j += 4;
            }
        }
        self.n += k;
        self.words += 1;
        self.events += k;
        if self.n >= BATCH {
            self.deliver();
        }
    }
    #[inline(always)]
    fn flush(&mut self) {
        // Pick the expansion for the next call from this call's density (constant within a call,
        // so the branch on it is always predicted). Sparse below 2 events per CD word.
        if self.words > 0 {
            self.sparse = self.events < 2 * self.words;
            (self.words, self.events) = (0, 0);
        }
        self.deliver();
    }
}

impl<F: FnMut(&[EventCD])> Batch<F> {
    #[inline(always)]
    fn deliver(&mut self) {
        if self.n > 0 {
            // SAFETY: EventCD is repr(C), 16 bytes, align 8 (asserted below), the same size and
            // alignment as [u64; 2]; every bit pattern is a valid EventCD, and `pack` places x, y, p
            // at byte offsets 0, 2, 4 in either byte order.
            let ev = unsafe { core::slice::from_raw_parts(self.buf.as_ptr() as *const EventCD, self.n) };
            (self.f)(ev);
            self.n = 0;
        }
    }
}

const _: () = assert!(core::mem::size_of::<EventCD>() == 16 && core::mem::align_of::<EventCD>() == 8);

/// The first 8 bytes of an `EventCD` (x, y, p, padding) as one u64 in native byte order.
#[inline(always)]
const fn pack(x: u16, y: u16, p: i16) -> u64 {
    let (x, y, p) = (x as u64, y as u64, p as u16 as u64);
    if cfg!(target_endian = "little") {
        x | y << 16 | p << 32
    } else {
        x << 48 | y << 32 | p << 16
    }
}

/// Counters a reader should surface: any nonzero value after a clean capture means lost or corrupt data.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    /// TIME_HIGH words that went backwards without a wrap (OpenEB logs "TimeHigh discrepancy").
    pub time_high_discrepancies: u64,
    /// Words dropped because no TIME_HIGH had been seen yet.
    pub dropped_before_base: u64,
    /// Words with a reserved type (2-7, 9, B-D): a sign of misaligned or wrongly ordered data.
    pub reserved_words: u64,
    /// CD words with a pixel outside the declared geometry (dropped).
    pub out_of_range_words: u64,
}

/// End of a V4L2 frame found by [`Evt21Decoder::decode_frame`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameEnd {
    /// Bytes of event data before the end-of-frame marker (or all whole words if none).
    pub valid_len: usize,
    pub marker: bool,
}

// A deliberately scalar oracle. Decode the format's byte fields directly; do not share the SDK's
// word dispatch, hot loop, carry runner, masks, geometry shortcut, or timestamp representation.
#[derive(Clone, Copy)]
enum Kind { Cd(i16), Reserved, High, Trigger, Others, Continued }
const KINDS: [Kind; 16] = [Kind::Cd(0), Kind::Cd(1), Kind::Reserved, Kind::Reserved,
    Kind::Reserved, Kind::Reserved, Kind::Reserved, Kind::Reserved, Kind::High, Kind::Reserved,
    Kind::Trigger, Kind::Reserved, Kind::Reserved, Kind::Reserved, Kind::Others, Kind::Continued];

#[derive(Clone, Debug)]
pub struct Evt21Decoder {
    high: Option<u32>,
    wraps: u64,
    shift: u64,
    order: WordOrder,
    tolerant_wrap: bool,
    width: u16,
    height: u16,
    pending: Vec<u8>,
    pub stats: Stats,
}

impl Default for Evt21Decoder {
    fn default() -> Self { Self::new() }
}

impl Evt21Decoder {
    pub fn new() -> Self {
        Self { high: None, wraps: 0, shift: 0, order: WordOrder::Native, tolerant_wrap: false,
            width: 2048, height: 2048, pending: Vec::new(), stats: Stats::default() }
    }
    pub fn with_word_order(mut self, order: WordOrder) -> Self { self.order = order; self }
    pub fn with_geometry(mut self, width: u16, height: u16) -> Self { self.width = width; self.height = height; self }
    pub fn with_tolerant_wrap(mut self, on: bool) -> Self { self.tolerant_wrap = on; self }
    pub fn shift(&self) -> u64 { self.shift }
    pub fn pending_bytes(&self) -> usize { self.pending.len() }

    pub fn decode<S: Sink>(&mut self, buf: &[u8], sink: &mut S) {
        // One queue of stored bytes, rather than the SDK's carry/run split. Frames discard this queue.
        self.pending.extend_from_slice(buf);
        let complete = self.pending.len() / 8 * 8;
        let words: Vec<[u8; 8]> = self.pending[..complete].chunks_exact(8).map(|b| b.try_into().unwrap()).collect();
        self.pending.drain(..complete);
        for word in words { self.accept(word, sink); }
        sink.flush();
    }

    pub fn decode_frame<S: Sink>(&mut self, buf: &[u8], sink: &mut S) -> FrameEnd {
        self.pending.clear();
        let (valid_len, marker) = valid_len_evt21(buf);
        for bytes in buf[..valid_len].chunks_exact(8) { self.accept(bytes.try_into().unwrap(), sink); }
        sink.flush();
        FrameEnd { valid_len, marker }
    }

    fn accept<S: Sink>(&mut self, stored: [u8; 8], sink: &mut S) {
        let b = match self.order {
            WordOrder::Native => stored,
            WordOrder::Legacy => [stored[4], stored[5], stored[6], stored[7], stored[0], stored[1], stored[2], stored[3]],
        };
        let kind = KINDS[(b[7] / 16) as usize];
        if let Kind::High = kind {
            // TIME_HIGH is a 28-bit unit number in bytes 4..7. Count wraps in units, not in a packed timestamp.
            let next = u32::from_le_bytes([b[4], b[5], b[6], b[7] % 16]);
            if let Some(previous) = self.high {
                if next < previous {
                    let minimum = if self.tolerant_wrap { 134_217_728 } else { 268_435_455 };
                    if previous - next >= minimum { self.wraps += 1; }
                    else { self.stats.time_high_discrepancies += 1; }
                }
            } else { self.shift = u64::from(next) * 64; }
            self.high = Some(next);
            return;
        }
        let Some(high) = self.high else { self.stats.dropped_before_base += 1; return; };
        let low = u64::from(b[7] % 16) * 4 + u64::from(b[6] / 64);
        let t = (self.wraps * 17_179_869_184 + u64::from(high) * 64 + low) as i64 - self.shift as i64;
        match kind {
            Kind::Cd(p) => {
                let x = u16::from(b[6] % 64) * 32 + u16::from(b[5] / 8);
                let y = u16::from(b[5] % 8) * 256 + u16::from(b[4]);
                let mask = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                let outside = y >= self.height || (0..32).any(|bit| mask & (1 << bit) != 0 && u32::from(x) + bit >= u32::from(self.width));
                // An empty mask still has a base; the SDK/OpenEB geometry contract rejects a base beyond width.
                if outside || (mask == 0 && x >= self.width) { self.stats.out_of_range_words += 1; }
                else { sink.cd_vector(x, y, p, t, mask); }
            }
            Kind::Trigger => sink.trigger(t, b[5] % 32, b[4] % 2 != 0),
            Kind::Others => sink.others(t, u16::from_le_bytes([b[4], b[5]]), u32::from_le_bytes([b[0], b[1], b[2], b[3]])),
            Kind::Reserved => self.stats.reserved_words += 1,
            Kind::Continued => {},
            Kind::High => unreachable!(),
        }
    }
}

/// Stored marker bytes, independent of decoder order. Partial trailing words are outside valid_len.
pub fn valid_len_evt21(buf: &[u8]) -> (usize, bool) {
    let words = buf.chunks_exact(8);
    for (n, b) in words.enumerate() {
        if b[7] & 0xE0 == 0xE0 && b[4] == 0x19 { return (n * 8, true); }
    }
    (buf.len() / 8 * 8, false)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bytes(words: &[u64]) -> Vec<u8> {
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    fn th(ts28: u64) -> u64 {
        (0x8u64 << 60) | (ts28 << 32)
    }

    fn cd(p: u64, ts6: u64, x0: u64, y: u64, mask: u32) -> u64 {
        (p << 60) | (ts6 << 54) | (x0 << 43) | (y << 32) | mask as u64
    }

    fn collect(d: &mut Evt21Decoder, buf: &[u8]) -> Vec<(u16, u16, i16, i64)> {
        let mut ev = Vec::new();
        d.decode(buf, &mut Each(|x, y, p, t| ev.push((x, y, p, t))));
        ev
    }

    fn collect_batch(d: &mut Evt21Decoder, buf: &[u8]) -> Vec<(u16, u16, i16, i64)> {
        let mut ev = Vec::new();
        d.decode(buf, &mut Batch::new(|b: &[EventCD]| ev.extend(b.iter().map(|e| (e.x, e.y, e.p, e.t)))));
        ev
    }

    #[test]
    fn drops_before_time_high_and_expands_mask() {
        let mut d = Evt21Decoder::new();
        let buf = bytes(&[cd(1, 0, 0, 0, 1), th(3), cd(1, 5, 32, 7, 0b1010_0001)]);
        assert_eq!(collect(&mut d, &buf), vec![(32, 7, 1, 5), (37, 7, 1, 5), (39, 7, 1, 5)]);
        assert_eq!(d.shift(), 192);
        assert_eq!(d.stats.dropped_before_base, 1);
    }

    #[test]
    fn full_and_sparse_masks_expand_in_bit_order() {
        for mask in [u32::MAX, 0x8000_0001, 0x5555_5555, 0xF0F0_000F, 1 << 31, 0b111, 0] {
            let buf = bytes(&[th(0), cd(0, 9, 64, 3, mask)]);
            let want: Vec<_> = (0..32).filter(|b| mask >> b & 1 == 1).map(|b| (64 + b as u16, 3, 0, 9)).collect();
            assert_eq!(collect(&mut Evt21Decoder::new(), &buf), want, "each, mask {mask:#x}");
            assert_eq!(collect_batch(&mut Evt21Decoder::new(), &buf), want, "batch, mask {mask:#x}");
        }
    }

    #[test]
    fn batches_split_without_loss() {
        // Several BATCH-sized deliveries: every event once, in order, each call at most BATCH + 31.
        let mut words = vec![th(1)];
        let nw = 3 * BATCH / 32 + 5;
        words.extend((0..nw).map(|i| cd(1, (i % 64) as u64, 0, (i % 320) as u64, u32::MAX)));
        let buf = bytes(&words);
        let mut calls = Vec::new();
        Evt21Decoder::new().decode(&buf, &mut Batch::new(|b: &[EventCD]| calls.push(b.len())));
        assert!(calls.iter().all(|&n| n > 0 && n < BATCH + 32));
        let ev = collect_batch(&mut Evt21Decoder::new(), &buf);
        assert_eq!(ev, collect(&mut Evt21Decoder::new(), &buf));
        assert_eq!(ev.len(), nw * 32);
    }

    #[test]
    fn marker_scan() {
        let marker = 0xE000_0019_0000_0000u64 | 0x1234;
        let buf = bytes(&[1u64 << 60, 0, marker, 1u64 << 60]);
        assert_eq!(valid_len_evt21(&buf), (16, true));
        assert_eq!(valid_len_evt21(&buf[..16]), (16, false));
    }

    #[test]
    fn decode_frame_stops_at_marker_like_the_scan() {
        let marker = 0xE000_0019_0000_0000u64;
        let stale = cd(1, 0, 0, 0, u32::MAX); // data after the marker must not be decoded
        let buf = bytes(&[th(2), cd(0, 1, 0, 1, 0b11), marker, stale]);
        let mut n = 0;
        let end = Evt21Decoder::new().decode_frame(&buf, &mut Each(|_, _, _, _| n += 1));
        assert_eq!(end, FrameEnd { valid_len: 16, marker: true });
        assert_eq!(valid_len_evt21(&buf), (16, true));
        assert_eq!(n, 2);
        // Legacy order: the marker test applies to the stored word, as in OpenEB's scan.
        let legacy = bytes(&[th(2).rotate_left(32), cd(0, 1, 0, 1, 0b11).rotate_left(32), marker, stale]);
        let mut d = Evt21Decoder::new().with_word_order(WordOrder::Legacy);
        assert_eq!(d.decode_frame(&legacy, &mut Each(|_, _, _, _| {})).valid_len, 16);
    }

    #[test]
    fn time_high_wrap() {
        let mut d = Evt21Decoder::new();
        let buf = bytes(&[th(0x0FFF_FFFF), th(0), cd(1, 0, 0, 0, 1)]);
        let ev = collect(&mut d, &buf);
        // wrapped: loop counter 1, high = 0 -> raw 2^34; shift = max high
        assert_eq!(ev[0].3, (1i64 << 34) - (((1i64 << 28) - 1) << 6));
    }

    /// Finding: a word split across two `decode` calls. The shipped decoder dropped the 4 trailing
    /// bytes and then read every later word shifted by 4 bytes (all events lost or garbage).
    #[test]
    fn partial_words_across_calls() {
        let words = [th(5), cd(1, 3, 32, 10, 0b1011), th(6), cd(0, 7, 64, 11, 0xFFFF_0000)];
        let buf = bytes(&words);
        let whole = collect(&mut Evt21Decoder::new(), &buf);
        assert_eq!(whole.len(), 3 + 16);
        for cut in 1..buf.len() {
            let mut d = Evt21Decoder::new();
            let mut ev = collect(&mut d, &buf[..cut]);
            ev.extend(collect(&mut d, &buf[cut..]));
            assert_eq!(ev, whole, "split at byte {cut}");
            assert_eq!(d.pending_bytes(), 0);
        }
        // One byte at a time.
        let mut d = Evt21Decoder::new();
        let ev: Vec<_> = buf.iter().flat_map(|b| collect(&mut d, std::slice::from_ref(b))).collect();
        assert_eq!(ev, whole);
    }

    /// Finding: IMX636 / `endianness=legacy` streams have swapped 32-bit halves.
    #[test]
    fn legacy_word_order() {
        let words = [th(5), cd(1, 3, 32, 10, 0b1011)];
        let legacy: Vec<u64> = words.iter().map(|w| w.rotate_left(32)).collect();
        let want = collect(&mut Evt21Decoder::new(), &bytes(&words));
        let got = collect(&mut Evt21Decoder::new().with_word_order(WordOrder::Legacy), &bytes(&legacy));
        assert_eq!(got, want);
        assert_ne!(collect(&mut Evt21Decoder::new(), &bytes(&legacy)), want);
    }

    /// Finding: OpenEB counts a loop only on the exact max -> 0 TIME_HIGH step. If data is lost
    /// across the wrap, time jumps back by 2^34 us; the tolerant option keeps it monotonic.
    #[test]
    fn wrap_with_lost_data() {
        let buf = bytes(&[th(0x0FFF_FFFF - 100), cd(1, 0, 0, 0, 1), th(10), cd(1, 0, 0, 0, 1)]);
        let strict = collect(&mut Evt21Decoder::new(), &buf);
        assert!(strict[1].3 < strict[0].3, "OpenEB rule: time goes backwards by ~2^34 us");
        let mut d = Evt21Decoder::new().with_tolerant_wrap(true);
        let tol = collect(&mut d, &buf);
        assert_eq!(tol[1].3 - tol[0].3, (111 * 64) as i64);
        assert_eq!(d.stats.time_high_discrepancies, 0);
    }

    #[test]
    fn geometry_drops_and_counts_out_of_range() {
        let buf = bytes(&[th(1), cd(1, 0, 288, 5, 1 << 31), cd(1, 0, 320, 5, 1), cd(1, 0, 0, 320, 1)]);
        let mut d = Evt21Decoder::new().with_geometry(320, 320);
        assert_eq!(collect(&mut d, &buf), vec![(319, 5, 1, 0)]);
        assert_eq!(d.stats.out_of_range_words, 2);
        // Default geometry 2048 x 2048 passes every 11-bit coordinate except a base of 2016 + 32.
        assert_eq!(collect(&mut Evt21Decoder::new(), &bytes(&[th(1), cd(1, 0, 2016, 2047, 1)])).len(), 1);
    }

    #[test]
    fn triggers_and_others_reach_the_sink_in_order() {
        #[derive(Default)]
        struct Rec(Vec<String>);
        impl Sink for Rec {
            fn cd_vector(&mut self, x0: u16, _: u16, _: i16, t: i64, mask: u32) {
                self.0.push(format!("cd{x0},{t},{}", mask.count_ones()));
            }
            fn trigger(&mut self, t: i64, id: u8, rising: bool) {
                self.0.push(format!("trig{t},{id},{rising}"));
            }
            fn others(&mut self, t: i64, subtype: u16, payload: u32) {
                self.0.push(format!("oth{t},{subtype:#x},{payload}"));
            }
        }
        let trig = (0xAu64 << 60) | (4u64 << 54) | (1u64 << 40) | (1u64 << 32);
        let erc = (0xEu64 << 60) | (6u64 << 54) | (0x16u64 << 32) | 1234;
        let buf = bytes(&[th(1), cd(1, 2, 0, 0, 0b11), trig, erc, cd(0, 9, 32, 0, 1), 0x3u64 << 60]);
        let mut d = Evt21Decoder::new();
        let mut r = Rec::default();
        d.decode(&buf, &mut r);
        assert_eq!(r.0, ["cd0,2,2", "trig4,1,true", "oth6,0x16,1234", "cd32,9,1"]);
        assert_eq!(d.stats.reserved_words, 1);
    }
}
