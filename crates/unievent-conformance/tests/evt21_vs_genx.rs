//! EVT 2.1: the SDK must match an independent byte-field oracle call for call (CD vectors, triggers, OTHERS, in order)
//! and counter for counter, on random words, random chunk splits and every decoder option.
//! Literal wire rows anchor the oracle and SDK separately before the random comparisons.

use unievent_conformance::gen::{chunks, evt21_words, le64, splits, Rng};
use unievent_conformance::{genx_ref, GenxRec, Rec};
use unievent_evt::{Decoder, Evt21Decoder, WordOrder};

const SEEDS: u64 = 20_000;

#[derive(Clone, Copy)]
struct Cfg {
    legacy: bool,
    geom: Option<(u16, u16)>,
    tolerant: bool,
}

fn cfg(r: &mut Rng) -> Cfg {
    Cfg {
        legacy: r.chance(1, 4),
        geom: if r.chance(1, 2) { Some((1 + r.below(2048) as u16, 1 + r.below(2048) as u16)) } else { None },
        tolerant: r.chance(1, 3),
    }
}

// The unchanged reference predates reset epochs. Use it verbatim inside every epoch; this adapter identifies
// TIME_HIGH resets by byte fields and starts a fresh reference decoder there. Strict/tolerant wrap behavior and
// every reference assertion remain exercised. No SDK decode routine or timestamp representation is shared.
struct EpochOracle {
    decoder: genx_ref::Evt21Decoder,
    cfg: Cfg,
    high: Option<u32>,
    pending: Vec<u8>,
    stats: genx_ref::Stats,
}

fn reference(c: &Cfg) -> genx_ref::Evt21Decoder {
    let mut g = genx_ref::Evt21Decoder::new().with_tolerant_wrap(c.tolerant);
    if c.legacy { g = g.with_word_order(genx_ref::WordOrder::Legacy); }
    if let Some((w, h)) = c.geom { g = g.with_geometry(w, h); }
    g
}

impl EpochOracle {
    fn accept(&mut self, stored: [u8; 8], sink: &mut impl genx_ref::Sink) {
        let b = if self.cfg.legacy { [stored[4], stored[5], stored[6], stored[7], stored[0], stored[1], stored[2], stored[3]] } else { stored };
        if b[7] / 16 == 8 {
            let next = u32::from_le_bytes([b[4], b[5], b[6], b[7] % 16]);
            let threshold = if self.cfg.tolerant { 134_217_728 } else { 268_435_455 };
            if self.high.is_some_and(|previous| next < previous && previous - next < threshold) {
                self.decoder = reference(&self.cfg);
                self.stats.time_high_discrepancies += 1;
            }
            self.high = Some(next);
        }
        let before = self.decoder.stats;
        self.decoder.decode(&stored, sink);
        let after = self.decoder.stats;
        self.stats.time_high_discrepancies += after.time_high_discrepancies - before.time_high_discrepancies;
        self.stats.dropped_before_base += after.dropped_before_base - before.dropped_before_base;
        self.stats.reserved_words += after.reserved_words - before.reserved_words;
        self.stats.out_of_range_words += after.out_of_range_words - before.out_of_range_words;
    }
    fn decode(&mut self, bytes: &[u8], sink: &mut impl genx_ref::Sink) {
        self.pending.extend_from_slice(bytes);
        let n = self.pending.len() / 8 * 8;
        let words: Vec<[u8; 8]> = self.pending[..n].chunks_exact(8).map(|w| w.try_into().unwrap()).collect();
        self.pending.drain(..n);
        for word in words { self.accept(word, sink); }
    }
    fn decode_frame(&mut self, bytes: &[u8], sink: &mut impl genx_ref::Sink) -> genx_ref::FrameEnd {
        self.pending.clear();
        let (valid_len, marker) = genx_ref::valid_len_evt21(bytes);
        for word in bytes[..valid_len].chunks_exact(8) { self.accept(word.try_into().unwrap(), sink); }
        genx_ref::FrameEnd { valid_len, marker }
    }
    fn shift(&self) -> u64 { self.decoder.shift() }
    fn pending_bytes(&self) -> usize { self.pending.len() }
}

fn pair(c: &Cfg) -> (EpochOracle, Evt21Decoder) {
    let g = EpochOracle { decoder: reference(c), cfg: *c, high: None, pending: Vec::new(), stats: genx_ref::Stats::default() };
    let mut u = Evt21Decoder::new().with_tolerant_wrap(c.tolerant);
    if c.legacy { u = u.with_word_order(WordOrder::Legacy); }
    if let Some((w, h)) = c.geom { u = u.with_geometry(w, h); }
    (g, u)
}

fn same_counters(g: &EpochOracle, u: &Evt21Decoder) -> bool {
    let (s, c) = (g.stats, u.counters());
    s.time_high_discrepancies == c.time_high_discrepancies
        && s.dropped_before_base == c.words_before_base
        && s.reserved_words == c.reserved_words
        && s.out_of_range_words == c.out_of_range_words
}

#[test]
fn random_words_random_splits_match_genx() {
    let mut total_calls = 0usize;
    for seed in 0..SEEDS {
        let mut r = Rng(seed);
        let c = cfg(&mut r);
        let n = 1 + r.below(3000) as usize;
        let bytes = le64(&evt21_words(&mut r, n));
        // Each decoder gets its own independent random split.
        let (mut g, mut u) = pair(&c);
        let (mut gr, mut ur) = (GenxRec::default(), Rec::default());
        for ch in chunks(&bytes, &splits(&mut r, bytes.len())) {
            g.decode(ch, &mut gr);
        }
        for ch in chunks(&bytes, &splits(&mut r, bytes.len())) {
            u.decode(ch, &mut ur);
        }
        assert_eq!(ur.0, gr.0, "seed {seed}: sink calls differ");
        assert!(same_counters(&g, &u), "seed {seed}: counters differ: genx {:?} ue {:?}", g.stats, u.counters());
        assert_eq!(g.shift(), u.time_shift().unwrap_or(0), "seed {seed}: time shift");
        assert_eq!(g.pending_bytes(), u.pending_bytes(), "seed {seed}: pending bytes");
        total_calls += ur.0.len();
    }
    eprintln!("evt21 vs genx: {SEEDS} seeds, {total_calls} sink calls identical");
}

#[test]
fn frame_mode_and_mixed_calls_match_genx() {
    for seed in 0..SEEDS {
        let mut r = Rng(1_000_000 + seed);
        let c = cfg(&mut r);
        let (mut g, mut u) = pair(&c);
        let (mut gr, mut ur) = (GenxRec::default(), Rec::default());
        for _ in 0..1 + r.below(6) {
            let n = r.below(600) as usize;
            let mut bytes = le64(&evt21_words(&mut r, n));
            bytes.truncate(bytes.len().saturating_sub(r.below(8) as usize)); // ragged ends
            if r.chance(1, 2) {
                let ge = g.decode_frame(&bytes, &mut gr);
                let ue = u.decode_frame(&bytes, &mut ur);
                assert_eq!((ge.valid_len, ge.marker), (ue.valid_len, ue.marker), "seed {seed}: frame end");
                assert_eq!(genx_ref::valid_len_evt21(&bytes), unievent_evt::valid_len_evt21(&bytes));
            } else {
                for ch in chunks(&bytes, &splits(&mut r, bytes.len())) {
                    g.decode(ch, &mut gr);
                    u.decode(ch, &mut ur);
                }
            }
            assert_eq!(ur.0, gr.0, "seed {seed}");
            assert!(same_counters(&g, &u), "seed {seed}");
        }
    }
}

#[test]
fn byte_at_a_time_matches_whole() {
    for seed in 0..200 {
        let mut r = Rng(2_000_000 + seed);
        let bytes = le64(&evt21_words(&mut r, 500));
        let (mut g, mut u) = pair(&Cfg { legacy: false, geom: None, tolerant: false });
        let (mut gr, mut ur) = (GenxRec::default(), Rec::default());
        g.decode(&bytes, &mut gr);
        for b in &bytes {
            u.decode(std::slice::from_ref(b), &mut ur);
        }
        assert_eq!(ur.0, gr.0, "seed {seed}");
    }
}


#[test]
fn today_literal_evt21_wire_rows() {
    use unievent_conformance::Call;
    // Stored native bytes, written from the bitfield table, with no SDK encoder or word builder.
    let native: [u8; 64] = [
        1,0,0,0,0,0,0,0x10,              // one CD word before TIME_HIGH
        0,0,0,0,3,0,0,0x80,              // high unit 3 = 192 us
        0xA1,0,0,0x80,7,0,0x41,0x11,     // mask 0x800000a1, x=32,y=7,p=1,low=5
        0,0,0,0,1,0x11,0x40,0xA2,        // trigger id 17, rising,low=9
        0x78,0x56,0x34,0x12,0x16,0,0,0xE3,// OTHERS 0x16,payload 0x12345678,low=12
        0,0,0,0,0,0,0,0xF0,              // CONTINUED (ignored)
        0,0,0,0,0,0,0,0x20,              // reserved type 2
        1,0,0,0,0,0,2,0,                 // x=64 outside 64x8 geometry
    ];
    let truth = vec![Call::Cd { x0:32,y:7,p:1,t:5,mask:0x8000_00A1 }, Call::Trig { t:9,id:17,v:true }, Call::Oth { t:12,sub:0x16,payload:0x1234_5678 }];
    for legacy in [false, true] {
        let bytes = if legacy { native.chunks_exact(8).flat_map(|b| [b[4],b[5],b[6],b[7],b[0],b[1],b[2],b[3]]).collect::<Vec<_>>() } else { native.to_vec() };
        for cut in 0..=bytes.len() {
            let (mut oracle, mut sdk) = pair(&Cfg { legacy, geom:Some((64,8)), tolerant:false });
            let (mut reference, mut actual) = (GenxRec::default(), Rec::default());
            oracle.decode(&bytes[..cut], &mut reference); oracle.decode(&bytes[cut..], &mut reference);
            sdk.decode(&bytes[..cut], &mut actual); sdk.decode(&bytes[cut..], &mut actual);
            assert_eq!(reference.0, truth, "literal wire oracle, legacy={legacy}, cut={cut}");
            assert_eq!(actual.0, truth, "literal wire SDK, legacy={legacy}, cut={cut}");
            assert_eq!((oracle.stats.dropped_before_base,oracle.stats.reserved_words,oracle.stats.out_of_range_words,oracle.shift()), (1,1,1,192), "literal oracle counters");
            assert_eq!((sdk.counters().words_before_base,sdk.counters().reserved_words,sdk.counters().out_of_range_words,sdk.time_shift()), (1,1,1,Some(192)), "literal SDK counters");
        }
    }
}

#[test]
fn literal_reset_policy_keeps_reference_epoch_boundaries() {
    use unievent_conformance::Call;
    // High units 201326592 (3*2^32 us) -> 0: strict resets, tolerant wraps. CD low bits are both one.
    let bytes = [0,0,0,0,0,0,0,0x8C, 1,0,0,0,0,0,0x40,0x10, 0,0,0,0,0,0,0,0x80, 1,0,0,0,0,0,0x40,0x10];
    for tolerant in [false, true] {
        let (mut reference, mut sdk) = pair(&Cfg { legacy: false, geom: None, tolerant });
        let (mut a, mut b) = (GenxRec::default(), Rec::default());
        reference.decode(&bytes, &mut a);
        sdk.decode(&bytes, &mut b);
        let expected = vec![Call::Cd { x0: 0, y: 0, p: 1, t: 1, mask: 1 }, Call::Cd { x0: 0, y: 0, p: 1, t: if tolerant { 4_294_967_297 } else { 1 }, mask: 1 }];
        assert_eq!(a.0, expected, "independent literal reset/wrap oracle");
        assert_eq!(b.0, expected, "literal reset/wrap SDK policy");
        assert_eq!(sdk.epochs().last().0, if tolerant { 1 } else { 2 });
    }
}
