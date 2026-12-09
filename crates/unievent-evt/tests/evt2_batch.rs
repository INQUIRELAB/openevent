//! Equivalence guards for EVT2's four-word column optimization. These correctness cases also pass on the scalar
//! production base; the experiment's performance red is the paired Pi measurement, not a correctness defect.
#![cfg(feature = "alloc")]

use unievent_core::{CdSpare, ClockEpoch, EventCD, Geometry, Sink};
use unievent_evidence::LossLedger;
use unievent_evt::{Decoder, Evt2Decoder, TimeBase};
use unievent_stream::{EventBatch, SoaSink};

/// Disables both lending APIs, forcing the general scalar decoder with the real mark-preserving column sink.
struct Scalar<'a>(SoaSink<'a>);
impl Sink for Scalar<'_> {
    fn cd_vector(&mut self, x: u16, y: u16, p: u8, t: i64, m: u32) { self.0.cd_vector(x, y, p, t, m); }
    fn cd(&mut self, x: u16, y: u16, p: u8, t: i64) { self.0.cd(x, y, p, t); }
    fn trigger(&mut self, t: i64, id: u8, value: bool) { self.0.trigger(t, id, value); }
    fn others(&mut self, t: i64, subtype: u16, payload: u32) { self.0.others(t, subtype, payload); }
    fn clock_epoch(&mut self, epoch: ClockEpoch, t: i64) { self.0.clock_epoch(epoch, t); }
    fn flush(&mut self) { self.0.flush(); }
}

/// Lends a deliberately short record buffer, then publishes its exact rows to a real SoaSink for comparison.
struct Slots<'a> { sink: Scalar<'a>, slots: [EventCD; 17], limit: usize, lent: usize }
impl Sink for Slots<'_> {
    fn cd_vector(&mut self, x: u16, y: u16, p: u8, t: i64, m: u32) { self.sink.cd_vector(x, y, p, t, m); }
    fn cd(&mut self, x: u16, y: u16, p: u8, t: i64) { self.sink.cd(x, y, p, t); }
    fn cd_slots(&mut self, n: usize) -> Option<&mut [EventCD]> {
        self.lent = n.min(self.limit);
        Some(&mut self.slots[..self.lent])
    }
    fn cd_commit(&mut self, n: usize) {
        assert!(n <= self.lent);
        for e in &self.slots[..n] { self.sink.cd(e.x, e.y, e.p.try_into().unwrap(), e.t); }
        self.lent = 0;
    }
    fn trigger(&mut self, t: i64, id: u8, value: bool) { self.sink.trigger(t, id, value); }
    fn others(&mut self, t: i64, subtype: u16, payload: u32) { self.sink.others(t, subtype, payload); }
    fn clock_epoch(&mut self, epoch: ClockEpoch, t: i64) { self.sink.clock_epoch(epoch, t); }
    fn flush(&mut self) { self.sink.flush(); }
}

/// Caps each column loan independently, including empty loans, while retaining the real publication owner.
struct Columns<'a> { sink: SoaSink<'a>, limit: usize }
impl Sink for Columns<'_> {
    fn cd_vector(&mut self, x: u16, y: u16, p: u8, t: i64, m: u32) { self.sink.cd_vector(x, y, p, t, m); }
    fn cd(&mut self, x: u16, y: u16, p: u8, t: i64) { self.sink.cd(x, y, p, t); }
    fn cd_spare(&mut self, n: usize) -> Option<CdSpare<'_>> { self.sink.cd_spare(n.min(self.limit)) }
    fn trigger(&mut self, t: i64, id: u8, value: bool) { self.sink.trigger(t, id, value); }
    fn others(&mut self, t: i64, subtype: u16, payload: u32) { self.sink.others(t, subtype, payload); }
    fn clock_epoch(&mut self, epoch: ClockEpoch, t: i64) { self.sink.clock_epoch(epoch, t); }
    fn flush(&mut self) { self.sink.flush(); }
}

fn cd(x: u32, y: u32, p: u32, dt: u32) -> u32 { (p << 28) | (dt << 22) | (x << 11) | y }
fn th(t: u32) -> u32 { 0x8000_0000 | (t >> 6) }
fn le(words: &[u32]) -> Vec<u8> { words.iter().flat_map(|w| w.to_le_bytes()).collect() }
fn clean(n: usize) -> Vec<u32> { (0..n as u32).map(|i| cd(i % 16, (i * 7) % 16, i % 2, i % 64)).collect() }

fn ledger(d: &Evt2Decoder) -> String {
    let mut l = LossLedger::new();
    l.add_decoder(d.counters(), false);
    format!("{:?}", l.records())
}

fn compare(bytes: &[u8], ends: &[usize], strict: bool, tb: TimeBase, limit: usize) {
    let geometry = Geometry::new(16, 16);
    let init = Evt2Decoder::new().with_time_base(tb);
    let init = if strict { init.with_geometry(geometry) } else { init };
    let (mut fast, mut scalar, mut slots, mut columns) = (init.clone(), init.clone(), init.clone(), init);
    let (mut bf, mut bs, mut br, mut bc) = (EventBatch::new(geometry), EventBatch::new(geometry), EventBatch::new(geometry), EventBatch::new(geometry));
    let mut at = 0;
    for end in ends.iter().copied().chain(core::iter::once(bytes.len())) {
        assert!(end >= at && end <= bytes.len());
        fast.decode(&bytes[at..end], &mut SoaSink::new(&mut bf));
        scalar.decode(&bytes[at..end], &mut Scalar(SoaSink::new(&mut bs)));
        slots.decode(&bytes[at..end], &mut Slots { sink: Scalar(SoaSink::new(&mut br)), slots: [EventCD::default(); 17], limit, lent: 0 });
        columns.decode(&bytes[at..end], &mut Columns { sink: SoaSink::new(&mut bc), limit });
        assert_eq!(bf, bc, "Soa/short-columns after bytes {at}..{end}, strict={strict}, room={limit}");
        assert_eq!(format!("{fast:?}"), format!("{columns:?}"), "Soa/columns decoder state at {end}");
        assert_eq!(ledger(&fast), ledger(&columns));
        assert_eq!(bf, bs, "Soa/scalar after bytes {at}..{end}, strict={strict}");
        assert_eq!(bf, br, "Soa/slots after bytes {at}..{end}, strict={strict}, room={limit}");
        // Debug includes every decoder field, including stale carry-buffer bytes as well as the active prefix.
        assert_eq!(format!("{fast:?}"), format!("{scalar:?}"), "Soa/scalar decoder state at {end}");
        assert_eq!(format!("{fast:?}"), format!("{slots:?}"), "Soa/slots decoder state at {end}");
        assert_eq!(ledger(&fast), ledger(&scalar));
        assert_eq!(ledger(&fast), ledger(&slots));
        at = end;
    }
    columns.finish(&mut Columns { sink: SoaSink::new(&mut bc), limit });
    fast.finish(&mut SoaSink::new(&mut bf));
    scalar.finish(&mut Scalar(SoaSink::new(&mut bs)));
    slots.finish(&mut Scalar(SoaSink::new(&mut br)));
    assert_eq!(bf, bc);
    assert_eq!(format!("{fast:?}"), format!("{columns:?}"));
    assert_eq!(ledger(&fast), ledger(&columns));
    assert_eq!(bf, bs);
    assert_eq!(bf, br);
    assert_eq!(format!("{fast:?}"), format!("{scalar:?}"));
    assert_eq!(format!("{fast:?}"), format!("{slots:?}"));
    assert_eq!(ledger(&fast), ledger(&scalar));
    assert_eq!(ledger(&fast), ledger(&slots));
}

#[test]
fn clean_runs_polarities_and_short_slot_capacities() {
    for n in [0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 128] {
        let bytes = le(&[vec![th(6400)], clean(n)].concat());
        for strict in [false, true] {
            for limit in [0, 1, 2, 3, 4, 5, 7, 8, 9, 17] {
                compare(&bytes, &[], strict, TimeBase::FirstTimeHigh, limit);
                compare(&bytes, &[4], strict, TimeBase::Absolute, limit);
            }
        }
    }
}

#[test]
fn every_word_type_and_geometry_anomaly_in_every_lane() {
    for strict in [false, true] {
        for lane in 0..8 {
            // Includes CD OFF/ON, all reserved types (including IMU), TIME_HIGH, trigger, OTHERS, CONTINUED.
            for ty in 0..16u32 {
                let mut block = clean(32);
                block[lane] = (ty << 28) | cd(3, 5, 0, 11);
                let bytes = le(&[vec![th(6400)], block].concat());
                compare(&bytes, &[], strict, TimeBase::FirstTimeHigh, 17);
                compare(&bytes, &[4, 4 + lane * 4 + 1], strict, TimeBase::Absolute, 8);
            }
            for (x, y) in [(16, 1), (1, 16), (2047, 2047)] {
                let mut block = clean(32);
                block[lane] = cd(x, y, 1, 63);
                let bytes = le(&[vec![th(6400)], block].concat());
                compare(&bytes, &[], strict, TimeBase::FirstTimeHigh, 9);
                compare(&bytes, &[4, 4 + lane * 4 + 3], strict, TimeBase::Absolute, 7);
            }
        }
    }
}

#[test]
fn time_high_forward_reset_wrap_and_before_base_in_every_lane() {
    for strict in [false, true] {
        for tb in [TimeBase::FirstTimeHigh, TimeBase::Absolute] {
            for lane in 0..8 {
                for (base, next) in [(6400, 6464), (6400, 64), (0xFFFF_FFC0, 0)] {
                    // Top TIME_HIGH is 34-bit, represented below with its raw 28-bit payload.
                    let (base_word, next_word) = if base == 0xFFFF_FFC0 {
                        (0x8FFF_FFFF, th(next))
                    } else { (th(base), th(next)) };
                    let mut block = clean(32);
                    block[lane] = next_word;
                    let bytes = le(&[vec![cd(1, 1, 1, 0), 0xD000_0000, 0xE000_0014, base_word], block].concat());
                    compare(&bytes, &[], strict, tb, 17);
                    compare(&bytes, &[16, 16 + lane * 4 + 2], strict, tb, 8);
                }
            }
        }
    }
}

#[test]
fn every_byte_seam_partial_words_and_others_continuations() {
    let words = [vec![cd(1, 1, 1, 2), 0xC000_0000, th(6400)], clean(24),
        vec![0xA2C0_1F01, 0xE040_0014, 0xF123_4567, 0xE080_0016, cd(2, 3, 1, 6),
            0xF765_4321, th(64)], clean(17), vec![0xE0C0_0014]].concat();
    let mut bytes = le(&words);
    bytes.extend_from_slice(&[0x12, 0x34, 0x56]);
    for strict in [false, true] {
        for cut in 0..=bytes.len() {
            compare(&bytes, &[cut], strict, TimeBase::FirstTimeHigh, 9);
        }
        let ends: Vec<_> = (0..bytes.len()).step_by(3).collect();
        compare(&bytes, &ends, strict, TimeBase::Absolute, 7);
        // A final OTHERS with no next word and a final partial ordinary word each get exact truncation accounting.
        compare(&le(&[th(6400), 0xE000_0014]), &[5], strict, TimeBase::Absolute, 8);
        compare(&bytes[..bytes.len() - 7], &[1, 7, 31], strict, TimeBase::Absolute, 8);
    }
}
