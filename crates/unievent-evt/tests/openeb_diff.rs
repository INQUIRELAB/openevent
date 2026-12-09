
use unievent_core::{Geometry, Sink};
use unievent_evidence::LossLedger;
use unievent_evt::{Decoder, Evt3Decoder};

#[derive(Default)]
struct Rec {
    cd: Vec<(u16, u16, u8, i64)>,
    others: Vec<(u16, u32)>,
}
impl Sink for Rec {
    fn cd_vector(&mut self, x0: u16, y: u16, p: u8, t: i64, mut m: u32) {
        while m != 0 {
            self.cd.push((x0 + m.trailing_zeros() as u16, y, p, t));
            m &= m - 1;
        }
    }
    fn trigger(&mut self, _: i64, _: u8, _: bool) {}
    fn others(&mut self, _: i64, subtype: u16, payload: u32) {
        self.others.push((subtype, payload));
    }
    fn clock_epoch(&mut self, _: unievent_core::ClockEpoch, _: i64) {}
    fn flush(&mut self) {}
}

fn evt3(words: &[u16]) -> (Rec, LossLedger) {
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let mut d = Evt3Decoder::new(Geometry::new(320, 320));
    let mut s = Rec::default();
    d.decode(&bytes, &mut s);
    d.finish(&mut s);
    let mut l = LossLedger::new();
    l.add_decoder(d.counters(), true);
    (s, l)
}

#[test]
fn evt3_blacklisted_others_does_not_swallow_an_event() {
    let (s, l) = evt3(&[0x8000, 0xE006, 0xF5E1, 0x00B7, 0x28AB]);
    assert!(s.cd == [(171, 183, 1, 0)] && s.others.is_empty() && l.is_clean(), "OPENEB_BLACKLISTED_OTHERS_IS_ONE_WORD: OpenEB delivers this event and counts nothing lost; cd {:?} others {:?} ledger {}", s.cd, s.others, l.to_json());
}

#[test]
fn evt3_blacklisted_others_does_not_swallow_a_row() {
    let (s, _) = evt3(&[0x8000, 0x005D, 0xE004, 0xF0E5, 0x6240, 0x00B5, 0x2861]);
    assert_eq!(s.cd, [(97, 181, 1, 576)]);
}

#[test]
fn evt3_blacklisted_others_does_not_swallow_a_time_low() {
    let (s, _) = evt3(&[0x8001, 0xE000, 0xFA79, 0x6B80, 0x00BC, 0x00C7, 0x28A3]);
    assert_eq!(s.cd, [(163, 199, 1, 7040)]);
}

#[test]
fn evt3_blacklisted_others_at_the_end_keeps_the_last_event() {
    let (s, _) = evt3(&[0x8000, 0x0005, 0xE009, 0x2006]);
    assert_eq!(s.cd, [(6, 5, 0, 0)]);
}

#[test]
fn evt3_other_subtypes_keep_their_payload() {
    let (s, l) = evt3(&[0x8000, 0xE014, 0xF001, 0xF002, 0x7003, 0x0005, 0x2006]);
    assert_eq!(s.cd, [(6, 5, 0, 0)]);
    assert_eq!(s.others, [(0x014, 0x001 | 0x002 << 12 | 0x3 << 24)]);
    assert!(l.is_clean(), "{}", l.to_json());
}

fn evt2(words: &[u32]) -> (Rec, LossLedger) {
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let mut d = unievent_evt::Evt2Decoder::new();
    let mut s = Rec::default();
    d.decode(&bytes, &mut s);
    d.finish(&mut s);
    let mut l = LossLedger::new();
    l.add_decoder(d.counters(), false);
    (s, l)
}

#[test]
fn evt2_first_time_high_near_the_wrap_is_not_a_wrap() {
    let (s, l) = evt2(&[0x8FFF_FFFF, 0x1445_C1AD]);
    assert_eq!(s.cd, [(184, 429, 1, 17)]);
    assert!(l.is_clean(), "{}", l.to_json());
}

#[test]
fn evt2_rate_control_others_without_continued_decodes() {
    let (s, l) = evt2(&[0x8000_0001, 0xE000_0016, 0x8000_0001, 0x1000_0805]);
    assert_eq!(s.cd, [(1, 5, 1, 0)]);
    assert!(l.is_clean(), "{}", l.to_json());
}

fn vectors(words: &[u16]) -> (Vec<(u16, u16, u8, i64)>, LossLedger) {
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let mut d = Evt3Decoder::new(Geometry::new(640, 480));
    let mut s = Rec::default();
    d.decode(&bytes, &mut s);
    d.finish(&mut s);
    let mut l = LossLedger::new();
    l.add_decoder(d.counters(), true);
    (s.cd, l)
}

#[test]
fn evt3_vectors_outside_the_group_decode_by_the_word_table() {
    let row = |y: u16, p: u8, xs: &[u16]| xs.iter().map(|&x| (x, y, p, 4096i64)).collect::<Vec<_>>();
    let (cd, l) = vectors(&[0x8591, 0x024D, 0x2CFA, 0x8D29, 0x8592, 0x39B8, 0x0135, 0x475F, 0x0132, 0x2B46]);
    let mut want = row(309, 1, &[440, 441, 442, 443, 444, 446, 448, 449, 450]);
    want.push((838, 306, 1, 4096));
    assert_eq!(cd, want);
    assert!(!l.to_json().contains("InvalidVectorBase"), "{}", l.to_json());
    let (cd, l) = vectors(&[0x87FF, 0x0174, 0x3060, 0x4000, 0x4000, 0x6001]);
    assert!(cd.is_empty() && l.is_clean(), "{cd:?} {}", l.to_json());
    let (cd, l) = vectors(&[0x87FF, 0x3060, 0x0174, 0x4031, 0x5003, 0x2001]);
    let mut want = row(372, 0, &[96, 100, 101, 108, 109]);
    want.push((1, 372, 0, 4096));
    assert_eq!(cd, want);
    assert!(l.is_clean(), "{}", l.to_json());
    let (cd, l) = vectors(&[0x87FF, 0x3060, 0x0174, 0x5001]);
    assert_eq!(cd, row(372, 0, &[96]));
    assert!(l.is_clean(), "{}", l.to_json());
}
