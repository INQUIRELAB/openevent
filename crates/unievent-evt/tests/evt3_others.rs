use unievent_core::{ClockEpoch, Geometry, Sink};
use unievent_evt::{Decoder, Evt3Decoder};

#[derive(Default, Debug, PartialEq)]
struct Out {
    cd: Vec<(u16, u16, i64)>,
    others: Vec<(u16, u32)>,
}

impl Sink for Out {
    fn cd(&mut self, x: u16, y: u16, _: u8, t: i64) {
        self.cd.push((x, y, t));
    }
    fn cd_vector(&mut self, x0: u16, y: u16, _: u8, t: i64, mut m: u32) {
        while m != 0 {
            self.cd.push((x0 + m.trailing_zeros() as u16, y, t));
            m &= m - 1;
        }
    }
    fn trigger(&mut self, _: i64, _: u8, _: bool) {}
    fn others(&mut self, _: i64, subtype: u16, payload: u32) {
        self.others.push((subtype, payload));
    }
    fn clock_epoch(&mut self, _: ClockEpoch, _: i64) {}
    fn flush(&mut self) {}
}

fn bytes(words: &[u16]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

pub fn decode(words: &[u16]) -> (Out, u64) {
    let b = bytes(words);
    let mut whole = Out::default();
    let mut d = Evt3Decoder::new(Geometry { width: 1280, height: 720 });
    d.decode(&b, &mut whole);
    d.finish(&mut whole);
    for cut in 1..b.len() {
        let mut split = Out::default();
        let mut e = Evt3Decoder::new(Geometry { width: 1280, height: 720 });
        e.decode(&b[..cut], &mut split);
        e.decode(&b[cut..], &mut split);
        e.finish(&mut split);
        assert_eq!(split, whole, "EVT3_OTHERS_MUST_NOT_DEPEND_ON_THE_SPLIT: cut at byte {cut}");
    }
    (whole, d.counters().truncated_bytes)
}

const HEAD: [u16; 2] = [0x8001, 0x0005];

fn with_head(tail: &[u16]) -> Vec<u16> {
    HEAD.iter().chain(tail).copied().collect()
}

#[test]
fn a_payloadless_marker_at_the_end_does_not_strand_the_events_after_it() {
    let (out, truncated) = decode(&with_head(&[0xE0FF, 0x2010]));
    assert_eq!(out.cd.len(), 1, "EVT3_PAYLOADLESS_MARKER_MUST_NOT_STRAND_EVENTS: {out:?}");
    assert_eq!(truncated, 0);
    assert_eq!(out.others, [(0x0FF, 0)]);
}

#[test]
fn a_cut_continuation_never_swallows_the_time_high_and_events_after_it() {
    let (out, _) = decode(&with_head(&[0xE014, 0xF123, 0x8002, 0x2010, 0x2011]));
    assert_eq!(out.cd.iter().map(|e| e.0).collect::<Vec<_>>(), [0x10, 0x11], "EVT3_CUT_CONTINUATION_MUST_RESUME_AT_THE_FIRST_UNRELATED_WORD: {out:?}");
    assert_eq!(out.cd[0].2, 0x2000, "the TIME_HIGH after the cut prefix is read");
    assert!(out.others.is_empty(), "a malformed vendor event is not delivered: {out:?}");
}

#[test]
fn a_continuation_whose_last_word_is_not_continued_4_is_malformed() {
    let (out, _) = decode(&with_head(&[0xE014, 0xF123, 0xF456, 0x2010, 0x2011]));
    assert_eq!(out.cd.iter().map(|e| e.0).collect::<Vec<_>>(), [0x10, 0x11], "EVT3_EVERY_CONTINUATION_TYPE_MUST_BE_VALIDATED: {out:?}");
    assert!(out.others.is_empty());
}

#[test]
fn a_whole_continued_12_12_4_payload_is_delivered() {
    let (out, truncated) = decode(&with_head(&[0xE014, 0xF001, 0xF002, 0x7003, 0x2010]));
    assert_eq!(out.others, [(0x014, 0x001 | 0x002 << 12 | 0x3 << 24)], "EVT3_WHOLE_PAYLOAD_MUST_BE_DELIVERED");
    assert_eq!((out.cd.len(), truncated), (1, 0));
}

#[test]
fn a_marker_cut_by_the_end_of_the_stream_is_truncation() {
    let (out, truncated) = decode(&with_head(&[0x2010, 0xE014, 0xF001]));
    assert_eq!((out.cd.len(), truncated), (1, 4), "{out:?}");
    let (out, truncated) = decode(&with_head(&[0x2010, 0xE014]));
    assert_eq!((out.cd.len(), truncated), (1, 2), "{out:?}");
}
