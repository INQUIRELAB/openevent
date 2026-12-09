//! A word that passes OpenEB's end-of-frame test may be an OTHERS word of the sensor inside its frame. The decoder ends
//! the frame at the first such word, as OpenEB does, and judges the words after it only to name the loss and size the
//! archive's share (evt21.rs `check_after_marker`): a TIME_HIGH later than the frame's first, at most 64 us ahead of
//! its time and before any older one or declared zero word, shows a cut (`marker_mid_frame`); data that no content
//! settles is `marker_unresolved` with its bytes. Nothing after the word is decoded.

use unievent_core::Sink;
use unievent_evt::{Decoder, Evt21Decoder, FrameEnd, TimeBase};

/// What a sink saw, in order: CD events `(x, y, t)` and OTHERS words `(t, subtype)`.
#[derive(Default, PartialEq, Debug)]
struct Seen {
    cd: Vec<(u16, u16, i64)>,
    others: Vec<(i64, u16)>,
}

impl Sink for Seen {
    fn cd_vector(&mut self, x0: u16, y: u16, _p: u8, t: i64, mut m: u32) {
        while m != 0 {
            self.cd.push((x0 + m.trailing_zeros() as u16, y, t));
            m &= m - 1;
        }
    }
    fn trigger(&mut self, _: i64, _: u8, _: bool) {}
    fn others(&mut self, t: i64, subtype: u16, _: u32) {
        self.others.push((t, subtype));
    }
    fn clock_epoch(&mut self, _: unievent_core::ClockEpoch, _: i64) {}
    fn flush(&mut self) {}
}

fn th(t: u64) -> u64 {
    (0x8u64 << 60) | (((t >> 6) & 0x0FFF_FFFF) << 32)
}
fn cd(x: u64, y: u64, t: u64) -> u64 {
    (1u64 << 60) | ((t & 63) << 54) | (x << 43) | (y << 32) | 1
}
/// An OTHERS word of the sensor that passes the end-of-frame test (subtype 0x0019, tick 5 of its unit).
const INSIDE: u64 = 0xE140_0019_0000_0000;
/// A real marker.
const MARKER: u64 = 0xE7C0_0019_0000_0000;

fn bytes(w: &[u64]) -> Vec<u8> {
    w.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// A decoder with the zero tail declared unwritten, whose boot has seen the TIME_HIGH `t`.
fn started_at(t: u64) -> Evt21Decoder {
    let mut d = Evt21Decoder::new().with_time_base(TimeBase::Absolute).with_unwritten_zero(true);
    d.decode_frame(&bytes(&[th(t), cd(0, 0, t + 1), MARKER]), &mut Seen::default());
    d
}

fn run(frame: &[u64], tail: &[u8]) -> (FrameEnd, Seen, Evt21Decoder) {
    let mut d = started_at(6400);
    let mut s = Seen::default();
    let end = d.decode_frame(&[bytes(frame), tail.to_vec()].concat(), &mut s);
    (end, s, d)
}

#[test]
fn the_frame_ends_at_the_first_word_and_a_proven_cut_is_counted() {
    let frame = [th(6464), cd(1, 1, 6470), INSIDE, th(6528), cd(2, 2, 6530), MARKER];
    let (end, s, d) = run(&frame, &[0; 64]);
    assert_eq!((end.valid_len, end.marker), (16, true), "OpenEB ends the frame at the first word that passes the test");
    assert_eq!((s.cd, s.others), (vec![(1, 1, 6470)], vec![]), "nothing after it is decoded");
    assert_eq!(d.counters().marker_mid_frame, 1, "the cut is counted");
    assert_eq!(d.frame_own_len(), 8 * 5, "the archive keeps the whole frame: the word and the data after it, up to the real marker");
}

#[test]
fn an_older_time_high_after_the_word_shows_it_the_frames_marker() {
    // the older words after it are the buffer's earlier use: nothing is lost
    let (end, s, d) = run(&[th(6464), cd(1, 1, 6470), MARKER, th(6400), cd(9, 9, 6401)], &[0; 64]);
    assert_eq!((end.valid_len, end.marker, s.cd.len()), (16, true, 1));
    assert_eq!((d.counters().marker_mid_frame, d.counters().marker_unresolved, d.frame_own_len()), (0, 0, 16));
}

#[test]
fn a_zero_word_after_the_word_shows_it_the_frames_marker() {
    // the sensor never sends the all-zero word: what follows the marker is the buffer's unwritten rest
    let (end, s, d) = run(&[th(6464), cd(1, 1, 6470), MARKER], &[0; 64]);
    assert_eq!((end.valid_len, end.marker, s.cd.len()), (16, true, 1));
    assert_eq!((d.counters().marker_mid_frame, d.counters().marker_unresolved, d.frame_own_len()), (0, 0, 16));
}

#[test]
fn data_after_the_marker_that_no_content_settles_stays_undecided() {
    // two data words and a marker, no TIME_HIGH among them: they may be the frame's own or stale
    let (end, s, d) = run(&[th(6464), cd(1, 1, 6470), MARKER, cd(5, 5, 6401), cd(6, 6, 6402), MARKER], &[0; 64]);
    assert_eq!((end.valid_len, end.marker, s.cd.len()), (16, true, 1));
    let c = d.counters();
    assert_eq!((c.marker_mid_frame, c.marker_unresolved, c.marker_unresolved_bytes), (0, 1, 16));
}

/// A TIME_HIGH of the frame's start unit shows nothing: a buffer reused within one unit can hold exactly that. Two
/// frames in one 64 us unit, the second in the first one's buffer: it wrote its TIME_HIGH and its marker, and the
/// first one's TIME_HIGH, event and marker follow.
#[test]
fn a_time_high_of_the_frames_start_unit_shows_no_cut() {
    let mut d = started_at(6400);
    let mut s = Seen::default();
    let end = d.decode_frame(&bytes(&[th(6400), MARKER, th(6400), cd(5, 5, 6403), MARKER, 0, 0, 0]), &mut s);
    assert_eq!((end.valid_len, end.marker), (8, true));
    assert!(s.cd.is_empty() && s.others.is_empty(), "the earlier frame's event and marker are not decoded: {s:?}");
    let c = d.counters();
    assert_eq!((c.marker_mid_frame, c.marker_unresolved, c.marker_unresolved_bytes), (0, 1, 16), "they are undecided, with their bytes");
    assert_eq!(d.frame_own_len(), 8 + 8 + 16, "the archive keeps the frame, the word after it and the undecided bytes");
}

/// The stream's first frame has no earlier time: its own first TIME_HIGH is its start.
#[test]
fn the_first_frame_of_a_stream_is_judged_against_its_own_first_time_high() {
    let mut d = Evt21Decoder::new().with_time_base(TimeBase::Absolute).with_unwritten_zero(true);
    d.decode_frame(&bytes(&[th(6464), cd(1, 1, 6465), MARKER, th(6464), cd(5, 5, 6466), MARKER, 0, 0]), &mut Seen::default());
    assert_eq!((d.counters().marker_mid_frame, d.counters().marker_unresolved_bytes), (0, 16), "an equal TIME_HIGH after the marker shows nothing");
    let mut d = Evt21Decoder::new().with_time_base(TimeBase::Absolute).with_unwritten_zero(true);
    d.decode_frame(&bytes(&[th(6464), cd(1, 1, 6465), INSIDE, th(6528), cd(2, 2, 6530), MARKER, 0, 0]), &mut Seen::default());
    assert_eq!((d.counters().marker_mid_frame, d.counters().marker_unresolved), (1, 0), "a later one shows the cut");
}

/// The time wraps at 2^34 us: a TIME_HIGH after the wrap is later than a start before it.
#[test]
fn a_time_high_across_the_wrap_is_later() {
    let last = (1u64 << 34) - 64;
    let mut d = started_at(last - 64);
    let end = d.decode_frame(&[bytes(&[th(last), cd(1, 1, last + 1), INSIDE, th(0), cd(2, 2, 2), MARKER]), vec![0; 64]].concat(), &mut Seen::default());
    assert_eq!((end.valid_len, d.counters().marker_mid_frame), (16, 1));
}

#[test]
fn framed_native_empty_word_proof_is_conservative() {
    use unievent_evt::evt21::framed_native_word_is_event_free as empty;
    for word in [0xE7C0_0019_0000_0000u64, 0xF000_0000_0000_0000, 0xFFFF_FFFF_FFFF_FFFF] {
        assert!(empty(word.to_le_bytes()));
    }
    for ty in 0..16u64 {
        if ty == 0xF { continue; }
        assert!(!empty(((ty << 60) | 1).to_le_bytes()), "unproven word type {ty:x} certified");
    }
    assert!(!empty(0u64.to_le_bytes()));
    assert!(!empty(0xE7C0_0019_0000_0000u64.to_be_bytes()), "non-native bytes certified");
}
