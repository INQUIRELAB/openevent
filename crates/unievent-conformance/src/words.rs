//! Hand-built EVT 2.1 words (native order) and a sensor-like stream whose every event is known, for the invariant
//! models in `tests/inv_*.rs`.

use unievent_core::{Sink, Timestamp};

/// TIME_HIGH carrying sensor time `t_us` (64 us resolution).
pub fn th(t_us: u64) -> u64 {
    0x8 << 60 | ((t_us >> 6) & 0x0FFF_FFFF) << 32
}

/// CD word: one event at `x0 + i` for each set bit `i` of `mask`, at `t_us` (the word carries its low 6 bits).
pub fn cd(x0: u16, y: u16, p: u8, t_us: u64, mask: u32) -> u64 {
    (p as u64) << 60 | (t_us & 63) << 54 | (x0 as u64) << 43 | (y as u64) << 32 | mask as u64
}

pub fn trigger(t_us: u64, id: u8, rising: bool) -> u64 {
    0xA << 60 | (t_us & 63) << 54 | (id as u64 & 0x1F) << 40 | (rising as u64) << 32
}

/// OTHERS word. A subtype whose low byte is 0x19 would be the V4L2 end-of-frame marker, so it is refused.
pub fn others(t_us: u64, subtype: u16, payload: u32) -> u64 {
    assert_ne!(subtype & 0xFF, 0x19, "subtype would read as the end-of-frame marker");
    0xE << 60 | (t_us & 63) << 54 | (subtype as u64) << 32 | payload as u64
}

/// The end-of-frame marker as a live GenX320 buffer shows it: OpenEB's test (`w & 0xE00000FF00000000 ==
/// 0xE000001900000000`) with the sensor's timestamp bits set.
pub const MARKER: u64 = 0xE7C0_0019_0000_0000;

/// An OTHERS word of the sensor's own that passes the end-of-frame test, at tick 5 of its unit.
pub const MARKER_LIKE: u64 = 0xE140_0019_0000_0000;

/// A buffer as the receiver hands it across: the frame's `own` words, its marker, then `after` (the stale words of the
/// buffer's earlier use), then zeros to `len` bytes.
pub fn buffer(own: &[u64], after: &[u64], len: usize) -> Vec<u8> {
    let mut b = le(&[own, &[MARKER], after].concat());
    assert!(b.len() <= len, "a {len} byte buffer cannot hold {} bytes", b.len());
    b.resize(len, 0);
    b
}

pub fn le(words: &[u64]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// One CD event: x, y, polarity, time (us).
pub type Ev = (u16, u16, u8, Timestamp);

/// A sensor-like stream inside 320 x 320: `steps` TIME_HIGH words 64 us apart from `t0_us` (a multiple of 64), each
/// followed by `per` (1..=64) one-event CD words at distinct times inside the step. Returns the words and, per word,
/// the event it carries (`None` for TIME_HIGH).
pub fn sensor(t0_us: u64, steps: usize, per: usize) -> (Vec<u64>, Vec<Option<Ev>>) {
    assert!(t0_us % 64 == 0 && (1..=64).contains(&per));
    let (mut words, mut evs) = (Vec::new(), Vec::new());
    for i in 0..steps {
        let base = t0_us + 64 * i as u64;
        words.push(th(base));
        evs.push(None);
        for j in 0..per {
            let t = base + (j * 64 / per) as u64;
            let (x0, y, p) = (32 * ((i * 7 + j) % 10) as u16, ((i * 13 + j * 31) % 320) as u16, ((i + j) & 1) as u8);
            words.push(cd(x0, y, p, t, 1));
            evs.push(Some((x0, y, p, t as Timestamp)));
        }
    }
    (words, evs)
}

/// Collects CD events, one per set mask bit; triggers and OTHERS fall to the trait's defaults.
#[derive(Default, Debug)]
pub struct Events(pub Vec<Ev>);

impl Sink for Events {
    fn cd_vector(&mut self, x0: u16, y: u16, p: u8, t: Timestamp, mut mask: u32) {
        while mask != 0 {
            self.0.push((x0 + mask.trailing_zeros() as u16, y, p, t));
            mask &= mask - 1;
        }
    }
    fn trigger(&mut self, _: i64, _: u8, _: bool) {}
    fn others(&mut self, _: i64, _: u16, _: u32) {}
    fn clock_epoch(&mut self, _: unievent_core::ClockEpoch, _: i64) {}
    fn flush(&mut self) {}
}
