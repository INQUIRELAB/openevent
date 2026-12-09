//! Seeded generators for property tests and benchmarks (deterministic: a failing seed reproduces).

use unievent_core::Geometry;
use unievent_stream::EventBatch;

/// SplitMix64.
#[derive(Clone, Debug)]
pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Uniform in [0, n).
    pub fn below(&mut self, n: u64) -> u64 {
        if n == 0 {
            0
        } else {
            self.next() % n
        }
    }
    pub fn chance(&mut self, num: u64, den: u64) -> bool {
        self.below(den) < num
    }
}

/// Random EVT 2.1 words, weighted towards valid structure: CD words with varied masks, TIME_HIGH that mostly
/// advances but sometimes jumps back, wraps or repeats, triggers, OTHERS, CONTINUED, reserved types, V4L2
/// end-of-frame markers and fully random words.
pub fn evt21_words(r: &mut Rng, n: usize) -> Vec<u64> {
    let mut th: u64 = r.below(1 << 28);
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let k = r.below(100);
        let w = if k < 50 {
            let mask = match r.below(5) {
                0 => 1u32 << r.below(32),
                1 => u32::MAX,
                2 => 0,
                _ => r.next() as u32,
            };
            let x0 = if r.chance(3, 4) { r.below(64) * 32 } else { r.below(2048) };
            (r.below(2) << 60) | (r.below(64) << 54) | (x0 << 43) | (r.below(2048) << 32) | mask as u64
        } else if k < 68 {
            th = match r.below(20) {
                0 => r.below(1 << 28),                      // jump anywhere
                1 => (1 << 28) - 1 - r.below(3),           // near the wrap
                2 => 0,                                     // wrap target
                3 => th.saturating_sub(r.below(100)),      // small step back
                _ => (th + r.below(3)) & 0x0FFF_FFFF,      // advance
            };
            (0x8u64 << 60) | (th << 32) | (r.next() & 0xFFFF_FFFF)
        } else if k < 73 {
            (0xAu64 << 60) | (r.next() & 0x0FFF_FFFF_FFFF_FFFF)
        } else if k < 78 {
            (0xEu64 << 60) | (r.next() & 0x0FFF_FFFF_FFFF_FFFF)
        } else if k < 81 {
            (0xFu64 << 60) | (r.next() & 0x0FFF_FFFF_FFFF_FFFF)
        } else if k < 84 {
            0xE000_0019_0000_0000 | (r.next() & 0x1FFF_FF00_FFFF_FFFF) // end-of-frame marker
        } else if k < 90 {
            let ty = [2u64, 3, 4, 5, 6, 7, 9, 0xB, 0xC, 0xD][r.below(10) as usize];
            (ty << 60) | (r.next() & 0x0FFF_FFFF_FFFF_FFFF)
        } else {
            r.next()
        };
        out.push(w);
    }
    out
}

/// Random EVT 2.0 words (32-bit), same weighting idea.
pub fn evt2_words(r: &mut Rng, n: usize) -> Vec<u32> {
    let mut th: u32 = r.below(1 << 28) as u32;
    (0..n)
        .map(|_| {
            let k = r.below(100);
            if k < 55 {
                (r.below(2) as u32) << 28 | (r.next() as u32 & 0x0FFF_FFFF)
            } else if k < 70 {
                th = match r.below(20) {
                    0 => r.below(1 << 28) as u32,
                    1 => (1 << 28) - 1 - r.below(3) as u32,
                    2 => 0,
                    3 => th.saturating_sub(r.below(100) as u32),
                    _ => (th + r.below(3) as u32) & 0x0FFF_FFFF,
                };
                0x8 << 28 | th
            } else if k < 76 {
                0xA << 28 | (r.next() as u32 & 0x0FFF_FFFF)
            } else if k < 84 {
                0xE << 28 | (r.next() as u32 & 0x0FFF_FFFF)
            } else if k < 92 {
                0xF << 28 | (r.next() as u32 & 0x0FFF_FFFF)
            } else {
                r.next() as u32
            }
        })
        .collect()
}

/// Random EVT 3.0 words (16-bit): every type, with TIME_HIGH mostly advancing.
pub fn evt3_words(r: &mut Rng, n: usize) -> Vec<u16> {
    let mut th: u16 = r.below(4096) as u16;
    (0..n)
        .map(|_| {
            let k = r.below(100);
            let (ty, c): (u16, u16) = if k < 12 {
                th = match r.below(12) {
                    0 => r.below(4096) as u16,
                    1 => 4095,
                    2 => 0,
                    _ => (th + r.below(2) as u16) & 0xFFF,
                };
                (0x8, th)
            } else if k < 20 {
                (0x0, if r.chance(9, 10) { r.below(720) as u16 } else { r.below(4096) as u16 })
            } else if k < 35 {
                (0x2, r.below(4096) as u16)
            } else if k < 42 {
                (0x3, if r.chance(9, 10) { r.below(1280) as u16 } else { r.below(4096) as u16 })
            } else if k < 60 {
                (0x4, r.below(4096) as u16)
            } else if k < 66 {
                (0x5, r.below(4096) as u16)
            } else if k < 74 {
                (0x6, r.below(4096) as u16)
            } else if k < 80 {
                (0xE, r.below(4096) as u16)
            } else if k < 86 {
                (0xF, r.below(4096) as u16)
            } else {
                (r.below(16) as u16, r.below(4096) as u16)
            };
            ty << 12 | c
        })
        .collect()
}

/// Splits `len` bytes into chunks: many tiny ones (1..17 bytes, to cut words and groups) mixed with large ones.
pub fn splits(r: &mut Rng, len: usize) -> Vec<usize> {
    let mut cuts = Vec::new();
    let mut pos = 0;
    while pos < len {
        let step = match r.below(4) {
            0 => 1 + r.below(17) as usize,
            1 => 1 + r.below(64) as usize,
            2 => 0, // empty slice
            _ => 1 + r.below(4096) as usize,
        };
        pos = (pos + step).min(len);
        cuts.push(pos);
    }
    cuts
}

/// Feeds `bytes` in the chunks given by `cuts` (end offsets).
pub fn chunks<'a>(bytes: &'a [u8], cuts: &[usize]) -> Vec<&'a [u8]> {
    let mut prev = 0;
    cuts.iter()
        .map(|&c| {
            let s = &bytes[prev..c];
            prev = c;
            s
        })
        .collect()
}

/// Random time-sorted events inside `g`, with runs of same (t, y, p) and increasing x (to exercise vectors).
/// `max_step` bounds the time increment between groups.
pub fn events(r: &mut Rng, n: usize, g: Geometry, t_start: i64, max_step: u64) -> EventBatch {
    let mut b = EventBatch::with_capacity(g, n);
    let mut t = t_start;
    while b.len() < n {
        t += match r.below(10) {
            0..=3 => 0,
            4..=7 => r.below(64) as i64,
            8 => r.below(max_step.max(1)) as i64,
            _ => r.below(5000) as i64,
        };
        let y = r.below(g.height as u64) as u16;
        let p = r.below(2) as u8;
        if r.chance(1, 3) {
            // a run with increasing x
            let mut x = r.below(g.width as u64) as u16;
            let len = 1 + r.below(40);
            for _ in 0..len {
                if b.len() >= n || x >= g.width {
                    break;
                }
                b.push(x, y, p, t);
                x += 1 + r.below(3) as u16;
            }
        } else {
            b.push(r.below(g.width as u64) as u16, y, p, t);
        }
    }
    b
}

pub fn le32(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}
pub fn le64(words: &[u64]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}
pub fn le16(words: &[u16]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

// ---- the evidence model against ground truth ----

use unievent_core::count::{Count, Unit};
use unievent_core::ids::{BootId, ClockEpochId, StreamId};
use unievent_evidence::{AcquisitionId, BranchId, Cause, LossLedger, LossRecord, PollerId, Scoped, Spans, Stage};

/// A place `(scope, start, end)`, half open, per domain: source sequence, ticks, poll interval.
pub type Place = [Option<(u64, u64, u64)>; 3];

/// Lost events and honest witnesses of them.
#[derive(Clone, Debug)]
pub struct Witnessed {
    /// Each lost event's coordinate per domain, in each of its two scopes (two pollers' clocks, two epochs, two
    /// streams: equal numbers in two scopes are not one place).
    pub events: Vec<[[u64; 2]; 3]>,
    /// Each witness: its place, the events it saw, its count `(lo, hi)` holding their number, its branch (0: trunk).
    pub witnesses: Vec<(Place, Vec<usize>, (u64, Option<u64>), u32)>,
    /// An input's place.
    pub lineage: Place,
}

/// Ground truth first: up to 9 lost events at random coordinates in both scopes of each domain, then up to 6
/// witnesses, each seeing a random subset (possibly none) and carrying, two times in three, each domain in a random
/// scope, over a window that holds its events there; each reports their number exactly, between bounds (some up to
/// 2^63) or as a lower bound. An event no witness saw gets a witness of its own, so every lost event is attested. The
/// input's place carries each domain one time in two.
pub fn witnessed(r: &mut Rng) -> Witnessed {
    let events: Vec<[[u64; 2]; 3]> = (0..r.below(10)).map(|_| [0; 3].map(|_| [r.below(40), r.below(40)])).collect();
    let witness = |r: &mut Rng, seen: Vec<usize>| {
        let mut place: Place = [None; 3];
        for (d, p) in place.iter_mut().enumerate() {
            let scope = r.below(2);
            if r.chance(2, 3) {
                let lo = seen.iter().map(|&e| events[e][d][scope as usize]).min().unwrap_or_else(|| r.below(40));
                let hi = seen.iter().map(|&e| events[e][d][scope as usize] + 1).max().unwrap_or(lo + 1);
                *p = Some((scope, lo.saturating_sub(r.below(3)), hi + r.below(3)));
            }
        }
        let k = seen.len() as u64;
        let count = match r.below(3) {
            0 => (k, Some(k)),
            // one time in four a high bound of 2^63, so sums of high bounds pass u64
            1 => (k - r.below(k + 1), Some(if r.chance(1, 4) { 1 << 63 } else { k + r.below(3) })),
            _ => (k - r.below(k + 1), None),
        };
        (place, seen, count, r.below(3) as u32)
    };
    let mut witnesses = Vec::new();
    for _ in 0..r.below(7) {
        let seen = (0..events.len()).filter(|_| r.chance(1, 3)).collect();
        witnesses.push(witness(r, seen));
    }
    for e in 0..events.len() {
        if !witnesses.iter().any(|w| w.1.contains(&e)) {
            witnesses.push(witness(r, vec![e]));
        }
    }
    let mut lineage: Place = [None; 3];
    for p in lineage.iter_mut() {
        if r.chance(1, 2) {
            let a = r.below(40);
            *p = Some((r.below(2), a, a + 1 + r.below(20)));
        }
    }
    Witnessed { events, witnesses, lineage }
}

/// Whether `event` lies in `place`: its coordinate in the scope of every domain the place carries is in the window.
pub fn holds(place: &Place, event: &[[u64; 2]; 3]) -> bool {
    place.iter().zip(event).all(|(p, v)| p.map_or(true, |(s, a, b)| a <= v[s as usize] && v[s as usize] < b))
}

/// `p` as spans: sequence of stream `scope` (boot 0), ticks of clock epoch `scope`, poll interval of poller `scope`.
pub fn spans(p: &Place) -> Spans {
    Spans {
        seq: p[0].map(|(k, a, b)| Scoped { scope: (StreamId(k as u32), BootId(0)), start: a, end: b }),
        ticks: p[1].map(|(k, a, b)| Scoped { scope: ClockEpochId(k), start: a, end: b }),
        poll: p[2].map(|(k, a, b)| Scoped { scope: PollerId(k as u32), start: a, end: b }),
    }
}

/// The ledger of `w`: a trunk with the witnesses of branch 0, then views of branches 1 and 2 taken from it with
/// theirs, combined. A witness's `words` is its index. One with spans is a sequence gap; one without is its branch's
/// per-cause aggregate, so each takes a cause no other spanless witness of its branch has (repeated records of one
/// cause in one branch are distinct events by contract).
pub fn ledger(w: &Witnessed) -> LossLedger {
    use Cause::*;
    const ASIDE: [Cause; 16] = [
        BeforeTimeBase, ReservedWord, OutOfGeometry, InvalidVectorBase, UnsupportedEventClass, TruncatedStream, ReceiverDiscard, MissingFrameMarker,
        MarkerMidFrame, MarkerUnresolved, BufferError, FrameGap, SensorTimeHole, QueueOverflow, CorruptPacket, IntentionalFilter,
    ];
    let fill = |l: &mut LossLedger, branch: u32| {
        let mut aside = ASIDE.iter();
        for (k, (p, _, (lo, hi), _)) in w.witnesses.iter().enumerate().filter(|x| x.1 .3 == branch) {
            let s = spans(p);
            let cause = if s.is_empty() { *aside.next().expect("one cause per spanless witness") } else { SequenceGap };
            let events = hi.and_then(|h| Count::between(Unit::Events, *lo, h)).unwrap_or(Count::at_least(Unit::Events, *lo));
            l.witness(LossRecord { stage: Stage::Capture, cause, frames: 0, packets: 0, words: k as u64, bytes: 0, events, first_offset: None }, s);
        }
    };
    let mut trunk = LossLedger::for_acquisition(AcquisitionId::durable(1).unwrap());
    fill(&mut trunk, 0);
    let (mut a, mut b) = (trunk.branch(BranchId(1)), trunk.branch(BranchId(2)));
    fill(&mut a, 1);
    fill(&mut b, 2);
    LossLedger::union(&[&a, &b]).expect("views of one trunk agree")
}

// ---- holes in sensor time next to sequence gaps, through capture ----

/// A sensor stream in frames of 4 words, one frame lost with the sequence advanced, and holes in sensor time.
#[derive(Clone, Debug)]
pub struct Holed {
    pub words: Vec<u64>,
    /// The frame lost with the sequence advanced (its sequence number).
    pub lost: u64,
    /// Every hole the delivered frames show, `(sequence number of the frame it is seen in, start, end)` in sensor
    /// microseconds: those inside a delivered frame, after a TIME_HIGH of it, and the one where the frame after the
    /// lost one resumes past the time before the loss.
    pub holes: Vec<(u64, u64, u64)>,
}

/// 16 to 23 frames, each `[TIME_HIGH, CD, CD or TIME_HIGH, CD]`; frame 1 to 4 is lost. A frame steps one 64 us unit
/// past the last, or repeats it, and its third word jumps two or more units ahead one time in four (one time in two
/// in the two frames after the lost one): a hole inside it. The frame after the lost one resumes at the unit before
/// the loss, the next one, or past the lost frame's time.
pub fn holed(r: &mut Rng) -> Holed {
    use crate::words::{cd, th};
    let n = 16 + r.below(8);
    let lost = 1 + r.below(4);
    let (mut words, mut holes, mut last, mut before) = (Vec::new(), Vec::new(), 0u64, 0u64);
    for k in 0..n {
        let first = match k {
            0 => 0,
            _ if k == lost + 1 => [before, before + 64, last + 64 * (1 + r.below(3))][r.below(3) as usize],
            _ => last + 64 * r.below(2),
        };
        if k == lost + 1 && first > before + 64 {
            holes.push((k, before + 64, first));
        }
        let jump = r.chance(1, if k == lost + 1 || k == lost + 2 { 2 } else { 4 });
        let third = if jump { first + 64 * (2 + r.below(4)) } else { first };
        if jump && k != lost {
            holes.push((k, first + 64, third));
        }
        let x = if jump { th(third) } else { cd(64, 3, 1, first + 3, 1) };
        words.extend([th(first), cd(0, 1, 1, first + 1, 1), x, cd(32, 2, 0, third + 2, 1)]);
        if k + 1 == lost {
            before = third;
        }
        last = third;
    }
    Holed { words, lost, holes }
}
