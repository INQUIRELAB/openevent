//! File replay as a capture source: a recorded EVT 2.1 payload cut into frames of seeded random length, each
//! closed by the V4L2 end-of-frame marker word, with sequence numbers and timestamps one frame period apart.
//!
//! It can also simulate the receiver's faults with known ground truth, so the accounting is tested exactly:
//! a frame lost with the sequence advanced (`SequenceGap`), a frame lost silently (`FrameGap`), an error-flagged
//! frame, and a frame with no end marker.

use crate::{Frame, FrameMeta, FrameSource, SourceGuarantees};
use std::cell::RefCell;
use std::io;
use unievent_evidence::{AcquisitionId, ReservedAcquisition};

/// The marker word rp1-cfe buffers end with under `PSEE_VAR_V4L2_BSIZE=1` (OpenEB's test:
/// `(w & 0xE00000FF00000000) == 0xE000001900000000`).
pub const EOF_MARKER: u64 = 0xE000_0019_0000_0000;

/// The frame period [`ReplaySource::new`] stamps, in microseconds.
pub const PERIOD_US: i64 = 4000;

#[derive(Clone, Copy, Debug, Default)]
pub struct ReplayFaults {
    /// Frame index (0-based, counting frames the receiver started) never delivered; the sequence number advances.
    pub lose_counted: Option<u64>,
    /// Frame index never delivered, with no sequence advance (only the timestamp shows it).
    pub lose_silent: Option<u64>,
    /// Frame index delivered with `error = true`.
    pub error_at: Option<u64>,
    /// Frame index delivered without its end marker.
    pub no_marker_at: Option<u64>,
}

pub struct ReplaySource<'a> {
    payload: &'a [u8],
    /// Bytes past the last whole word: delivered at the end of the last frame, in place of its marker.
    tail: &'a [u8],
    pos: usize,
    frame: Vec<u8>,
    started: u64,
    seq: u32,
    ts: i64,
    rng: u64,
    pub max_words: usize,
    /// Smallest frame in words (default 1).
    pub min_words: usize,
    pub period_us: i64,
    pub faults: ReplayFaults,
    pub end_proven: bool,
    /// Words (and their bytes) of frames lost by a simulated fault, for tests.
    pub lost_bytes: u64,
    /// The recording's durable identity ([`ReplaySource::with_acquisition`]); without one the capture mints an
    /// acquisition, distinct but not stable.
    acquisition: Option<AcquisitionId>,
    /// Faults frozen by the guarantees given: `(last, faults)` holds for frame indices up to `last` not covered by an
    /// earlier entry, whatever `faults` says meanwhile.
    vouched: RefCell<Vec<(u64, ReplayFaults)>>,
}

impl<'a> ReplaySource<'a> {
    /// `payload` is cut at whole words; a ragged tail (`payload.len() % 8` bytes) ends the last frame in place of
    /// its marker, as a truncated recording would, so it reaches the ledger (`MissingFrameMarker`, its bytes).
    pub fn new(payload: &'a [u8], seed: u64, max_words: usize) -> Self {
        let whole = payload.len() & !7;
        Self {
            payload: &payload[..whole],
            tail: &payload[whole..],
            pos: 0,
            frame: Vec::with_capacity((max_words + 1) * 8),
            started: 0,
            seq: 0,
            ts: 1_000_000,
            rng: seed | 1,
            max_words: max_words.max(1),
            min_words: 1,
            period_us: PERIOD_US,
            faults: ReplayFaults::default(),
            end_proven: false,
            lost_bytes: 0,
            acquisition: None,
            vouched: RefCell::new(Vec::new()),
        }
    }

    /// The recording's durable identity, given by the caller (see [`AcquisitionId`]); a minted id is refused
    /// ([`ReservedAcquisition`] names the range).
    pub fn with_acquisition(mut self, acq: AcquisitionId) -> Result<Self, ReservedAcquisition> {
        self.acquisition = Some(acq.checked_durable()?);
        Ok(self)
    }

    /// The faults that hold for frame `idx`: frozen by a pending guarantee, else the current ones.
    fn faults_at(&self, idx: u64) -> ReplayFaults {
        self.vouched.borrow().iter().find(|v| idx <= v.0).map_or(self.faults, |v| v.1)
    }

    /// Next frame's payload range (whole words), advancing the cursor. A recording shorter than one word is one
    /// frame holding only its tail.
    fn cut(&mut self) -> Option<(usize, usize)> {
        let tail_only = self.started == 0 && self.payload.is_empty() && !self.tail.is_empty();
        if self.pos >= self.payload.len() && !tail_only {
            return None;
        }
        Some(next_cut(&mut self.rng, &mut self.pos, self.payload.len(), self.min_words, self.max_words))
    }
}

fn next_cut(rng: &mut u64, pos: &mut usize, whole: usize, min_words: usize, max_words: usize) -> (usize, usize) {
    *rng ^= *rng << 13;
    *rng ^= *rng >> 7;
    *rng ^= *rng << 17;
    let lo = min_words.clamp(1, max_words);
    let words = lo + (*rng % (max_words - lo + 1) as u64) as usize;
    let a = *pos;
    *pos = (a + words * 8).min(whole);
    (a, *pos)
}

/// The frames a fault-free [`ReplaySource::new`]`(payload, seed, max_words)` cuts from a payload of `len` bytes, known
/// from the length alone: each frame's whole-word payload range, whether the ragged tail (`len % 8` bytes) ends it in
/// place of the [`EOF_MARKER`], and its meta. A caller can read the frames from a file one by one, never holding the
/// payload whole.
pub fn frame_cuts(len: usize, seed: u64, max_words: usize) -> impl Iterator<Item = (usize, usize, bool, FrameMeta)> {
    let (whole, tail) = (len & !7, len % 8);
    let (mut rng, mut pos, max_words, mut n) = (seed | 1, 0usize, max_words.max(1), 0u32);
    std::iter::from_fn(move || {
        if pos >= whole && !(n == 0 && whole == 0 && tail > 0) {
            return None;
        }
        let (a, b) = next_cut(&mut rng, &mut pos, whole, 1, max_words);
        let ends = b == whole && tail > 0;
        let bytes = (b - a + if ends { tail } else { 8 }) as u32;
        let meta = FrameMeta { sequence: n, timestamp_us: 1_000_000 + PERIOD_US * (n as i64 + 1), error: false, bytesused: bytes };
        n += 1;
        Some((a, b, ends, meta))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_cuts_are_the_sources_frames() {
        for len in [0usize, 5, 8, 13, 4096, 70_001, 1 << 20] {
            for (seed, max_words) in [(7u64, 4096usize), (7, 8), (3, 1), (11, 64)] {
                let payload: Vec<u8> = (0..len).map(|i| (i * 31 % 251) as u8).collect();
                let marker = EOF_MARKER.to_le_bytes();
                let mut rs = ReplaySource::new(&payload, seed, max_words);
                let mut cuts = frame_cuts(len, seed, max_words);
                while let Some(f) = rs.next_frame().unwrap() {
                    let (a, b, ends, meta) = cuts.next().expect("frame_cuts gave a frame too few");
                    let mut data = payload[a..b].to_vec();
                    data.extend_from_slice(if ends { &payload[len & !7..] } else { &marker[..] });
                    assert_eq!((f.data, f.meta), (&data[..], meta), "FRAME_CUTS_MUST_MATCH_THE_SOURCE: len {len} seed {seed}");
                }
                assert!(cuts.next().is_none(), "frame_cuts gave a frame too many");
            }
        }
    }
}

impl FrameSource for ReplaySource<'_> {
    fn next_frame(&mut self) -> io::Result<Option<Frame<'_>>> {
        loop {
            let Some((a, b)) = self.cut() else { return Ok(None) };
            let idx = self.started;
            self.started += 1;
            self.ts += self.period_us;
            let faults = self.faults_at(idx);
            self.vouched.borrow_mut().retain(|v| idx < v.0);
            if faults.lose_counted == Some(idx) {
                self.seq = self.seq.wrapping_add(1);
                self.lost_bytes += (b - a) as u64;
                continue;
            }
            if faults.lose_silent == Some(idx) {
                self.lost_bytes += (b - a) as u64;
                continue;
            }
            self.frame.clear();
            self.frame.extend_from_slice(&self.payload[a..b]);
            if b == self.payload.len() && !self.tail.is_empty() {
                self.frame.extend_from_slice(self.tail);
            } else if faults.no_marker_at != Some(idx) {
                self.frame.extend_from_slice(&EOF_MARKER.to_le_bytes());
            }
            let meta = FrameMeta { sequence: self.seq, timestamp_us: self.ts, error: faults.error_at == Some(idx), bytesused: self.frame.len() as u32 };
            self.seq = self.seq.wrapping_add(1);
            return Ok(Some(Frame { data: &self.frame, meta }));
        }
    }

    /// From the cursor, under the faults that hold for each frame (frozen by a pending guarantee, else the current
    /// ones): the boundary between the next two frames delivered is continuous unless a fault loses a frame between
    /// them; the faults then freeze until both are delivered, so neither a later change nor a later query breaks a
    /// guarantee given. Frames end at their marker, so no zero word is declared unwritten.
    fn guarantees(&self) -> SourceGuarantees {
        let lost = |i| {
            let f = self.faults_at(i);
            f.lose_counted == Some(i) || f.lose_silent == Some(i)
        };
        let first = (self.started..).find(|&i| !lost(i)).unwrap_or(self.started);
        let continuous = !lost(first + 1);
        let mut v = self.vouched.borrow_mut();
        if continuous && v.last().map_or(true, |l| l.0 < first + 1) {
            v.push((first + 1, self.faults));
        }
        SourceGuarantees { startup_continuous: continuous, unwritten_zero: false }
    }

    /// The recording's durable identity, when the caller gave one.
    fn acquisition(&self) -> Option<AcquisitionId> {
        self.acquisition
    }

    fn end_unwitnessed(&self) -> Option<u64> {
        (!self.end_proven && self.pos >= self.payload.len()).then_some((self.payload.len() + self.tail.len()) as u64)
    }
}
