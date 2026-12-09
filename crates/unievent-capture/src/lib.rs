//! Live capture with loss accounting.
//!
//! A [`FrameSource`] hands out capture buffers as [`Frame`] leases: the bytes stay valid until the next call, when
//! the buffer goes back to the driver. [`Capture`] decodes each frame with the EVT 2.1 decoder into any
//! [`Sink`] and keeps the books: every frame the receiver started is either delivered or recorded in the
//! [`LossLedger`] with its stage and cause.
//!
//! Loss sources wired to the ledger:
//! - V4L2 sequence gaps, including frames lost before the first dequeue (the first sequence after STREAMON is 0)
//!   -> `Transport / SequenceGap` (frames)
//! - driver timestamp gaps of two or more frame periods confirmed by a hole in sensor time -> `Capture / FrameGap`
//!   (rp1-cfe does not advance the sequence for frames it drops when no buffer is queued)
//! - buffers flagged `V4L2_BUF_FLAG_ERROR` -> `Capture / BufferError` (loss unknown, at least 0). Such a frame is
//!   withheld whole, never decoded into the sink or handed to the recording: a reused buffer the driver could not
//!   write whole can hold an earlier use's words after a new prefix, read under the new time base
//! - buffers whose `bytesused` disagrees with the bytes delivered -> `Capture / InvalidLength`
//! - buffers without the EVT 2.1 end-of-frame marker -> `Capture / MissingFrameMarker`
//! - decoder losses and anomalies (words without a time reference, reserved words, out-of-geometry words, a frame
//!   cut at a marker inside it, TIME_HIGH discrepancies) -> `Decode / ...` via [`LossLedger::add_decoder`]
//! - holes in sensor time (TIME_HIGH stepping past its 64 us unit) -> anomalies `sensor_time_jumps` and
//!   `sensor_time_jump_us`, the sensor-clock check on `FrameGap`; a hole no `FrameGap` witness carries and no injected
//!   drop explains (one inside a frame, after its first TIME_HIGH, or one where the decoder resumes after a sequence
//!   gap) -> `Capture / SensorTimeHole` in its own sensor time, never blamed on the receiver; a hole found where the
//!   decoder regains its time reference after a marker cut (proven or unresolved), however many frames later -> anomaly
//!   `marker_cut_overlaps_hole`: both records may witness the same missing data, and their correlation is unresolved
//!   (neither count is added to the other). A first TIME_HIGH that proves continuity closes that window.
//! - a frame cut at a marker inside it -> `Decode / MarkerMidFrame` or `MarkerUnresolved`, placed in the sensor time
//!   its missing data may lie in: from the cut frame's last TIME_HIGH to the unit of the first TIME_HIGH after it
//! - a frame boundary the receiver does not vouch for (below) with no sequence gap counting it, or a sequence reset
//!   (the source restarted its numbering, a new boot) -> `Capture / CoverageGap` (boundaries; events unknown): frames
//!   may be missing there with no witness
//! - an explicitly declared initial boundary ([`CaptureAccounting::declare_startup_gap`]) ->
//!   `Capture / DeclaredStartupGap`, bounded only to the increasing host interval between the first two observed
//!   frames. It retains its boundary count and unknown event loss; it never proves continuity or an event upper bound.
//! - rp1-cfe CSI-2 discard counters (OVERFLOW, INACTIVE, UNMATCHED, LEN_LIMIT) -> `Capture / ReceiverDiscard`
//!   (packets), or `Capture / Unknown` when a counter is unreadable, saturated, or read too far apart to exclude a
//!   counter wrap ([`csi2`], [`add_csi2`])
//! - an injected host-side drop ([`Injection::drop_frame`]) -> `Transport / QueueOverflow`, counted exactly, or as
//!   a lower bound when the dropped frame holds anything the decoder counts as uncertain (a reserved word, a marker
//!   whose rest it could not judge), placed in its source frame (sequence number)
//! - a source error or a recording write failure that ends the run ([`Capture::run`]) -> `Capture / SourceError`,
//!   `Io / WriteError`
//!
//! After a sequence gap or reset, a dropped or error-flagged frame, or a frame cut at a false marker, the decoder is told of the gap
//! ([`Evt21Decoder::gap`]): words before the next TIME_HIGH are counted, never placed at stale time. A frame boundary
//! the receiver does not vouch for may hide a silent drop ([`Evt21Decoder::possible_gap`]: words before the frame's
//! first TIME_HIGH are placed only if it repeats the last 64 us unit): a host-timestamp step of 1.5 frame periods or
//! more, or one that does not advance, the boundary after a marker that left the frame's end undecided, and the first
//! boundary unless the source guarantees it ([`SourceGuarantees::startup_continuous`], read when the first frame is
//! taken: there is no period to compare its step with yet). A step of about one period is vouched for: the boundary is then decoded like any point inside a
//! frame, and frame cuts change nothing.
//!
//! The frame-level witnesses carry their spans (I3): a sequence gap its sequence numbers and its host-timestamp
//! interval, a coverage gap its host interval, a frame gap its host interval and the sensor time of its hole, a sensor
//! hole its sensor time, so the ledger joins the witnesses of one loss and marks those it cannot place. Words set aside
//! before a time base are placed in their source frame, so they add exactly to a drop in another frame. Sequence
//! numbers are counted across their u32 wrap within a boot. The first [`PLACED`] of each cause are placed; the rest
//! are counted per cause without spans. Every scope (the sequence
//! stream, [`HOST`], the decoder's clock epochs) belongs to the capture's acquisition
//! ([`CaptureAccounting::acquisition`]), so the witnesses of two captures never relate. Sensor time is counted in the
//! clock epoch the decoder was in: a hole in the epoch its window lies in ([`Holes::iter_epochs`]), a cut in the epoch
//! of its frame, so windows of two epochs never relate.
//!
//! [`Holes::iter_epochs`]: unievent_evt::evt21::Holes::iter_epochs
//!
//! The bookkeeping is bounded: frame steps are classified online once the frame period is known (median of the
//! first [`PERIOD_SAMPLES`] steps); while it is unknown a step waits at most 4 x [`PERIOD_SAMPLES`] steps or frames,
//! then is classified or counted as unclassified; a sensor-time hole no pending step can claim is counted at once.
//! Up to 4 x [`PERIOD_SAMPLES`] unresolved injected-drop matches are retained, oldest first, even while the decoder
//! has no time reference. Excess matches are counted as `Capture / drop_match_overflow`; their losses remain
//! counted, and any hole they could have explained remains conservative. Memory does not grow with the capture.
//!
//! [`replay::ReplaySource`] cuts a recorded EVT 2.1 payload into marker-terminated frames, so the whole path
//! (including injected and simulated receiver drops) runs and is tested without a camera.

pub mod csi2;
pub mod replay;

use std::collections::VecDeque;
use unievent_contract::Preservation;

/// What the bytes [`Capture::step`] hands its recorder keep (I8), at `Boundary::SensorWords`: every sensor byte of
/// each frame, partial tails and data after a false end-of-frame marker included; only the marker and the stale bytes
/// after a real one are left out.
pub const RECORDER_PRESERVATION: Preservation = Preservation::ByteExact;
use std::io::{self, Write};
use std::time::Duration;
use unievent_core::count::{Certainty, Count, Unit};
use unievent_core::{ClockEpoch, CountSink, Sink, Timestamp};
use unievent_stream::{EventBatch, SoaSink};
use unievent_core::ids::{BootId, ClockEpochId, StreamId};
use unievent_evidence::{AcquisitionId, Cause, Declaration, DecodeCounters, LossLedger, LossRecord, PollerId, Scoped, Spans, Stage, Witness};
use unievent_evt::{Decoder, Evt21Decoder, FrameEnd};

pub use unievent_core::Geometry;

/// GenX320 pixel array; the live decoder drops and counts CD words outside it.
pub const GENX320: Geometry = Geometry { width: 320, height: 320 };

/// What the driver says about one buffer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FrameMeta {
    pub sequence: u32,
    /// Driver timestamp (CLOCK_MONOTONIC, microseconds).
    pub timestamp_us: i64,
    pub error: bool,
    pub bytesused: u32,
}

/// One capture buffer, borrowed until the next [`FrameSource::next_frame`] call.
pub struct Frame<'a> {
    pub data: &'a [u8],
    pub meta: FrameMeta,
}

pub trait FrameSource {
    /// The next filled buffer; `None` at the end of a finite source (replay). The previous frame's buffer is
    /// returned to its owner first.
    fn next_frame(&mut self) -> io::Result<Option<Frame<'_>>>;

    /// What the source guarantees about the frames from its cursor on; by default nothing, and the accounting assumes
    /// the worst.
    fn guarantees(&self) -> SourceGuarantees {
        SourceGuarantees::default()
    }

    /// The acquisition the frames belong to, when the source has a durable identity that names it alone (a replay: the
    /// recording's id, given by the caller); by default none, and the capture mints one ([`AcquisitionId::mint`]).
    fn acquisition(&self) -> Option<AcquisitionId> {
        None
    }

    fn end_unwitnessed(&self) -> Option<u64> {
        None
    }
}

/// A frame source's declared guarantees ([`FrameSource::guarantees`]), read when the [`Capture`] takes its first
/// frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SourceGuarantees {
    /// No frame can be lost between the next two frames delivered, so that boundary needs no host-step check.
    pub startup_continuous: bool,
    /// Buffer bytes no frame wrote read as zero, and the sensor never sends the all-zero word
    /// ([`Evt21Decoder::with_unwritten_zero`]).
    pub unwritten_zero: bool,
}

/// Fault injection, for proving that losses reach the ledger.
#[derive(Clone, Copy, Debug, Default)]
pub struct Injection {
    /// Drop this frame (0-based count of frames received) on the host before decoding, as a full bounded queue
    /// would. Its words, bytes and events are counted under `Transport / QueueOverflow`: exactly, or as a lower bound
    /// when the frame holds what the decoder counts as uncertain.
    pub drop_frame: Option<u64>,
    /// After this frame, keep its buffer and sleep for `stall` before asking for the next one. Longer than
    /// (buffers - 1) x window, this starves the receiver, so frames are lost in hardware: a real drop.
    pub stall_at: Option<u64>,
    pub stall: Duration,
}

/// What a record does to one part of the decoder's or the capture's state (I7).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OnRecord {
    /// Carried over unchanged.
    Keep,
    /// Back to its initial value.
    Clear,
}

/// The state contract of one part of the decoder's or the capture's state (I7). The records: a gap (frames lost,
/// counted by the sequence or witnessed by a host step), a reset (the source restarts: a new boot, a new capture) and
/// a configuration change (a sensor transaction while the stream runs).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StateContract {
    pub state: &'static str,
    pub init: &'static str,
    pub on_gap: OnRecord,
    pub on_reset: OnRecord,
    pub on_config: OnRecord,
    pub note: &'static str,
}

pub const STATE_CONTRACT: [StateContract; 2] = [
    StateContract {
        state: "decoder.time_base",
        init: "none: words before the first TIME_HIGH are counted, never placed",
        on_gap: OnRecord::Clear,
        on_reset: OnRecord::Clear,
        on_config: OnRecord::Keep,
        note: "the last TIME_HIGH with its counted wraps; a gap or a doubted frame boundary clears it (Evt21Decoder::gap, \
               possible_gap) so no word is placed at stale time, a restart replaces the decoder, and a configuration \
               change leaves the words unbroken",
    },
    StateContract {
        state: "capture.period",
        init: "unknown until PERIOD_SAMPLES host steps",
        on_gap: OnRecord::Keep,
        on_reset: OnRecord::Clear,
        on_config: OnRecord::Keep,
        note: "the median host frame period, fixed once learned; a gap is classified against it, and a restart starts \
               a new acquisition that learns its own",
    },
];

/// Timestamp steps used for the median frame period; the period is fixed once this many are seen.
pub const PERIOD_SAMPLES: usize = 1024;
/// Most steps held, and most frames a step waits, while the period is unknown; past either, the period is fixed from
/// what was seen, or the steps are counted as unclassified (the holes they could claim then count as sensor holes).
const MAX_PENDING: usize = 4 * PERIOD_SAMPLES;
/// Frame-level witnesses placed with their spans, per cause; the rest are counted without.
pub const PLACED: usize = 16;
/// The capture's host clock: V4L2 dequeue timestamps (microseconds), in the capture's acquisition.
pub const HOST: PollerId = PollerId(0);
/// The sensor-time scope of accounting driven by hand: microseconds with counted wraps, in the capture's acquisition.
/// A [`Capture`] counts sensor time in the decoder's own clock epochs instead ([`CaptureAccounting::in_epoch`]).
pub const SENSOR: ClockEpochId = ClockEpochId(0);

fn interval<S>(scope: S, start: i64, end: i64) -> Option<Scoped<S>> {
    (0 <= start && start < end).then(|| Scoped { scope, start: start as u64, end: end as u64 })
}

/// One host timestamp step: index of the frame after it, timestamp before it and step (us), sequence step.
#[derive(Clone, Copy, Debug)]
struct Step {
    i: u64,
    t0: i64,
    dt: i64,
    d: u32,
}

/// A hole in sensor time: frame index, skipped microseconds, the sensor time it lies in, and for a hole where the
/// decoder regained its time reference, the first frame whose boundary it may witness (frames from there to its own
/// left the decoder without a time reference). A hole without one lies inside a frame: no step or drop claims it.
type Hole = (u64, u64, Option<Scoped<ClockEpochId>>, Option<u64>);

/// Per-frame bookkeeping, in bounded memory. Frame-gap classification runs online once the frame period is known
/// (see [`CaptureAccounting::timing`]).
#[derive(Clone, Debug)]
pub struct CaptureAccounting {
    prev: Option<FrameMeta>,
    /// Steps not yet classified (waiting for the period, or for the holes of the frame after them).
    pending: VecDeque<Step>,
    /// Holes in sensor time not yet matched to a step or counted.
    holes: VecDeque<Hole>,
    /// Positive timestamp steps with sequence + 1, up to [`PERIOD_SAMPLES`], for the median period.
    samples: Vec<i64>,
    period: Option<i64>,
    /// Unresolved injected drops: (frame index, sensor time the dropped frame covered in us), oldest first, at most
    /// [`MAX_PENDING`]; a drop set against a hole leaves the list.
    drops: Vec<(u64, u64)>,
    /// Injected-drop matches past the bound: losses still count, but their holes cannot be reduced by these matches.
    drop_match_overflow: u64,
    /// The host step into the last frame leaves its continuity unproven.
    doubt: bool,
    /// A frame was cut at a marker, proven or unresolved, and the decoder has not seen a TIME_HIGH since.
    cut_open: bool,
    /// The first [`PLACED`] frame-level witnesses of each cause, with their spans.
    placed: Vec<Witness>,
    /// Marker cuts to be placed whose missing data's end in sensor time is not known yet: cause, undecided bytes, the
    /// cut frame's last TIME_HIGH (us), and the clock epoch it counts in.
    cuts: Vec<(Cause, u64, u64, ClockEpochId)>,
    /// The clock epoch the next hole, cut or regained TIME_HIGH counts sensor time in ([`CaptureAccounting::in_epoch`]).
    epoch: ClockEpochId,
    /// The latest epoch counted in, and the first epoch of the sensor clock it continues: the epoch a decoder
    /// replacement opens (`restart`, [`Capture::replace_decoder`]) continues the replaced decoder's clock, any other
    /// epoch starts a clock of its own.
    seen: ClockEpochId,
    clock: ClockEpochId,
    restart: Option<ClockEpochId>,
    /// The last frame's sequence number, counted across wraps within its boot ([`CaptureAccounting::seq_scope`]).
    seq: u64,
    /// The last injected drop's place: its source frame.
    drop_spans: Spans,
    /// Words set aside before a time base, and their events, past the [`PLACED`] placed in their frames, and those a
    /// replaced decoder held that the accounting had not taken.
    before_base: (u64, u64),
    /// Words set aside before a time base, and their events, taken from the current decoder frame by frame: its own
    /// counters past them are not yet in the accounting.
    taken: (u64, u64),
    /// The counters of every decoder replaced so far ([`Capture::replace_decoder`]), set-aside words excepted.
    retired: DecodeCounters,
    /// The first of the frames since the last one that left the decoder with a time reference.
    bare_from: Option<u64>,
    /// The acquisition every scope of this capture belongs to: the source's ([`FrameSource::acquisition`]), else minted
    /// fresh.
    pub acquisition: AcquisitionId,
    /// The source guarantees the first boundary ([`SourceGuarantees::startup_continuous`]).
    pub startup_continuous: bool,
    /// Explicitly declare an unproven initial boundary, limited to the observed increasing interval between the
    /// first two frame timestamps. Event loss remains unknown. Generic captures leave this disabled.
    pub declare_startup_gap: bool,
    /// Initial boundaries declared with their observed host interval, included in `coverage_gaps`.
    pub declared_startup_gaps: u64,
    /// Boundaries the receiver does not vouch for with no sequence gap counting them.
    pub coverage_gaps: u64,
    /// An injected drop held a marker whose rest the decoder could not judge: its events are a lower bound.
    pub injected_uncertain: bool,
    /// Running classification results.
    t: FrameTiming,
    /// Sequence number the first frame must carry (0 after STREAMON); `None` skips the check.
    pub expect_first_sequence: Option<u32>,
    pub first_sequence: Option<u32>,
    pub frames: u64,
    /// Frames whose backend supplied a measured stopping-suffix extent after accounting them.
    stopping_frames: u64,
    /// Sum of measured stopping-rule extents past published bytes; absent after any missing proof or overflow.
    stopping_capacity: Option<u64>,
    /// Withheld bytes proven to contain no events by the backend; absent after arithmetic overflow.
    pub verified_empty_bytes: Option<u64>,
    /// Withheld bytes whose events remain unproven; absent after arithmetic overflow.
    pub unproven_withheld_bytes: Option<u64>,
    pub host_cleared: bool,
    pub bytes_used: u64,
    pub bytes_valid: u64,
    pub sequence_gap_frames: u64,
    pub sequence_resets: u64,
    pub error_frames: u64,
    pub error_bytes: u64,
    /// Frames whose `bytesused` differs from the bytes delivered, and the bytes claimed beyond them.
    pub length_mismatch_frames: u64,
    pub length_excess_bytes: u64,
    pub no_marker_frames: u64,
    pub no_marker_tail_bytes: u64,
    pub injected_frames: u64,
    pub injected_bytes: u64,
    pub injected_events: u64,
    /// Sensor-time holes found at the first TIME_HIGH after a marker cut: the hole and the cut may witness the same
    /// missing data.
    pub cut_holes: u64,
    pub valid_min: Option<usize>,
    pub valid_max: usize,
    /// The source failed and ended the run (the error text).
    pub source_error: Option<String>,
    pub source_end_unwitnessed: Option<u64>,
    /// Writing the recording failed: the error, frames and bytes that did not reach the file.
    pub write_error: Option<String>,
    pub write_error_frames: u64,
    pub write_error_bytes: u64,
}

impl Default for CaptureAccounting {
    fn default() -> Self {
        Self {
            prev: None,
            pending: VecDeque::new(),
            holes: VecDeque::new(),
            samples: Vec::new(),
            period: None,
            drops: Vec::new(),
            drop_match_overflow: 0,
            doubt: false,
            cut_open: false,
            placed: Vec::new(),
            cuts: Vec::new(),
            epoch: SENSOR,
            seen: SENSOR,
            clock: SENSOR,
            restart: None,
            seq: 0,
            drop_spans: Spans::default(),
            before_base: (0, 0),
            taken: (0, 0),
            retired: DecodeCounters::default(),
            bare_from: None,
            acquisition: AcquisitionId::mint(),
            startup_continuous: false,
            declare_startup_gap: false,
            declared_startup_gaps: 0,
            coverage_gaps: 0,
            injected_uncertain: false,
            t: FrameTiming::default(),
            expect_first_sequence: Some(0),
            first_sequence: None,
            frames: 0,
            stopping_frames: 0,
            stopping_capacity: Some(0),
            verified_empty_bytes: Some(0),
            unproven_withheld_bytes: Some(0),
            host_cleared: false,
            bytes_used: 0,
            bytes_valid: 0,
            sequence_gap_frames: 0,
            sequence_resets: 0,
            error_frames: 0,
            error_bytes: 0,
            length_mismatch_frames: 0,
            length_excess_bytes: 0,
            no_marker_frames: 0,
            no_marker_tail_bytes: 0,
            injected_frames: 0,
            injected_bytes: 0,
            injected_events: 0,
            cut_holes: 0,
            valid_min: None,
            valid_max: 0,
            source_error: None,
            source_end_unwitnessed: None,
            write_error: None,
            write_error_frames: 0,
            write_error_bytes: 0,
        }
    }
}

/// Results of [`CaptureAccounting::timing`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FrameTiming {
    /// Median timestamp step between consecutive frames (microseconds), if at least 8 steps exist.
    pub period_us: Option<i64>,
    /// Frames lost per the sensor clock beyond the sequence gaps: host-timestamp gaps confirmed by a hole in sensor
    /// time (the smaller of the two counts).
    pub frame_gap_frames: u64,
    pub non_increasing_steps: u64,
    /// First 16 confirmed host gaps: (index of the frame after the gap, timestamp step in us, sequence step,
    /// frames missing beyond the sequence gap).
    pub gaps: Vec<(u64, i64, u32, u64)>,
    /// Host-timestamp gaps (or parts of them) with no hole in sensor time: a late frame-start timestamp, not lost
    /// data. Count and the first 16 (same tuple as `gaps`, last field = unconfirmed frames). Not in the ledger.
    pub jitter_steps: u64,
    pub jitter: Vec<(u64, i64, u32, u64)>,
    /// Holes in sensor time no frame-gap witness carries and no injected drop explains: inside a frame, or where the
    /// decoder resumes after a sequence gap. Not counted in frames. Count and the first 16 (frame index, skipped us).
    pub sensor_holes: u64,
    pub sensor_only: Vec<(u64, u64)>,
    /// Steps that could not be classified because no frame period could be established.
    pub unclassified_steps: u64,
}

fn median(v: &[i64]) -> i64 {
    let mut s = v.to_vec();
    s.sort_unstable();
    s[s.len() / 2]
}

impl CaptureAccounting {
    pub fn on_frame(&mut self, m: &FrameMeta, data_len: usize) {
        let idx = self.frames;
        match self.prev {
            None => {
                self.first_sequence = Some(m.sequence);
                self.seq = m.sequence as u64;
                if let Some(e) = self.expect_first_sequence {
                    let d = m.sequence.wrapping_sub(e);
                    if d >= 1 << 31 {
                        // the source restarted below the number it was to start at: a boundary with no witness
                        self.sequence_resets += 1;
                        self.coverage_gaps += 1;
                        self.place(Cause::CoverageGap, 1, Spans::default());
                    } else if d > 0 {
                        self.sequence_gap_frames += d as u64;
                        let seq = interval(self.seq_scope(), e as i64, m.sequence as i64);
                        self.place(Cause::SequenceGap, d as u64, Spans { seq, ..Spans::default() });
                    }
                }
            }
            Some(p) => {
                let d = m.sequence.wrapping_sub(p.sequence);
                let counted = d >= 2 && d < 1 << 31;
                let before = self.seq;
                let reset = d == 0 || d >= 1 << 31;
                if reset {
                    self.sequence_resets += 1;
                    self.seq = m.sequence as u64;
                } else {
                    self.seq += d as u64;
                    if counted {
                        self.sequence_gap_frames += (d - 1) as u64;
                    }
                }
                let dt = m.timestamp_us.saturating_sub(p.timestamp_us);
                let long = |period: i64| 2 * dt >= 3 * period;
                // the median is at least the shortest step, so it is sorted only for a step long beside that
                self.doubt = dt <= 0
                    || (idx == 1 && !self.startup_continuous)
                    || match self.period {
                        Some(period) => long(period),
                        None => self.samples.iter().min().is_some_and(|&s| long(s)) && long(median(&self.samples)),
                    };
                let poll = interval(HOST, p.timestamp_us, m.timestamp_us);
                if counted {
                    let seq = interval(self.seq_scope(), before as i64 + 1, self.seq as i64);
                    self.place(Cause::SequenceGap, (d - 1) as u64, Spans { seq, poll, ..Spans::default() });
                } else if self.doubt || reset {
                    // a reset starts a new boot: the frames between the two numberings have no witness
                    self.coverage_gaps += 1;
                    let declared = idx == 1 && !self.startup_continuous && self.declare_startup_gap && dt > 0 && poll.is_some() && !reset;
                    let cause = if declared {
                        self.declared_startup_gaps += 1;
                        Cause::DeclaredStartupGap
                    } else {
                        Cause::CoverageGap
                    };
                    self.place(cause, 1, Spans { poll, ..Spans::default() });
                }
                if dt <= 0 {
                    self.t.non_increasing_steps += 1;
                } else {
                    if d == 1 && self.period.is_none() && self.samples.len() < PERIOD_SAMPLES {
                        self.samples.push(dt);
                        if self.samples.len() == PERIOD_SAMPLES {
                            self.period = Some(median(&self.samples));
                        }
                    }
                    self.pending.push_back(Step { i: idx, t0: p.timestamp_us, dt, d });
                }
            }
        }
        self.prev = Some(*m);
        self.frames += 1;
        self.bytes_used += data_len as u64;
        if m.error {
            self.error_frames += 1;
            self.error_bytes += data_len as u64;
        }
        if m.bytesused as usize != data_len {
            self.length_mismatch_frames += 1;
            self.length_excess_bytes += (m.bytesused as u64).saturating_sub(data_len as u64);
        }
        // Holes of frames before `idx` are all reported, so steps into frames up to idx - 2 can be classified.
        self.advance(idx);
    }

    pub fn on_decoded(&mut self, data_len: usize, end: FrameEnd) {
        if !end.marker {
            self.no_marker_frames += 1;
            self.no_marker_tail_bytes += (data_len - end.valid_len) as u64;
        }
        self.bytes_valid += end.valid_len as u64;
        self.valid_min = Some(self.valid_min.map_or(end.valid_len, |v| v.min(end.valid_len)));
        self.valid_max = self.valid_max.max(end.valid_len);
    }

    /// Whether the host step into the last frame leaves its continuity unproven: 1.5 frame periods or more, or not
    /// advancing. The period is the learned one or, until it is, the median of the steps before; the first step has
    /// none to compare with.
    pub fn doubts_last_step(&self) -> bool {
        self.doubt
    }

    /// Sequence numbers of one boot of the stream: a reset starts a new scope.
    fn seq_scope(&self) -> (StreamId, BootId) {
        (StreamId(0), BootId(self.sequence_resets))
    }

    /// The last frame's place: its source frame.
    fn frame_spans(&self) -> Spans {
        Spans { seq: interval(self.seq_scope(), self.seq as i64, self.seq as i64 + 1), ..Spans::default() }
    }

    /// The last frame's decoder set aside `words` words holding `events` CD events before a time base.
    pub fn on_before_base(&mut self, words: u64, events: u64) {
        self.taken = (self.taken.0 + words, self.taken.1 + events);
        if words > 0 && self.placed.iter().filter(|w| w.record.cause == Cause::BeforeTimeBase).count() < PLACED {
            let record = LossRecord { stage: Stage::Decode, cause: Cause::BeforeTimeBase, frames: 0, packets: 0, words, bytes: 0, events: Count::exact(Unit::Events, events), first_offset: None };
            self.placed.push(Witness { record, spans: self.frame_spans() });
        } else {
            self.before_base = (self.before_base.0 + words, self.before_base.1 + events);
        }
    }

    /// Keeps the first [`PLACED`] witnesses of `cause` with their spans; whether this one was kept.
    fn place(&mut self, cause: Cause, frames: u64, spans: Spans) -> bool {
        let keep = self.placed.iter().filter(|w| w.record.cause == cause).count() < PLACED;
        if keep {
            let stage = if cause == Cause::SequenceGap { Stage::Transport } else { Stage::Capture };
            let record = LossRecord { stage, cause, frames, packets: 0, words: 0, bytes: 0, events: Count::at_least(Unit::Events, 0), first_offset: None };
            self.placed.push(Witness { record, spans });
        }
        keep
    }

    /// Sensor time from here on (holes, cuts, the TIME_HIGH regained after a cut) counts in clock epoch `epoch`, the
    /// decoder's; [`SENSOR`] until it is called.
    pub fn in_epoch(&mut self, epoch: ClockEpochId) {
        if epoch > self.seen {
            if self.restart != Some(epoch) || epoch.0 != self.seen.0 + 1 {
                self.clock = epoch;
            }
            self.seen = epoch;
        }
        self.epoch = epoch;
    }

    /// A hole of `us` microseconds in sensor time where the decoder regained its time reference in frame `frame` (its
    /// first TIME_HIGH after a gap or a possible gap): it may witness data lost at the boundary into `frame`, or into
    /// any frame since the last one the decoder took a TIME_HIGH from ([`CaptureAccounting::on_time_reference`]).
    pub fn on_hole(&mut self, frame: u64, us: u64) {
        self.on_recovery_hole(frame, us, None);
    }

    /// As [`CaptureAccounting::on_hole`], with the sensor time `[start, end)` (microseconds) that holds the hole.
    pub fn on_recovery_hole(&mut self, frame: u64, us: u64, within: Option<(u64, u64)>) {
        let from = self.bare_from.unwrap_or(frame);
        self.holes.push_back((frame, us, within.and_then(|(a, b)| interval(self.epoch, a as i64, b as i64)), Some(from)));
    }

    /// A hole of `us` microseconds inside frame `frame`, in the sensor time `[start, end)` (microseconds) when placed:
    /// after a TIME_HIGH of the frame, so no frame boundary explains it. It stays a `Capture / SensorTimeHole` witness.
    pub fn on_hole_within(&mut self, frame: u64, us: u64, within: Option<(u64, u64)>) {
        self.holes.push_back((frame, us, within.and_then(|(a, b)| interval(self.epoch, a as i64, b as i64)), None));
    }

    /// Whether frame `frame` left the decoder with a time reference: false while it awaits a TIME_HIGH after a gap or
    /// a possible one, and for a dropped frame, which it never saw.
    pub fn on_time_reference(&mut self, frame: u64, took: bool) {
        self.bare_from = if took { None } else { self.bare_from.or(Some(frame)) };
    }

    /// The decoder regained its time reference past a hole in sensor time (after a gap or a possible gap): if a cut
    /// is open, the hole may witness its missing data.
    pub fn on_resync_hole(&mut self) {
        if self.cut_open {
            self.cut_holes += 1;
        }
    }

    /// A frame was cut at an end-of-frame marker inside it (`cause`: proven or unresolved, with `bytes` undecided)
    /// after its last TIME_HIGH `from_us`: a hole found where the decoder next regains its time reference may witness
    /// the cut's missing data.
    pub fn on_cut(&mut self, cause: Cause, bytes: u64, from_us: u64) {
        self.cut_open = true;
        if self.placed.iter().filter(|w| w.record.cause == cause).count() + self.cuts.iter().filter(|c| c.0 == cause).count() < PLACED {
            self.cuts.push((cause, bytes, from_us, self.epoch));
        }
    }

    /// The decoder has a TIME_HIGH after the last cut, and the cuts' missing data lies before `end_us` (the end of the
    /// unit of the first TIME_HIGH after them): holes after it are not the cuts'.
    pub fn on_time_high_regained(&mut self, end_us: u64) {
        self.cut_open = false;
        for (cause, bytes, from, epoch) in std::mem::take(&mut self.cuts) {
            // a TIME_HIGH of another sensor clock bounds nothing in the cut's: its missing data runs to its epoch's end
            let end = if epoch >= self.clock { end_us } else { u64::MAX };
            self.placed.push(Self::cut(cause, bytes, from, end, epoch));
        }
    }

    /// A cut's witness, placed in sensor time `[from, end)` of clock epoch `epoch`.
    fn cut(cause: Cause, bytes: u64, from: u64, end: u64, epoch: ClockEpochId) -> Witness {
        let record = LossRecord { stage: Stage::Decode, cause, frames: 0, packets: 0, words: 0, bytes, events: Count::at_least(Unit::Events, 0), first_offset: None };
        Witness { record, spans: Spans { ticks: interval(epoch, from as i64, end.min(i64::MAX as u64) as i64), ..Spans::default() } }
    }

    /// The placed cut witnesses, with the cuts still open placed up to the end of sensor time.
    fn cut_witnesses(&self) -> impl Iterator<Item = Witness> + '_ {
        let placed = self.placed.iter().filter(|w| matches!(w.record.cause, Cause::MarkerMidFrame | Cause::MarkerUnresolved)).copied();
        placed.chain(self.cuts.iter().map(|&(cause, bytes, from, epoch)| Self::cut(cause, bytes, from, u64::MAX, epoch)))
    }

    /// Frame `frame` was dropped on purpose; it covered `span_us` of sensor time (the hole it leaves explains that
    /// much and no more).
    pub fn on_injected_drop(&mut self, frame: u64, span_us: u64) {
        self.drop_spans = self.frame_spans();
        self.remember_drop(frame, span_us);
    }

    /// Keep the oldest unresolved matches; an excess match never invents evidence against a later hole.
    fn remember_drop(&mut self, frame: u64, span_us: u64) {
        if self.drops.len() < MAX_PENDING {
            self.drops.push((frame, span_us));
        } else {
            self.drop_match_overflow = self.drop_match_overflow.saturating_add(1);
        }
    }

    /// The last dropped frame held `bytes` bytes and `events` events, exactly unless a drop so far held what the
    /// decoder counts as uncertain: the first [`PLACED`] drops are placed in their source frames, so drops add exactly.
    fn drop_counted(&mut self, bytes: u64, events: u64) {
        if self.placed.iter().filter(|w| w.record.cause == Cause::QueueOverflow).count() < PLACED {
            let events = if self.injected_uncertain { Count::at_least(Unit::Events, events) } else { Count::exact(Unit::Events, events) };
            let record = LossRecord { stage: Stage::Transport, cause: Cause::QueueOverflow, frames: 1, packets: 0, words: bytes / 8, bytes, events, first_offset: None };
            self.placed.push(Witness { record, spans: self.drop_spans });
        }
    }

    fn frames_of(us: u64, period: i64) -> i64 {
        ((us as f64 / period as f64).round() as i64).max(1)
    }

    /// The part of hole `(j, us)` that an injected drop does not explain: a drop whose boundary the hole recovers at
    /// (from frame `from` to `j`), never one beside a hole inside a frame.
    fn net_hole(&mut self, j: u64, us: u64, from: Option<u64>) -> u64 {
        let Some(from) = from else { return us };
        if let Some(k) = self.drops.iter().position(|d| from <= d.0.saturating_add(1) && d.0 < j) {
            let (_, span_us) = self.drops.remove(k);
            return us.saturating_sub(span_us);
        }
        us
    }

    /// A hole no frame-level witness carries: `Capture / SensorTimeHole` in its own window.
    fn sensor_hole(&mut self, j: u64, net: u64, within: Option<Scoped<ClockEpochId>>) {
        self.t.sensor_holes += 1;
        if self.t.sensor_only.len() < 16 {
            self.t.sensor_only.push((j, net));
        }
        self.place(Cause::SensorTimeHole, 0, Spans { ticks: within, ..Spans::default() });
    }

    /// Classifies steps whose following frame's holes are known (`upto` = frames whose holes are all reported;
    /// `u64::MAX` at the end), then counts holes no step can claim any more, period known or not.
    fn advance(&mut self, upto: u64) {
        let stalled = self.pending.len() > MAX_PENDING || self.pending.front().is_some_and(|s| upto.saturating_sub(s.i) > MAX_PENDING as u64);
        if self.period.is_none() && stalled {
            if self.samples.len() >= 8 {
                self.period = Some(median(&self.samples));
            } else {
                self.t.unclassified_steps += self.pending.len() as u64;
                self.pending.clear();
            }
        }
        if let Some(period) = self.period {
            while let Some(&s) = self.pending.front() {
                if s.i.saturating_add(1) >= upto {
                    break;
                }
                self.pending.pop_front();
                self.classify(s, period);
            }
        }
        // a hole at frame j can be claimed only by the steps into frames j and j - 1
        let done = self.pending.front().map_or(upto, |s| s.i.min(upto));
        while let Some(&(j, us, within, from)) = self.holes.front() {
            if j.saturating_add(1) >= done {
                break;
            }
            self.holes.pop_front();
            let net = self.net_hole(j, us, from);
            if net > 0 {
                self.sensor_hole(j, net, within);
            }
        }
        // Pending recoveries keep their own origin even after a new TIME_HIGH closes bare_from. Future
        // recoveries start no earlier than bare_from (or upto); a drop matches only from <= frame + 1.
        let watermark = self.holes.iter().filter_map(|h| h.3).fold(self.bare_from.unwrap_or(upto), u64::min);
        self.drops.retain(|d| watermark <= d.0.saturating_add(1));
    }

    /// One step: a sequence gap of `s` frames and a host gap of `hh` frame periods. The hole where the decoder regained
    /// its time reference at the step (in the frame after it, or a later one if the frames between gave it no
    /// TIME_HIGH) belongs to the step; the frames missing beyond the sequence gap are the host count confirmed by the
    /// hole's size: `min(hh, hole frames) - s`. The step takes the hole only into a frame-gap witness that carries its
    /// window; else the hole stays a sensor-hole witness of its own.
    fn classify(&mut self, st: Step, period: i64) {
        let periods = ((st.dt as f64) / (period as f64)).round() as i64;
        let s = if st.d >= 1 && st.d < 1 << 31 { st.d as i64 - 1 } else { 0 };
        let hh = periods - 1;
        if s == 0 && hh <= 0 {
            return;
        }
        let hole = match self.holes.iter().position(|h| h.3.is_some_and(|b| b <= st.i && st.i <= h.0)) {
            Some(k) => {
                let (j, us, within, from) = self.holes.remove(k).unwrap();
                Some((self.net_hole(j, us, from), within, j)).filter(|h| h.0 > 0)
            }
            None => None,
        };
        let mut carried = false;
        if hh > s {
            let confirmed = hole.map_or(0, |(us, _, _)| (hh.min(Self::frames_of(us, period)) - s).max(0));
            if confirmed > 0 {
                self.t.frame_gap_frames += confirmed as u64;
                let poll = interval(HOST, st.t0, st.t0.saturating_add(st.dt));
                let placed = self.place(Cause::FrameGap, confirmed as u64, Spans { poll, ticks: hole.and_then(|h| h.1), ..Spans::default() });
                carried = placed && hole.is_some_and(|h| h.1.is_some());
                if self.t.gaps.len() < 16 {
                    self.t.gaps.push((st.i, st.dt, st.d, confirmed as u64));
                }
            }
            if hh - s > confirmed {
                self.t.jitter_steps += 1;
                if self.t.jitter.len() < 16 {
                    self.t.jitter.push((st.i, st.dt, st.d, (hh - s - confirmed) as u64));
                }
            }
        }
        if let Some((net, within, j)) = hole.filter(|_| !carried) {
            self.sensor_hole(j, net, within);
        }
    }

    /// Frame-loss classification so far, as if the capture ended now. Host timestamps (rp1-cfe frame start) find
    /// candidate gaps of two or more frame periods; the sensor clock decides. The sensor repeats TIME_HIGH every
    /// 16 us, so lost data leaves a hole in sensor time at the next frame decoded (or the one after, if that frame
    /// was empty). A host gap with such a hole is a lost frame (as many as both counts agree on); without one it is
    /// timestamp jitter. A hole that no host gap, sequence gap or injected drop explains is a sensor hole: data is
    /// missing, but no receiver witness shows that frames were lost (`Capture / SensorTimeHole`, events unknown).
    pub fn timing(&self) -> FrameTiming {
        self.settled().t
    }

    /// The accounting with every step classified and every hole counted, as if the capture ended now.
    fn settled(&self) -> Self {
        let mut c = self.clone();
        if c.period.is_none() && c.samples.len() >= 8 {
            c.period = Some(median(&c.samples));
        }
        if c.period.is_none() {
            // no step can be classified (`frame_period_unknown`), so none claims a hole
            c.pending.clear();
        }
        c.advance(u64::MAX);
        c.t.period_us = c.period;
        c
    }

    /// Adds the placed witnesses of `cause` to `ledger`, and the rest of its `frames` and `n` occurrences without
    /// spans.
    fn emit(&self, ledger: &mut LossLedger, stage: Stage, cause: Cause, frames: u64, n: u64) {
        let placed: Vec<&Witness> = self.placed.iter().filter(|w| w.record.cause == cause).collect();
        for w in &placed {
            let id = ledger.witness(w.record, w.spans);
            if cause == Cause::DeclaredStartupGap && self.declare_startup_gap {
                ledger.declare(id, Declaration::StartupBoundary);
            }
        }
        let placed_frames: u64 = placed.iter().map(|w| w.record.frames).sum();
        if frames > placed_frames || n > placed.len() as u64 {
            ledger.record_frames(stage, cause, frames - placed_frames, 0, 0, Count::at_least(Unit::Events, 0), None);
        }
    }

    /// Folds a decoder being replaced into the accounting: its counters, the bytes it still carried (never decoded),
    /// and the words it set aside before a time base that no frame took.
    fn retire(&mut self, old: &Evt21Decoder) {
        let mut c = *old.counters();
        c.truncate(old.pending_bytes() as u64, 8, 32);
        let untaken = (c.words_before_base.saturating_sub(self.taken.0), c.events_before_base.saturating_sub(self.taken.1));
        self.before_base = (self.before_base.0 + untaken.0, self.before_base.1 + untaken.1);
        (c.words_before_base, c.events_before_base) = (0, 0);
        self.retired.add(&c);
        self.taken = (0, 0);
    }

    /// The decoder counters over every decoder lifetime: the replaced ones' and `current`'s, with the words set aside
    /// before a time base that no frame took (past the placed ones) added, never overwritten.
    pub fn decoder_counters(&self, current: &Evt21Decoder) -> DecodeCounters {
        let cur = current.counters();
        let mut c = self.retired;
        c.add(cur);
        c.words_before_base = self.before_base.0 + cur.words_before_base.saturating_sub(self.taken.0);
        c.events_before_base = self.before_base.1 + cur.events_before_base.saturating_sub(self.taken.1);
        c
    }

    /// A write failure outside [`Capture::run`] (e.g. the final flush): `bytes` that did not reach the file, if known.
    pub fn record_write_failure(&mut self, e: &io::Error, bytes: u64) {
        self.write_error.get_or_insert_with(|| e.to_string());
        self.write_error_bytes += bytes;
    }

    /// Records one accounted frame's measured stopping-rule extent, from the published prefix to the rounded
    /// written end, after checking host clearing, a valid marker and the absence of drops, errors, quarantine or
    /// reset overflow. `None`, a skipped/repeated frame or arithmetic overflow invalidates the finite bound.
    pub fn record_stopping_word_capacity(&mut self, capacity: Option<u64>) {
        let frames = self.stopping_frames.checked_add(1);
        self.stopping_capacity = match (frames, self.stopping_capacity, capacity) {
            (Some(n), Some(total), Some(capacity)) if n == self.frames => total.checked_add(capacity),
            _ => None,
        };
        self.stopping_frames = frames.unwrap_or(u64::MAX);
    }

    /// Accumulates the two disjoint populations of bytes measured by the backend. Overflow stays unknown.
    pub fn record_withheld_population(&mut self, verified: u64, unproven: u64) {
        self.verified_empty_bytes = self.verified_empty_bytes.and_then(|n| n.checked_add(verified));
        self.unproven_withheld_bytes = self.unproven_withheld_bytes.and_then(|n| n.checked_add(unproven));
    }

    /// Tight live stopping-suffix bound, accumulated from every frame's measured stopping-rule extent.
    /// Missing frame proofs, invalid buffers, injected drops and source/recording failures leave no finite bound.
    pub fn stopping_word_bound(&self, host_cleared: bool) -> Option<u64> {
        if !host_cleared || self.stopping_frames != self.frames
            || self.source_error.is_some() || self.write_error.is_some()
            || self.error_frames != 0 || self.length_mismatch_frames != 0 || self.no_marker_frames != 0
            || self.injected_frames != 0 || self.sequence_gap_frames != 0 || self.sequence_resets != 0 {
            return None;
        }
        self.stopping_capacity
    }

    /// Adds the frame-level records to `ledger` and returns the timing it used.
    pub fn finish(&self, ledger: &mut LossLedger) -> FrameTiming {
        let s = self.settled();
        let t = s.t.clone();
        if self.error_frames > 0 {
            ledger.record_frames(Stage::Capture, Cause::BufferError, self.error_frames, 0, self.error_bytes, Count::at_least(Unit::Events, 0), None);
        }
        if self.length_mismatch_frames > 0 {
            ledger.record_frames(Stage::Capture, Cause::InvalidLength, self.length_mismatch_frames, 0, self.length_excess_bytes, Count::at_least(Unit::Events, 0), None);
        }
        if self.no_marker_frames > 0 {
            ledger.record_frames(Stage::Capture, Cause::MissingFrameMarker, self.no_marker_frames, 0, self.no_marker_tail_bytes, Count::at_least(Unit::Events, 0), None);
        }
        s.emit(ledger, Stage::Transport, Cause::SequenceGap, self.sequence_gap_frames, 0);
        s.emit(ledger, Stage::Capture, Cause::CoverageGap, self.coverage_gaps - self.declared_startup_gaps, 0);
        s.emit(ledger, Stage::Capture, Cause::DeclaredStartupGap, self.declared_startup_gaps, 0);
        s.emit(ledger, Stage::Capture, Cause::FrameGap, t.frame_gap_frames, 0);
        s.emit(ledger, Stage::Capture, Cause::SensorTimeHole, 0, t.sensor_holes);
        for w in self.cut_witnesses().chain(self.placed.iter().filter(|w| w.record.cause == Cause::BeforeTimeBase).copied()) {
            ledger.witness(w.record, w.spans);
        }
        // each placed drop lies in its source frame; the rest are counted together
        let (mut frames, mut bytes, mut n) = (self.injected_frames, self.injected_bytes, self.injected_events);
        for w in self.placed.iter().filter(|w| w.record.cause == Cause::QueueOverflow) {
            ledger.witness(w.record, w.spans);
            (frames, bytes, n) = (frames.saturating_sub(1), bytes.saturating_sub(w.record.bytes), n.saturating_sub(w.record.events.lo()));
        }
        if frames > 0 {
            let events = if self.injected_uncertain { Count::at_least(Unit::Events, n) } else { Count::exact(Unit::Events, n) };
            ledger.record_frames(Stage::Transport, Cause::QueueOverflow, frames, bytes / 8, bytes, events, None);
        }
        if self.source_error.is_some() {
            ledger.record_frames(Stage::Capture, Cause::SourceError, 0, 0, 0, Count::at_least(Unit::Events, 0), None);
        }
        if let Some(payload_bytes) = self.source_end_unwitnessed {
            let id = ledger.witness_disjoint(LossRecord { stage: Stage::Io, cause: Cause::Unknown, frames: 0, packets: 0, words: 0, bytes: 0, events: Count::at_least(Unit::Events, 0), first_offset: Some(payload_bytes) }, Spans::default());
            ledger.declare(id, Declaration::RawEof { payload_bytes });
        }
        if self.write_error.is_some() {
            ledger.record_frames(Stage::Io, Cause::WriteError, self.write_error_frames, 0, self.write_error_bytes, Count::at_least(Unit::Events, 0), None);
        }
        ledger.anomaly(Stage::Capture, "sequence_resets", self.sequence_resets);
        ledger.anomaly(Stage::Capture, "timestamp_not_increasing", t.non_increasing_steps);
        ledger.anomaly(Stage::Capture, "frame_steps_unclassified", t.unclassified_steps);
        ledger.anomaly(Stage::Capture, "marker_cut_overlaps_hole", self.cut_holes);
        ledger.anomaly(Stage::Capture, "drop_match_overflow", self.drop_match_overflow);
        if t.period_us.is_none() && self.frames > 1 {
            // Too few frames to know the period: the timestamp-gap check did not run.
            ledger.anomaly(Stage::Capture, "frame_period_unknown", 1);
        }
        t
    }
}

/// One frame's outcome from [`Capture::step`].
#[derive(Clone, Copy, Debug)]
pub struct StepOut {
    pub index: u64,
    pub meta: FrameMeta,
    pub end: FrameEnd,
    /// Dropped on purpose ([`Injection::drop_frame`]): never decoded into the sink. A frame the driver flagged with an
    /// error (`meta.error`) is withheld whole the same way.
    pub dropped: bool,
}

/// How [`Capture::run`] ended. Every ending leaves the accounting complete, so the ledger built afterwards
/// records a source or write failure.
#[derive(Debug)]
pub enum RunEnd {
    /// A finite source ran out.
    Finished,
    /// The caller's callback asked to stop.
    Stopped,
    /// The source failed (recorded as `Capture / SourceError`).
    SourceError(io::Error),
    /// Writing the recording failed (recorded as `Io / WriteError`); the recording stopped there and capture ran on
    /// to its ending.
    WriteError(io::Error),
}

/// Source + EVT 2.1 decoder + accounting. The decoder is replaced only through [`Capture::replace_decoder`], so its
/// counters reach the ledger whatever happens to it.
pub struct Capture<S: FrameSource> {
    pub source: S,
    decoder: Evt21Decoder,
    pub acct: CaptureAccounting,
    pub inject: Injection,
}

impl<S: FrameSource> Capture<S> {
    /// GenX320 geometry check on, OpenEB time base (first TIME_HIGH).
    pub fn new(source: S) -> Self {
        Self::with_decoder(source, Evt21Decoder::new().with_geometry(GENX320.width, GENX320.height))
    }

    /// The source's [`SourceGuarantees`], read from its cursor when the first frame is taken, set the decoder's
    /// zero-word rule and the accounting's first boundary; its acquisition, if it has one, is the capture's. A decoder
    /// that already decoded brings its counters: the ledger holds them.
    pub fn with_decoder(source: S, decoder: Evt21Decoder) -> Self {
        let mut acct = CaptureAccounting::default();
        acct.acquisition = source.acquisition().unwrap_or(acct.acquisition);
        Self { source, decoder, acct, inject: Injection::default() }
    }

    pub fn decoder(&self) -> &Evt21Decoder {
        &self.decoder
    }

    /// Replaces the decoder (a restart from a declared origin) and returns the old one. The old decoder's counters are
    /// folded into the accounting first, so the ledger sums the counters of every decoder lifetime. The replacement
    /// continues the old epoch allocator, so its restart cannot reuse an epoch id.
    pub fn replace_decoder(&mut self, new: Evt21Decoder) -> Evt21Decoder {
        let new = new.with_epochs(self.decoder.epochs().clone());
        self.acct.restart = Some(ClockEpochId(self.decoder.epochs().last().0 + 1));
        let old = std::mem::replace(&mut self.decoder, new);
        self.acct.retire(&old);
        old
    }

    /// Clears the decoder's time base before the next frame: the caller passes on less of the last frame than the
    /// decoder read (a backend that withholds a suffix), so a consumer of what it passes on cannot carry that frame's
    /// time base forward, and neither does the capture. The next frame's words before a TIME_HIGH are set aside and
    /// counted, as after any gap.
    pub fn gap(&mut self) {
        self.decoder.gap();
    }

    /// The source, the decoder and the accounting, for [`build_ledger`] after the source is dropped.
    pub fn into_parts(self) -> (S, Evt21Decoder, CaptureAccounting) {
        (self.source, self.decoder, self.acct)
    }

    /// Takes one frame, decodes its valid words into `sink`, and hands its sensor bytes to `raw` (for recording;
    /// [`RECORDER_PRESERVATION`]).
    /// Returns `None` when a finite source is exhausted.
    pub fn step<K: Sink, W: FnMut(&[u8])>(&mut self, sink: &mut K, raw: &mut W) -> io::Result<Option<StepOut>> {
        self.step_with_sleep(sink, raw, &mut std::thread::sleep)
    }

    /// Runs one step with the supplied host-stall operation. The ordinary entry point uses
    /// `std::thread::sleep`; virtual sources can inspect the requested delay without waiting.
    pub fn step_with_sleep<K: Sink, W: FnMut(&[u8])>(&mut self, sink: &mut K, raw: &mut W,
        sleep: &mut impl FnMut(Duration)) -> io::Result<Option<StepOut>> {
        let index = self.acct.frames;
        if index == 0 {
            let g = self.source.guarantees();
            self.acct.startup_continuous = g.startup_continuous;
            self.decoder = std::mem::take(&mut self.decoder).with_unwritten_zero(g.unwritten_zero);
        }
        let Some(f) = self.source.next_frame()? else {
            self.acct.source_end_unwitnessed = self.source.end_unwitnessed();
            return Ok(None);
        };
        let meta = f.meta;
        let seq = self.acct.sequence_gap_frames + self.acct.sequence_resets;
        self.acct.on_frame(&meta, f.data.len());
        if self.acct.sequence_gap_frames + self.acct.sequence_resets != seq {
            self.decoder.gap();
        } else if self.acct.doubts_last_step() {
            self.decoder.possible_gap();
        }
        let dropped = self.inject.drop_frame == Some(index);
        let errored = meta.error && !dropped;
        let c0 = *self.decoder.counters();
        let th0 = self.decoder.last_time_high_us();
        let end = if dropped {
            // Count what the decoder would have delivered or dropped, on a copy of its state, then discard.
            let mut probe = self.decoder.clone();
            let before = probe.counters().exact_events_lost();
            let mut cs = CountSink::default();
            let end = probe.decode_frame(f.data, &mut cs);
            // the sensor time the dropped frame covered: the hole it leaves at the next frame is this long
            let span = match (self.decoder.last_time_high_us(), probe.last_time_high_us()) {
                (Some(a), Some(b)) => b.saturating_sub(a),
                _ => 0,
            };
            self.acct.on_injected_drop(index, span);
            let p = probe.counters();
            // anything the probe counted as uncertain (a reserved word, a marker whose rest it could not judge): the
            // frame dropped an unknown number of events more
            let unsure = |c: &DecodeCounters| {
                let mut v = Vec::new();
                c.losses(false, |cause, words, bytes, events| {
                    if events.certainty() != Certainty::Exact {
                        v.push((cause, words, bytes));
                    }
                });
                (c.marker_mid_frame, v)
            };
            self.acct.injected_uncertain |= unsure(p) != unsure(&c0);
            let (b0, e0) = (self.acct.injected_bytes, self.acct.injected_events);
            self.acct.injected_frames += 1;
            self.acct.injected_bytes += end.valid_len as u64 + (p.marker_unresolved_bytes - c0.marker_unresolved_bytes);
            self.acct.injected_events += cs.events + (p.exact_events_lost() - before);
            self.acct.drop_counted(self.acct.injected_bytes - b0, self.acct.injected_events - e0);
            self.acct.on_time_reference(index, false);
            end
        } else if errored {
            // Withheld whole: never decoded into `sink` nor recorded; read on a copy of the decoder for its end only.
            // Nothing confined to the frame shows the sensor time it covered, so the hole it leaves at the next frame
            // stays a witness of its own.
            let end = self.decoder.clone().decode_frame(f.data, &mut CountSink::default());
            self.acct.on_time_reference(index, false);
            end
        } else {
            let end = self.decoder.decode_frame(f.data, sink);
            let c = *self.decoder.counters();
            self.acct.on_before_base(c.words_before_base - c0.words_before_base, c.events_before_base - c0.events_before_base);
            if c.resync_jump_us != c0.resync_jump_us {
                self.acct.on_resync_hole();
            }
            // each hole in its own extent, from the TIME_HIGH just before its jump, or unplaced; only the first, found
            // where the decoder regained its time reference, can witness a loss at a frame boundary
            let recovered = c.resync_jumps != c0.resync_jumps;
            let now = self.decoder.epochs().last();
            for (k, (within, us)) in self.decoder.take_holes().iter_epochs().enumerate() {
                // each window counts in the epoch it lies in; an unplaced hole, in the decoder's
                self.acct.in_epoch(within.map_or(now, |w| w.2));
                let within = within.map(|(a, b, _)| (a, b));
                if recovered && k == 0 {
                    self.acct.on_recovery_hole(index, us, within);
                } else {
                    self.acct.on_hole_within(index, us, within);
                }
            }
            self.acct.on_time_reference(index, !self.decoder.awaits_time_high());
            raw(&f.data[..self.decoder.frame_own_len()]);
            end
        };
        let c = self.decoder.counters();
        let (cut, undecided) = (c.marker_mid_frame != c0.marker_mid_frame, c.marker_unresolved != c0.marker_unresolved);
        let undecided_bytes = c.marker_unresolved_bytes - c0.marker_unresolved_bytes;
        self.acct.in_epoch(self.decoder.epochs().last());
        if let Some(t) = self.decoder.take_regained() {
            self.acct.on_time_high_regained(t + 64);
        }
        if dropped || errored || cut {
            // the decoder did not see this frame, or not all of it
            self.decoder.gap();
        } else if undecided {
            // the frame's rest may be lost
            self.decoder.possible_gap();
        }
        if cut || undecided {
            let cause = if cut { Cause::MarkerMidFrame } else { Cause::MarkerUnresolved };
            self.acct.on_cut(cause, undecided_bytes, self.decoder.last_time_high_us().unwrap_or(0));
        } else if !self.decoder.awaits_time_high() {
            // no TIME_HIGH regained in this frame: its first repeats the unit before it
            self.acct.on_time_high_regained(th0.map_or(0, |t| t + 64));
        }
        self.acct.on_decoded(f.data.len(), end);
        if self.inject.stall_at == Some(index) {
            // The buffer stays held (it is returned on the next call), so the receiver has one fewer.
            sleep(self.inject.stall);
        }
        Ok(Some(StepOut { index, meta, end, dropped }))
    }

    /// Steps until the source ends, `keep_going` returns false, or the source fails. Each decoded frame's own bytes
    /// ([`Evt21Decoder::frame_own_len`]) go to `out` until writing fails; a failed recording ends only the recording (I6): capture and `sink` go
    /// on, and every byte `out` did not take is recorded as `Io / WriteError` in [`Capture::acct`], so
    /// [`Capture::ledger`] afterwards accounts for an incomplete acquisition or recording.
    ///
    /// Legacy path: `out` is written on the acquisition thread, so a writer that blocks stalls acquisition. The
    /// session's recorder branch (`unievent-session`) records off that thread and is the supported path.
    pub fn run<K: Sink, W: Write>(&mut self, sink: &mut K, mut out: Option<&mut W>, mut keep_going: impl FnMut(&StepOut) -> bool) -> RunEnd {
        let mut failed: Option<io::Error> = None;
        let end = loop {
            let mut werr: Option<io::Error> = None;
            let mut unwritten = 0u64;
            let step = self.step(sink, &mut |b: &[u8]| match out.as_mut() {
                Some(w) if failed.is_none() && werr.is_none() => {
                    let mut done = 0;
                    while done < b.len() && werr.is_none() {
                        match w.write(&b[done..]) {
                            Ok(0) => werr = Some(io::ErrorKind::WriteZero.into()),
                            Ok(n) => done += n,
                            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                            Err(e) => werr = Some(e),
                        }
                    }
                    // only the suffix the writer did not take is missing
                    unwritten += (b.len() - done) as u64;
                }
                Some(_) => unwritten += b.len() as u64,
                None => {}
            });
            if unwritten > 0 {
                self.acct.write_error_frames += 1;
                self.acct.write_error_bytes += unwritten;
            }
            if let Some(e) = werr {
                self.acct.write_error.get_or_insert_with(|| e.to_string());
                failed = Some(e);
            }
            match step {
                Err(e) => {
                    self.acct.source_error = Some(e.to_string());
                    break RunEnd::SourceError(e);
                }
                Ok(None) => break RunEnd::Finished,
                Ok(Some(s)) if !keep_going(&s) => break RunEnd::Stopped,
                Ok(Some(_)) => {}
            }
        };
        match (end, failed) {
            (RunEnd::SourceError(e), _) => RunEnd::SourceError(e),
            (_, Some(e)) => RunEnd::WriteError(e),
            (end, None) => end,
        }
    }

    /// The ledger so far: decoder counters plus the frame-level records.
    pub fn ledger(&self) -> (LossLedger, FrameTiming) {
        build_ledger(&self.decoder, &self.acct)
    }
}

pub fn stopping_tail_proven(tail: unievent_contract::StreamTail, announced: Option<u64>, acct: &CaptureAccounting, cleared: bool) -> bool {
    let Some(announced) = announced else { return false };
    if acct.source_error.is_some() || acct.write_error.is_some() || acct.error_frames != 0 || acct.length_mismatch_frames != 0
        || acct.no_marker_frames != 0 || acct.injected_frames != 0 || acct.sequence_gap_frames != 0 || acct.sequence_resets != 0 {
        return false;
    }
    let bound = if cleared {
        let Some(bound) = acct.stopping_word_bound(true) else { return false };
        bound
    } else {
        0
    };
    if acct.unproven_withheld_bytes != Some(0) || acct.verified_empty_bytes != Some(announced) || announced != bound {
        return false;
    }
    match tail {
        unievent_contract::StreamTail::Complete => announced == 0,
        unievent_contract::StreamTail::Uncertain(n) => n.unit() == Unit::Bytes && n.lo() == 0 && announced > 0 && n.hi() == Some(announced),
    }
}

pub fn account_withheld(ledger: &mut LossLedger, announced: Option<u64>, acct: &CaptureAccounting, cleared: bool) {
    let verified = acct.verified_empty_bytes.unwrap_or(0);
    let mut unproven = acct.unproven_withheld_bytes.unwrap_or(0);
    let total = acct.verified_empty_bytes.zip(acct.unproven_withheld_bytes).and_then(|(v, u)| v.checked_add(u));
    let consistent = total.is_some() && total == announced;
    if let (Some(announced), Some(covered)) = (announced, verified.checked_add(unproven)) {
        if announced > covered {
            unproven = unproven.checked_add(announced - covered).unwrap_or(u64::MAX);
        }
    }
    let valid_bound = acct.stopping_word_bound(cleared).filter(|&n| Some(n) == announced);
    if !consistent || !cleared || valid_bound.is_none() || ledger.acquisition() != acct.acquisition {
        ledger.anomaly(Stage::Capture, "withheld accounting unproven", 1);
    }
    for (cause, bytes, events) in [
        (Cause::VerifiedEmptyTail, verified, Count::exact(Unit::Events, 0)),
        (Cause::MarkerUnresolved, unproven, Count::at_least(Unit::Events, 0)),
    ] {
        if bytes == 0 { continue; }
        let id = ledger.witness(LossRecord {
            stage: Stage::Capture, cause, frames: 0, packets: 0, words: 0, bytes, events, first_offset: None,
        }, Spans::default());
        if cause == Cause::VerifiedEmptyTail && consistent && cleared && ledger.acquisition() == acct.acquisition {
            if let Some(max_bytes) = valid_bound {
                ledger.declare(id, Declaration::StoppingBytes { max_bytes });
            }
        }
    }
}

pub struct WithheldCounter {
    value: Option<u64>,
    valid: bool,
    seen: bool,
}

impl Default for WithheldCounter {
    fn default() -> Self {
        Self { value: Some(0), valid: true, seen: false }
    }
}

impl WithheldCounter {
    pub fn observe(&mut self, evidence: unievent_contract::Evidence) {
        self.valid &= evidence.unit == Unit::Bytes
            && evidence.cause == unievent_contract::cause::WITHHELD
            && !evidence.saturated
            && !evidence.wrapped
            && matches!((self.value, evidence.value), (Some(before), Some(now)) if now >= before);
        self.seen = true;
        self.value = evidence.value;
    }
    pub fn declared_value(&self) -> Option<u64> {
        if self.valid && self.seen { self.value } else { None }
    }
}

/// Decoder counters (every decoder lifetime, [`CaptureAccounting::decoder_counters`]) plus frame-level records
/// (usable after the source is dropped).
pub fn build_ledger(decoder: &Evt21Decoder, acct: &CaptureAccounting) -> (LossLedger, FrameTiming) {
    let mut l = LossLedger::for_acquisition(acct.acquisition);
    // the cuts the accounting places are recorded with their spans, the decoder's others without; the words set aside
    // before a time base that frames took are placed by the accounting, the rest added here
    let mut c = acct.decoder_counters(decoder);
    let (jumps, jump_us) = (c.time_high_jumps, c.time_high_jump_us);
    for w in acct.cut_witnesses() {
        if w.record.cause == Cause::MarkerMidFrame {
            c.marker_mid_frame = c.marker_mid_frame.saturating_sub(1);
        } else {
            c.marker_unresolved = c.marker_unresolved.saturating_sub(1);
            c.marker_unresolved_bytes = c.marker_unresolved_bytes.saturating_sub(w.record.bytes);
        }
    }
    l.add_decoder(&c, false);
    // The sensor repeats TIME_HIGH every 16 us, so a forward step past 64 us is a hole in sensor time: the
    // sensor-clock witness of lost data, independent of the host timestamps behind FrameGap.
    l.anomaly(Stage::Capture, "sensor_time_jumps", jumps);
    l.anomaly(Stage::Capture, "sensor_time_jump_us", jump_us);
    let t = acct.finish(&mut l);
    (l, t)
}

/// One receiver-counter read: when it was taken (seconds on the caller's clock) and its result.
#[derive(Clone, Debug)]
pub struct Csi2Read {
    pub at_s: f64,
    pub snap: Result<csi2::Snapshot, String>,
}

/// Counter reads around a live capture (mid samples may precede first): `pre` before the stream is opened, `on` right after
/// STREAMON returns, `first` after the first frame, `mid` every few tens of milliseconds while streaming, `last`
/// after the last frame (still streaming), `post` after streaming stops. `timed` is false when `at_s` are request
/// times rather than read times (the sudo helper), so read spacing is not known.
#[derive(Clone, Debug)]
pub struct Csi2Reads {
    pub pre: Csi2Read,
    pub on: Csi2Read,
    pub first: Csi2Read,
    pub mid: Vec<Csi2Read>,
    pub last: Csi2Read,
    pub post: Csi2Read,
    pub timed: bool,
}

/// Shortest time in which a 24-bit discard counter can count through a full wrap: 2^24 packets of at least 4
/// bytes (a CSI-2 short packet) at 4 lanes x 2.5 Gb/s, the D-PHY v1.2 maximum (2^26 B / 1.25 GB/s = 53.7 ms; the
/// Pi 5 receiver and the GenX320 link are slower, which only lengthens it). Reads closer together than this cannot
/// hide a wrap.
pub const MIN_WRAP_S: f64 = 0.0536;

/// Adds the receiver counters to the ledger and returns a JSON report of them.
///
/// OVERFLOW, INACTIVE and LEN_LIMIT count over the whole capture (`pre` -> `post`). UNMATCHED counts from `pre`
/// to `last` (stream start-up and the whole acquisition); stopping the stream after the last frame adds UNMATCHED
/// discards of data that was never going to be delivered, so `last` -> `post` is reported, not counted. Each delta
/// is summed over consecutive readable reads. From `on` to `last` (the acquisition) consecutive reads must be at
/// most [`MIN_WRAP_S`] apart, else a full counter wrap cannot be excluded; the STREAMON and STREAMOFF transitions
/// (`pre` -> `on`, `last` -> `post`) are reported with their durations. Any unreadable or saturated counter, or
/// an acquisition interval that cannot exclude a wrap, is recorded as `Capture / Unknown` (at least 0), never as
/// zero; a saturated counter still adds its known lower bound of packets.
pub fn add_csi2(ledger: &mut LossLedger, r: &Csi2Reads) -> String {
    let raw: Vec<&Csi2Read> = [&r.pre, &r.on, &r.first].into_iter().chain(r.mid.iter()).chain([&r.last, &r.post]).collect();
    let mut unknown: Vec<String> = raw.iter().filter_map(|read| read.snap.as_ref().err()
        .map(|error| format!("receiver read failed: {error}"))).collect();
    let valid_window = [r.pre.at_s, r.on.at_s, r.last.at_s, r.post.at_s].iter().all(|t| t.is_finite())
        && r.pre.at_s <= r.on.at_s && r.on.at_s <= r.last.at_s && r.last.at_s <= r.post.at_s;
    if !valid_window { unknown.push("receiver boundary times invalid".into()); }
    // The worker's periodic reads may precede the consumer's first frame. Count actual chronological deltas;
    // a sample outside on..last cannot contribute to the acquisition wrap proof or move its stop boundary.
    let mut acquisition: Vec<&Csi2Read> = Vec::new();
    for read in std::iter::once(&r.first).chain(r.mid.iter()) {
        if read.at_s.is_finite() && read.at_s >= r.on.at_s && read.at_s <= r.last.at_s {
            acquisition.push(read);
        } else {
            unknown.push("receiver sample outside acquisition window".into());
        }
    }
    acquisition.sort_by(|a, b| a.at_s.total_cmp(&b.at_s));
    let all: Vec<&Csi2Read> = [&r.pre, &r.on].into_iter().chain(acquisition).chain([&r.last, &r.post]).collect();
    let (last_i, post_i) = (all.len() - 2, all.len() - 1);
    let mut j = String::from("{");
    let mut packets = 0u64;
    for (ci, name) in csi2::NAMES.iter().enumerate() {
        let end = if *name == "UNMATCHED" { last_i } else { post_i };
        if let (Ok(_), Ok(_)) = (&all[0].snap, &all[end].snap) {
            let (mut new, mut count_delta, mut dt_vc_changed, mut saturated, mut at_least) = (0u64, 0u64, false, false, 0u64);
            let mut prev = 0usize;
            for (k, rd) in all.iter().enumerate().take(end + 1).skip(1) {
                let (Ok(a), Ok(b)) = (&all[prev].snap, &rd.snap) else { continue };
                let d = a.delta(b, ci);
                if d.saturated {
                    saturated = true;
                    at_least += d.at_least;
                } else {
                    new += d.new;
                    count_delta += d.count_delta as u64;
                    dt_vc_changed |= d.dt_vc_changed;
                }
                prev = k;
            }
            if saturated {
                unknown.push(format!("{name} saturated (at least {at_least} new)"));
            }
            packets += new + at_least;
            j += &format!("\"{name}\":{{\"new\":{new},\"count_delta\":{count_delta},\"dt_vc_changed\":{dt_vc_changed},\"saturated\":{saturated},\"at_least\":{at_least}}},");
        } else {
            let why = all[0].snap.as_ref().err().or(all[end].snap.as_ref().err()).cloned().unwrap_or_default();
            unknown.push(format!("{name} unreadable: {why}"));
            j += &format!("\"{name}\":null,");
        }
    }
    if let (Ok(a), Ok(b)) = (&r.last.snap, &r.post.snap) {
        let d = a.delta(b, 2);
        j += &format!("\"UNMATCHED_shutdown\":{{\"new\":{},\"dt_vc_changed\":{}}},", d.new, d.dt_vc_changed);
    }
    // wrap bound over the acquisition (on .. last), across readable reads
    let ok: Vec<f64> = all[1..=last_i].iter().filter(|x| x.snap.is_ok()).map(|x| x.at_s).collect();
    let max_gap = ok.windows(2).map(|w| w[1] - w[0]).fold(0.0f64, f64::max);
    let excluded = r.timed && valid_window && ok.len() >= 2 && max_gap <= MIN_WRAP_S;
    if !excluded {
        unknown.push(if r.timed { format!("counter wrap not excluded: reads {max_gap:.3} s apart (limit {MIN_WRAP_S} s)") } else { "counter wrap not excluded: read times unknown (sudo helper)".into() });
    }
    j += &format!(
        "\"window\":\"OVERFLOW/INACTIVE/LEN_LIMIT pre->post; UNMATCHED pre->last (last->post = shutdown, reported)\",\"reads\":{},\"wrap_bound\":{{\"min_wrap_s\":{MIN_WRAP_S},\"max_gap_s\":{max_gap:.4},\"timed\":{},\"excluded\":{excluded},\"streamon_s\":{:.3},\"streamoff_s\":{:.3}}},",
        raw.len(),
        r.timed,
        r.on.at_s - r.pre.at_s,
        r.post.at_s - r.last.at_s
    );
    for (k, s) in [("pre", &r.pre), ("on", &r.on), ("first", &r.first), ("last", &r.last), ("post", &r.post)] {
        j += &format!("\"{k}\":{},", s.snap.as_ref().map(|s| s.to_json()).unwrap_or_else(|e| format!("{:?}", e)));
    }
    j += "\"note\":\"ReceiverDiscard counts packets; a FrameGap or SequenceGap record can witness the same loss: do not add them\",";
    j += &format!("\"unknown\":{:?}}}", unknown);
    if packets > 0 {
        ledger.record_packets(Stage::Capture, Cause::ReceiverDiscard, packets, Count::at_least(Unit::Events, 0));
    }
    if !unknown.is_empty() {
        ledger.record(Stage::Capture, Cause::Unknown, 0, 0, Count::at_least(Unit::Events, 0), None);
    }
    j
}

/// Events per [`BatchSink`] delivery by default (set from a dense-replay sweep).
pub const DEFAULT_CHUNK: usize = 4096;

/// Collects decoded events into an [`EventBatch`], with every trigger, OTHERS word and clock epoch as its marks, and
/// hands it to `f` every `chunk` events (and at the end of each frame), then reuses it. Small chunks keep the batch in cache: a dense frame (about 760 k events per 4 ms at the
/// test pattern) written as one batch is 10 MB and spills to DRAM.
pub struct BatchSink<F: FnMut(&EventBatch)> {
    pub batch: EventBatch,
    pub chunk: usize,
    pub f: F,
}

impl<F: FnMut(&EventBatch)> BatchSink<F> {
    pub fn new(chunk: usize, f: F) -> Self {
        Self { batch: EventBatch::with_capacity(GENX320, chunk + 64), chunk, f }
    }
}

impl<F: FnMut(&EventBatch)> Sink for BatchSink<F> {
    #[inline(always)]
    fn cd_vector(&mut self, x0: u16, y: u16, p: u8, t: Timestamp, mask: u32) {
        SoaSink::new(&mut self.batch).cd_vector(x0, y, p, t, mask);
        if self.batch.len() >= self.chunk {
            (self.f)(&self.batch);
            self.batch.clear();
        }
    }
    fn trigger(&mut self, t: Timestamp, id: u8, value: bool) {
        SoaSink::new(&mut self.batch).trigger(t, id, value);
    }
    fn others(&mut self, t: Timestamp, subtype: u16, payload: u32) {
        SoaSink::new(&mut self.batch).others(t, subtype, payload);
    }
    fn clock_epoch(&mut self, epoch: ClockEpoch, t: Timestamp) {
        SoaSink::new(&mut self.batch).clock_epoch(epoch, t);
    }
    #[inline(always)]
    fn flush(&mut self) {
        if !self.batch.is_empty() {
            (self.f)(&self.batch);
            self.batch.clear();
        }
    }
}
