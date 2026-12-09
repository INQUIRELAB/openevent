//! The loss taxonomy: where ([`Stage`]) and why ([`Cause`]) data was lost or set aside, and the fixed
//! [`DecodeCounters`] every decoder keeps (`no_std`, allocation-free). A count is the interval [`Count`] of invariant
//! I1 in events: one a stage cannot know is `[0, ∞)` or a lower bound, never zero.

use unievent_core::count::{Count, Unit};

/// Where in the pipeline an event was lost.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Stage {
    /// Sensor or receiver (CSI-2 discards, missing frame markers).
    Capture,
    /// Host queues and buffer pools between capture and decode.
    Transport,
    /// Byte stream to events.
    Decode,
    /// Intentional removal (ROI, noise filter).
    Filter,
    /// Events a representation could not place (outside the geometry or the time window).
    Represent,
    /// File reading and writing.
    Io,
}

/// Why it was lost.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[non_exhaustive]
pub enum Cause {
    /// Words with no time reference: before the stream's first TIME_HIGH, or before the first one after a gap the
    /// decoder was told of (EVT 2.1 `gap`).
    BeforeTimeBase,
    /// A word of a reserved or unsupported type (a sign of misaligned or wrongly ordered data).
    ReservedWord,
    /// Pixel outside the declared sensor geometry.
    OutOfGeometry,
    /// EVT 3.0 vector with no valid VECT_BASE_X, or a base too close to the right edge.
    InvalidVectorBase,
    /// Events of a class this decoder or reader does not deliver (EVT 3.0 exposure-measurement rows, AEDAT4 trigger
    /// streams).
    UnsupportedEventClass,
    /// Bytes that never complete a word or a multi-word group: at end of stream, or carried from `decode` into a
    /// frame decode, which starts on a word boundary.
    TruncatedStream,
    /// Receiver dropped data (e.g. CSI-2 discard counters, in packets).
    ReceiverDiscard,
    /// A capture buffer without its end-of-frame marker.
    MissingFrameMarker,
    /// A capture buffer cut at an OTHERS word inside the frame that matched the end-of-frame marker: the data after
    /// it continues the frame, so the rest of the frame was not decoded. Events unknown.
    MarkerMidFrame,
    /// A capture buffer's end-of-frame marker followed by bytes whose content cannot tell the frame's cut rest from
    /// stale data of the buffer's earlier use: possibly lost. `bytes` is the undecided extent. Events unknown.
    MarkerUnresolved,
    /// A capture buffer the driver flagged as errored (V4L2_BUF_FLAG_ERROR); its bytes are withheld whole, never decoded.
    BufferError,
    /// Frames missing from the V4L2 sequence numbers (the receiver started them but never delivered them).
    SequenceGap,
    /// Frames missing from the driver timestamps (a gap of two or more frame periods while the sequence numbers
    /// stayed contiguous: the receiver dropped them without counting).
    FrameGap,
    /// Sensor time skipped past its TIME_HIGH period with no receiver witness (no sequence gap, host timestamp gap
    /// or dropped buffer explains it): sensor data is missing, and where it was lost is not known. Events unknown.
    SensorTimeHole,
    /// A bounded queue was full.
    QueueOverflow,
    /// A packet or chunk of a container file (AEDAT4, HDF5) that failed to read, decompress or verify, or that the
    /// file's own index marks as unusable (an AEDAT4 table entry without timestamps, which dv-processing skips).
    CorruptPacket,
    /// Removed on purpose by a filter.
    IntentionalFilter,
    /// Outside the representation's time window.
    OutsideTimeWindow,
    /// A counter that should have explained the loss could not be read, or cannot exclude a loss.
    Unknown,
    /// The capture source failed mid-run: nothing after the failure was acquired.
    SourceError,
    /// Writing the recording failed: bytes from the failure on are not in the file.
    WriteError,
    /// A buffer whose reported length (V4L2 `bytesused`) disagrees with the bytes delivered; the excess is unknown.
    InvalidLength,
    /// A frame boundary the receiver cannot vouch for (a doubted host step, or the first boundary of a source that
    /// declares no startup guarantee): frames may be missing there with no witness counting them. `frames` counts
    /// boundaries; events unknown.
    CoverageGap,
    /// Explicitly declared initial coverage gap, temporally bounded by its witness's observed increasing host
    /// interval. `frames` counts boundaries; the event population remains unknown, without a finite upper bound.
    DeclaredStartupGap,
    /// Withheld stopping-tail bytes proven to contain no event. Events are exactly zero.
    VerifiedEmptyTail,
    /// Same-source event time decreased where the format supplies no wrap or reset witness. Events remain
    /// delivered; their ordering is inconsistent, but no exact lost-event population is established.
    TimestampRegression,
    /// A non-event column the caller asked a text reader to drop: `words` counts its rows, `bytes` its discarded
    /// value bytes. Events are exactly zero; the column is named by its [`crate::Declaration::DroppedColumn`].
    DroppedColumn,
}

impl Cause {
    /// Whether the cause witnesses data that never reached the host (a receiver, link or sensor loss), as opposed to
    /// data that arrived and was set aside. Two such witnesses with no shared correlation domain may be one loss.
    pub const fn missing_data(self) -> bool {
        matches!(
            self,
            Cause::ReceiverDiscard
                | Cause::MissingFrameMarker
                | Cause::MarkerMidFrame
                | Cause::MarkerUnresolved
                | Cause::BufferError
                | Cause::SequenceGap
                | Cause::FrameGap
                | Cause::SensorTimeHole
                | Cause::Unknown
                | Cause::CoverageGap
                | Cause::DeclaredStartupGap
        )
    }
}

/// Fixed counters every decoder keeps (allocation-free). Field meanings are the same for every format.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct DecodeCounters {
    /// Bytes handed to `decode`.
    pub bytes_in: u64,
    /// Words dropped for want of a time reference (before the first TIME_HIGH, or after a declared gap before the
    /// next), and the CD events they held (exact for EVT 2.0 / 2.1; a lower bound for EVT 3.0, whose vectors depend
    /// on state that was never set).
    pub words_before_base: u64,
    pub events_before_base: u64,
    /// Words of reserved or unsupported types.
    pub reserved_words: u64,
    /// CD words (EVT 2.x) or EVT 3.0 rows outside the geometry, and their events.
    pub out_of_range_words: u64,
    pub out_of_range_events: u64,
    /// EVT 3.0 vectors dropped for an invalid base, and their events.
    pub invalid_vector_words: u64,
    pub invalid_vector_events: u64,
    pub cut_vector_bits: u64,
    /// EVT 3.0 exposure-measurement events skipped.
    pub unsupported_class_events: u64,
    /// Bytes left at end of stream by `finish` (partial word or incomplete group), or carried from `decode` and
    /// discarded by a frame decode.
    pub truncated_bytes: u64,
    /// EVT 3.0 only: words of vendor events (OTHERS) whose CONTINUED_12, CONTINUED_12, CONTINUED_4 payload was cut
    /// by another word, the OTHERS word included; decoding resumed at that word. Reported as a truncated group.
    pub malformed_continuation_words: u64,
    pub truncated_events_max: u64,
    /// TIME_HIGH that went backwards without a wrap (an anomaly, not a loss).
    pub time_high_discrepancies: u64,
    /// EVT 3.0 only: emitted CD timestamps decreased within one source and clock epoch.
    /// LOW updates from different sources, empty vectors and counted wraps do not count.
    pub cd_time_regressions: u64,
    /// Timestamp counter wraps detected.
    pub time_loops: u64,
    /// EVT 2.1 only: TIME_HIGH steps forward by more than its 64 us unit. The sensor emits TIME_HIGH continuously
    /// (every 16 us), so in a live sensor stream a larger step means sensor data is missing (the capture ledger
    /// reports it); encoded files need not repeat TIME_HIGH, so a file's ledger reports each as a hole of unknown
    /// events, never as a loss of 0 or more than 0. `time_high_jump_us` sums the skipped time.
    pub time_high_jumps: u64,
    pub time_high_jump_us: u64,
    /// EVT 3.0 only: single ADDR_X events with x beyond the width, delivered as OpenEB does (an anomaly, not a loss).
    pub x_beyond_width_events: u64,
    /// EVT 2.1 frames only: end-of-frame markers followed by data of the same frame (its first TIME_HIGH continues
    /// the frame's sensor time), so the frame was cut at an OTHERS word that matched the marker mask.
    pub marker_mid_frame: u64,
    /// EVT 2.1 frames only: end-of-frame markers followed by data that may be the frame's cut rest or stale data,
    /// and the bytes of that undecided extent.
    pub marker_unresolved: u64,
    pub marker_unresolved_bytes: u64,
    /// EVT 2.1 only: the part of `time_high_jumps` / `time_high_jump_us` found at the first TIME_HIGH after a gap or a
    /// possible gap, where the decoder regains its time reference. Only such a hole can witness data lost at the gap;
    /// a later one is a later loss.
    pub resync_jumps: u64,
    pub resync_jump_us: u64,
}

impl DecodeCounters {
    /// Calls `f(cause, words, bytes, events)` for every nonzero loss, in a fixed order.
    pub fn losses(&self, evt3: bool, mut f: impl FnMut(Cause, u64, u64, Count)) {
        if self.words_before_base > 0 {
            let c = if evt3 { Count::at_least(Unit::Events, self.events_before_base) } else { Count::exact(Unit::Events, self.events_before_base) };
            f(Cause::BeforeTimeBase, self.words_before_base, 0, c);
        }
        if self.reserved_words > 0 {
            f(Cause::ReservedWord, self.reserved_words, 0, Count::at_least(Unit::Events, 0));
        }
        if self.out_of_range_words > 0 || self.out_of_range_events > 0 {
            f(Cause::OutOfGeometry, self.out_of_range_words, 0, Count::exact(Unit::Events, self.out_of_range_events));
        }
        if self.invalid_vector_words > 0 || self.invalid_vector_events > 0 {
            let hi = self.invalid_vector_events.saturating_add(self.cut_vector_bits);
            let events = Count::between(Unit::Events, 0, hi).unwrap_or(Count::at_least(Unit::Events, 0));
            f(Cause::InvalidVectorBase, self.invalid_vector_words, 0, events);
        }
        if self.unsupported_class_events > 0 {
            f(Cause::UnsupportedEventClass, 0, 0, Count::exact(Unit::Events, self.unsupported_class_events));
        }
        if self.truncated_bytes > 0 || self.malformed_continuation_words > 0 {
            let events = match self.truncated_events_max { 0 => None, hi => Count::between(Unit::Events, 0, hi) };
            f(Cause::TruncatedStream, self.malformed_continuation_words, self.truncated_bytes, events.unwrap_or(Count::at_least(Unit::Events, 0)));
        }
        if self.marker_mid_frame > 0 {
            f(Cause::MarkerMidFrame, 0, 0, Count::at_least(Unit::Events, 0));
        }
        if self.marker_unresolved > 0 {
            f(Cause::MarkerUnresolved, 0, self.marker_unresolved_bytes, Count::at_least(Unit::Events, 0));
        }
    }

    pub fn truncate(&mut self, bytes: u64, word_bytes: u64, events_per_word: u64) {
        self.truncated_bytes = self.truncated_bytes.saturating_add(bytes);
        self.truncated_events_max = self.truncated_events_max.saturating_add(bytes.div_ceil(word_bytes).saturating_mul(events_per_word));
    }

    /// Adds `o`'s counters to these (saturating): the counters of two decoder lifetimes of one stream.
    pub fn add(&mut self, o: &DecodeCounters) {
        // exhaustive, so a new counter cannot be left out
        let DecodeCounters {
            bytes_in,
            words_before_base,
            events_before_base,
            reserved_words,
            out_of_range_words,
            out_of_range_events,
            invalid_vector_words,
            invalid_vector_events,
            cut_vector_bits,
            unsupported_class_events,
            truncated_bytes,
            malformed_continuation_words,
            truncated_events_max,
            time_high_discrepancies,
            cd_time_regressions,
            time_loops,
            time_high_jumps,
            time_high_jump_us,
            x_beyond_width_events,
            marker_mid_frame,
            marker_unresolved,
            marker_unresolved_bytes,
            resync_jumps,
            resync_jump_us,
        } = *o;
        for (a, b) in [
            (&mut self.bytes_in, bytes_in),
            (&mut self.words_before_base, words_before_base),
            (&mut self.events_before_base, events_before_base),
            (&mut self.reserved_words, reserved_words),
            (&mut self.out_of_range_words, out_of_range_words),
            (&mut self.out_of_range_events, out_of_range_events),
            (&mut self.invalid_vector_words, invalid_vector_words),
            (&mut self.invalid_vector_events, invalid_vector_events),
            (&mut self.cut_vector_bits, cut_vector_bits),
            (&mut self.unsupported_class_events, unsupported_class_events),
            (&mut self.truncated_bytes, truncated_bytes),
            (&mut self.malformed_continuation_words, malformed_continuation_words),
            (&mut self.truncated_events_max, truncated_events_max),
            (&mut self.time_high_discrepancies, time_high_discrepancies),
            (&mut self.cd_time_regressions, cd_time_regressions),
            (&mut self.time_loops, time_loops),
            (&mut self.time_high_jumps, time_high_jumps),
            (&mut self.time_high_jump_us, time_high_jump_us),
            (&mut self.x_beyond_width_events, x_beyond_width_events),
            (&mut self.marker_mid_frame, marker_mid_frame),
            (&mut self.marker_unresolved, marker_unresolved),
            (&mut self.marker_unresolved_bytes, marker_unresolved_bytes),
            (&mut self.resync_jumps, resync_jumps),
            (&mut self.resync_jump_us, resync_jump_us),
        ] {
            *a = a.saturating_add(b);
        }
    }

    /// Events this decoder knows exactly that it dropped.
    pub fn exact_events_lost(&self) -> u64 {
        self.events_before_base + self.out_of_range_events + self.invalid_vector_events + self.unsupported_class_events
    }
}

#[cfg(test)]
mod vector_base_bound {
    use super::*;

    #[test]
    fn mask_bits_of_a_vector_without_a_valid_base_are_at_most_its_events_never_at_least() {
        let mut c = DecodeCounters::default();
        c.invalid_vector_words = 3;
        c.invalid_vector_events = 30;
        c.cut_vector_bits = 8;
        let mut got = None;
        c.losses(true, |cause, words, _, events| {
            if cause == Cause::InvalidVectorBase {
                got = Some((words, events.lo(), events.hi()));
            }
        });
        assert_eq!(got, Some((3, 0, Some(38))), "A_MISREAD_VECTOR_WORD_MAY_HOLD_NO_EVENT");
    }
}
