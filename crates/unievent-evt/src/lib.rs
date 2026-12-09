//! Prophesee EVT push decoders. Each decoder takes byte slices of any length: a partial word or an incomplete
//! multi-word group at the end of a slice is carried to the next call, so output never depends on how the stream
//! was chunked. Decoders hold a few dozen bytes of state, allocate nothing, and count every dropped word in
//! [`DecodeCounters`] (see `unievent_evidence`).
//!
//! Clock epochs (I4): a decoder announces its first epoch at its first TIME_HIGH (`Opening::Start`, or
//! `Opening::Restart` when it continues the [`Epochs`] of a decoder it replaces) and opens a new one where TIME_HIGH
//! falls back without a wrap (`Opening::Reset`), so every word it places follows the epoch of its ticks. A wrap is
//! counted inside its epoch. Ticks are microseconds in every epoch.
//!
//! Format sources (public Prophesee documentation, read 2026-10-07):
//! - EVT 2.0: <https://docs.prophesee.ai/stable/data/encoding_formats/evt2.html>
//! - EVT 2.1: <https://docs.prophesee.ai/stable/data/encoding_formats/evt21.html>
//! - EVT 3.0: <https://docs.prophesee.ai/stable/data/encoding_formats/evt3.html>
//!
//! Semantics follow OpenEB's decoders (github.com/prophesee-ai/openeb, commit 9003b54,
//! `hal/cpp/include/metavision/hal/decoders/{evt2,evt21,evt3}/`, Apache-2.0), read for behaviour only; this is
//! independent code. Deliberate differences are listed on each decoder.
#![no_std]

#[cfg(feature = "alloc")]
extern crate alloc;
#[cfg(feature = "std")]
extern crate std;

mod carry;
pub mod evt2;
pub mod evt21;
pub mod evt3;
#[cfg(target_arch = "aarch64")]
pub mod evt3_block;
#[cfg(feature = "std")]
pub mod evt3_exact;
#[cfg(feature = "std")]
pub mod evt3_win;
pub mod evt3_tiles;

#[cfg(feature = "alloc")]
pub mod encode;

pub use evt2::{Evt2Decoder, Evt2Span, Evt2State};
pub use evt21::{valid_len_evt21, Evt21Decoder, FrameEnd, WordOrder};
pub use evt3::Evt3Decoder;
pub use unievent_clock::Epochs;
pub use unievent_core::{Geometry, Sink};
pub use unievent_evidence::DecodeCounters;

use unievent_clock::Opening;
use unievent_core::Timestamp;

#[derive(Clone, Copy, Default)]
struct BlockGate<const UP: u32, const DOWN: u32, const LIMIT: u32> {
    score: u32,
    span: usize,
    plain: usize,
    #[cfg(target_arch = "x86_64")]
    wide: usize,
    #[cfg(target_arch = "x86_64")]
    backoff: usize,
}

impl<const UP: u32, const DOWN: u32, const LIMIT: u32> BlockGate<UP, DOWN, LIMIT> {
    #[inline(always)]
    fn taken(&mut self) {
        self.score = self.score.saturating_sub(DOWN);
    }
    #[inline(always)]
    fn refused(&mut self) -> bool {
        if self.score == 0 {
            self.span = 256;
        }
        self.score += UP;
        if self.score < LIMIT {
            return false;
        }
        self.score = LIMIT / 2;
        self.plain = self.span;
        self.span = (self.span * 2).min(16384);
        true
    }
}

/// EVT ticks are microseconds.
pub const EVT_TICK_HZ: u32 = 1_000_000;

/// Opens the next epoch of `epochs` (a reset, else the decoder's first: a start or a restart) and announces it.
#[cold]
fn open_epoch<S: Sink>(epochs: &mut Epochs, reset: bool, t: Timestamp, sink: &mut S) {
    let opening = match (reset, epochs.last().0) {
        (true, _) => Opening::Reset,
        (false, 0) => Opening::Start,
        (false, _) => Opening::Restart,
    };
    sink.clock_epoch(epochs.open(EVT_TICK_HZ, opening).expect("2^64 clock epochs in one boot"), t);
}

/// The encodings this crate decodes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum EvtFormat {
    Evt2,
    Evt21,
    Evt3,
}

impl EvtFormat {
    /// Name as written in a RAW header `% format` line.
    pub fn header_name(self) -> &'static str {
        match self {
            EvtFormat::Evt2 => "EVT2",
            EvtFormat::Evt21 => "EVT21",
            EvtFormat::Evt3 => "EVT3",
        }
    }
    /// Value of the legacy `% evt` header line.
    pub fn legacy_evt(self) -> &'static str {
        match self {
            EvtFormat::Evt2 => "2.0",
            EvtFormat::Evt21 => "2.1",
            EvtFormat::Evt3 => "3.0",
        }
    }
    pub fn word_bytes(self) -> usize {
        match self {
            EvtFormat::Evt2 => 4,
            EvtFormat::Evt21 => 8,
            EvtFormat::Evt3 => 2,
        }
    }
    pub fn max_events_per_word(self) -> u64 {
        match self {
            EvtFormat::Evt2 => 1,
            EvtFormat::Evt21 => 32,
            EvtFormat::Evt3 => 12,
        }
    }
    pub fn events_in_bytes(self, bytes: u64) -> unievent_core::count::Count {
        let hi = bytes.div_ceil(self.word_bytes() as u64).saturating_mul(self.max_events_per_word());
        unievent_core::count::Count::between(unievent_core::count::Unit::Events, 0, hi).unwrap_or(unievent_core::count::Count::at_least(unievent_core::count::Unit::Events, 0))
    }
}

/// Time origin of decoded timestamps.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TimeBase {
    /// Subtract the stream's first TIME_HIGH (OpenEB's default for files and cameras).
    #[default]
    FirstTimeHigh,
    /// Sensor time as encoded (plus counted wraps).
    Absolute,
}

/// What every decoder offers.
pub trait Decoder {
    /// Decode a slice of the byte stream; the sink is flushed before this returns.
    fn decode<S: Sink>(&mut self, bytes: &[u8], sink: &mut S);
    /// End of stream: bytes still held (a partial word or incomplete group) are recorded as truncated.
    fn finish<S: Sink>(&mut self, sink: &mut S);
    fn counters(&self) -> &DecodeCounters;
    /// Bytes held for the next call.
    fn pending_bytes(&self) -> usize;
    /// The time subtracted from every timestamp (sensor microseconds), once known.
    fn time_shift(&self) -> Option<u64>;
    fn format(&self) -> EvtFormat;
    /// The clock epochs opened so far; a decoder that replaces this one continues them (`with_epochs`).
    fn epochs(&self) -> &Epochs;
}

/// One decoder for any supported format, chosen at run time (e.g. from a RAW header).
#[derive(Clone, Debug)]
pub enum AnyDecoder {
    Evt2(Evt2Decoder),
    Evt21(Evt21Decoder),
    Evt3(Evt3Decoder),
}

impl AnyDecoder {
    pub fn prefix(&self) -> Option<(u64, u64)> {
        match self {
            AnyDecoder::Evt2(d) => d.prefix(),
            AnyDecoder::Evt21(d) => d.prefix(),
            AnyDecoder::Evt3(d) => d.prefix(),
        }
    }
    pub fn prefix_orphaned(&self) -> bool {
        match self {
            AnyDecoder::Evt3(d) => d.prefix_orphaned(),
            _ => false,
        }
    }
    pub fn new(format: EvtFormat, geometry: Option<Geometry>, order: WordOrder, time_base: TimeBase) -> Self {
        match format {
            EvtFormat::Evt2 => {
                let mut d = Evt2Decoder::new().with_time_base(time_base);
                if let Some(g) = geometry {
                    d = d.with_geometry(g);
                }
                AnyDecoder::Evt2(d)
            }
            EvtFormat::Evt21 => {
                let mut d = Evt21Decoder::new().with_word_order(order).with_time_base(time_base);
                if let Some(g) = geometry {
                    d = d.with_geometry(g.width, g.height);
                }
                AnyDecoder::Evt21(d)
            }
            EvtFormat::Evt3 => AnyDecoder::Evt3(Evt3Decoder::new(geometry.unwrap_or(Geometry::MAX_EVT)).with_time_base(time_base)),
        }
    }
    /// Continues the epochs of the decoder this one replaces: its first epoch opens as a restart.
    pub fn with_epochs(self, epochs: Epochs) -> Self {
        match self {
            AnyDecoder::Evt2(d) => AnyDecoder::Evt2(d.with_epochs(epochs)),
            AnyDecoder::Evt21(d) => AnyDecoder::Evt21(d.with_epochs(epochs)),
            AnyDecoder::Evt3(d) => AnyDecoder::Evt3(d.with_epochs(epochs)),
        }
    }
}

impl Decoder for AnyDecoder {
    #[inline]
    fn decode<S: Sink>(&mut self, bytes: &[u8], sink: &mut S) {
        match self {
            AnyDecoder::Evt2(d) => d.decode(bytes, sink),
            AnyDecoder::Evt21(d) => d.decode(bytes, sink),
            AnyDecoder::Evt3(d) => d.decode(bytes, sink),
        }
    }
    fn finish<S: Sink>(&mut self, sink: &mut S) {
        match self {
            AnyDecoder::Evt2(d) => d.finish(sink),
            AnyDecoder::Evt21(d) => d.finish(sink),
            AnyDecoder::Evt3(d) => d.finish(sink),
        }
    }
    fn counters(&self) -> &DecodeCounters {
        match self {
            AnyDecoder::Evt2(d) => d.counters(),
            AnyDecoder::Evt21(d) => d.counters(),
            AnyDecoder::Evt3(d) => d.counters(),
        }
    }
    fn pending_bytes(&self) -> usize {
        match self {
            AnyDecoder::Evt2(d) => d.pending_bytes(),
            AnyDecoder::Evt21(d) => d.pending_bytes(),
            AnyDecoder::Evt3(d) => d.pending_bytes(),
        }
    }
    fn time_shift(&self) -> Option<u64> {
        match self {
            AnyDecoder::Evt2(d) => d.time_shift(),
            AnyDecoder::Evt21(d) => d.time_shift(),
            AnyDecoder::Evt3(d) => d.time_shift(),
        }
    }
    fn format(&self) -> EvtFormat {
        match self {
            AnyDecoder::Evt2(_) => EvtFormat::Evt2,
            AnyDecoder::Evt21(_) => EvtFormat::Evt21,
            AnyDecoder::Evt3(_) => EvtFormat::Evt3,
        }
    }
    fn epochs(&self) -> &Epochs {
        match self {
            AnyDecoder::Evt2(d) => d.epochs(),
            AnyDecoder::Evt21(d) => d.epochs(),
            AnyDecoder::Evt3(d) => d.epochs(),
        }
    }
}
