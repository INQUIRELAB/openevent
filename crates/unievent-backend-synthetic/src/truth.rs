//! What a synthetic run must carry, from the options and the harness's ledger: the generator stream as the options
//! document it (xorshift64 13/7/17, each kept event drawing one number: x, y, polarity, tick in the window), the
//! configuration model of [`crate::Faults::config`], and the windows read, never the run's records. A request the
//! source accepted with `at` windows read starts its transaction in window `at` and takes effect from window `at + 1`;
//! one with no window left to start in fails having written nothing. The code shares nothing with the source but its
//! public constants and the EVT 2.1 encoder of `unievent_evt`; `source_harness.rs` pins its output to a fixture.

use crate::{Options, DROPPED, RATE, SIZE};
use unievent_backend::harness::{Expected, Request, Truth};
use unievent_contract::ConfigOutcome::{self, Committed, EffectiveUnknown, Failed, PartiallyApplied};
use unievent_core::{ClockEpoch, EventCD, Geometry, Sink, Timestamp};
use unievent_evt::encode::encode_evt21;
use unievent_evt::{Decoder, Evt21Decoder, TimeBase, WordOrder};
use unievent_stream::EventBatch;

/// Independent expected bytes, events, rate outcomes, drop counters and terminal claim for a run.
/// Computed drops require an uncertain End with zero additional suffix losses; their cumulative
/// counter accounts for the drops once. With no drops, the default expectation remains Complete.
///
/// Use this with `unievent_backend::harness::Truth`. Options must satisfy
/// [`crate::Synthetic::new`]'s validation and arithmetic preconditions; construction
/// here does not validate them. In particular, zero window duration or a zero drop
/// divisor can panic when expectations are generated.
///
/// `Truth::expect` interprets units as windows read. It returns an error when an
/// explicit count exceeds the configured windows, when an implicit full run
/// exceeds `1 << 20` windows, for an unknown facility or a rate payload other than
/// four bytes, or if event-batch construction or EVT encoding fails. It assumes
/// the request ledger contains accepted requests; it does not recheck rate bounds
/// or request ordering. Expectations allocate in proportion to the selected run.
///
/// ```
/// use unievent_backend::harness::Truth;
/// use unievent_backend_synthetic::{GroundTruth, Options};
/// let truth = GroundTruth(Options { windows: 1, rate: 4, ..Options::default() });
/// let expected = truth.expect(None, &[]).unwrap();
/// assert_eq!(expected.decoded.len(), 4);
/// assert_eq!(expected.counters.len(), 1);
/// ```
pub struct GroundTruth(
    /// Options for the source under test, including its initial rate and faults.
    /// Deliberate lies are ignored so they can be detected by comparison.
    pub Options
);

/// The generator stream and its drop count.
struct Stream {
    state: u64,
    made: u64,
    dropped: u64,
}

impl Stream {
    fn draw(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }

    /// Window `w` at `rate` events, the planted drops left out, sorted by tick (stable).
    fn window(&mut self, o: &Options, w: u64, rate: u32) -> Vec<EventCD> {
        let first = match o.reset_at {
            Some(r) if w >= r => (w - r) * o.window,
            _ => w * o.window,
        };
        let mut out = Vec::new();
        for _ in 0..rate {
            self.made += 1;
            if o.faults.drop_every.is_some_and(|k| self.made % k as u64 == 0) {
                self.dropped += 1;
                continue;
            }
            let r = self.draw();
            let (x, y) = ((r % SIZE as u64) as u16, ((r >> 16) % SIZE as u64) as u16);
            out.push(EventCD { x, y, p: ((r >> 32) & 1) as i16, t: (first + (r >> 40) % o.window) as i64 });
        }
        out.sort_by_key(|e| e.t);
        out
    }
}

/// The rate in effect after a change from `old` to `req` concluding `outcome`, and the effective value reported.
fn concluded(outcome: ConfigOutcome, old: u32, req: u32) -> (u32, Vec<u8>) {
    match outcome {
        Committed => (req, req.to_le_bytes().to_vec()),
        PartiallyApplied => (old / 2 + req / 2, (old / 2 + req / 2).to_le_bytes().to_vec()),
        Failed => (old, old.to_le_bytes().to_vec()),
        EffectiveUnknown => (req, Vec::new()),
    }
}

impl Truth for GroundTruth {
    fn expect(&self, units: Option<u64>, requests: &[Request]) -> Result<Expected, String> {
        let o = &self.0;
        let windows = match units {
            Some(n) if n <= o.windows => n,
            Some(n) => return Err(format!("{n} windows read of {} configured", o.windows)),
            None if o.windows <= 1 << 20 => o.windows,
            None => return Err("a source of unbounded windows never ends on its own".into()),
        };
        let mut want = Expected { configs: vec![(Committed, o.rate.to_le_bytes().to_vec())], ..Expected::default() };
        let (mut rate, mut changes) = (o.rate, Vec::new());
        for r in requests {
            let req = match (r.facility, <[u8; 4]>::try_from(&r.value[..])) {
                (RATE, Ok(v)) => u32::from_le_bytes(v),
                _ => return Err(format!("request {:?} = {:?}", r.facility, r.value)),
            };
            let outcome = if r.at < windows { o.faults.config.unwrap_or(Committed) } else { Failed };
            let (next, effective) = concluded(outcome, rate, req);
            want.configs.push((outcome, effective));
            changes.push((r.at + 1, next));
            rate = next;
        }
        let mut s = Stream { state: o.seed | 1, made: 0, dropped: 0 };
        let mut rate = o.rate;
        for w in 0..windows {
            rate = changes.iter().rev().find(|&&(from, _)| from <= w).map_or(rate, |&(_, r)| r);
            let events = s.window(o, w, rate);
            if !events.is_empty() {
                let batch = EventBatch::from_columns(
                    events.iter().map(|e| e.x).collect(),
                    events.iter().map(|e| e.y).collect(),
                    events.iter().map(|e| e.t).collect(),
                    events.iter().map(|e| e.p as u8).collect(),
                    Geometry::new(SIZE, SIZE),
                )
                .map_err(|e| format!("window {w}: {e:?}"))?;
                want.bytes.extend(encode_evt21(&batch.as_slice(), WordOrder::Native).map_err(|e| format!("window {w}: {e:?}"))?);
            }
            want.decoded.extend(events);
        }
        want.ticks = word_ticks(&want.bytes);
        want.counters = vec![(DROPPED, s.dropped)];
        want.tail = (s.dropped > 0).then_some(unievent_contract::Tail::Uncertain(unievent_core::count::Count::exact(unievent_core::Unit::Events, 0)));
        Ok(want)
    }
}

/// `(offset, tick)` of every event and trigger in EVT 2.1 `bytes`, decoded from byte 0.
fn word_ticks(bytes: &[u8]) -> Vec<(u64, u64)> {
    struct Ticks(Vec<u64>);
    impl Sink for Ticks {
        fn cd_vector(&mut self, _x0: u16, _y: u16, _p: u8, t: Timestamp, _mask: u32) {
            self.0.push(t as u64);
        }
        fn trigger(&mut self, t: Timestamp, _id: u8, _value: bool) {
            self.0.push(t as u64);
        }
        fn others(&mut self, _: Timestamp, _: u16, _: u32) {}
        fn clock_epoch(&mut self, _: ClockEpoch, _: Timestamp) {}
        fn flush(&mut self) {}
    }
    let mut d = Evt21Decoder::new().with_time_base(TimeBase::Absolute);
    let mut out = Vec::new();
    for (i, word) in bytes.chunks(8).enumerate() {
        let mut s = Ticks(Vec::new());
        d.decode(word, &mut s);
        out.extend(s.0.into_iter().map(|t| (8 * i as u64, t)));
    }
    out
}
