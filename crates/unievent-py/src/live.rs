//! Live capture through the session: `Camera` (the GenX320 on V4L2) and `replay` (a recorded EVT 2.1 file through
//! the very same session, backend and decoder, paced by the recording's event times divided by speed, with planted faults on request). Both give
//! the same `EventStream`.
//!
//! The capture thread, admission, the lane and the backend's accounting are the SDK's own; this file only turns the
//! lane's packets into decode chunks the way `event_vision_sdk capture` does (a decoder kept in step with the capture's by
//! `Follow` at every gap) and builds the ledger from the backend's accounting when the session ends. No receiver
//! counters are read (that needs root or a helper that calls `sudo`), and the ledger says so.

pub use imp::register;

#[path = "live_capacity.rs"]
mod capacity;

mod imp {
    use crate::buf::{ChunkData, Layout, Vecs};
    use crate::ledger::PyLedger;
    use crate::reader::{read_err, EventStream};
    use crate::sinks::{AosOut, OutSink, SoaOut, Trig};
    use crate::slicer::Plan;
    use crate::source::ChunkSource;
    use pyo3::exceptions::{PyNotImplementedError, PyRuntimeError, PyValueError};
    use pyo3::prelude::*;
    use pyo3::types::PyDict;
    use std::collections::VecDeque;
    use std::fs::File;
    use std::io::{self, BufReader, BufWriter, Read, Seek, Write};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex, OnceLock};
    use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
    use unievent_backend::harness::{Delivered, Stimulus};
    use unievent_backend::{Backend, ConfigError, Control};
    use unievent_backend_genx320::device::Ops;
    use unievent_backend_genx320::fake::{FakeDevice, FakeFaults, Recorded};
    #[cfg(target_os = "linux")]
    use unievent_backend_genx320::v4l2::{I2c, V4l2Device, I2C_BUS};
    use unievent_backend_genx320::{Accounts, Follow, Genx320, LedgerMutex, Options};
    #[cfg(target_os = "linux")]
    use unievent_backend_genx320::heap_path;
    use unievent_capture::replay::{frame_cuts, EOF_MARKER, PERIOD_US};
    use unievent_capture::{add_csi2, build_ledger, Csi2Read, Csi2Reads, FrameMeta, SourceGuarantees, GENX320};
    use unievent_contract::Record;
    use unievent_core::count::Count;
    use unievent_core::Unit;
    use unievent_evidence::{Cause, LossLedger, Stage, LossRecord, Spans, Scoped, BranchId};
    use unievent_core::ids::{StreamId, BootId};
    use unievent_evt::{Decoder, Evt21Decoder, TimeBase};
    use unievent_raw::{FormatSpec, RawHeader};
    use unievent_session::{Builder, Health, Item, Lane, LostBy, Policy, Reason, RecvError, Room, Session, Subscription, Tail};

    const GEOMETRY: (u16, u16) = (GENX320.width, GENX320.height);

    #[derive(Clone, Copy)]
    struct View {
        geometry: (u16, u16),
        time_base: TimeBase,
        receiver: bool,
    }
    const GENX: View = View { geometry: GEOMETRY, time_base: TimeBase::FirstTimeHigh, receiver: true };
    /// Events per chunk handed up, and the longest a partial chunk is held: its age, counted from when its first event
    /// was decoded, not the time since the last event arrived.
    const CHUNK_EVENTS: usize = 4096;
    const MAX_WAIT: Duration = Duration::from_millis(20);

    /// Finite replay fixtures share one clock across pacing, session deadlines and stop.
    /// Production and hardware capture keep the real clock and real sleeps.
    #[derive(Clone, Default)]
    struct Time {
        #[cfg(feature = "test-seams")]
        logical: Option<Arc<Mutex<Instant>>>,
    }

    impl Time {
        fn replay() -> Self {
            #[cfg(feature = "test-seams")]
            { Self { logical: Some(Arc::new(Mutex::new(Instant::now()))) } }
            #[cfg(not(feature = "test-seams"))]
            { Self::default() }
        }
        fn now(&self) -> Instant {
            #[cfg(feature = "test-seams")]
            if let Some(now) = &self.logical { return *now.lock().unwrap_or_else(|e| e.into_inner()); }
            Instant::now()
        }
        fn sleep(&self, duration: Duration) {
            #[cfg(feature = "test-seams")]
            if let Some(now) = &self.logical {
                *now.lock().unwrap_or_else(|e| e.into_inner()) += duration;
                return;
            }
            std::thread::sleep(duration);
        }
        #[cfg(feature = "test-seams")]
        fn install(&self, builder: &mut Builder) {
            if self.logical.is_some() {
                let time = self.clone();
                builder.clock(Arc::new(move || time.now()));
            }
        }
    }

    enum Pump {
        Chunk(ChunkData),
        Idle,
        End,
    }

    struct Inner<O: OutSink> {
        lane: Subscription,
        decoder: Evt21Decoder,
        follow: Follow,
        out: O,
        writer: Option<BufWriter<File>>,
        werr: Option<io::Error>,
        unwritten: u64,
        accounts: Arc<LedgerMutex<Option<Accounts>>>,
        session: Arc<Mutex<Option<Session>>>,
        pending: VecDeque<ChunkData>,
        ended: Option<Reason>,
        done: bool,
        frames: u64,
        lost: u64,
        lane_gaps: Vec<(u64, u64, u64)>,
        uncertain_after: Option<u64>,
        ledger: Option<LossLedger>,
        health: Option<Health>,
        clean: bool,
        ledger_clean: bool,
        trig: Vec<Trig>,
        first_event_at: Option<Instant>,
        csi2_note: String,
        receiver: bool,
    }

    impl<O: OutSink> Inner<O> {
        fn take_chunk(&mut self) -> ChunkData {
            self.first_event_at = None;
            self.trig.extend(self.out.drain_triggers());
            self.out.take(CHUNK_EVENTS + CHUNK_EVENTS / 4)
        }

        /// The next decoded chunk: one already held back, else whatever the lane gives next.
        fn pump(&mut self, timeout: Duration) -> Pump {
            if let Some(c) = self.pending.pop_front() {
                return Pump::Chunk(c);
            }
            self.advance(timeout)
        }

        /// Takes at most one item off the lane, whatever chunks are held back.
        fn advance(&mut self, timeout: Duration) -> Pump {
            if self.done {
                return if self.out.count() > 0 { Pump::Chunk(self.take_chunk()) } else { Pump::End };
            }
            // An expired partial chunk goes before another item is received: queued packets never keep it waiting.
            let held = self.first_event_at.filter(|_| self.out.count() > 0).map(|t| t.elapsed());
            if held.is_some_and(|h| h >= MAX_WAIT) {
                return Pump::Chunk(self.take_chunk());
            }
            let item = match self.lane.recv(lane_wait(timeout, held)) {
                Ok(it) => it,
                Err(RecvError::Timeout) => {
                    if self.out.count() > 0 && self.first_event_at.is_some_and(|t| t.elapsed() >= MAX_WAIT) {
                        return Pump::Chunk(self.take_chunk());
                    }
                    return Pump::Idle;
                }
                // Closed, or any reason added later: the lane is over.
                Err(_) => {
                    self.finalize();
                    return Pump::Idle;
                }
            };
            match item {
                Item::Packet(d) => {
                    let (decoder, follow, out, writer, werr, unwritten) = (&mut self.decoder, &mut self.follow, &mut self.out, &mut self.writer, &mut self.werr, &mut self.unwritten);
                    let mut frame = false;
                    d.with(|p| {
                        follow.before(&p, decoder);
                        let Record::RawPacket(bytes) = p.record else { return };
                        frame = true;
                        decoder.decode(bytes, out);
                        match (writer.as_mut(), &*werr) {
                            (Some(w), None) => {
                                if let Err(e) = w.write_all(bytes) {
                                    *unwritten += bytes.len() as u64;
                                    *werr = Some(e);
                                }
                            }
                            (Some(_), Some(_)) => *unwritten += bytes.len() as u64,
                            (None, _) => {}
                        }
                    });
                    self.frames += frame as u64;
                    if self.out.count() > 0 && self.first_event_at.is_none() {
                        self.first_event_at = Some(Instant::now());
                    }
                    if self.out.count() >= CHUNK_EVENTS {
                        return Pump::Chunk(self.take_chunk());
                    }
                    Pump::Idle
                }
                Item::Lost { first, last, by } => {
                    self.lost += last - first + 1;
                    if by == LostBy::Lane {
                        self.lane_gaps.push((first, last, last - first + 1));
                    }
                    self.decoder.gap();
                    Pump::Idle
                }
                Item::Skipped { first, last, lost } => {
                    self.lost += lost;
                    if lost > 0 {
                        self.lane_gaps.push((first, last, lost));
                        self.decoder.gap();
                    }
                    Pump::Idle
                }
                Item::Uncertain { after } => {
                    self.uncertain_after = Some(after);
                    self.decoder.gap();
                    Pump::Idle
                }
                Item::Ended(why) => {
                    self.ended = Some(why);
                    self.finalize();
                    Pump::Idle
                }
            }
        }

        /// The lane ended: finish the session, collect the backend's accounting and build the ledger.
        fn finalize(&mut self) {
            if self.done {
                return;
            }
            self.done = true;
            self.out.flush();
            if self.out.count() > 0 {
                let c = self.take_chunk();
                self.pending.push_back(c);
            }
            let session = self.session.lock().unwrap_or_else(|e| e.into_inner()).take();
            self.health = session.and_then(|s| s.finish(Duration::from_secs(5)).ok());
            let acc = self.accounts.lock().unwrap_or_else(|e| e.into_inner()).take();
            let Some(acc) = acc else {
                let mut l = LossLedger::new();
                l.record(Stage::Capture, Cause::Unknown, 0, 0, Count::at_least(Unit::Events, 0), None);
                self.add_lane_losses(&mut l);
                self.ledger = Some(l);
                return;
            };
            let (decoder_acc, mut acct) = (acc.decoder, acc.acct);
            if let Some(w) = self.writer.as_mut() {
                if self.werr.is_none() {
                    if let Err(e) = w.flush() {
                        self.unwritten += w.buffer().len() as u64;
                        self.werr = Some(e);
                    }
                }
                if let Some(e) = &self.werr {
                    acct.record_write_failure(e, self.unwritten);
                }
            }
            self.writer = None;
            let (mut ledger, _timing) = build_ledger(&decoder_acc, &acct);
            self.add_lane_losses(&mut ledger);
            if self.receiver {
                // no receiver counters are read here (no sudo, no debugfs): the ledger says so, as `--csi2-regs none` does
                let off = || Csi2Read { at_s: 0.0, snap: Err("not read (csi2_regs=None)".to_string()) };
                let reads = Csi2Reads { pre: off(), on: off(), first: off(), mid: Vec::new(), last: off(), post: off(), timed: false };
                self.csi2_note = add_csi2(&mut ledger, &reads);
            } else {
                self.csi2_note = "no receiver: a replay".to_string();
            }
            let tail_ok = self.health.as_ref().is_some_and(|h| matches!(h.tail, Tail::Complete { .. })) || (!self.receiver && ledger.is_clean());
            self.clean = self.ended == Some(Reason::SourceEnded) && self.lost == 0 && self.uncertain_after.is_none() && tail_ok && self.werr.is_none() && ledger.events_lost().lo() == 0;
            self.ledger_clean = self.clean && ledger.is_clean();
            self.ledger = Some(ledger);
        }

        fn add_lane_losses(&self, ledger: &mut LossLedger) {
            delivery_losses(ledger, &self.lane_gaps, self.uncertain_after);
        }
    }

    /// How long to wait on the lane: never past the moment a held partial chunk has waited `MAX_WAIT`.
    fn lane_wait(timeout: Duration, held: Option<Duration>) -> Duration {
        held.map_or(timeout, |h| timeout.min(MAX_WAIT.saturating_sub(h)))
    }

    fn delivery_losses(ledger: &mut LossLedger, gaps: &[(u64,u64,u64)], uncertain_after: Option<u64>) {
        // Session sequence numbers count admitted packets, not camera frame counters. A separate branch
        // and scope leave capture losses intact and conservatively possibly overlapping, never exact sums.
        let mut lane = ledger.branch(BranchId(u32::MAX));
        for &(first, last, lost) in gaps {
            if lost == 0 { continue; }
            lane.witness(LossRecord { stage: Stage::Transport, cause: Cause::QueueOverflow,
                frames: 0, packets: lost, words: 0, bytes: 0,
                events: Count::at_least(Unit::Events, 0), first_offset: Some(first) },
                Spans { seq: Some(Scoped { scope: (StreamId(u32::MAX), BootId(1)), start: first, end: last.saturating_add(1) }), ..Spans::default() });
        }
        if let Some(after) = uncertain_after {
            lane.witness(LossRecord { stage: Stage::Transport, cause: Cause::CoverageGap,
                frames: 0, packets: 0, words: 0, bytes: 0,
                events: Count::at_least(Unit::Events, 0), first_offset: Some(after) },
                Spans { seq: Some(Scoped { scope: (StreamId(u32::MAX), BootId(1)), start: after.saturating_add(1), end: u64::MAX }), ..Spans::default() });
        }
        *ledger = lane;
    }

    #[cfg(test)]
    mod delivery_tests {
        use super::*;
        use unievent_capture::FrameSource;

        #[test]
        fn today_live_partial_chunk_wait_is_bounded() {
            let w = Duration::from_millis(50);
            assert_eq!(lane_wait(w, None), w);
            assert_eq!(lane_wait(w, Some(Duration::from_millis(5))), MAX_WAIT - Duration::from_millis(5), "LIVE_PARTIAL_CHUNK_WAIT_MUST_END_AT_MAX_WAIT");
            assert_eq!(lane_wait(w, Some(MAX_WAIT * 2)), Duration::ZERO);
        }
        /// One replay of the fixture through the real session and lane, the capture finished first so every packet is
        /// queued: chunk sizes and the ledger's (stage, cause, events). `aged`: each held chunk is already past
        /// `MAX_WAIT` before every advance.
        fn deliver(aged: bool) -> (Vec<usize>, Vec<String>) {
            let raw = std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/../unievent-backend-genx320/fixtures/hand_wave2_slice.raw")).unwrap();
            let payload = &raw[raw.windows(6).position(|w| w == b"% end
").unwrap() + 6..];
            let mut rs = unievent_capture::replay::ReplaySource::new(payload, 7, 64);
            let mut frames: Vec<Recorded> = Vec::new();
            while let Some(f) = rs.next_frame().unwrap() {
                frames.push((f.data.to_vec(), f.meta));
            }
            let credits = frames.len() + 16;
            let backend = Genx320::new(FakeDevice::new(frames.into(), FakeFaults::default()), Options::default()).unwrap();
            let accounts = backend.accounts();
            let live = start_live::<AosOut, _>(backend, accounts, None, Policy::Required { fail: true }, credits, "expiry test".into(), Time::default(), None, None, GENX).unwrap_or_else(|_| panic!("start"));
            while live.session.lock().unwrap().as_ref().is_some_and(|s| s.health().tail == Tail::Running) {
                std::thread::yield_now();
            }
            let mut inner = live.inner.lock().unwrap();
            let mut sizes = Vec::new();
            loop {
                if aged && inner.out.count() > 0 {
                    inner.first_event_at = Some(Instant::now() - MAX_WAIT);
                }
                match inner.pump(Duration::from_millis(50)) {
                    Pump::Chunk(c) => sizes.push(c.len()),
                    Pump::Idle => {}
                    Pump::End => break,
                }
            }
            let ledger = inner.ledger.clone().unwrap();
            (sizes, ledger.records().iter().map(|r| format!("{:?}/{:?}/{:?}", r.stage, r.cause, r.events)).collect())
        }

        #[test]
        fn today_live_expired_chunk_is_handed_on_before_more_is_received() {
            let (whole, plain) = deliver(false);
            let (parts, aged) = deliver(true);
            assert!(whole.iter().any(|&n| n >= CHUNK_EVENTS), "{whole:?}");
            // 64-word frames carry at most 64 x 32 events: a chunk handed on before another packet is received is no larger.
            assert!(parts.iter().all(|&n| n <= 64 * 32), "LIVE_EXPIRED_CHUNK_MUST_GO_BEFORE_THE_NEXT_ITEM: {:?}", parts.iter().max());
            assert_eq!(parts.iter().sum::<usize>(), whole.iter().sum::<usize>());
            assert_eq!(aged, plain, "the ledger does not depend on how the chunks were cut");
        }

        #[test]
        fn superseded_progress_does_not_inflate_python_packet_losses() {
            let mut ledger = LossLedger::new();
            delivery_losses(&mut ledger, &[(2,8,3), (10,12,0)], None);
            let records = ledger.records();
            assert_eq!(records.len(), 1);
            assert_eq!(records[0].packets, 3);
            let seq = ledger.incidents()[0].witnesses[0].spans.seq.unwrap();
            assert_eq!((seq.start, seq.end), (2,9));
        }

        #[test]
        fn delivery_uncertainty_preserves_capture_identities_and_lower_bound() {
            let mut ledger = LossLedger::new();
            ledger.record(Stage::Capture, Cause::SequenceGap, 0, 0, Count::exact(Unit::Events, 7), None);
            let original = ledger.incidents().to_vec();
            delivery_losses(&mut ledger, &[(2,4,3)], Some(6));
            assert_eq!(&ledger.incidents()[..original.len()], original.as_slice());
            assert_eq!(ledger.events_lost().lo(), 7);
            assert_eq!(ledger.events_lost().hi(), None);
            let records = ledger.records();
            let lost = records.iter().find(|r| r.cause == Cause::QueueOverflow).unwrap();
            assert_eq!(lost.packets, 3);
            let coverage = ledger.incidents().iter().flat_map(|i| &i.witnesses).find(|w| w.record.cause == Cause::CoverageGap).unwrap();
            let seq = coverage.spans.seq.unwrap();
            assert_eq!((seq.start, seq.end), (7,u64::MAX));
        }
    }

    /// What the Python object and its stream share. `O` is the sink layout, fixed at construction.
    struct Live<O: OutSink> {
        time: Time,
        inner: Mutex<Inner<O>>,
        session: Arc<Mutex<Option<Session>>>,
        streaming: AtomicBool,
        t0: Instant,
        label: String,
        control: Arc<dyn Control>,
        geometry: (u16, u16),
        /// A replay's stop flag: once set, its device hands over the next frame without waiting for the schedule.
        stopping: Option<Arc<AtomicBool>>,
    }

    /// The type-erased view `Camera` uses.
    trait LiveDyn: Send + Sync {
        fn geometry(&self) -> (u16, u16);
        fn stop(&self) -> Result<(), String>;
        fn source(self: Arc<Self>) -> Result<Box<dyn ChunkSource>, String>;
        fn ledger(&self) -> Option<LossLedger>;
        fn health(&self) -> Vec<(String, String)>;
        fn clean(&self) -> bool;
        fn ledger_clean(&self) -> bool;
        fn frames(&self) -> u64;
        fn done(&self) -> bool;
        fn configure(&self, facility: &str, value: &[u8]) -> Result<(), ConfigError>;
        #[cfg(feature = "test-seams")]
        fn wait_capture_end(&self);
        #[cfg(feature = "test-seams")]
        fn advance_clock(&self, by: Duration);
    }

    impl<O: OutSink> LiveDyn for Live<O> {
        fn geometry(&self) -> (u16, u16) {
            self.geometry
        }
        #[cfg(feature = "test-seams")]
        fn advance_clock(&self, by: Duration) {
            self.time.sleep(by);
        }
        #[cfg(feature = "test-seams")]
        fn wait_capture_end(&self) {
            loop {
                let running = self.session.lock().unwrap_or_else(|e| e.into_inner()).as_ref()
                    .is_some_and(|s| s.health().tail == Tail::Running);
                if !running { return; }
                std::thread::yield_now();
            }
        }
        fn configure(&self, facility: &str, value: &[u8]) -> Result<(), ConfigError> {
            self.control.configure(facility, value)
        }
        fn stop(&self) -> Result<(), String> {
            if let Some(s) = &self.stopping {
                s.store(true, Ordering::SeqCst);
            }
            if let Some(s) = self.session.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
                s.stop();
            }
            // drain until the lane ends, keeping the decoded chunks for a stream still to be read
            let deadline = self.time.now() + Duration::from_secs(10);
            loop {
                {
                    let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                    if inner.done {
                        return Ok(());
                    }
                    if let Pump::Chunk(c) = inner.advance(Duration::from_millis(20)) {
                        inner.pending.push_back(c);
                    }
                }
                if self.time.now() > deadline {
                    return Err("the session did not end within 10 s of stop()".into());
                }
            }
        }
        fn source(self: Arc<Self>) -> Result<Box<dyn ChunkSource>, String> {
            if self.streaming.swap(true, Ordering::SeqCst) {
                return Err("this session already has a stream: a session has one lane, so one stream".into());
            }
            Ok(Box::new(LiveSrc::<O> { live: self }))
        }
        fn ledger(&self) -> Option<LossLedger> {
            self.inner.lock().unwrap_or_else(|e| e.into_inner()).ledger.clone()
        }
        fn health(&self) -> Vec<(String, String)> {
            let i = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let mut v = vec![
                ("source".to_string(), self.label.clone()),
                ("frames".to_string(), i.frames.to_string()),
                ("lane_lost".to_string(), i.lost.to_string()),
                ("lane_uncertain_after".to_string(), format!("{:?}", i.uncertain_after)),
                ("ended".to_string(), format!("{:?}", i.ended)),
                ("elapsed_s".to_string(), format!("{:.3}", self.t0.elapsed().as_secs_f64())),
                ("clean".to_string(), i.clean.to_string()),
                ("ledger_clean".to_string(), i.ledger_clean.to_string()),
                ("csi2".to_string(), i.csi2_note.clone()),
            ];
            if let Some(h) = &i.health {
                v.push(("tail".into(), format!("{:?}", h.tail)));
                v.push(("stored".into(), format!("{:?}", h.stored)));
                v.push(("source_lost".into(), h.source_lost.to_string()));
                v.push(("admitted".into(), h.admitted.to_string()));
            }
            if let Some(e) = &i.werr {
                v.push(("write_error".into(), e.to_string()));
            }
            v
        }
        fn clean(&self) -> bool {
            self.inner.lock().unwrap_or_else(|e| e.into_inner()).clean
        }
        fn ledger_clean(&self) -> bool {
            self.inner.lock().unwrap_or_else(|e| e.into_inner()).ledger_clean
        }
        fn frames(&self) -> u64 {
            self.inner.lock().unwrap_or_else(|e| e.into_inner()).frames
        }
        fn done(&self) -> bool {
            self.inner.lock().unwrap_or_else(|e| e.into_inner()).done
        }
    }

    struct LiveSrc<O: OutSink> {
        live: Arc<Live<O>>,
    }

    impl<O: OutSink> ChunkSource for LiveSrc<O> {
        fn next(&mut self) -> Result<Option<ChunkData>, String> {
            let mut inner = self.live.inner.lock().unwrap_or_else(|e| e.into_inner());
            match inner.pump(Duration::from_millis(50)) {
                Pump::Chunk(c) => Ok(Some(c)),
                // Once the chunks it delivered are read, a stream whose lane ended for any reason but the source's end or
                // a requested stop raises with the ledger's account: never a quiet end of iteration.
                Pump::End => match &inner.ended {
                    None | Some(Reason::SourceEnded | Reason::Stopped) => Ok(None),
                    Some(why) => Err(cut_short(why, inner.frames, inner.ledger.as_ref())),
                },
                Pump::Idle => Ok(Some(Vecs::new(O::layout(), 0).seal(true, self.live.geometry))),
            }
        }
        fn ledger(&self) -> Option<LossLedger> {
            self.live.inner.lock().unwrap_or_else(|e| e.into_inner()).ledger.clone()
        }
        fn bytes_read(&self) -> u64 {
            0
        }
        fn take_triggers(&mut self) -> Vec<Trig> {
            std::mem::take(&mut self.live.inner.lock().unwrap_or_else(|e| e.into_inner()).trig)
        }
        fn is_live(&self) -> bool {
            true
        }
    }

    fn cut_short(why: &Reason, frames: u64, ledger: Option<&LossLedger>) -> String {
        let because = match why {
            Reason::Full | Reason::ControlOverflow => ", because the loop fell behind a lane with policy 'required'",
            _ => "",
        };
        let records = ledger.map_or_else(|| "not built".to_string(), |l| {
            l.records().iter().map(|r| format!("{:?}/{:?} ({} packets, events {:?})", r.stage, r.cause, r.packets, r.events)).collect::<Vec<_>>().join("; ")
        });
        format!("the live stream was cut short: its lane ended {why:?} after {frames} frames{because}. Ledger: {records}. stop() returns it")
    }

    /// A fake device paced like the sensor: frame `n` is handed over `due[n]` after the first (no wait when `due` is empty).
    struct Paced {
        time: Time,
        inner: FakeDevice,
        t0: Option<Instant>,
        n: u64,
        due: Vec<Duration>,
        /// The lane's room, set once the session subscribed it; `None` when the replay hands frames over as a camera does.
        room: Option<Arc<OnceLock<Room>>>,
        /// The most lane credits one frame takes: its packets, plus one for a heartbeat or clock record beside them.
        frame_packets: usize,
        /// Set by `stop()`: the schedule no longer holds a frame back, so a stop never waits for a slow replay's next frame.
        stopping: Arc<AtomicBool>,
        #[cfg(feature = "test-seams")]
        probe: Option<Arc<crate::test_control::Probe>>,
    }

    /// The replay backend's limits for silence and for startup. A recording never goes silent: every wait in it is the
    /// schedule's (a quiet stretch, a forward time jump, a slow speed) or the loop's (the lane), so neither may end the
    /// source as a device gone. A schedule that would wait longer is refused when the replay opens.
    const REPLAY_LIVENESS: Duration = Duration::from_secs(1 << 32);

    impl Stimulus for Paced {
        type Meta = FrameMeta;
        fn advance(&mut self, deadline: Instant) -> io::Result<Delivered> {
            // A recording can wait: while the lane is half full it hands over nothing, so a slow loop slows the
            // replay instead of overrunning the lane.
            if self.room.as_ref().and_then(|r| r.get()).is_some_and(|r| r.held() > 0 && (r.held() * 2 >= r.credits() || r.held() + self.frame_packets > r.credits())) {
                self.time.sleep(Duration::from_micros(100));
                return Ok(Delivered::Pending);
            }
            #[cfg(feature = "test-seams")]
            let controlled = self.probe.as_ref().is_some_and(|p| {
                p.checkpoint("live.start");
                p.pace(self.due_at())
            });
            #[cfg(not(feature = "test-seams"))]
            let controlled = false;
            if !controlled && !self.due.is_empty() && !self.stopping.load(Ordering::SeqCst) {
                let t0 = *self.t0.get_or_insert_with(|| self.time.now());
                let due = t0 + self.due_at();
                let now = self.time.now();
                if due > now {
                    if due > deadline {
                        self.time.sleep(deadline.saturating_duration_since(now));
                        return Ok(Delivered::Pending);
                    }
                    self.time.sleep(due - now);
                }
            }
            let r = self.inner.advance(deadline)?;
            if matches!(r, Delivered::Unit) {
                self.n += 1;
            }
            Ok(r)
        }
        fn held(&self) -> Option<(&[u8], FrameMeta)> {
            self.inner.held()
        }
    }

    impl Paced {
        fn due_at(&self) -> Duration {
            self.due.get(self.n as usize).or(self.due.last()).copied().unwrap_or_default()
        }
    }

    /// The recording's elapsed time, from a scan of its timestamps (one per word; no event is kept). A backward clock
    /// reset opens a new epoch in the decoder, and the time elapsed so far is kept: the frames after a reset are
    /// scheduled after those before it, never collapsed onto the old deadline.
    #[derive(Default)]
    struct Elapsed {
        done: i64,
        /// The current epoch's first and latest event time.
        epoch: Option<(i64, i64)>,
    }

    impl Elapsed {
        fn us(&self) -> i64 {
            self.done + self.epoch.map_or(0, |(first, last)| last - first)
        }
    }

    impl unievent_core::Sink for Elapsed {
        fn cd_vector(&mut self, _: u16, _: u16, _: u8, t: i64, mask: u32) {
            if mask != 0 {
                let (_, last) = self.epoch.get_or_insert((t, t));
                *last = (*last).max(t);
            }
        }
        fn trigger(&mut self, _: i64, _: u8, _: bool) {}
        fn others(&mut self, _: i64, _: u16, _: u32) {}
        fn clock_epoch(&mut self, _: unievent_core::ClockEpoch, _: i64) {
            self.done = self.us();
            self.epoch = None;
        }
        fn flush(&mut self) {}
    }

    /// A wait of `us` recording microseconds at `speed`, refused when it does not fit a [`Duration`] or passes
    /// [`REPLAY_LIVENESS`].
    fn wait(us: f64, speed: f64) -> Result<Duration, String> {
        Duration::try_from_secs_f64(us / 1e6 / speed).ok().filter(|d| *d <= REPLAY_LIVENESS).ok_or_else(|| too_slow(speed))
    }

    fn too_slow(speed: f64) -> String {
        format!("speed={speed} would make the replay wait more than {} s for a frame; use a larger speed", REPLAY_LIVENESS.as_secs())
    }

    /// How a replay schedules its frames.
    #[derive(Clone, Copy)]
    enum Pacing {
        /// By the recording's event times ([`events_due`]).
        Events,
        /// One frame every `period_us` divided by speed, whatever the frame holds (the cadence before 1560).
        Frames,
    }

    /// Frame `n` due `n` periods of `period_us / speed` after the first, and the end one period after the last.
    fn frame_period_due(frames: usize, period_us: i64, speed: f64) -> Result<Vec<Duration>, String> {
        wait(period_us as f64, speed)?;
        let period = Duration::from_micros((period_us as f64 / speed) as u64);
        (0..=frames).map(|n| u32::try_from(n).ok().and_then(|n| period.checked_mul(n)).filter(|d| *d <= REPLAY_LIVENESS).ok_or_else(|| too_slow(speed))).collect()
    }

    /// When each frame is due after the first: the recording's elapsed time at its last event (`times`, from
    /// [`Elapsed`]), divided by `speed`.
    fn events_due(times: &[i64], speed: f64) -> Result<Vec<Duration>, String> {
        times.iter().map(|&us| wait(us as f64, speed)).collect()
    }

    impl Ops for Paced {
        fn restart(&mut self) -> io::Result<()> {
            self.n = 0;
            self.t0 = None;
            self.inner.restart()
        }
        fn halt(&mut self) {
            self.inner.halt()
        }
        fn now_us(&mut self) -> i64 {
            self.inner.now_us()
        }
        fn read(&mut self, reg: u16) -> io::Result<u32> {
            self.inner.read(reg)
        }
        fn write(&mut self, reg: u16, value: u32) -> io::Result<()> {
            self.inner.write(reg, value)
        }
        fn guarantees(&mut self) -> SourceGuarantees {
            self.inner.guarantees()
        }
    }

    fn policy_of(s: &str) -> PyResult<Policy> {
        match s {
            "required" => Ok(Policy::Required { fail: true }),
            "required_gap" => Ok(Policy::Required { fail: false }),
            "drop_oldest" => Ok(Policy::DropOldest),
            "drop_newest" => Ok(Policy::DropNewest),
            o => Err(PyValueError::new_err(format!("policy must be 'required', 'required_gap', 'drop_oldest' or 'drop_newest', not '{o}'"))),
        }
    }

    fn utc_stamp() -> String {
        let s = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
        let (days, rem) = (s / 86400, s % 86400);
        // civil date from days since 1970-01-01 (Hinnant)
        let z = days as i64 + 719468;
        let era = z.div_euclid(146097);
        let doe = z.rem_euclid(146097);
        let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
        let y = yoe + era * 400;
        let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
        let mp = (5 * doy + 2) / 153;
        let d = doy - (153 * mp + 2) / 5 + 1;
        let m = if mp < 10 { mp + 3 } else { mp - 9 };
        let y = if m <= 2 { y + 1 } else { y };
        format!("{y:04}-{m:02}-{d:02} {:02}:{:02}:{:02}", rem / 3600, rem % 3600 / 60, rem % 60)
    }

    fn open_writer(path: &str, geometry: (u16, u16)) -> Result<BufWriter<File>, String> {
        let mut w = BufWriter::with_capacity(4 << 20, File::create(path).map_err(|e| format!("{path}: {e}"))?);
        write!(
            w,
            "% camera_integrator_name rp1-cfe\n% date {}\n% format EVT21;height={};width={}\n% generation 320.0\n% sensor_name GenX320\n% recorder event_vision_sdk {}\n% end\n",
            utc_stamp(),
            geometry.1,
            geometry.0,
            env!("CARGO_PKG_VERSION")
        )
        .map_err(|e| format!("{path}: {e}"))?;
        Ok(w)
    }

    enum StartError {
        Read(String),
        Write(String),
        Value(String),
    }

    impl From<String> for StartError {
        fn from(error: String) -> Self { Self::Read(error) }
    }

    /// Starts a session over `backend` and wraps its one lane.
    #[allow(clippy::too_many_arguments)]
    fn start<O: OutSink, B: Backend<'static> + Send + 'static>(backend: B, accounts: Arc<LedgerMutex<Option<Accounts>>>, record: Option<&str>, policy: Policy, credits: usize, label: String, time: Time, room: Option<&OnceLock<Room>>, stopping: Option<Arc<AtomicBool>>, view: View) -> Result<Arc<dyn LiveDyn>, StartError> {
        let live: Arc<dyn LiveDyn> = start_live::<O, B>(backend, accounts, record, policy, credits, label, time, room, stopping, view)?;
        Ok(live)
    }

    #[allow(clippy::too_many_arguments)]
    fn start_live<O: OutSink, B: Backend<'static> + Send + 'static>(backend: B, accounts: Arc<LedgerMutex<Option<Accounts>>>, record: Option<&str>, policy: Policy, credits: usize, label: String, time: Time, room: Option<&OnceLock<Room>>, stopping: Option<Arc<AtomicBool>>, view: View) -> Result<Arc<Live<O>>, StartError> {
        let writer = record.map(|p| open_writer(p, view.geometry)).transpose().map_err(StartError::Write)?;
        let control = backend.control();
        let cfg = super::capacity::session_config(credits, Options::default().max_packet as usize)?;
        let mut builder = Builder::new(cfg).map_err(|e| format!("session: {e:?}"))?;
        #[cfg(feature = "test-seams")]
        time.install(&mut builder);
        let lane = builder.subscribe("python", Lane { credits, control: super::capacity::CONTROL, policy }).map_err(|e| format!("session: {e:?}"))?;
        if let Some(r) = room {
            let _ = r.set(lane.room());
        }
        let session = builder.start(backend);
        let cell = Arc::new(Mutex::new(Some(session)));
        let inner = Inner::<O> {
            lane,
            decoder: Evt21Decoder::new().with_geometry(view.geometry.0, view.geometry.1).with_time_base(view.time_base),
            follow: Follow::default(),
            out: O::create(view.geometry, CHUNK_EVENTS + CHUNK_EVENTS / 4),
            writer,
            werr: None,
            unwritten: 0,
            accounts,
            session: cell.clone(),
            pending: VecDeque::new(),
            ended: None,
            done: false,
            frames: 0,
            lost: 0,
            lane_gaps: Vec::new(),
            uncertain_after: None,
            ledger: None,
            health: None,
            clean: false,
            ledger_clean: false,
            trig: Vec::new(),
            first_event_at: None,
            csi2_note: String::new(),
            receiver: view.receiver,
        };
        Ok(Arc::new(Live::<O> { time, inner: Mutex::new(inner), session: cell, streaming: AtomicBool::new(false), t0: Instant::now(), label, control, geometry: view.geometry, stopping }))
    }

    #[cfg(target_os = "linux")]
    fn heap_default() -> Result<String, String> {
        let dev = unievent_profile::genx320();
        unievent_profile::Resolved::defaults(&dev).map(|r| r.v4l2_heap().to_string()).map_err(|e| format!("profile: {e:?}"))
    }

    /// A live source: the GenX320 through the session, or a recorded file through the same session.
    ///
    /// `stream(...)` gives the same iterator as a file (`delta_t`, `n_events`, `layout`); `stop()` ends the
    /// session and returns its `Ledger`, which is clean only when the source ended complete and the lane received
    /// every packet. A session has one lane, so one stream; a second `stream()` raises.
    #[pyclass(frozen, module = "event_vision_sdk.live", name = "Camera")]
    pub struct Camera {
        live: Arc<dyn LiveDyn>,
        layout: Layout,
    }

    fn build_camera(py: Python<'_>, layout: &str, go: impl FnOnce(Layout) -> Result<Arc<dyn LiveDyn>, StartError> + Send) -> PyResult<Camera> {
        let layout = Layout::parse(layout).map_err(PyValueError::new_err)?;
        let live = py.detach(|| go(layout)).map_err(|e| match e {
            StartError::Read(error) => read_err(error),
            StartError::Write(error) => crate::write_error(error),
            StartError::Value(error) => PyValueError::new_err(error),
        })?;
        Ok(Camera { live, layout })
    }

    #[pymethods]
    impl Camera {
        #[cfg(feature = "test-seams")]
        fn _test_wait_capture_end(&self, py: Python<'_>) { py.detach(|| self.live.wait_capture_end()); }
        #[cfg(feature = "test-seams")]
        fn _test_advance_clock(&self, py: Python<'_>, seconds: f64) { py.detach(|| self.live.advance_clock(Duration::from_secs_f64(seconds))); }
        /// Opens `dev`, starts the stream and the session. `record="out.raw"` also writes the sensor words to a RAW
        /// file as they arrive. `i2c="auto"` opens the sensor's register bus and reports any open failure (`None` or `"none"`: never);
        /// `heap` overrides the DMA-BUF heap of the GenX320 profile; `policy` says what the lane does when your loop
        /// falls behind: `"required"` (default) ends the stream loudly, `"required_gap"` records a gap and goes on,
        /// `"drop_oldest"` / `"drop_newest"` keep a viewer live. `csi2_regs` must be `None`: receiver counters are
        /// not read from Python (that needs root), and the ledger says so.
        /// The session pool holds `credits` data packets plus its control records and capture reserve; `nbuf`
        /// separately sets the device buffer request.
        #[new]
        #[pyo3(signature = (dev="/dev/video0", *, nbuf=32, record=None, layout="aos", i2c="auto", heap=None, csi2_regs=None, policy="required", credits=1000))]
        #[allow(clippy::too_many_arguments)]
        fn new(py: Python<'_>, dev: &str, nbuf: u32, record: Option<&str>, layout: &str, i2c: Option<&str>, heap: Option<&str>, csi2_regs: Option<&str>, policy: &str, credits: usize) -> PyResult<Camera> {
            if csi2_regs.is_some() {
                return Err(PyNotImplementedError::new_err("csi2_regs: receiver counters are not read from Python; pass None"));
            }
            if nbuf == 0 || credits == 0 {
                return Err(PyValueError::new_err("nbuf and credits must be positive"));
            }
            #[cfg(not(target_os = "linux"))]
            {
                let _ = (py, dev, record, layout, i2c, heap, policy);
                return Err(PyNotImplementedError::new_err("Camera hardware capture requires Linux; replay is available on every platform"));
            }
            #[cfg(target_os = "linux")]
            {
            let policy = policy_of(policy)?;
            let (dev, record, heap, i2c) = (dev.to_string(), record.map(str::to_string), heap.map(str::to_string), i2c.map(str::to_string));
            build_camera(py, layout, move |layout| {
                let heap = heap_path(&match heap {
                    Some(h) => h,
                    None => heap_default()?,
                });
                let regs = match i2c.as_deref() {
                    None | Some("none") => None,
                    Some("auto") => Some(I2c::open(I2C_BUS).map_err(|e| format!("i2c {I2C_BUS}: {e}"))?),
                    Some(p) => Some(I2c::open(p).map_err(|e| format!("i2c {p}: {e}"))?),
                };
                let device = V4l2Device::open(&dev, nbuf, &heap, regs).map_err(|e| format!("dmabuf stream on {dev} ({heap}): {e}"))?;
                let backend = Genx320::new(device, Options::default()).map_err(|e| format!("backend: {e}"))?;
                let accounts = backend.accounts();
                let label = format!("camera {dev}");
                match layout {
                    Layout::Aos => start::<AosOut, _>(backend, accounts, record.as_deref(), policy, credits, label, Time::default(), None, None, GENX),
                    Layout::Soa => start::<SoaOut, _>(backend, accounts, record.as_deref(), policy, credits, label, Time::default(), None, None, GENX),
                }
            })
            }
        }

        /// Queues one configuration transaction. `value` is the facility's canonical bytes:
        /// `sensor.stc` accepts a UTF-8 mode, `sensor.stc_ms` a u32 little-endian threshold.
        /// Acceptance queues the request; its Config record reports the eventual outcome.
        /// Absent facilities and invalid values raise ValueError; busy or ended sources raise RuntimeError.
        fn configure(&self, facility: &str, value: &[u8]) -> PyResult<()> {
            self.live.configure(facility, value).map_err(|e| match e {
                ConfigError::Absent => PyValueError::new_err(format!("configuration facility {facility:?} is absent")),
                ConfigError::Invalid => PyValueError::new_err(format!("invalid value for configuration facility {facility:?}")),
                ConfigError::Busy => PyRuntimeError::new_err("a configuration transaction is already under way"),
                ConfigError::HistoryFull => PyRuntimeError::new_err("the bounded accepted-configuration history is full; start a new source to accept more requests"),
                ConfigError::Ended => PyRuntimeError::new_err("the source is stopping or has ended"),
                _ => PyRuntimeError::new_err("the configuration request was refused"),
            })
        }

        /// The iterator over the live events: the same modes as `Recording.stream` (`delta_t`, `n_events`, both
        /// or neither), always in this camera's layout. Decoded events are handed on at most 20 ms after the first
        /// of them was decoded (their age, not a silence), so a quiet scene still delivers.
        #[pyo3(signature = (*, delta_t=None, n_events=None, start_ts=None, skip_empty=true, max_gap_windows=1_000_000, max_pending_events=8_000_000))]
        fn stream(&self, delta_t: Option<&Bound<'_, PyAny>>, n_events: Option<usize>, start_ts: Option<&Bound<'_, PyAny>>, skip_empty: bool, max_gap_windows: u64, max_pending_events: usize) -> PyResult<EventStream> {
            let (delta_t, start_ts) = (crate::slicer::micros(delta_t, "delta_t")?, crate::slicer::micros(start_ts, "start_ts")?);
            let plan = Plan { delta_t, n_events, start_ts, skip_empty, max_gap_windows, max_pending_events, trim: false };
            // Validate before claiming the session's only lane. EventStream uses the same validator.
            crate::slicer::Slicer::new(plan).map_err(PyValueError::new_err)?;
            let src = self.live.clone().source().map_err(PyRuntimeError::new_err)?;
            EventStream::new(src, plan, self.layout, self.live.geometry(), None)
        }

        /// Ends the session (the backend finishes the frame it waits on), waits for the lane to drain and returns
        /// the ledger.
        fn stop(&self, py: Python<'_>) -> PyResult<PyLedger> {
            let live = self.live.clone();
            py.detach(move || live.stop()).map_err(PyRuntimeError::new_err)?;
            self.ledger()
        }

        /// The ledger built from the capture's accounting. Available after the session has ended.
        fn ledger(&self) -> PyResult<PyLedger> {
            self.live.ledger().map(PyLedger::from_inner).ok_or_else(|| PyRuntimeError::new_err("the session has not ended: call stop() or iterate its stream to the end"))
        }

        /// Facts about the session as a dict of strings: source, frames, lane losses, how it ended, the source's
        /// tail, whether the capture was clean.
        fn health<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
            let d = PyDict::new(py);
            for (k, v) in self.live.health() {
                d.set_item(k, v)?;
            }
            Ok(d)
        }

        /// Frames (capture buffers) decoded so far.
        #[getter]
        fn frames(&self) -> u64 {
            self.live.frames()
        }

        /// True when the source ended complete, the lane received every packet, nothing failed to write and the
        /// ledger knows of no lost event (valid after the session ended). `ledger_clean` also needs the ledger to be
        /// empty, which asks for the receiver counters.
        #[getter]
        fn clean(&self) -> bool {
            self.live.clean()
        }

        /// `clean` and an empty ledger. A camera's receiver counters are not read from Python, so a camera's ledger
        /// always carries a `Capture/Unknown` record and this is `False` until they are; a replay has no receiver.
        #[getter]
        fn ledger_clean(&self) -> bool {
            self.live.ledger_clean()
        }

        #[getter]
        fn is_live(&self) -> bool {
            true
        }

        #[getter]
        fn duration(&self) -> Option<i64> {
            None
        }

        /// True once the session has ended.
        #[getter]
        fn done(&self) -> bool {
            self.live.done()
        }

        fn __enter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
            slf
        }

        #[pyo3(signature = (*_args))]
        fn __exit__(&self, py: Python<'_>, _args: &Bound<'_, pyo3::types::PyTuple>) -> PyResult<bool> {
            let live = self.live.clone();
            py.detach(move || live.stop()).map_err(PyRuntimeError::new_err)?;
            Ok(false)
        }

        fn __repr__(&self) -> String {
            format!("Camera(frames={}, done={})", self.live.frames(), self.live.done())
        }
    }

    /// A recorded RAW file (EVT 2.1; EVT 2.0 and 3.0 are re-encoded to EVT 2.1 words at the file's own geometry) served through the live session path (the same backend, capture accounting,
    /// lane and decoder as `Camera`), cut into seeded variable-sized frames, each handed over when the recording's
    /// elapsed time at its last event, divided by `speed`, has passed, so `speed=1` takes the recording's own span
    /// (`speed=0`: as fast as the loop takes them). A backward clock reset keeps the time elapsed before it. Before
    /// this, a replay handed over one frame every 4 ms divided by `speed` whatever the frame held (1.87x the span of
    /// hand_wave2 at `speed=1`); `pacing="frames"` keeps that cadence. A speed whose wait does not fit raises
    /// `ValueError`. A recording waits for the lane: no frame is handed over while the lane is half full, so a slow loop
    /// slows the replay and loses nothing; `backpressure=False` hands frames over on the pace alone, as a camera does,
    /// and the lane's `policy` decides what a slow loop misses. `lose_frame=k` plants a lost frame (a sequence gap) so the
    /// ledger's report of it can be checked.
    #[pyfunction]
    #[pyo3(signature = (path, *, layout="aos", speed=1.0, lose_frame=None, max_words=4096, record=None, policy="required", credits=1000, backpressure=true, pacing="events"))]
    #[allow(clippy::too_many_arguments)]
    pub fn replay(py: Python<'_>, path: &str, layout: &str, speed: f64, lose_frame: Option<usize>, max_words: usize, record: Option<&str>, policy: &str, credits: usize, backpressure: bool, pacing: &str) -> PyResult<Camera> {
        if !(speed >= 0.0) || max_words == 0 || credits == 0 {
            return Err(PyValueError::new_err("speed must be 0 or positive; max_words and credits positive"));
        }
        let policy = policy_of(policy)?;
        let pacing = match pacing {
            "events" => Pacing::Events,
            "frames" => Pacing::Frames,
            o => return Err(PyValueError::new_err(format!("pacing must be 'events' or 'frames', not '{o}'"))),
        };
        let (path, record) = (path.to_string(), record.map(str::to_string));
        build_camera(py, layout, move |layout| {
            let f = File::open(&path).map_err(|e| format!("{path}: {e}"))?;
            let mut br = BufReader::new(f);
            let h = RawHeader::read(&mut br).map_err(|e| format!("{path}: {e}"))?;
            let spec: FormatSpec = h.format_spec().map_err(|e| format!("{path}: {e}"))?;
            // The frames ReplaySource::new(payload, 7, max_words) cuts, read from the file one by one: the payload is
            // never held whole beside them, and the schedule's timestamp scan runs in the same pass.
            let (mut br, len, view): (Box<dyn Read>, usize, View) = if spec.format == unievent_evt::EvtFormat::Evt21 {
                let header = br.stream_position().map_err(|e| format!("{path}: {e}"))?;
                let len = br.get_ref().metadata().map_err(|e| format!("{path}: {e}"))?.len().saturating_sub(header);
                let len = usize::try_from(len).map_err(|_| format!("{path}: {len} payload bytes do not fit in memory"))?;
                let geometry = spec.geometry.map_or(GEOMETRY, |g| (g.width, g.height));
                (Box::new(br), len, View { geometry, receiver: false, ..GENX })
            } else {
                let (words, geometry) = transcode_evt21(&path)?;
                let n = words.len();
                (Box::new(io::Cursor::new(words)), n, View { geometry, time_base: TimeBase::Absolute, receiver: false })
            };
            let scan = speed > 0.0 && matches!(pacing, Pacing::Events);
            let (mut decoder, mut elapsed) = (Evt21Decoder::new().with_geometry(view.geometry.0, view.geometry.1), Elapsed::default());
            let (mut frames, mut times): (Vec<Recorded>, Vec<i64>) = (Vec::new(), Vec::new());
            for (a, b, ends, meta) in frame_cuts(len, 7, max_words) {
                let mut data = Vec::with_capacity(meta.bytesused as usize);
                data.resize(if ends { meta.bytesused as usize } else { b - a }, 0);
                br.read_exact(&mut data).map_err(|e| format!("{path}: {e}"))?;
                if scan {
                    decoder.decode(&data[..b - a], &mut elapsed);
                    times.push(elapsed.us());
                }
                if !ends {
                    data.extend_from_slice(&EOF_MARKER.to_le_bytes());
                }
                frames.push((data, meta));
            }
            let due = match pacing {
                _ if speed == 0.0 => Vec::new(),
                Pacing::Events => events_due(&times, speed).map_err(StartError::Value)?,
                Pacing::Frames => frame_period_due(frames.len(), PERIOD_US, speed).map_err(StartError::Value)?,
            };
            let time = Time::replay();
            let room = backpressure.then(|| Arc::new(OnceLock::new()));
            let packet = unievent_backend_genx320::packet_room(Options::default().max_packet).max(8);
            let frame_packets = frames.iter().map(|(d, _)| d.len().div_ceil(packet)).max().unwrap_or(0) + 1;
            if backpressure && frame_packets > credits {
                return Err(StartError::Value(format!("{path}: max_words={max_words} cuts frames that take up to {frame_packets} lane credits, and credits={credits} cannot hold one; pass credits of at least {frame_packets} or a smaller max_words")));
            }
            let stopping = Arc::new(AtomicBool::new(false));
            let faults = FakeFaults { lose: lose_frame, ..FakeFaults::default() };
            #[cfg(feature = "test-seams")]
            let faults = FakeFaults { vanish_after: crate::test_control::fault("live.vanish"), ..faults };
            let dev = Paced { time: time.clone(), inner: FakeDevice::new(frames.into(), faults)
                // These frames were cut from adjacent bytes of one recording. Only a planted loss
                // at the second frame breaks the declared first boundary.
                .declaring(SourceGuarantees { startup_continuous: lose_frame != Some(1), unwritten_zero: false }), t0: None, n: 0, due,
                room: room.clone(),
                frame_packets,
                stopping: stopping.clone(),
                #[cfg(feature = "test-seams")]
                probe: crate::test_control::capture(),
            };
            // A file never goes silent: a frame held for the lane, or not yet due, is the replay waiting, not a
            // device that stopped sending, so a paused loop, a quiet stretch or a slow first frame ends nothing.
            let backend = Genx320::new(dev, Options { silence: REPLAY_LIVENESS, startup: REPLAY_LIVENESS, geometry: unievent_core::Geometry::new(view.geometry.0, view.geometry.1), ..Options::default() }).map_err(|e| format!("backend: {e}"))?;
            #[cfg(feature = "test-seams")]
            let backend = {
                let time = time.clone();
                backend.with_clock(Arc::new(move || time.now()))
            };
            let accounts = backend.accounts();
            let label = format!("replay {path}");
            match layout {
                Layout::Aos => start::<AosOut, _>(backend, accounts, record.as_deref(), policy, credits, label, time, room.as_deref(), Some(stopping), view),
                Layout::Soa => start::<SoaOut, _>(backend, accounts, record.as_deref(), policy, credits, label, time, room.as_deref(), Some(stopping), view),
            }
        })
    }

    const TIME_HIGH_MASK: u64 = (1 << 28) - 1;
    const MAX_FILLED_TIME_HIGHS: u64 = 1 << 24;

    fn transcode_evt21(path: &str) -> Result<(Vec<u8>, (u16, u16)), String> {
        let mut r = unievent_raw::RawReader::open(path).map_err(|e| format!("{path}: {e}"))?;
        let g = r.geometry();
        let (mut x, mut y, mut t, mut p) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let (mut words, mut buf) = (Vec::new(), Vec::new());
        let mut high = None;
        loop {
            let more = r
                .next_chunk(&mut unievent_core::Each::new(|ex, ey, ep, et| {
                    x.push(ex);
                    y.push(ey);
                    p.push(ep);
                    t.push(et);
                }))
                .map_err(|e| format!("{path}: {e}"))?;
            if !x.is_empty() {
                let ev = unievent_stream::EventSlice { x: &x, y: &y, t: &t, p: &p, geometry: g };
                unievent_evt::encode::encode_evt21_into(&ev, unievent_evt::WordOrder::Native, &mut buf).map_err(|e| format!("{path}: EVT 2.1 transcode: {e}"))?;
                for word in buf.chunks_exact(8) {
                    let w = u64::from_le_bytes(word.try_into().unwrap());
                    if w >> 60 == 8 {
                        let v = w >> 32 & TIME_HIGH_MASK;
                        let mut next = high.map_or(v, |h: u64| h + 1 & TIME_HIGH_MASK);
                        if v.wrapping_sub(next) & TIME_HIGH_MASK > MAX_FILLED_TIME_HIGHS {
                            next = v;
                        }
                        while next != v {
                            words.extend_from_slice(&(8u64 << 60 | next << 32).to_le_bytes());
                            next = next + 1 & TIME_HIGH_MASK;
                        }
                        high = Some(v);
                    }
                    words.extend_from_slice(word);
                }
                (x.clear(), y.clear(), t.clear(), p.clear());
            }
            if !more {
                if r.counters().truncated_bytes > 0 {
                    words.push(0);
                }
                return Ok((words, (g.width, g.height)));
            }
        }
    }

    /// Whether the GenX320's capture node exists. It is a path test: the camera device is never opened, so this is
    /// safe while another process holds the camera.
    #[pyfunction]
    #[pyo3(signature = (dev="/dev/video0"))]
    pub fn available(dev: &str) -> bool {
        std::path::Path::new(dev).exists()
    }

    pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add_class::<Camera>()?;
        m.add_function(wrap_pyfunction!(replay, m)?)?;
        m.add_function(wrap_pyfunction!(available, m)?)?;
        Ok(())
    }

    #[cfg(test)]
    mod reservation_tests {
        use super::*;

        fn camera(layout: Layout) -> Camera {
            let device = FakeDevice::new(Vec::<Recorded>::new().into(), FakeFaults::default());
            let backend = Genx320::new(device, Options::default()).unwrap();
            let accounts = backend.accounts();
            let result = match layout {
                Layout::Aos => start::<AosOut, _>(backend, accounts, None, Policy::Required { fail: true }, 8, "reservation test".into(), Time::replay(), None, None, GENX),
                Layout::Soa => start::<SoaOut, _>(backend, accounts, None, Policy::Required { fail: true }, 8, "reservation test".into(), Time::replay(), None, None, GENX),
            };
            let live = result.unwrap_or_else(|_| panic!("test session failed to start"));
            Camera { live, layout }
        }

        #[test]
        fn today_live_invalid_stream_preserves_reservation() {
            Python::initialize();
            Python::attach(|py| {
                for layout in [Layout::Aos, Layout::Soa] {
                    for (delta_t, n_events, max_pending) in [
                        (None, Some(0), 100),
                        (Some(0), None, 100),
                        (Some(-1), None, 100),
                        (None, None, 0),
                    ] {
                        let camera = camera(layout);
                        let delta_t_py = delta_t.map(|v: i64| v.into_pyobject(py).unwrap());
                        let invalid = camera.stream(delta_t_py.as_ref().map(|b| b.as_any()), n_events, None, true, 1_000_000, max_pending);
                        assert!(matches!(invalid, Err(ref e) if e.is_instance_of::<PyValueError>(py)),
                            "invalid live stream arguments must raise ValueError");
                        let valid = camera.stream(None, Some(1), None, true, 1_000_000, 100);
                        assert!(valid.is_ok(), "LIVE_INVALID_STREAM_MUST_PRESERVE_RESERVATION: layout={layout:?} delta_t={delta_t:?} n_events={n_events:?} max_pending={max_pending}");
                        let duplicate = camera.stream(None, Some(1), None, true, 1_000_000, 100);
                        assert!(matches!(duplicate, Err(ref e) if e.is_instance_of::<PyRuntimeError>(py)),
                            "a valid stream must still reserve the session's only lane");
                        drop(valid);
                        camera.live.stop().unwrap();
                    }
                }
            });
        }
    }

}
