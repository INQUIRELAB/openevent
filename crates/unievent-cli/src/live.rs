//! `event-vision-sdk capture` and `event-vision-sdk bench --secs N`: live GenX320 capture through the session. The genx320 backend
//! (V4L2 DMA-BUF, the capture's decoding and accounting) runs on the session's capture thread; this command reads one
//! lossless lane, decodes its RawPackets into EventBatch chunks (its decoder kept in step with the capture's at every
//! gap the packets announce, [`unievent_backend_genx320::Follow`]), writes them to the recording, and builds the loss
//! ledger from the backend's accounting. It succeeds only when this lane received the whole stream and all ledger
//! uncertainty is proven to be a declared stopping word or startup boundary. `ledger_clean` remains strict.
//! A full required lane stops and joins the source, retains its capture and queue-loss accounting, and returns the
//! command's runtime failure (exit 1). Its missed records give no exact missing-byte or missing-event count.

#[path = "live_report.rs"]
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
mod report_format;
#[path = "live_archive.rs"]
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
mod archive_record;

/// Flushes the decoding sink's last, partial batch before it is dropped, so every decoded event is counted.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(super) fn finish_sink<S: unievent_core::Sink>(mut sink: S) {
    #[cfg(test)]
    FINISH_SINK_OBSERVER.with(|slot| {
        if let Some(observe) = slot.borrow_mut().as_mut() { observe(); }
    });
    sink.flush();
}

// Observe the real sink operation on the command thread; the default build has no observer.
#[cfg(test)]
std::thread_local! {
    static FINISH_SINK_OBSERVER: std::cell::RefCell<Option<Box<dyn FnMut()>>> = const { std::cell::RefCell::new(None) };
}
#[cfg(test)]
pub(crate) fn with_finish_sink_observer<T>(observe: impl FnMut() + 'static, run: impl FnOnce() -> T) -> T {
    struct Reset;
    impl Drop for Reset { fn drop(&mut self) { FINISH_SINK_OBSERVER.with(|slot| { slot.borrow_mut().take(); }); } }
    FINISH_SINK_OBSERVER.with(|slot| { assert!(slot.borrow_mut().replace(Box::new(observe)).is_none()); });
    let _reset = Reset;
    run()
}

/// Updates CD counts and timestamps for the live callback; marks alone carry no CD timestamp.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(super) fn count_batch(b: &unievent_stream::EventBatch, n: &mut u64, first: &mut Option<i64>, last: &mut i64) {
    if b.t().is_empty() {
        return;
    }
    *n += b.len() as u64;
    first.get_or_insert(b.t()[0]);
    *last = b.t()[b.len() - 1];
}

/// Whether a capture ended clean: the source ended it, its End record said complete, and the lane missed nothing.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn clean(
    ended: Option<&unievent_session::Reason>,
    lost: u64,
    uncertain_after: Option<u64>,
    tail: &unievent_session::Tail,
) -> bool {
    ended == Some(&unievent_session::Reason::SourceEnded)
        && lost == 0
        && uncertain_after.is_none()
        && matches!(tail, unievent_session::Tail::Complete { .. })
}

/// Evidence used by the live command's completion decision. The raw End count is retained before session Tail
/// reduces it to a verdict without its byte ceiling.
#[cfg(target_os = "linux")]
#[derive(Clone, Copy)]
pub(crate) struct LiveCompletion<'a> {
    pub ended: Option<&'a unievent_session::Reason>,
    pub lane_lost: u64,
    pub received_data: u64,
    pub lane_uncertain_after: Option<u64>,
    pub health: &'a unievent_session::Health,
    pub source_end: Option<(u64, unievent_contract::Tail)>,
    pub announced: Option<u64>,
    pub cleared: bool,
    pub ledger: &'a unievent_evidence::LossLedger,
    pub acct: &'a unievent_capture::CaptureAccounting,
    pub timing: &'a unievent_capture::FrameTiming,
}
#[cfg(target_os = "linux")]
#[derive(Clone, Copy)]
pub(crate) struct SessionCompletion<'a> {
    pub ended: Option<&'a unievent_session::Reason>,
    pub lane_lost: u64,
    pub received_data: u64,
    pub lane_uncertain_after: Option<u64>,
    pub health: &'a unievent_session::Health,
    pub source_end: Option<(u64, unievent_contract::Tail)>,
}
#[cfg(target_os = "linux")]
pub(crate) fn session_complete(c: &SessionCompletion<'_>) -> Result<(u64, unievent_contract::Tail), &'static str> {
    use unievent_contract::Tail as SourceTail;
    use unievent_session::{Reason, Tail};
    let h = c.health;
    // A raw End cannot excuse loss in admission, storage, or this lane. Receiving End suppresses the session's
    // suffix marker, so any Item::Uncertain seen by this command is independent uncertainty and is refused.
    if c.ended != Some(&Reason::SourceEnded) {
        return Err("the source did not end the session");
    }
    if c.lane_lost != 0 || c.lane_uncertain_after.is_some() {
        return Err("the capture lane missed packets");
    }
    if h.source_lost != 0 || h.refused != 0 || h.starved != 0 || h.oversize != 0 || h.bytes_missing != 0 || h.overlaps != 0 {
        return Err("the session lost or refused packets");
    }
    if h.restarts != 0 || h.stalls != 0 {
        return Err("the source stalled or restarted");
    }
    let Some((last, end)) = c.source_end else {
        return Err("no End record arrived");
    };
    if last.checked_add(1) != Some(h.last_seq) || h.admitted != h.last_seq || c.received_data > h.admitted
        || h.branches.len() > 1 || h.lanes.len() != 1 + h.branches.len()
        || h.lanes.iter().filter(|lane| lane.name == "cli").count() != 1 {
        return Err("the session's counts disagree with the End record");
    }
    // B counts delivered data only. The CLI counted each RawPacket independently; an archive must receive the
    // same data and accept every admitted packet, including control and End, before its successful close.
    if h.branches.iter().any(|b| b.name != "archive" || b.failed.is_some() || b.unwritten != 0 || b.written != h.admitted) {
        return Err("the archive did not store every packet");
    }
    for lane in &h.lanes {
        if (lane.name != "cli" && (lane.name != "archive" || h.branches.len() != 1))
            || lane.delivered != c.received_data || lane.lost != 0
            || lane.cause.as_ref().is_some_and(|r| lane.name != "archive" || *r != Reason::SourceEnded)
            || lane.ended != Some(Reason::SourceEnded) || lane.held != 0 || lane.held_control != 0 {
            return Err("a lane did not deliver every packet");
        }
    }
    let expected_tail = match end {
        SourceTail::Complete => Tail::Complete { last },
        SourceTail::Uncertain(_) => Tail::Uncertain { last_committed: last },
    };
    if h.tail != expected_tail || h.stored != expected_tail || h.lanes.iter().any(|lane| lane.tail != expected_tail) {
        return Err("the session's completion disagrees with the End record");
    }
    Ok((last, end))
}

#[cfg(target_os = "linux")]
pub(crate) fn clean_except_declared(c: &LiveCompletion<'_>) -> bool {
    declared_complete(c) && c.ledger.is_clean_except_declared()
}

#[cfg(target_os = "linux")]
pub(crate) fn declared_complete(c: &LiveCompletion<'_>) -> bool {
    use unievent_evidence::{Cause, Stage};
    let a = c.acct;
    if !c.ledger.anomalies().is_empty() {
        return false;
    }
    let s = SessionCompletion { ended: c.ended, lane_lost: c.lane_lost, received_data: c.received_data, lane_uncertain_after: c.lane_uncertain_after, health: c.health, source_end: c.source_end };
    let Ok((_, end)) = session_complete(&s) else {
        return false;
    };
    if !unievent_capture::stopping_tail_proven(end, c.announced, a, c.cleared) {
        return false;
    }
    let announced = c.announced.unwrap_or(0);
    // B's producer declaration retains its one observed startup boundary; unrelated coverage remains a loss.
    let startup = !a.startup_continuous
        && a.frames >= 2
        && a.coverage_gaps == 1
        && a.declared_startup_gaps == 1
        && c.timing.non_increasing_steps == 0;
    if (!a.startup_continuous && !startup) || (a.startup_continuous && a.coverage_gaps != 0) {
        return false;
    }
    // Retain the independent accounting agreement, while C alone validates witness shape and declarations.
    let records = c.ledger.records();
    let verified_bytes = records.iter().filter(|r| r.stage == Stage::Capture && r.cause == Cause::VerifiedEmptyTail)
        .try_fold(0u64, |n, r| n.checked_add(r.bytes));
    let unproven_bytes = records.iter().filter(|r| r.stage == Stage::Capture && r.cause == Cause::MarkerUnresolved)
        .try_fold(0u64, |n, r| n.checked_add(r.bytes));
    let startup_boundaries = records.iter().filter(|r| r.stage == Stage::Capture && r.cause == Cause::DeclaredStartupGap)
        .try_fold(0u64, |n, r| n.checked_add(r.frames));
    if verified_bytes != Some(announced) || unproven_bytes != Some(0) || startup_boundaries != Some(u64::from(startup)) {
        return false;
    }
    c.ledger.is_declared()
}

#[cfg(target_os = "linux")]
pub(crate) fn account_withheld(ledger: &mut unievent_evidence::LossLedger, announced: Option<u64>,
    acct: &unievent_capture::CaptureAccounting, cleared: bool) {
    unievent_capture::account_withheld(ledger, announced, acct, cleared);
}

#[cfg(target_os = "linux")]
pub(crate) use unievent_capture::WithheldCounter;

/// Live capture applies only `transport.v4l2_heap`; every other requested setting is refused by name.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub fn profile_heap(profile: Option<&str>) -> Result<String, String> {
    let dev = unievent_profile::genx320();
    let r = match profile {
        Some(p) => {
            let text = std::fs::read_to_string(p).map_err(|e| format!("{p}: {e}"))?;
            let doc: toml::Table = toml::from_str(&text).map_err(|e| format!("{p}: {e}"))?;
            // Canonical provenance is user-supplied: inspect actual requested keys, including explicit defaults.
            let mut unsupported = Vec::new();
            for (section, value) in &doc {
                match section.as_str() {
                    "schema_version" | "name" | "device" | "provenance" => {}
                    "transport" => {
                        if let Some(table) = value.as_table() {
                            unsupported.extend(
                                table
                                    .keys()
                                    .filter(|key| key.as_str() != "v4l2_heap")
                                    .map(|key| format!("transport.{key}")),
                            );
                        }
                    }
                    "sensor" => {
                        if let Some(table) = value.as_table() {
                            unsupported.extend(table.keys().map(|key| format!("sensor.{key}")));
                        }
                    }
                    key => unsupported.push(key.to_string()),
                }
            }
            if !unsupported.is_empty() {
                return Err(format!("{p}: live profile settings not applied: {} (only transport.v4l2_heap is supported)", unsupported.join(", ")));
            }
            unievent_profile::resolve(&text, &dev)
        }
        None => unievent_profile::Resolved::defaults(&dev),
    };
    r.map(|r| r.v4l2_heap().to_string())
        .map_err(|e| format!("profile {}: {e:?}", profile.unwrap_or("defaults")))
}

/// RAW metadata is assembled by the same function used by the recording writer.
#[cfg(target_os = "linux")]
pub(crate) fn raw_header_at(now: std::time::SystemTime) -> String {
    let date = utc_date(now);
    // DeviceIdentity describes the receiver/driver/bus, not the sensor's camera integrator.
    format!("% date {date}\n% format EVT21;height={};width={}\n% generation 320.0\n% sensor_name GenX320\n% recorder event-vision-sdk {}\n% end\n", unievent_capture::GENX320.height, unievent_capture::GENX320.width, env!("CARGO_PKG_VERSION"))
}

/// UTC Gregorian date from Unix seconds, independent of shell commands, locale, or the host timezone.
#[cfg(target_os = "linux")]
fn utc_date(now: std::time::SystemTime) -> String {
    let seconds = match now.duration_since(std::time::UNIX_EPOCH) {
        Ok(d) => i128::from(d.as_secs()),
        Err(e) => {
            -i128::from(e.duration().as_secs()) - i128::from(e.duration().subsec_nanos() != 0)
        }
    };
    let days = seconds.div_euclid(86400);
    let sod = seconds.rem_euclid(86400);
    let z = days + 719468;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = mp + if mp < 10 { 3 } else { -9 };
    let year = yoe + era * 400 + i128::from(month <= 2);
    format!(
        "{year:04}-{month:02}-{day:02} {:02}:{:02}:{:02}",
        sod / 3600,
        sod / 60 % 60,
        sod % 60
    )
}

/// Receiver access is configured before streaming; helper access is explicitly selected by the caller.
#[cfg(target_os = "linux")]
pub(crate) struct ReceiverReader {
    path: std::path::PathBuf,
    mode: ReceiverMode,
    pending: std::collections::VecDeque<Result<unievent_capture::csi2::Snapshot, String>>,
}
#[cfg(target_os = "linux")]
enum ReceiverMode {
    Direct(std::fs::File),
    Helper(unievent_capture::csi2::Reader),
    Unavailable(String),
}
#[cfg(target_os = "linux")]
impl ReceiverReader {
    pub(crate) fn open(path: &std::path::Path, allow_helper: bool) -> Self {
        let mode = match std::fs::File::open(path) {
            Ok(file) => ReceiverMode::Direct(file),
            Err(_) if allow_helper => ReceiverMode::Helper(unievent_capture::csi2::Reader::open(path)),
            Err(e) => ReceiverMode::Unavailable(format!("not timed: open {}: {e}; receiver helper disabled (use --receiver-helper to permit sudo -n)", path.display())),
        };
        Self {
            path: path.into(),
            mode,
            pending: std::collections::VecDeque::new(),
        }
    }
    pub(crate) fn is_direct(&self) -> bool {
        matches!(&self.mode, ReceiverMode::Direct(_))
            || matches!(&self.mode, ReceiverMode::Helper(r) if r.is_direct())
    }
    pub(crate) fn request(&mut self) {
        use std::io::{Read, Seek, SeekFrom};
        let value = match &mut self.mode {
            ReceiverMode::Direct(file) => {
                let mut text = String::with_capacity(2048);
                file.seek(SeekFrom::Start(0))
                    .and_then(|_| file.read_to_string(&mut text))
                    .map_err(|e| format!("read {}: {e}", self.path.display()))
                    .and_then(|_| {
                        unievent_capture::csi2::Snapshot::parse(&text)
                            .map_err(|e| format!("{}: {e}", self.path.display()))
                    })
            }
            ReceiverMode::Helper(reader) => {
                reader.request();
                return;
            }
            ReceiverMode::Unavailable(note) => Err(note.clone()),
        };
        self.pending.push_back(value);
    }
    pub(crate) fn collect(&mut self) -> Result<unievent_capture::csi2::Snapshot, String> {
        match &mut self.mode {
            ReceiverMode::Helper(reader) => reader.collect(),
            _ => self
                .pending
                .pop_front()
                .unwrap_or_else(|| Err("no receiver counter read was requested".into())),
        }
    }
    pub(crate) fn read(&mut self) -> Result<unievent_capture::csi2::Snapshot, String> {
        self.request();
        self.collect()
    }
}

// Integration fixtures control only time observations and wait outcomes. The reader, worker,
// request ordering and timeout handling below remain the same paths used by the command.
#[cfg(all(test, target_os = "linux"))]
pub(crate) trait ReceiverTestControl: Send + Sync {
    fn opened(&self, _poller: ReceiverTestPoller, _interval: std::time::Duration) {}
    fn now(&self) -> std::time::Instant { std::time::Instant::now() }
    fn before_read(&self, _point: ReceiverPoint) {}
    fn after_read(&self, _point: ReceiverPoint) {}
    fn times(&self, _point: ReceiverPoint, began: std::time::Instant, completed: std::time::Instant)
        -> (std::time::Instant, std::time::Instant) { (began, completed) }
    fn reply_times_out(&self, _budget: std::time::Duration) -> bool { false }
    fn shutdown_times_out(&self, _budget: std::time::Duration) -> bool { false }
}
#[cfg(all(test, target_os = "linux"))]
#[derive(Clone)]
pub(crate) struct ReceiverTestPoller(std::sync::mpsc::Sender<ReceiverRequest>);
#[cfg(all(test, target_os = "linux"))]
impl ReceiverTestPoller {
    pub(crate) fn sample(&self) -> bool {
        let (reply, received) = std::sync::mpsc::channel();
        self.0.send(ReceiverRequest::Poll(reply)).unwrap();
        received.recv().unwrap()
    }
}
#[cfg(all(test, target_os = "linux"))]
std::thread_local! {
    static RECEIVER_TEST_CONTROL: std::cell::RefCell<Option<std::sync::Arc<dyn ReceiverTestControl>>> = const { std::cell::RefCell::new(None) };
}
#[cfg(all(test, target_os = "linux"))]
pub(crate) fn with_receiver_test_control<T>(control: std::sync::Arc<dyn ReceiverTestControl>, run: impl FnOnce() -> T) -> T {
    struct Reset;
    impl Drop for Reset { fn drop(&mut self) { RECEIVER_TEST_CONTROL.with(|slot| { slot.borrow_mut().take(); }); } }
    RECEIVER_TEST_CONTROL.with(|slot| { assert!(slot.borrow_mut().replace(control).is_none()); });
    let _reset = Reset;
    run()
}

/// Counter sampling has its own clock and owns the one reader; packet decoding and disk writes cannot delay it.
/// Boundary RPCs have a bounded wait. A blocked kernel/helper read is reported as Unknown, and never prevents
/// stopping/joining acquisition. Rust cannot cancel that read: a worker still blocked at shutdown is reported.
#[cfg(target_os = "linux")]
pub(crate) struct ReceiverSampler {
    origin: std::time::Instant,
    requests: Option<std::sync::mpsc::Sender<ReceiverRequest>>,
    replies: std::sync::mpsc::Receiver<(ReceiverPoint, unievent_capture::Csi2Read)>,
    done: std::sync::mpsc::Receiver<()>,
    worker: Option<std::thread::JoinHandle<()>>,
    timed: bool,
    failure: Option<String>,
    mid: Vec<unievent_capture::Csi2Read>,
    #[cfg(test)]
    test_control: Option<std::sync::Arc<dyn ReceiverTestControl>>,
}
#[cfg(target_os = "linux")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ReceiverPoint { Pre, On, First, Mid, Last, Post }
#[cfg(target_os = "linux")]
enum ReceiverRequest { Read(ReceiverPoint), Stop, #[cfg(test)] Poll(std::sync::mpsc::Sender<bool>) }
#[cfg(target_os = "linux")]
impl ReceiverSampler {
    const POLL: std::time::Duration = std::time::Duration::from_millis(20);
    const WAIT: std::time::Duration = std::time::Duration::from_millis(250);

    pub(crate) fn open(path: Option<&std::path::Path>, allow_helper: bool, origin: std::time::Instant) -> Self {
        use std::sync::mpsc::{channel, RecvTimeoutError};
        use std::time::Instant;
        let (tx, requests) = channel();
        let (replies, rx) = channel();
        let (done_tx, done) = channel();
        let mut sampler = Self { origin, requests: None, replies: rx, done, worker: None,
            timed: false, failure: None, mid: Vec::new(),
            #[cfg(test)]
            test_control: RECEIVER_TEST_CONTROL.with(|slot| slot.borrow().clone()),
        };
        let Some(path) = path else {
            sampler.failure = Some("disabled (--csi2-regs none)".into());
            return sampler;
        };
        // Open before STREAMON, then move exclusive ownership to the worker (no cloned seek position).
        let mut reader = ReceiverReader::open(path, allow_helper);
        sampler.timed = reader.is_direct();
        #[cfg(test)]
        let test_control = sampler.test_control.clone();
        #[cfg(test)]
        if let Some(control) = &test_control { control.opened(ReceiverTestPoller(tx.clone()), Self::POLL); }
        match std::thread::Builder::new().name("receiver-counters".into()).spawn(move || {
            let mut previous = None;
            let mut sample = |reader: &mut ReceiverReader, point: ReceiverPoint| {
                #[cfg(test)]
                if let Some(control) = &test_control { control.before_read(point); }
                let began = Instant::now();
                let mut snap = reader.read();
                // A slow read has no sufficiently precise instant; retain the uncertainty instead of assigning
                // its result an artificial time that could make a wrap appear excluded.
                let completed = Instant::now();
                #[cfg(test)]
                let (began, completed) = test_control.as_ref().map_or((began, completed), |control| control.times(point, began, completed));
                let at_s = began.duration_since(origin).as_secs_f64();
                if completed.duration_since(began).as_secs_f64() >= unievent_capture::MIN_WRAP_S {
                    snap = Err("receiver read exceeded the counter-wrap interval; read time uncertain".into());
                } else if matches!(point, ReceiverPoint::First | ReceiverPoint::Mid | ReceiverPoint::Last)
                    && previous.is_some_and(|start| completed.duration_since(start).as_secs_f64() >= unievent_capture::MIN_WRAP_S) {
                    // Values can be sampled anywhere inside each read. Read-start spacing alone understates
                    // the possible gap: bound previous start -> current completion, including both reads.
                    snap = Err("receiver read interval cannot exclude a wrap; counter evidence Unknown".into());
                }
                // Startup/shutdown transitions have their own reported windows, outside this wrap bound.
                previous = if matches!(point, ReceiverPoint::On | ReceiverPoint::First | ReceiverPoint::Mid) {
                    Some(began)
                } else { None };
                #[cfg(test)]
                if let Some(control) = &test_control { control.after_read(point); }
                unievent_capture::Csi2Read { at_s, snap }
            };
            let mut active = false;
            let mut next = Instant::now();
            loop {
                // Controlled fixtures request Mid explicitly, so scheduling cannot select their sample order.
                let polling = active;
                #[cfg(test)]
                let polling = polling && test_control.is_none();
                let command = if polling {
                    match requests.recv_timeout(next.saturating_duration_since(Instant::now())) {
                        Ok(command) => command,
                        Err(RecvTimeoutError::Timeout) => {
                            if replies.send((ReceiverPoint::Mid, sample(&mut reader, ReceiverPoint::Mid))).is_err() { break; }
                            next = Instant::now() + Self::POLL;
                            continue;
                        }
                        Err(RecvTimeoutError::Disconnected) => break,
                    }
                } else {
                    match requests.recv() { Ok(command) => command, Err(_) => break }
                };
                match command {
                    ReceiverRequest::Stop => break,
                    #[cfg(test)]
                    ReceiverRequest::Poll(reply) => {
                        // A fixture advances the periodic deadline explicitly. It must obey the same
                        // active state as the real recv_timeout deadline above.
                        if active {
                            if replies.send((ReceiverPoint::Mid, sample(&mut reader, ReceiverPoint::Mid))).is_err() { break; }
                            next = Instant::now() + Self::POLL;
                        }
                        let _ = reply.send(active);
                    }
                    ReceiverRequest::Read(point) => {
                        if point == ReceiverPoint::Last { active = false; }
                        if replies.send((point, sample(&mut reader, point))).is_err() { break; }
                        if point == ReceiverPoint::On {
                            active = true;
                            next = Instant::now() + Self::POLL;
                        }
                    }
                }
            }
            // In helper mode closing the reader closes its child. Include that in the bounded shutdown wait.
            drop(reader);
            let _ = done_tx.send(());
        }) {
            Ok(worker) => { sampler.requests = Some(tx); sampler.worker = Some(worker); }
            Err(error) => sampler.failure = Some(format!("starting receiver sampler: {error}")),
        }
        sampler
    }

    pub(crate) fn is_direct(&self) -> bool { self.timed }

    fn now(&self) -> std::time::Instant {
        #[cfg(test)]
        if let Some(control) = &self.test_control { return control.now(); }
        std::time::Instant::now()
    }

    fn failed_read(&self, note: String) -> unievent_capture::Csi2Read {
        unievent_capture::Csi2Read { at_s: self.origin.elapsed().as_secs_f64(), snap: Err(note) }
    }

    pub(crate) fn read(&mut self, point: ReceiverPoint) -> unievent_capture::Csi2Read {
        use std::sync::mpsc::RecvTimeoutError;
        if let Some(note) = &self.failure { return self.failed_read(note.clone()); }
        if self.requests.as_ref().is_none_or(|tx| tx.send(ReceiverRequest::Read(point)).is_err()) {
            let note = "receiver sampler ended before the requested read".to_string();
            self.failure = Some(note.clone());
            return self.failed_read(note);
        }
        let deadline = self.now() + Self::WAIT;
        loop {
            let budget = deadline.saturating_duration_since(self.now());
            let wait = || self.replies.recv_timeout(budget);
            #[cfg(not(test))]
            let reply = wait();
            #[cfg(test)]
            let reply = match &self.test_control {
                Some(control) if control.reply_times_out(budget) => Err(RecvTimeoutError::Timeout),
                Some(_) => self.replies.recv().map_err(|_| RecvTimeoutError::Disconnected),
                None => wait(),
            };
            match reply {
                Ok((ReceiverPoint::Mid, read)) => self.mid.push(read),
                Ok((received, read)) if received == point => return read,
                Ok((received, _)) => {
                    let note = format!("receiver sampler reply out of order: {received:?}, wanted {point:?}");
                    self.failure = Some(note.clone());
                    return self.failed_read(note);
                }
                Err(error) => {
                    let note = match error {
                        RecvTimeoutError::Timeout => format!("receiver sampler timed out waiting for {point:?}"),
                        RecvTimeoutError::Disconnected => "receiver sampler stopped without a read".into(),
                    };
                    self.failure = Some(note.clone());
                    return self.failed_read(note);
                }
            }
        }
    }

    pub(crate) fn finish(&mut self) -> Result<(), String> {
        use std::sync::mpsc::RecvTimeoutError;
        let Some(worker) = self.worker.take() else { return Ok(()); };
        if let Some(tx) = self.requests.take() { let _ = tx.send(ReceiverRequest::Stop); }
        let wait = || self.done.recv_timeout(Self::WAIT);
        #[cfg(not(test))]
        let done = wait();
        #[cfg(test)]
        let done = match &self.test_control {
            Some(control) if control.shutdown_times_out(Self::WAIT) => Err(RecvTimeoutError::Timeout),
            Some(_) => self.done.recv().map_err(|_| RecvTimeoutError::Disconnected),
            None => wait(),
        };
        match done {
            Ok(()) => worker.join().map_err(|_| "receiver sampler panicked".into()),
            Err(RecvTimeoutError::Disconnected) if worker.is_finished() =>
                worker.join().map_err(|_| "receiver sampler panicked".into()),
            Err(_) => {
                let note = "receiver sampler shutdown timed out; blocked read worker detached; counter evidence Unknown".to_string();
                eprintln!("{note}");
                Err(note)
            }
        }
    }
}
#[cfg(target_os = "linux")]
impl Drop for ReceiverSampler {
    fn drop(&mut self) { let _ = self.finish(); }
}

/// Packet retention is independent of DMA frames, which can each produce several packets.
#[cfg(target_os = "linux")]
pub(crate) fn live_credits(nbuf: u32) -> usize {
    // The minimum reserves 64 MiB of data slots at the default 64 KiB packet cap.
    (nbuf as usize).max(1024)
}

/// The live session's storage reservation, kept separate from latency's fixed stress reservation.
#[cfg(target_os = "linux")]
pub(crate) fn live_config(nbuf: u32, max_packet: usize) -> unievent_session::Config {
    let defaults = unievent_session::Config::default();
    // Protect source and control capacity in addition to retained data packets.
    unievent_session::Config {
        slots: live_credits(nbuf) + defaults.reserve + 8,
        slot_bytes: max_packet,
        max_bytes: max_packet,
        ..defaults
    }
}

/// A live report is written even if opening/configuring the camera fails before recording starts.
#[cfg(target_os = "linux")]
pub fn run(args: &[String]) -> super::R {
    let mut sidecar = None;
    let result = run_inner(args, &mut sidecar);
    if let Some((path, mut report)) = sidecar {
        if report.is_empty() {
            let mut ledger = unievent_evidence::LossLedger::new();
            ledger.record_frames(
                unievent_evidence::Stage::Capture,
                unievent_evidence::Cause::SourceError,
                0,
                0,
                0,
                unievent_evidence::Count::at_least(unievent_evidence::Unit::Events, 0),
                None,
            );
            report = format!("session_started=false\nledger={}\nledger_clean=false\nclean_except_declared=false\n", ledger.to_json());
        }
        if let Err(error) = &result {
            report += &format!("capture_error={error}\n");
        }
        if let Err(e) = std::fs::write(&path, report) {
            let secondary = format!("writing ledger {}: {e}", path.display());
            return Err(match result {
                Err(original) => format!("{original}; {secondary}"),
                Ok(()) => secondary,
            }
            .into());
        }
    }
    result
}

#[cfg(target_os = "linux")]
fn output_error(action: &str, path: &std::path::Path, error: std::io::Error) -> std::io::Error {
    std::io::Error::new(
        error.kind(),
        format!("{action} {}: {error}", path.display()),
    )
}

/// The writer's durability boundary; the rename runs only after this function finalizes the payload.
#[cfg(target_os = "linux")]
pub(crate) trait SyncOutput: std::io::Write {
    fn sync_output(&self) -> std::io::Result<()>;
}
#[cfg(target_os = "linux")]
impl SyncOutput for std::fs::File {
    fn sync_output(&self) -> std::io::Result<()> {
        self.sync_all()
    }
}
#[cfg(target_os = "linux")]
pub(crate) fn finish_recording<W: SyncOutput>(
    writer: &mut std::io::BufWriter<W>,
    publish: impl FnOnce() -> std::io::Result<()>,
) -> std::io::Result<()> {
    use std::io::Write;
    writer.flush()?;
    writer.get_ref().sync_output()?;
    publish()
}

/// The live callback's write decision: false ends packet reception and asks the source to stop.
#[cfg(target_os = "linux")]
pub(crate) fn record_payload_or_stop<W: std::io::Write>(
    writer: Option<&mut W>,
    bytes: &[u8],
    error: &mut Option<std::io::Error>,
    unwritten: &mut u64,
    stop: impl FnOnce(),
) -> bool {
    let Some(writer) = writer else { return true };
    if error.is_some() {
        return false;
    }
    let mut done = 0;
    while done < bytes.len() {
        let failure = match writer.write(&bytes[done..]) {
            Ok(0) => std::io::Error::from(std::io::ErrorKind::WriteZero),
            Ok(n) => {
                done += n;
                continue;
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => e,
        };
        *unwritten += (bytes.len() - done) as u64;
        *error = Some(failure);
        stop();
        return false;
    }
    true
}

/// Recording bytes held in memory while storage stalls. The lossless lane alone holds about 4 s of live data,
/// and an SD card can stop completing writes for 30 s; 256 MiB covers about 80 s at the GenX320's 3.35 MB/s.
#[cfg(target_os = "linux")]
pub(crate) const SPOOL_BYTES: usize = 256 << 20;
/// How long the recording writer may make no progress, with the spool full or at shutdown, before the recording is
/// declared not written in full: twice the 30 s an SD card can stop completing writes.
#[cfg(target_os = "linux")]
pub(crate) const SPOOL_WAIT: std::time::Duration = std::time::Duration::from_secs(60);

#[cfg(target_os = "linux")]
#[derive(Default)]
struct SpoolState { chunks: std::collections::VecDeque<Vec<u8>>, bytes: usize, closed: bool, failed: bool, done: bool }

/// Moves recording writes off the lane's consumer: a storage stall fills this byte-bounded spool before the lane.
/// A full spool blocks the consumer; with a wait set, a writer that makes no progress for that long fails the write.
#[cfg(target_os = "linux")]
pub(crate) struct Spool<W: std::io::Write + Send + 'static> {
    shared: std::sync::Arc<(std::sync::Mutex<SpoolState>, std::sync::Condvar)>,
    worker: Option<std::thread::JoinHandle<(W, Option<std::io::Error>, u64)>>,
    cap: usize,
    wait: Option<std::time::Duration>,
}
#[cfg(target_os = "linux")]
impl<W: std::io::Write + Send + 'static> Spool<W> {
    pub(crate) fn start(mut writer: W, cap: usize) -> std::io::Result<Self> {
        let shared = std::sync::Arc::new((std::sync::Mutex::new(SpoolState::default()), std::sync::Condvar::new()));
        let state = shared.clone();
        let worker = std::thread::Builder::new().name("event-vision-sdk-recording".into()).spawn(move || {
            let (lock, changed) = &*state;
            let (mut error, mut unwritten) = (None, 0u64);
            loop {
                let mut s = lock.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                while s.chunks.is_empty() && !s.closed { s = changed.wait(s).unwrap_or_else(std::sync::PoisonError::into_inner); }
                let Some(chunk) = s.chunks.pop_front() else {
                    s.done = true;
                    changed.notify_all();
                    break;
                };
                drop(s);
                if error.is_some() {
                    unwritten += chunk.len() as u64;
                } else {
                    record_payload_or_stop(Some(&mut writer), &chunk, &mut error, &mut unwritten, || ());
                }
                let mut s = lock.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                s.bytes -= chunk.len();
                s.failed |= error.is_some();
                changed.notify_all();
            }
            (writer, error, unwritten)
        })?;
        Ok(Self { shared, worker: Some(worker), cap, wait: None })
    }
    pub(crate) fn with_wait(mut self, wait: std::time::Duration) -> Self {
        self.wait = Some(wait);
        self
    }
    /// Waits for every queued byte to be written or counted as unwritten, then returns the writer. A writer that makes
    /// no progress for the wait (default [`SPOOL_WAIT`]) is left behind: no writer, a timeout error, its queued bytes unwritten.
    pub(crate) fn finish(mut self) -> (Option<W>, Option<std::io::Error>, u64) {
        self.close();
        let wait = self.wait.unwrap_or(SPOOL_WAIT);
        let (lock, changed) = &*self.shared;
        let mut s = lock.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut last = (s.bytes, std::time::Instant::now());
        while !s.done {
            if s.bytes != last.0 { last = (s.bytes, std::time::Instant::now()); }
            let left = wait.saturating_sub(last.1.elapsed());
            if left.is_zero() {
                let pending = s.bytes as u64;
                drop(s);
                self.worker = None;
                return (None, Some(std::io::Error::new(std::io::ErrorKind::TimedOut, format!("the recording writer made no progress for {} s at shutdown", wait.as_secs()))), pending);
            }
            s = changed.wait_timeout(s, left).unwrap_or_else(std::sync::PoisonError::into_inner).0;
        }
        drop(s);
        let (w, error, unwritten) = self.worker.take().expect("spool worker joined once").join().expect("recording writer panicked");
        (Some(w), error, unwritten)
    }
    fn close(&self) {
        let (lock, changed) = &*self.shared;
        lock.lock().unwrap_or_else(std::sync::PoisonError::into_inner).closed = true;
        changed.notify_all();
    }
}
#[cfg(target_os = "linux")]
impl<W: std::io::Write + Send + 'static> std::io::Write for Spool<W> {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        let (lock, changed) = &*self.shared;
        let mut s = lock.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut last = (s.bytes, std::time::Instant::now());
        while !s.failed && s.bytes > 0 && s.bytes + bytes.len() > self.cap {
            let Some(wait) = self.wait else {
                s = changed.wait(s).unwrap_or_else(std::sync::PoisonError::into_inner);
                continue;
            };
            if s.bytes != last.0 { last = (s.bytes, std::time::Instant::now()); }
            let left = wait.saturating_sub(last.1.elapsed());
            if left.is_zero() {
                s.failed = true;
                return Err(std::io::Error::new(std::io::ErrorKind::TimedOut, format!("the recording writer made no progress for {} s with the spool full", wait.as_secs())));
            }
            s = changed.wait_timeout(s, left).unwrap_or_else(std::sync::PoisonError::into_inner).0;
        }
        if s.failed { return Err(std::io::Error::other("recording writer failed")); }
        s.bytes += bytes.len();
        s.chunks.push_back(bytes.to_vec());
        changed.notify_all();
        Ok(bytes.len())
    }
    fn flush(&mut self) -> std::io::Result<()> { Ok(()) }
}
#[cfg(target_os = "linux")]
impl<W: std::io::Write + Send + 'static> Drop for Spool<W> {
    fn drop(&mut self) {
        self.close();
        if self.worker.as_ref().is_some_and(|w| w.is_finished()) { let _ = self.worker.take().map(|w| w.join()); }
    }
}

// Holds a recording write the way a stalled SD card does; the default build has no stall.
#[cfg(all(test, target_os = "linux"))]
#[allow(dead_code)]
pub(crate) static WRITE_STALL: std::sync::Mutex<Option<Box<dyn FnMut() + Send>>> = std::sync::Mutex::new(None);

/// Keeps an existing recording intact until all bytes have been flushed and synced.
#[cfg(target_os = "linux")]
pub(crate) struct RecordingOutput {
    destination: std::path::PathBuf,
    temporary: std::path::PathBuf,
    writer: std::io::BufWriter<std::fs::File>,
    published: bool,
}
#[cfg(target_os = "linux")]
impl RecordingOutput {
    pub(crate) fn create(path: &str) -> std::io::Result<Self> {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let destination = std::path::PathBuf::from(path);
        let parent = destination
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(std::path::Path::new("."));
        let name = destination.file_name().ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!(
                    "creating {}: output needs a file name",
                    destination.display()
                ),
            )
        })?;
        loop {
            let temporary = parent.join(format!(
                ".{}.{}.{}.part",
                name.to_string_lossy(),
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            match std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&temporary)
            {
                Ok(file) => {
                    return Ok(Self {
                        destination,
                        temporary,
                        writer: std::io::BufWriter::with_capacity(4 << 20, file),
                        published: false,
                    })
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(output_error("creating output", &destination, e)),
            }
        }
    }
    pub(crate) fn publish(&mut self) -> std::io::Result<()> {
        finish_recording(&mut self.writer, || {
            std::fs::rename(&self.temporary, &self.destination)
        })
        .map_err(|e| {
            output_error(
                &format!("finalizing temporary {} to", self.temporary.display()),
                &self.destination,
                e,
            )
        })?;
        self.published = true;
        let parent = self
            .destination
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(std::path::Path::new("."));
        std::fs::File::open(parent)
            .and_then(|directory| directory.sync_all())
            .map_err(|e| output_error("syncing output directory", parent, e))
    }
    fn buffer(&self) -> &[u8] {
        self.writer.buffer()
    }
}
#[cfg(target_os = "linux")]
impl std::io::Write for RecordingOutput {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        #[cfg(test)]
        if let Some(stall) = WRITE_STALL.lock().unwrap_or_else(std::sync::PoisonError::into_inner).as_mut() { stall(); }
        std::io::Write::write(&mut self.writer, bytes)
            .map_err(|e| output_error("writing", &self.destination, e))
    }
    fn flush(&mut self) -> std::io::Result<()> {
        std::io::Write::flush(&mut self.writer)
            .map_err(|e| output_error("flushing", &self.destination, e))
    }
}
#[cfg(target_os = "linux")]
impl Drop for RecordingOutput {
    fn drop(&mut self) {
        if !self.published {
            let _ = std::fs::remove_file(&self.temporary);
        }
    }
}

#[cfg(not(target_os = "linux"))]
pub fn run(_args: &[String]) -> super::R {
    Err("live capture needs Linux (V4L2)".into())
}

#[cfg(target_os = "linux")]
fn run_inner(args: &[String], sidecar: &mut Option<(std::path::PathBuf, String)>) -> super::R {
    use std::io::Write;
    use std::path::PathBuf;
    use std::time::{Duration, Instant};
    use unievent_backend_genx320::v4l2::{Clearing, I2c, V4l2Device, I2C_BUS};
    use unievent_backend_genx320::{heap_path, Follow, Genx320, Options, WITHHELD_BYTES};
    use unievent_capture::{add_csi2, build_ledger, csi2, BatchSink, Csi2Read, Csi2Reads, Injection, DEFAULT_CHUNK, GENX320};
    use unievent_backend::Backend;
    use unievent_contract::Record;
    use unievent_evt::{Decoder, Evt21Decoder};
    use unievent_session::{Item, Lane, LostBy, Policy, RecvError};
    use unievent_stream::EventBatch;

    let (args, archive_options) = archive_record::parse(args)?;
    let capture_mode = args[0] == "capture";
    let mut secs = f64::NAN;
    let (mut dev, mut nbuf, mut out) = ("/dev/video0".to_string(), 32u32, None::<String>);
    let mut regs: Option<PathBuf> = Some(csi2::find_regs());
    let mut i2c_path = Some(I2C_BUS.to_string());
    let mut inject = Injection::default();
    let mut profile = None::<String>;
    let mut receiver_helper = false;
    let mut no_clear = false;
    let mut i = 1;
    let value = |i: usize| -> Result<&str, Box<dyn std::error::Error>> {
        args.get(i + 1)
            .map(String::as_str)
            .filter(|v| !v.is_empty() && !v.starts_with("--"))
            .ok_or_else(|| crate::usage_error(format!("{} needs a value", args[i])))
    };
    let integer = |i: usize| -> Result<u64, Box<dyn std::error::Error>> {
        value(i)?
            .parse::<u64>()
            .map_err(|_| crate::usage_error(format!("{} needs a nonnegative integer", args[i])))
    };
    let number = |i: usize| -> Result<f64, Box<dyn std::error::Error>> {
        value(i)?
            .parse::<f64>()
            .ok()
            .filter(|v| v.is_finite() && *v >= 0.0)
            .ok_or_else(|| {
                crate::usage_error(format!("{} needs a finite nonnegative number", args[i]))
            })
    };
    while i < args.len() {
        if args[i] == "--no-clear" {
            no_clear = true;
            i += 1;
            continue;
        }
        if args[i] == "--receiver-helper" {
            receiver_helper = true;
            i += 1;
            continue;
        }
        match args[i].as_str() {
            "--secs" => secs = number(i)?,
            "--dev" => dev = value(i)?.to_string(),
            "--source" => dev = capture_device(value(i)?)?,
            "--nbuf" => {
                nbuf = u32::try_from(integer(i)?)
                    .map_err(|_| crate::usage_error("--nbuf exceeds u32::MAX"))?
            }
            "--out" => out = Some(value(i)?.to_string()),
            "--profile" => profile = Some(value(i)?.to_string()),
            "--csi2-regs" => {
                regs = match value(i)? {
                    "none" => None,
                    p => Some(PathBuf::from(p)),
                }
            }
            "--i2c" => {
                i2c_path = match value(i)? {
                    "none" => None,
                    p => Some(p.to_string()),
                }
            }
            "--inject-drop" => inject.drop_frame = Some(integer(i)?),
            "--inject-stall-at" => inject.stall_at = Some(integer(i)?),
            "--inject-stall-ms" => {
                inject.stall = Duration::try_from_secs_f64(number(i)? / 1000.0).map_err(|_| {
                    crate::usage_error("--inject-stall-ms exceeds the supported duration")
                })?
            }
            o => return Err(crate::usage_error(format!("unknown option {o}"))),
        }
        i += 2;
    }
    if !secs.is_finite() || secs <= 0.0 {
        return Err(crate::usage_error("--secs needs a finite positive number"));
    }
    if nbuf == 0 {
        return Err(crate::usage_error("--nbuf needs a positive integer"));
    }
    if capture_mode && out.is_none() && archive_options.is_none() {
        return Err(crate::usage_error("capture needs --out FILE or --archive FILE"));
    }
    if let (Some(out), Some(archive)) = (&out, &archive_options) {
        archive.require_distinct(std::path::Path::new(out))?;
    }
    *sidecar = out.as_ref().map(|p| {
        (
            std::path::PathBuf::from(format!("{p}.ledger.txt")),
            String::new(),
        )
    });
    let origin = Instant::now();
    let mut csi = ReceiverSampler::open(regs.as_deref(), receiver_helper, origin);
    // Registers are needed only for configuration, which these commands do not request.
    let (i2c, i2c_note) = match i2c_path.as_deref().map(I2c::open) {
        Some(Ok(r)) => (Some(r), "open".to_string()),
        Some(Err(e)) => (
            None,
            format!("unavailable ({e}): configuration requests are refused"),
        ),
        None => (None, "disabled (--i2c none)".to_string()),
    };

    let heap = heap_path(&profile_heap(profile.as_deref())?);
    let timed = csi.is_direct();
    let pre = csi.read(ReceiverPoint::Pre);
    let c0 = cpu_seconds();
    let t0 = Instant::now();
    let mut device = V4l2Device::open_clearing(&dev, nbuf, &heap, i2c, if no_clear { Clearing::OFF } else { Clearing::ON })
        .map_err(|e| format!("dmabuf stream on {dev} ({heap}): {e}"))?;
    let open_s = t0.elapsed().as_secs_f64();
    let buffer_bytes = device.stream().map_or(0, |s| s.buffer_bytes);
    let on = csi.read(ReceiverPoint::On);
    let cleared = unievent_backend_genx320::device::Ops::cleared(&mut device);
    let backend = Genx320::new(
        device,
        Options {
            inject,
            ..Options::default()
        },
    )?;
    let mut writer = match &out {
        Some(p) => {
            let mut w = RecordingOutput::create(p)?;
            w.write_all(raw_header_at(std::time::SystemTime::now()).as_bytes())?;
            Some(Spool::start(w, SPOOL_BYTES)?)
        }
        None => None,
    };
    let accounts = backend.accounts();
    // One lossless lane: a lane out of credit ends loudly instead of skipping packets.
    let mut cfg = live_config(nbuf, Options::default().max_packet as usize);
    if archive_options.is_some() {
        cfg.slots = cfg.slots.checked_add(archive_record::ARCHIVE_CREDITS + 8)
            .ok_or_else(|| crate::usage_error("archive lane exceeds session pool capacity"))?;
    }
    let mut builder = archive_record::builder(cfg).map_err(|e| format!("session: {e:?}"))?;
    #[cfg(test)]
    {
        // Hardware-boundary fixtures terminate through source/lane acknowledgments.
        // Their session waits are independent of the host's scheduling clock.
        let now = Instant::now();
        builder.clock(std::sync::Arc::new(move || now));
    }
    let lane = builder.subscribe("cli", Lane { credits: live_credits(nbuf), control: 8, policy: Policy::Required { fail: true } }).map_err(|e| format!("session: {e:?}"))?;
    let archive = archive_options.as_ref().map(|options| archive_record::Pending::attach(&mut builder, &backend.contract(), options)).transpose().map_err(|e| format!("archive startup: {e}"))?;
    let session = builder.start(backend);

    let mut decoder = Evt21Decoder::new().with_geometry(GENX320.width, GENX320.height);
    let mut follow = Follow::default();
    let (mut n, mut t_first, mut t_last) = (0u64, None::<i64>, 0i64);
    let mut sink = BatchSink::new(DEFAULT_CHUNK, |b: &EventBatch| {
        std::hint::black_box(b);
        count_batch(b, &mut n, &mut t_first, &mut t_last);
    });
    let (mut frames_seen, mut records_seen, mut payload_bytes) = (0u64, 0u64, 0u64);
    let (mut lost, mut lane_lost_seen, mut stopped) = (0u64, 0u64, false);
    let mut withheld = WithheldCounter::default();
    let mut source_end = None;
    let mut first = None;
    let mut last = None;
    let mut uncertain_after = None::<u64>;
    let mut stream0 = None::<(f64, f64, Option<HostCpu>)>;
    let (mut werr, mut unwritten) = (None::<std::io::Error>, 0u64);
    let ended = loop {
        #[cfg(not(test))]
        let stop_elapsed = t0.elapsed();
        #[cfg(test)]
        let stop_elapsed = Duration::ZERO; // the finite fixtures use the same frozen session clock
        if !stopped && stop_elapsed.as_secs_f64() >= secs {
            // The acquisition ends at the stop (the backend takes at most the frame it waits on), so the last counter
            // read is taken now, while the stream is still on: UNMATCHED after it is the shutdown's (the channel is
            // disabled at STREAMOFF); the other counters keep their pre-to-post window.
            last = Some(csi.read(ReceiverPoint::Last));
            session.stop();
            stopped = true;
        }
        let item = match lane.recv(Duration::from_millis(50)) {
            Ok(it) => it,
            Err(RecvError::Timeout) => continue,
            Err(_) => break None,
        };
        match item {
            Item::Packet(d) => {
                records_seen += 1;
                let keep_going = d.with(|p| {
                    if let Record::End {
                        last_committed_seq,
                        tail,
                    } = p.record
                    {
                        source_end = Some((last_committed_seq, tail));
                    }
                    follow.before(&p, &mut decoder);
                    // bytes the backend withheld from the stream as possibly lost, as the stream announces them
                    if let Some(e) = p.evidence.iter().find(|e| e.counter == WITHHELD_BYTES) {
                        withheld.observe(e);
                    }
                    let Record::RawPacket(bytes) = p.record else {
                        return true;
                    };
                    if frames_seen == 0 {
                        stream0 =
                            Some((t0.elapsed().as_secs_f64(), cpu_seconds(), HostCpu::read()));
                    }
                    frames_seen += 1;
                    payload_bytes += bytes.len() as u64;
                    if !stopped && first.is_none() {
                        first = Some(csi.read(ReceiverPoint::First));
                    }
                    decoder.decode(bytes, &mut sink);
                    record_payload_or_stop(
                        writer.as_mut(),
                        bytes,
                        &mut werr,
                        &mut unwritten,
                        || session.stop(),
                    )
                });
                if !keep_going {
                    break None;
                }
            }
            Item::Lost { first, last, by } => {
                let missed = last - first + 1;
                lost += missed;
                if by == LostBy::Lane { lane_lost_seen += missed; }
                decoder.gap();
            }
            Item::Skipped { lost: missed, .. } => {
                lost += missed;
                lane_lost_seen += missed;
                if missed > 0 { decoder.gap(); }
            }
            Item::Uncertain { after } => {
                uncertain_after = Some(after);
                decoder.gap();
            }
            Item::Ended(why) => break Some(why),
        }
    };
    if last.is_none() { last = Some(csi.read(ReceiverPoint::Last)); }
    // A terminal lane (Full included) does not end its source. Stop acquisition before joining and taking its ledger.
    session.stop();
    finish_sink(sink);
    let finished = session.finish(Duration::from_secs(5));
    let mut post = csi.read(ReceiverPoint::Post);
    if let Err(error) = csi.finish() { post.snap = Err(error); }
    let mid = std::mem::take(&mut csi.mid);
    let first = first.unwrap_or_else(|| Csi2Read {
        at_s: on.at_s, snap: Err("no frame captured before the stop".into()),
    });
    let last = last.expect("last read precedes source stop");
    let progress = match &finished { Ok(health) => health, Err(running) => &running.0 };
    let lane_lost = progress.lanes.iter().find(|lane| lane.name == "cli").map_or(lane_lost_seen, |lane| lane.lost);
    // The lane's terminal marks precede the stop: final health also counts records acquired after those marks.
    lost += lane_lost.saturating_sub(lane_lost_seen);
    // Preserve observed runtime progress before either finish or source accounting can fail. Packet counts do
    // not reveal sensor frames or source events; only the complete backend report can supply those populations.
    if let Some((_, text)) = sidecar.as_mut() {
        let mut ledger = unievent_evidence::LossLedger::new();
        ledger.anomaly(unievent_evidence::Stage::Capture, "source accounting unavailable", 1);
        if ended.as_ref().is_some_and(|reason| matches!(reason, unievent_session::Reason::Full | unievent_session::Reason::ControlOverflow)) {
            ledger.record_packets(unievent_evidence::Stage::Transport, unievent_evidence::Cause::QueueOverflow,
                lane_lost, unievent_evidence::Count::at_least(unievent_evidence::Unit::Events, 0));
        } else {
            ledger.record(unievent_evidence::Stage::Capture, unievent_evidence::Cause::Unknown,
                0, 0, unievent_evidence::Count::at_least(unievent_evidence::Unit::Events, 0), None);
        }
        *text = format!(
            "session_started=true report_incomplete=true source_accounting=\"unavailable\"\nframes=null source_events=null\n{}\nscope=\"cli\" received_records={records_seen} received_data_records={frames_seen} received_payload_bytes={payload_bytes} admitted_records={}\nledger={}\nledger_clean=false\nclean_except_declared=false\n",
            report_format::session(progress, lost, uncertain_after, ended.as_ref(), &i2c_note), progress.admitted, ledger.to_json());
    }
    let health = finished.map_err(|s| format!("session still running: {:?}", s.0))?;
    let archive_error = archive.and_then(|archive| archive.publish(&health).err());
    let wall = t0.elapsed().as_secs_f64();
    let cpu_end = cpu_seconds();
    let host_end = HostCpu::read();
    let cpu = cpu_end - c0;
    let Some(acc) = accounts
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .take()
    else {
        return Err(format!("the backend left no accounting (session ended {ended:?})").into());
    };
    let (decoder_acc, mut acct) = (acc.decoder, acc.acct);
    let recorded = writer.is_some();
    let mut writer = writer.and_then(|spool| {
        let (w, error, pending) = spool.finish();
        unwritten += pending;
        if error.is_some() { werr = error; }
        w
    });
    if recorded && writer.is_none() {
        if let Some(e) = &werr { acct.record_write_failure(e, unwritten); }
    }
    if let Some(w) = writer.as_mut() {
        if werr.is_none() {
            if let Err(e) = w.publish() {
                unwritten += w.buffer().len() as u64;
                werr = Some(e);
            }
        } else {
            // Pending bytes from before the payload error also did not reach the recording.
            unwritten += w.buffer().len() as u64;
        }
        if let Some(e) = &werr {
            acct.record_write_failure(e, unwritten);
        }
    }
    drop(writer);

    let (mut ledger, timing) = build_ledger(&decoder_acc, &acct);
    if matches!(ended, Some(unievent_session::Reason::Full | unievent_session::Reason::ControlOverflow)) {
        ledger.record_packets(unievent_evidence::Stage::Transport, unievent_evidence::Cause::QueueOverflow,
            lane_lost, unievent_evidence::Count::at_least(unievent_evidence::Unit::Events, 0));
    }
    let announced = withheld.declared_value();
    account_withheld(&mut ledger, announced, &acct, cleared);
    let csi = add_csi2(
        &mut ledger,
        &Csi2Reads {
            pre,
            on,
            first,
            mid,
            last,
            post,
            timed,
        },
    );
    let c = Decoder::counters(&decoder_acc);
    let a = &acct;
    let sensor_s = t_first.map_or(f64::NAN, |f| 1e-6 * (t_last - f) as f64);
    let mut report = String::new();
    let mut line = |s: String| {
        println!("{s}");
        report += &s;
        report.push('\n');
    };
    line("session_started=true report_incomplete=false source_accounting=\"available\"".into());
    line(format!(
        "api=\"event_vision_sdk_session\" mode={} events={n} wall_s={} ev_per_s={} cpu_pct={} sensor_s={} ev_per_sensor_s={}",
        report_format::text(if capture_mode { "capture" } else { "bench" }),
        report_format::number(wall, 3),
        report_format::number(n as f64 / wall, 0),
        report_format::number(100.0 * cpu / wall, 1),
        report_format::number(sensor_s, 3),
        report_format::number(n as f64 / sensor_s, 0)
    ));
    if let Some((w0, c1, h1)) = stream0 {
        let ws = wall - w0;
        // getrusage user+system of this process; host_* are /proc/stat totals over all CPUs and processes, in percent
        // of one core (irq = hard + soft interrupts, where the rp1-cfe receiver's work lands).
        let host = match (h1, host_end) {
            (Some(a), Some(b)) => format!(" host_busy_pct={} host_irq_pct={}", report_format::number(100.0 * b.busy_s(&a) / ws, 1), report_format::number(100.0 * b.irq_s(&a) / ws, 1)),
            _ => " host_busy_pct=null host_irq_pct=null".into(),
        };
        line(format!("open_s={} streaming_s={} cpu_pct_streaming={}{host}", report_format::number(open_s, 3), report_format::number(ws, 3), report_format::number(100.0 * (cpu_end - c1) / ws, 1)));
    }
    line(report_format::frames(a, &timing, wall, nbuf, buffer_bytes, &heap, &dev));
    line(format!(
        "scope=\"decoder\" words_before_base={} events_before_base={} reserved_words={} out_of_range_words={} out_of_range_events={} time_high_discrepancies={} time_loops={} time_high_jumps={} time_high_jump_us={} marker_mid_frame={}",
        c.words_before_base, c.events_before_base, c.reserved_words, c.out_of_range_words, c.out_of_range_events, c.time_high_discrepancies, c.time_loops, c.time_high_jumps, c.time_high_jump_us, c.marker_mid_frame
    ));
    if inject.drop_frame.is_some() {
        line(format!("scope=\"injected_drop\" frames={} bytes={} events={}", a.injected_frames, a.injected_bytes, a.injected_events));
    }
    if let Some(p) = &out {
        line(report_format::output(p, payload_bytes, a.write_error.as_deref()));
    }
    line(report_format::gaps(&timing));
    line(report_format::session(&health, lost, uncertain_after, ended.as_ref(), &i2c_note));
    line(format!("scope=\"cli\" received_records={records_seen} received_data_records={frames_seen} received_payload_bytes={payload_bytes} admitted_records={}", health.admitted));
    let announced_json = announced.map_or_else(|| "null".into(), |n| n.to_string());
    let verified_json = a.verified_empty_bytes.map_or_else(|| "null".into(), |n| n.to_string());
    let unproven_json = a.unproven_withheld_bytes.map_or_else(|| "null".into(), |n| n.to_string());
    line(format!(
        "scope=\"withheld_bytes\" announced_on_stream={announced_json} verified_empty_bytes={verified_json} unproven_withheld_bytes={unproven_json} marker_unresolved_bytes_in_ledger={} marker_unresolved_frames={}",
        c.marker_unresolved_bytes, c.marker_unresolved
    ));
    line(format!("csi2={}", report_format::text(&csi)));
    if let Some(options) = &archive_options {
        line(format!("archive={} archive_error={}", report_format::text(&options.path.to_string_lossy()), archive_error.as_ref().map_or_else(|| "null".into(), |e| report_format::text(&e.to_string()))));
    }
    line(format!("ledger={}", ledger.to_json()));
    let clean = clean(ended.as_ref(), lost, uncertain_after, &health.tail);
    let declared = declared_complete(&LiveCompletion {
        ended: ended.as_ref(),
        lane_lost: lost,
        received_data: frames_seen,
        lane_uncertain_after: uncertain_after,
        health: &health,
        source_end,
        announced,
        cleared,
        ledger: &ledger,
        acct: a,
        timing: &timing,
    });
    line(format!("ledger_clean={}", ledger.is_clean() && clean));
    let declared_clean = declared && ledger.is_clean_except_declared();
    line(format!("clean_except_declared={declared_clean}"));
    line(format!("declared_complete={declared}"));
    line(format!("ledger_state={}", report_format::text(ledger.state().as_str())));
    if declared && !ledger.is_clean() {
        line(format!("bounded_uncertainty=stopping_word max_bytes={} frames={} bytes={} verified_empty_bytes={verified_json} unproven_withheld_bytes={unproven_json} declared_startup_boundary={}", a.stopping_word_bound(cleared).unwrap_or(0), a.frames, announced.unwrap_or(0), !a.startup_continuous));
    }
    if let Some((_, text)) = sidecar.as_mut() {
        *text = report;
    }
    if let Some(error) = archive_error { return Err(format!("archive: {error} (ledger above records capture)").into()); }
    match (&werr, &ended) {
        (Some(e), _) => Err(format!("writing {}: {e} (ledger above records it)", out.unwrap_or_default()).into()),
        (None, _) if declared_clean => Ok(()),
        (None, _) if declared => Err(format!("capture ended with declared losses of unknown count (ledger state {}; ledger above records them)", ledger.state().as_str()).into()),
        (None, why) => Err(format!("capture ended {why:?} with source tail {:?} after {} frames, {lost} seqs lost to this lane (ledger above records it)", health.tail, a.frames).into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use unievent_session::{Reason, Tail};

    #[test]
    fn residual_events_counted() {
        // Regression: the last partial batch reaches the count before the sink goes.
        let mut n = 0u64;
        let mut sink = unievent_capture::BatchSink::new(1000, |b: &unievent_stream::EventBatch| {
            n += b.len() as u64
        });
        for t in 0..10 {
            unievent_core::Sink::cd_vector(&mut sink, 0, 0, 1, t, 1);
        }
        finish_sink(sink);
        assert_eq!(n, 10);
    }

    #[test]
    fn uncertain_source_tail_not_clean() {
        // Regression: a cable loss ends the lane SourceEnded with nothing lost to it, but the source's End said
        // uncertain: not clean.
        assert!(clean(
            Some(&Reason::SourceEnded),
            0,
            None,
            &Tail::Complete { last: 9 }
        ));
        assert!(!clean(
            Some(&Reason::SourceEnded),
            0,
            None,
            &Tail::Uncertain { last_committed: 9 }
        ));
    }
}

/// CPU seconds used by this process (user + system), from `getrusage(RUSAGE_SELF)`. Child processes (the
/// `sudo cat` fallback for the receiver counters) are not included.
#[cfg(target_os = "linux")]
pub fn cpu_seconds() -> f64 {
    // SAFETY: plain struct filled by the kernel.
    let mut u: libc::rusage = unsafe { core::mem::zeroed() };
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut u) };
    u.ru_utime.tv_sec as f64
        + 1e-6 * u.ru_utime.tv_usec as f64
        + u.ru_stime.tv_sec as f64
        + 1e-6 * u.ru_stime.tv_usec as f64
}

/// Whole-host CPU time from the first line of /proc/stat (USER_HZ ticks).
#[cfg(target_os = "linux")]
#[derive(Clone, Copy)]
struct HostCpu {
    busy: u64,
    irq: u64,
}

#[cfg(target_os = "linux")]
impl HostCpu {
    fn read() -> Option<Self> {
        let s = std::fs::read_to_string("/proc/stat").ok()?;
        let v: Vec<u64> = s
            .lines()
            .next()?
            .split_whitespace()
            .skip(1)
            .filter_map(|x| x.parse().ok())
            .collect();
        // user nice system idle iowait irq softirq steal ...
        if v.len() < 7 {
            return None;
        }
        Some(Self {
            busy: v.iter().sum::<u64>() - v[3] - v[4],
            irq: v[5] + v[6],
        })
    }
    fn hz() -> f64 {
        // SAFETY: sysconf has no preconditions.
        let t = unsafe { libc::sysconf(libc::_SC_CLK_TCK) };
        if t > 0 {
            t as f64
        } else {
            100.0
        }
    }
    fn busy_s(&self, earlier: &Self) -> f64 {
        self.busy.saturating_sub(earlier.busy) as f64 / Self::hz()
    }
    fn irq_s(&self, earlier: &Self) -> f64 {
        self.irq.saturating_sub(earlier.irq) as f64 / Self::hz()
    }
}

pub(crate) fn capture_device(uri: &str) -> Result<String, Box<dyn std::error::Error>> {
    let r = unievent_open::sources::resolve(uri)?;
    match r.scheme.as_str() {
        "camera" | "genx320" => Ok(r.target),
        s if !r.live => Err(crate::usage_error(format!("capture records a live camera; the {s}: source is finite: read it with `event-vision-sdk convert {uri} OUT`"))),
        s => Err(crate::usage_error(format!("capture cannot stream the live source {s}: in this build"))),
    }
}
