use crate::{Drops, Imx636, Link, TeeData, TeeQueue, GEOMETRY, IO_OVERRUN_BYTES, IO_OVERRUN_EVENTS, LOST_BYTES, OVERRUN_BYTES, OVERRUN_EVENTS, STALE_BYTES, TEARDOWN_ERRORS};
use std::io::{self, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::path::Path;
use std::time::{Duration, Instant};
use unievent_backend::{Discontinuity, Follow};
use unievent_contract::{Record, StreamTail};
use unievent_core::{Sink, Timestamp};
use unievent_evidence::{Cause, Count, Declaration, DecodeCounters, LossLedger, LossRecord, PollerId, Scoped, Spans, Stage, Unit};
use unievent_evt::{Decoder, Evt3Decoder, TimeBase};
use unievent_raw::{breaks_path, header_sha256, stopping_tail_is_vendor_only, write_breaks, Break, Sidecar, BREAKS_KEY, STOPPING_TAIL_MAX};
use unievent_session::{Builder, Config, Item, Lane, Policy, Reason, RecvError};

#[derive(Default)]
pub struct Counted(pub u64);

impl Sink for Counted {
    fn cd_vector(&mut self, _: u16, _: u16, _: u8, _: Timestamp, mask: u32) {
        self.0 += u64::from(mask.count_ones());
    }
    fn trigger(&mut self, _: Timestamp, _: u8, _: bool) {}
    fn others(&mut self, _: Timestamp, _: u16, _: u32) {}
    fn clock_epoch(&mut self, _: unievent_core::ClockEpoch, _: i64) {}
    fn flush(&mut self) {}
}

pub struct Summary {
    pub bytes: u64,
    pub packets: u64,
    pub events: u64,
    pub seconds: f64,
    pub overrun_bytes: u64,
    pub stale_bytes: u64,
    pub lost_bytes: u64,
    pub teardown_errors: u64,
    pub fresh_decoders: u64,
    pub lane_lost: u64,
    pub refused: u64,
    pub tail: Option<StreamTail>,
    pub lost: Option<String>,
    pub breaks: Vec<Break>,
    pub mask: Vec<(u16, u16)>,
    pub ledger: LossLedger,
    pub header_sha256: String,
    pub stopping_tail: Vec<u8>,
    pub drops: Drops,
    pub resync_events: u64,
    pub time_high_jumps: u64,
    pub time_high_jump_us: u64,
    pub truncated_bytes: u64,
    pub odd_packets: u64,
}

impl Summary {
    pub fn events_bound(&self) -> (u64, Option<u64>) {
        let lo = self.drops.events;
        let open = self.lane_lost > 0 || self.lost.is_some() || self.time_high_jumps > 0 || self.ledger.records().iter().any(|r| r.cause == Cause::ReservedWord)
            || self.odd_packets > 0
            || self.breaks.iter().any(|b| b.bytes.is_none_or(|n| n % 2 == 1));
        let source = dropped_events(self.lost_bytes).hi();
        let hi = if open { None } else { source.map(|s| lo + self.resync_events + s) };
        (lo, hi)
    }

    pub fn clean(&self) -> bool {
        self.declared() && self.ledger.is_clean_except_declared()
    }

    pub fn declared(&self) -> bool {
        self.tail == Some(StreamTail::Complete)
            && self.overrun_bytes == 0
            && self.lost_bytes == 0
            && self.teardown_errors == 0
            && self.lane_lost == 0
            && self.refused == 0
            && self.lost.is_none()
            && self.ledger.is_declared()
    }

    pub fn exit_code(&self) -> i32 {
        if self.clean() { 0 } else { 1 }
    }

    pub fn lost_text(&self) -> String {
        let mut parts: Vec<String> = self.lost.iter().cloned().collect();
        let d = self.drops;
        if d.bytes > d.io_bytes {
            parts.push(format!("transport_overrun bytes={} events={}", d.bytes - d.io_bytes, d.events - d.io_events));
        }
        if d.io_bytes > 0 {
            parts.push(format!("storage_overrun bytes={} events={}", d.io_bytes, d.io_events));
        }
        if self.resync_events > 0 {
            parts.push(format!("decoder_resync events={}", self.resync_events));
        }
        if self.time_high_jumps > 0 {
            parts.push(format!("sensor_time_hole holes={} us={} events=[0,unbounded]", self.time_high_jumps, self.time_high_jump_us));
        }
        if self.lost_bytes > 0 {
            let c = dropped_events(self.lost_bytes);
            parts.push(format!("source_error bytes={} events=[{},{}]", self.lost_bytes, c.lo(), c.hi().map_or("unbounded".into(), |h| h.to_string())));
        }
        if self.lane_lost > 0 {
            parts.push(format!("lane packets={} events=[0,unbounded]", self.lane_lost));
        }
        if self.refused > 0 {
            parts.push(format!("refused packets={}", self.refused));
        }
        if parts.is_empty() { "none".into() } else { parts.join("; ") }
    }

    pub fn report(&self) -> String {
        let tail = match self.tail {
            Some(StreamTail::Complete) => "complete".to_string(),
            Some(StreamTail::Uncertain(c)) => format!("uncertain(events>={})", c.lo()),
            None => "missing".to_string(),
        };
        let rate = if self.seconds > 0.0 { self.events as f64 / self.seconds } else { 0.0 };
        format!(
            "source=imx636\nseconds={:.3}\npackets={}\nbytes={}\nevents={}\nevents_per_s={rate:.0}\noverrun_bytes={}\nstale_bytes={}\nlost_bytes={}\nteardown_errors={}\nfresh_decoders={}\nbreaks={}\npixel_mask={}\nlane_lost={}\nrefused={}\ntail={tail}\nlost={}\nledger={}\nledger_clean={}\nclean_except_declared={}\nclean={}\n",
            self.seconds,
            self.packets,
            self.bytes,
            self.events,
            self.overrun_bytes,
            self.stale_bytes,
            self.lost_bytes,
            self.teardown_errors,
            self.fresh_decoders,
            self.breaks.len(),
            mask_text(&self.mask),
            self.lane_lost,
            self.refused,
            self.lost_text(),
            self.ledger.to_json(),
            self.ledger.is_clean(),
            self.ledger.is_clean_except_declared(),
            self.clean(),
        ) + &{
            let (lo, hi) = self.events_bound();
            format!(
                "truncated_bytes={}\noverrun_events={}\nio_overrun_bytes={}\nio_overrun_events={}\nresync_events={}\ntime_high_jumps={}\ntime_high_jump_us={}\nevents_bound=[{lo},{}]\n",
                self.truncated_bytes,
                self.drops.events,
                self.drops.io_bytes,
                self.drops.io_events,
                self.resync_events,
                self.time_high_jumps,
                self.time_high_jump_us,
                hi.map_or("unbounded".into(), |h| h.to_string()),
            )
        }
    }
}

pub fn dropped_events(bytes: u64) -> Count {
    unievent_evt::EvtFormat::Evt3.events_in_bytes(bytes)
}

pub const MASK_KEY: &str = "event_vision_sdk_pixel_mask";

pub fn mask_text(mask: &[(u16, u16)]) -> String {
    if mask.is_empty() {
        return "none".into();
    }
    mask.iter().map(|(x, y)| format!("{x}:{y}")).collect::<Vec<_>>().join(",")
}

/// Pixels to mask, one `x,y` per line (`#` starts a comment), as the live prototype's `hot_pixels.csv`.
pub fn read_mask(text: &str) -> io::Result<Vec<(u16, u16)>> {
    let bad = |l: &str| io::Error::new(io::ErrorKind::InvalidData, format!("mask line {l:?}: want x,y"));
    text.lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(|l| {
            let mut f = l.split(',').map(str::trim);
            let x = f.next().and_then(|v| v.parse().ok()).ok_or_else(|| bad(l))?;
            let y = f.next().and_then(|v| v.parse().ok()).ok_or_else(|| bad(l))?;
            Ok((x, y))
        })
        .collect()
}

pub fn header(serial: Option<&str>) -> unievent_raw::RawHeader {
    let mut fields: Vec<(String, String)> = [
        ("evt", "3.0"),
        ("format", "EVT3;height=720;width=1280"),
        ("geometry", "1280x720"),
        ("integrator_name", "IDS Imaging Development Systems GmbH"),
        ("plugin_name", "event-vision-sdk-backend-imx636"),
        (BREAKS_KEY, "sidecar"),
    ]
    .iter()
    .map(|&(k, v)| (k.to_string(), v.to_string()))
    .collect();
    if let Some(s) = serial {
        fields.push(("serial_number".into(), s.into()));
    }
    unievent_raw::RawHeader { fields, header_bytes: 0 }
}

pub fn decoder() -> Evt3Decoder {
    Evt3Decoder::new(GEOMETRY).with_time_base(TimeBase::Absolute)
}

impl Summary {
    pub fn sidecar(&self) -> Sidecar {
        Sidecar { header_sha256: self.header_sha256.clone(), payload_bytes: self.bytes, breaks: self.breaks.clone(), tail_uncertain: self.tail != Some(StreamTail::Complete) || self.lost.is_some(), stopping_tail: self.stopping_tail.clone() }
    }
}

pub fn write_sidecar(raw: &Path, s: &Summary) -> io::Result<()> {
    let mut f = io::BufWriter::new(std::fs::File::create(breaks_path(raw))?);
    write_breaks(&mut f, &s.sidecar())?;
    f.flush()
}

pub const SESSION: Config = Config {
    slots: 1024,
    slot_bytes: 1 << 16,
    max_bytes: 1 << 16,
    reserve: 8,
    poll: Duration::from_millis(5),
    stall: Duration::from_millis(500),
    dead: Duration::from_secs(5),
    drain: Duration::from_secs(4),
};

pub const RECORD_LANE: Lane = Lane { credits: 768, control: 8, policy: Policy::Required { fail: true } };

pub fn raw_header(serial: Option<&str>, mask: &[(u16, u16)]) -> unievent_raw::RawHeader {
    let mut h = header(serial);
    h.fields.push((MASK_KEY.into(), mask_text(mask)));
    h
}

fn write_head(h: &unievent_raw::RawHeader, out: &mut impl Write) -> io::Result<String> {
    let mut head = Vec::new();
    h.write(&mut head)?;
    out.write_all(&head)?;
    Ok(header_sha256(&head))
}

struct Track {
    start: Instant,
    d: Evt3Decoder,
    sink: Counted,
    counters: DecodeCounters,
    bytes: u64,
    packets: u64,
    fresh: u64,
    stamps: Vec<u64>,
    breaks: Vec<Break>,
    last: [u8; 8],
    written: io::Result<()>,
    empty_tail: Option<u64>,
    stopping_tail: Vec<u8>,
    head_sha256: String,
    first: Option<DecodeCounters>,
    writing: Arc<AtomicBool>,
    high: Option<u16>,
    odd: Option<u8>,
    jumps: u64,
    jump_us: u64,
    odd_packets: u64,
}

fn resync(total: &DecodeCounters, first: &DecodeCounters) -> u64 {
    (total.events_before_base - first.events_before_base) + (total.invalid_vector_events - first.invalid_vector_events)
}

struct Losses {
    drops: Drops,
    overrun: u64,
    stale: u64,
    lost_bytes: u64,
    teardown: u64,
    lane_lost: u64,
    refused: u64,
    tail: Option<StreamTail>,
    lost: Option<String>,
}

impl Track {
    fn new(start: Instant, head_sha256: String, writing: Arc<AtomicBool>) -> Self {
        Track {
            start,
            d: decoder(),
            sink: Counted::default(),
            counters: DecodeCounters::default(),
            bytes: 0,
            packets: 0,
            fresh: 0,
            stamps: Vec::with_capacity(2),
            breaks: Vec::new(),
            last: [0; 8],
            written: Ok(()),
            empty_tail: None,
            stopping_tail: Vec::new(),
            head_sha256,
            first: None,
            writing,
            high: None,
            odd: None,
            jumps: 0,
            jump_us: 0,
            odd_packets: 0,
        }
    }

    fn cut(&mut self, bytes: Option<u64>, packets: Option<u64>, events: Option<u64>) {
        self.d.finish(&mut self.sink);
        self.first.get_or_insert(*self.d.counters());
        self.counters.add(self.d.counters());
        self.d = decoder();
        self.fresh += 1;
        (self.high, self.odd) = (None, None);
        self.breaks.push(Break { offset: self.bytes, bytes, packets, events });
    }

    fn watch(&mut self, raw: &[u8]) {
        let mut see = |w: u16, high: &mut Option<u16>| {
            if w >> 12 != 0x8 {
                return;
            }
            let v = w & 0x0FFF;
            if let Some(p) = *high {
                let step = (v + 0x1000 - p) & 0x0FFF;
                if step > 1 && step < 0x0800 {
                    self.jumps += 1;
                    self.jump_us += u64::from(step - 1) << 12;
                }
            }
            *high = Some(v);
        };
        let mut high = self.high;
        let mut rest = raw;
        if let (Some(b0), Some(&b1)) = (self.odd.take(), rest.first()) {
            see(u16::from_le_bytes([b0, b1]), &mut high);
            rest = &rest[1..];
        }
        let words = rest.chunks_exact(2);
        if let [b] = words.remainder() {
            self.odd = Some(*b);
        }
        for w in words {
            see(u16::from_le_bytes([w[0], w[1]]), &mut high);
        }
        self.high = high;
    }

    fn push(&mut self, raw: &[u8], out: &mut impl Write) {
        if self.stamps.len() < 2 {
            self.stamps.push(self.start.elapsed().as_micros() as u64);
        }
        self.d.decode(raw, &mut self.sink);
        self.watch(raw);
        self.odd_packets += (raw.len() % 2) as u64;
        if self.written.is_ok() {
            self.writing.store(true, Ordering::SeqCst);
            self.written = out.write_all(raw);
            self.writing.store(false, Ordering::SeqCst);
        }
        let n = raw.len().min(8);
        self.last.copy_within(n.., 0);
        self.last[8 - n..].copy_from_slice(&raw[raw.len() - n..]);
        self.bytes += raw.len() as u64;
        self.packets += 1;
    }

    fn close(&mut self) -> io::Result<()> {
        std::mem::replace(&mut self.written, Ok(()))?;
        let pending = self.d.pending_bytes();
        let stopping_tail = self.last[8 - pending.min(8)..].to_vec();
        let empty_tail = pending as u64 <= STOPPING_TAIL_MAX && stopping_tail_is_vendor_only(&stopping_tail);
        self.d.finish(&mut self.sink);
        let mut c = *self.d.counters();
        if empty_tail {
            c.truncated_bytes -= pending as u64;
            self.empty_tail = Some(pending as u64);
            self.stopping_tail = stopping_tail;
        }
        self.first.get_or_insert(c);
        self.counters.add(&c);
        Ok(())
    }

    fn summary(self, seconds: f64, mask: Vec<(u16, u16)>, l: Losses) -> Summary {
        let mut ledger = LossLedger::new();
        if let [t0, t1] = self.stamps[..] {
            if t0 < t1 {
                let r = LossRecord { stage: Stage::Capture, cause: Cause::DeclaredStartupGap, frames: 1, packets: 0, words: 0, bytes: 0, events: Count::at_least(Unit::Events, 0), first_offset: None };
                let id = ledger.witness(r, Spans { poll: Some(Scoped { scope: PollerId(0), start: t0, end: t1 }), ..Spans::default() });
                ledger.declare(id, Declaration::StartupBoundary);
            }
        }
        if !mask.is_empty() {
            let r = LossRecord { stage: Stage::Capture, cause: Cause::IntentionalFilter, frames: 0, packets: 0, words: 0, bytes: 0, events: Count::at_least(Unit::Events, 0), first_offset: None };
            let id = ledger.witness(r, Spans::default());
            ledger.declare(id, Declaration::SensorFilter { pixels: mask.len() as u32 });
        }
        if let Some(pending) = self.empty_tail {
            let r = LossRecord { stage: Stage::Capture, cause: Cause::VerifiedEmptyTail, frames: 0, packets: 0, words: 0, bytes: pending, events: Count::exact(Unit::Events, 0), first_offset: None };
            let id = ledger.witness(r, Spans::default());
            ledger.declare(id, Declaration::StoppingBytes { max_bytes: STOPPING_TAIL_MAX });
        }
        ledger.add_decoder(&self.counters, true);
        let d = l.drops;
        if d.bytes > d.io_bytes {
            ledger.record(Stage::Transport, Cause::QueueOverflow, 0, d.bytes - d.io_bytes, Count::exact(Unit::Events, d.events - d.io_events), None);
        }
        if d.io_bytes > 0 {
            ledger.record(Stage::Io, Cause::QueueOverflow, 0, d.io_bytes, Count::exact(Unit::Events, d.io_events), None);
        }
        if self.jumps > 0 {
            ledger.record(Stage::Capture, Cause::SensorTimeHole, 0, 0, Count::at_least(Unit::Events, 0), None);
        }
        if l.lost_bytes > 0 {
            ledger.record(Stage::Capture, Cause::SourceError, 0, l.lost_bytes, dropped_events(l.lost_bytes), None);
        }
        if l.lane_lost > 0 {
            ledger.record_packets(Stage::Transport, Cause::QueueOverflow, l.lane_lost, Count::at_least(Unit::Events, 0));
        }
        if l.lost.is_some() {
            ledger.record_frames(Stage::Capture, Cause::SourceError, 0, 0, 0, Count::at_least(Unit::Events, 0), None);
        }
        Summary {
            bytes: self.bytes,
            packets: self.packets,
            events: self.sink.0,
            seconds,
            overrun_bytes: l.overrun,
            stale_bytes: l.stale,
            lost_bytes: l.lost_bytes,
            teardown_errors: l.teardown,
            fresh_decoders: self.fresh,
            lane_lost: l.lane_lost,
            refused: l.refused,
            tail: l.tail,
            lost: l.lost,
            breaks: self.breaks,
            mask,
            ledger,
            header_sha256: self.head_sha256,
            stopping_tail: self.stopping_tail,
            drops: d,
            resync_events: self.first.map_or(0, |f| resync(&self.counters, &f)),
            time_high_jumps: self.jumps,
            time_high_jump_us: self.jump_us,
            truncated_bytes: self.counters.truncated_bytes,
            odd_packets: self.odd_packets,
        }
    }
}

pub fn record<L: Link>(b: Imx636<L>, out: &mut impl Write, secs: Duration) -> io::Result<Summary> {
    let mask = b.mask().to_vec();
    let writing = b.writing();
    writing.store(true, Ordering::SeqCst);
    let head = write_head(&raw_header(b.serial(), &mask), out)?;
    writing.store(false, Ordering::SeqCst);
    let mut builder = Builder::new(SESSION).map_err(|e| io::Error::other(format!("session: {e:?}")))?;
    let lane = builder.subscribe("record", RECORD_LANE).map_err(|e| io::Error::other(format!("session: {e:?}")))?;
    let start = Instant::now();
    let session = builder.start(b);
    let mut follow = Follow::default();
    let mut k = Track::new(start, head, writing);
    let (mut overrun, mut stale, mut lost_bytes, mut teardown, mut lane_lost) = (0u64, 0u64, 0u64, 0u64, 0u64);
    let mut drops = Drops::default();
    let mut events_at_break = 0u64;
    let mut tail = None;
    let mut lost = None;
    let mut stopped = false;
    let (mut overrun_at_break, mut lane_pending) = (0u64, 0u64);
    loop {
        if !stopped && start.elapsed() >= secs {
            session.stop();
            stopped = true;
        }
        match lane.recv(Duration::from_millis(50)) {
            Ok(Item::Packet(delivery)) => delivery.with(|p| {
                for e in p.evidence.iter() {
                    match (e.counter, e.value) {
                        (OVERRUN_BYTES, Some(v)) => overrun = overrun.max(v),
                        (STALE_BYTES, Some(v)) => stale = stale.max(v),
                        (LOST_BYTES, Some(v)) => lost_bytes = lost_bytes.max(v),
                        (TEARDOWN_ERRORS, Some(v)) => teardown = teardown.max(v),
                        (OVERRUN_EVENTS, Some(v)) => drops.events = drops.events.max(v),
                        (IO_OVERRUN_BYTES, Some(v)) => drops.io_bytes = drops.io_bytes.max(v),
                        (IO_OVERRUN_EVENTS, Some(v)) => drops.io_events = drops.io_events.max(v),
                        _ => {}
                    }
                }
                match p.record {
                    Record::RawPacket(raw) => {
                        let seen = follow.before(&p);
                        if !matches!(seen, Discontinuity::None) || lane_pending > 0 {
                            let dropped = matches!(seen, Discontinuity::Gap | Discontinuity::Possible).then_some(overrun - overrun_at_break);
                            let events = (lane_pending == 0 && dropped.is_some()).then_some(drops.events - events_at_break);
                            k.cut(if lane_pending > 0 { None } else { dropped }, (lane_pending > 0).then_some(lane_pending), events);
                            (overrun_at_break, lane_pending, events_at_break) = (overrun, 0, drops.events);
                        }
                        k.push(raw, out);
                    }
                    Record::End { tail: t, .. } => tail = Some(t),
                    _ => {}
                }
            }),
            Ok(Item::Lost { first, last, .. }) => {
                lane_lost += last + 1 - first;
                lane_pending += last + 1 - first;
            }
            Ok(Item::Skipped { lost: n, .. }) => {
                lane_lost += n;
                lane_pending += n;
            }
            Ok(Item::Uncertain { .. }) => tail = Some(StreamTail::Uncertain(Count::at_least(Unit::Events, 0))),
            Ok(Item::Ended(reason)) => {
                if reason != Reason::SourceEnded {
                    lost = Some(format!("{reason:?}"));
                }
                break;
            }
            Err(RecvError::Timeout) => {}
            Err(e) => {
                lost = Some(format!("{e:?}"));
                break;
            }
        }
    }
    if overrun > overrun_at_break || lane_pending > 0 {
        k.breaks.push(Break {
            offset: k.bytes,
            bytes: if lane_pending > 0 { None } else { Some(overrun - overrun_at_break) },
            packets: (lane_pending > 0).then_some(lane_pending),
            events: (lane_pending == 0).then_some(drops.events - events_at_break),
        });
    }
    k.close()?;
    drops.bytes = overrun;
    let seconds = start.elapsed().as_secs_f64();
    let health = session.finish(Duration::from_secs(10)).map_err(|_| io::Error::other("the capture session did not finish within 10 s"))?;
    if health.refused > 0 || health.oversize > 0 {
        lost.get_or_insert_with(|| format!("session refused {} and dropped {} oversize packets", health.refused, health.oversize));
    }
    if !matches!(tail, Some(StreamTail::Complete)) && lost.is_none() {
        lost = Some("the source ended uncertain".into());
    }
    let refused = health.refused + health.oversize;
    Ok(k.summary(seconds, mask, Losses { drops, overrun, stale, lost_bytes, teardown, lane_lost, refused, tail, lost }))
}

/// Records the second sink of a capture opened with `Options::tee`, with its own header, breaks and losses.
pub fn record_tee(t: TeeQueue, serial: Option<&str>, mask: Vec<(u16, u16)>, out: &mut impl Write) -> io::Result<Summary> {
    let writing = t.writing();
    writing.store(true, Ordering::SeqCst);
    let head = write_head(&raw_header(serial, &mask), out)?;
    writing.store(false, Ordering::SeqCst);
    let mut k = Track::new(Instant::now(), head, writing);
    let (mut seen, mut seen_events) = (0u64, 0u64);
    while let Some(TeeData { bytes, overrun_bytes, drops }) = t.recv() {
        if overrun_bytes != seen {
            k.cut(Some(overrun_bytes - seen), None, Some(drops.events - seen_events));
            (seen, seen_events) = (overrun_bytes, drops.events);
        }
        k.push(&bytes, out);
    }
    let (overrun, lost_bytes, drops) = (t.overrun_bytes(), t.lost_bytes(), t.drops());
    if overrun > seen {
        k.breaks.push(Break { offset: k.bytes, bytes: Some(overrun - seen), packets: None, events: Some(drops.events - seen_events) });
    }
    k.close()?;
    let seconds = k.start.elapsed().as_secs_f64();
    let uncertain = || Some(StreamTail::Uncertain(Count::at_least(Unit::Events, 0)));
    let (tail, lost) = match t.ended() {
        Some(Ok(true)) if lost_bytes == 0 => (Some(StreamTail::Complete), None),
        Some(Err(e)) => (uncertain(), Some(e)),
        _ => (uncertain(), Some("the source ended uncertain".to_string())),
    };
    Ok(k.summary(seconds, mask, Losses { drops, overrun, stale: t.stale_bytes(), lost_bytes, teardown: 0, lane_lost: 0, refused: 0, tail, lost }))
}
