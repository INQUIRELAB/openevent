//! I2, terminal uncertainty is told independently. A reader may call a stream complete only when the source's own
//! end record survived, says complete, and nothing after it was lost; otherwise the tail is uncertain from the last
//! sequence-consuming packet that survived: data or a control record (config, clock, watermark, a heartbeat with
//! counter readings), never a bare heartbeat, which repeats the last number. A heartbeat proves liveness, never
//! completeness. After a process death nobody writes the end record, so the reader must derive "uncertain" from its
//! absence.
//!
//! Today's code: the MCAP recorder's archive, read back by `unievent_record::recover` from the bytes that survived
//! (the file cut at every offset), and the durability state the recorder names for each record.
//!
//! The session (phase B4) reads its stream's tail by the same rule: `today_i2_heartbeat_proves_liveness_only`.

use std::io;
use unievent_conformance::archive::{declaration, end, heartbeat, raw_at, small, NullProbe, Session, RECORDING_ID};
use unievent_contract::{Packet, Progress, Record, Tail};
use unievent_record::{recover, Body, CloseReason, Durability, JsonValue, Mode, Recorder, Recovery, Storage};
use unievent_core::count::{Count, Unit};

/// A record as the reader finds it after the run, with its sequence number.
enum Rec {
    Data(u64),
    /// A control record; it takes the next number like data.
    Control(u64),
    /// A bare heartbeat: it repeats the last number published.
    Heartbeat(#[allow(dead_code)] u64),
    End { last_committed: u64, tail: Tail },
}

#[derive(Debug)]
enum Verdict {
    Complete { last: u64 },
    Uncertain { last_committed: u64 },
}

/// The model. `sent` is the last number the source published before its end record (the truth), `survived` what the
/// reader finds, `verdict` what it concludes.
fn told(sent: u64, survived: &[Rec], verdict: &Verdict) -> bool {
    let last = survived.iter().filter_map(|r| match r { Rec::Data(s) | Rec::Control(s) => Some(*s), _ => None }).max().unwrap_or(0);
    match *verdict {
        Verdict::Uncertain { last_committed } => last_committed == last,
        Verdict::Complete { last: l } => {
            l == last && sent == last && matches!(survived.last(), Some(Rec::End { last_committed, tail: Tail::Complete }) if *last_committed == last)
        }
    }
}

// ---- planted defects ----

#[test]
fn plant_i2_heartbeat_closes_stream() {
    let survived = [Rec::Data(1), Rec::Data(2), Rec::Heartbeat(2)];
    assert!(!told(3, &survived, &Verdict::Complete { last: 2 }));
    assert!(told(3, &survived, &Verdict::Uncertain { last_committed: 2 }));
}

#[test]
fn plant_i2_end_record_relies_on_lost_batch() {
    // Batch 3 was lost; an end record written without knowing that says complete.
    let end = |tail| [Rec::Data(1), Rec::Data(2), Rec::End { last_committed: 2, tail }];
    assert!(!told(3, &end(Tail::Complete), &Verdict::Complete { last: 2 }));
    assert!(told(3, &end(Tail::Uncertain(Count::at_least(Unit::Packets, 1))), &Verdict::Uncertain { last_committed: 2 }));
}

#[test]
fn plant_i2_missing_end_reads_complete() {
    // Right by luck is still wrong: nothing that survived says the stream ended.
    assert!(!told(2, &[Rec::Data(1), Rec::Data(2)], &Verdict::Complete { last: 2 }));
    assert!(told(2, &[Rec::Data(1), Rec::Data(2), Rec::End { last_committed: 2, tail: Tail::Complete }], &Verdict::Complete { last: 2 }));
}

#[test]
fn plant_i2_control_packet_uncounted() {
    // A configuration record after the last data takes number 2: the committed position is 2, not the last data's 1.
    let survived = [Rec::Data(1), Rec::Control(2), Rec::End { last_committed: 2, tail: Tail::Complete }];
    assert!(!told(2, &survived, &Verdict::Uncertain { last_committed: 1 }));
    assert!(told(2, &survived, &Verdict::Complete { last: 2 }));
}

// ---- durability points (not modeled in phase A) ----

/// The model, durability points: for each record at one instant, the state the recorder names, whether its bytes
/// are in the file, and whether a sync that returned success covers them. "Committed" alone names nothing: the name
/// is the state that holds (durable when synced, chunk_closed when in the file but unsynced, written in memory).
fn durability_named(claims: &[(Durability, bool, bool)]) -> bool {
    claims.iter().all(|&(claim, in_file, synced)| match claim {
        Durability::Durable => synced,
        Durability::ChunkClosed => in_file && !synced,
        Durability::Written => !in_file,
    })
}

/// The model, acknowledgments: `acks` are the file's `(sync_index, ord_through)` in order, `syncs[i]` the outcome of
/// sync i + 1: the largest ord in the file when it was issued, or `None` when it failed. Each acknowledgment names a
/// sync that returned success, the next number after the one before, with no failure before it, and exactly the
/// records that sync covered.
fn acks_follow_syncs(acks: &[(u64, u64)], syncs: &[Option<u64>]) -> bool {
    let first_failure = syncs.iter().position(Option::is_none).map_or(u64::MAX, |i| i as u64 + 1);
    acks.windows(2).all(|w| w[1].0 > w[0].0)
        && acks.iter().all(|&(i, through)| i >= 1 && i < first_failure && syncs.get(i as usize - 1) == Some(&Some(through)))
}

#[test]
fn plant_i2_durable_before_sync() {
    assert!(!durability_named(&[(Durability::Durable, true, false)]));
    assert!(durability_named(&[(Durability::ChunkClosed, true, false), (Durability::Durable, true, true), (Durability::Written, false, false)]));
}

#[test]
fn plant_i2_flushed_while_in_memory() {
    assert!(!durability_named(&[(Durability::ChunkClosed, false, false)]));
    assert!(durability_named(&[(Durability::Written, false, false)]));
}

#[test]
fn plant_i2_ack_without_its_sync() {
    // an acknowledgment of a sync that failed, one after a failure, one from 0, one covering more than its sync
    assert!(!acks_follow_syncs(&[(1, 4)], &[None]));
    assert!(!acks_follow_syncs(&[(1, 4), (3, 9)], &[Some(4), None, Some(9)]));
    assert!(!acks_follow_syncs(&[(0, 4)], &[Some(4)]));
    assert!(!acks_follow_syncs(&[(1, 5)], &[Some(4)]));
    assert!(acks_follow_syncs(&[(1, 4), (2, 9)], &[Some(4), Some(9), None]));
}

// ---- today's code: the MCAP recorder (unievent-record) ----

/// A file layer that keeps the bytes and every sync's length and outcome, failing sync number `fail`.
struct Faulty {
    data: Vec<u8>,
    syncs: Vec<(usize, bool)>,
    fail: usize,
}

impl Storage for Faulty {
    fn write_all(&mut self, b: &[u8]) -> io::Result<()> {
        self.data.extend_from_slice(b);
        Ok(())
    }
    fn sync_data(&mut self) -> io::Result<()> {
        let ok = self.syncs.len() + 1 != self.fail;
        self.syncs.push((self.data.len(), ok));
        if ok { Ok(()) } else { Err(io::Error::from_raw_os_error(5)) }
    }
}

/// The ords `point_in_time` returns from `bytes`.
fn ords(bytes: &[u8]) -> Vec<u64> {
    recover(bytes, Mode::PointInTime, &[], &[]).map(|r| r.records.iter().map(|r| r.ord).collect()).unwrap_or_default()
}

#[test]
fn today_i2_durability_point() {
    for fail in [0, 3] {
        let d = declaration(1, 1, true);
        let faulty = Faulty { data: Vec::new(), syncs: Vec::new(), fail };
        let mut rec = Recorder::open(faulty, small(700), &mut NullProbe, RECORDING_ID, 1, 2).unwrap();
        rec.source(&d, 3).unwrap();
        let mut reported_sync_failure = false;
        for seq in 1..=24u64 {
            let last = match rec.packet(&raw_at(&d, seq, &[seq as u8; 90], 0), 100 * seq) {
                Ok(last) => last,
                Err(unievent_record::RecordError::Io(error)) => {
                    assert_eq!(fail, 3, "unexpected storage failure");
                    assert_eq!(error.raw_os_error(), Some(5), "sync failure lost its original errno");
                    reported_sync_failure = true;
                    break;
                }
                Err(error) => panic!("unexpected recording error: {error:?}"),
            };
            let f = rec.storage();
            let in_file = ords(&f.data);
            let synced = f.syncs.iter().rev().find(|s| s.1).map_or(Vec::new(), |s| ords(&f.data[..s.0]));
            let claims: Vec<_> = (1..=last).map(|o| (rec.durability(o).expect("accepted ordinal has no durability state"), in_file.contains(&o), synced.contains(&o))).collect();
            assert!(durability_named(&claims), "fail {fail}, after ord {last}: states named {claims:?}");
        }
        assert_eq!(reported_sync_failure, fail == 3, "planted sync failure was swallowed");
        let (f, _) = rec.close(CloseReason::Stop, 9999).unwrap();
        let acks: Vec<(u64, u64)> = recover(&f.data, Mode::PointInTime, &[], &[])
            .map(|r| {
                r.records
                    .iter()
                    .filter_map(|r| match &r.body {
                        Body::Json { t, value } if t == "durable_up_to" => Some((dec(value, "sync_index"), dec(value, "ord_through"))),
                        _ => None,
                    })
                    .collect()
            })
            .unwrap_or_default();
        let syncs: Vec<Option<u64>> = f.syncs.iter().map(|s| s.1.then(|| ords(&f.data[..s.0]).last().copied().unwrap_or(0))).collect();
        assert!(!acks.is_empty() && acks_follow_syncs(&acks, &syncs), "fail {fail}: acknowledgments {acks:?}, syncs {syncs:?}");
    }
}

fn dec(v: &JsonValue, k: &str) -> u64 {
    v[k].as_str().and_then(|s| s.parse().ok()).unwrap_or(u64::MAX)
}

// ---- today's code: terminal uncertainty from the archive ----

/// The reader's view of one boot as the model's records and verdict.
fn verdict_of(r: &Recovery, stream: u32, boot: u64) -> (Vec<Rec>, Verdict) {
    let survived = r
        .records
        .iter()
        .filter(|x| x.ord <= r.k)
        .filter_map(|x| match &x.body {
            Body::Packet { stream: s, boot: b, bytes, .. } if (*s, *b) == (stream, boot) => Packet::decode(bytes).ok().map(|p| match p.record {
                Record::End { last_committed_seq, tail } => Rec::End { last_committed: last_committed_seq, tail },
                Record::Progress(Progress::Heartbeat) if p.evidence.is_empty() && p.extensions.is_empty() => Rec::Heartbeat(p.seq),
                Record::RawPacket(_) | Record::Decoded(_) | Record::Trigger(_) | Record::Aux { .. } => Rec::Data(p.seq),
                _ => Rec::Control(p.seq),
            }),
            _ => None,
        })
        .collect();
    let label = r.boots.iter().find(|l| (l.stream, l.boot) == (stream, boot));
    let last = label.map_or(0, |l| l.last_seq.values().copied().max().unwrap_or(0));
    let verdict = match label.map(|l| &l.uncertain) {
        Some(None) => Verdict::Complete { last },
        _ => Verdict::Uncertain { last_committed: last },
    };
    (survived, verdict)
}

/// Data 1 to 6 with heartbeats; then End (complete) or, when the source dies, its supervisor's observation.
fn run(died: bool) -> Vec<u8> {
    let d = [declaration(1, 4, true)];
    let mut s = Session::open(small(300), &d);
    for seq in 1..=6u64 {
        let _ = s.deliver(1, &raw_at(&d[0], seq, &[seq as u8; 40], 40 * seq));
        let _ = s.deliver(1, &heartbeat(&d[0], seq));
    }
    if died {
        s.rec.termination(1, 4, 6, "supervisor", 5000).unwrap();
    } else {
        let _ = s.deliver(1, &end(&d[0], 7, 6, Tail::Complete));
    }
    s.close()
}

#[test]
fn today_i2_tail_after_death() {
    // The recorder dies at every byte (the file cut there), and the source dies before its End.
    let (full, died) = (run(false), run(true));
    let decls = [declaration(1, 4, true)];
    for (file, sent) in [(&full, 6), (&died, 6)] {
        for cut in 0..=file.len() {
            let r = recover(&file[..cut], Mode::PointInTime, &decls, &[]);
            let (survived, verdict) = r.as_ref().map_or((Vec::new(), Verdict::Uncertain { last_committed: 0 }), |r| verdict_of(r, 1, 4));
            assert!(told(sent, &survived, &verdict), "cut at {cut} of {}: {verdict:?}", file.len());
        }
    }
    let complete = recover(&full, Mode::Strict, &decls, &[]).map(|r| verdict_of(&r, 1, 4).1);
    assert!(matches!(complete, Ok(Verdict::Complete { last: 6 })), "the whole file reads {complete:?}");
}

#[test]
fn today_i2_last_frame_lost() {
    // The transport loses data 3, the last frame; the source's End commits 3 and says complete.
    let d = [declaration(1, 4, true)];
    let mut s = Session::open(small(300), &d);
    for seq in 1..=2u64 {
        let _ = s.deliver(1, &raw_at(&d[0], seq, &[seq as u8; 40], 40 * seq));
    }
    let _ = s.deliver(1, &end(&d[0], 4, 3, Tail::Complete));
    let file = s.close();
    let r = recover(&file, Mode::PointInTime, &d, &[]);
    let (survived, verdict) = r.as_ref().map_or((Vec::new(), Verdict::Uncertain { last_committed: 0 }), |r| verdict_of(r, 1, 4));
    assert!(told(3, &survived, &verdict), "last frame lost: the reader says {verdict:?}");
}

// ---- today's code: session health (phase B4) ----

mod session_util;
use session_util::{drain_ready, drain_until, ReleaseOnDrop};
use session_util::{bare, drain, hold_queue, lane, until, DecodedOnly, DropHeld, Fault, Gate, Held, ManualClock, Planted, Point, Published};
use unievent_session::seam::{self, At};
use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
use std::sync::Arc;
use std::time::{Duration, Instant};
use unievent_backend::{framed, Backend, Control, Poll};
use unievent_backend_synthetic::{Options, Synthetic};
use unievent_contract::BackendContract;
use unievent_session::{Builder, Config, Item, LostBy, Policy, Reason, Recorder as SessionRecorder, Tail as SessionTail};

/// Synthetic losing its first watermark in transport, then dying right after the bare heartbeat that repeats the
/// watermark's number: the last thing that survived is a liveness proof for a seq whose packet never arrived.
struct DiesAfterHeartbeat {
    inner: Synthetic,
    frame: Vec<u8>,
    lost: bool,
    dead: bool,
}

impl Backend<'static> for DiesAfterHeartbeat {
    fn contract(&self) -> BackendContract<'static> {
        self.inner.contract()
    }
    fn poll(&mut self, deadline: Instant) -> io::Result<Poll<'_>> {
        loop {
            if self.dead {
                return Err(io::Error::other("process died"));
            }
            match self.inner.poll(deadline)? {
                Poll::Pending => return Ok(Poll::Pending),
                Poll::Ended => return Ok(Poll::Ended),
                Poll::Packet(p) if !self.lost && matches!(p.record, Record::Progress(Progress::Watermark { .. })) => self.lost = true,
                Poll::Packet(p) => {
                    self.dead = self.lost && bare(&p);
                    framed(&mut self.frame, &p)?;
                    return Packet::decode(&self.frame).map(Poll::Packet).map_err(|e| io::Error::other(format!("{e:?}")));
                }
            }
        }
    }
    fn control(&self) -> Arc<dyn Control> {
        self.inner.control()
    }
    fn stop(&mut self) {
        self.inner.stop()
    }
    fn restart(&mut self) -> io::Result<()> {
        self.inner.restart()
    }
}

#[test]
fn today_i2_heartbeat_proves_liveness_only() {
    let o = Options { windows: 12, ..Options::default() };
    // The truth: the last seq the source publishes before its End record.
    let sent = Published::synthetic(o).packets.iter().rev().nth(1).map_or(0, |p| p.0);
    for dies in [false, true] {
        let mut b = Builder::new(Config::default()).unwrap();
        let now = std::time::Instant::now(); b.clock(std::sync::Arc::new(move || now));
        let sub = b.subscribe("all", lane(400, 200, Policy::Required { fail: false })).unwrap();
        let s = if dies {
            b.start(DiesAfterHeartbeat { inner: Synthetic::new(o).unwrap(), frame: Vec::new(), lost: false, dead: false })
        } else {
            b.start(Synthetic::new(o).unwrap())
        };
        let survived: Vec<Rec> = drain(&sub)
            .iter()
            .filter_map(|i| match i {
                Item::Packet(d) => Some(d.with(|p| match p.record {
                    Record::End { last_committed_seq, tail } => Rec::End { last_committed: last_committed_seq, tail },
                    _ if d.control => Rec::Control(p.seq),
                    _ => Rec::Data(p.seq),
                })),
                _ => None,
            })
            .collect();
        let h = s.finish(Duration::from_secs(10)).unwrap_or_else(|e| e.0);
        let verdict = match h.tail {
            SessionTail::Complete { last } => Verdict::Complete { last },
            SessionTail::Uncertain { last_committed } => Verdict::Uncertain { last_committed },
            SessionTail::Running => Verdict::Uncertain { last_committed: u64::MAX },
        };
        assert!(
            told(sent, &survived, &verdict) && dies == matches!(verdict, Verdict::Uncertain { .. }) && h.beats > 0,
            "source {}: verdict {verdict:?} after {} records, last seq published {}, sent {sent}, survived ends {:?}",
            if dies { "died after a heartbeat" } else { "ended" },
            survived.len(),
            h.last_seq,
            survived.iter().rev().take(3).map(|r| match r { Rec::Data(s) => format!("D{s}"), Rec::Control(s) => format!("C{s}"), Rec::Heartbeat(s) => format!("H{s}"), Rec::End { last_committed, .. } => format!("E{last_committed}") }).collect::<Vec<_>>()
        );
    }
}

const ALL: Policy = Policy::Required { fail: false };

#[test]
fn today_i2_completion_source_vs_delivered() {
    // The source ends complete. One lane reads everything; the other's control bound overflows before End. Before
    // anyone reads, End is admitted and stored but delivered to no lane.
    let o = Options { windows: 12, ..Options::default() };
    let mut b = Builder::new(Config::default()).unwrap();
    let now = std::time::Instant::now(); b.clock(std::sync::Arc::new(move || now));
    let all = b.subscribe("all", lane(400, 200, ALL)).unwrap();
    let small = b.subscribe("small", lane(400, 2, ALL)).unwrap();
    let closing = Gate::default();
    let s = b.start(Held(Synthetic::new(o).unwrap(), vec![(Point::Seam(At::Close), closing.clone())], 0));
    assert!(closing.arrived());
    let unread = s.health();
    closing.release();
    drain(&all);
    drain(&small);
    let h = s.finish(Duration::from_secs(10)).unwrap_or_else(|e| e.0);
    let complete = |t: SessionTail| matches!(t, SessionTail::Complete { .. });
    assert!(
        complete(h.tail) && complete(h.stored) && complete(h.lanes[0].tail) && !complete(h.lanes[1].tail) && !complete(unread.lanes[0].tail),
        "source {:?}, stored {:?}, lanes {:?} after reading, {:?} before",
        h.tail,
        h.stored,
        h.lanes.iter().map(|l| (l.tail, l.ended.clone())).collect::<Vec<_>>(),
        unread.lanes.iter().map(|l| l.tail).collect::<Vec<_>>()
    );
}

fn finish_while_held(s: unievent_session::Session, clock: ManualClock, held: &Gate) -> Option<Result<unievent_session::Health, unievent_session::StillRunning>> {
    std::thread::scope(|scope| {
        enum Boundary { Completed(Result<unievent_session::Health, unievent_session::StillRunning>), Blocked }
        let (event, events) = std::sync::mpsc::channel();
        let attempt = event.clone();
        scope.spawn(move || {
            let mut failure_reads = 0;
            seam::set(Some(Box::new(move |at| {
                if at == At::FinishWait { clock.advance(Duration::from_secs(1)); }
                if at == At::FailureRead { failure_reads += 1; }
                if matches!(at, At::JoinAttempt(true)) || failure_reads == 2 {
                    let _ = attempt.send(Boundary::Blocked);
                }
            })));
            let result = s.finish(Duration::from_millis(200));
            seam::set(None);
            let _ = event.send(Boundary::Completed(result));
        });
        let result = match events.recv().expect("finish worker reported no boundary") {
            Boundary::Completed(result) => Some(result),
            Boundary::Blocked => None,
        };
        held.release();
        result
    })
}

#[test]
fn today_i2_finish_bounded() {
    let clock = ManualClock::default();
    let dropping = Gate::default();
    let mut b = Builder::new(Config::default()).unwrap();
    clock.install(&mut b);
    let sub = b.subscribe("all", lane(400, 200, ALL)).unwrap();
    let s = b.start(DropHeld(Synthetic::new(Options::default()).unwrap(), dropping.clone()));
    let ended = drain(&sub).into_iter().any(|it| matches!(it, Item::Ended(_)));
    assert!(dropping.arrived());
    let r = finish_while_held(s, clock, &dropping);
    assert!(matches!(r, Some(Err(_))) && ended, "finish must return its deadline verdict while the backend destructor is held: {r:?}");
}

#[test]
fn today_i2_capture_panic_ends_lanes() {
    // The backend panics at its 20th poll: the panic is the reason, the tail is uncertain, and every lane ends.
    let mut b = Builder::new(Config::default()).unwrap();
    let now = std::time::Instant::now(); b.clock(std::sync::Arc::new(move || now));
    let sub = b.subscribe("all", lane(400, 200, ALL)).unwrap();
    let dropped = Gate::default();
    let s = b.start(ReleaseOnDrop(Planted(Synthetic::new(Options::default()).unwrap(), Fault::Panic(20), 0), dropped.clone()));
    let ended = drain_until(&sub, &dropped).into_iter().find_map(|it| if let Item::Ended(r) = it { Some(r) } else { None });
    let h = s.health();
    assert!(
        matches!(ended, Some(Reason::CapturePanicked(_))) && matches!(h.tail, SessionTail::Uncertain { .. }) && !h.live,
        "lane ended {ended:?}; tail {:?}, live {}",
        h.tail,
        h.live
    );
}

#[test]
fn today_i2_watchdog_ends_silent_capture() {
    let clock = ManualClock::default();
    let held = Gate::default();
    let mut b = Builder::new(Config { dead: Duration::from_millis(200), ..Config::default() }).unwrap();
    clock.install(&mut b);
    let sub = b.subscribe("all", lane(400, 200, ALL)).unwrap();
    let s = b.start(Held(Synthetic::new(Options::default()).unwrap(), vec![(Point::Poll(20), held.clone())], 0));
    clock.expire(&s, &held);
    let ended = drain_ready(&sub).into_iter().find_map(|it| if let Item::Ended(r) = it { Some(r) } else { None });
    let h = s.health();
    held.release();
    assert!(ended == Some(Reason::CaptureSilent) && matches!(h.tail, SessionTail::Uncertain { .. }) && !h.live,
        "lane ended {ended:?}; tail {:?}, live {}", h.tail, h.live);
}

// ---- today's code: a failed write poisons the recorder ----

/// A file layer whose write number `fail` fails: whole, or after keeping the first half of its bytes.
struct BadWrite {
    data: Vec<u8>,
    syncs: Vec<usize>,
    writes: usize,
    fail: usize,
    partial: bool,
}

impl Storage for BadWrite {
    fn write_all(&mut self, b: &[u8]) -> io::Result<()> {
        self.writes += 1;
        if self.writes == self.fail {
            if self.partial {
                self.data.extend_from_slice(&b[..b.len() / 2]);
            }
            return Err(io::Error::from_raw_os_error(28));
        }
        self.data.extend_from_slice(b);
        Ok(())
    }
    fn sync_data(&mut self) -> io::Result<()> {
        self.syncs.push(self.data.len());
        Ok(())
    }
}

#[test]
fn today_i2_write_failure_poisons() {
    // Writes 1 to 4 are the magic, Header, session and source; later ones are chunks, message indexes, schemas,
    // channels, and the summary at close.
    let d = declaration(1, 1, true);
    let mut bad = Vec::new();
    for partial in [false, true] {
        for fail in [5, 6, 7, 9, 12, 16, 23] {
            let layer = BadWrite { data: Vec::new(), syncs: Vec::new(), writes: 0, fail, partial };
            let mut rec = Recorder::open(layer, small(700), &mut NullProbe, RECORDING_ID, 1, 2).unwrap();
            let _ = rec.source(&d, 3);
            let (mut failed, mut after_failure) = (false, Vec::new());
            for seq in 1..=24u64 {
                let r = rec.packet(&raw_at(&d, seq, &[seq as u8; 90], 0), 100 * seq).is_ok();
                if failed {
                    after_failure.push(r);
                }
                failed |= !r;
            }
            let synced_upto = rec.storage().syncs.last().copied().unwrap_or(0);
            let (in_file, synced) = (ords(&rec.storage().data), ords(&rec.storage().data[..synced_upto]));
            let claims: Vec<_> = (1..=200).filter_map(|o| rec.durability(o).map(|c| (c, in_file.contains(&o), synced.contains(&o)))).collect();
            let sync_refused = rec.sync_now(9000).is_err();
            let close_refused = rec.close(CloseReason::Stop, 9999).is_err();
            if !(failed && durability_named(&claims) && after_failure.iter().all(|ok| !ok) && sync_refused && close_refused) {
                bad.push(format!("write {fail} failed (partial {partial}): failed {failed}, later records accepted {:?}, sync refused {sync_refused}, close refused {close_refused}, claims {claims:?}", after_failure.iter().filter(|ok| **ok).count()));
            }
        }
    }
    assert!(bad.is_empty(), "a failed write left the recorder claiming: {bad:#?}");
}

// ---- today's code: evidence records are validated and replayed, never ignored ----

/// Data 1 to 3, a termination, then End committing 3, all of boot (1, 4); the first JSON record `pick` accepts is
/// replaced by the CRC-valid record `make` writes from it (the text before `,"crc32c"`).
fn evidence_case(pick: &dyn Fn(&JsonValue) -> bool, make: &dyn Fn(&JsonValue) -> String) -> Vec<u8> {
    let d = [declaration(1, 4, true)];
    let mut s = Session::open(small(300), &d);
    for seq in 1..=3u64 {
        let _ = s.deliver(1, &raw_at(&d[0], seq, &[seq as u8; 40], 40 * seq));
    }
    s.rec.termination(1, 4, 3, "supervisor", 4000).unwrap();
    let _ = s.deliver(1, &end(&d[0], 4, 3, Tail::Complete));
    let file = s.close();
    let mut done = false;
    unievent_conformance::archive::rewrite_messages(&file, &mut |data| {
        let v: JsonValue = std::str::from_utf8(data).ok()?.parse().ok()?;
        if done || !pick(&v) {
            return None;
        }
        done = true;
        Some(unievent_conformance::archive::signed_json(&make(&v)))
    })
}

#[test]
fn today_i2_evidence_validated() {
    let d = [declaration(1, 4, true)];
    let head = |v: &JsonValue, t: &str| format!(r#"{{"t":"{t}","ord":"{}","time_ns":"{}""#, v["ord"].as_str().unwrap_or(""), v["time_ns"].as_str().unwrap_or(""));
    let state = |seq: u64| format!(r#"{{"seq":"{seq}","epoch":"0","tick_hz":"0","watermark":"0","config":"0","end":"160","tx":"concluded","confirmed":false,"unplaced":false,"ended":false}}"#);
    let is = |t: &'static str| move |v: &JsonValue| v["t"] == t;
    let termination = is("termination");
    let synced_data = |v: &JsonValue| v["t"] == "durable_up_to" && v["streams"].as_array().is_some_and(|s| !s.is_empty());
    let cases: [(&str, &dyn Fn(&JsonValue) -> bool, Box<dyn Fn(&JsonValue) -> String>); 5] = [
        // a gap whose admission state goes back below admitted seq 3, before the complete End
        ("gap seq backward", &termination, Box::new(|v| format!(r#"{},"stream":"1","boot":"4","records":"1","bytes":"64","witnesses":[],"admission":{},"cause":"overflow""#, head(v, "recorder_gap"), state(1)))),
        // a nested witness with neither witness
        ("gap witness untyped", &termination, Box::new(|v| format!(r#"{},"stream":"1","boot":"4","records":"1","bytes":"64","witnesses":[{{"seq":"4","lost":null,"extent":null}}],"admission":{},"cause":"overflow""#, head(v, "recorder_gap"), state(4)))),
        // a repeated member: a parser keeps the last and hides the first
        ("repeated member", &termination, Box::new(|v| format!(r#"{},"stream":"1","boot":"4","last_admitted_seq":"2","last_admitted_seq":"3","observer":"supervisor""#, head(v, "termination")))),
        // an acknowledgment whose streams leave out the boot it synced
        ("acknowledgment streams", &synced_data, Box::new(|v| format!(r#"{},"sync_index":{},"ord_through":{},"streams":[]"#, head(v, "durable_up_to"), v["sync_index"], v["ord_through"]))),
        // closed counting no records
        ("closed counts", &is("closed"), Box::new(|v| format!(r#"{},"counts":{{}},"last_sync_index":{},"reason":"stop""#, head(v, "closed"), v["last_sync_index"]))),
    ];
    let read = |f: &[u8]| recover(f, Mode::PointInTime, &d, &[]).ok().map(|r| (r.boots.iter().find(|l| (l.stream, l.boot) == (1, 4)).and_then(|l| l.uncertain.clone()), r.closed));
    let base = read(&evidence_case(&|_| false, &|_| String::new()));
    let mut bad: Vec<String> = Vec::new();
    for (name, pick, make) in &cases {
        let got = read(&evidence_case(*pick, make.as_ref()));
        let judged = match *name {
            "closed counts" => got.as_ref().is_some_and(|g| !g.1),
            _ => got.as_ref().is_some_and(|g| g.0.is_some()),
        };
        if !judged {
            bad.push(format!("{name}: (uncertain, closed) = {got:?}"));
        }
    }
    assert!(base == Some((None, true)) && bad.is_empty(), "base {base:?}; evidence ignored: {bad:?}");
}

// ---- today's code: an archive replays admission without its host ----

#[test]
fn today_i2_portable_replay() {
    let full = run(false);
    let alone = recover(&full, Mode::Strict, &[], &[]).map(|r| verdict_of(&r, 1, 4).1);
    let other = [declaration(1, 4, false)];
    let crossed = recover(&full, Mode::PointInTime, &other, &[]).map(|r| r.boots.iter().find(|l| (l.stream, l.boot) == (1, 4)).map(|l| l.uncertain.clone()));
    assert!(
        matches!(alone, Ok(Verdict::Complete { last: 6 })) && matches!(crossed, Ok(Some(Some(unievent_record::Cause::AdmissionFailed(_))))),
        "without its host the archive reads {alone:?}; against a different host declaration {crossed:?}"
    );
}

// ---- today's code: deadlines and recorder completion (phase B4) ----

/// An error whose formatter is held until the test explicitly releases it.
struct SlowText(Gate);
impl std::fmt::Debug for SlowText {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { f.write_str("SlowText") }
}

impl std::fmt::Display for SlowText {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.hold_until_released();
        f.write_str("slow to format")
    }
}

impl std::error::Error for SlowText {}

/// A recorder that fails its first write with [`SlowText`], or (`end_fails`) fails writing only the End record, or
/// never fails.
struct Sink {
    slow: Option<Gate>,
    end_fails: bool,
}

impl SessionRecorder for Sink {
    fn packet(&mut self, _seq: u64, wire: &[u8], _arrived: Instant) -> io::Result<()> {
        let end = Packet::decode(wire).is_ok_and(|p| matches!(p.record, Record::End { .. }));
        match (self.slow.take(), self.end_fails && end) {
            (Some(gate), _) => Err(io::Error::other(SlowText(gate))),
            (_, true) => Err(io::Error::other("disk full at End")),
            _ => Ok(()),
        }
    }
    fn lost(&mut self, _first: u64, _last: u64, _by: LostBy) -> io::Result<()> {
        Ok(())
    }
    fn uncertain(&mut self, _after: u64) -> io::Result<()> {
        Ok(())
    }
    fn close(&mut self, _reason: &Reason) -> io::Result<()> {
        Ok(())
    }
}

#[test]
fn today_i2_finish_bounded_blocking_error() {
    let clock = ManualClock::default();
    let formatting = Gate::default();
    let mut b = Builder::new(Config::default()).unwrap();
    clock.install(&mut b);
    b.record("slow error", lane(400, 200, ALL), Box::new(Sink { slow: Some(formatting.clone()), end_fails: false })).unwrap();
    let s = b.start(Synthetic::new(Options::default()).unwrap());
    assert!(formatting.arrived(), "recorder did not begin formatting its error");
    let r = finish_while_held(s, clock, &formatting);
    assert!(matches!(r, Some(Err(_))), "finish must return its deadline verdict while error formatting is held: {r:?}");
}

#[test]
fn today_i2_recorder_completion_certified() {
    // One recorder fails writing End after every earlier write succeeded, another writes everything: only the second
    // one's lane reads complete. Then a source loses a packet before a complete End: stored completion is uncertain.
    let complete = |t: SessionTail| matches!(t, SessionTail::Complete { .. });
    let mut b = Builder::new(Config::default()).unwrap();
    let now = std::time::Instant::now(); b.clock(std::sync::Arc::new(move || now));
    b.record("fails at End", lane(300, 100, ALL), Box::new(Sink { slow: None, end_fails: true })).unwrap();
    b.record("writes all", lane(300, 100, ALL), Box::new(Sink { slow: None, end_fails: false })).unwrap();
    let h = b.start(Synthetic::new(Options { windows: 12, ..Options::default() }).unwrap()).finish(Duration::from_secs(10)).unwrap_or_else(|e| e.0);
    let o = Options { windows: 12, progress_every: 1_000_000, reset_at: None, ..Options::default() };
    let mut b = Builder::new(Config::default()).unwrap();
    let now = std::time::Instant::now(); b.clock(std::sync::Arc::new(move || now));
    let sub = b.subscribe("all", lane(400, 200, ALL)).unwrap();
    let s = b.start(DecodedOnly::new(o, u64::MAX, 40).skip(8));
    drain(&sub);
    let g = s.finish(Duration::from_secs(10)).unwrap_or_else(|e| e.0);
    assert!(
        complete(h.stored) && !complete(h.lanes[0].tail) && h.branches[0].unwritten == 1 && complete(h.lanes[1].tail) && g.source_lost == 1 && !complete(g.stored),
        "stored {:?}; failing recorder's lane {:?} with {:?}, {} unwritten; other lane {:?}; after a source gap of {}: stored {:?}",
        h.stored,
        h.lanes[0].tail,
        h.branches[0].failed,
        h.branches[0].unwritten,
        h.lanes[1].tail,
        g.source_lost,
        g.stored
    );
}

/// A recorder that notes whether it wrote the End record (`[0]`), was told of an uncertain suffix (`[1]`) and closed
/// (`[2]`). Given gates, its first packet makes its branch hold its queue from the next receive (see `hold_queue`).
struct Noting(Arc<[AtomicBool; 3]>, Option<(Gate, Gate)>);

impl SessionRecorder for Noting {
    fn packet(&mut self, _seq: u64, wire: &[u8], _arrived: Instant) -> io::Result<()> {
        if let Some((start, until)) = self.1.take() {
            // The recorder runs on its branch's thread, so the hook holds that branch's queue.
            hold_queue(&start, &until);
        }
        if Packet::decode(wire).is_ok_and(|p| matches!(p.record, Record::End { .. })) {
            self.0[0].store(true, SeqCst);
        }
        Ok(())
    }
    fn lost(&mut self, _first: u64, _last: u64, _by: LostBy) -> io::Result<()> {
        Ok(())
    }
    fn uncertain(&mut self, _after: u64) -> io::Result<()> {
        self.0[1].store(true, SeqCst);
        Ok(())
    }
    fn close(&mut self, _reason: &Reason) -> io::Result<()> {
        self.0[2].store(true, SeqCst);
        Ok(())
    }
}

#[test]
fn today_i2_end_delivered_suppresses_uncertainty() {
    // The source answers `Pending` after its last packet until the recorder wrote End; then capture holds closing its
    // lane, past `dead`, until the recorder closed. The End already delivered concludes the stream: the watchdog adds
    // no uncertain suffix after it, and the recorder's lane reads complete.
    let ended_at = Published::synthetic(Options::default()).packets.len() as u64 + 1;
    let seen: Arc<[AtomicBool; 3]> = Arc::default();
    let (wrote, closing) = (Gate::default(), Gate::default());
    let clock = ManualClock::default();
    let mut b = Builder::new(Config { dead: Duration::from_millis(200), ..Config::default() }).unwrap();
    clock.install(&mut b);
    b.record("recorder", lane(400, 200, ALL), Box::new(Noting(Arc::clone(&seen), None))).unwrap();
    let s = b.start(Held(Synthetic::new(Options::default()).unwrap(), vec![(Point::Pending(ended_at), wrote.clone()), (Point::Seam(At::Close), closing.clone())], 0));
    until(|| seen[0].load(SeqCst));
    wrote.release();
    clock.expire(&s, &closing);
    until(|| seen[2].load(SeqCst));
    closing.release();
    let h = s.finish(Duration::from_secs(10)).unwrap_or_else(|e| e.0);
    let (end, uncertain) = (seen[0].load(SeqCst), seen[1].load(SeqCst));
    assert!(
        end && !uncertain && matches!(h.lanes[0].tail, SessionTail::Complete { .. }) && h.lanes[0].ended == Some(Reason::CaptureSilent),
        "End written {end}, uncertain suffix after it {uncertain}; lane {:?}, ended {:?}",
        h.lanes[0].tail,
        h.lanes[0].ended
    );
}

#[test]
fn today_i2_recorder_told_uncertain_never_certifies() {
    // The recorder's branch holds its queue from its second receive until capture holds closing the lane, so End stays
    // pending, and capture holds until the recorder closed: the watchdog ends the lane uncertain. Told of the uncertain
    // suffix and never given End, the recording never certifies the lane, though the session stored a complete stream.
    let o = Options::default();
    let first = Published::synthetic(o).packets.iter().position(|p| !p.1).unwrap_or(0) as u64 + 1;
    let (start, closing) = (Gate::default(), Gate::default());
    let seen: Arc<[AtomicBool; 3]> = Arc::default();
    let clock = ManualClock::default();
    let mut b = Builder::new(Config { dead: Duration::from_millis(200), ..Config::default() }).unwrap();
    clock.install(&mut b);
    b.record("recorder", lane(400, 200, ALL), Box::new(Noting(Arc::clone(&seen), Some((start.clone(), closing.clone()))))).unwrap();
    let s = b.start(Held(Synthetic::new(o).unwrap(), vec![(Point::Poll(first + 1), start.clone()), (Point::Seam(At::Close), closing.clone())], 0));
    clock.expire(&s, &closing);
    let closed = until(|| seen[2].load(SeqCst));
    closing.release();
    let h = s.finish(Duration::from_secs(10)).unwrap_or_else(|e| e.0);
    let (end, uncertain) = (seen[0].load(SeqCst), seen[1].load(SeqCst));
    assert!(
        closed && !end && uncertain && matches!(h.stored, SessionTail::Complete { .. }) && !matches!(h.lanes[0].tail, SessionTail::Complete { .. }),
        "recorder closed {closed}, End written {end}, told uncertain {uncertain}; stored {:?}, recorder's lane {:?}",
        h.stored,
        h.lanes[0].tail
    );
}

// ---- today's code: a gap's admission state is checked against the replay's before it is taken ----

/// Data seq 1 of boot (1, 4) at source bytes 0..40, the `recorder_gap` records `gaps` (records shed, witnesses,
/// admission state), then End seq 4 committing 3: the boot's label, `None` when complete.
fn gap_label(gaps: &[(u64, Vec<unievent_record::Witness>, unievent_contract::AdmissionState)]) -> Option<Option<unievent_record::Cause>> {
    let d = [declaration(1, 4, true)];
    let mut s = Session::open(small(300), &d);
    let _ = s.deliver(1, &raw_at(&d[0], 1, &[1; 40], 0));
    for (records, witnesses, admission) in gaps {
        let g = unievent_record::Gap { stream: 1, boot: 4, records: *records, bytes: 64 * records, witnesses: witnesses.clone(), admission: *admission };
        s.rec.gap(&g, 2000).unwrap();
    }
    let _ = s.deliver(1, &end(&d[0], 4, 3, Tail::Complete));
    let f = s.close();
    recover(&f, Mode::PointInTime, &d, &[]).ok().and_then(|r| r.boots.iter().find(|l| (l.stream, l.boot) == (1, 4)).map(|l| l.uncertain.clone()))
}

#[test]
fn today_i2_gap_transitions_checked() {
    use unievent_contract::{AdmissionState, TxState};
    use unievent_record::Witness;
    let st = |seq, watermark, ended| AdmissionState { seq, epoch: 0, tick_hz: 0, watermark, config: 0, tx: TxState::Concluded, confirmed: Some(false), end: 40, unplaced: false, ended };
    let lost = |seq, first| Witness { seq, lost: Some((first, seq - 1)), extent: None };
    let bare = |seq| Witness { seq, lost: Some((seq, seq)), extent: None };
    // (name, gaps, complete expected)
    let cases: [(&str, Vec<(u64, Vec<Witness>, AdmissionState)>, bool); 7] = [
        ("two records shed for seqs 2 and 3", vec![(2, vec![], st(3, 0, false))], true),
        ("seq 2 lost before admission, seq 3 shed", vec![(1, vec![lost(3, 2)], st(3, 0, false))], true),
        // Regression: one record shed, no witness, yet seqs 2 and 3 pass
        ("one record shed for two seqs", vec![(1, vec![], st(3, 0, false))], false),
        ("watermark back inside an epoch", vec![(1, vec![], st(2, 10, false)), (1, vec![], st(3, 5, false))], false),
        ("ended cleared", vec![(2, vec![], st(3, 0, true)), (1, vec![], st(3, 0, false))], false),
        // two bare heartbeats lost before admission (each range ends at its own seq), one record shed
        ("more witnesses than records shed", vec![(1, vec![bare(2), bare(3)], st(3, 0, false))], false),
        // Regression: the one record shed is the bare heartbeat naming seq 2, so no record owns seq 3
        ("a bare heartbeat spends the one record shed", vec![(1, vec![bare(2)], st(3, 0, false))], false),
    ];
    let mut bad = Vec::new();
    for (name, gaps, complete) in &cases {
        let got = gap_label(gaps);
        if got.as_ref().is_none_or(|u| u.is_none() != *complete) {
            bad.push(format!("{name}: label {got:?}, complete expected {complete}"));
        }
    }
    assert!(bad.is_empty(), "gap states taken without checking the step: {bad:#?}");
}

// ---- today's code: a clock mapping names an epoch opened in its boot ----

/// Data 1 to 3 of boot (1, 4) in clock epoch 0, then a `clock_map` of that boot on `/event_vision_sdk/clock` (in place of a
/// termination), then End committing 3: the boot's label, `None` when complete.
fn clock_label(epoch: u64, samples: &str, uncertainty: &str) -> Option<Option<unievent_record::Cause>> {
    use unievent_conformance::archive::{add_channel, rewrite_messages_on, signed_json};
    let d = [declaration(1, 4, true)];
    let mut s = Session::open(small(300), &d);
    for seq in 1..=3u64 {
        let _ = s.deliver(1, &raw_at(&d[0], seq, &[seq as u8; 40], 40 * seq));
    }
    s.rec.termination(1, 4, 3, "supervisor", 4000).unwrap();
    let _ = s.deliver(1, &end(&d[0], 4, 3, Tail::Complete));
    let f = add_channel(&s.close(), 900, "/event_vision_sdk/clock", "json");
    let g = rewrite_messages_on(&f, &mut |_, data| {
        let v: JsonValue = std::str::from_utf8(data).ok()?.parse().ok()?;
        (v["t"] == "termination").then(|| {
            let (ord, t) = (v["ord"].as_str().unwrap_or(""), v["time_ns"].as_str().unwrap_or(""));
            let estimator = r#"{"id":"fit","version":"1","config_hash":"0"}"#;
            let text = format!(
                r#"{{"t":"clock_map","ord":"{ord}","time_ns":"{t}","stream":"1","boot":"4","epoch":"{epoch}","estimator":{estimator},"tick_ref":"0","host_ref_ns":"0","skew_ppb":"0","uncertainty_ns":{uncertainty},"tick_from":"0","tick_to":"10","samples":{samples}"#
            );
            (Some(900), signed_json(&text))
        })
    });
    recover(&g, Mode::PointInTime, &d, &[]).ok().and_then(|r| r.boots.iter().find(|l| (l.stream, l.boot) == (1, 4)).map(|l| l.uncertain.clone()))
}

#[test]
fn today_i2_clock_map_epoch_opened() {
    let shed = r#"[{"ord":"0","tick":"5","before_ns":"1","after_ns":"2"}]"#;
    // (name, epoch, samples, uncertainty, complete expected): a mapping of an epoch no packet or gap opened is a
    // record defect, whose ord hole leaves the boot uncertain
    let cases = [
        ("epoch 0, no samples", 0, "[]", "null", true),
        ("epoch 0, a shed packet's sample", 0, shed, r#""100""#, true),
        ("epoch 5 never opened, no samples", 5, "[]", "null", false),
        ("epoch 5 never opened, a shed packet's sample", 5, shed, r#""100""#, false),
    ];
    let mut bad = Vec::new();
    for (name, epoch, samples, uncertainty, complete) in cases {
        let got = clock_label(epoch, samples, uncertainty);
        if got.as_ref().is_none_or(|u| u.is_none() != complete) {
            bad.push(format!("{name}: label {got:?}, complete expected {complete}"));
        }
    }
    assert!(bad.is_empty(), "clock mappings judged wrongly: {bad:#?}");
}

// ---- today's code: a gap's shed records split between seq owners and bare heartbeats; hidden Clock records and
// transactions share the lost seqs ----

#[test]
fn today_i2_gap_shared_capacity() {
    use unievent_contract::{Admission, AdmissionState, TxState, Unreachable};
    let d = declaration(1, 4, true);
    let a = Admission::new(&d);
    let now = a.state();
    let st = |seq, epoch, config, tx| AdmissionState { seq, epoch, config, tx, tick_hz: if epoch > 0 { 1000 } else { 0 }, ..now };
    // (name, stored state, records shed, seqs lost, witnessed bare heartbeats, expected)
    let cases: [(&str, AdmissionState, u64, u64, u64, Result<(), Unreachable>); 10] = [
        // a bare heartbeat names seq 1 (lost, hiding the Clock record of epoch 1) and references transaction 1
        ("hidden Clock record, then a transaction", st(1, 1, 1, TxState::Open), 1, 1, 1, Ok(())),
        // transaction 2 also needs transaction 1 concluded: no lost seq is left to hide it
        ("hidden Clock record and two transactions", st(1, 1, 2, TxState::Open), 1, 1, 1, Err(Unreachable::Transaction)),
        // without the epoch, the lost seq can hide that conclusion
        ("two transactions, no epoch", st(1, 0, 2, TxState::Open), 1, 1, 1, Ok(())),
        // seq 1 lost, seq 2 owned by the one record shed
        ("an owning witness", st(2, 0, 0, TxState::Concluded), 1, 1, 0, Ok(())),
        // the one record shed is the bare heartbeat that names seq 1: no record is left to own seq 2
        ("a bare heartbeat spends the record", st(2, 0, 0, TxState::Concluded), 1, 1, 1, Err(Unreachable::Shed)),
        ("more bare heartbeats than records", st(1, 0, 0, TxState::Concluded), 1, 1, 2, Err(Unreachable::Shed)),
        // Regression: seq 1 lost hides the Clock record of epoch 1, and the one record shed is the bare
        // heartbeat naming seq 1: nothing is left to conclude transaction 1
        ("a gap concludes a transaction on a bare heartbeat", st(1, 1, 1, TxState::Concluded), 1, 1, 1, Err(Unreachable::Transaction)),
        // the one record shed owns seq 1 and is the Clock record of epoch 1: it is not also the conclusion
        ("an owned Clock record also concludes", st(1, 1, 1, TxState::Concluded), 1, 0, 0, Err(Unreachable::Transaction)),
        ("an owned Config record concludes", st(1, 0, 1, TxState::Concluded), 1, 0, 0, Ok(())),
        ("an owned Clock record, then a Config record", st(2, 1, 1, TxState::Concluded), 2, 0, 0, Ok(())),
    ];
    let mut bad = Vec::new();
    for (name, state, shed, lost, bare, want) in cases {
        let got = a.resume(state, shed, lost, bare).map(|_| ());
        if got != want {
            bad.push(format!("{name}: {got:?}, expected {want:?}"));
        }
    }
    assert!(bad.is_empty(), "gap steps judged wrongly: {bad:#?}");
}

// ---- today's code: a gap cannot create the ambiguity that waives a transaction's conclusion ----

/// A packet of `d` in clock epoch 1 (1000 Hz) at `seq` referencing `config`.
fn in_epoch_1<'a>(d: &unievent_contract::BackendContract, seq: u64, config: unievent_core::ConfigRef, record: Record<'a>) -> Packet<'a> {
    Packet {
        stream: d.identity.stream,
        boot: d.identity.boot,
        contract: d.digest(),
        seq,
        clock_epoch: unievent_core::ClockEpochId(1),
        tick_hz: 1000,
        ticks: None,
        config,
        coverage: unievent_contract::Coverage::Packet,
        evidence: unievent_contract::Entries::from(&[][..]),
        extensions: unievent_contract::Extensions::NONE,
        record,
    }
}

fn frame_of(p: &Packet) -> Vec<u8> {
    let mut out = vec![0; 512];
    let n = p.encode(&mut out).expect("a valid test packet");
    out.truncate(n);
    out
}

#[test]
fn today_i2_gap_forged_ambiguity() {
    use unievent_contract::{Admission, AdmissionState, Config, ConfigOutcome, TxState, Unreachable, Verdict};
    use unievent_core::{Certainty, ConfigEpochId, ConfigRef};
    let d = [declaration(1, 4, true)];
    let tx = |t| ConfigRef::Transition(ConfigEpochId(t));
    let ok = |t| ConfigRef::Confirmed(ConfigEpochId(t));
    let committed = Config { requested: b"bias=2", validated: b"bias=2", attempted: b"bias=2", effective: b"bias=2", outcome: ConfigOutcome::Committed, confidence: Certainty::Exact };
    let clock = in_epoch_1(&d[0], 1, tx(1), Record::Clock { wrap_bits: 32, reason: unievent_contract::ClockReason::Declared });
    let admit = |a: &mut Admission, p: &Packet| assert!(matches!(a.admit(p), Verdict::Admitted { .. }), "setup packet refused: {p:?}");

    // A composed history: a Clock record at seq 1 opens transaction 1; a gap that passes no seq and
    // loses none forges "open or faulted" (a conclusion only a lost seq can hide); a committed Config of transaction
    // 2 at seq 2 then needs no separate conclusion of transaction 1; End at seq 3 commits it. Replay must refuse the
    // gap, so the boot is not complete. The same archive with transaction 1 concluded by its own Config is the
    // control: it reads complete.
    let mut after_clock = Admission::new(&d[0]);
    admit(&mut after_clock, &clock);
    let label = |gap: Option<TxState>| -> Option<Option<unievent_record::Cause>> {
        let mut s = Session::open(small(300), &d);
        let _ = s.deliver(1, &frame_of(&clock));
        // the stand-in's own admission never saw the gap, so the records after it go to the recorder directly
        let (config, finish) = match gap {
            Some(tx_state) => {
                let admission = AdmissionState { tx: tx_state, ..after_clock.state() };
                s.rec.gap(&unievent_record::Gap { stream: 1, boot: 4, records: 1, bytes: 64, witnesses: vec![], admission }, 2000).unwrap();
                (in_epoch_1(&d[0], 2, ok(2), Record::Config(committed)), in_epoch_1(&d[0], 3, ok(2), Record::End { last_committed_seq: 2, tail: Tail::Complete }))
            }
            None => (in_epoch_1(&d[0], 2, ok(1), Record::Config(committed)), in_epoch_1(&d[0], 3, ok(1), Record::End { last_committed_seq: 2, tail: Tail::Complete })),
        };
        s.rec.packet(&frame_of(&config), 3000).unwrap();
        s.rec.packet(&frame_of(&finish), 4000).unwrap();
        let f = s.close();
        recover(&f, Mode::PointInTime, &d, &[]).ok().and_then(|r| r.boots.iter().find(|l| (l.stream, l.boot) == (1, 4)).map(|l| l.uncertain.clone()))
    };
    let (control, forged) = (label(None), label(Some(TxState::OpenOrFaulted)));

    // The step: ambiguity a gap introduces needs a lost seq to hold the conclusion it hides, besides the records the
    // step must also hold; ambiguity carried in from before is kept. Each state is what admission reaches.
    let st = |a: &Admission, seq, config, tx| AdmissionState { seq, config, tx, ..a.state() };
    let amb = TxState::OpenOrFaulted;
    // seq 2 lost, named by a bare heartbeat of transaction 1: ambiguous
    let mut lost_one = after_clock;
    admit(&mut lost_one, &in_epoch_1(&d[0], 2, tx(1), Record::Progress(Progress::Heartbeat)));
    assert_eq!(lost_one.state().tx, amb, "setup: a lost seq leaves the open transaction ambiguous");
    // (name, from, stored state, records shed, seqs lost, bare heartbeats, expected)
    let cases: [(&str, &Admission, AdmissionState, u64, u64, u64, Result<(), Unreachable>); 7] = [
        ("open turns ambiguous, no seq passes", &after_clock, st(&after_clock, 1, 1, amb), 1, 0, 0, Err(Unreachable::Transaction)),
        ("open turns ambiguous, the one seq is owned", &after_clock, st(&after_clock, 2, 1, amb), 1, 0, 0, Err(Unreachable::Transaction)),
        ("open turns ambiguous, the one seq is lost", &after_clock, st(&after_clock, 2, 1, amb), 1, 1, 1, Ok(())),
        // transaction 2 needs transaction 1 concluded, and the one lost seq cannot also hide an ambiguity
        ("a new transaction ambiguous, one seq passes", &after_clock, st(&after_clock, 2, 2, amb), 1, 1, 0, Err(Unreachable::Transaction)),
        // seq 2 owned (transaction 1's Config record), seq 3 lost and named by a bare heartbeat of transaction 2
        ("a new transaction ambiguous, a conclusion owned and a seq lost", &after_clock, st(&after_clock, 3, 2, amb), 2, 1, 1, Ok(())),
        ("ambiguity carried in stays", &lost_one, st(&lost_one, 3, 1, amb), 1, 0, 0, Ok(())),
        ("ambiguity carried in, nothing passes", &lost_one, st(&lost_one, 2, 1, amb), 1, 0, 0, Ok(())),
    ];
    let mut bad = Vec::new();
    for (name, from, state, shed, lost, bare, want) in cases {
        let got = from.resume(state, shed, lost, bare).map(|_| ());
        if got != want {
            bad.push(format!("{name}: {got:?}, expected {want:?}"));
        }
    }
    if control != Some(None) {
        bad.push(format!("control (transaction 1 concluded by its own Config, no gap): label {control:?}, expected complete"));
    }
    if forged.as_ref().is_none_or(|u| u.is_none()) {
        bad.push(format!("composed history with a forged ambiguity: label {forged:?}, expected not complete"));
    }
    assert!(bad.is_empty(), "a gap forged transaction ambiguity: {bad:#?}");
}

// ---- today's code: bytes the capture withheld as undecided are announced, and the session never reads clean past them ----

#[test]
fn today_i2_genx320_withheld_extent_announced() {
    // GenX320 frames whose buffers hold stale words after the marker that no content can show stale (no TIME_HIGH among
    // them): frame 1 has two such words and an older marker (24 B), the last frame, which publishes no word of its
    // own, three and an older marker (32 B). The capture withholds every byte from a frame's first word that passes the
    // end-of-frame test to its buffer's first zero word: the marker, which would be the sensor's own word if the frame
    // went on, and the stale words, 8 B, 32 B and 40 B. The stream announces them: a byte counter, cumulative, rides on
    // the packet of the frame where they were withheld (the last frame has no RawPacket, so a heartbeat carries it
    // before End), and the End record's tail is uncertain from 0 to the count, so the session reads neither the source,
    // the storage nor the lane complete. The same frames without the stale words withhold their markers alone.
    use unievent_backend_genx320::fake::{FakeDevice, FakeFaults, Recorded};
    use unievent_backend_genx320::Genx320;
    use unievent_capture::{FrameMeta, SourceGuarantees};
    use unievent_conformance::words::{buffer, cd, th, MARKER};
    use unievent_core::count::Unit as CountUnit;

    // the stale words end at the marker of the earlier frame that wrote them
    let own: [Vec<u64>; 3] = [vec![th(0), cd(0, 0, 1, 1, 1), cd(1, 0, 1, 2, 1)], vec![th(64), cd(2, 1, 1, 70, 1)], vec![]];
    let stale: [Vec<u64>; 3] = [vec![], vec![cd(5, 5, 1, 3, 1), cd(6, 5, 1, 4, 1), MARKER], vec![cd(7, 5, 1, 5, 1), cd(8, 5, 1, 6, 1), cd(9, 5, 1, 7, 1), MARKER]];
    let run = |stale: &[Vec<u64>; 3]| {
        let frames: Arc<[Recorded]> = own
            .iter()
            .zip(stale)
            .enumerate()
            .map(|(i, (o, s))| (buffer(o, s, 4096), FrameMeta { sequence: i as u32, timestamp_us: 4000 * i as i64, error: false, bytesused: 4096 }))
            .collect();
        let device = FakeDevice::new(frames, FakeFaults::default()).declaring(SourceGuarantees { startup_continuous: false, unwritten_zero: true });
        let backend = Genx320::new(device, unievent_backend_genx320::Options::default()).unwrap();
        // the declared byte counter, whatever its id
        let bytes_counter = backend.contract().observation.counters.iter().find(|c| c.unit == CountUnit::Bytes).map(|c| c.id);
        let mut b = Builder::new(Config::default()).unwrap();
        let now = std::time::Instant::now(); b.clock(std::sync::Arc::new(move || now));
        let sub = b.subscribe("all", lane(256, 16, ALL)).unwrap();
        let s = b.start(backend);
        // per packet: its record, and the byte counter's reading it carries
        let seen: Vec<(String, Option<u64>)> = drain(&sub)
            .iter()
            .filter_map(|i| match i {
                Item::Packet(d) => Some(d.with(|p| {
                    let reading = p.evidence.iter().find(|e| Some(e.counter) == bytes_counter).and_then(|e| e.value);
                    let what = match p.record {
                        Record::End { tail: Tail::Uncertain(c), .. } => format!("End uncertain {:?} {:?}", c.lo(), c.hi()),
                        Record::End { .. } => "End complete".to_string(),
                        Record::RawPacket(_) => "RawPacket".to_string(),
                        Record::Progress(_) => "Heartbeat".to_string(),
                        _ => "other".to_string(),
                    };
                    (what, reading)
                })),
                _ => None,
            })
            .collect();
        let h = s.finish(Duration::from_secs(10)).unwrap_or_else(|e| e.0);
        (bytes_counter.is_some(), seen, (h.tail, h.stored, h.lanes[0].tail))
    };
    let (declared, seen, tails) = run(&stale);
    let (_, clean_seen, clean_tails) = run(&[vec![], vec![], vec![]]);
    let clean_readings: Vec<u64> = clean_seen.iter().filter_map(|s| s.1).collect();
    let readings: Vec<u64> = seen.iter().filter_map(|s| s.1).collect();
    let complete = |t: &(SessionTail, SessionTail, SessionTail)| matches!(t.0, SessionTail::Complete { .. }) && matches!(t.1, SessionTail::Complete { .. }) && matches!(t.2, SessionTail::Complete { .. });
    let announced_at: Vec<&str> = seen.iter().filter(|s| s.1.is_some()).map(|s| s.0.as_str()).collect();
    let told = declared
        && readings == [8, 40, 80]
        && announced_at.last() == Some(&"Heartbeat")
        && seen.last().is_some_and(|s| s.0 == "End uncertain 0 Some(80)");
    assert!(
        told && !complete(&tails) && !complete(&clean_tails) && clean_seen.last().is_some_and(|s| s.0 == "End uncertain 0 Some(24)") && clean_readings == [8, 16, 24],
        "byte counter declared {declared}; its readings {readings:?} on {announced_at:?}; last packet {:?}; tails (source, stored, lane) {tails:?}; without stale words {clean_tails:?} ending {:?}",
        seen.last(),
        clean_seen.last()
    );
}

// ---- today's code: a clock mapping is verified only by the epochs replay admitted ----

#[test]
fn today_i2_clock_map_replayed() {
    use unievent_conformance::archive::{add_channel, rewrite_messages_on, signed_json};
    use unievent_contract::{AdmissionState, TxState};
    // data 1 to 3 in epoch 0, then a gap whose stored state opens epoch 5 with no seq passed (replay refuses it),
    // then a clock_map of `epoch` in place of a termination, then End: whether the mapping reads verified
    let verified = |epoch: u64| -> Option<bool> {
        let d = [declaration(1, 4, true)];
        let mut s = Session::open(small(300), &d);
        for seq in 1..=3u64 {
            let _ = s.deliver(1, &raw_at(&d[0], seq, &[seq as u8; 40], 40 * seq));
        }
        let admission = AdmissionState { seq: 3, epoch: 5, tick_hz: 1000, watermark: 0, config: 0, tx: TxState::Concluded, confirmed: Some(false), end: 160, unplaced: false, ended: false };
        s.rec.gap(&unievent_record::Gap { stream: 1, boot: 4, records: 1, bytes: 64, witnesses: vec![], admission }, 3000).unwrap();
        s.rec.termination(1, 4, 3, "supervisor", 4000).unwrap();
        let _ = s.deliver(1, &end(&d[0], 4, 3, Tail::Complete));
        let f = add_channel(&s.close(), 900, "/event_vision_sdk/clock", "json");
        let g = rewrite_messages_on(&f, &mut |_, data| {
            let v: JsonValue = std::str::from_utf8(data).ok()?.parse().ok()?;
            (v["t"] == "termination").then(|| {
                let (ord, t) = (v["ord"].as_str().unwrap_or(""), v["time_ns"].as_str().unwrap_or(""));
                let text = format!(
                    r#"{{"t":"clock_map","ord":"{ord}","time_ns":"{t}","stream":"1","boot":"4","epoch":"{epoch}","estimator":{{"id":"fit","version":"1","config_hash":"0"}},"tick_ref":"0","host_ref_ns":"0","skew_ppb":"0","uncertainty_ns":null,"tick_from":"0","tick_to":"10","samples":[]"#
                );
                (Some(900), signed_json(&text))
            })
        });
        let r = recover(&g, Mode::PointInTime, &d, &[]).ok()?;
        r.records.iter().find(|x| matches!(&x.body, unievent_record::Body::Json { t, .. } if t == "clock_map")).map(|x| !x.unverified)
    };
    let (opened, refused) = (verified(0), verified(5));
    assert!(opened == Some(true) && refused == Some(false), "a mapping of epoch 0 (packets admitted) reads verified {opened:?}; of epoch 5 (only a refused gap state) {refused:?}");
}

#[test]
fn today_i2_genx320_withheld_extent_includes_the_candidate_word() {
    // A GenX320 frame whose sensor words are TIME_HIGH, an OTHERS word that passes the end-of-frame test, an event, the
    // real marker, zeros, after a frame of TIME_HIGH, an event, the real marker, zeros. The capture publishes the second
    // frame's TIME_HIGH only and withholds the rest of it: the word itself and the event (16 bytes of the sensor's), and
    // the real marker. The stream announces them all with the first frame's marker: the byte counter reads 32, End's
    // tail is uncertain from 0 to 32, and the session reads neither the source, the storage nor the lane complete. The
    // truth is the construction.
    use std::time::{Duration, Instant};
    use unievent_backend::{Backend, Poll};
    use unievent_backend_genx320::fake::{FakeDevice, FakeFaults, Recorded};
    use unievent_backend_genx320::{Genx320, Options, WITHHELD_BYTES};
    use unievent_capture::{FrameMeta, SourceGuarantees};
    use unievent_conformance::words::{buffer, cd, th, MARKER_LIKE};

    let own: [Vec<u64>; 2] = [vec![th(0), cd(0, 0, 1, 1, 1)], vec![th(64), MARKER_LIKE, cd(2, 1, 1, 70, 1)]];
    let frames: Arc<[Recorded]> = own
        .iter()
        .enumerate()
        .map(|(i, o)| (buffer(o, &[], 4096), FrameMeta { sequence: i as u32, timestamp_us: 4000 * i as i64, error: false, bytesused: 4096 }))
        .collect();
    let declared = SourceGuarantees { startup_continuous: false, unwritten_zero: true };
    let backend = Genx320::new(FakeDevice::new(frames.clone(), FakeFaults::default()).declaring(declared), Options::default()).unwrap();
    let mut b = backend;
    let (mut published, mut reading, mut tail) = (Vec::new(), None, None);
    while let Ok(Poll::Packet(p)) = b.poll(Instant::now() + Duration::from_secs(1)) {
        if let Some(e) = p.evidence.iter().find(|e| e.counter == WITHHELD_BYTES) {
            reading = e.value;
        }
        match p.record {
            Record::RawPacket(d) => published.extend_from_slice(d),
            Record::End { tail: t, .. } => tail = Some(t),
            _ => {}
        }
    }
    let stream_tail = {
        // and through the session, which reads the lane, the storage and the source
        let mut sb = Builder::new(Config::default()).unwrap();
        let now = std::time::Instant::now(); sb.clock(std::sync::Arc::new(move || now));
        let sub = sb.subscribe("all", lane(256, 16, ALL)).unwrap();
        let s = sb.start(Genx320::new(FakeDevice::new(frames.clone(), FakeFaults::default()).declaring(declared), Options::default()).unwrap());
        drain(&sub);
        let h = s.finish(Duration::from_secs(10)).unwrap_or_else(|e| e.0);
        (h.tail, h.stored, h.lanes[0].tail)
    };
    let complete = |t: &(SessionTail, SessionTail, SessionTail)| matches!(t.0, SessionTail::Complete { .. }) || matches!(t.1, SessionTail::Complete { .. }) || matches!(t.2, SessionTail::Complete { .. });
    let told = matches!(tail, Some(Tail::Uncertain(c)) if c.lo() == 0 && c.hi() == Some(32));
    let mut want = unievent_conformance::words::le(&own[0]);
    want.extend(unievent_conformance::words::le(&own[1][..1]));
    assert!(
        published == want && reading == Some(32) && told && !complete(&stream_tail),
        "published {} B (the construction: {}); byte counter {reading:?} (the word and the event, 16, with the two real markers: 32); End {tail:?}; session tails (source, stored, lane) {stream_tail:?}",
        published.len(),
        want.len()
    );
}

#[test]
fn today_i2_genx320_adjacent_marker_runs_announced() {
    // Regression: sensor OTHERS words that pass the end-of-frame test (M) right before the real marker (E), or with
    // data between them. Three boots, each ending with its shape: TIME_HIGH, M, E; TIME_HIGH, M, an event, M, E; and a
    // last frame of M, E alone, after a frame of TIME_HIGH, an event, E. Zeros follow, declared never written. The
    // truth is the construction: a frame's own words are the ones before E. Whatever is published is the frames' own
    // words up to their first M, and the byte counter, announced on the frame's first RawPacket or on a heartbeat when
    // the frame publishes none, covers every own byte left out: End is uncertain from 0 to the counter's reading, so the
    // session reads none of the source, the storage or the lane complete.
    use unievent_backend_genx320::fake::{FakeDevice, FakeFaults, Recorded};
    use unievent_backend_genx320::{Genx320, Options, WITHHELD_BYTES};
    use unievent_capture::{FrameMeta, SourceGuarantees};
    use unievent_conformance::words::{buffer, cd, le, th, MARKER_LIKE as M};

    let shapes: [(&str, Vec<Vec<u64>>); 3] = [
        ("TIME_HIGH, M, E", vec![vec![th(0), M]]),
        ("TIME_HIGH, M, event, M, E", vec![vec![th(0), M, cd(0, 0, 1, 1, 1), M]]),
        ("last frame M, E", vec![vec![th(0), cd(1, 0, 1, 2, 1)], vec![M]]),
    ];
    let declared = SourceGuarantees { startup_continuous: false, unwritten_zero: true };
    let mut bad = Vec::new();
    for (name, own) in &shapes {
        let frames: Arc<[Recorded]> =
            own.iter().enumerate().map(|(i, o)| (buffer(o, &[], 4096), FrameMeta { sequence: i as u32, timestamp_us: 4000 * i as i64, error: false, bytesused: 4096 })).collect();
        let device = || FakeDevice::new(frames.clone(), FakeFaults::default()).declaring(declared);
        let mut b = Genx320::new(device(), Options::default()).unwrap();
        // per packet: what it is and the byte counter's reading it carries
        let (mut published, mut told, mut tail) = (Vec::new(), Vec::new(), None);
        while let Ok(Poll::Packet(p)) = b.poll(Instant::now() + Duration::from_secs(1)) {
            if let Some(e) = p.evidence.iter().find(|e| e.counter == WITHHELD_BYTES) {
                told.push((matches!(p.record, Record::Progress(_)), e.value.unwrap_or(0)));
            }
            match p.record {
                Record::RawPacket(d) => published.extend_from_slice(d),
                Record::End { tail: t, .. } => tail = Some(t),
                _ => {}
            }
        }
        let mut sb = Builder::new(Config::default()).unwrap();
        let now = std::time::Instant::now(); sb.clock(std::sync::Arc::new(move || now));
        let sub = sb.subscribe("all", lane(256, 16, ALL)).unwrap();
        let s = sb.start(Genx320::new(device(), Options::default()).unwrap());
        drain(&sub);
        let h = s.finish(Duration::from_secs(10)).unwrap_or_else(|e| e.0);
        let session_complete = [h.tail, h.stored, h.lanes[0].tail].iter().any(|t| matches!(t, SessionTail::Complete { .. }));
        // the construction: each frame's own words, published up to its first M; the rest of them is owed
        let first_m = |o: &Vec<u64>| o.iter().position(|&w| w == M).unwrap_or(o.len());
        let want: Vec<u8> = own.iter().flat_map(|o| le(&o[..first_m(o)])).collect();
        let owed: u64 = own.iter().map(|o| 8 * (o.len() - first_m(o)) as u64).sum();
        let reading = told.last().map_or(0, |t| t.1);
        let last_on_heartbeat = own.last().is_some_and(|o| first_m(o) > 0) || told.last().is_some_and(|t| t.0);
        let end_told = matches!(tail, Some(Tail::Uncertain(c)) if c.lo() == 0 && c.hi() == Some(reading));
        if !(published == want && reading >= owed && last_on_heartbeat && end_told && !session_complete) {
            bad.push(format!(
                "{name}: published {} B (own words before the first M: {} B); own bytes left out {owed}, counter readings (on a heartbeat, value) {told:?}; End {tail:?}; session tails (source, stored, lane) {:?}",
                published.len(),
                want.len(),
                (h.tail, h.stored, h.lanes[0].tail)
            ));
        }
    }
    assert!(bad.is_empty(), "own sensor bytes left out unannounced: {bad:#?}");
}

/// A GenX320 device layer whose frames are views of their buffers, as the V4L2 device hands them across: the bytes
/// the driver declared used (`min(bytesused, buffer)`), over a fake whose recorded buffers are the whole allocations.
struct UsedView(unievent_backend_genx320::fake::FakeDevice);

impl unievent_backend::harness::Stimulus for UsedView {
    type Meta = unievent_capture::FrameMeta;
    fn advance(&mut self, deadline: Instant) -> io::Result<unievent_backend::harness::Delivered> {
        self.0.advance(deadline)
    }
    fn held(&self) -> Option<(&[u8], unievent_capture::FrameMeta)> {
        self.0.held().map(|(d, m)| (&d[..(m.bytesused as usize).min(d.len())], m))
    }
    fn allocation(&self) -> Option<&[u8]> {
        self.0.held().map(|h| h.0)
    }
}

impl unievent_backend::harness::Controls for UsedView {
    type Ops = dyn unievent_backend_genx320::device::Ops;
    fn controls(&mut self) -> &mut Self::Ops {
        self
    }
}

impl unievent_backend_genx320::device::Ops for UsedView {
    fn restart(&mut self) -> io::Result<()> {
        self.0.restart()
    }
    fn halt(&mut self) {
        self.0.halt()
    }
    fn now_us(&mut self) -> i64 {
        self.0.now_us()
    }
    fn read(&mut self, reg: u16) -> io::Result<u32> {
        self.0.read(reg)
    }
    fn write(&mut self, reg: u16, value: u32) -> io::Result<()> {
        self.0.write(reg, value)
    }
    fn guarantees(&mut self) -> unievent_capture::SourceGuarantees {
        self.0.guarantees()
    }
}

/// One GenX320 run over `device`: the bytes published, the byte counter's last reading and End's tail, then the
/// same frames through the session, which reads the lane, the storage and the source (whether any reads complete).
fn genx_tells<D: unievent_backend_genx320::Device + 'static>(device: impl Fn() -> D, o: unievent_backend_genx320::Options) -> (Vec<u8>, Option<u64>, Option<Tail>, bool) {
    use unievent_backend_genx320::{Genx320, WITHHELD_BYTES};
    let mut b = Genx320::new(device(), o).unwrap();
    let (mut published, mut reading, mut tail) = (Vec::new(), None, None);
    while let Ok(Poll::Packet(p)) = b.poll(Instant::now() + Duration::from_secs(1)) {
        if let Some(e) = p.evidence.iter().find(|e| e.counter == WITHHELD_BYTES) {
            reading = e.value;
        }
        match p.record {
            Record::RawPacket(d) => published.extend_from_slice(d),
            Record::End { tail: t, .. } => tail = Some(t),
            _ => {}
        }
    }
    let mut sb = Builder::new(Config::default()).unwrap();
    let now = std::time::Instant::now(); sb.clock(std::sync::Arc::new(move || now));
    let sub = sb.subscribe("all", lane(256, 16, ALL)).unwrap();
    let s = sb.start(Genx320::new(device(), o).unwrap());
    drain(&sub);
    let h = s.finish(Duration::from_secs(10)).unwrap_or_else(|e| e.0);
    let complete = [h.tail, h.stored, h.lanes[0].tail].iter().any(|t| matches!(t, SessionTail::Complete { .. }));
    (published, reading, tail, complete)
}

#[test]
fn today_i2_genx320_short_bytesused_announced() {
    // Regression: the driver declares fewer bytes used than the sensor wrote. The buffer holds TIME_HIGH, a sensor
    // OTHERS word that passes the end-of-frame test (M), an event, the real marker, then zeros; `bytesused` ends right
    // after M, or right after TIME_HIGH. The device hands the capture the declared bytes only, as V4L2 does. Nothing
    // past the declared bytes is published, and the byte counter covers every byte of the frame's that is not: M, the
    // event and the marker (24), declared zeros or not, so End is uncertain up to it and the session reads nothing
    // complete, whether the device stands behind the harness's counting adapter or not; the count is the oracle's
    // (fake.rs `judge_view`). The truth is the construction.
    use unievent_backend::harness::Counted;
    use unievent_backend::Meter;
    use unievent_backend_genx320::fake::{judge_view, FakeDevice, FakeFaults, Recorded};
    use unievent_backend_genx320::Options;
    use unievent_capture::{FrameMeta, SourceGuarantees};
    use unievent_conformance::words::{buffer, cd, le, th, MARKER_LIKE as M};

    let own = [th(0), M, cd(0, 0, 1, 1, 1)];
    let mut bad = Vec::new();
    for (used, zero, counted) in [(16u32, true, false), (8, true, false), (16, false, false), (8, false, false), (16, true, true), (8, true, true)] {
        let all = buffer(&own, &[], 64);
        let oracle = judge_view(&all[..used as usize], &all, false, zero).withheld;
        let frames: Arc<[Recorded]> = vec![(all, FrameMeta { sequence: 0, timestamp_us: 0, error: false, bytesused: used })].into();
        let declared = SourceGuarantees { startup_continuous: false, unwritten_zero: zero };
        let device = || UsedView(FakeDevice::new(frames.clone(), FakeFaults::default()).declaring(declared));
        let (published, reading, tail, complete) = match counted {
            true => genx_tells(|| Counted::new(device(), Meter::default().tap()), Options::default()),
            false => genx_tells(device, Options::default()),
        };
        // published: the declared bytes' words before M; owed: the frame's bytes past them, the real marker included
        let want = le(&own[..1]);
        let owed = 8 * (own.len() + 1) as u64 - want.len() as u64;
        let told = matches!(tail, Some(Tail::Uncertain(c)) if c.lo() == 0 && reading.is_some_and(|r| c.hi() == Some(r)));
        if !(published == want && reading.is_some_and(|r| r >= owed && r == oracle) && told && !complete) {
            bad.push(format!("bytesused {used}, zeros declared {zero}, behind the counting adapter {counted}: published {} B (the declared bytes' words before M: {} B); owed {owed}, byte counter {reading:?}, oracle {oracle}; End {tail:?}; session complete {complete}", published.len(), want.len()));
        }
    }
    assert!(bad.is_empty(), "bytes past a short bytesused left out unannounced: {bad:#?}");
}

#[test]
fn today_i2_genx320_injected_drop_announced() {
    // Regression: a frame dropped on the host on purpose (`Options::inject.drop_frame`) publishes nothing, and the
    // stream announces every byte it may hold of the sensor's, the last frame's included. Finite streams of the frame
    // TIME_HIGH, M, an event, the real marker, zeros (declared never written or not): the dropped frame alone, and the
    // dropped frame last after a frame published whole. The byte counter covers the dropped frame's 32 bytes (and the
    // other frame's marker), End is uncertain up to it, and the session reads nothing complete. The truth is the
    // construction.
    use unievent_backend_genx320::fake::{FakeDevice, FakeFaults, Recorded};
    use unievent_backend_genx320::Options;
    use unievent_capture::{FrameMeta, Injection, SourceGuarantees};
    use unievent_conformance::words::{buffer, cd, le, th, MARKER_LIKE as M};

    let dropped = vec![th(64), M, cd(0, 0, 1, 65, 1)];
    let mut bad = Vec::new();
    for (name, own) in [("the dropped frame alone", vec![dropped.clone()]), ("the dropped frame last", vec![vec![th(0), cd(1, 0, 1, 2, 1)], dropped.clone()])] {
        for zero in [true, false] {
            let frames: Arc<[Recorded]> =
                own.iter().enumerate().map(|(i, o)| (buffer(o, &[], 4096), FrameMeta { sequence: i as u32, timestamp_us: 4000 * i as i64, error: false, bytesused: 4096 })).collect();
            let declared = SourceGuarantees { startup_continuous: false, unwritten_zero: zero };
            let device = || FakeDevice::new(frames.clone(), FakeFaults::default()).declaring(declared);
            let o = Options { inject: Injection { drop_frame: Some(own.len() as u64 - 1), ..Injection::default() }, ..Options::default() };
            let (published, reading, tail, complete) = genx_tells(device, o);
            let want: Vec<u8> = own[..own.len() - 1].iter().flat_map(|o| le(o)).collect();
            let owed = 8 * (dropped.len() + 1) as u64 + 8 * (own.len() as u64 - 1);
            let told = matches!(tail, Some(Tail::Uncertain(c)) if c.lo() == 0 && reading.is_some_and(|r| c.hi() == Some(r)));
            if !(published == want && reading.is_some_and(|r| r >= owed) && told && !complete) {
                bad.push(format!("{name}, zeros declared {zero}: published {} B (the frames before it: {} B); owed {owed}, byte counter {reading:?}; End {tail:?}; session complete {complete}", published.len(), want.len()));
            }
        }
    }
    assert!(bad.is_empty(), "a dropped frame's bytes left out unannounced: {bad:#?}");
}

#[test]
fn today_i2_genx320_withheld_scan_budget() {
    // Regression: the search for the first zero word after a frame's published words reads at most 16,384 words
    // (128 KiB, the backend's budget); where it finds none within them, the whole rest of the buffer is counted, an
    // over-count the rule permits. A frame of TIME_HIGH and an event, its marker, then stale non-zero words of an
    // earlier use, then zeros (declared never written): with the zero word 8 words inside the budget the count runs to
    // it; with it 8 words past the budget the count is the whole rest of the buffer. The oracle (fake.rs `judge`) reads
    // the same. The truth is the construction.
    use unievent_backend_genx320::fake::{judge, FakeDevice, FakeFaults, Recorded};
    use unievent_backend_genx320::Options;
    use unievent_capture::{FrameMeta, SourceGuarantees};
    use unievent_conformance::words::{buffer, cd, th};

    const BUDGET: usize = 16_384;
    let own = [th(0), cd(0, 0, 1, 1, 1)];
    let declared = SourceGuarantees { startup_continuous: false, unwritten_zero: true };
    let mut bad = Vec::new();
    // stale words after the marker, so the marker and they fill this many words of the scan
    for (scanned, whole) in [(BUDGET - 8, false), (BUDGET + 8, true)] {
        let stale: Vec<u64> = (0..scanned as u64 - 1).map(|i| cd(1, 1, 1, 2 + i % 60, 1)).collect();
        let len = 8 * (own.len() + scanned + 64);
        let buf = buffer(&own, &stale, len);
        let oracle = judge(&buf, true).withheld;
        let frames: Arc<[Recorded]> = vec![(buf, FrameMeta { sequence: 0, timestamp_us: 0, error: false, bytesused: len as u32 })].into();
        let device = || FakeDevice::new(frames.clone(), FakeFaults::default()).declaring(declared);
        let (_, reading, tail, complete) = genx_tells(device, Options::default());
        let want = if whole { len - 8 * own.len() } else { 8 * scanned } as u64;
        let told = matches!(tail, Some(Tail::Uncertain(c)) if c.lo() == 0 && c.hi() == Some(want));
        if reading != Some(want) || oracle != want || !told || complete {
            bad.push(format!("{scanned} words to the first zero ({}): byte counter {reading:?}, the rule's {want}, the oracle's {oracle}; End {tail:?}; session complete {complete}", if whole { "past the budget" } else { "inside it" }));
        }
    }
    assert!(bad.is_empty(), "the withheld scan's budget: {bad:#?}");
}

// Session and backends: a stop takes what the receiver filled.
mod session_backend_util;

#[test]
fn today_i2_genx320_stop_drains_filled_frames() {
    // A stop ended the boot at once, so frames the receiver had filled and the backend never took were
    // discarded, and End still said complete. A stop now takes frames until one stamped after it, then ends complete;
    // a device that sends none after the stop ends uncertain.
    use unievent_backend::{Backend, Poll};
    use unievent_backend_genx320::fake::{FakeDevice, FakeFaults};
    use unievent_backend_genx320::{Genx320, Options};
    use unievent_conformance::words::{cd, th};
    use unievent_contract::Record;
    let frames = session_backend_util::genx_frames(&(0..8u64).map(|i| vec![th(6400 + 64 * i), cd(0, 1, 1, 6401 + 64 * i, 1)]).collect::<Vec<_>>());
    let run = |faults: FakeFaults| {
        let clock = ManualClock::default();
        let mut b = Genx320::new(FakeDevice::new(frames.clone(), faults), Options { silence: Duration::from_millis(100), ..Options::default() }).unwrap().with_clock(clock.reader());
        let (mut raw, mut after) = (0, 0);
        for _ in 0..256 {
            let raw_packet = match b.poll(Instant::now()) {
                Ok(Poll::Packet(p)) => match p.record {
                    Record::RawPacket(_) => true,
                    Record::End { tail, .. } => return (after, Some(tail)),
                    _ => false,
                },
                Ok(Poll::Pending) => { clock.advance(Duration::from_millis(101)); false },
                _ => return (after, None),
            };
            match raw_packet {
                true if raw < 3 => {
                    raw += 1;
                    if raw == 3 {
                        b.stop();
                    }
                }
                true => after += 1,
                false => {}
            }
        }
        (after, None)
    };
    let (taken, tail) = run(FakeFaults::default());
    // Bytes a frame withholds keep End uncertain by their count (the withheld-bytes rule); a stop adds no unbounded doubt.
    let bounded = |t: &Option<unievent_contract::Tail>| match t {
        Some(unievent_contract::Tail::Complete) => true,
        Some(unievent_contract::Tail::Uncertain(c)) => c.hi().is_some(),
        None => false,
    };
    assert!(taken >= 1 && bounded(&tail), "after a stop, {taken} frames taken, then End {tail:?}");
    let (taken, tail) = run(FakeFaults { stall_after: Some(3), ..FakeFaults::default() });
    assert!(taken == 0 && !bounded(&tail) && tail.is_some(), "a device silent after the stop: {taken} frames, then End {tail:?}");
}

#[test]
fn today_i2_genx320_cleared_stream_ends_bounded() {
    // With every buffer cleared on the host before it is filled, the bytes after a
    // frame's stopping word are its fill's. Integrity wins: that word passes the
    // end-of-frame test, but so does a sensor word of its pattern cut before the real marker, so a frame ending on one
    // (its real marker missing) ended Complete. The stopping word is now counted withheld too, nothing proving it
    // framing: a clean stream ends uncertain within 8 bytes a frame, never Complete; a word after a marker is withheld
    // and counted, a second word that passes the end-of-frame test too; a frame without its marker is
    // withheld whole (its last word may be partial), and a frame flagged with an error that holds no byte at all is
    // still a frame the driver could not deliver: either leaves End uncertain with no upper bound.
    use unievent_backend_genx320::fake::{FakeDevice, FakeFaults, Recorded};
    use unievent_backend_genx320::{Genx320, Options};
    use unievent_capture::FrameMeta;
    use unievent_conformance::words::{cd, le, th, MARKER, MARKER_LIKE};
    let run_flagged = |frames: Vec<Vec<u64>>, cleared: bool, flagged: Option<usize>| {
        let frames: std::sync::Arc<[Recorded]> = frames
            .into_iter()
            .enumerate()
            .map(|(i, w)| {
                let data = le(&w);
                (data.clone(), FrameMeta { sequence: i as u32, timestamp_us: 1_000_000 + 4000 * i as i64, error: flagged == Some(i), bytesused: data.len() as u32 })
            })
            .collect();
        let d = FakeDevice::new(frames, FakeFaults::default());
        let mut b = Genx320::new(if cleared { d.clearing() } else { d }, Options::default()).unwrap();
        let mut out = (0, None);
        loop {
            match b.poll(Instant::now() + Duration::from_millis(50)) {
                Ok(unievent_backend::Poll::Packet(p)) => match p.record {
                    unievent_contract::Record::RawPacket(_) => out.0 += 1,
                    unievent_contract::Record::End { tail, .. } => out.1 = Some(tail),
                    _ => {}
                },
                _ => return out,
            }
        }
    };
    let run = |frames: Vec<Vec<u64>>, cleared: bool| run_flagged(frames, cleared, None);
    use unievent_backend::Backend;
    let frame = |i: u64| vec![th(6400 + 64 * i), cd(0, 1, 1, 6401 + 64 * i, 1), MARKER];
    let clean: Vec<Vec<u64>> = (0..4).map(frame).collect();
    let mut extra = clean.clone();
    extra[2].push(cd(3, 3, 1, 6530, 1));
    // a second word that passes the end-of-frame test after the marker: a sensor OTHERS word or framing, unknown
    let mut twin = clean.clone();
    twin[3].push(MARKER_LIKE);
    let mut cut = clean.clone();
    cut[1].pop();
    // a frame flagged with an error that holds nothing: all zero, as the clear left it
    let mut empty = clean.clone();
    empty.insert(2, vec![0; 2]);
    let bounded = |t: &Option<unievent_contract::Tail>| matches!(t, Some(unievent_contract::Tail::Uncertain(c)) if c.hi().is_some());
    let unbounded = |t: &Option<unievent_contract::Tail>| matches!(t, Some(unievent_contract::Tail::Uncertain(c)) if c.hi().is_none());
    // the marker-pattern case: each frame ends on a sensor word of the marker's pattern, its real marker missing
    let sensor_cut: Vec<Vec<u64>> = (0..4u64).map(|i| vec![th(6400 + 64 * i), cd(0, 1, 1, 6401 + 64 * i, 1), MARKER_LIKE]).collect();
    let (a, b, c, t, s) = (run(clean.clone(), true), run(clean, false), run(extra, true), run(twin, true), run(sensor_cut, true));
    let hi = |o: &Option<unievent_contract::Tail>| match o {
        Some(unievent_contract::Tail::Uncertain(n)) => n.hi(),
        _ => None,
    };
    assert!(
        a.0 == 4 && hi(&a.1) == Some(32) && bounded(&b.1) && c.0 == 4 && hi(&c.1) == Some(40) && s.0 == 4 && hi(&s.1) == Some(32),
        "cleared clean stream {a:?}; uncleared {b:?}; a word after a marker {c:?}; frames cut on a sensor word of the marker's pattern {s:?}"
    );
    assert!(t.0 == 4 && hi(&t.1) == Some(40), "a marker-like word after the marker: {t:?}");
    let (d, e) = (run(cut, true), run_flagged(empty, true, Some(2)));
    assert!(d.0 == 3 && unbounded(&d.1), "a frame without its marker: {d:?}");
    assert!(e.0 == 4 && unbounded(&e.1), "an empty frame flagged with an error: {e:?}");
}

#[test]
fn today_i2_genx320_cleared_publishes_what_the_oracle_reads() {
    // The clearing rule read twice: by the backend and by the oracle (fake.rs `judge_cleared`). Random boots of frames
    // whose words come from the cases a reader could tell apart (data, TIME_HIGH, a marker, a word that passes the
    // end-of-frame test, a partial last word, frames cut before their marker, frames flagged with an error), each
    // followed by the zeros a cleared buffer holds: every boot's published bytes are the oracle's, and the byte
    // counter's last reading is the oracle's withheld bytes.
    use unievent_backend::{Backend, Poll};
    use unievent_backend_genx320::fake::{judge_cleared, FakeDevice, FakeFaults, Recorded};
    use unievent_backend_genx320::{Genx320, Options, WITHHELD_BYTES};
    use unievent_capture::FrameMeta;
    use unievent_conformance::gen::Rng;
    use unievent_conformance::words::{cd, le, th, MARKER, MARKER_LIKE};
    let mut bad = Vec::new();
    let (mut cut, mut after) = (0u32, 0u32);
    for seed in 0..1500u64 {
        let mut r = Rng(0xA0_0000 + seed);
        let mut frames: Vec<Recorded> = Vec::new();
        for i in 0..1 + r.below(6) {
            let mut w = vec![th(6400 + 64 * i)];
            for _ in 0..r.below(6) {
                w.push(cd(r.below(300) as u16, r.below(300) as u16, 1, 6401 + 64 * i, 1));
            }
            let marked = !r.chance(1, 6);
            if marked {
                w.push(MARKER);
                for _ in 0..r.below(3) {
                    w.push(if r.chance(1, 2) { MARKER_LIKE } else { cd(1, 1, 1, 6402 + 64 * i, 1) });
                }
            }
            let mut bytes = le(&w);
            if r.chance(1, 8) {
                bytes.extend((0..1 + r.below(7)).map(|_| 1 + r.below(255) as u8));
            }
            cut += !marked as u32;
            after += (marked && w.last() != Some(&MARKER)) as u32;
            if !r.chance(1, 4) {
                bytes.resize(bytes.len().div_ceil(8) * 8 + 8 * r.below(4) as usize, 0);
            }
            let error = r.chance(1, 12);
            let used = bytes.len() as u32;
            frames.push((bytes, FrameMeta { sequence: i as u32, timestamp_us: 1_000_000 + 4000 * i as i64, error, bytesused: used }));
        }
        let want: (Vec<u8>, u64) = frames.iter().fold((Vec::new(), 0), |(mut b, n), (data, m)| {
            let j = judge_cleared(data, data, m.error);
            b.extend_from_slice(&data[..j.own]);
            (b, n + j.withheld)
        });
        let frames: std::sync::Arc<[Recorded]> = frames.into();
        let mut b = Genx320::new(FakeDevice::new(frames, FakeFaults::default()).clearing(), Options::default()).unwrap();
        let (mut got, mut reading) = (Vec::new(), 0u64);
        while let Ok(Poll::Packet(p)) = b.poll(Instant::now() + Duration::from_millis(50)) {
            if let Some(e) = p.evidence.iter().find(|e| e.counter == WITHHELD_BYTES) {
                reading = e.value.unwrap_or(u64::MAX);
            }
            if let unievent_contract::Record::RawPacket(d) = p.record {
                got.extend_from_slice(d);
            }
        }
        if got != want.0 || reading != want.1 {
            bad.push((seed, got.len(), want.0.len(), reading, want.1));
        }
    }
    assert!(bad.is_empty() && cut > 100 && after > 100, "backend and oracle disagree (seed, published, oracle's, withheld reading, oracle's): {:?}; cut frames {cut}, frames with words after the marker {after}", &bad[..bad.len().min(8)]);
}

#[test]
fn real_clock_session_smoke() {
    // Exercise the default clock and worker path without a host-speed verdict.
    let s = Builder::new(Config::default()).unwrap().start(Synthetic::new(Options { windows: 2, ..Options::default() }).unwrap());
    let _ = s.finish(Duration::from_secs(10));
}
