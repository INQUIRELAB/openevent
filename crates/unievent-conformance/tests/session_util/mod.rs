//! Sources and readers shared by the session tests (phase B4).
#![allow(dead_code)]

use std::io;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};
use unievent_backend::{framed, Backend, Control, Poll};
use unievent_backend_synthetic::{Options, Synthetic, RATE};
use unievent_contract::{BackendContract, Config, Packet, Progress, Record};
use unievent_core::EventCD;
use unievent_session::seam::{self, At};
use unievent_session::{Item, Lane, LostBy, Policy, Subscription};

pub fn lane(credits: usize, control: usize, policy: Policy) -> Lane {
    Lane { credits, control, policy }
}

pub fn bare(p: &Packet) -> bool {
    matches!(p.record, Record::Progress(Progress::Heartbeat)) && p.evidence.is_empty() && p.extensions.is_empty()
}

/// What a fresh source with `o` publishes, read straight from it: every packet's seq and whether it is a bare
/// heartbeat, a control record, decoded events (their count).
pub struct Published {
    pub packets: Vec<(u64, bool, bool, usize)>,
}

impl Published {
    pub fn of(source: &mut dyn Backend<'static>) -> Self {
        let mut packets = Vec::new();
        while let Ok(Poll::Packet(p)) = source.poll(Instant::now()) {
            let control = matches!(p.record, Record::Config(_) | Record::Clock { .. } | Record::Progress(_) | Record::End { .. });
            let events = if let Record::Decoded(e) = p.record { e.len() } else { 0 };
            packets.push((p.seq, bare(&p), control, events));
        }
        Published { packets }
    }

    pub fn synthetic(o: Options) -> Self {
        Self::of(&mut Synthetic::new(o).expect("valid options"))
    }

    /// Packets a lane can receive: all but bare heartbeats.
    pub fn delivered(&self) -> u64 {
        self.packets.iter().filter(|p| !p.1).count() as u64
    }

    pub fn control(&self) -> u64 {
        self.packets.iter().filter(|p| !p.1 && p.2).count() as u64
    }
}

/// Every item of a lane up to and including `Ended`.
pub fn drain(sub: &Subscription) -> Vec<Item> {
    let mut items = Vec::new();
    while let Ok(it) = sub.recv(Duration::from_secs(10)) {
        let end = matches!(it, Item::Ended(_));
        items.push(it);
        if end {
            break;
        }
    }
    items
}

/// Items already published at an independently acknowledged fixture boundary.
pub fn drain_ready(sub: &Subscription) -> Vec<Item> {
    let mut items = Vec::new();
    while let Ok(it) = sub.recv(Duration::ZERO) {
        let ended = matches!(it, Item::Ended(_)); items.push(it);
        if ended { break; }
    }
    items
}

/// Read concurrently until the producer actually drops, even if a defect omitted its terminal record.
pub fn drain_until(sub: &Subscription, completed: &Gate) -> Vec<Item> {
    drain_with(|| sub.recv(Duration::ZERO).ok(), completed, LIMIT)
}

/// [`drain_until`]'s loop over any receiver; a producer that neither ends nor completes within `limit` panics.
pub fn drain_with(mut recv: impl FnMut() -> Option<Item>, completed: &Gate, limit: Duration) -> Vec<Item> {
    let (mut items, t0) = (Vec::new(), Instant::now());
    loop {
        // Read completion first: after it is true, no producer publication can race the empty probe.
        let finished = completed.released();
        match recv() {
            Some(it) => { let ended = matches!(it, Item::Ended(_)); items.push(it); if ended { break; } }
            None if finished => break,
            None if t0.elapsed() >= limit => panic!("DRAIN_UNTIL_LIMIT: no end and no completion within {limit:?}"),
            None => std::thread::yield_now(),
        }
    }
    items
}

/// Packets received, omitted sequence positions (including superseded progress). This is a positional coverage
/// tally; LaneHealth::lost and Item::Skipped.lost report actual information losses.
pub fn tally(items: &[Item]) -> (u64, u64) {
    let delivered = items.iter().filter(|i| matches!(i, Item::Packet(_))).count() as u64;
    let lost = items.iter().map(|i| match i { Item::Lost { first, last, by: LostBy::Lane } | Item::Skipped { first, last, .. } => last - first + 1, _ => 0 }).sum();
    (delivered, lost)
}

/// A source that waits `gap` before each poll, so consumers run while it publishes.
pub struct Paced<B>(pub B, pub Duration);

impl<B: Backend<'static>> Backend<'static> for Paced<B> {
    fn contract(&self) -> BackendContract<'static> {
        self.0.contract()
    }
    fn poll(&mut self, deadline: Instant) -> io::Result<Poll<'_>> {
        std::thread::sleep(self.1);
        self.0.poll(deadline)
    }
    fn control(&self) -> Arc<dyn Control> {
        self.0.control()
    }
    fn stop(&mut self) {
        self.0.stop()
    }
    fn restart(&mut self) -> io::Result<()> {
        self.0.restart()
    }
}

/// Permits at most one further non-heartbeat packet per consumer queue visit. The receive hook sets a
/// single permit, never accumulating them: a descheduled consumer cannot leave an unbounded producer backlog.
pub struct OnReceive<B>(pub B, pub Arc<std::sync::atomic::AtomicBool>, pub bool);

impl<B: Backend<'static>> Backend<'static> for OnReceive<B> {
    fn contract(&self) -> BackendContract<'static> { self.0.contract() }
    fn control(&self) -> Arc<dyn Control> { self.0.control() }
    fn stop(&mut self) { self.0.stop() }
    fn restart(&mut self) -> io::Result<()> { self.0.restart() }
    fn poll(&mut self, deadline: Instant) -> io::Result<Poll<'_>> {
        if self.2 && !self.1.swap(false, Ordering::SeqCst) {
            return Ok(Poll::Pending);
        }
        let next = self.0.poll(deadline)?;
        self.2 = matches!(&next, Poll::Packet(p) if !bare(p));
        Ok(next)
    }
}

/// Synthetic with its data reduced to `Decoded` packets (renumbered, End's committed seq with them), and a rate
/// change requested once the aux record of window `request_at` passed (or of every window, see [`Self::every`]), so
/// a transaction starts between two `Decoded` packets with no record between them.
pub struct DecodedOnly {
    inner: Synthetic,
    frame: Vec<u8>,
    seq: u64,
    request_at: u64,
    rate: u32,
    /// Events each `Decoded` packet carries instead of its own, by seq: its first event repeated.
    events: Option<fn(u64) -> usize>,
    buf: Vec<EventCD>,
    every: bool,
    /// Each Config record's effective values padded with zeros to this many bytes.
    pad: usize,
    pad_buf: Vec<u8>,
    /// The first `Decoded` packet at or after this seq left out, its seq kept: a gap admission sees.
    skip: Option<u64>,
    /// Seqs from this one on published `2^63` higher, minus it: a jump admission sees as a gap.
    shift: Option<u64>,
}

impl DecodedOnly {
    pub fn new(o: Options, request_at: u64, rate: u32) -> Self {
        DecodedOnly { inner: Synthetic::new(o).expect("valid options"), frame: Vec::new(), seq: 0, request_at, rate, events: None, buf: Vec::new(), every: false, pad: 0, pad_buf: Vec::new(), skip: None, shift: None }
    }

    /// A change requested after every window's aux record, alternating between two rates.
    pub fn every(self) -> Self {
        DecodedOnly { every: true, ..self }
    }

    pub fn pad(self, bytes: usize) -> Self {
        DecodedOnly { pad: bytes, ..self }
    }

    pub fn skip(self, seq: u64) -> Self {
        DecodedOnly { skip: Some(seq), ..self }
    }

    pub fn events(self, f: fn(u64) -> usize) -> Self {
        DecodedOnly { events: Some(f), ..self }
    }

    pub fn shift(self, at: u64) -> Self {
        DecodedOnly { shift: Some(at), ..self }
    }
}

fn shifted(shift: Option<u64>, seq: u64) -> u64 {
    match shift {
        Some(at) if seq >= at => seq - at + (1 << 63),
        _ => seq,
    }
}

impl Backend<'static> for DecodedOnly {
    fn contract(&self) -> BackendContract<'static> {
        self.inner.contract()
    }
    fn poll(&mut self, deadline: Instant) -> io::Result<Poll<'_>> {
        loop {
            // Some(request the change now) for a packet left out; None once the packet is in the frame.
            let skipped = match self.inner.poll(deadline)? {
                Poll::Pending => return Ok(Poll::Pending),
                Poll::Ended => return Ok(Poll::Ended),
                Poll::Packet(p) if matches!(p.record, Record::RawPacket(_) | Record::Trigger(_) | Record::Aux { .. }) => {
                    Some(self.every || matches!(p.record, Record::Aux { data, .. } if data == self.request_at.to_le_bytes()))
                }
                Poll::Packet(p) if matches!(p.record, Record::Decoded(_)) && self.skip.is_some_and(|k| self.seq + 1 >= k) => {
                    self.skip = None;
                    self.seq += 1;
                    Some(false)
                }
                Poll::Packet(p) => {
                    if !bare(&p) {
                        self.seq += 1;
                    }
                    let record = match (p.record, self.events) {
                        (Record::Config(c), _) if self.pad > 0 => {
                            self.pad_buf.clear();
                            self.pad_buf.extend_from_slice(c.effective);
                            self.pad_buf.resize(self.pad.max(c.effective.len()), 0);
                            Record::Config(Config { effective: &self.pad_buf, ..c })
                        }
                        (Record::End { tail, .. }, _) => Record::End { last_committed_seq: shifted(self.shift, self.seq - 1), tail },
                        (Record::Decoded(e), Some(f)) => {
                            self.buf.clear();
                            self.buf.extend(e.iter().next().map(|ev| std::iter::repeat(ev).take(f(self.seq))).into_iter().flatten());
                            Record::Decoded(self.buf[..].into())
                        }
                        (r, _) => r,
                    };
                    framed(&mut self.frame, &Packet { seq: shifted(self.shift, self.seq), record, ..p })?;
                    None
                }
            };
            match skipped {
                Some(true) => {
                    if self.every {
                        self.rate ^= 1;
                    }
                    let _ = self.inner.control().configure(RATE, &self.rate.to_le_bytes());
                }
                Some(false) => {}
                None => return Packet::decode(&self.frame).map(Poll::Packet).map_err(|e| io::Error::other(format!("{e:?}"))),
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

macro_rules! forward {
    () => {
        fn contract(&self) -> BackendContract<'static> {
            self.0.contract()
        }
        fn control(&self) -> Arc<dyn Control> {
            self.0.control()
        }
        fn stop(&mut self) {
            self.0.stop()
        }
        fn restart(&mut self) -> io::Result<()> {
            self.0.restart()
        }
    };
}

/// A source that counts its polls, so a test sees capture making progress without asking the session.
pub struct Counted<B>(pub B, pub Arc<AtomicU64>);

impl<B: Backend<'static>> Backend<'static> for Counted<B> {
    forward!();
    fn poll(&mut self, deadline: Instant) -> io::Result<Poll<'_>> {
        self.1.fetch_add(1, Ordering::SeqCst);
        self.0.poll(deadline)
    }
}

/// A source that calls `tag(false)` before each poll and `tag(true)` after, so a test can attribute what the
/// capture thread allocates outside the backend.
pub struct Tagged<B>(pub B, pub fn(bool));

impl<B: Backend<'static>> Backend<'static> for Tagged<B> {
    forward!();
    fn poll(&mut self, deadline: Instant) -> io::Result<Poll<'_>> {
        (self.1)(false);
        let p = self.0.poll(deadline);
        (self.1)(true);
        p
    }
}

/// A planted source fault, at the given poll (counted from 1).
#[derive(Clone, Copy)]
pub enum Fault {
    Panic(u64),
    /// The poll blocks this long, past its deadline.
    Block(u64, Duration),
    /// The destructor takes this long.
    SlowDrop(Duration),
    /// Once the source ended, capture stalls this long as it closes its first lane.
    StallClose(Duration),
    /// Once the source ended, capture stalls this long just before it publishes its first terminal record.
    StallPublish(Duration),
}

pub struct Planted<B>(pub B, pub Fault, pub u64);

impl<B: Backend<'static>> Backend<'static> for Planted<B> {
    forward!();
    fn poll(&mut self, deadline: Instant) -> io::Result<Poll<'_>> {
        self.2 += 1;
        match self.1 {
            Fault::Panic(at) if at == self.2 => panic!("planted source panic at poll {at}"),
            Fault::Block(at, d) if at == self.2 => std::thread::sleep(d),
            _ => {}
        }
        let r = self.0.poll(deadline);
        if let (Fault::StallClose(d) | Fault::StallPublish(d), Ok(Poll::Ended)) = (self.1, &r) {
            // The poll runs on the capture thread, so the hook stalls capture itself.
            let (mut once, point) = (true, if matches!(self.1, Fault::StallClose(_)) { At::Close } else { At::Publish });
            seam::set(Some(Box::new(move |at| {
                if at == point && std::mem::take(&mut once) {
                    std::thread::sleep(d);
                }
            })));
        }
        r
    }
}

impl<B> Drop for Planted<B> {
    fn drop(&mut self) {
        if let Fault::SlowDrop(d) = self.1 {
            std::thread::sleep(d);
        }
    }
}

/// Longest any rendezvous or completion wait lasts: a party that never comes fails its test instead of hanging it.
pub const LIMIT: Duration = Duration::from_secs(10);
/// Longest a held thread waits for its release; a test holds across several [`LIMIT`] waits, so this is longer.
pub const HOLD_LIMIT: Duration = Duration::from_secs(60);

/// A rendezvous: a thread arrives and holds until the test lets it go; the test waits for the arrival.
#[derive(Clone, Default)]
pub struct Gate(Arc<(Mutex<(bool, bool)>, Condvar)>);

impl Gate {
    /// A gate already let go: arriving only marks the arrival.
    pub fn open() -> Self {
        let g = Gate::default();
        g.release();
        g
    }

    /// Arrives, then holds until explicitly let go.
    pub fn hold(&self) { self.hold_until_released(); }

    /// Holds until explicitly released, at most [`HOLD_LIMIT`].
    pub fn hold_until_released(&self) { self.hold_for(HOLD_LIMIT); }

    /// Arrives, then holds until released; a release that never comes within `limit` panics on the held thread.
    pub fn hold_for(&self, limit: Duration) {
        let (m, c) = &*self.0;
        let mut state = m.lock().unwrap_or_else(|e| e.into_inner());
        state.0 = true;
        c.notify_all();
        let released = c.wait_timeout_while(state, limit, |state| !state.1).unwrap_or_else(|e| e.into_inner()).0 .1;
        assert!(released, "GATE_HOLD_LIMIT: held {limit:?} without a release");
    }

    /// Whether a thread arrived, waiting at most [`LIMIT`].
    pub fn arrived(&self) -> bool {
        let (m, c) = &*self.0;
        let s = m.lock().unwrap_or_else(|e| e.into_inner());
        c.wait_timeout_while(s, LIMIT, |s| !s.0).unwrap_or_else(|e| e.into_inner()).0 .0
    }

    /// Waits at most [`LIMIT`] for arrival or the producer's completion signal when its path skipped this gate.
    pub fn arrived_or_released(&self) -> bool {
        let (m, c) = &*self.0;
        let s = m.lock().unwrap_or_else(|e| e.into_inner());
        c.wait_timeout_while(s, LIMIT, |s| !s.0 && !s.1).unwrap_or_else(|e| e.into_inner()).0 .0
    }

    pub fn has_arrived(&self) -> bool { self.0 .0.lock().unwrap_or_else(|e| e.into_inner()).0 }

    pub fn released(&self) -> bool {
        self.0 .0.lock().unwrap_or_else(|e| e.into_inner()).1
    }

    pub fn release(&self) {
        let (m, c) = &*self.0;
        m.lock().unwrap_or_else(|e| e.into_inner()).1 = true;
        c.notify_all();
    }
}

/// Where a [`Held`] source holds the capture thread.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Point {
    /// Before the given poll (counted from 1).
    Poll(u64),
    /// At a seam point the capture thread passes.
    Seam(At),
    /// From the given poll on, the source answers `Pending` (capture still beating and handing over) until let go.
    Pending(u64),
}

/// A source that holds the capture thread at each point's gate the first time it gets there.
pub struct Held<B>(pub B, pub Vec<(Point, Gate)>, pub u64);

impl<B: Backend<'static>> Backend<'static> for Held<B> {
    forward!();
    fn poll(&mut self, deadline: Instant) -> io::Result<Poll<'_>> {
        self.2 += 1;
        if self.2 == 1 {
            // The first poll runs on the capture thread, so the hook holds capture itself.
            let mut seams: Vec<(At, Gate)> = self.1.iter().filter_map(|(p, g)| if let Point::Seam(a) = p { Some((*a, g.clone())) } else { None }).collect();
            seam::set(Some(Box::new(move |at| {
                if let Some(i) = seams.iter().position(|s| s.0 == at) {
                    seams.remove(i).1.hold();
                }
            })));
        }
        if let Some(i) = self.1.iter().position(|p| p.0 == Point::Poll(self.2)) {
            self.1.remove(i).1.hold();
        }
        if self.1.iter().any(|(p, g)| matches!(*p, Point::Pending(n) if self.2 >= n) && !g.released()) {
            std::thread::sleep(Duration::from_millis(1));
            return Ok(Poll::Pending);
        }
        self.0.poll(deadline)
    }
}

/// Holds the calling thread's queue from its next receive: lets `start` go, then waits for `until`'s actual arrival.
pub fn hold_queue(start: &Gate, until: &Gate) {
    let (s, u, mut once) = (start.clone(), until.clone(), true);
    seam::set(Some(Box::new(move |at| {
        if at == At::Recv && std::mem::take(&mut once) {
            s.release();
            u.arrived();
        }
    })));
}

/// Holds the queue until a publication attempt or independently observed producer completion.
pub fn hold_queue_until(start: &Gate, until: &Gate, completed: &Gate) {
    let (start, until, completed, mut once) = (start.clone(), until.clone(), completed.clone(), true);
    seam::set(Some(Box::new(move |at| {
        if at == At::Recv && std::mem::take(&mut once) {
            start.release();
            await_arrival_or_completion(&until, &completed, LIMIT);
        }
    })));
}

/// Waits for `until`'s arrival or `completed`'s release; neither within `limit` panics on the waiting thread.
pub fn await_arrival_or_completion(until: &Gate, completed: &Gate, limit: Duration) {
    let t0 = Instant::now();
    while !until.has_arrived() && !completed.released() {
        if t0.elapsed() >= limit { panic!("HOLD_QUEUE_LIMIT: no arrival and no completion within {limit:?}"); }
        std::thread::yield_now();
    }
}

/// Waits until `done` holds, at most [`LIMIT`]; whether it did.
pub fn until(mut done: impl FnMut() -> bool) -> bool {
    let t0 = Instant::now();
    while !done() {
        if t0.elapsed() >= LIMIT {
            return false;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    true
}

/// A monotonic clock advanced by test actions; host scheduling cannot age a session or batch.
#[derive(Clone)]
pub struct ManualClock(Arc<Mutex<Instant>>);

impl Default for ManualClock {
    fn default() -> Self { Self(Arc::new(Mutex::new(Instant::now()))) }
}

impl ManualClock {
    pub fn now(&self) -> Instant { *self.0.lock().unwrap() }
    pub fn advance(&self, by: Duration) { *self.0.lock().unwrap() += by; }
    pub fn reader(&self) -> Arc<dyn Fn() -> Instant + Send + Sync> {
        let clock = self.clone();
        Arc::new(move || clock.now())
    }
    pub fn install(&self, builder: &mut unievent_session::Builder) { builder.clock(self.reader()); }
    /// Capture is held at a known rendezvous before the watchdog deadline is advanced.
    pub fn expire(&self, session: &unievent_session::Session, held: &Gate) {
        assert!(held.arrived(), "capture did not reach the watchdog rendezvous");
        self.advance(Duration::from_secs(10));
        session.watchdog_tick();
    }
    /// Finish reaches its wait loop while a worker is still held, then its deadline passes.
    pub fn finish_deadline(&self) {
        let clock = self.clone();
        seam::set(Some(Box::new(move |at| {
            if at == At::FinishWait { clock.advance(Duration::from_secs(1)); }
        })));
    }
}

/// A destructor held at an explicit rendezvous rather than delayed for a wall duration.
pub struct DropHeld<B>(pub B, pub Gate);
impl<B: Backend<'static>> Backend<'static> for DropHeld<B> {
    forward!();
    fn poll(&mut self, deadline: Instant) -> io::Result<Poll<'_>> { self.0.poll(deadline) }
}
impl<B> Drop for DropHeld<B> { fn drop(&mut self) { self.1.hold_until_released(); } }

/// Advances the source's clock only when its backend explicitly reports no progress.
pub struct AdvancePending<B>(pub B, pub ManualClock, pub Duration);
impl<B: Backend<'static>> Backend<'static> for AdvancePending<B> {
    forward!();
    fn poll(&mut self, deadline: Instant) -> io::Result<Poll<'_>> {
        let p = self.0.poll(deadline)?;
        if matches!(p, Poll::Pending) { self.1.advance(self.2); }
        Ok(p)
    }
}

/// Signals that a finite producer completed even if a mutation skipped its expected gate.
pub struct ReleaseOnDrop<B>(pub B, pub Gate);
impl<B: Backend<'static>> Backend<'static> for ReleaseOnDrop<B> {
    forward!();
    fn poll(&mut self, deadline: Instant) -> io::Result<Poll<'_>> { self.0.poll(deadline) }
}
impl<B> Drop for ReleaseOnDrop<B> { fn drop(&mut self) { self.1.release(); } }
