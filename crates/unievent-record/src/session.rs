//! Bounded session adapter. A single worker owns the archive and all its file I/O. A timed-out call permanently
//! fails this adapter and drops its command sender. An OS operation already in progress cannot be cancelled; its
//! worker exits if that operation returns. A process-wide cap prevents repeated failures from accumulating workers.

use crate::decl::OwnedDecl;
use crate::{CloseReason, Recorder, Storage};
use std::fs::File;
use std::io;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, SyncSender};
use std::sync::Arc;
use std::time::{Duration, Instant};
use unievent_contract::BackendContract;
use unievent_session::{LostBy, Reason};

/// Maximum live recorder workers, including workers stuck in an OS operation after their facade timed out.
pub const MAX_RECORDER_WORKERS: usize = 8;
static WORKERS: AtomicUsize = AtomicUsize::new(0);
struct Permit;
impl Permit {
    fn acquire() -> io::Result<Self> {
        WORKERS.fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| (n < MAX_RECORDER_WORKERS).then_some(n + 1))
            .map(|_| Self).map_err(|_| io::Error::new(io::ErrorKind::WouldBlock, "recorder worker limit reached"))
    }
}
impl Drop for Permit { fn drop(&mut self) { WORKERS.fetch_sub(1, Ordering::AcqRel); } }

struct Source {
    decl: OwnedDecl,
    stream: u32,
    boot: u64,
    serial: Option<String>,
}
enum Command {
    Packet { seq: u64, wire: Vec<u8>, arrival_ns: u64 },
    Lost { first: u64, last: u64, by: LostBy },
    Uncertain { after: u64 },
    Source(Source),
    Close(CloseReason),
}

#[derive(Clone, Default)]
pub(crate) struct Time {
    #[cfg(feature = "seam")]
    runtime: Option<crate::seam::Runtime>,
}
impl Time {
    pub(crate) fn capture() -> Self {
        Self { #[cfg(feature = "seam")] runtime: crate::seam::snapshot() }
    }
    pub(crate) fn now(&self) -> Instant {
        #[cfg(feature = "seam")]
        if let Some(runtime) = &self.runtime { return runtime.now(); }
        Instant::now()
    }
    pub(crate) fn enter(&self) -> TimeGuard {
        TimeGuard { #[cfg(feature = "seam")] _runtime: crate::seam::enter(self.runtime.clone()) }
    }
    #[cfg(feature = "seam")]
    pub(crate) fn injected(&self) -> bool { self.runtime.is_some() }

}

pub(crate) struct TimeGuard {
    #[cfg(feature = "seam")]
    _runtime: crate::seam::RuntimeGuard,
}

/// A [`unievent_session::PacketRecorder`] backed by an exact archive. Construct after declaring one initial source on
/// the archive writer. `source` forwards a restart declaration before packets of its new boot. Each call waits at
/// most `Settings::sync_stall`; after any error this adapter refuses every later call. One packet of at most the
/// largest declared `max_packet` may be queued. No operation or Drop joins a worker that the OS may have blocked.
/// At most [`MAX_RECORDER_WORKERS`] workers can remain in flight process-wide; a ninth constructor refuses.
/// Session loss notifications carry no byte count or admission snapshot: the archive stores an explicit
/// `session_gap` and recovery conservatively labels that boot uncertain.
pub struct SessionRecorder<S: Storage + Send + 'static = File> {
    time: Time,
    commands: Option<SyncSender<Command>>,
    replies: Receiver<io::Result<()>>,
    stall: Duration,
    max_packet: usize,
    clock: (Instant, u64),
    copies: Option<Arc<unievent_session::Copies>>,
    marker: std::marker::PhantomData<S>,
}
impl<S: Storage + Send + 'static> SessionRecorder<S> {
    pub fn new(recorder: Recorder<S>) -> io::Result<Self> {
        let clock = recorder.clock;
        Self::with_clock(recorder, clock.0, clock.1)
    }
    /// Use the exact host clock pair that the session sampled.
    pub fn with_clock(recorder: Recorder<S>, instant: Instant, monotonic_ns: u64) -> io::Result<Self> {
        #[cfg(feature = "seam")]
        let recorder = recorder.with_time(Time::capture());
        let stall = recorder.stall();
        let max_packet = recorder.max_packet;
        Self::from_factory(stall, max_packet, (instant, monotonic_ns), move || Ok(recorder))
    }
    /// Bounds file creation, storage probing and source declaration as well as later recording calls. The factory
    /// runs under the same eight-worker cap and returns a writer with exactly one source, matching `stall`, and
    /// `max_packet` no larger than the supplied bound. Its OS calls may continue after a timeout, holding a permit.
    pub fn from_factory(
        stall: Duration,
        max_packet: usize,
        clock: (Instant, u64),
        factory: impl FnOnce() -> io::Result<Recorder<S>> + Send + 'static,
    ) -> io::Result<Self> {
        let time = Time::capture();
        let began = time.now();
        if stall.is_zero() || max_packet == 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "positive sync_stall and max_packet are required"));
        }
        let permit = Permit::acquire()?;
        let (commands, inbox) = mpsc::sync_channel(1);
        let (outbox, replies) = mpsc::sync_channel(1);
        let (ready_tx, ready) = mpsc::sync_channel(1);
        #[cfg(feature = "seam")]
        let runtime = time.runtime.clone();
        std::thread::Builder::new().name("event-vision-sdk-archive".into()).spawn(move || {
            #[cfg(feature = "seam")]
            let _runtime = crate::seam::enter(runtime);
            let _permit = permit;
            let mut ready_tx = Some(ready_tx);
            let result = match catch_unwind(AssertUnwindSafe(|| -> io::Result<()> {
                let mut recorder = factory()?;
                if recorder.sources.len() != 1 || recorder.max_packet == 0 || recorder.max_packet > max_packet || recorder.stall() != stall {
                    return Err(io::Error::new(io::ErrorKind::InvalidInput, "factory must declare one source within max_packet and match sync_stall"));
                }
                recorder.clock = clock;
                let active = *recorder.sources.keys().next().unwrap();
                if ready_tx.take().unwrap().try_send(Ok(recorder.max_packet)).is_err() { return Ok(()); }
                run(recorder, active, inbox, &outbox);
                Ok(())
            })) {
                Ok(result) => result,
                Err(_) => Err(io::Error::other("recorder worker panicked")),
            };
            if let Err(e) = result {
                if let Some(ready_tx) = ready_tx { let _ = ready_tx.try_send(Err(e)); }
                else { let _ = outbox.try_send(Err(e)); }
            }
        })?;
        let mut adapter = Self { time, commands: Some(commands), replies, stall, max_packet, clock, copies: None, marker: std::marker::PhantomData };
        match receive(&ready, stall.saturating_sub(adapter.time.now().saturating_duration_since(began)), &adapter.time) {
            Ok(Ok(declared)) => { adapter.max_packet = declared; Ok(adapter) },
            Ok(Err(e)) => Err(e),
            Err(RecvTimeoutError::Timeout) => Err(io::Error::new(io::ErrorKind::TimedOut, "recorder startup exceeded sync_stall")),
            Err(RecvTimeoutError::Disconnected) => Err(io::Error::other("recorder worker stopped during startup")),
        }
    }
    /// A supervisor must forward a new declaration before delivering that boot's packets.
    pub fn source(&mut self, declaration: &BackendContract) -> io::Result<()> {
        let began = self.time.now();
        // Refuse unbounded declaration copies before allocation. A walk is replayed only after sizing it.
        let mut size = 0usize;
        declaration.walk(&mut |b| { size = size.saturating_add(b.len()); });
        if size > 1 << 20 || declaration.identity.serial.is_some_and(|s| s.len() > 1 << 20) {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "source declaration exceeds 1 MiB limit"));
        }
        let mut walk = Vec::with_capacity(size);
        declaration.walk(&mut |b| walk.extend_from_slice(b));
        let decl = OwnedDecl::decode(&walk).ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "source declaration"))?;
        self.call_since(Command::Source(Source { decl, stream: declaration.identity.stream.0, boot: declaration.identity.boot.0,
            serial: declaration.identity.serial.map(str::to_owned) }), began)?;
        self.max_packet = self.max_packet.max(declaration.resources.max_packet as usize);
        Ok(())
    }
    fn call(&mut self, command: Command) -> io::Result<()> { self.call_since(command, self.time.now()) }
    fn call_since(&mut self, command: Command, began: Instant) -> io::Result<()> {
        if self.time.now().saturating_duration_since(began) >= self.stall {
            self.commands.take();
            return Err(io::Error::new(io::ErrorKind::TimedOut, "recorder exceeded sync_stall"));
        }
        let Some(tx) = self.commands.as_ref() else { return Err(io::Error::new(io::ErrorKind::BrokenPipe, "session recorder already failed or closed")); };
        let sent = tx.try_send(command);
        let result = match sent {
            Ok(()) => match receive(&self.replies, self.stall.saturating_sub(self.time.now().saturating_duration_since(began)), &self.time) {
                Ok(r) => r,
                Err(RecvTimeoutError::Timeout) => Err(io::Error::new(io::ErrorKind::TimedOut, "recorder exceeded sync_stall")),
                Err(RecvTimeoutError::Disconnected) => Err(io::Error::other("recorder worker stopped")),
            },
            Err(_) => self.replies.try_recv().unwrap_or_else(|_| Err(io::Error::other("recorder worker unavailable"))),
        };
        if result.is_err() { self.commands.take(); }
        result
    }
}
impl<S: Storage + Send + 'static> unievent_session::PacketRecorder for SessionRecorder<S> {
    fn set_copies(&mut self, copies: Arc<unievent_session::Copies>) { self.copies = Some(copies); }
    fn source(&mut self, declaration: &BackendContract<'_>) -> io::Result<()> {
        SessionRecorder::source(self, declaration)
    }
    fn packet(&mut self, seq: u64, wire: &[u8], arrived: Instant) -> io::Result<()> {
        let began = self.time.now();
        if wire.len() > self.max_packet {
            self.commands.take();
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "packet exceeds declared max_packet"));
        }
        let wire = wire.to_vec();
        if let Some(copies) = &self.copies { copies.recorder_packet_copy(); }
        self.call_since(Command::Packet { seq, wire, arrival_ns: stamp(self.clock, arrived) }, began)
    }
    fn lost(&mut self, first: u64, last: u64, by: LostBy) -> io::Result<()> {
        if first == 0 || first > last { return Err(io::Error::new(io::ErrorKind::InvalidInput, "invalid loss range")); }
        self.call(Command::Lost { first, last, by })
    }
    fn uncertain(&mut self, after: u64) -> io::Result<()> { self.call(Command::Uncertain { after }) }
    fn close(&mut self, reason: &Reason) -> io::Result<()> {
        let reason = match reason {
            Reason::SourceEnded => CloseReason::SourceEnd,
            Reason::ControlOverflow => CloseReason::EvidenceOverflow,
            Reason::Stopped => CloseReason::Stop,
            Reason::SourceFailed(_) | Reason::BranchFailed(_) | Reason::CapturePanicked(_)
                | Reason::CaptureSilent | Reason::Full | Reason::Dropped => CloseReason::Failed,
        };
        let result = self.call(Command::Close(reason));
        self.commands.take();
        result
    }
}
fn stamp(clock: (Instant, u64), at: Instant) -> u64 {
    if at >= clock.0 { clock.1.saturating_add(at.duration_since(clock.0).as_nanos().min(u64::MAX as u128) as u64) }
    else { clock.1.saturating_sub(clock.0.duration_since(at).as_nanos().min(u64::MAX as u128) as u64) }
}
fn run<S: Storage + Send + 'static>(recorder: Recorder<S>, mut active: (u32, u64), inbox: Receiver<Command>, outbox: &SyncSender<io::Result<()>>) {
    let mut recorder = Some(recorder);
    let mut ended = false;
    loop {
        let now = || stamp(recorder.as_ref().unwrap().clock, Instant::now());
        let command = match inbox.recv_timeout(Duration::from_millis(50)) {
            Ok(c) => c,
            Err(RecvTimeoutError::Disconnected) => return,
            Err(RecvTimeoutError::Timeout) => {
                let t = now();
                if let Err(e) = recorder.as_mut().unwrap().tick(t) { let _ = outbox.try_send(Err(e)); return; }
                continue;
            }
        };
        let t = now();
        let close = matches!(command, Command::Close(_));
        let r = match command {
            Command::Packet { seq, wire, arrival_ns } => {
                if wire.get(32..40).and_then(|b| b.try_into().ok()).map(u64::from_le_bytes) != Some(seq) {
                    Err(io::Error::new(io::ErrorKind::InvalidData, "delivery sequence differs from packet"))
                } else {
                    recorder.as_mut().unwrap().packet(&wire, arrival_ns).map(|_| {
                        // packet() validated the whole header; reading it here adds no CRC or validation pass.
                        active = (u32::from_le_bytes(wire[16..20].try_into().unwrap()), u64::from_le_bytes(wire[24..32].try_into().unwrap()));
                        ended = wire[5] == 8; // End's v1 kind; packet() already validated the wire.
                    }).map_err(io::Error::from)
                }
            }
            Command::Lost { first, last, by } => recorder.as_mut().unwrap().session_gap(active.0, active.1, first, last,
                match by { LostBy::Source => "source", LostBy::Lane => "lane" }, ended && matches!(by, LostBy::Source), t).map(|_| ()),
            Command::Uncertain { after } => {
                let writer = recorder.as_mut().unwrap();
                if ended { writer.termination_between_boots(active.0, active.1, after, t) }
                else { writer.termination(active.0, active.1, after, "session", t) }.map(|_| ())
            },
            Command::Source(source) => source.decl.with(source.stream, source.boot, source.serial.as_deref(), |d| {
                let writer = recorder.as_mut().unwrap();
                let key = (source.stream, source.boot);
                // Session announces the initially declared boot too. Do not write a duplicate metadata record.
                match writer.sources.get(&key) {
                    Some((digest, _)) if *digest == d.digest() => { active = key; Ok(()) }
                    Some(_) => Err(io::Error::new(io::ErrorKind::InvalidData, "source boot already has a different declaration")),
                    None => writer.source(d, t).map(|_| { active = key; ended = false; }),
                }
            }),
            Command::Close(reason) => recorder.take().unwrap().close_checked(reason, t).map(|_| ()),
        };
        let failed = r.is_err();
        if outbox.try_send(r).is_err() || failed || close { return; }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn worker_permits_refuse_accumulation_and_release() {
        let permits: Vec<_> = (0..MAX_RECORDER_WORKERS).map(|_| Permit::acquire().unwrap()).collect();
        assert!(matches!(Permit::acquire(), Err(ref e) if e.kind() == io::ErrorKind::WouldBlock));
        drop(permits);
        assert!(Permit::acquire().is_ok());
    }
}

// Keep observation on the duration actually passed to the real channel wait.
fn receive<T>(receiver: &Receiver<T>, duration: Duration, time: &Time) -> Result<T, RecvTimeoutError> {
    #[cfg(feature = "seam")]
    crate::seam::wait(duration);
    #[cfg(feature = "seam")]
    if let Some(runtime) = &time.runtime {
        match runtime.receive(duration) {
            crate::seam::Receive::Real => {},
            crate::seam::Receive::Reply => return receiver.recv().map_err(|_| RecvTimeoutError::Disconnected),
            crate::seam::Receive::Timeout => return receiver.try_recv().map_err(|e| match e {
                mpsc::TryRecvError::Empty => RecvTimeoutError::Timeout,
                mpsc::TryRecvError::Disconnected => RecvTimeoutError::Disconnected,
            }),
        }
    }
    #[cfg(not(feature = "seam"))]
    let _ = time;
    receiver.recv_timeout(duration)
}
