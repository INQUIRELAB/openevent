use std::io;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};
use unievent_backend::harness::{Delivered, Stimulus};
use unievent_backend_genx320::device::Ops;
use unievent_backend_genx320::fake::{cut, FakeDevice, FakeFaults};
use unievent_backend_genx320::{Genx320, Options};
use unievent_capture::{build_ledger, FrameMeta, SourceGuarantees};
use unievent_raw::RawHeader;
use unievent_session::{Builder, Config, Item, Lane, LostBy, Policy, RecvError, Supervise};

#[path = "support/checked.rs"] mod checked;
#[cfg(feature = "test-seams")]
#[path = "support/frame_steps.rs"] mod frame_steps;

#[cfg(feature = "test-seams")]
enum ViewerStep { Through(u64), Disconnect, Connect, Stop }

/// The fake camera, one frame every 3 ms, that fails with EIO after 60 frames of each of its first `failures` boots,
/// as a cable fault would.
struct Flaky {
    inner: FakeDevice,
    next: Option<Instant>,
    frames: usize,
    failures: u32,
    #[cfg(feature = "test-seams")]
    steps: Arc<AtomicBool>,
    #[cfg(feature = "test-seams")]
    finished: Arc<AtomicBool>,
}

impl Stimulus for Flaky {
    type Meta = FrameMeta;
    fn advance(&mut self, deadline: Instant) -> io::Result<Delivered> {
        if self.failures > 0 && self.frames == 60 {
            self.failures -= 1;
            return Err(io::Error::from_raw_os_error(5)); // EIO
        }
        #[cfg(feature = "test-seams")]
        {
            // Yield the real poll to Session while this frame lacks its consumer permit, so pending lane handoffs
            // can be flushed without acquiring another frame or advancing the checked clock.
            if !self.finished.load(Ordering::SeqCst) && !self.steps.swap(false, Ordering::SeqCst) {
                thread::yield_now();
                return Ok(Delivered::Pending);
            }
            let got = self.inner.advance(deadline)?;
            if got == Delivered::Unit { self.frames += 1; }
            Ok(got)
        }
        #[cfg(not(feature = "test-seams"))]
        {
        let due = *self.next.get_or_insert_with(Instant::now);
        if due > deadline {
            thread::sleep(deadline.saturating_duration_since(Instant::now()));
            return Ok(Delivered::Pending);
        }
        thread::sleep(due.saturating_duration_since(Instant::now()));
        let got = self.inner.advance(deadline)?;
        if got == Delivered::Unit {
            (self.next, self.frames) = (Some(due + Duration::from_millis(3)), self.frames + 1);
        }
        Ok(got)
        }
    }
    fn held(&self) -> Option<(&[u8], FrameMeta)> {
        self.inner.held()
    }
}

impl Ops for Flaky {
    fn restart(&mut self) -> io::Result<()> {
        (self.next, self.frames) = (None, 0);
        self.inner.restart()
    }
    fn halt(&mut self) {
        self.inner.halt()
    }
    fn cutoff(&mut self, deadline: Instant) -> io::Result<()> {
        self.inner.cutoff(deadline)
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
    fn cleared(&mut self) -> bool {
        self.inner.cleared()
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args().nth(1).unwrap_or_else(|| {
        eprintln!("usage: unattended_1 <genx320.raw>");
        std::process::exit(1);
    });
    let file = std::fs::read(&path)?;
    let header = RawHeader::read(&mut &file[..])?;
    let frames = cut(&file[header.header_bytes as usize..], 5, 128, |_| 4000);
    let device = FakeDevice::new(frames.into(), FakeFaults::default())
        .clearing()
        .declaring(SourceGuarantees { startup_continuous: false, unwritten_zero: true });
    #[cfg(feature = "test-seams")]
    let steps = Arc::new(AtomicBool::new(false));
    #[cfg(feature = "test-seams")]
    let finished = Arc::new(AtomicBool::new(false));
    let backend = Genx320::new(Flaky { inner: device, next: None, frames: 0, failures: 3,
        #[cfg(feature = "test-seams")] steps: steps.clone(),
        #[cfg(feature = "test-seams")] finished: finished.clone(),
    }, Options::default())?;
    let boots = backend.boot_accounts();

    // Supervision: restart after a failure, a silence or an uncertain end, waiting 50 ms, then 100, 200 ... up to 1 s.
    let mut builder = Builder::new(Config::default()).map_err(|e| format!("session: {e:?}"))?;
    checked::freeze(&mut builder);
    #[cfg(feature = "test-seams")]
    let backend = frame_steps::Checked::new(backend, Instant::now(), false);
    let mut supervise = Supervise { backoff: Duration::from_millis(50), max_backoff: Duration::from_secs(1), ..Supervise::default() };
    #[cfg(feature = "test-seams")]
    { supervise.backoff = Duration::ZERO; supervise.max_backoff = Duration::ZERO; }
    builder.supervise(supervise);
    // A ledger lane that never ends on a full queue (it records a gap), and room for one viewer at a time.
    let ledger = builder.subscribe("ledger", Lane { credits: 512, control: 128, policy: Policy::Required { fail: false } }).map_err(|e| format!("lane: {e:?}"))?;
    let viewer = Lane { credits: 32, control: 16, policy: Policy::DropOldest };
    builder.spare(viewer.credits + viewer.control).map_err(|e| format!("spare: {e:?}"))?;
    let session = Arc::new(builder.start(backend));

    // A viewer that connects for 150 ms, disconnects for 50 ms, and connects again, until the run stops.
    let stop = Arc::new(AtomicBool::new(false));
    #[cfg(not(feature = "test-seams"))]
    let viewers = {
        let (session, stop) = (Arc::clone(&session), Arc::clone(&stop));
        thread::spawn(move || {
            let mut seen = Vec::new();
            while !stop.load(Ordering::SeqCst) {
                let Ok(sub) = session.subscribe("viewer", viewer) else { break };
                let until = Instant::now() + Duration::from_millis(150);
                let (mut first, mut last, mut ordered) = (None, 0u64, true);
                while Instant::now() < until {
                    let (a, b) = match sub.recv(Duration::from_millis(20)) {
                        Ok(Item::Packet(d)) => (d.seq, d.seq),
                        Ok(Item::Lost { first, last, .. }) => (first, last),
                        _ => continue,
                    };
                    first.get_or_insert(a);
                    ordered &= a > last || last == 0;
                    last = b;
                }
                seen.push((first == Some(1), ordered));
                drop(sub);
                thread::sleep(Duration::from_millis(50));
            }
            seen
        })
    };

    // Checked runs schedule the same connect/disconnect behavior at packet boundaries. Every command is
    // acknowledged after the viewer has actually received the corresponding publication.
    #[cfg(feature = "test-seams")]
    let (viewer_step, viewer_ack, viewers) = {
        use std::sync::mpsc;
        let (commands, rx) = mpsc::channel();
        let (ack, replies) = mpsc::channel();
        let session = session.clone();
        let worker = thread::spawn(move || {
            let mut sub = Some(session.subscribe("viewer", viewer).unwrap());
            let (mut first, mut last, mut ordered) = (None, 0u64, true);
            let mut seen = Vec::new();
            ack.send(()).unwrap();
            while let Ok(command) = rx.recv() {
                match command {
                    ViewerStep::Through(seq) => if let Some(sub) = &sub {
                        while last < seq {
                            let (a, b) = match sub.recv(Duration::from_millis(20)).unwrap() {
                                Item::Packet(d) => (d.seq, d.seq),
                                Item::Lost { first, last, .. } => (first, last),
                                Item::Skipped { first, last, .. } => (first, last),
                                Item::Uncertain { .. } => continue,
                                Item::Ended(_) => break,
                            };
                            first.get_or_insert(a);
                            ordered &= a > last || last == 0;
                            last = b;
                        }
                    },
                    ViewerStep::Disconnect | ViewerStep::Stop => {
                        if sub.take().is_some() { seen.push((first == Some(1), ordered)); }
                        if matches!(command, ViewerStep::Stop) { break; }
                    }
                    ViewerStep::Connect => {
                        sub = Some(session.subscribe("viewer", viewer).unwrap());
                        (first, last, ordered) = (None, 0, true);
                    }
                }
                ack.send(()).unwrap();
            }
            seen
        });
        replies.recv().unwrap();
        steps.store(true, Ordering::SeqCst);
        (commands, replies, worker)
    };

    // The ledger lane: every boot, every source loss, in order.
    let (mut boot, mut packets, mut in_boot) = (0u64, 0u64, 0u64);
    let ended = loop {
        match ledger.recv(Duration::from_millis(200)) {
            Ok(Item::Packet(d)) => {
                packets += 1;
                if d.boot.0 != boot {
                    (boot, in_boot) = (d.boot.0, 0);
                    println!("boot {boot}: first seq {}", d.seq);
                }
                in_boot += 1;
                #[cfg(feature = "test-seams")]
                {
                    viewer_step.send(ViewerStep::Through(d.seq)).unwrap();
                    viewer_ack.recv().unwrap();
                    let change = match packets { 45 | 105 => Some(ViewerStep::Disconnect), 60 | 120 => Some(ViewerStep::Connect), _ => None };
                    if let Some(change) = change { viewer_step.send(change).unwrap(); viewer_ack.recv().unwrap(); }
                    if matches!(d.packet().record, unievent_contract::Record::RawPacket(_)) { steps.store(true, Ordering::SeqCst); }
                }
                // Stop in the fourth boot, after 120 packets: an orderly stop, as a service does at shutdown.
                if boot == 4 && in_boot == 120 {
                    stop.store(true, Ordering::SeqCst);
                    session.stop();
                    #[cfg(feature = "test-seams")]
                    finished.store(true, Ordering::SeqCst);
                }
            }
            Ok(Item::Lost { first, last, by: LostBy::Source }) => println!("lost:   seqs {first} to {last}, by the source (a restart)"),
            Ok(Item::Lost { first, last, by: LostBy::Lane }) => println!("lost:   seqs {first} to {last}, by this lane"),
            Ok(Item::Skipped { first, last, lost }) => println!("skipped: seqs {first} to {last}, {lost} lost by this lane"),
            Ok(Item::Uncertain { after }) => println!("uncertain after seq {after}"),
            Ok(Item::Ended(why)) => break why,
            Err(RecvError::Timeout) => {}
            Err(_) => return Err("the ledger lane was closed".into()),
        }
    };
    stop.store(true, Ordering::SeqCst);
    #[cfg(feature = "test-seams")]
    viewer_step.send(ViewerStep::Stop).unwrap();
    let seen = viewers.join().map_err(|_| "the viewer thread panicked")?;
    println!("ledger lane: {packets} packets, ended {ended:?}");
    println!("viewers: {} connections; each began with the loss of every earlier seq: {}; each in order: {}", seen.len(), seen.iter().all(|s| s.0), seen.iter().all(|s| s.1));

    // A shutdown deadline: the session gets 5 s to finish; past it, `finish` returns the health it has.
    let session = Arc::try_unwrap(session).map_err(|_| "the session is still shared")?;
    let h = session.finish(Duration::from_secs(5)).map_err(|s| format!("session still running: {:?}", s.0))?;
    println!("health: restarts {}, source lost {}, stalls {}, tail {:?}", h.restarts, h.source_lost, h.stalls, h.tail);

    // Restart evidence: one ledger per boot.
    let boots = boots.lock().map_err(|_| "boot ledgers lock poisoned")?;
    for (id, acc) in &boots.boots {
        let (ledger, _) = build_ledger(&acc.decoder, &acc.acct);
        let lost = ledger.events_lost();
        println!("boot {}: {} frames, events lost at least {}, upper bound {:?}, source error {:?}", id.0, acc.acct.frames, lost.lo(), lost.hi(), acc.acct.source_error);
    }
    Ok(())
}
