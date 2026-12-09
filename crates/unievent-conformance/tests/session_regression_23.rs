#![allow(unused_imports, dead_code)]
//! Regression paths for the session findings from the second documentation wave.
mod session_util;
mod session_backend_util;
use session_util::{drain, lane, DecodedOnly, ManualClock};
use std::io;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use unievent_backend::{framed, Backend, Control, Poll};
use unievent_backend_synthetic::{Options, Synthetic};
use unievent_contract::{BackendContract, Packet, Progress, Record};
use unievent_session::{Builder, Config, Item, LostBy, Policy, Reason, Recorder, Supervise, Tail};

fn sup(b: &mut Builder) {
    b.supervise(Supervise { attempts: 1, backoff: Duration::ZERO, max_backoff: Duration::ZERO, silent: None });
}
// The injected clock stays fixed while the finite source completes; host throughput cannot expire it.
fn finish(s: unievent_session::Session) -> unievent_session::Health {
    s.finish(Duration::from_secs(3)).unwrap_or_else(|e| panic!("session failed to finish: {:?}", e.0))
}
/// A naturally exhausted source must finish without attempting any restart.
struct ObserveRestart<B>(B, Arc<std::sync::atomic::AtomicUsize>);
impl<B: Backend<'static>> Backend<'static> for ObserveRestart<B> {
    fn contract(&self) -> BackendContract<'static> { self.0.contract() }
    fn control(&self) -> Arc<dyn Control> { self.0.control() }
    fn stop(&mut self) { self.0.stop(); }
    fn finished(&self) -> bool { self.0.finished() }
    fn poll(&mut self, deadline: Instant) -> io::Result<Poll<'_>> { self.0.poll(deadline) }
    fn restart(&mut self) -> io::Result<()> {
        self.1.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Err(io::Error::other("finite exhausted source must not restart"))
    }
}
#[test]
fn today_session_finite_finished_is_terminal() {
    use unievent_backend_genx320::{Genx320, fake::{FakeDevice, FakeFaults}};
    let source = Genx320::new(FakeDevice::new({
        let data = unievent_conformance::words::le(&[unievent_conformance::words::th(6400), unievent_conformance::words::cd(0, 1, 1, 6401, 1)]);
        let meta = unievent_capture::FrameMeta { sequence: 0, timestamp_us: 1_000_000, error: false, bytesused: data.len() as u32 };
        vec![(data, meta)].into()
    }, FakeFaults::default()).clearing(), Default::default()).unwrap().with_clock(ManualClock::default().reader());
    let mut b = Builder::new(Config::default()).unwrap(); ManualClock::default().install(&mut b); sup(&mut b);
    let sub = b.subscribe("all", lane(100, 100, Policy::Required { fail: false })).unwrap();
    let restarts = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let r = b.start(ObserveRestart(source, restarts.clone())).finish(Duration::from_millis(200));
    let attempts = restarts.load(std::sync::atomic::Ordering::SeqCst);
    let h = r.as_ref().map(|h| h.clone()).unwrap_or_else(|e| e.0.clone());
    drop(sub);
    assert!(r.is_ok() && attempts == 0 && h.restarts == 0 && h.lanes[0].ended == Some(Reason::SourceEnded), "finite Finished repeated under supervision: {h:?}; restart attempts {attempts}");
}
