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
#[test]
fn today_session_source_failure_delivers_uncertain() {
    let mut b = Builder::new(Config::default()).unwrap(); ManualClock::default().install(&mut b);
    let sub = b.subscribe("all", lane(100, 100, Policy::Required { fail: false })).unwrap();
    let s = b.start(session_backend_util::Flaky::new(Options::default(), Some(5), 0, Duration::ZERO));
    let items = drain(&sub);
    let h = finish(s);
    assert!(matches!(items.as_slice(), [.., Item::Uncertain { .. }, Item::Ended(Reason::SourceFailed(_))]) && matches!(h.tail, Tail::Uncertain { .. }), "source failure without suffix: {items:?}; health {h:?}");
}

struct FailsAfterEnd { inner: Synthetic, ended: bool }
impl Backend<'static> for FailsAfterEnd {
    fn contract(&self) -> BackendContract<'static> { self.inner.contract() }
    fn control(&self) -> Arc<dyn Control> { self.inner.control() }
    fn stop(&mut self) { self.inner.stop() }
    fn restart(&mut self) -> io::Result<()> { self.inner.restart() }
    fn poll(&mut self, deadline: Instant) -> io::Result<Poll<'_>> {
        if self.ended { return Err(io::Error::other("source failed after publishing End")); }
        let p = self.inner.poll(deadline)?;
        self.ended = matches!(p, Poll::Packet(Packet { record: Record::End { .. }, .. }));
        Ok(p)
    }
}
#[test]
fn today_session_source_failure_after_end_still_delivers_uncertain() {
    let mut b = Builder::new(Config::default()).unwrap(); ManualClock::default().install(&mut b);
    let sub = b.subscribe("all", lane(100, 100, Policy::Required { fail: false })).unwrap();
    let s = b.start(FailsAfterEnd { inner: Synthetic::new(Options { windows: 2, ..Options::default() }).unwrap(), ended: false });
    let items = drain(&sub);
    let h = finish(s);
    assert!(matches!(items.as_slice(), [.., Item::Uncertain { .. }, Item::Ended(Reason::SourceFailed(_))]) && matches!(h.tail, Tail::Uncertain { .. }), "post-End source failure certified: {items:?}; {h:?}");
}
