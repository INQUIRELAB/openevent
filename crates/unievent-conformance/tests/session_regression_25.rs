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
struct LateDiskFull;
impl Recorder for LateDiskFull {
    fn packet(&mut self, _: u64, _: &[u8], _: Instant) -> io::Result<()> { Ok(()) }
    fn lost(&mut self, _: u64, _: u64, _: LostBy) -> io::Result<()> { Ok(()) }
    fn uncertain(&mut self, _: u64) -> io::Result<()> { Ok(()) }
    fn close(&mut self, _: &Reason) -> io::Result<()> { Err(io::Error::from_raw_os_error(28)) }
}
#[test]
fn today_session_late_enospc_is_lane_failure() {
    let mut b = Builder::new(Config::default()).unwrap(); ManualClock::default().install(&mut b);
    b.record("disk", lane(100, 100, Policy::Required { fail: true }), Box::new(LateDiskFull)).unwrap();
    let h = finish(b.start(Synthetic::new(Options { windows: 2, ..Options::default() }).unwrap()));
    assert!(h.branches[0].failed.is_some() && matches!(h.lanes[0].ended, Some(Reason::BranchFailed(_))) && matches!(h.lanes[0].cause, Some(Reason::BranchFailed(_))) && matches!(h.lanes[0].tail, Tail::Uncertain { .. }), "late ENOSPC: {h:?}");
}
