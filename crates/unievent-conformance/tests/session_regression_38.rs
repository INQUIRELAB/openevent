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
fn today_session_bare_heartbeats_are_liveness_only() {
    let o = Options { windows: 8, progress_every: 1, ..Options::default() };
    let truth = session_util::Published::synthetic(o);
    let bare = truth.packets.iter().filter(|p| p.1).count() as u64;
    let mut b = Builder::new(Config::default()).unwrap(); ManualClock::default().install(&mut b);
    let sub = b.subscribe("all", lane(100, 100, Policy::Required { fail: false })).unwrap();
    let h = finish(b.start(Synthetic::new(o).unwrap()));
    let got = drain(&sub).into_iter().filter(|i| matches!(i, Item::Packet(_))).count() as u64;
    assert!(bare > 0 && h.beats > 0 && h.admitted == got && h.admitted + bare == truth.packets.len() as u64 && h.refused == 0 && h.source_lost == 0 && matches!(h.tail, Tail::Complete { .. }), "liveness-only bare heartbeats: bare {bare}, got {got}, health {h:?}");
}
