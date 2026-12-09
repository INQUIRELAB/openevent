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
fn today_session_earlier_gap_keeps_source_uncertain() {
    let mut b = Builder::new(Config::default()).unwrap(); ManualClock::default().install(&mut b);
    let sub = b.subscribe("all", lane(100, 100, Policy::Required { fail: false })).unwrap();
    let s = b.start(DecodedOnly::new(Options { windows: 4, ..Options::default() }, u64::MAX, 1).skip(3));
    let items = drain(&sub);
    let h = finish(s);
    assert!(h.source_lost > 0 && items.iter().any(|i| matches!(i, Item::Lost { by: LostBy::Source, .. })) && matches!(h.tail, Tail::Uncertain { .. }), "earlier gap source verdict: {h:?}");
}
