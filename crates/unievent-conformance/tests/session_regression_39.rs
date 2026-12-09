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
fn today_session_delivered_counts_only_data() {
    let mut b = Builder::new(Config::default()).unwrap(); ManualClock::default().install(&mut b);
    let sub = b.subscribe("all", lane(100, 100, Policy::Required { fail: false })).unwrap();
    let s = b.start(Synthetic::new(Options { windows: 4, ..Options::default() }).unwrap());
    let items = drain(&sub);
    let h = finish(s);
    let data = items.iter().filter(|i| matches!(i, Item::Packet(d) if !d.control)).count() as u64;
    let end = items.iter().find_map(|i| match i { Item::Packet(d) => d.with(|p| if let Record::End { last_committed_seq, .. } = p.record { Some((d.seq, last_committed_seq)) } else { None }), _ => None }).unwrap();
    assert!(h.lanes[0].delivered == data && data > 0 && end.0 > end.1 && h.tail == Tail::Complete { last: end.1 }, "data count {data}, End {end:?}, health {h:?}");
}
