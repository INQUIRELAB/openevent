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
fn today_session_slow_viewer_counts_controls_without_ending() {
    for policy in [Policy::DropNewest, Policy::DropOldest] {
        let mut b = Builder::new(Config { slots: 48, ..Config::default() }).unwrap(); ManualClock::default().install(&mut b);
        let sub = b.subscribe("viewer", lane(2, 2, policy)).unwrap();
        let src = DecodedOnly::new(Options { windows: 2000, reset_at: None, ..Options::default() }, 0, 2).every();
        let h = finish(b.start(src));
        let items = drain(&sub);
        let missed: u64 = items.iter().map(|i| match i { Item::Lost { first, last, by: LostBy::Lane } => last-first+1, _ => 0 }).sum();
        assert!(h.lanes[0].ended == Some(Reason::SourceEnded) && h.lanes[0].lost > 100 && missed == h.lanes[0].lost && items.len() < 30 && h.starved == 0, "slow {policy:?}: {} items, missed {missed}, health {h:?}", items.len());
    }
}

#[test]
fn today_session_slow_viewer_source_gaps_stay_bounded() {
    let mut b = Builder::new(Config { slots: 48, ..Config::default() }).unwrap(); ManualClock::default().install(&mut b);
    let sub = b.subscribe("viewer", lane(2, 2, Policy::DropNewest)).unwrap();
    let src = DecodedOnly::new(Options { windows: 2000, reset_at: None, ..Options::default() }, u64::MAX, 2).skip(3);
    let h = finish(b.start(src));
    let items = drain(&sub);
    let missed: u64 = items.iter().map(|i| match i { Item::Lost { first, last, by: LostBy::Lane } => last-first+1, Item::Skipped { lost, .. } => *lost, _ => 0 }).sum();
    assert!(h.source_lost == 1 && h.lanes[0].ended == Some(Reason::SourceEnded) && missed == h.lanes[0].lost && items.len() < 30 && h.starved == 0, "slow viewer source loss overflow: {} items, missed {missed}, health {h:?}", items.len());
}
