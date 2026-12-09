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
/// A declaration-valid stream of cumulative watermarks, followed by data and End.
struct ProgressOnly { inner: Synthetic, frame: Vec<u8>, seq: u64, watermarks: u64, stage: u8 }
impl Backend<'static> for ProgressOnly {
    fn contract(&self) -> BackendContract<'static> { self.inner.contract() }
    fn control(&self) -> Arc<dyn Control> { self.inner.control() }
    fn stop(&mut self) { self.inner.stop() }
    fn restart(&mut self) -> io::Result<()> { self.inner.restart() }
    fn poll(&mut self, deadline: Instant) -> io::Result<Poll<'_>> {
        if self.stage == 2 { return Ok(Poll::Ended); }
        loop {
            let p = match self.inner.poll(deadline)? { Poll::Packet(p) => p, Poll::Pending => return Ok(Poll::Pending), Poll::Ended => return Ok(Poll::Ended) };
            let keep = matches!(p.record, Record::Clock { .. } | Record::Config(_)) || self.watermarks == 0 && matches!(p.record, Record::Decoded(_) | Record::End { .. });
            let record = if self.watermarks > 0 && matches!(p.record, Record::Progress(Progress::Watermark { .. })) {
                self.watermarks -= 1;
                Some(p.record)
            } else if keep { Some(p.record) } else { None };
            let Some(record) = record else { continue };
            self.seq += 1;
            let record = match record { Record::End { tail, .. } => { self.stage = 2; Record::End { last_committed_seq: self.seq - 1, tail } }, r => r };
            framed(&mut self.frame, &Packet { seq: self.seq, record, ..p })?;
            return Packet::decode(&self.frame).map(Poll::Packet).map_err(|e| io::Error::other(format!("{e:?}")));
        }
    }
}
#[test]
fn today_session_superseded_progress_is_not_loss() {
    let src = ProgressOnly { inner: Synthetic::new(Options { windows: 12, progress_every: 1, reset_at: None, ..Options::default() }).unwrap(), frame: Vec::new(), seq: 0, watermarks: 10, stage: 0 };
    let mut b = Builder::new(Config::default()).unwrap(); ManualClock::default().install(&mut b);
    let sub = b.subscribe("viewer", lane(100, 20, Policy::DropNewest)).unwrap();
    let s = b.start(src);
    let h = finish(s);
    let items = drain(&sub);
    let data_after = items.iter().any(|i| matches!(i, Item::Packet(d) if !d.control));
    let newest = items.iter().filter(|i| matches!(i, Item::Packet(d) if d.with(|p| matches!(p.record, Record::Progress(Progress::Watermark { .. }))))).count();
    assert!(data_after && newest == 1 && h.lanes[0].lost == 0 && items.iter().any(|i| matches!(i, Item::Skipped { lost: 0, .. })) && !items.iter().any(|i| matches!(i, Item::Lost { by: LostBy::Lane, .. })), "supersession: newest {newest}, data after {data_after}, health {h:?}");

    // Covered progress alternates with real data losses. Its positions must merge without inflating either
    // the actual loss counter or the amount of queued metadata during a long unattended viewer stall.
    let mut b = Builder::new(Config { slots: 32, ..Config::default() }).unwrap(); ManualClock::default().install(&mut b);
    let sub = b.subscribe("stalled mixed viewer", lane(2, 6, Policy::DropOldest)).unwrap();
    let h = finish(b.start(Synthetic::new(Options { windows: 20_000, progress_every: 1, reset_at: None, ..Options::default() }).unwrap()));
    let items = drain(&sub);
    let lost: u64 = items.iter().map(|i| match i {
        Item::Lost { first, last, by: LostBy::Lane } => last - first + 1,
        Item::Skipped { lost, .. } => *lost,
        _ => 0,
    }).sum();
    let covered: u64 = items.iter().map(|i| match i { Item::Skipped { first, last, lost } => last - first + 1 - lost, _ => 0 }).sum();
    assert!(items.len() <= 20 && lost == h.lanes[0].lost && lost > 100 && covered > 100 && h.starved == 0 && h.source_lost == 0 && h.lanes[0].ended == Some(Reason::SourceEnded), "mixed progress loss accounting: {} items, lost {lost}, covered {covered}; {h:?}", items.len());
}
