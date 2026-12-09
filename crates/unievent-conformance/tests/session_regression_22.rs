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
struct LocalSeq(Arc<Mutex<Vec<(u64, u64)>>>, Arc<Mutex<Vec<unievent_core::BootId>>>);
impl Recorder for LocalSeq {
    fn source(&mut self, declaration: &BackendContract<'_>) -> io::Result<()> {
        self.1.lock().unwrap().push(declaration.identity.boot); Ok(())
    }
    fn packet(&mut self, seq: u64, wire: &[u8], _: Instant) -> io::Result<()> {
        let packet = Packet::decode(wire).unwrap();
        if self.1.lock().unwrap().last() != Some(&packet.boot) { return Err(io::Error::other("packet before its source")); }
        self.0.lock().unwrap().push((seq, packet.seq)); Ok(())
    }
    fn lost(&mut self, _: u64, _: u64, _: LostBy) -> io::Result<()> { Ok(()) }
    fn uncertain(&mut self, _: u64) -> io::Result<()> { Ok(()) }
    fn close(&mut self, _: &Reason) -> io::Result<()> { Ok(()) }
}
#[test]
fn today_session_recorder_restart_uses_packet_local_seq() {
    let mut b = Builder::new(Config::default()).unwrap(); ManualClock::default().install(&mut b); sup(&mut b);
    let seqs = Arc::new(Mutex::new(Vec::new()));
    let sources = Arc::new(Mutex::new(Vec::new()));
    b.record("disk", lane(300, 100, Policy::Required { fail: true }), Box::new(LocalSeq(seqs.clone(), sources.clone()))).unwrap();
    let h = finish(b.start(session_backend_util::Flaky::new(Options { windows: 3, ..Options::default() }, Some(5), 0, Duration::ZERO)));
    let seqs = seqs.lock().unwrap();
    assert!(h.restarts == 1 && sources.lock().unwrap().len() == 2 && seqs.iter().all(|(arg, wire)| arg == wire) && seqs.windows(2).any(|s| s[1].1 < s[0].1), "recorder local seq: {seqs:?}, health {h:?}");
}
