//! Frames and readers shared by the session and backend tests.
#![allow(dead_code)]

use std::sync::Arc;
use std::time::{Duration, Instant};
use unievent_backend::{Backend, Poll};
use unievent_backend_genx320::fake::Recorded;
use unievent_capture::FrameMeta;
use unievent_conformance::words::{le, MARKER};
use unievent_contract::Record;

/// GenX320 frames from `words`, each closed by its end-of-frame marker, one period (4 ms) apart, sequence from 0.
pub fn genx_frames(frames: &[Vec<u64>]) -> Arc<[Recorded]> {
    frames
        .iter()
        .enumerate()
        .map(|(i, w)| {
            let data = le(&[&w[..], &[MARKER]].concat());
            let meta = FrameMeta { sequence: i as u32, timestamp_us: 1_000_000 + 4000 * i as i64, error: false, bytesused: data.len() as u32 };
            (data, meta)
        })
        .collect()
}

/// One packet as polled: its seq, clock epoch, kind, tick span, and for a RawPacket its payload's address and length.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Polled {
    pub seq: u64,
    pub epoch: u64,
    pub kind: &'static str,
    pub ticks: Option<(u64, u64)>,
    pub raw: Option<(usize, usize)>,
}

/// Every packet `b` publishes until End or failure. The test runner supplies the hang guard.
pub fn poll_all<'d>(b: &mut impl Backend<'d>) -> (Vec<Polled>, Option<std::io::Error>) {
    let mut out = Vec::new();
    loop {
        match b.poll(Instant::now() + Duration::from_millis(50)) {
            Ok(Poll::Packet(p)) => {
                let kind = match p.record {
                    Record::RawPacket(_) => "raw",
                    Record::Clock { .. } => "clock",
                    Record::End { .. } => "end",
                    Record::Config(_) => "config",
                    _ => "other",
                };
                let raw = if let Record::RawPacket(d) = p.record { Some((d.as_ptr() as usize, d.len())) } else { None };
                out.push(Polled { seq: p.seq, epoch: p.clock_epoch.0, kind, ticks: p.ticks, raw });
            }
            Ok(Poll::Ended) => return (out, None),
            Ok(Poll::Pending) => std::thread::yield_now(),
            Err(e) => return (out, Some(e)),
        }
    }
}

/// A synthetic source that fails its first boot after `fail_after` packets, refuses its first `refuse` restarts, and
/// waits `pace` before each packet (a source with a rate, so a test can act while it runs).
pub struct Flaky {
    pub inner: unievent_backend_synthetic::Synthetic,
    pub fail_after: Option<u64>,
    pub refuse: u32,
    pub pace: Duration,
    pub polled: u64,
    /// After this many packets in the first boot, nothing more: each poll waits for its deadline.
    pub quiet_after: Option<u64>,
}

impl Flaky {
    pub fn new(o: unievent_backend_synthetic::Options, fail_after: Option<u64>, refuse: u32, pace: Duration) -> Self {
        Flaky { inner: unievent_backend_synthetic::Synthetic::new(o).expect("valid options"), fail_after, refuse, pace, polled: 0, quiet_after: None }
    }
}

impl Backend<'static> for Flaky {
    fn contract(&self) -> unievent_contract::BackendContract<'static> {
        self.inner.contract()
    }
    fn poll(&mut self, deadline: Instant) -> std::io::Result<Poll<'_>> {
        if self.fail_after.is_some_and(|n| self.polled >= n) {
            return Err(std::io::Error::new(std::io::ErrorKind::BrokenPipe, "planted: the source failed"));
        }
        if self.quiet_after.is_some_and(|n| self.polled >= n) {
            std::thread::sleep(deadline.saturating_duration_since(Instant::now()));
            return Ok(Poll::Pending);
        }
        std::thread::sleep(self.pace);
        let p = self.inner.poll(deadline);
        if matches!(p, Ok(Poll::Packet(_))) {
            self.polled += 1;
        }
        p
    }
    fn control(&self) -> Arc<dyn unievent_backend::Control> {
        self.inner.control()
    }
    fn stop(&mut self) {
        self.inner.stop()
    }
    fn restart(&mut self) -> std::io::Result<()> {
        if self.refuse > 0 {
            self.refuse -= 1;
            return Err(std::io::Error::other("planted: the restart failed"));
        }
        (self.fail_after, self.quiet_after) = (None, None);
        self.inner.restart()
    }
}
