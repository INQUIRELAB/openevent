use super::*;
use unievent_backend::{NoControl, Poll};
use unievent_contract::{Acquisition, BackendContract, Boundary, ClockContract, Coverage, Identity, Integrity, Observation, Preservation, Resources};

struct Idle(Arc<AtomicU64>);

impl Backend<'static> for Idle {
    fn contract(&self) -> BackendContract<'static> {
        BackendContract {
            identity: Identity { stream: unievent_core::StreamId(1), boot: unievent_core::BootId(1), sensor: "adoption fixture", serial: None, versions: &[] },
            acquisition: Acquisition { boundary: Boundary::SensorWords, format: "EVT21", preservation: Preservation::ByteExact, aux: &[] },
            observation: Observation { counters: &[], blind_spots: &[] },
            clock: ClockContract { tick_hz: 0, epochs: &[], lateness: None, host_stamps: None },
            configuration: &[],
            resources: Resources { max_rate: None, scratch: &[], bus: "test", memory: "owned", max_packet: 1 << 12 },
            integrity: Integrity { raw: Coverage::Packet, decoded: Coverage::Packet },
        }
    }
    fn poll(&mut self, deadline: Instant) -> std::io::Result<Poll<'_>> {
        self.0.fetch_add(1, SeqCst);
        thread::sleep(deadline.saturating_duration_since(Instant::now()).min(Duration::from_millis(1)));
        Ok(Poll::Pending)
    }
    fn control(&self) -> Arc<dyn unievent_backend::Control> { Arc::new(NoControl) }
    fn stop(&mut self) {}
    fn restart(&mut self) -> std::io::Result<()> { Ok(()) }
}

fn polls_while(polls: &AtomicU64, d: Duration) -> u64 {
    let before = polls.load(SeqCst);
    thread::sleep(d);
    polls.load(SeqCst) - before
}

fn until(mut f: impl FnMut() -> bool) -> bool {
    let end = Instant::now() + Duration::from_secs(5);
    while Instant::now() < end {
        if f() {
            return true;
        }
        thread::sleep(Duration::from_millis(1));
    }
    false
}

#[test]
fn today_capture_keeps_polling_while_another_thread_holds_a_running_lane_entry() {
    let polls = Arc::new(AtomicU64::new(0));
    let mut b = Builder::new(Config::default()).unwrap();
    b.spare(6).unwrap();
    let s = b.start(Idle(Arc::clone(&polls)));
    assert!(until(|| polls.load(SeqCst) > 0));
    let lane = Lane { credits: 1, control: 2, policy: Policy::DropOldest };
    let table = &s.shared.extra.table;
    let held = table[1].lock().unwrap();
    let first = s.subscribe("first", lane).unwrap();
    let adopting = polls_while(&polls, Duration::from_millis(300));
    drop(held);
    assert!(until(|| table[0].lock().unwrap().as_ref().is_some_and(|e| e.adopted)), "the lane is adopted once the entry is free");
    let held = table[0].lock().unwrap();
    drop(first);
    let removing = polls_while(&polls, Duration::from_millis(300));
    drop(held);
    let removed = until(|| table[0].lock().unwrap().is_none());
    s.stop();
    let _ = s.finish(Duration::from_secs(5));
    assert!(adopting >= 10 && removing >= 10 && removed, "CAPTURE_MUST_NOT_WAIT_FOR_A_RUNNING_LANE_ENTRY: {adopting} polls while adopting, {removing} while removing, removed {removed}");
}
