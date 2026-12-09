use super::*;
use unievent_contract::{Acquisition, Boundary, ClockContract, ClockReason, Coverage, Extensions, Identity, Integrity, Observation, Preservation, Resources};
use unievent_core::{ClockEpochId, ConfigEpochId, ConfigRef, StreamId};

fn contract() -> BackendContract<'static> {
    BackendContract {
        identity: Identity { stream: StreamId(1), boot: BootId(1), sensor: "queued frames", serial: None, versions: &[] },
        acquisition: Acquisition { boundary: Boundary::SensorWords, format: "EVT21", preservation: Preservation::ByteExact, aux: &[] },
        observation: Observation { counters: &[], blind_spots: &[] },
        clock: ClockContract { tick_hz: 1_000_000, epochs: &["boot"], lateness: None, host_stamps: None },
        configuration: &[],
        resources: Resources { max_rate: None, scratch: &[], bus: "fixture", memory: "queued frames", max_packet: 256 },
        integrity: Integrity { raw: Coverage::Packet, decoded: Coverage::Packet },
    }
}

struct Queued {
    seq: u64,
    raw: usize,
    stopped: bool,
    ended: bool,
    ended_polls: usize,
}

impl Backend<'static> for Queued {
    fn contract(&self) -> BackendContract<'static> { contract() }
    fn control(&self) -> Arc<dyn crate::Control> { Arc::new(crate::NoControl) }
    fn stop(&mut self) { self.stopped = true; }
    fn restart(&mut self) -> io::Result<()> { unreachable!("single recorded stop") }
    fn poll(&mut self, _: Instant) -> io::Result<Poll<'_>> {
        if self.ended { self.ended_polls += 1; return Ok(Poll::Ended); }
        self.seq += 1;
        let record = if self.seq == 1 {
            Record::Clock { wrap_bits: 34, reason: ClockReason::Declared }
        } else if self.raw > 0 {
            assert!(self.stopped, "queued records are published only after the actual stop call");
            self.raw -= 1;
            Record::RawPacket(b"12345678")
        } else {
            self.ended = true;
            Record::End { last_committed_seq: self.seq - 1, tail: Tail::Complete }
        };
        Ok(Poll::Packet(Packet {
            stream: StreamId(1), boot: BootId(1), contract: contract().digest(), seq: self.seq,
            clock_epoch: ClockEpochId(1), tick_hz: 1_000_000,
            ticks: matches!(record, Record::RawPacket(_)).then_some((1, 1)),
            config: ConfigRef::Transition(ConfigEpochId(0)), coverage: Coverage::Packet,
            evidence: (&[][..]).into(), extensions: Extensions::NONE, record,
        }))
    }
}

#[test]
fn settle_budget_counts_packets_before_end() {
    let now = Instant::now();
    clock::with(clock::injected(Arc::new(move || now)), || {
    for allowance in [32, 0] {
        let mut source = Queued { seq: 0, raw: allowance, stopped: false, ended: false, ended_polls: 0 };
        let plan = Plan { stop_after: 1, settle: allowance, ..Plan::default() };
        let run = record(&mut source, &Meter::default(), 0, &[], Some(1), &plan, &Watch::default(), "queued stop");
        assert!(run.is_ok(), "{allowance} queued packets then End must fit the documented pre-End budget: {:?}", run.as_ref().err());
        let run = run.unwrap();
        assert_eq!(run.frames.len(), allowance + 2, "opening Clock, allowed queued data, End");
        finished(&mut source, &run, &plan, &Watch::default(), "queued stop").unwrap();
        assert!(source.ended_polls >= 3, "the three post-End checks remain active");
    }
    });
}

#[test]
fn settle_budget_rejects_one_extra_data_packet() {
    let now = Instant::now();
    clock::with(clock::injected(Arc::new(move || now)), || {
    let mut source = Queued { seq: 0, raw: 33, stopped: false, ended: false, ended_polls: 0 };
    let plan = Plan { stop_after: 1, settle: 32, ..Plan::default() };
    let run = record(&mut source, &Meter::default(), 0, &[], Some(1), &plan, &Watch::default(), "queued stop");
    assert_eq!(run.err().as_deref(), Some("queued stop: no End within 32 packets of the stop"));
    });
}
