use std::{io, sync::Arc, time::{Duration, Instant}};
use unievent_backend::{Backend, Control, NoControl, Poll};
use unievent_contract::*;
use unievent_core::{BootId, ClockEpochId, ConfigEpochId, ConfigRef, EventCD, Geometry, StreamId, Unit};
use unievent_session::{Batched, Batcher, Builder, Config, Lane, Limits, Policy};
struct Source { seq: u64, raw: bool, event: [EventCD; 1], evidence: [Evidence; 1], bytes: [u8; 8] }
impl Source {
    fn new(raw: bool) -> Self { Self { seq: 0, raw, event: [EventCD { x: 1, y: 1, p: 0, t: 0 }], evidence: [Evidence { counter: 1, cause: cause::QUEUE_OVERFLOW, unit: Unit::Events, value: Some(0), saturated: false, wrapped: false }], bytes: 0x8000000000000000u64.to_le_bytes() } }
}
impl Backend<'static> for Source {
    fn contract(&self) -> BackendContract<'static> { BackendContract {
        identity: Identity { stream: StreamId(1), boot: BootId(1), sensor: "batch-evidence", serial: None, versions: &[] },
        acquisition: Acquisition { boundary: Boundary::SensorWords, format: "EVT21", preservation: Preservation::ByteExact, aux: &[] },
        observation: Observation { counters: &[Counter { id: 1, cause: cause::QUEUE_OVERFLOW, name: "drops", unit: Unit::Events, bits: 64, saturates: false }], blind_spots: &[] },
        clock: ClockContract { tick_hz: 1_000_000, epochs: &["test"], lateness: None, host_stamps: None }, configuration: &[],
        resources: Resources { max_rate: None, scratch: &[], bus: "test", memory: "owned", max_packet: 4096 },
        integrity: Integrity { raw: Coverage::Packet, decoded: Coverage::Packet },
    } }
    fn poll(&mut self, _: Instant) -> io::Result<Poll<'_>> {
        if self.seq == 4 { return Ok(Poll::Ended); }
        self.seq += 1;
        self.evidence[0].value = Some(self.seq.saturating_sub(1) * 7);
        let record = if self.seq == 1 { Record::Clock { wrap_bits: 34, reason: unievent_contract::ClockReason::Declared } } else if self.seq == 4 { Record::End { last_committed_seq: 3, tail: Tail::Complete } } else if self.raw { Record::RawPacket(&self.bytes) } else { Record::Decoded((&self.event[..]).into()) };
        Ok(Poll::Packet(Packet { stream: StreamId(1), boot: BootId(1), contract: self.contract().digest(), seq: self.seq, clock_epoch: ClockEpochId(1), tick_hz: 1_000_000, ticks: None, config: ConfigRef::Transition(ConfigEpochId(0)), coverage: Coverage::Packet, evidence: (&self.evidence[..]).into(), extensions: Extensions::NONE, record }))
    }
    fn control(&self) -> Arc<dyn Control> { Arc::new(NoControl) }
    fn stop(&mut self) {}
    fn restart(&mut self) -> io::Result<()> { self.seq = 0; Ok(()) }
}
#[test]
fn today_batch_keeps_each_packets_counter_readings() {
    for raw in [false, true] {
        let mut builder = Builder::new(Config::default()).unwrap();
        let now = Instant::now(); builder.clock(Arc::new(move || now));
        let sub = builder.subscribe("batch", Lane { credits: 8, control: 8, policy: Policy::Required { fail: false } }).unwrap();
        let session = builder.start(Source::new(raw));
        let mut batcher = Batcher::new(sub, Geometry::new(320, 320), Limits { parts: 2, ..Limits::default() }, session.copies()).decoding_raw();
        let batch = loop { match batcher.next(Duration::from_secs(2)).unwrap() { Batched::Events(batch) => break batch, Batched::Item(unievent_session::Item::Packet(d)) if matches!(d.packet().record, Record::Clock { .. }) => (), other => panic!("data was not batched: {other:?}") } };
        assert_eq!(batch.parts.len(), 2);
        let observed = format!("{batch:?}");
        assert!(observed.contains("value: Some(7)") && observed.contains("value: Some(14)"), "batched data discarded packet counter readings: {observed}");
        assert_eq!(batch.evidence.iter().map(|e| (e.seq, e.readings[0].value)).collect::<Vec<_>>(), vec![(2, Some(7)), (3, Some(14))], "readings lost packet association");
        assert!(session.finish(Duration::from_secs(2)).is_ok());
    }
}
