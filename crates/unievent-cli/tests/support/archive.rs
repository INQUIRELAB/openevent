use std::io;
use unievent_contract::*;
use unievent_core::{BootId, StreamId, ClockEpochId, ConfigEpochId, ConfigRef, Unit};
use unievent_record::{Recorder, Settings, SourceRates, Probe, CloseReason};
struct Fast;
impl Probe for Fast {
    fn elapsed(&self, start: std::time::Instant) -> std::time::Duration { fixture_elapsed(start) }
    fn write_all(&mut self, _: &[u8]) -> io::Result<()> { Ok(()) }
    fn sync_data(&mut self) -> io::Result<()> { Ok(()) }
}
pub fn fixture_elapsed(_: std::time::Instant) -> std::time::Duration { std::time::Duration::from_nanos(1) }
pub fn fixture(path: &std::path::Path) {
    fixture_with_probe(path, &mut Fast).unwrap();
}
pub fn fixture_with_probe(path: &std::path::Path, probe: &mut dyn Probe) -> Result<(), unievent_record::OpenError> {
    let decl = BackendContract {
        identity: Identity { stream: StreamId(1), boot: BootId(1), sensor: "GenX320", serial: Some("fixture-serial"), versions: &[] },
        acquisition: Acquisition { boundary: Boundary::SensorWords, format: "EVT3", preservation: Preservation::ByteExact, aux: &[] },
        observation: Observation { counters: &[], blind_spots: &[] },
        clock: ClockContract { tick_hz: 0, epochs: &[], lateness: None, host_stamps: None },
        configuration: &[],
        resources: Resources { max_rate: Some((100, Unit::Packets)), scratch: &[], bus: "test", memory: "owned", max_packet: 4096 },
        integrity: Integrity { raw: Coverage::Packet, decoded: Coverage::Packet },
    };
    let mut settings = Settings::for_source_rates(&decl, SourceRates { frame_ceiling: 100, byte_ceiling: 409600 }).unwrap();
    settings.storage.probe_bytes = 4096;
    let mut writer = Recorder::open(Vec::new(), settings, probe, [1;16], 0, 0)?;
    writer.source(&decl, 0).unwrap();
    let payload = [0, 0x80, 0, 0, 0, 0x28];
    for (seq, record) in [(1, Record::RawPacket(&payload)), (2, Record::End { last_committed_seq: 1, tail: StreamTail::Complete })] {
        let packet = Packet {
            stream: StreamId(1), boot: BootId(1), contract: decl.digest(), seq,
            clock_epoch: ClockEpochId(0), tick_hz: 0, ticks: None,
            config: ConfigRef::Transition(ConfigEpochId(0)), coverage: Coverage::Packet,
            evidence: Entries::from(&[][..]), extensions: Extensions::from(&[][..]), record,
        };
        let mut wire = vec![0;4096];
        let n = packet.encode(&mut wire).unwrap();
        writer.packet(&wire[..n], seq * 1000).unwrap();
    }
    let (bytes, _) = writer.close(CloseReason::SourceEnd, 3000).unwrap();
    std::fs::write(path, bytes).unwrap();
    Ok(())
}
