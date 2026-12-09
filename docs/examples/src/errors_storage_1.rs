#[path="support/checked.rs"]
mod checked;
use std::io;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use unievent_contract::{
    Acquisition, BackendContract, Boundary, ClockContract, Coverage, Entries, Extensions, Identity,
    Integrity, Observation, Packet, Preservation, Record, Resources, Tail,
};
use unievent_core::count::{Count, Unit};
use unievent_core::{BootId, ClockEpochId, ConfigEpochId, ConfigRef, StreamId};
use unievent_record::{
    recover, CloseReason, Level, Mode, Probe, Recorder, Settings, Storage, StorageDecl,
};

struct SyncFail {
    bytes: Vec<u8>,
    calls: Arc<AtomicUsize>,
    fail_at: usize,
}

impl Storage for SyncFail {
    fn write_all(&mut self, b: &[u8]) -> io::Result<()> {
        self.bytes.extend_from_slice(b);
        Ok(())
    }
    fn sync_data(&mut self) -> io::Result<()> {
        let call = self.calls.fetch_add(1, Ordering::SeqCst) + 1;
        if call == self.fail_at {
            Err(io::Error::from_raw_os_error(28))
        } else {
            Ok(())
        }
    }
}

struct InstantProbe;
impl Probe for InstantProbe {
    fn write_all(&mut self, _: &[u8]) -> io::Result<()> {
        Ok(())
    }
    fn sync_data(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn contract() -> BackendContract<'static> {
    BackendContract {
        identity: Identity {
            stream: StreamId(1),
            boot: BootId(1),
            sensor: "Synthetic",
            serial: None,
            versions: &[],
        },
        acquisition: Acquisition {
            boundary: Boundary::SensorWords,
            format: "EVT21",
            preservation: Preservation::ByteExact,
            aux: &[],
        },
        observation: Observation { counters: &[], blind_spots: &[] },
        clock: ClockContract { tick_hz: 0, epochs: &[], lateness: None, host_stamps: None },
        configuration: &[],
        resources: Resources {
            max_rate: None,
            scratch: &[],
            bus: "file",
            memory: "owned",
            max_packet: 70_000,
        },
        integrity: Integrity { raw: Coverage::Packet, decoded: Coverage::Packet },
    }
}

fn wire(contract: &BackendContract, seq: u64, record: Record) -> Result<Vec<u8>, String> {
    let packet = Packet {
        stream: contract.identity.stream,
        boot: contract.identity.boot,
        contract: contract.digest(),
        seq,
        clock_epoch: ClockEpochId(0),
        tick_hz: 0,
        ticks: None,
        config: ConfigRef::Transition(ConfigEpochId(0)),
        coverage: Coverage::Packet,
        evidence: Entries::from(&[][..]),
        extensions: Extensions::from(&[][..]),
        record,
    };
    let mut out = vec![0; packet.wire_len().map_err(|e| format!("{e:?}"))?];
    let n = packet.encode(&mut out).map_err(|e| format!("{e:?}"))?;
    out.truncate(n);
    Ok(out)
}

fn unsynced(fail_at: usize) -> Result<(), Box<dyn std::error::Error>> {
    let calls = Arc::new(AtomicUsize::new(0));
    let storage = SyncFail { bytes: Vec::new(), calls: calls.clone(), fail_at };
    let c = contract();
    let settings = Settings {
        level: Level::Close,
        storage: StorageDecl::default(),
        ..Settings::default()
    };
    let mut recorder = Recorder::open(checked::storage(storage), settings, &mut checked::probe(InstantProbe), [42; 16], 1_000_000_000, 0)?;
    recorder.source(&c, 0)?;
    recorder.packet(&wire(&c, 1, Record::RawPacket(b"short"))?, 1_000)?;
    let tail = Tail::Uncertain(Count::at_least(Unit::Events, 0));
    recorder.packet(&wire(&c, 2, Record::End { last_committed_seq: 1, tail })?, 2_000)?;
    let (storage, state) = recorder.close(CloseReason::Stop, 3_000)?;
    let storage = storage.into_inner();
    println!("  close state: {state:?}, syncs called: {}", calls.load(Ordering::SeqCst));
    let r = recover(&storage.bytes, Mode::PointInTime, &[], &[])?;
    println!("  recovery: closed {}, durability {:?}", r.closed, r.durability);
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let _runtime=checked::runtime();
    // 1. Codec budget exhaustion.
    println!("1. codec budget exhaustion");
    let body = [0u8; 80];
    match unievent_codec::decode_within(&body, 100, false, 0) {
        Err(unievent_codec::Error::Budget) => {
            println!("  decode_within(payload_len=100, limit=0): Budget")
        }
        Err(e) => println!("  unexpected error: {e:?}"),
        Ok(_) => println!("  unexpected success"),
    }

    // 2. Unsynced close: the pre-close proof sync fails.
    println!("2. unsynced close: pre-close sync fails");
    unsynced(1)?;

    // 3. Unsynced close: the final sync fails.
    println!("3. unsynced close: final sync fails");
    unsynced(2)?;

    Ok(())
}
