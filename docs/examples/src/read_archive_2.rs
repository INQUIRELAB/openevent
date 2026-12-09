#[path="support/checked.rs"]
mod checked;
use std::fs::File;
use std::path::Path;
use std::time::Duration;
use unievent_contract::{
    Acquisition, BackendContract, Boundary, ClockContract, Coverage, Entries, Extensions, Identity,
    Integrity, Observation, Packet, Preservation, Record, Resources, Tail,
};
use unievent_core::count::{Count, Unit};
use unievent_core::{BootId, ClockEpochId, ConfigEpochId, ConfigRef, StreamId};
use unievent_record::{
    recover, recover_within, CloseReason, DecodeBudget, FileProbe, Level, Mode, ReadError, Recorder,
    Settings, StorageDecl,
};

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

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let _runtime=checked::runtime();
    let archive_path = std::env::args().nth(1).unwrap_or_else(|| {
        eprintln!("usage: read_archive_2 <archive.mcap>");
        std::process::exit(1);
    });

    let c = contract();
    let settings = Settings {
        chunk_raw_bytes: 4096,
        level: Level::Interval(Duration::from_millis(50)),
        storage: StorageDecl { probe_bytes: 4 << 20, frame_ceiling: 200, byte_ceiling: 10 * 1024 * 1024, ..StorageDecl::default() },
        ..Settings::default()
    };
    let mut probe = checked::probe(FileProbe::beside(Path::new(&archive_path))?);
    let mut recorder =
        Recorder::open(checked::storage(File::create(&archive_path)?), settings, &mut probe, [42; 16], 1_000_000_000, 0)?;
    recorder.source(&c, 0)?;

    let mut now_ns = 0u64;
    for i in 0..20u64 {
        let payload = vec![(i & 0xFF) as u8; 1024];
        let bytes = wire(&c, i + 1, Record::RawPacket(&payload))?;
        now_ns += 1_000;
        recorder.packet(&bytes, now_ns)?;
    }
    let tail = Tail::Uncertain(Count::at_least(Unit::Events, 0));
    let end = wire(&c, 21, Record::End { last_committed_seq: 20, tail })?;
    now_ns += 1_000;
    recorder.packet(&end, now_ns)?;
    let (_file, state) = recorder.close(CloseReason::SourceEnd, now_ns + 1_000)?;

    let bytes = std::fs::read(&archive_path)?;
    let full = recover(&bytes, Mode::Strict, &[], &[])?;
    println!("archive: {} bytes, {} records, close state {state:?}", bytes.len(), full.records.len());

    // 1. Strict mode on a truncated archive.
    println!("\n1. strict mode on a cut archive");
    let cut_at = bytes.len() * 2 / 3;
    match recover(&bytes[..cut_at], Mode::Strict, &[], &[]) {
        Err(ReadError::Strict { offset, what }) => {
            println!("  ReadError::Strict {{ offset: {offset}, what: \"{what}\" }}")
        }
        Err(e) => println!("  error: {e:?}"),
        Ok(r) => println!("  no error: {} records", r.records.len()),
    }
    let prefix = recover(&bytes[..cut_at], Mode::PointInTime, &[], &[])?;
    println!("  PointInTime: {} records, stop {:?}", prefix.records.len(), prefix.stop);

    // 2. Salvage mode with a flipped byte inside the data area.
    println!("\n2. salvage mode with a flipped byte");
    let mut damaged = bytes.clone();
    let flip = bytes.len() / 4;
    damaged[flip] ^= 0xFF;
    match recover(&damaged, Mode::Salvage, &[], &[]) {
        Ok(r) => {
            println!("  {} records, stop {:?}", r.records.len(), r.stop);
            println!("  ordered through {}, closed {}", r.k, r.closed);
            println!("  holes: {}", r.holes.len());
            for (start, end) in &r.holes {
                println!("    {start}..{end}");
            }
            for boot in &r.boots {
                println!("  boot {}/{}: uncertain {:?}", boot.stream, boot.boot, boot.uncertain);
            }
        }
        Err(e) => println!("  error: {e:?}"),
    }

    // 3. Budget exhaustion on a valid archive.
    println!("\n3. budget exhaustion");
    match recover_within(&bytes, Mode::PointInTime, &[], &[], DecodeBudget::bounded(0)) {
        Err(ReadError::Budget { offset, need }) => {
            println!("  ReadError::Budget {{ offset: {offset}, need: {need} }}")
        }
        Err(e) => println!("  error: {e:?}"),
        Ok(r) => println!("  no error: {} records", r.records.len()),
    }

    let _ = std::fs::remove_file(&archive_path);
    Ok(())
}
