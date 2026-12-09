#[path="support/checked.rs"]
mod checked;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};
use unievent_contract::{
    Acquisition, BackendContract, Boundary, ClockContract, Coverage, Entries, Extension, Extensions, Identity,
    Integrity, Observation, Packet, Preservation, Record, Resources, Tail,
};
use unievent_core::count::{Count, Unit};
use unievent_core::{BootId, ClockEpochId, ConfigEpochId, ConfigRef, StreamId};
use unievent_raw::RawHeader;
use unievent_record::{recover, Body, CloseReason, FileProbe, Mode, Recorder, Settings, StorageDecl};

/// Payload bytes in one archive packet. It is a multiple of every EVT word size (2, 4 and 8 bytes).
const PACKET_BYTES: usize = 65_536;

/// The bytes of one packet of `contract` as they travel on the wire.
fn wire(contract: &BackendContract, seq: u64, record: Record, extensions: &[Extension]) -> Result<Vec<u8>, String> {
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
        extensions: Extensions::from(extensions),
        record,
    };
    let mut out = vec![0; packet.wire_len().map_err(|e| format!("packet: {e:?}"))?];
    let n = packet.encode(&mut out).map_err(|e| format!("packet: {e:?}"))?;
    out.truncate(n);
    Ok(out)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let _runtime=checked::runtime();
    let mut args = std::env::args().skip(1);
    let (Some(raw_path), Some(archive_path)) = (args.next(), args.next()) else {
        eprintln!("usage: read_archive <recording.raw> <archive.mcap>");
        std::process::exit(1);
    };

    // Read the RAW file: the text header first, then the event words.
    let mut input = BufReader::new(File::open(&raw_path)?);
    let header = RawHeader::read(&mut input)?;
    let spec = header.format_spec()?;
    let mut payload = Vec::new();
    input.read_to_end(&mut payload)?;
    println!("raw file:  {}, {} payload bytes", spec.format.header_name(), payload.len());

    // The declaration of the source. The archive stores it, and every packet carries its digest.
    let contract = BackendContract {
        identity: Identity {
            stream: StreamId(1),
            boot: BootId(1),
            sensor: header.get("sensor_name").unwrap_or("unknown"),
            serial: None,
            versions: &[],
        },
        acquisition: Acquisition {
            boundary: Boundary::SensorWords,
            format: spec.format.header_name(),
            preservation: Preservation::ByteExact,
            aux: &[],
        },
        observation: Observation { counters: &[], blind_spots: &[] },
        clock: ClockContract { tick_hz: 0, epochs: &[], lateness: None, host_stamps: None },
        configuration: &[],
        resources: Resources { max_rate: None, scratch: &[], bus: "file", memory: "owned", max_packet: (PACKET_BYTES + 4096) as u32 },
        integrity: Integrity { raw: Coverage::Packet, decoded: Coverage::Packet },
    };

    // Write the archive. The recorder first measures the write speed of the storage. The probe writes 4 MiB to an
    // anonymous temporary file beside the archive and deletes it when the probe is dropped.
    let wall_ns = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos() as u64;
    let mut recording_id = [0u8; 16];
    recording_id[..8].copy_from_slice(&wall_ns.to_le_bytes());
    recording_id[8..].copy_from_slice(&u64::from(std::process::id()).to_le_bytes());
    let settings = Settings { storage: StorageDecl { probe_bytes: 4 << 20, frame_ceiling: 200, byte_ceiling: 10 * 1024 * 1024, ..StorageDecl::default() }, ..Settings::default() };
    let mut probe = checked::probe(FileProbe::beside(Path::new(&archive_path))?);
    let mut recorder = Recorder::open(checked::storage(File::create(&archive_path)?), settings, &mut probe, recording_id, wall_ns, 0)?;
    recorder.source(&contract, 0)?;

    // A file has no arrival times, so packet n is stamped n microseconds after the recorder opened.
    let mut now_ns = 0u64;
    let mut packets = 0u64;
    for (i, piece) in payload.chunks(PACKET_BYTES).enumerate() {
        let offset = ((i * PACKET_BYTES) as u64).to_le_bytes();
        let extensions = [Extension { kind: Extension::SOURCE_OFFSET, critical: false, body: &offset }];
        let bytes = wire(&contract, i as u64 + 1, Record::RawPacket(piece), &extensions)?;
        now_ns += 1_000;
        recorder.packet(&bytes, now_ns)?;
        packets += 1;
    }
    // A RAW file cannot show that the source stopped in order, so the end record leaves the tail uncertain.
    let tail = Tail::Uncertain(Count::at_least(Unit::Events, 0));
    let end = wire(&contract, packets + 1, Record::End { last_committed_seq: packets, tail }, &[])?;
    now_ns += 1_000;
    recorder.packet(&end, now_ns)?;
    let (_file, state) = recorder.close(CloseReason::SourceEnd, now_ns + 1_000)?;
    println!("written:   {packets} raw packets and an end record, close state {state:?}");

    // Read it back and join the payloads of the raw packets.
    let file = std::fs::read(&archive_path)?;
    let recovery = recover(&file, Mode::PointInTime, &[], &[])?;
    println!("records:   {}", recovery.records.len());
    let mut recovered = Vec::new();
    for rec in &recovery.records {
        let what = match &rec.body {
            Body::Packet { .. } => "packet",
            Body::Refused { .. } => "refused frame",
            Body::Json { t, .. } => t.as_str(),
            Body::Meta { name, .. } => name.as_str(),
        };
        println!("  {}. {}", rec.ord, what);
        if let Body::Packet { bytes, .. } = &rec.body {
            if let Ok(Packet { record: Record::RawPacket(words), .. }) = Packet::decode(bytes) {
                recovered.extend_from_slice(words);
            }
        }
    }
    println!("ordered:   through record {}, closed {}", recovery.k, recovery.closed);
    println!("stop:      {:?}", recovery.stop);
    for boot in &recovery.boots {
        println!("boot:      {}/{} source tail {:?}", boot.stream, boot.boot, boot.uncertain);
    }
    println!("holes:     {}, over budget: {}", recovery.holes.len(), recovery.over_budget.len());
    if recovered != payload {
        return Err("the recovered packets differ from the RAW payload".into());
    }
    println!("payload:   {} bytes recovered, identical to the RAW payload", recovered.len());
    Ok(())
}
