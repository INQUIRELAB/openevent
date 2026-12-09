//! unievent-session with unievent-backend-synthetic and unievent-record: a seeded source runs in a session with a
//! display lane and a required recorder lane; the archive is then recovered and compared with the session's health.
//!
//! usage: rust_api_12 <archive.mcap>   (the archive is written there and removed at the end)

#[path="support/checked.rs"]
mod checked;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use unievent_backend::Backend;
use unievent_backend_synthetic::{Options, Synthetic};
use unievent_contract::Record;
use unievent_record::{recover, Body, Mode, Recorder, SessionRecorder, Settings, StorageDecl};
use unievent_session::{Builder, Config, Item, Lane, Policy};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let _runtime=checked::runtime();
    let path = std::env::args().nth(1).ok_or("usage: rust_api_12 <archive.mcap>")?;
    let options = Options { windows: 8, rate: 50, ..Options::default() };
    let expected_events = options.windows * u64::from(options.rate);
    let source = Synthetic::new(options)?;
    let contract = source.contract();

    // The archive declares the rates this source can reach. `open_file` measures the disk with a 1 MiB probe beside
    // the archive and creates the file only when the disk can take those rates. Then the source is declared.
    let wall_ns = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos() as u64;
    let storage = StorageDecl { probe_bytes: 1 << 20, frame_ceiling: 1_000, byte_ceiling: 8 << 20, ..StorageDecl::default() };
    #[cfg(not(feature="test-seams"))]
    let mut writer = Recorder::open_file(&path, Settings { storage, ..Settings::default() }, [7; 16], wall_ns, 0)?;
    #[cfg(feature="test-seams")]
    let mut writer = Recorder::open(checked::storage(std::fs::File::create(&path)?), Settings { storage, ..Settings::default() }, &mut checked::probe(unievent_record::FileProbe::beside(std::path::Path::new(&path))?), [7;16], wall_ns, 0)?;
    writer.source(&contract, 0)?;

    let mut builder = Builder::new(Config::default()).map_err(|e| format!("{e:?}"))?;

    checked::freeze(&mut builder);
    let view = builder.subscribe("view", Lane { credits: 64, control: 8, policy: Policy::DropOldest }).map_err(|e| format!("{e:?}"))?;
    let lane = Lane { credits: 256, control: 8, policy: Policy::Required { fail: true } };
    builder.record("archive", lane, Box::new(SessionRecorder::new(writer)?)).map_err(|e| format!("{e:?}"))?;
    #[cfg(feature="test-seams")]
    let (source, next) = checked::acknowledged(source);
    let session = builder.start(source);

    let (mut positions, mut events, mut next_seq) = (0u64, 0u64, 1u64);
    let ended = loop {
        match view.recv(Duration::from_secs(2)) {
            Ok(Item::Packet(d)) => {
                assert_eq!(d.seq, next_seq, "view: noncontiguous packet sequence");
                positions += 1;
                next_seq += 1;
                if let Record::Decoded(e) = d.packet().record {
                    events += e.len() as u64;
                }
                drop(d);
                #[cfg(feature="test-seams")]
                next.send(())?;
            }
            Ok(Item::Skipped { first, last, lost }) => {
                // Newer progress can cover queued progress without losing data.
                assert_eq!(first, next_seq, "view: noncontiguous skipped sequence");
                assert!(last >= first, "view: reversed skipped range");
                assert_eq!(lost, 0, "view: skipped range contains loss");
                positions += last - first + 1;
                next_seq = last + 1;
            }
            Ok(Item::Lost { first, last, by }) => return Err(format!("view: seqs {first}..={last} lost by {by:?}").into()),
            Ok(Item::Uncertain { after }) => return Err(format!("view: uncertain after seq {after}").into()),
            Ok(Item::Ended(reason)) => break reason,
            Err(e) => return Err(format!("view: {e:?}").into()),
        }
    };

    let health = session.finish(Duration::from_secs(5)).map_err(|e| format!("still running: {e:?}"))?;
    assert_eq!(positions, health.admitted, "view: admitted positions missing");
    assert_eq!(next_seq - 1, health.last_seq, "view: final sequence missing");
    assert_eq!(events, expected_events, "view: decoded events missing");
    println!("view: {positions} sequence positions, {events} decoded events, 0 lost, then Ended({ended:?})");
    println!("admitted {}, refused {}, source lost {}, last seq {}", health.admitted, health.refused, health.source_lost, health.last_seq);
    println!("source tail {:?}, stored tail {:?}", health.tail, health.stored);
    for l in &health.lanes {
        println!("lane {}: delivered {}, lost {}, tail {:?}", l.name, l.delivered, l.lost, l.tail);
    }
    for b in &health.branches {
        println!("branch {}: written {}, unwritten {}, failed {:?}", b.name, b.written, b.unwritten, b.failed);
    }

    let bytes = std::fs::read(&path)?;
    let recovery = recover(&bytes, Mode::PointInTime, &[], &[])?;
    let stored = recovery.records.iter().filter(|r| matches!(r.body, Body::Packet { .. })).count();
    println!("archive: {} bytes, {} records, {stored} packets, closed {}, stop {:?}", bytes.len(), recovery.records.len(), recovery.closed, recovery.stop);
    for boot in &recovery.boots {
        println!("archive boot {}/{}: uncertain {:?}", boot.stream, boot.boot, boot.uncertain);
    }
    std::fs::remove_file(&path)?;
    Ok(())
}
