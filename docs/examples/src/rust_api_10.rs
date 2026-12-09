//! unievent-backend-replay: a RAW recording published as contract packets, each admitted against the replay's own
//! declaration.
//!
//! usage: rust_api_10 <file.raw>

use std::collections::BTreeMap;
use std::time::Instant;
use unievent_backend::{Backend, Poll};
use unievent_backend_replay::{Mode, Options, Replay};
use unievent_contract::{Admission, Record, Verdict};
use unievent_core::{BootId, StreamId};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args().nth(1).ok_or("usage: rust_api_10 <file.raw>")?;
    let file = std::fs::read(&path)?;
    let options = Options { stream: StreamId(1), boot: BootId(1), sensor: "GenX320", window: 1_000, max_packet: 16_384, mode: Mode::Freewheel };
    let mut replay = Replay::open_raw(&file, options).map_err(|e| format!("{e:?}"))?;
    let contract = replay.contract();
    let a = &contract.acquisition;
    println!("declares {} {:?} at {:?}, lateness {:?} ticks, {} origins", a.format, a.preservation, a.boundary, contract.clock.lateness, replay.origins().len());

    let mut admission = Admission::new(&contract);
    let mut kinds: BTreeMap<&str, u64> = BTreeMap::new();
    let (mut bytes, mut refused) = (0usize, 0u64);
    loop {
        let p = match replay.poll(Instant::now())? {
            Poll::Packet(p) => p,
            Poll::Pending => continue,
            Poll::Ended => break,
        };
        let kind = match p.record {
            Record::Clock { wrap_bits, reason } => {
                println!("Clock: seq {}, epoch {} ({reason:?}), {} ticks/s, wraps at 2^{wrap_bits}", p.seq, p.clock_epoch.0, p.tick_hz);
                "Clock"
            }
            Record::RawPacket(b) => {
                if bytes == 0 {
                    println!("first RawPacket: seq {}, {} bytes, source bytes {:?}, ticks {:?}", p.seq, b.len(), p.source_bytes(), p.ticks);
                }
                bytes += b.len();
                "RawPacket"
            }
            Record::Progress(progress) => {
                if kinds.get("Progress").is_none() {
                    println!("first Progress: seq {}, {progress:?}", p.seq);
                }
                "Progress"
            }
            Record::End { last_committed_seq, tail } => {
                println!("End: seq {}, last committed {last_committed_seq}, tail {tail:?}", p.seq);
                "End"
            }
            _ => "other",
        };
        *kinds.entry(kind).or_default() += 1;
        if let Verdict::Refused(v) = admission.admit(&p) {
            refused += 1;
            println!("refused seq {}: {v:?}", p.seq);
        }
    }
    let header = unievent_raw::RawHeader::read(&mut &file[..])?;
    println!("packets {kinds:?}, {refused} refused");
    println!("{bytes} payload bytes published, {} in the file after its header", file.len() - header.header_bytes as usize);
    Ok(())
}
