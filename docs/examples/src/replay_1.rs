use std::time::{Duration, Instant};
use unievent_backend::{Backend, Poll};
use unievent_backend_replay::{Mode, Options, Replay};
use unievent_contract::{Progress, Record};
use unievent_core::{BootId, StreamId};

/// One packet as the replay published it: its seq, what it is, and its bytes or tick.
#[derive(Debug, PartialEq)]
enum Seen {
    Clock,
    Raw { seq: u64, ticks: Option<(u64, u64)>, bytes: Vec<u8> },
    Watermark { seq: u64, tick: u64 },
    End { seq: u64 },
}

/// Polls `replay` until its End, as a consumer of any backend does.
fn drain(replay: &mut Replay) -> Result<Vec<Seen>, Box<dyn std::error::Error>> {
    let mut seen = Vec::new();
    loop {
        match replay.poll(Instant::now() + Duration::from_millis(50))? {
            Poll::Packet(p) => seen.push(match p.record {
                Record::Clock { .. } => Seen::Clock,
                Record::RawPacket(b) => Seen::Raw { seq: p.seq, ticks: p.ticks, bytes: b.to_vec() },
                Record::Progress(Progress::Watermark { tick, .. }) => Seen::Watermark { seq: p.seq, tick },
                Record::End { .. } => Seen::End { seq: p.seq },
                other => return Err(format!("unexpected record {other:?}").into()),
            }),
            Poll::Pending => {}
            Poll::Ended => return Ok(seen),
        }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args().nth(1).unwrap_or_else(|| {
        eprintln!("usage: replay_1 <recording.raw>");
        std::process::exit(1);
    });
    let file = std::fs::read(&path)?;
    let options = |mode| Options { stream: StreamId(1), boot: BootId(1), sensor: "GenX320", window: 1_000, max_packet: 1 << 16, mode };

    // The same recording in both modes: the packets are the same, only their release time differs.
    for mode in [Mode::Freewheel, Mode::SensorTime] {
        let mut replay = Replay::open_raw(&file, options(mode))?;
        let lateness = replay.contract().clock.lateness;
        let t0 = Instant::now();
        let seen = drain(&mut replay)?;
        let raw: Vec<_> = seen.iter().filter_map(|s| if let Seen::Raw { ticks, .. } = s { Some(*ticks) } else { None }).collect();
        let span = raw.first().zip(raw.last()).and_then(|(a, b)| Some((a.as_ref()?.0, b.as_ref()?.1)));
        println!("{mode:?}: {} packets, {} raw, ticks {span:?}, lateness {lateness:?}, took {} ms", seen.len(), raw.len(), t0.elapsed().as_millis());
    }

    // Origins: packets that start at a TIME_HIGH word. A replay resumed at one publishes what the full run published
    // from that point on, seqs included.
    let mut full = Replay::open_raw(&file, options(Mode::Freewheel))?;
    let origins = full.origins();
    let all = drain(&mut full)?;
    let origin = origins[origins.len() / 2];
    println!("origins: {} declared; resuming at seq {}, offset {}, tick {}", origins.len(), origin.seq, origin.offset, origin.tick);
    let mut resumed = Replay::open_raw(&file, options(Mode::Freewheel))?;
    resumed.resume(&origin)?;
    let after = drain(&mut resumed)?;
    let from = all.iter().position(|s| matches!(s, Seen::Raw { seq, .. } if *seq == origin.seq)).ok_or("the origin's packet is missing")?;
    println!("resumed: {} packets, identical to the full run from seq {}: {}", after.len(), origin.seq, after[..] == all[from..]);
    Ok(())
}
