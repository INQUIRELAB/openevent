//! Cause codes from the code itself: the shared registry, what the GenX320 and synthetic backends declare, a counter
//! read in its native unit, a backend-local code, and what admission and `Follow` do with a code they do not expect.
//! Synthetic backend; no camera.

use std::time::Instant;
use unievent_backend::{Backend, Discontinuity, Follow, Poll};
use unievent_backend_genx320::COUNTERS_WITH_RECEIVER;
use unievent_backend_synthetic::{Faults, Options, Synthetic, DROPPED};
use unievent_contract::{cause, Admission, Evidence, Packet, Verdict};
use unievent_core::Unit;
use unievent_evidence::{Cause, Stage};

/// Known loss causes. A future variant is reported explicitly when this example is updated to include it.
fn causes() -> Vec<Cause> {
    use Cause::*;
    let all = [
        BeforeTimeBase, ReservedWord, OutOfGeometry, InvalidVectorBase, UnsupportedEventClass, TruncatedStream,
        ReceiverDiscard, MissingFrameMarker, MarkerMidFrame, MarkerUnresolved, BufferError, SequenceGap, FrameGap,
        SensorTimeHole, QueueOverflow, CorruptPacket, IntentionalFilter, OutsideTimeWindow, Unknown, SourceError,
        WriteError, InvalidLength, CoverageGap, DeclaredStartupGap, VerifiedEmptyTail,
        TimestampRegression, DroppedColumn,
    ];
    for c in all {
        match c {
            BeforeTimeBase | ReservedWord | OutOfGeometry | InvalidVectorBase | UnsupportedEventClass | TruncatedStream
            | ReceiverDiscard | MissingFrameMarker | MarkerMidFrame | MarkerUnresolved | BufferError | SequenceGap
            | FrameGap | SensorTimeHole | QueueOverflow | CorruptPacket | IntentionalFilter | OutsideTimeWindow | Unknown
            | TimestampRegression | DroppedColumn
            | SourceError | WriteError | InvalidLength | CoverageGap | DeclaredStartupGap | VerifiedEmptyTail => {}
            other => panic!("unknown cause {other:?}; update the example's known-cause list"),
        }
    }
    all.to_vec()
}

fn stages() -> [Stage; 6] {
    [Stage::Capture, Stage::Transport, Stage::Decode, Stage::Filter, Stage::Represent, Stage::Io]
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("1. The shared registry (unievent_contract::cause):");
    let registry = [
        ("RECEIVER_DISCARD", cause::RECEIVER_DISCARD),
        ("QUEUE_OVERFLOW", cause::QUEUE_OVERFLOW),
        ("SEQUENCE_GAP", cause::SEQUENCE_GAP),
        ("MISSING_FRAME_MARKER", cause::MISSING_FRAME_MARKER),
        ("BUFFER_ERROR", cause::BUFFER_ERROR),
        ("LINK_ERROR", cause::LINK_ERROR),
        ("FILTERED", cause::FILTERED),
        ("DISCONTINUITY", cause::DISCONTINUITY),
        ("POSSIBLE_DISCONTINUITY", cause::POSSIBLE_DISCONTINUITY),
        ("WITHHELD", cause::WITHHELD),
        ("PLANTED_DROP", cause::PLANTED_DROP),
        ("LOCAL (first backend-local)", cause::LOCAL),
    ];
    for (name, code) in registry {
        println!("  {code:#06x} {name}");
    }

    println!("2. Counters the GenX320 backend declares (with the receiver's):");
    for c in COUNTERS_WITH_RECEIVER {
        let short: String = c.name.chars().take(60).collect();
        println!("  id {} cause {:#06x} unit {:?} bits {} saturates {}: {short}...", c.id, c.cause, c.unit, c.bits, c.saturates);
    }

    let o = Options { windows: 6, rate: 40, reset_at: None, progress_every: 3, faults: Faults { drop_every: Some(4), ..Faults::default() }, ..Options::default() };
    let mut s = Synthetic::new(o)?;
    let decl = s.contract();
    println!("3. Counters the synthetic backend declares:");
    for c in decl.observation.counters {
        println!("  id {} cause {:#06x} unit {:?} name {:?}", c.id, c.cause, c.unit, c.name);
    }

    println!("4. Its readings, cumulative since the boot, in the declared unit (events):");
    let mut wire: Vec<Vec<u8>> = Vec::new();
    loop {
        match s.poll(Instant::now())? {
            Poll::Packet(p) => {
                for e in p.evidence.iter() {
                    println!("  seq {:>2}: counter {} cause {:#06x} {:?} value {:?}", p.seq, e.counter, e.cause, e.unit, e.value);
                }
                let mut b = vec![0; p.wire_len().map_err(|e| format!("{e:?}"))?];
                p.encode(&mut b).map_err(|e| format!("{e:?}"))?;
                wire.push(b);
            }
            Poll::Pending => {}
            Poll::Ended => break,
        }
    }
    println!("  the generator's own count: (dropped, generated) = {:?}", s.dropped());

    println!("5. One reading relabelled with other codes:");
    let packets: Vec<Packet> = wire.iter().map(|b| Packet::decode(b)).collect::<Result<_, _>>().map_err(|e| format!("{e:?}"))?;
    let i = packets.iter().position(|p| !p.evidence.is_empty()).ok_or("no reading")?;
    for code in [cause::PLANTED_DROP, cause::QUEUE_OVERFLOW, 0x0042, 0x8001, 0] {
        let ev = [Evidence { counter: DROPPED, cause: code, unit: Unit::Events, value: Some(1), saturated: false, wrapped: false }];
        let p = Packet { evidence: (&ev[..]).into(), ..packets[i] };
        let mut b = vec![0; 4096];
        let decoded = p.encode(&mut b).map(|n| b.truncate(n)).map_err(|e| format!("{e:?}")).and_then(|_| Packet::decode(&b).map(|q| q.evidence.iter().next().map(|e| e.cause)).map_err(|e| format!("{e:?}")));
        let mut a = Admission::new(&decl);
        let mut admitted = String::from("-");
        for q in &packets[..i] {
            a.admit(q);
        }
        if decoded.is_ok() {
            admitted = match a.admit(&p) {
                Verdict::Refused(v) => format!("Refused({v:?})"),
                Verdict::Admitted { .. } => "Admitted".into(),
            };
        }
        let mut f = Follow::default();
        let follow = if decoded.is_ok() { format!("{:?}", f.before(&p)) } else { "-".into() };
        println!("  cause {code:#06x}: encode/decode {decoded:?}; admission {admitted}; Follow {follow}");
    }
    let ev = [Evidence { counter: 2, cause: cause::DISCONTINUITY, unit: Unit::Frames, value: Some(1), saturated: false, wrapped: false }];
    let mut f = Follow::default();
    let p = Packet { evidence: (&ev[..]).into(), ..packets[i] };
    let d: Discontinuity = f.before(&p);
    println!("  a DISCONTINUITY reading rising 0 -> 1: Follow {d:?}; the same reading again: {:?}", f.before(&p));

    println!("6. Loss causes (unievent_evidence::Cause) and whether each witnesses data that never reached the host:");
    for c in causes() {
        println!("  {:<22} missing_data={}", format!("{c:?}"), c.missing_data());
    }
    println!("  stages: {:?}", stages());
    Ok(())
}
