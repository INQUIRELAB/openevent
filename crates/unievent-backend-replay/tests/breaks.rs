use std::time::Instant;
use unievent_backend::{Backend, Discontinuity, Follow, Poll};
use unievent_backend_replay::{Mode, Options, Replay};
use unievent_contract::Record;
use unievent_core::{BootId, Geometry, Sink, StreamId, Timestamp};
use unievent_evt::{Decoder, Evt3Decoder};
use unievent_raw::Break;

#[derive(Default)]
struct N(u64);

impl Sink for N {
    fn cd(&mut self, _: u16, _: u16, _: u8, _: Timestamp) {
        self.0 += 1;
    }
    fn cd_vector(&mut self, _: u16, _: u16, _: u8, _: Timestamp, mask: u32) {
        self.0 += u64::from(mask.count_ones());
    }
    fn trigger(&mut self, _: Timestamp, _: u8, _: bool) {}
    fn others(&mut self, _: Timestamp, _: u16, _: u32) {}
    fn clock_epoch(&mut self, _: unievent_core::ClockEpoch, _: i64) {}
    fn flush(&mut self) {}
}

fn opts() -> Options<'static> {
    Options { stream: StreamId(4), boot: BootId(40), sensor: "test", window: 1 << 20, max_packet: 4096, mode: Mode::Freewheel }
}

#[test]
fn replay_restarts_its_consumers_at_each_loss_boundary() {
    let words: [u16; 8] = [0x8001, 0x0005, 0x2010, 0x2011, 0x2012, 0x8002, 0x0006, 0x2013];
    let mut file = b"% evt 3.0\n% format EVT3;height=720;width=1280\n% event_vision_sdk_breaks sidecar\n% end\n".to_vec();
    file.extend(words.iter().flat_map(|w| w.to_le_bytes()));
    assert!(Replay::open_raw(&file, opts()).is_err(), "REPLAY_MUST_REFUSE_A_RAW_WITHOUT_ITS_DECLARED_BREAKS");
    let mut replay = Replay::open_raw_with_breaks(&file, &[Break { offset: 6, bytes: Some(128), packets: None, events: None }], opts()).unwrap();
    let new = || Evt3Decoder::new(Geometry { width: 1280, height: 720 });
    let (mut d, mut n, mut follow, mut starts) = (new(), N::default(), Follow::default(), Vec::new());
    loop {
        match replay.poll(Instant::now()).unwrap() {
            Poll::Ended => break,
            Poll::Pending => {}
            Poll::Packet(p) => {
                if let Record::RawPacket(bytes) = p.record {
                    if follow.before(&p) != Discontinuity::None {
                        d.finish(&mut n);
                        d = new();
                    }
                    starts.push(bytes.len());
                    d.decode(bytes, &mut n);
                }
            }
        }
    }
    d.finish(&mut n);
    assert_eq!(starts.first(), Some(&6), "REPLAY_PACKETS_MUST_END_AT_A_BREAK: {starts:?}");
    assert_eq!(n.0, 2, "REPLAY_MUST_ANNOUNCE_EACH_BREAK: {starts:?}");
}

fn file() -> Vec<u8> {
    let words: [u16; 8] = [0x8001, 0x0005, 0x2010, 0x2011, 0x2012, 0x8002, 0x0006, 0x2013];
    let mut file = b"% evt 3.0\n% format EVT3;height=720;width=1280\n% event_vision_sdk_breaks sidecar\n% end\n".to_vec();
    file.extend(words.iter().flat_map(|w| w.to_le_bytes()));
    file
}

type Seen = (&'static str, u64, Option<unievent_contract::ClockReason>, Vec<(u16, Option<u64>)>);

fn run(file: &[u8], breaks: &[Break]) -> Vec<Seen> {
    let mut replay = Replay::open_raw_with_breaks(file, breaks, opts()).unwrap();
    let mut out = Vec::new();
    loop {
        match replay.poll(Instant::now()).unwrap() {
            Poll::Ended => return out,
            Poll::Pending => {}
            Poll::Packet(p) => {
                let ev = p.evidence.iter().map(|e| (e.counter, e.value)).collect();
                out.push(match p.record {
                    Record::Clock { reason, .. } => ("clock", p.clock_epoch.0, Some(reason), ev),
                    Record::RawPacket(_) => ("raw", p.clock_epoch.0, None, ev),
                    Record::End { .. } => ("end", p.clock_epoch.0, None, ev),
                    _ => ("other", p.clock_epoch.0, None, ev),
                });
            }
        }
    }
}

#[test]
fn replay_keeps_a_break_at_the_end_of_the_payload() {
    let f = file();
    let seen = run(&f, &[Break { offset: 16, bytes: Some(256), packets: None, events: None }]);
    let end = seen.iter().find(|s| s.0 == "end").expect("an End");
    assert_eq!(end.3.iter().find(|e| e.0 == unievent_backend_replay::BREAKS).and_then(|e| e.1), Some(1), "REPLAY_END_MUST_COUNT_A_TERMINAL_BREAK: {seen:?}");
}

#[test]
fn replay_opens_an_epoch_of_unknown_continuity_at_each_break() {
    let f = file();
    let seen = run(&f, &[Break { offset: 6, bytes: Some(128), packets: None, events: None }]);
    let kinds: Vec<(&str, u64)> = seen.iter().filter(|s| s.0 != "other").map(|s| (s.0, s.1)).collect();
    assert_eq!(kinds, [("clock", 1), ("raw", 1), ("clock", 2), ("raw", 2), ("end", 2)], "REPLAY_MUST_OPEN_AN_EPOCH_AT_A_BREAK: {seen:?}");
    assert_eq!(seen.iter().filter(|s| s.0 == "clock").nth(1).and_then(|s| s.2), Some(unievent_contract::ClockReason::Unknown), "REPLAY_BREAK_EPOCH_MUST_BE_UNKNOWN: {seen:?}");
}
