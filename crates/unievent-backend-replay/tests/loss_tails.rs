use std::time::Instant;
use unievent_core::count::Count;
use unievent_backend::{Backend, Poll};
use unievent_backend_replay::{Mode, Options, Replay};
use unievent_contract::{Record, Tail};
use unievent_core::{BootId, StreamId, Unit};
fn opts() -> Options<'static> {
    Options { stream: StreamId(4), boot: BootId(40), sensor: "test", window: 64, max_packet: 4096, mode: Mode::Freewheel }
}
fn end(replay: &mut Replay<'_>) -> Tail {
    loop {
        match replay.poll(Instant::now()).unwrap() {
            Poll::Packet(p) => if let Record::End { tail, .. } = p.record { return tail; },
            other => panic!("no End: {other:?}"),
        }
    }
}
#[test]
fn today_raw_eof_preserves_unknown_tail() {
    let file = b"% format EVT21;width=320;height=320\n% end\n\x00\x00\x00\x00\x00\x00\x00\x80";
    let mut raw = unievent_raw::RawReader::new(&file[..], unievent_evt::TimeBase::Absolute).unwrap();
    let (_, ledger) = raw.read_all().unwrap();
    assert!(format!("{ledger:?}").contains("Unknown"), "RAW reader fixture has no unknown EOF");
    let mut replay = Replay::open_raw(file, opts()).unwrap();
    assert_eq!(end(&mut replay), Tail::Uncertain(Count::at_least(Unit::Events, 0)), "RAW EOF claimed a complete sensor acquisition");
}
#[test]
fn today_explicit_stop_preserves_unknown_tail() {
    let words = [0x8000000000000000u64, 0x8000000100000000, 0x8000000200000000].into_iter().flat_map(u64::to_le_bytes).collect::<Vec<_>>();
    let mut replay = Replay::open(&words, opts()).unwrap();
    assert!(matches!(replay.poll(Instant::now()).unwrap(), Poll::Packet(_)));
    replay.stop();
    assert_eq!(end(&mut replay), Tail::Uncertain(Count::at_least(Unit::Events, 0)), "stopped replay claimed completion");
}

#[test]
fn today_raw_exhaustion_is_terminal_under_supervision() {
    let file = b"% format EVT21;width=320;height=320\n% end\n";
    let mut replay = Replay::open_raw(file, opts()).unwrap();
    assert!(!replay.finished());
    end(&mut replay);
    assert!(replay.finished(), "finite RAW exhaustion would restart forever");
    replay.restart().unwrap();
    assert!(!replay.finished());
    replay.stop();
    end(&mut replay);
    assert!(!replay.finished(), "forced replay stop was treated as natural exhaustion");
}
