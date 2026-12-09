use unievent_capture::replay::ReplaySource;
use unievent_capture::Capture;
use unievent_core::{CountSink, Geometry};
use unievent_evidence::{Cause, Stage};
use unievent_evt::WordOrder;
use unievent_stream::EventBatch;

fn recording() -> Vec<u8> {
    let mut b = EventBatch::new(Geometry::new(320, 320));
    let (mut s, mut t) = (0x9E37_79B9u64, 0i64);
    for _ in 0..40_000 {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        t += (s % 7) as i64;
        b.push((s % 320) as u16, ((s >> 20) % 320) as u16, ((s >> 40) & 1) as u8, t);
    }
    unievent_evt::encode::encode_evt21(&b.as_slice(), WordOrder::Native).unwrap()
}

#[test]
fn a_replay_cut_mid_file_ends_with_the_raw_readers_unknown_tail() {
    let p = recording();
    let cut = p.len() / 2 & !7;
    for bytes in [&p[..], &p[..cut]] {
        let mut src = ReplaySource::new(bytes, 5, 4096);
        src.min_words = 512;
        let mut cap = Capture::new(src);
        let mut sink = CountSink::default();
        while cap.step(&mut sink, &mut |_: &[u8]| {}).unwrap().is_some() {}
        let (l, _) = cap.ledger();
        let eof = |l: &unievent_evidence::LossLedger| l.records().into_iter().filter(|r| r.stage == Stage::Io && r.cause == Cause::Unknown).collect::<Vec<_>>();
        let file = [&b"% format EVT21;height=320;width=320\n% end\n"[..], bytes].concat();
        let mut rd = unievent_raw::RawReader::new(&file[..], unievent_evt::TimeBase::FirstTimeHigh).unwrap();
        let (_, raw) = rd.read_all().unwrap();
        let (mine, theirs) = (eof(&l), eof(&raw));
        assert!(mine.len() == 1 && mine == theirs && mine[0].first_offset == Some(bytes.len() as u64) && mine[0].events.hi().is_none() && !l.is_clean() && l.is_declared(),
            "CAPTURE_REPLAY_EOF_IS_UNKNOWN: capture {} raw reader {}", l.to_json(), raw.to_json());
    }
}
