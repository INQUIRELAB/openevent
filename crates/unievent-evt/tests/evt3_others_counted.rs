use unievent_core::{ClockEpoch, Geometry, Sink};
use unievent_evidence::{Cause, LossLedger};
use unievent_evt::{Decoder, Evt3Decoder};

struct Nothing;

impl Sink for Nothing {
    fn cd_vector(&mut self, _: u16, _: u16, _: u8, _: i64, _: u32) {}
    fn trigger(&mut self, _: i64, _: u8, _: bool) {}
    fn others(&mut self, _: i64, _: u16, _: u32) {}
    fn clock_epoch(&mut self, _: ClockEpoch, _: i64) {}
    fn flush(&mut self) {}
}

fn counted(words: &[u16]) -> unievent_evidence::DecodeCounters {
    let b: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let mut d = Evt3Decoder::new(Geometry { width: 1280, height: 720 });
    d.decode(&b, &mut Nothing);
    d.finish(&mut Nothing);
    *d.counters()
}

#[test]
fn malformed_continuation_prefixes_are_counted_and_reach_the_ledger() {
    let c = counted(&[0x8001, 0x0005, 0xE014, 0xF123, 0x8002, 0x2010, 0xE016, 0xF001, 0xF002, 0x2011]);
    assert_eq!(c.malformed_continuation_words, 5, "EVT3_MALFORMED_PREFIXES_MUST_BE_COUNTED: {c:?}");
    let mut l = LossLedger::new();
    l.add_decoder(&c, true);
    assert!(l.records().iter().any(|r| r.cause == Cause::TruncatedStream && r.words == 5), "EVT3_MALFORMED_PREFIXES_MUST_REACH_THE_LEDGER: {}", l.to_json());
    let clean = counted(&[0x8001, 0x0005, 0xE0FF, 0x8001, 0xE014, 0xF001, 0xF002, 0x7003, 0x2010]);
    assert_eq!(clean.malformed_continuation_words, 0, "{clean:?}");
}
