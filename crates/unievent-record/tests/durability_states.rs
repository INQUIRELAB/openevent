use std::{io, time::Duration};
use unievent_record::{Durability, Level, Probe, Recorder, Settings};
struct Fast;
impl Probe for Fast {
    fn elapsed(&self, _: std::time::Instant) -> std::time::Duration { std::time::Duration::from_nanos(1) }
    fn write_all(&mut self, _: &[u8]) -> io::Result<()> { Ok(()) }
    fn sync_data(&mut self) -> io::Result<()> { Ok(()) }
}
// Exhaustive public API check: every advertised state has an actual recorder lifecycle stage.
fn stage(state: Durability) -> &'static str {
    match state {
        Durability::Written => "written",
        Durability::ChunkClosed => "chunk_closed",
        Durability::Durable => "durable",
    }
}
#[test]
fn today_durability_states_are_all_returnable() {
    let _runtime = unievent_record::seam::deterministic();
    let mut settings = Settings { level: Level::Close, chunk_age: Duration::ZERO, ..Settings::default() };
    settings.storage.probe_bytes = 4096;
    settings.storage.frame_ceiling = 1; settings.storage.byte_ceiling = 1; settings.storage.evidence_ceiling = 0;
    let mut recorder = Recorder::open(Vec::new(), settings, &mut Fast, [1; 16], 0, 0).unwrap();
    let ord = recorder.refused(1, 1, b"record", 1).unwrap();
    assert_eq!(stage(recorder.durability(ord).unwrap()), "written", "open chunk was labelled as another durability stage");
    recorder.tick(2).unwrap();
    assert_eq!(stage(recorder.durability(ord).unwrap()), "chunk_closed");
    recorder.sync_now(3).unwrap();
    assert_eq!(stage(recorder.durability(ord).unwrap()), "durable");
}
