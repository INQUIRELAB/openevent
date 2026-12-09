use unievent_core::sink::AosBatch;
use unievent_core::{ClockEpoch, ClockEpochId, EventCD, Opening, Sink};

fn main() {
    let mut total = 0usize;
    {
        let mut sink = AosBatch::new(|events: &[EventCD]| {
            for e in events {
                println!("  ({}, {}) p={} t={}", e.x, e.y, e.p, e.t);
            }
            total += events.len();
        });
        sink.clock_epoch(
            ClockEpoch { id: ClockEpochId(1), tick_hz: 1_000_000, opening: Opening::Start },
            0,
        );
        sink.cd_vector(0, 5, 1, 10, 0b101);
        sink.trigger(12, 0, true);
        sink.cd(9, 9, 0, 15);
        sink.flush();
        let ex = sink.excluded();
        println!("CD events: {total}");
        println!("excluded: {} triggers, {} epochs", ex.triggers, ex.epochs);
    }
}
