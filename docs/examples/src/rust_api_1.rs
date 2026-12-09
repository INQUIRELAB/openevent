//! unievent-core: the event record, the sensor geometry, counts as intervals, and a sink that receives decoder output.

use unievent_core::count::{Count, Unit};
use unievent_core::{ClockEpoch, ClockEpochId, CountSink, Each, EventCD, Geometry, Opening, Sink};

fn main() {
    // One event in OpenEB's 16-byte layout: x, y, p, two padding bytes, t.
    let e = EventCD { x: 3, y: 2, p: 1, t: 1_000 };
    let hex: Vec<String> = e.to_le_bytes().iter().map(|b| format!("{b:02x}")).collect();
    println!("EventCD bytes: {}", hex.join(" "));

    let g = Geometry::new(320, 320);
    println!("geometry {}x{}: contains (319, 0) {}, contains (320, 0) {}", g.width, g.height, g.contains(319, 0), g.contains(320, 0));

    // A count is an interval [lo, hi]; hi None means no upper bound is known.
    let exact = Count::exact(Unit::Events, 5);
    let unknown = Count::at_least(Unit::Events, 0);
    println!("exact 5: {exact:?}, contains 5 {}", exact.contains(5));
    println!("at least 0: {:?}, hi {:?}", unknown.certainty(), unknown.hi());
    println!("between 9 and 3: {:?}", Count::between(Unit::Events, 9, 3));

    // A decoder calls these methods. `Each` passes CD events to a closure and counts the other word classes.
    let mut seen = Vec::new();
    let mut each = Each(|x, y, p, t| seen.push((x, y, p, t)));
    each.clock_epoch(ClockEpoch { id: ClockEpochId(1), tick_hz: 1_000_000, opening: Opening::Start }, 0);
    each.cd_vector(32, 7, 1, 100, 0b1011); // three events: x = 32, 33 and 35
    each.trigger(110, 0, true);
    each.flush();
    let excluded = each.excluded();
    println!("Each delivered {:?}", seen);
    println!("Each set aside: {excluded:?}");

    // `CountSink` counts every class without expanding the 32-pixel masks.
    let mut count = CountSink::default();
    count.cd_vector(0, 0, 0, 5, u32::MAX);
    count.cd(1, 1, 1, 6);
    count.others(7, 0x14, 9);
    println!("CountSink: events {}, on {}, calls {}, others {}", count.events, count.on, count.calls, count.others);
}
