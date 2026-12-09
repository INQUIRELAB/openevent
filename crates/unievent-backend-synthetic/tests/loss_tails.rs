use std::time::Instant;
use unievent_core::count::Count;
use unievent_backend::{Backend, Poll};
use unievent_backend_synthetic::{Faults, Options, Synthetic};
use unievent_contract::{Record, Tail};
use unievent_core::Unit;
#[test]
fn today_planted_drops_are_counted_in_uncertain_end() {
    for drop_every in [None, Some(3)] {
        let mut source = Synthetic::new(Options { windows: 3, rate: 10, faults: Faults { drop_every, ..Faults::default() }, ..Options::default() }).unwrap();
        let mut tail = None;
        let mut reading = None;
        while let Poll::Packet(p) = source.poll(Instant::now()).unwrap() {
            reading = p.evidence.iter().last().and_then(|e| e.value).or(reading);
            if let Record::End { tail: t, .. } = p.record { tail = Some(t); }
        }
        let (dropped, generated) = source.dropped();
        assert_eq!(generated, 30);
        assert_eq!(reading, Some(dropped), "cumulative evidence lost planted drops");
        assert_eq!(tail, Some(if dropped == 0 { Tail::Complete } else { Tail::Uncertain(Count::exact(Unit::Events, 0)) }), "planted drops disappeared from terminal accounting");
    }
}

#[test]
fn today_synthetic_exhaustion_is_terminal_under_supervision() {
    let mut source = Synthetic::new(Options { windows: 1, rate: 10, faults: Faults { drop_every: Some(2), ..Faults::default() }, ..Options::default() }).unwrap();
    assert!(!source.finished());
    while let Poll::Packet(_) = source.poll(Instant::now()).unwrap() {}
    assert!(source.finished(), "finite synthetic drops would restart forever");
    source.restart().unwrap();
    assert!(!source.finished());
    source.stop();
    while let Poll::Packet(_) = source.poll(Instant::now()).unwrap() {}
    assert!(!source.finished(), "forced synthetic stop was treated as natural exhaustion");
}
