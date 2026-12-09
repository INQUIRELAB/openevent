//! The interval rule of invariant I1: a count is `[lo, hi]` in one unit, `hi = None` is unbounded, and "unknown"
//! is `[0, None]`, never zero.

use unievent_core::count::Count;
use unievent_core::{Certainty, Unit};

#[test]
fn interval_rule() {
    let e = Count::exact(Unit::Events, 5);
    assert_eq!(e.certainty(), Certainty::Exact);
    assert!(e.contains(5) && !e.contains(4) && !e.contains(6));

    assert_eq!(Count::between(Unit::Bytes, 6, 5), None, "hi below lo");
    let b = Count::between(Unit::Bytes, 2, 9).unwrap();
    assert_eq!(b.certainty(), Certainty::Bounded);
    assert!(b.contains(2) && b.contains(9) && !b.contains(1) && !b.contains(10));
    assert_eq!(Count::between(Unit::Bytes, 4, 4), Some(Count::exact(Unit::Bytes, 4)));

    let unknown = Count::at_least(Unit::Words, 0);
    assert_eq!(unknown.certainty(), Certainty::Unknown);
    assert_eq!(unknown.hi(), None);
    assert!(unknown.contains(0) && unknown.contains(u64::MAX));
    assert!(!Count::at_least(Unit::Frames, 3).contains(2));

    assert_ne!(Count::exact(Unit::Events, 1), Count::exact(Unit::Bytes, 1), "the unit is part of the count");
}
