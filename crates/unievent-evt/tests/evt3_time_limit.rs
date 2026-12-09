use unievent_core::Geometry;
use unievent_evt::encode::{encode_evt3, EncodeError, MAX_EVT3_TIME};
use unievent_stream::EventSlice;

#[test]
fn evt3_refuses_a_time_it_cannot_reach_from_zero() {
    let t = [5, MAX_EVT3_TIME as i64];
    let ev = EventSlice { x: &[1, 2], y: &[1, 1], p: &[1, 0], t: &t, geometry: Geometry::new(4, 4) };
    assert_eq!(encode_evt3(&ev), Err(EncodeError::TimeOutOfRange { index: 1, limit: MAX_EVT3_TIME }), "EVT3 must refuse a time past its TIME_HIGH reach");
    let t = [MAX_EVT3_TIME as i64 - 1];
    let ev = EventSlice { x: &[1], y: &[1], p: &[1], t: &t, geometry: Geometry::new(4, 4) };
    assert!(encode_evt3(&ev).is_ok(), "EVT3 must accept the last time it can reach");
}
