//! Regression: the DAT writer masks x and y to 14 bits; a coordinate it cannot hold must be refused, not wrapped.
//! Falsifies: "write_dat writes only events it can read back unchanged".

use unievent_core::Geometry;
use unievent_stream::EventSlice;
use unievent_raw::dat::write_dat;

#[test]
fn dat_writer_refuses_coordinates_beyond_14_bits() {
    let dir = std::env::temp_dir().join(format!("event_vision_sdk_review_u_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let g = Geometry::new(u16::MAX, u16::MAX);
    for (x, y, p) in [(20_000u16, 5u16, 1u8), (5, 20_000, 0), (5, 5, 3)] {
        let ev = EventSlice { x: &[x], y: &[y], t: &[7], p: &[p], geometry: g };
        let f = dir.join("bad.dat");
        assert!(write_dat(&f, &ev, "2026-10-08").is_err(), "DAT accepted x={x} y={y} p={p}");
    }
    let ev = EventSlice { x: &[16_383], y: &[16_383], t: &[7], p: &[1], geometry: g };
    assert!(write_dat(dir.join("ok.dat"), &ev, "2026-10-08").is_ok());
    let _ = std::fs::remove_dir_all(&dir);
}
