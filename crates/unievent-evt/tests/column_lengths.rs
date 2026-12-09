use unievent_stream::EventSlice;
use unievent_core::Geometry;
use unievent_evt::{encode::{encode_evt2, encode_evt21, encode_evt3}, WordOrder};
#[test]
fn today_encoders_reject_inconsistent_columns() {
    for (x,y,p,t) in [(&[][..], &[0][..], &[1][..], &[0][..]), (&[0][..], &[][..], &[1][..], &[0][..]), (&[0][..], &[0][..], &[][..], &[0][..]), (&[0][..], &[0][..], &[1][..], &[][..])] {
        let ev = EventSlice { x, y, p, t, geometry: Geometry::new(1,1) };
        for f in [0,1,2] {
            let result = std::panic::catch_unwind(|| match f { 0 => encode_evt2(&ev), 1 => encode_evt21(&ev, WordOrder::Native), _ => encode_evt3(&ev) });
            assert!(matches!(result, Ok(Err(_))), "encoder {f} panicked or accepted inconsistent columns: {result:?}");
        }
    }
}
