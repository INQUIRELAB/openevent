use unievent_core::Geometry;
use unievent_stream::EventBatch;
use unievent_repr::{represent, Repr, TimeSurfaceCfg, Decay};
#[test]
fn today_time_surface_rejects_subnormal_decay() {
    let mut batch = EventBatch::new(Geometry::new(1, 1));
    batch.push(0, 0, 1, 10);
    for decay in [Decay::Exponential, Decay::Linear] {
        for tau_us in [f64::from_bits(1), f64::MIN_POSITIVE / 2.0] {
            let cfg = TimeSurfaceCfg { tau_us, decay, ..Default::default() };
            assert!(represent(&batch.as_slice(), &Repr::TimeSurface(cfg)).is_err(), "subnormal decay was accepted");
        }
        let cfg = TimeSurfaceCfg { tau_us: f64::MIN_POSITIVE, decay, ..Default::default() };
        let (tensor, _) = represent(&batch.as_slice(), &Repr::TimeSurface(cfg)).unwrap();
        assert_eq!(tensor.data, [0.0, 1.0]);
    }
}
