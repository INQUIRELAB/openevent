use unievent_core::count::{Count, Unit};
use unievent_core::Geometry;
use unievent_stream::EventBatch;
use unievent_evidence::LossLedger;
use unievent_repr::*;

fn sample() -> EventBatch {
    // Small deterministic stream on a 4x3 sensor.
    let mut b = EventBatch::new(Geometry::new(4, 3));
    let ev = [(0, 0, 1, 0), (1, 0, 0, 10), (0, 0, 1, 20), (3, 2, 0, 30), (2, 1, 1, 40), (3, 2, 1, 100)];
    for (x, y, p, t) in ev {
        b.push(x, y, p, t);
    }
    b
}

/// Regression: representation parameters must reach the builder and validate inputs.
#[test]
fn parameters_are_part_of_the_request() {
    let b = sample();
    for bins in [1u16, 2, 8, 16] {
        let (t, _) = represent(&b.as_slice(), &Repr::Voxel(VoxelCfg { bins, ..VoxelCfg::default() })).unwrap();
        assert_eq!(t.shape, [bins as usize, 3, 4]);
    }
    let (a, _) = represent(&b.as_slice(), &Repr::TimeSurface(TimeSurfaceCfg { tau_us: 10.0, ..TimeSurfaceCfg::event_vision_sdk_v0() })).unwrap();
    let (c, _) = represent(&b.as_slice(), &Repr::TimeSurface(TimeSurfaceCfg { tau_us: 1000.0, ..TimeSurfaceCfg::event_vision_sdk_v0() })).unwrap();
    assert_ne!(a, c, "tau must change the output");
    assert!(represent(&b.as_slice(), &Repr::Voxel(VoxelCfg { bins: 0, ..VoxelCfg::default() })).is_err());
    assert!(represent(&b.as_slice(), &Repr::TimeSurface(TimeSurfaceCfg { tau_us: 0.0, ..TimeSurfaceCfg::event_vision_sdk_v0() })).is_err());
}

#[test]
fn event_count_v0_is_signed_sum() {
    let b = sample();
    let (t, r) = represent(&b.as_slice(), &Repr::EventCount(EventCountCfg::event_vision_sdk_v0())).unwrap();
    assert_eq!(t.shape, [3, 4]);
    // pixel (0,0): +1 +1 = 2; (1,0): -1; (3,2): -1 +1 = 0; (2,1): +1
    assert_eq!(t.data, [2.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    assert_eq!(r.used, 6);
}

#[test]
fn voxel_v0_matches_event_vision_sdk_formula_and_sparse_layout() {
    let b = sample();
    let (t, _) = represent(&b.as_slice(), &Repr::Voxel(VoxelCfg::event_vision_sdk_v0())).unwrap();
    assert_eq!(t.shape, [2, 16, 3, 4]);
    // v0 voxel formula: t_bin = clip(((t - t0) * bins) // span, 0, bins - 1), span = t_last - t0 = 100.
    let (coords, feats) = voxel_to_sparse_v0(&t).unwrap();
    let mut want: Vec<([i32; 3], [f32; 2])> = Vec::new();
    for i in 0..b.len() {
        let tb = (((b.t()[i] - 0) * 16) / 100).clamp(0, 15) as i32;
        let key = [tb, b.y()[i] as i32, b.x()[i] as i32];
        match want.iter_mut().find(|w| w.0 == key) {
            Some(w) => w.1[b.p()[i] as usize] += 1.0,
            None => {
                let mut f = [0.0, 0.0];
                f[b.p()[i] as usize] = 1.0;
                want.push((key, f));
            }
        }
    }
    want.sort_by_key(|w| w.0);
    assert_eq!(coords, want.iter().map(|w| w.0).collect::<Vec<_>>());
    assert_eq!(feats, want.iter().map(|w| w.1).collect::<Vec<_>>());
}

#[test]
fn bilinear_voxel_conserves_signed_mass() {
    let b = sample();
    let (t, _) = represent(&b.as_slice(), &Repr::Voxel(VoxelCfg::default())).unwrap();
    let total: f32 = t.data.iter().sum();
    let want: f32 = b.p().iter().map(|&p| if p == 1 { 1.0 } else { -1.0 }).sum();
    assert!((total - want).abs() < 1e-5);
    // The last event (3, 2, ON, t = 100) lands with weight 1 in the last of 5 bins; the OFF event at the same
    // pixel (t = 30, tn = 1.2) splits -0.8 / -0.2 over bins 1 and 2.
    let px = 2 * 4 + 3;
    assert_eq!(t.data[4 * 12 + px], 1.0);
    assert!((t.data[12 + px] + 0.8).abs() < 1e-6 && (t.data[2 * 12 + px] + 0.2).abs() < 1e-6);
}

#[test]
fn time_surface_explicit_max_and_query_time() {
    // Unsorted input at the same pixel: the later time wins regardless of order.
    let mut b = EventBatch::new(Geometry::new(2, 1));
    b.push(0, 0, 1, 50);
    b.push(0, 0, 1, 10);
    b.push(1, 0, 0, 0);
    let (t, _) = represent(&b.as_slice(), &Repr::TimeSurface(TimeSurfaceCfg::event_vision_sdk_v0())).unwrap();
    assert_eq!(t.shape, [2, 1, 2]);
    assert_eq!(t.data[2], 1.0); // ON plane, pixel 0: t_last = t_ref = 50
    assert!((t.data[1] - (-50.0f64 / 30_000.0).exp() as f32).abs() < 1e-6); // OFF plane, pixel 1
    // Query at t = 20: the event at 50 is excluded and counted.
    let cfg = TimeSurfaceCfg { t_ref: TimeRef::At(20), ..TimeSurfaceCfg::event_vision_sdk_v0() };
    let (t, r) = represent(&b.as_slice(), &Repr::TimeSurface(cfg)).unwrap();
    assert_eq!(r.outside_window, 1);
    assert!((t.data[2] - (-10.0f64 / 30_000.0).exp() as f32).abs() < 1e-6);
}

#[test]
fn out_of_geometry_events_are_counted_into_the_ledger() {
    let mut b = sample();
    b.push(9, 9, 1, 5); // outside 4x3
    let (_, r) = represent(&b.as_slice(), &Repr::EventCount(EventCountCfg::default())).unwrap();
    assert_eq!((r.used, r.out_of_geometry), (6, 1));
    let mut l = LossLedger::new();
    r.record(&mut l);
    assert_eq!(l.events_lost(), Count::exact(Unit::Events, 1));
}

#[test]
fn checked_construction_rejects_before_narrowing() {
    // Checked construction rejects out-of-range coordinates (e.g. x = 65541) before u16 narrowing.
    let g = Geometry::new(640, 480);
    let e = EventBatch::try_from_wide(&[0], &[65541], &[0], &[1], g, true).unwrap_err();
    assert_eq!(e, unievent_stream::BatchError::XOutOfRange { index: 0, value: 65541 });
    assert!(EventBatch::try_from_wide(&[0, 1], &[1, 2], &[1, 2], &[0, 2], g, true).is_err());
    assert!(EventBatch::try_from_wide(&[5, 1], &[1, 2], &[1, 2], &[0, 1], g, true).is_err());
    assert!(EventBatch::try_from_wide(&[1, 5], &[1, 2], &[1, 2], &[0, 1], g, true).is_ok());
}
