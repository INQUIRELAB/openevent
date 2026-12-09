//! Regression: voxel and time-surface time arithmetic must not overflow `i64` before widening.
//! Falsifies: "bins equal an independent i128 oracle for timestamps spanning the whole i64 range". Debug builds
//! panicked ("attempt to subtract with overflow") and release builds binned wrongly on tree 64800a8f.

use unievent_core::Geometry;
use unievent_stream::EventSlice;
use unievent_repr::{represent, Interp, Normalize, Polarity, Repr, TimeRef, TimeSurfaceCfg, TimeWindow, VoxelCfg};

fn oracle_nearest(t: i64, t0: i64, t1: i64, bins: i128) -> usize {
    let span = (t1 as i128 - t0 as i128).max(1);
    (((t as i128 - t0 as i128) * bins) / span).clamp(0, bins - 1) as usize
}

#[test]
fn voxel_bins_match_a_wide_oracle_at_i64_extremes() {
    let g = Geometry::new(4, 1);
    for ts in [[i64::MIN, -1, 0, i64::MAX], [i64::MIN, 0, 1, 2], [-5, 0, i64::MAX - 1, i64::MAX]] {
        let (x, y, p) = ([0u16, 1, 2, 3], [0u16; 4], [1u8; 4]);
        let ev = EventSlice { x: &x, y: &y, t: &ts, p: &p, geometry: g };
        let bins = 4u16;
        let cfg = VoxelCfg { bins, interp: Interp::Nearest, polarity: Polarity::Merged, normalize: Normalize::None, window: TimeWindow::All };
        let (tensor, r) = std::panic::catch_unwind(|| represent(&ev, &Repr::Voxel(cfg)).unwrap()).unwrap_or_else(|_| panic!("voxel panicked on {ts:?}"));
        assert_eq!(r.used, 4);
        for i in 0..4 {
            let want = oracle_nearest(ts[i], ts[0], ts[3], bins as i128);
            // tensor (bins, h=1, w=4): pixel i in plane `want`
            assert_eq!(tensor.data[want * 4 + i], 1.0, "{ts:?}: event {i} should be in bin {want}: {:?}", tensor.data);
        }
        // bilinear: total weight per event is 1 and the first event is all in bin 0
        let cfg = VoxelCfg { interp: Interp::Bilinear, ..cfg };
        let (tensor, _) = std::panic::catch_unwind(|| represent(&ev, &Repr::Voxel(cfg)).unwrap()).unwrap_or_else(|_| panic!("bilinear voxel panicked on {ts:?}"));
        let total: f32 = tensor.data.iter().sum();
        assert!((total - 4.0).abs() < 1e-3, "{ts:?}: total weight {total}");
        assert_eq!(tensor.data[0], 1.0, "{ts:?}: {:?}", tensor.data);
    }
}

#[test]
fn time_surface_at_extremes_does_not_overflow() {
    let g = Geometry::new(2, 1);
    let (x, y, p, t) = ([0u16, 1], [0u16; 2], [1u8; 2], [i64::MIN, i64::MAX]);
    let ev = EventSlice { x: &x, y: &y, t: &t, p: &p, geometry: g };
    let cfg = TimeSurfaceCfg { t_ref: TimeRef::LastEvent, polarity: Polarity::Merged, ..TimeSurfaceCfg::default() };
    let (tensor, _) = std::panic::catch_unwind(|| represent(&ev, &Repr::TimeSurface(cfg)).unwrap()).unwrap_or_else(|_| panic!("time surface panicked"));
    // the old event is 2^64 us before the reference: fully decayed; the newest is 1
    assert_eq!(tensor.data, vec![0.0, 1.0]);
}
