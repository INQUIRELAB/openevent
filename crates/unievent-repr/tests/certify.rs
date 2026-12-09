use unievent_core::Geometry;
use unievent_repr::*;
use unievent_stream::EventBatch;

fn batch(ev: &[(u16, u16, u8, i64)]) -> EventBatch {
    let mut b = EventBatch::new(Geometry::new(2, 1));
    for &(x, y, p, t) in ev {
        b.push(x, y, p, t);
    }
    b
}

const BASE: [(u16, u16, u8, i64); 5] = [(0, 0, 1, 0), (1, 0, 0, 1), (0, 0, 0, 2), (1, 0, 1, 6), (0, 0, 1, 7)];
const GAP: Gap = Gap { t0: 3, t1: 5 };

fn requests() -> Vec<Repr> {
    let mut v = Vec::new();
    let windows = [TimeWindow::All, TimeWindow::Range { t0: 0, t1: 3 }, TimeWindow::Range { t0: 2, t1: 6 }, TimeWindow::Range { t0: 5, t1: 8 }];
    for window in windows {
        for polarity in [Polarity::Split, Polarity::Signed, Polarity::Merged] {
            v.push(Repr::EventCount(EventCountCfg { polarity, window }));
            for interp in [Interp::Nearest, Interp::Bilinear] {
                for normalize in [Normalize::None, Normalize::MaxAbs] {
                    v.push(Repr::Voxel(VoxelCfg { bins: 3, interp, polarity, normalize, window }));
                }
            }
        }
        for polarity in [Polarity::Split, Polarity::Merged] {
            for t_ref in [TimeRef::LastEvent, TimeRef::At(2), TimeRef::At(4), TimeRef::At(7)] {
                for decay in [Decay::Exponential, Decay::Linear] {
                    v.push(Repr::TimeSurface(TimeSurfaceCfg { tau_us: 3.0, t_ref, decay, polarity, window }));
                }
            }
        }
    }
    v
}

fn completions() -> Vec<Vec<(u16, u16, u8, i64)>> {
    let mut one = Vec::new();
    for t in GAP.t0..GAP.t1 {
        for x in 0..2 {
            for p in 0..2 {
                one.push((x, 0, p, t));
            }
        }
    }
    let mut v = vec![vec![]];
    for i in 0..one.len() {
        v.push(vec![one[i]]);
        for j in i..one.len() {
            v.push(vec![one[i], one[j]]);
        }
    }
    v
}

fn complete(extra: &[(u16, u16, u8, i64)]) -> EventBatch {
    let mut ev: Vec<_> = BASE.iter().chain(extra).copied().collect();
    ev.sort_by_key(|e| e.3);
    batch(&ev)
}

#[test]
fn every_completion_of_a_declared_gap_lies_inside_its_enclosure() {
    let base = batch(&BASE);
    for r in requests() {
        let e = enclose(&base.as_slice(), &r, &[GAP]).unwrap();
        let mut agree = vec![true; e.lo.len()];
        for c in completions() {
            let (t, _) = represent(&complete(&c).as_slice(), &r).unwrap();
            assert!(e.contains(&t), "{r:?} {c:?}: {:?} outside [{:?}, {:?}]", t.data, e.lo, e.hi);
            for (a, (v, o)) in agree.iter_mut().zip(t.data.iter().zip(&e.value.data)) {
                *a &= v.to_bits() == o.to_bits();
            }
        }
        for i in 0..e.lo.len() {
            assert!(!e.exact(i) || agree[i], "{r:?} cell {i} claimed exact but varies");
        }
    }
}

#[test]
fn outputs_disjoint_from_the_gap_are_exact_and_the_rest_are_bounded() {
    let base = batch(&BASE);
    let before = Repr::EventCount(EventCountCfg { polarity: Polarity::Split, window: TimeWindow::Range { t0: 0, t1: 3 } });
    assert!(enclose(&base.as_slice(), &before, &[GAP]).unwrap().all_exact());
    let across = enclose(&base.as_slice(), &Repr::EventCount(EventCountCfg::default()), &[GAP]).unwrap();
    assert_eq!(across.exact_cells(), 0);
    assert_eq!(across.lo, across.value.data);
    assert!(across.hi.iter().all(|h| h.is_infinite()));
    let ts = TimeSurfaceCfg { tau_us: 3.0, ..TimeSurfaceCfg::default() };
    let e = enclose(&base.as_slice(), &Repr::TimeSurface(ts), &[GAP]).unwrap();
    assert!(e.exact(2) && e.exact(3), "ON cells written after the gap");
    assert!(!e.exact(0) && !e.exact(1), "OFF cells last written before the gap");
    let linear = TimeSurfaceCfg { decay: Decay::Linear, ..ts };
    assert!(enclose(&base.as_slice(), &Repr::TimeSurface(linear), &[GAP]).unwrap().all_exact(), "every candidate age past tau decays to zero");
    assert!(enclose(&base.as_slice(), &Repr::EventCount(EventCountCfg::default()), &[Gap::UNPLACED]).unwrap().exact_cells() == 0);
    assert!(enclose(&base.as_slice(), &Repr::EventCount(EventCountCfg::default()), &[]).unwrap().all_exact());
}
