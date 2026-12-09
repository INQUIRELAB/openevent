//! The sparse voxel grid must equal the dense one bit for bit (same cells, same f32 values, same report), for every
//! configuration, thread count and input shape (unsorted time, out-of-geometry events, skewed pixels, windows).
//! Falsifies: "represent_voxel_sparse(ev, cfg, n).to_dense() == represent(ev, Voxel(cfg)) for any ev, cfg, n".

use unievent_core::Geometry;
use unievent_stream::EventBatch;
use unievent_repr::{represent, represent_voxel_sparse, Interp, Normalize, Polarity, Repr, TimeWindow, VoxelCfg};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n.max(1)
    }
}

fn events(r: &mut Rng, g: Geometry, n: usize, shape: u32) -> EventBatch {
    let mut ev = EventBatch::new(g);
    let mut t = r.below(1000) as i64 - 500;
    for i in 0..n {
        let (mut x, mut y) = (r.below(g.width as u64 + 3) as u16, r.below(g.height as u64 + 3) as u16); // some out of geometry
        if shape == 1 && i % 3 != 0 {
            (x, y) = (r.below(4) as u16, 1); // hot pixels
        }
        t += match shape {
            2 => r.below(2000) as i64 - 1000, // unsorted time
            3 => 0,                           // all events at one instant
            _ => r.below(40) as i64,
        };
        ev.push(x, y, r.below(2) as u8, t);
    }
    ev
}

fn bits(d: &[f32]) -> Vec<u32> {
    d.iter().map(|v| v.to_bits()).collect()
}

#[test]
fn sparse_equals_dense_bit_for_bit() {
    let mut r = Rng(0x9E3779B97F4A7C15);
    let mut cases = 0;
    for (gw, gh) in [(1u16, 1u16), (7, 5), (64, 48), (130, 3), (3, 130)] {
        let g = Geometry::new(gw, gh);
        for shape in 0..4 {
            for n in [0usize, 1, 5, 4000, 20_000] {
                let ev = events(&mut r, g, n, shape);
                let t_mid = ev.t().get(n / 2).copied().unwrap_or(0);
                let windows = [TimeWindow::All, TimeWindow::Range { t0: t_mid - 3000, t1: t_mid + 3000 }, TimeWindow::Range { t0: i64::MIN / 4, t1: i64::MAX / 4 }];
                for window in windows {
                    for interp in [Interp::Nearest, Interp::Bilinear] {
                        for polarity in [Polarity::Split, Polarity::Signed, Polarity::Merged] {
                            for normalize in [Normalize::None, Normalize::MaxAbs, Normalize::MeanStdNonZero] {
                                let bins = 1 + r.below(9) as u16;
                                let cfg = VoxelCfg { bins, interp, polarity, normalize, window };
                                let (dense, rd) = represent(&ev.as_slice(), &Repr::Voxel(cfg)).unwrap();
                                for threads in [1usize, 2, 3, 5, 16] {
                                    let (sp, rs) = represent_voxel_sparse(&ev.as_slice(), &cfg, threads).unwrap();
                                    assert_eq!(rs, rd, "report {cfg:?} n={n} shape={shape} threads={threads}");
                                    assert_eq!(sp.shape, dense.shape);
                                    assert!(sp.indices.windows(2).all(|w| w[0] < w[1]), "indices must be strictly ascending");
                                    let back = sp.to_dense();
                                    assert!(bits(&back.data) == bits(&dense.data), "values {cfg:?} {gw}x{gh} n={n} shape={shape} threads={threads}");
                                    cases += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    eprintln!("{cases} dense/sparse comparisons identical");
}

#[test]
fn sparse_stores_only_active_cells_and_errors_like_dense() {
    let g = Geometry::new(1280, 720);
    let mut ev = EventBatch::new(g);
    for i in 0..1000u32 {
        ev.push((i * 7 % 1280) as u16, (i * 13 % 720) as u16, (i % 2) as u8, i as i64);
    }
    let cfg = VoxelCfg::event_vision_sdk_v0();
    let (sp, rep) = represent_voxel_sparse(&ev.as_slice(), &cfg, 4).unwrap();
    assert_eq!(rep.used, 1000);
    assert!(sp.nnz() <= 1000 && sp.nnz() > 900, "nnz {}", sp.nnz());
    assert_eq!(sp.shape, vec![2, 16, 720, 1280]);
    let [c, b, y, x] = sp.coords(sp.indices[0]).unwrap();
    assert!(c < 2 && b < 16 && y < 720 && x < 1280);
    assert!(represent_voxel_sparse(&ev.as_slice(), &VoxelCfg { bins: 0, ..cfg }, 2).is_err());
    assert!(represent_voxel_sparse(&ev.as_slice(), &VoxelCfg { window: TimeWindow::Range { t0: 5, t1: 5 }, ..cfg }, 2).is_err());
    // more than 2^32 cells is refused, not wrapped
    let huge = EventBatch::new(Geometry::new(65535, 65535));
    assert!(represent_voxel_sparse(&huge.as_slice(), &VoxelCfg { bins: 2, ..cfg }, 2).is_err());
}

/// The dense nearest binning uses 64-bit division when it cannot overflow; it must equal the original 128-bit formula
/// `clamp((t - t0) * bins / max(t1 - t0, 1), 0, bins - 1)`, including at huge spans where the fast path is off.
#[test]
fn nearest_binning_equals_the_i128_formula() {
    let mut r = Rng(42);
    let g = Geometry::new(4, 1);
    for (lo, width) in [(0i64, 1000u64), (-5_000_000_000, 3_000_000_000), (i64::MIN / 2, u64::MAX / 3), (0, 1 << 62)] {
        for bins in [1u16, 2, 3, 16, 255, 65535] {
            let mut ev = EventBatch::new(g);
            for _ in 0..3000 {
                ev.push(r.below(4) as u16, 0, 0, lo + r.below(width.max(1)) as i64);
            }
            let (t0, t1) = (*ev.t().iter().min().unwrap(), *ev.t().iter().max().unwrap());
            let cfg = VoxelCfg { bins, interp: Interp::Nearest, polarity: Polarity::Merged, normalize: Normalize::None, window: TimeWindow::All };
            let (dense, _) = represent(&ev.as_slice(), &Repr::Voxel(cfg)).unwrap();
            let mut want = vec![0f32; bins as usize * 4];
            let span = (t1 - t0).max(1) as i128;
            for i in 0..ev.len() {
                let b = (((ev.t()[i] - t0) as i128 * bins as i128) / span).clamp(0, bins as i128 - 1) as usize;
                want[b * 4 + ev.x()[i] as usize] += 1.0;
            }
            assert!(bits(&dense.data) == bits(&want), "lo={lo} width={width} bins={bins}");
            let (sp, _) = represent_voxel_sparse(&ev.as_slice(), &cfg, 4).unwrap();
            assert!(bits(&sp.to_dense().data) == bits(&want));
        }
    }
}
