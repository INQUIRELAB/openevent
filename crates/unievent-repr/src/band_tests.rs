use super::*;
use unievent_core::Geometry;
use unievent_stream::EventBatch;

fn events(n: usize, w: u16, h: u16, seed: u64) -> EventBatch {
    let mut b = EventBatch::new(Geometry::new(w, h));
    let mut r = seed;
    for i in 0..n {
        r ^= r << 13;
        r ^= r >> 7;
        r ^= r << 17;
        let x = (r % (w as u64 + 6)) as u16;
        let y = if i % 5 == 0 { (i % 3) as u16 } else { ((r >> 20) % (h as u64 + 4)) as u16 };
        b.push(x, y, ((r >> 40) % 4) as u8, ((r >> 8) % 90_001) as i64 - 20_000);
    }
    b
}

fn sorted(n: usize, w: u16, h: u16, seed: u64) -> EventBatch {
    let mut b = EventBatch::new(Geometry::new(w, h));
    let mut r = seed;
    for i in 0..n {
        r ^= r << 13;
        r ^= r >> 7;
        r ^= r << 17;
        let x = (r % (w as u64 + 6)) as u16;
        let y = if i % 11 == 0 { ((r >> 20) % (h as u64 + 4)) as u16 } else { ((i / 40) % h as usize) as u16 };
        b.push(x, y, ((r >> 40) % 4) as u8, (i as i64 * 90_001) / n as i64 - 20_000);
    }
    b
}

fn bits(t: &Tensor) -> (Vec<usize>, Vec<u32>) {
    (t.shape.clone(), t.data.iter().map(|v| v.to_bits()).collect())
}

fn voxel_cfgs() -> Vec<VoxelCfg> {
    let mut v = Vec::new();
    for bins in [1u16, 5, 9] {
        for interp in [Interp::Nearest, Interp::Bilinear] {
            for polarity in [Polarity::Signed, Polarity::Split, Polarity::Merged] {
                for normalize in [Normalize::None, Normalize::MaxAbs] {
                    for window in [TimeWindow::All, TimeWindow::Range { t0: -5_000, t1: 40_000 }] {
                        v.push(VoxelCfg { bins, interp, polarity, normalize, window });
                    }
                }
            }
        }
    }
    v
}

fn surface_cfgs() -> Vec<TimeSurfaceCfg> {
    let mut v = Vec::new();
    for polarity in [Polarity::Split, Polarity::Merged] {
        for decay in [Decay::Exponential, Decay::Linear] {
            for t_ref in [TimeRef::LastEvent, TimeRef::At(30_000)] {
                for window in [TimeWindow::All, TimeWindow::Range { t0: 0, t1: 50_000 }] {
                    v.push(TimeSurfaceCfg { tau_us: 7_500.0, t_ref, decay, polarity, window });
                }
            }
        }
    }
    v
}

#[test]
fn banded_voxel_matches_serial_bits_at_every_thread_count() {
    for (n, w, h) in [(0usize, 16u16, 9u16), (50, 16, 9), (120_000, 61, 47), (70_000, 33, 1)] {
        let b = events(n, w, h, 0x2545_f491_4f6c_dd1d ^ n as u64);
        let ev = b.as_slice();
        for c in voxel_cfgs() {
            let mut want = Tensor { shape: Vec::new(), data: Vec::new() };
            let wr = voxel_serial(&ev, &c, &mut want).unwrap();
            for threads in [1usize, 2, 3, 7, 16] {
                let mut got = Tensor { shape: Vec::new(), data: vec![9.0; 3] };
                let gr = if c.interp == Interp::Nearest && n <= EXACT_F32 { band::voxel_banded::<f32>(&ev, &c, &mut got, threads) } else { band::voxel_banded::<f64>(&ev, &c, &mut got, threads) }.unwrap();
                assert_eq!(gr, wr, "report n={n} {c:?} threads={threads}");
                assert!(bits(&got) == bits(&want), "cells n={n} {c:?} threads={threads}");
            }
        }
    }
}

#[test]
fn tiled_voxel_matches_serial_bits_across_many_tiles() {
    for (n, w, h) in [(90_000usize, 640u16, 120u16), (40_000, 1280, 9), (20_000, 4000, 3)] {
        let b = events(n, w, h, 0x5851_f42d_4c95_7f2d ^ n as u64);
        let ev = b.as_slice();
        for c in voxel_cfgs() {
            let mut want = Tensor { shape: Vec::new(), data: Vec::new() };
            let wr = voxel_serial(&ev, &c, &mut want).unwrap();
            let mut got = Tensor { shape: Vec::new(), data: vec![9.0; 3] };
            let gr = if c.interp == Interp::Nearest && n <= EXACT_F32 { band::voxel_tiled::<f32>(&ev, &c, &mut got) } else { band::voxel_tiled::<f64>(&ev, &c, &mut got) }.unwrap();
            let Some(gr) = gr else {
                assert!(w as usize * VoxelPlan::channels(&c) * c.bins as usize > 56 << 10, "tiling refused n={n} {c:?}");
                continue;
            };
            assert_eq!(gr, wr, "report n={n} {c:?}");
            assert!(bits(&got) == bits(&want), "cells n={n} {c:?}");
        }
    }
}

#[test]
fn banded_surface_matches_serial_bits_at_every_thread_count() {
    for (n, w, h) in [(0usize, 16u16, 9u16), (50, 16, 9), (120_000, 61, 47), (70_000, 33, 1)] {
        let b = events(n, w, h, 0x9e37_79b9_7f4a_7c15 ^ n as u64);
        let ev = b.as_slice();
        for c in surface_cfgs() {
            let ch = surface_channels(&c).unwrap();
            let mut want = Tensor { shape: Vec::new(), data: Vec::new() };
            let wr = time_surface_serial(&ev, &c, &mut want).unwrap();
            for threads in [1usize, 2, 3, 7, 16] {
                let mut got = Tensor { shape: Vec::new(), data: vec![9.0; 3] };
                let gr = band::surface_banded(&ev, &c, ch, &mut got, threads).unwrap();
                assert_eq!(gr, wr, "report n={n} {c:?} threads={threads}");
                assert!(bits(&got) == bits(&want), "cells n={n} {c:?} threads={threads}");
            }
        }
    }
}

#[test]
fn banded_split_keeps_event_order_inside_each_band() {
    let b = events(200_000, 64, 40, 7);
    let ev = b.as_slice();
    let sp = band::split(&ev, 8);
    let oog = (0..ev.t.len()).filter(|&i| ev.x[i] >= 64 || ev.y[i] >= 40).count() as u64;
    assert_eq!(sp.oog, oog);
    assert!(sp.bands.len() >= 2);
    assert!(sp.idx.windows(2).all(|p| p[0] != p[1]));
    let mut seen = 0usize;
    for (k, &(lo, hi)) in sp.bands.iter().enumerate() {
        let part = &sp.idx[sp.starts[k]..sp.starts[k + 1]];
        assert!(part.windows(2).all(|p| p[0] < p[1]));
        assert!(part.iter().all(|&i| { let y = ev.y[i as usize] as usize; (lo..hi).contains(&y) && (ev.x[i as usize] as usize) < 64 }));
        seen += part.len();
    }
    assert_eq!(seen as u64 + oog, ev.t.len() as u64);
    sp.give();
}

#[test]
fn cache_banded_voxel_and_surface_match_serial_bits() {
    let b = events(200_000, 1280, 720, 0x51_7cc1_b727_220a);
    let ev = b.as_slice();
    assert!(band::cache_bands(ev.t.len(), 720, 5 * 1280 * 720 * 8) > 8);
    for c in voxel_cfgs().into_iter().filter(|c| c.bins == 5 && c.normalize == Normalize::None) {
        let mut want = Tensor { shape: Vec::new(), data: Vec::new() };
        let wr = voxel_serial(&ev, &c, &mut want).unwrap();
        for threads in [1usize, 4] {
            let mut got = Tensor { shape: Vec::new(), data: Vec::new() };
            let gr = if c.interp == Interp::Nearest { band::voxel_banded::<f32>(&ev, &c, &mut got, threads) } else { band::voxel_banded::<f64>(&ev, &c, &mut got, threads) }.unwrap();
            assert_eq!(gr, wr, "report {c:?} threads={threads}");
            assert!(bits(&got) == bits(&want), "cells {c:?} threads={threads}");
        }
    }
    for c in surface_cfgs() {
        let ch = surface_channels(&c).unwrap();
        let mut want = Tensor { shape: Vec::new(), data: Vec::new() };
        let wr = time_surface_serial(&ev, &c, &mut want).unwrap();
        for threads in [1usize, 4] {
            let mut got = Tensor { shape: Vec::new(), data: Vec::new() };
            let gr = band::surface_banded(&ev, &c, ch, &mut got, threads).unwrap();
            assert_eq!(gr, wr, "report {c:?} threads={threads}");
            assert!(bits(&got) == bits(&want), "cells {c:?} threads={threads}");
        }
    }
}

#[test]
fn packed_split_keeps_event_order_inside_each_band() {
    let b = events(200_000, 64, 40, 11);
    let ev = b.as_slice();
    for threads in [1usize, 3] {
        let sp = band::split_for(&ev, threads, 9, true);
        assert!(sp.packed && sp.bands.len() >= 8);
        let mut want: Vec<Vec<(u16, u16, i64, u8)>> = vec![Vec::new(); sp.bands.len()];
        for i in 0..ev.t.len() {
            if (ev.x[i] as usize) < 64 && (ev.y[i] as usize) < 40 {
                let k = sp.bands.iter().position(|&(lo, hi)| (lo..hi).contains(&(ev.y[i] as usize))).unwrap();
                want[k].push((ev.x[i], ev.y[i], ev.t[i], ev.p[i]));
            }
        }
        for (k, wk) in want.iter().enumerate() {
            let got: Vec<_> = sp.recs[sp.starts[k]..sp.starts[k + 1]].iter().map(|r| (r.x, r.y, r.t, r.p)).collect();
            assert_eq!(&got, wk);
        }
        sp.give();
    }
}

#[test]
fn scatter_voxel_matches_serial_bits_on_sorted_and_unsorted_events() {
    for (n, w, h) in [(90_000usize, 640u16, 120u16), (40_000, 1280, 9), (5, 16, 9)] {
        for b in [sorted(n, w, h, 0x9e37_79b9_7f4a_7c15 ^ n as u64), events(n, w, h, 0x9e37_79b9_7f4a_7c15 ^ n as u64)] {
        let ev = b.as_slice();
        for c in voxel_cfgs().into_iter().filter(|c| c.interp == Interp::Bilinear) {
            let mut want = Tensor { shape: Vec::new(), data: Vec::new() };
            let wr = voxel_serial(&ev, &c, &mut want).unwrap();
            let mut got = Tensor { shape: Vec::new(), data: vec![9.0; 3] };
            let gr = band::voxel_swc::<f64>(&ev, &c, &mut got).unwrap().expect("bilinear events take the scatter path");
            assert_eq!(gr, wr, "report n={n} {c:?}");
            assert!(bits(&got) == bits(&want), "cells n={n} {c:?}");
        }
        }
    }
}

#[test]
fn quarter_pair_matches_serial_bits() {
    for (n, w, h) in [(20_000usize, 320u16, 180u16), (60_000, 1280, 720)] {
        let mut b = EventBatch::new(Geometry::new(w, h));
        let mut r = 0x3141_5926_5358_9793u64 ^ n as u64;
        for i in 0..n {
            r = r.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            b.push(((r >> 16) % w as u64) as u16, ((r >> 32) % h as u64) as u16, ((r >> 48) % 4) as u8, (i as i64 * 90_001) / n as i64 - 20_000);
        }
        let ev = b.as_slice();
        for bins in [2u16, 5, 9] {
            for polarity in [Polarity::Signed, Polarity::Merged] {
                for normalize in [Normalize::None, Normalize::MaxAbs] {
                    let c = VoxelCfg { bins, interp: Interp::Bilinear, polarity, normalize, window: TimeWindow::All };
                    let mut want = Tensor { shape: Vec::new(), data: Vec::new() };
                    let wr = voxel_serial(&ev, &c, &mut want).unwrap();
                    let mut got = Tensor { shape: Vec::new(), data: vec![7.0; 5] };
                    let gr = band::voxel_quarter_pair(&ev, &c, &mut got).unwrap().expect("sorted in-bounds bilinear takes quarter_pair");
                    assert_eq!(gr, wr, "report n={n} {c:?}");
                    assert!(bits(&got) == bits(&want), "cells n={n} {c:?}");
                }
            }
        }
    }
}
