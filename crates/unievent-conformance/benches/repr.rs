//! Representation throughput on 1,220,000 synthetic events at 1280x720 over 50 ms (the event count of the
//! EventCV paper's voxel slice; synthetic data and a different machine, so a scale marker only).

use criterion::{black_box, criterion_group, criterion_main, Criterion, Throughput};
use std::time::Duration;
use unievent_conformance::gen::Rng;
use unievent_core::Geometry;
use unievent_stream::EventBatch;
use unievent_repr::{represent_into, represent_voxel_sparse, EventCountCfg, Repr, Tensor, TimeSurfaceCfg, VoxelCfg};

fn bench(c: &mut Criterion) {
    let g = Geometry::new(1280, 720);
    let mut r = Rng(3);
    let n = 1_220_000;
    let mut ev = EventBatch::with_capacity(g, n);
    for i in 0..n {
        ev.push(r.below(1280) as u16, r.below(720) as u16, r.below(2) as u8, (i as i64 * 50_000) / n as i64);
    }
    let s = ev.as_slice();
    let mut grp = c.benchmark_group("repr_1.22M_1280x720");
    grp.throughput(Throughput::Elements(n as u64)).measurement_time(Duration::from_secs(4)).sample_size(20);
    let cases = [
        ("event_count_signed_v0", Repr::EventCount(EventCountCfg::event_vision_sdk_v0())),
        ("time_surface_v0", Repr::TimeSurface(TimeSurfaceCfg::event_vision_sdk_v0())),
        ("voxel_v0_nearest16_split", Repr::Voxel(VoxelCfg::event_vision_sdk_v0())),
        ("voxel_bilinear5_signed", Repr::Voxel(VoxelCfg::default())),
    ];
    for (name, repr) in cases {
        let mut out = Tensor::default();
        grp.bench_function(name, |b| {
            b.iter(|| {
                let rep = represent_into(&s, &repr, &mut out).unwrap();
                black_box((rep.used, out.data[0]))
            })
        });
    }
    // Sparse voxel grids (bit-identical to the dense ones above), per worker count.
    for (name, cfg) in [("voxel_v0_nearest16_split", VoxelCfg::event_vision_sdk_v0()), ("voxel_bilinear5_signed", VoxelCfg::default())] {
        for threads in [1usize, 2, 4, 8, 16] {
            grp.bench_function(format!("{name}_SPARSE_t{threads}"), |b| {
                b.iter(|| {
                    let (sp, rep) = represent_voxel_sparse(&s, &cfg, threads).unwrap();
                    black_box((rep.used, sp.nnz()))
                })
            });
        }
    }
    grp.finish();
}

criterion_group!(benches, bench);
criterion_main!(benches);
