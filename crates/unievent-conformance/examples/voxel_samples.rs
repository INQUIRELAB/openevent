//! Sparse vs dense voxel grids on the six official Prophesee samples: bit-for-bit equality check and a timing table.
//!   cargo run --release -p unievent-conformance --example voxel_samples [REPS] [DATA_DIR] [MAX_EVENTS]
//! Per sample and configuration it times the dense grid and the sparse grid with 1, 4 and 16 workers (median of REPS,
//! default 7) on the first MAX_EVENTS events of the recording (default 1,220,000, the size of a 50 ms slice in the EventCV
//! paper; 0 = the whole recording), asserts the densified sparse result equals the dense tensor bit for bit, and prints one row.

use std::time::Instant;
use unievent_raw::RawReader;
use unievent_repr::{represent_into, represent_voxel_sparse, Repr, Tensor, VoxelCfg};

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn main() {
    let reps: usize = std::env::args().nth(1).and_then(|v| v.parse().ok()).unwrap_or(7);
    let dir = std::env::args().nth(2).expect("usage: voxel_samples <reps> <openeb data dir> [max events]");
    let max_events: usize = std::env::args().nth(3).and_then(|v| v.parse().ok()).unwrap_or(1_220_000);
    let cfgs = [("v0 nearest16 split", VoxelCfg::event_vision_sdk_v0()), ("bilinear5 signed", VoxelCfg::default())];
    println!("{:<18} {:>11} {:<19} {:>9} | {:>9} {:>9} {:>9} {:>9} | {:>10} {:>9} {:>6}", "sample", "events", "config", "dense MB", "dense ms", "sp T=1", "sp T=4", "sp T=16", "nnz", "speedup16", "equal");
    let mut all_equal = true;
    for name in ["sparklers", "200_jets_at_200hz", "80_balls", "hand_spinner", "pedestrians", "laser"] {
        let path = format!("{dir}/{name}.raw");
        let (batch, _) = RawReader::open(&path).unwrap().read_all().unwrap();
        let ev = if max_events == 0 { batch.as_slice() } else { batch.as_slice().range(0, batch.len().min(max_events)) };
        for (label, cfg) in &cfgs {
            let mut dense = Tensor::default();
            let mut td = Vec::new();
            for _ in 0..reps {
                let t = Instant::now();
                represent_into(&ev, &Repr::Voxel(*cfg), &mut dense).unwrap();
                td.push(t.elapsed().as_secs_f64() * 1e3);
            }
            let mut ts = [0.0f64; 3];
            let mut nnz = 0;
            let mut equal = true;
            for (k, threads) in [1usize, 4, 16].into_iter().enumerate() {
                let mut v = Vec::new();
                for rep in 0..reps {
                    let t = Instant::now();
                    let (sp, rep_s) = represent_voxel_sparse(&ev, cfg, threads).unwrap();
                    v.push(t.elapsed().as_secs_f64() * 1e3);
                    if rep == 0 {
                        nnz = sp.nnz();
                        let back = sp.to_dense();
                        equal &= back.shape == dense.shape && back.data.iter().zip(&dense.data).all(|(a, b)| a.to_bits() == b.to_bits());
                        let rd = represent_into(&ev, &Repr::Voxel(*cfg), &mut Tensor::default()).unwrap();
                        equal &= rd == rep_s;
                    }
                }
                ts[k] = median(v);
            }
            all_equal &= equal;
            let d = median(td);
            println!(
                "{:<18} {:>11} {:<19} {:>9.1} | {:>9.2} {:>9.2} {:>9.2} {:>9.2} | {:>10} {:>8.1}x {:>6}",
                name,
                ev.len(),
                label,
                dense.data.len() as f64 * 4.0 / 1e6,
                d,
                ts[0],
                ts[1],
                ts[2],
                nnz,
                d / ts[2],
                if equal { "yes" } else { "NO" }
            );
        }
    }
    println!("sparse == dense bit for bit on all samples and configurations: {all_equal}");
    assert!(all_equal);
}
