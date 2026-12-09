use std::path::PathBuf;

use unievent_backend_video::{Params, Simulator};
use unievent_core::EventCD;
use unievent_sim_gpu::{GpuSimulator, Window};

const W: u16 = 97;
const H: u16 = 61;

fn frames() -> Vec<Vec<u8>> {
    (0..12)
        .map(|k| {
            (0..H as usize * W as usize)
                .map(|i| {
                    let (x, y) = ((i % W as usize) as f64, (i / W as usize) as f64);
                    (127.0 + 120.0 * ((x * 0.21 + y * 0.13 - k as f64 * 0.9).sin())) as u8
                })
                .collect()
        })
        .collect()
}

fn nvrtc() -> Vec<PathBuf> {
    std::env::var("SIM_GPU_NVRTC").map(|s| vec![PathBuf::from(s)]).unwrap_or_default()
}

fn gpu(p: Params) -> Option<GpuSimulator> {
    match GpuSimulator::new(0, W, H, p, &nvrtc()) {
        Ok(s) => Some(s),
        Err(e) if std::env::var("SIM_GPU_REQUIRE").is_ok() => panic!("{e}"),
        Err(e) => {
            eprintln!("skipped, no GPU: {e}");
            None
        }
    }
}

fn run_batched(p: Params, batch: usize) -> (Vec<EventCD>, Vec<EventCD>, bool) {
    let Some(mut g) = gpu(p) else { return (Vec::new(), Vec::new(), true) };
    let mut c = Simulator::new(W, H, p).unwrap();
    let (mut a, mut b): (Vec<EventCD>, Vec<EventCD>) = (Vec::new(), Vec::new());
    let fr = frames();
    let ts: Vec<i64> = (0..fr.len() as i64).map(|k| k * 33_333).collect();
    for (k, f) in fr.iter().enumerate() {
        c.push(ts[k], f, &mut a).unwrap();
    }
    for (tc, fc) in ts.chunks(batch).zip(fr.chunks(batch)) {
        g.push_batch(tc, &fc.concat(), &mut b).unwrap();
    }
    assert!(a.len() > 1000, "too few events to test: {}", a.len());
    let (cs, gs) = (c.stats(), g.stats().unwrap());
    let same_stats = (cs.on, cs.off, cs.refractory_dropped, cs.leak, cs.shot) == (gs.on, gs.off, gs.refractory_dropped, gs.leak, gs.shot);
    eprintln!("stats cpu {cs:?} gpu {gs:?}");
    (a, b, same_stats)
}

fn run(p: Params) {
    for batch in [1, 5] {
        let (a, b, same) = run_batched(p, batch);
        if a.is_empty() {
            return;
        }
        assert_eq!(a.len(), b.len());
        assert!(a == b, "event lists differ");
        assert!(same, "stats differ");
    }
}

#[test]
fn shot_noise_matches_cpu() {
    run(Params { shot_noise_rate_hz: 5.0, ..Params::clean() });
    run(Params { shot_noise_rate_hz: 5.0, v2e_slots: true, ..Params::clean() });
}

#[test]
fn leak_noise_matches_cpu() {
    run(Params { leak_rate_hz: 2.0, leak_jitter: 0.1, rate_cov_decades: 0.1, ..Params::clean() });
    run(Params { leak_rate_hz: 2.0, leak_jitter: 0.1, rate_cov_decades: 0.1, v2e_slots: true, ..Params::clean() });
}

#[test]
fn esim_default_matches_cpu() {
    run(Params::default());
}

#[test]
fn esim_interpolated_matches_cpu() {
    run(Params { interpolate: 3, ..Params::default() });
}

#[test]
fn v2e_slots_matches_cpu() {
    run(Params { v2e_slots: true, ..Params::default() });
}

#[test]
fn v2e_slots_interpolated_clean_matches_cpu() {
    run(Params { v2e_slots: true, interpolate: 2, ..Params::clean() });
}

#[test]
fn tensor_fill_counts_every_event() {
    for v2e in [false, true] {
        let p = Params { v2e_slots: v2e, ..Params::default() };
        let (Some(mut g), Some(mut e)) = (gpu(p), gpu(p)) else { return };
        let fr = frames();
        let bins = 8u32;
        g.set_window(Some(Window { t_begin: 0, bin_us: 50_000, bins })).unwrap();
        let mut ev = Vec::new();
        for (k, f) in fr.iter().enumerate() {
            let t = k as i64 * 33_333;
            g.push_frames(&[t], f).unwrap();
            e.push(t, f, &mut ev).unwrap();
        }
        let tens = g.tensor().unwrap();
        let n = W as usize * H as usize;
        let mut want = vec![0f32; bins as usize * 2 * n];
        for x in &ev {
            let b = (x.t / 50_000) as usize;
            if b < bins as usize {
                want[(b * 2 + x.p as usize) * n + x.y as usize * W as usize + x.x as usize] += 1.0;
            }
        }
        assert!(tens == want, "tensor differs from binned events");
    }
}

#[test]
fn rejects_bad_frames() {
    let Some(mut g) = gpu(Params::default()) else { return };
    let mut ev = Vec::new();
    assert!(g.push(0, &[0u8; 3], &mut ev).is_err());
    g.push(10, &vec![0u8; W as usize * H as usize], &mut ev).unwrap();
    assert!(g.push(10, &vec![0u8; W as usize * H as usize], &mut ev).is_err());
    assert!(g.set_window(Some(Window { t_begin: 0, bin_us: 0, bins: 1 })).is_err());
    assert!(g.events_ptr().1 == 0);
}
