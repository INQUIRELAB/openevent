//! File-mode cost of the live path at test-pattern density, no camera: SYNTHETIC data shaped like test pattern 2
//! (genx_rs_bench `synthetic_dense`: TIME_HIGH every 192 words, random 16-of-32 masks; 190.78 M ev/s over 12.0 M
//! words/s), cut into frames of 1..=48 k words (48 k = one 4 ms window), decoded through `Capture` into three sinks.
//! Prints ns/event and the share of one core it would take at 190.8 M ev/s (decode and sink only: no DMA sync,
//! no ioctls). usage: dense_replay [MB=96] [reps=5] [chunk events]
use std::time::Instant;
use unievent_capture::replay::ReplaySource;
use unievent_capture::{BatchSink, Capture};
use unievent_core::CountSink;
use unievent_stream::{EventBatch, SoaSink};

fn synthetic_dense(bytes: usize) -> Vec<u8> {
    let mut s = 0x9E37_79B9_7F4A_7C15u64;
    let mut out = Vec::with_capacity(bytes);
    let mut i = 0u64;
    while out.len() < bytes {
        let w = if i % 192 == 0 {
            (0x8u64 << 60) | ((i / 768) << 32)
        } else {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let r = s;
            let ts6 = (i % 768) * 64 / 768;
            ((r >> 63) << 60) | (ts6 << 54) | (((r >> 40) % 10 * 32) << 43) | (((r >> 20) % 320) << 32) | (r & 0xFFFF_FFFF)
        };
        out.extend_from_slice(&w.to_le_bytes());
        i += 1;
    }
    out
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let mb: usize = a.get(1).and_then(|v| v.parse().ok()).unwrap_or(96);
    let reps: usize = a.get(2).and_then(|v| v.parse().ok()).unwrap_or(5);
    let chunk: usize = a.get(3).and_then(|v| v.parse().ok()).unwrap_or(unievent_capture::DEFAULT_CHUNK);
    let data = synthetic_dense(mb * 1_000_000);
    for name in ["count", "batch_chunk", "batch_whole_frame"] {
        let mut best = f64::MAX;
        let mut n_ev = 0u64;
        for _ in 0..reps {
            // frames of 1..=48 k words (48 k words = one 4 ms window at the test pattern)
            let mut cap = Capture::new(ReplaySource::new(&data, 1, 48_000));
            let mut n = 0u64;
            let t0 = Instant::now();
            match name {
                "count" => {
                    let mut s = CountSink::default();
                    while cap.step(&mut s, &mut |_| {}).unwrap().is_some() {}
                    n = s.events;
                }
                "batch_chunk" => {
                    let mut s = BatchSink::new(chunk, |b: &EventBatch| {
                        std::hint::black_box(b);
                        n += b.len() as u64;
                    });
                    while cap.step(&mut s, &mut |_| {}).unwrap().is_some() {}
                }
                _ => {
                    let mut b = EventBatch::with_capacity(unievent_capture::GENX320, 1 << 20);
                    loop {
                        b.clear();
                        if cap.step(&mut SoaSink::new(&mut b), &mut |_| {}).unwrap().is_none() {
                            break;
                        }
                        std::hint::black_box(&b);
                        n += b.len() as u64;
                    }
                }
            }
            best = best.min(t0.elapsed().as_secs_f64());
            n_ev = n;
            assert!(cap.ledger().0.is_clean(), "{}", cap.ledger().0.to_json());
        }
        let ns = best * 1e9 / n_ev as f64;
        println!("SYNTHETIC sink={name} chunk={chunk} events={n_ev} best_s={best:.4} ns_per_event={ns:.3} M_ev_s={:.1} core_share_at_190.8M={:.1}%", n_ev as f64 / best / 1e6, ns * 190.8e6 / 1e9 * 100.0);
    }
}
