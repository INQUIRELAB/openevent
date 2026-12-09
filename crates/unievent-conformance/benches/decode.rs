//! Decode throughput, file in RAM, one core, 1 MiB chunks. EVT 2.1: event-vision-sdk vs genx_rs (same binary, same flags)
//! on synthetic dense (32 events per CD word) and sparse (1 event per word, like real scenes: 1.00-1.01 events
//! per word on hand_wave2 and fan) streams. EVT 2.0 / 3.0: event-vision-sdk on the same events, re-encoded.
//! Throughput unit: events.

use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use std::time::Duration;
use unievent_conformance::gen::{le64, Rng};
use unievent_conformance::genx_ref;
use unievent_core::{AosBatch, CountSink, Each, EventCD, Geometry};
use unievent_stream::{EventBatch, SoaSink};
use unievent_evt::encode::{encode_evt2, encode_evt3};
use unievent_evt::{Decoder, Evt21Decoder, Evt2Decoder, Evt3Decoder};

const WORDS: usize = 2 << 20; // 2 Mi words = 16 MiB of EVT 2.1

/// EVT 2.1 stream: TIME_HIGH every 64 words (advancing 1). CD masks: `Sparse` one random bit, `Dense` all 32 bits,
/// `Partial` each bit set with probability 7/8 (about 28 events per word, so the general bit loop runs).
#[derive(Clone, Copy, PartialEq)]
enum Fill {
    Sparse,
    Dense,
    Partial,
}

fn evt21_stream(fill: Fill) -> (Vec<u8>, u64) {
    let mut r = Rng(42);
    let mut words = Vec::with_capacity(WORDS);
    let mut events = 0u64;
    let mut th = 1000u64;
    for i in 0..WORDS {
        if i % 64 == 0 {
            words.push((0x8u64 << 60) | (th << 32));
            th += 1;
            continue;
        }
        let mask: u32 = match fill {
            Fill::Dense => u32::MAX,
            Fill::Sparse => 1 << r.below(32),
            Fill::Partial => (0..32).fold(0u32, |m, b| m | (((r.below(8) != 0) as u32) << b)) | 1,
        };
        events += mask.count_ones() as u64;
        let x0 = r.below(10) * 32;
        words.push((r.below(2) << 60) | ((i as u64 % 64) << 54) | (x0 << 43) | (r.below(320) << 32) | mask as u64);
    }
    (le64(&words), events)
}

/// The same minimal counting sink for both decoders (popcount per CD word, nothing else).
struct GenxCount(u64);
impl genx_ref::Sink for GenxCount {
    #[inline(always)]
    fn cd_vector(&mut self, _: u16, _: u16, _: i16, _: i64, mask: u32) {
        self.0 += mask.count_ones() as u64;
    }
}
struct UeCount(u64);
impl unievent_core::Sink for UeCount {
    #[inline(always)]
    fn cd_vector(&mut self, _: u16, _: u16, _: u8, _: i64, mask: u32) {
        self.0 += mask.count_ones() as u64;
    }
    fn trigger(&mut self, _: i64, _: u8, _: bool) {}
    fn others(&mut self, _: i64, _: u16, _: u32) {}
    fn clock_epoch(&mut self, _: unievent_core::ClockEpoch, _: i64) {}
    fn flush(&mut self) {}
}

fn evt21(c: &mut Criterion) {
    for fill in [Fill::Sparse, Fill::Dense, Fill::Partial] {
        let (bytes, n) = evt21_stream(fill);
        let mut g = c.benchmark_group(match fill {
            Fill::Sparse => "evt21_sparse",
            Fill::Dense => "evt21_dense",
            Fill::Partial => "evt21_dense_partial",
        });
        g.throughput(Throughput::Elements(n)).measurement_time(Duration::from_secs(4)).sample_size(20);
        g.bench_function(BenchmarkId::new("count", "genx_rs"), |b| {
            b.iter(|| {
                let mut d = genx_ref::Evt21Decoder::new();
                let mut s = GenxCount(0);
                for ch in bytes.chunks(1 << 20) {
                    d.decode(ch, &mut s);
                }
                assert_eq!(s.0, n);
                black_box(s.0)
            })
        });
        g.bench_function(BenchmarkId::new("count", "event-vision-sdk"), |b| {
            b.iter(|| {
                let mut d = Evt21Decoder::new();
                let mut s = UeCount(0);
                for ch in bytes.chunks(1 << 20) {
                    d.decode(ch, &mut s);
                }
                assert_eq!(s.0, n);
                black_box(s.0)
            })
        });
        g.bench_function(BenchmarkId::new("each", "genx_rs"), |b| {
            b.iter(|| {
                let mut d = genx_ref::Evt21Decoder::new();
                let (mut k, mut acc) = (0u64, 0u64);
                for ch in bytes.chunks(1 << 20) {
                    d.decode(ch, &mut genx_ref::Each(|x: u16, y: u16, p: i16, t: i64| {
                        k += 1;
                        acc = acc.wrapping_add(x as u64 ^ (y as u64) << 16 ^ (p as u64) << 32 ^ t as u64);
                    }));
                }
                assert_eq!(k, n);
                black_box(acc)
            })
        });
        g.bench_function(BenchmarkId::new("each", "event-vision-sdk"), |b| {
            b.iter(|| {
                let mut d = Evt21Decoder::new();
                let (mut k, mut acc) = (0u64, 0u64);
                for ch in bytes.chunks(1 << 20) {
                    d.decode(ch, &mut Each(|x: u16, y: u16, p: u8, t: i64| {
                        k += 1;
                        acc = acc.wrapping_add(x as u64 ^ (y as u64) << 16 ^ (p as u64) << 32 ^ t as u64);
                    }));
                }
                assert_eq!(k, n);
                black_box(acc)
            })
        });
        g.bench_function(BenchmarkId::new("aos_batch", "genx_rs"), |b| {
            b.iter(|| {
                let mut d = genx_ref::Evt21Decoder::new();
                let mut acc = 0u64;
                let mut s = genx_ref::Batch::new(|ev: &[genx_ref::EventCD]| acc = acc.wrapping_add(ev.len() as u64 + ev[ev.len() - 1].t as u64));
                for ch in bytes.chunks(1 << 20) {
                    d.decode(ch, &mut s);
                }
                black_box(acc)
            })
        });
        g.bench_function(BenchmarkId::new("aos_batch", "event-vision-sdk"), |b| {
            b.iter(|| {
                let mut d = Evt21Decoder::new();
                let mut acc = 0u64;
                let mut s = AosBatch::new(|ev: &[EventCD]| acc = acc.wrapping_add(ev.len() as u64 + ev[ev.len() - 1].t as u64));
                for ch in bytes.chunks(1 << 20) {
                    d.decode(ch, &mut s);
                }
                black_box(acc)
            })
        });
        let mut batch = EventBatch::with_capacity(Geometry::new(320, 320), n as usize + 64);
        g.bench_function(BenchmarkId::new("soa_columns", "event-vision-sdk"), |b| {
            b.iter(|| {
                batch.clear();
                let mut d = Evt21Decoder::new();
                let mut s = SoaSink::new(&mut batch);
                for ch in bytes.chunks(1 << 20) {
                    d.decode(ch, &mut s);
                }
                assert_eq!(batch.len() as u64, n);
                black_box(batch.t()[batch.len() - 1])
            })
        });
        g.finish();
    }
}

fn evt2_evt3(c: &mut Criterion) {
    // The same event stream encoded as EVT 2.0 and EVT 3.0. Sparse: random pixels; dense: full 32-pixel runs.
    for dense in [false, true] {
        let gm = Geometry::new(1280, 720);
        let mut r = Rng(7);
        let mut ev = EventBatch::new(gm);
        let mut t = 0i64;
        while ev.len() < 4_000_000 {
            t += r.below(3) as i64;
            let y = r.below(720) as u16;
            let p = r.below(2) as u8;
            if dense {
                let x0 = r.below(40) as u16 * 32;
                for i in 0..32 {
                    ev.push(x0 + i, y, p, t);
                }
            } else {
                ev.push(r.below(1280) as u16, y, p, t);
            }
        }
        let n = ev.len() as u64;
        let b2 = encode_evt2(&ev.as_slice()).unwrap();
        let b3 = encode_evt3(&ev.as_slice()).unwrap();
        let mut g = c.benchmark_group(if dense { "evt2_evt3_dense" } else { "evt2_evt3_sparse" });
        g.throughput(Throughput::Elements(n)).measurement_time(Duration::from_secs(4)).sample_size(20);
        g.bench_function("evt2_count", |b| {
            b.iter(|| {
                let mut d = Evt2Decoder::new();
                let mut s = CountSink::default();
                for ch in b2.chunks(1 << 20) {
                    d.decode(ch, &mut s);
                }
                assert_eq!(s.events, n);
                black_box(s.events)
            })
        });
        g.bench_function("evt3_count", |b| {
            b.iter(|| {
                let mut d = Evt3Decoder::new(gm);
                let mut s = CountSink::default();
                for ch in b3.chunks(1 << 20) {
                    d.decode(ch, &mut s);
                }
                assert_eq!(s.events, n);
                black_box(s.events)
            })
        });
        let mut batch = EventBatch::with_capacity(gm, n as usize + 64);
        for (name, bytes, is3) in [("evt2_soa", &b2, false), ("evt3_soa", &b3, true)] {
            g.bench_function(name, |b| {
                b.iter(|| {
                    batch.clear();
                    let mut s = SoaSink::new(&mut batch);
                    if is3 {
                        let mut d = Evt3Decoder::new(gm);
                        for ch in bytes.chunks(1 << 20) {
                            d.decode(ch, &mut s);
                        }
                    } else {
                        let mut d = Evt2Decoder::new();
                        for ch in bytes.chunks(1 << 20) {
                            d.decode(ch, &mut s);
                        }
                    }
                    assert_eq!(batch.len() as u64, n);
                    black_box(batch.t()[batch.len() - 1])
                })
            });
        }
        g.finish();
    }
}

criterion_group!(benches, evt21, evt2_evt3);
criterion_main!(benches);
