use std::hint::black_box;
use std::time::Instant;
use unievent_core::sink::AosBatch;
use unievent_core::EventCD;
use unievent_evt::{AnyDecoder, Decoder, TimeBase};
use unievent_raw::dat::DatReader;
use unievent_raw::{RawHeader, RawReader};

const MIN_SECS: f64 = 0.1;

fn reference(words: &[u32], buf: &mut Vec<u64>) -> u64 {
    let (mut th, mut acc) = (0u64, 0u64);
    buf.clear();
    for &w in words {
        match w >> 28 {
            0 | 1 => {
                let t = th | ((w >> 22) & 0x3f) as u64;
                buf.push(t << 32 | (((w >> 11) & 0x7ff) as u64) << 16 | (w & 0x7ff) as u64 | ((w >> 28) as u64) << 15);
                if buf.len() == buf.capacity() {
                    acc = buf.iter().fold(acc, |a, &e| a.wrapping_add(e));
                    buf.clear();
                }
            }
            8 => th = ((w & 0x0fff_ffff) as u64) << 6,
            _ => acc = acc.wrapping_add(w as u64),
        }
    }
    buf.iter().fold(acc, |a, &e| a.wrapping_add(e))
}

fn reference_on(words: &[u32], threads: usize) -> u64 {
    let part = words.len().div_ceil(threads).max(1);
    std::thread::scope(|s| {
        let hs: Vec<_> = words.chunks(part).map(|c| s.spawn(move || reference(c, &mut Vec::with_capacity(c.len())))).collect();
        hs.into_iter().fold(0u64, |a, h| a.wrapping_add(h.join().expect("reference thread")))
    })
}

fn aos_count<'a>(n: &'a mut u64, sum: &'a mut i64) -> AosBatch<impl FnMut(&[EventCD]) + 'a> {
    AosBatch::new(move |ev: &[EventCD]| {
        *n += ev.len() as u64;
        *sum = ev.iter().fold(*sum, |a, e| a.wrapping_add(e.t));
    })
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Raw,
    Dat,
}

fn whole(kind: Kind, path: &str, workers: usize) -> u64 {
    let len = match kind {
        Kind::Raw => RawReader::open_with(path, TimeBase::FirstTimeHigh).expect("open").with_workers(workers).read_all().expect("read_all").0.len(),
        Kind::Dat => DatReader::open(path).expect("open").with_workers(workers).read_all().expect("read_all").0.len(),
    };
    len as u64
}

fn chunks(kind: Kind, path: &str) -> u64 {
    let (mut n, mut sum) = (0u64, 0i64);
    {
        let mut sink = aos_count(&mut n, &mut sum);
        match kind {
            Kind::Raw => {
                let mut r = RawReader::open_with(path, TimeBase::FirstTimeHigh).expect("open");
                while r.next_chunk(&mut sink).expect("next_chunk") {}
            }
            Kind::Dat => {
                let mut r = DatReader::open(path).expect("open");
                while r.next_chunk(&mut sink).expect("next_chunk") {}
            }
        }
    }
    black_box(sum);
    n
}

fn payload(bytes: &[u8]) -> u64 {
    let mut rd = bytes;
    let header = RawHeader::read(&mut rd).expect("header");
    let spec = header.format_spec().expect("format");
    let body = &bytes[header.header_bytes as usize..];
    let (mut n, mut sum) = (0u64, 0i64);
    {
        let mut sink = aos_count(&mut n, &mut sum);
        let mut d = AnyDecoder::new(spec.format, spec.geometry, spec.word_order, TimeBase::FirstTimeHigh);
        for c in body.chunks(1 << 20) {
            d.decode(c, &mut sink);
        }
        d.finish(&mut sink);
    }
    black_box(sum);
    n
}

fn per_iter(f: &mut dyn FnMut() -> u64, reps: usize) -> (f64, u64) {
    let t0 = Instant::now();
    let mut n = 0;
    for _ in 0..reps {
        n = black_box(f());
    }
    (t0.elapsed().as_secs_f64() / reps as f64, n)
}

fn reps_for(f: &mut dyn FnMut() -> u64) -> usize {
    per_iter(f, 1);
    let (t, _) = per_iter(f, 1);
    ((MIN_SECS / t.max(1e-9)).ceil() as usize).clamp(1, 100_000)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let usage = "usage: unievent-perf --rounds N --threads T NAME=FILE...";
    let mut it = args.iter();
    let (mut rounds, mut threads, mut files) = (5usize, 4usize, Vec::new());
    while let Some(a) = it.next() {
        match a.as_str() {
            "--rounds" => rounds = it.next().and_then(|v| v.parse().ok()).expect(usage),
            "--threads" => threads = it.next().and_then(|v| v.parse().ok()).expect(usage),
            f => files.push(f.split_once('=').map(|(n, p)| (n.to_string(), p.to_string())).expect(usage)),
        }
    }
    for (name, path) in &files {
        let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{path}: {e}"));
        let kind = if path.ends_with(".dat") { Kind::Dat } else { Kind::Raw };
        let words: Vec<u32> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        let mut rbuf = Vec::with_capacity(4096);
        let mut refs: [Box<dyn FnMut() -> u64 + '_>; 3] = [
            Box::new(|| reference(&words, &mut rbuf)),
            Box::new(|| reference_on(&words, 1)),
            Box::new(|| reference_on(&words, threads)),
        ];
        let mut paths: Vec<(&str, usize, Box<dyn FnMut() -> u64 + '_>)> = vec![
            ("native_whole", 1, Box::new(|| whole(kind, path, 1))),
            ("native_chunks", 0, Box::new(|| chunks(kind, path))),
        ];
        if kind == Kind::Raw {
            paths.push(("payload_chunks", 0, Box::new(|| payload(&bytes))));
        }
        paths.push(("multi_whole", 2, Box::new(|| whole(kind, path, threads))));
        let kr: Vec<usize> = refs.iter_mut().map(|f| reps_for(f.as_mut())).collect();
        let ks: Vec<usize> = paths.iter_mut().map(|(_, _, f)| reps_for(f.as_mut())).collect();
        for round in 0..rounds {
            for ((label, r, f), &k) in paths.iter_mut().zip(&ks) {
                let (rf, kr) = (refs[*r].as_mut(), kr[*r]);
                let (a, _) = per_iter(rf, kr);
                let (t, n) = per_iter(f.as_mut(), k);
                let (b, _) = per_iter(rf, kr);
                println!("{name}\t{label}\t{round}\t{:.9}\t{t:.9}\t{n}", (a + b) / 2.0);
            }
        }
    }
}
