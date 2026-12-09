use std::io::Cursor;
use std::time::Instant;
use unievent_stream::EventBatch;

use crate::{locate, RawReader};
use unievent_evt::TimeBase;

fn header_len(b: &[u8]) -> usize {
    let mut at = 0;
    while at < b.len() && b[at] == b'%' {
        at += b[at..].iter().position(|&c| c == b'\n').unwrap() + 1;
    }
    at
}

fn digest(b: &EventBatch) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    let mut mix = |v: u64| h = (h ^ v).wrapping_mul(0x100000001b3);
    for i in 0..b.len() {
        mix(b.x()[i] as u64 | (b.y()[i] as u64) << 16 | (b.p()[i] as u64) << 32);
        mix(b.t()[i] as u64);
    }
    h
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

#[test]
#[ignore]
fn arm_phases() {
    let Ok(p) = std::env::var("ARM_BENCH_FILE") else { return };
    let reps: usize = std::env::var("ARM_BENCH_REPS").ok().and_then(|s| s.parse().ok()).unwrap_or(5);
    let bytes = std::fs::read(&p).unwrap();
    let h = header_len(&bytes);
    let mut b = EventBatch::new(RawReader::open(&p).unwrap().geometry());
    let (mut full, mut dec, mut scan) = (vec![], vec![], vec![]);
    let (mut dfull, mut ddec, mut ledger) = (0, 0, String::new());
    for _ in 0..reps + 1 {
        let t0 = Instant::now();
        let mut rd = RawReader::open(&p).unwrap().with_workers(1);
        let l = rd.read_into(&mut b).unwrap();
        full.push(t0.elapsed().as_secs_f64());
        dfull = digest(&b);
        ledger = format!("{l:?}");
        let t0 = Instant::now();
        let mut rd = RawReader::new(Cursor::new(&bytes[..]), TimeBase::default()).unwrap().with_workers(1);
        let _ = rd.read_into(&mut b).unwrap();
        dec.push(t0.elapsed().as_secs_f64());
        ddec = digest(&b);
        let t0 = Instant::now();
        let mut fz = locate::Evt3Fused::new();
        let body = &bytes[h..];
        for (i, c) in body.chunks(1 << 18).enumerate() {
            fz.feed(c, (i << 18) as u64);
        }
        let mut sites = vec![];
        let r = fz.result(body.len() as u64, &mut sites);
        scan.push(t0.elapsed().as_secs_f64());
        assert!(r.is_some());
    }
    let n = b.len();
    let led = ledger.len() as u64 ^ ledger.bytes().fold(0u64, |a, c| a.wrapping_mul(31).wrapping_add(c as u64));
    println!(
        "ARM_PHASES {{\"file\":\"{p}\",\"events\":{n},\"reps\":{reps},\"full_s\":{:.4},\"decode_s\":{:.4},\"scan_s\":{:.4},\"digest_full\":\"{dfull:016x}\",\"digest_decode\":\"{ddec:016x}\",\"ledger_hash\":\"{led:016x}\",\"full_all\":{full:?}}}",
        median(full[1..].to_vec()),
        median(dec[1..].to_vec()),
        median(scan[1..].to_vec())
    );
    std::fs::write(std::env::var("ARM_BENCH_LEDGER").unwrap_or("/tmp/arm_ledger.txt".into()), &ledger).unwrap();
}
