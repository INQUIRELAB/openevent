use std::time::Instant;
use unievent_repr::flow::{NormalFlow, FLOW_INVALID};

fn read(dir: &str, name: &str) -> Vec<u8> {
    std::fs::read(format!("{dir}/{name}")).unwrap_or_else(|e| panic!("{dir}/{name}: {e}"))
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (dir, q, threads, out) = (&a[1], a[2].parse::<u32>().unwrap(), a[3].parse::<usize>().unwrap(), &a[4]);
    let t: Vec<u64> = read(dir, "t.u32").chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap()) as u64).collect();
    let x: Vec<u16> = read(dir, "x.u16").chunks_exact(2).map(|c| u16::from_le_bytes(c.try_into().unwrap())).collect();
    let y: Vec<u16> = read(dir, "y.u16").chunks_exact(2).map(|c| u16::from_le_bytes(c.try_into().unwrap())).collect();
    let p = read(dir, "p.u8");
    let f = NormalFlow::new(240, 180, q);
    let mut s = vec![FLOW_INVALID; t.len()];
    let t0 = Instant::now();
    f.run(&x, &y, &p, &t, &mut s);
    let seq = t0.elapsed().as_secs_f64();
    let mut par = vec![FLOW_INVALID; t.len()];
    let mut best = f64::MAX;
    for _ in 0..3 {
        let t1 = Instant::now();
        f.run_parallel(&x, &y, &p, &t, &mut par, 1 << 17, threads);
        best = best.min(t1.elapsed().as_secs_f64());
    }
    let same = s == par;
    let bytes: Vec<u8> = s.iter().flat_map(|v| [v.0.to_le_bytes(), v.1.to_le_bytes()].concat()).collect();
    std::fs::write(out, bytes).unwrap();
    println!("{{\"events\": {}, \"q_us\": {q}, \"seq_s\": {seq:.6}, \"par_s\": {best:.6}, \"threads\": {threads}, \"parallel_equals_sequential\": {same}}}", t.len());
}
