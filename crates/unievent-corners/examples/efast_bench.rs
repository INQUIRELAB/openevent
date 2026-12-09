use std::time::Instant;
use unievent_corners::{efast_tiled, Efast};

fn rd(p: &str) -> Vec<u8> {
    std::fs::read(p).unwrap_or_else(|e| panic!("{p}: {e}"))
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 6 {
        eprintln!("usage: efast_bench conv_dir W H reps flags_out [reference_flags]");
        std::process::exit(2);
    }
    let (d, w, h, reps) = (&a[1], a[2].parse::<usize>().unwrap(), a[3].parse::<usize>().unwrap(), a[4].parse::<usize>().unwrap());
    let tb = rd(&format!("{d}/t.u32"));
    let xb = rd(&format!("{d}/x.u16"));
    let yb = rd(&format!("{d}/y.u16"));
    let pb = rd(&format!("{d}/p.u8"));
    let t: Vec<i64> = tb.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as i64).collect();
    let x: Vec<i64> = xb.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]]) as i64).collect();
    let y: Vec<i64> = yb.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]]) as i64).collect();
    let p: Vec<i64> = pb.iter().map(|&v| (v != 0) as i64).collect();
    let n = t.len();
    assert!(x.len() == n && y.len() == n && p.len() == n, "column sizes differ");
    let mono = t.windows(2).all(|v| v[0] <= v[1]);
    let mut out = vec![false; n];
    let mut secs = vec![];
    let mut nc = 0;
    let env = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
    let (threads, tiles) = (env("EFAST_THREADS", 1), env("EFAST_TILES", 0));
    for _ in 0..reps {
        let s = Instant::now();
        nc = if threads > 1 { efast_tiled(w, h, &x, &y, &p, &t, &mut out, threads, if tiles > 0 { tiles } else { 4 * threads }).unwrap() } else { Efast::new(w, h).run(&x, &y, &p, &t, &mut out).unwrap() };
        secs.push(s.elapsed().as_secs_f64());
    }
    let fl: Vec<u8> = out.iter().map(|&b| b as u8).collect();
    std::fs::write(&a[5], &fl).unwrap();
    let mut cmp = String::from("null");
    if a.len() > 6 {
        let r = rd(&a[6]);
        let mism = if r.len() == n { fl.iter().zip(&r).filter(|(u, v)| (**u != 0) != (**v != 0)).count() as i64 } else { -1 };
        cmp = format!("{{\"ref_len\":{},\"mismatches\":{},\"identical\":{}}}", r.len(), mism, mism == 0);
    }
    let mut ss = secs.clone();
    ss.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med = ss[ss.len() / 2];
    println!(
        "{{\"threads\":{threads},\"tiles\":{tiles},\"events\":{n},\"W\":{w},\"H\":{h},\"corners\":{nc},\"monotone\":{mono},\"seconds\":{secs:?},\"median_s\":{med:.6},\"mev_s\":{:.4},\"ref\":{cmp}}}",
        n as f64 / med / 1e6
    );
}
