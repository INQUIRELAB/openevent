use std::io::Write;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;
use unievent_rvt_cpu::{fill_path, Params, Plan};

fn arg(a: &[String], k: &str, d: &str) -> String {
    a.iter().position(|x| x == k).map(|i| a[i + 1].clone()).unwrap_or_else(|| d.to_string())
}

fn one(path: &str, p: &Params, threads: usize, out: &mut Vec<u8>, buf: &mut Vec<u8>) -> (u64, u64, Option<String>) {
    match fill_path(path, p, threads, out, buf).unwrap() {
        Plan::Windows { windows, events } => (windows, events, None),
        Plan::Fallback(f) => (0, 0, Some(f.as_str().to_string())),
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let files: Vec<String> = std::fs::read_to_string(arg(&a, "--files", "")).unwrap().lines().filter(|l| !l.is_empty()).map(String::from).collect();
    let threads: usize = arg(&a, "--threads", "1").parse().unwrap();
    let mode = arg(&a, "--mode", "chunks");
    let reps: usize = arg(&a, "--reps", "3").parse().unwrap();
    let h: u32 = arg(&a, "--height", "240").parse().unwrap();
    let w: u32 = arg(&a, "--width", "304").parse().unwrap();
    let f: u32 = arg(&a, "--downsample", "1").parse().unwrap();
    let closed = arg(&a, "--preset", "rvt_2024") == "rvt_2024";
    let check = arg(&a, "--check", "");
    let p = Params::rvt(h, w, f, closed);
    let cell = p.window_bytes();
    if !check.is_empty() {
        let mult: Vec<u64> = (0..cell as u64).map(|i| (i + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)).collect();
        let mut o = std::io::BufWriter::new(std::fs::File::create(&check).unwrap());
        let (mut out, mut buf) = (Vec::new(), Vec::new());
        for (fi, path) in files.iter().enumerate() {
            let (nw, ev, fb) = one(path, &p, threads, &mut out, &mut buf);
            writeln!(o, "F {fi} {nw} {ev} {}", fb.unwrap_or_default().replace(' ', "_")).unwrap();
            for k in 0..nw as usize {
                let r = &out[k * cell..(k + 1) * cell];
                let (mut s, mut nz, mut hh) = (0u64, 0u64, 0u64);
                for (i, &v) in r.iter().enumerate() {
                    if v != 0 {
                        s += v as u64;
                        nz += 1;
                        hh = hh.wrapping_add((v as u64).wrapping_mul(mult[i]));
                    }
                }
                writeln!(o, "{fi} {k} {s} {nz} {}", hh as i64).unwrap();
            }
        }
        return;
    }
    let membw: usize = arg(&a, "--membw-mb", "0").parse().unwrap();
    if membw > 0 {
        let mut bufs: Vec<Vec<u8>> = (0..threads).map(|_| vec![1u8; membw << 20]).collect();
        let mut best = (0f64, 0f64);
        for _ in 0..reps {
            let t0 = Instant::now();
            std::thread::scope(|s| {
                for b in bufs.iter_mut() {
                    s.spawn(move || b.fill(0));
                }
            });
            let wr = (threads * (membw << 20)) as f64 / t0.elapsed().as_secs_f64() / 1e9;
            let t0 = Instant::now();
            let tot: u64 = std::thread::scope(|s| {
                let hs: Vec<_> = bufs.iter().map(|b| s.spawn(move || b.chunks(64).map(|c| c[0] as u64).sum::<u64>())).collect();
                hs.into_iter().map(|h| h.join().unwrap()).sum()
            });
            let rd = (threads * (membw << 20)) as f64 / t0.elapsed().as_secs_f64() / 1e9;
            std::hint::black_box(tot);
            best = (best.0.max(wr), best.1.max(rd));
        }
        println!("{{\"mode\":\"membw\",\"threads\":{threads},\"mb_per_thread\":{membw},\"memset_gb_s\":{},\"read_gb_s\":{}}}", best.0, best.1);
        return;
    }
    let pool: Vec<Mutex<(Vec<u8>, Vec<u8>)>> = (0..threads).map(|_| Mutex::new((Vec::new(), Vec::new()))).collect();
    let mut secs = Vec::new();
    let (mut tw, mut te, mut fbs) = (0u64, 0u64, Vec::new());
    let (mut keep, mut kbuf) = (Vec::new(), Vec::new());
    for _ in 0..reps {
        let t0 = Instant::now();
        let acc = Mutex::new((0u64, 0u64, Vec::new()));
        if mode == "files" {
            let next = AtomicUsize::new(0);
            std::thread::scope(|s| {
                for slot in pool.iter() {
                    s.spawn(|| {
                        let mut gd = slot.lock().unwrap();
                        let (out, buf) = &mut *gd;
                        let (mut nw, mut ne, mut fb) = (0, 0, Vec::new());
                        loop {
                            let i = next.fetch_add(1, Ordering::Relaxed);
                            if i >= files.len() {
                                break;
                            }
                            let (a, b, c) = one(&files[i], &p, 1, out, buf);
                            nw += a;
                            ne += b;
                            if let Some(c) = c {
                                fb.push((i, c));
                            }
                        }
                        let mut g = acc.lock().unwrap();
                        g.0 += nw;
                        g.1 += ne;
                        g.2.extend(fb);
                    });
                }
            });
        } else {
            let out = &mut keep;
            let mut g = acc.lock().unwrap();
            for (i, path) in files.iter().enumerate() {
                let (a, b, c) = one(path, &p, threads, out, &mut kbuf);
                g.0 += a;
                g.1 += b;
                if let Some(c) = c {
                    g.2.push((i, c));
                }
            }
        }
        secs.push(t0.elapsed().as_secs_f64());
        let g = acc.into_inner().unwrap();
        (tw, te, fbs) = g;
    }
    let mut s = secs.clone();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med = s[s.len() / 2];
    let fb: Vec<String> = fbs.iter().map(|(i, c)| format!("[{i},\"{c}\"]")).collect();
    println!(
        "{{\"mode\":\"{mode}\",\"threads\":{threads},\"files\":{},\"windows\":{tw},\"events\":{te},\"secs\":{secs:?},\"median_s\":{med},\"win_per_s\":{},\"mev_per_s\":{},\"fallbacks\":[{}]}}",
        files.len(),
        tw as f64 / med,
        te as f64 / med / 1e6,
        fb.join(",")
    );
}
