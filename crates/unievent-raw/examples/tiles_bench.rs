use std::time::Instant;
const PER: usize = 4;
use unievent_evt::evt3_tiles::{plan, plan_jobs, scan, scan_regions_parallel, scan_task, tile_activity, window_regions, Region, Task, TileGrid, TileState};

fn pct(mut v: Vec<f64>) -> (f64, f64, f64) {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let p = |q: f64| v[((v.len() - 1) as f64 * q) as usize];
    (p(0.5), p(0.95), p(0.99))
}

fn med(f: &mut dyn FnMut() -> Vec<u64>, reps: usize) -> (f64, Vec<u64>) {
    let mut ts = Vec::with_capacity(reps);
    let mut out = Vec::new();
    for _ in 0..reps {
        let t = Instant::now();
        out = f();
        ts.push(t.elapsed().as_nanos() as f64 / 1e3);
        std::hint::black_box(&out);
    }
    ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
    (ts[reps / 2], out)
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a[1] == "mem" {
        let data = std::fs::read(&a[2]).unwrap();
        let bytes = &data[1 << 20..(1 << 20) + (64 << 20)];
        let g = TileGrid::new(1280, 720, 8).unwrap();
        for th in [1usize, 2, 4, 8, 16] {
            for (name, stride) in [("same16k", 0usize), ("distinct16k", 16 << 10), ("distinct_far", 1 << 20)] {
                let tasks = 4 * th;
                let mut v = Vec::new();
                for rep in 0..200 {
                    let base = (rep % 8) * (tasks * stride.max(1)).min(8 << 20);
                    let t = Instant::now();
                    unievent_evt::evt3_tiles::pool::run(tasks, th, &|k: usize| {
                        let o = (base + k * stride) % (60 << 20) & !1;
                        let mut acc = [0u64; 128];
                        tile_activity(&g, &bytes[o..o + (16 << 10)], true, &mut acc);
                        std::hint::black_box(&acc);
                    });
                    v.push(t.elapsed().as_nanos() as f64 / 1e3);
                }
                let (p50, p95, _) = pct(v);
                println!("mem threads {th} tasks {tasks} {name} p50 {p50:.1} p95 {p95:.1} per_task_equiv {:.2}", p50 * th as f64 / tasks as f64);
            }
        }
        return;
    }
    if a[1] == "spin" {
        for th in [4usize, 8, 12, 16, 24] {
            for per in [1usize, 2, 4] {
                let tasks = th * per;
                let work = 20.0 / per as f64;
                let mut v = Vec::new();
                for _ in 0..200 {
                    let t = Instant::now();
                    unievent_evt::evt3_tiles::pool::run(tasks, th, &|_k: usize| {
                        let s = Instant::now();
                        while (s.elapsed().as_nanos() as f64) < work * 1e3 {
                            std::hint::spin_loop();
                        }
                    });
                    v.push(t.elapsed().as_nanos() as f64 / 1e3);
                }
                let (p50, p95, p99) = pct(v);
                println!("spin threads {th} tasks {tasks} ideal {:.1} p50 {p50:.1} p95 {p95:.1} p99 {p99:.1}", 20.0);
            }
        }
        return;
    }
    if a[1] == "tput" {
        let data = std::fs::read(&a[2]).unwrap();
        let bytes = &data[1 << 20..(1 << 20) + (64 << 20)];
        for grid in [8usize, 16] {
            let g = TileGrid::new(1280, 720, grid).unwrap();
            let mut best = f64::MAX;
            let mut sum = 0u64;
            for _ in 0..7 {
                let mut acc = vec![0u64; 2 * g.tiles()];
                let t = Instant::now();
                tile_activity(&g, bytes, true, &mut acc);
                best = best.min(t.elapsed().as_secs_f64());
                sum = acc.iter().sum();
            }
            println!("tput grid {grid} wide {} GB/s {:.2} events {sum}", g.wide(), bytes.len() as f64 / best / 1e9);
        }
        return;
    }
    #[cfg(unix)]
    if a[1] == "pread" {
        use std::os::unix::fs::FileExt;
        use std::sync::atomic::{AtomicU64, Ordering};
        let path = &a[2];
        let (w, h): (u32, u32) = (a[3].parse().unwrap(), a[4].parse().unwrap());
        let windows: usize = a.get(5).map_or(200, |s| s.parse().unwrap());
        let reps: usize = a.get(6).map_or(7, |s| s.parse().unwrap());
        let data = std::fs::read(path).unwrap();
        let mut head = 0;
        while data[head] == b'%' {
            head += data[head..].iter().position(|&b| b == 10).unwrap() + 1;
        }
        let bytes = &data[head..head + ((data.len() - head) & !1)];
        let file = std::fs::File::open(path).unwrap();
        let g = TileGrid::new(w, h, 8).unwrap();
        let mut marks: Vec<(u64, TileState)> = Vec::new();
        let mut acc = vec![0u64; 2 * g.tiles()];
        scan::<false, _>(&g, bytes, &mut TileState::default(), 0, 0, &mut acc, &mut |o: usize, s: &TileState| marks.push((o as u64, *s)));
        let (tf, tl) = (marks[0].1.time(), marks[marks.len() - 1].1.time());
        let mut r = 0x9E3779B97F4A7C15u64;
        let starts: Vec<i64> = (0..windows)
            .map(|_| {
                r = r.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                tf + ((r >> 11) as i64).rem_euclid(tl - tf - 50_000)
            })
            .collect();
        let mut regions: Vec<Region> = Vec::new();
        let mut tasks: Vec<Task> = Vec::new();
        let wants: Vec<Vec<u64>> = starts
            .iter()
            .map(|&t0| {
                let mut acc = vec![0u64; 2 * g.tiles()];
                window_regions(&marks, bytes.len() as u64, t0, t0 + 50_000, &mut regions);
                scan_regions_parallel(&g, bytes, &regions, t0, t0 + 50_000, &mut acc, 1, 16 << 10);
                acc
            })
            .collect();
        let load = std::fs::read_to_string("/proc/loadavg").unwrap_or_default();
        println!("{{\"mode\": \"pread\", \"file\": \"{path}\", \"windows\": {windows}, \"reps\": {reps}, \"loadavg\": \"{}\"}}", load.trim());
        thread_local! { static B: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) }; }
        let maxths: Vec<usize> = a.get(7).map_or("12,14,16".into(), |s: &String| s.clone()).split(',').map(|v| v.parse().unwrap()).collect();
        let mut configs = Vec::new();
        for &unit_k in &[32usize, 48, 64] {
            for &maxth in &maxths {
                for &ahead in &[2048usize, 8192] {
                    configs.push((unit_k, maxth, ahead));
                }
            }
        }
        let mut jobs: Vec<usize> = Vec::new();
        for (unit_k, maxth, ahead) in configs {
            let (mut v, mut diffs, shorts, mut njobs) = (Vec::new(), 0u64, AtomicU64::new(0), 0usize);
            let mut res: Vec<u64> = Vec::new();
            for (wi, &t0) in starts.iter().enumerate() {
                let t1 = t0 + 50_000;
                let mut got = Vec::new();
                for _ in 0..reps {
                    let t = Instant::now();
                    let mut acc = vec![0u64; 2 * g.tiles()];
                    window_regions(&marks, bytes.len() as u64, t0, t1, &mut regions);
                    let total: usize = regions.iter().map(|r| r.len).sum();
                    let th = (total / (unit_k << 10)).clamp(1, maxth);
                    plan_jobs(&regions, th, 8 << 10, &mut tasks, &mut jobs);
                    let n = jobs.len() - 1;
                    let g2 = acc.len();
                    res.clear();
                    res.resize(n * g2, 0);
                    let out = res.as_mut_ptr() as usize;
                    let (rs, ts, js, gg, sh) = (&regions, &tasks, &jobs, &g, &shorts);
                    let span = |r: &Region, t: &Task, back: usize, ah: usize| (r.at + (t.lo.saturating_sub(if r.timed { back } else { 0 }) & !1), r.at + (t.hi + ah).min(r.len));
                    unievent_evt::evt3_tiles::pool::run(n, th, &|k: usize| {
                        let a = unsafe { std::slice::from_raw_parts_mut((out as *mut u64).add(k * g2), g2) };
                        let mine = &ts[js[k]..js[k + 1]];
                        B.with(|b| {
                            let mut buf = b.borrow_mut();
                            let (first, last) = (&mine[0], &mine[mine.len() - 1]);
                            let from = span(&rs[first.region], first, 2048, ahead).0;
                            let to = span(&rs[last.region], last, 2048, ahead).1;
                            if buf.len() < to - from {
                                buf.resize(to - from, 0);
                            }
                            file.read_exact_at(&mut buf[..to - from], (head + from) as u64).unwrap();
                            for t in mine {
                                let r = &rs[t.region];
                                let (lo, hi) = (from.max(r.at), to.min(r.at + r.len));
                                if unievent_evt::evt3_tiles::scan_task_in(gg, &buf[lo - from..hi - from], lo - r.at, r, t, t0, t1, a).is_some() {
                                    continue;
                                }
                                let mut reach = ahead;
                                loop {
                                    sh.fetch_add(1, Ordering::Relaxed);
                                    reach *= 8;
                                    let (lo, hi) = span(r, t, reach.max(2048), reach);
                                    let mut more = vec![0u8; hi - lo];
                                    file.read_exact_at(&mut more, (head + lo) as u64).unwrap();
                                    if unievent_evt::evt3_tiles::scan_task_in(gg, &more, lo - r.at, r, t, t0, t1, a).is_some() {
                                        break;
                                    }
                                }
                            }
                        });
                    });
                    for k in 0..n {
                        for (x, y) in acc.iter_mut().zip(&res[k * g2..(k + 1) * g2]) {
                            *x += y;
                        }
                    }
                    v.push(t.elapsed().as_nanos() as f64 / 1e3);
                    got = acc;
                    njobs += n;
                }
                diffs += got.iter().zip(&wants[wi]).map(|(x, y)| x.abs_diff(*y)).sum::<u64>();
            }
            let (p50, p95, p99) = pct(v);
            println!("{{\"unit_kib\": {unit_k}, \"max_threads\": {maxth}, \"ahead\": {ahead}, \"jobs_mean\": {:.1}, \"shorts\": {}, \"tile_diffs\": {diffs}, \"p50\": {p50:.1}, \"p95\": {p95:.1}, \"p99\": {p99:.1}}}", njobs as f64 / (windows * reps) as f64, shorts.load(Ordering::Relaxed));
        }
        return;
    }
    if a[1] == "win" {
        let data = std::fs::read(&a[2]).unwrap();
        let (w, h): (u32, u32) = (a[3].parse().unwrap(), a[4].parse().unwrap());
        let mut at = 0;
        while data[at] == b'%' {
            at += data[at..].iter().position(|&b| b == 10).unwrap() + 1;
        }
        let bytes = &data[at..at + ((data.len() - at) & !1)];
        let g = TileGrid::new(w, h, 8).unwrap();
        let mut marks: Vec<(u64, TileState)> = Vec::new();
        let mut acc = vec![0u64; 2 * g.tiles()];
        scan::<false, _>(&g, bytes, &mut TileState::default(), 0, 0, &mut acc, &mut |o: usize, s: &TileState| marks.push((o as u64, *s)));
        let (tf, tl) = (marks[0].1.time(), marks[marks.len() - 1].1.time());
        let mut regions: Vec<Region> = Vec::new();
        let mut tasks: Vec<Task> = Vec::new();
        if a.get(5).map(|s| s.as_str()) == Some("trace") {
            use std::sync::atomic::{AtomicU64, Ordering};
            let th: usize = a.get(6).map_or(16, |s| s.parse().unwrap());
            let t0 = tf + (tl - tf - 60_000) / 2;
            let t1 = t0 + 50_000;
            window_regions(&marks, bytes.len() as u64, t0, t1, &mut regions);
            plan(&regions, 2 * th, 16 << 10, &mut tasks);
            println!("regions {:?}", regions.iter().map(|r| (r.at, r.len, r.timed)).collect::<Vec<_>>());
            let n = tasks.len();
            let st: Vec<AtomicU64> = (0..n).map(|_| AtomicU64::new(0)).collect();
            let en: Vec<AtomicU64> = (0..n).map(|_| AtomicU64::new(0)).collect();
            let who: Vec<AtomicU64> = (0..n).map(|_| AtomicU64::new(0)).collect();
            let mut res = vec![0u64; n * 128];
            for rep in 0..40 {
                let base = Instant::now();
                let out = res.as_mut_ptr() as usize;
                let (rs, ts) = (&regions, &tasks);
                unievent_evt::evt3_tiles::pool::run(n, th, &|k: usize| {
                    st[k].store(base.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    let a = unsafe { std::slice::from_raw_parts_mut((out as *mut u64).add(k * 128), 128) };
                    let t = &ts[k];
                    scan_task(&g, bytes, &rs[t.region], t, t0, t1, a);
                    let m = base.elapsed().as_nanos() as u64;
                    scan_task(&g, bytes, &rs[t.region], t, t0, t1, a);
                    en[k].store(base.elapsed().as_nanos() as u64 - m + st[k].load(Ordering::Relaxed), Ordering::Relaxed);
                    who[k].store(m - st[k].load(Ordering::Relaxed), Ordering::Relaxed);
                });
                let wall = base.elapsed().as_nanos() as f64 / 1e3;
                if rep >= 36 {
                    println!("rep {rep} wall {wall:.1}");
                    for k in 0..n {
                        let t = &tasks[k];
                        println!("  task {k:2} r{} len {:6} first {:3} start {:7.1} dur {:6.1}", t.region, t.hi - t.lo, who[k].load(Ordering::Relaxed), st[k].load(Ordering::Relaxed) as f64 / 1e3, (en[k].load(Ordering::Relaxed) - st[k].load(Ordering::Relaxed)) as f64 / 1e3);
                    }
                }
            }
            std::hint::black_box(&res);
            return;
        }
        if a.get(5).map(|s| s.as_str()) == Some("per") {
            let list = |i: usize, d: &str| -> Vec<usize> { a.get(i).map_or(d, |s| s.as_str()).split(',').map(|v| v.parse().unwrap()).collect() };
            for th in list(6, "8,12,16,24,32") {
                for per in list(7, "2,4,8,16") {
                    let mut v = Vec::new();
                    for wi in 0..20 {
                        let t0 = tf + (tl - tf - 60_000) * wi / 20;
                        let t1 = t0 + 50_000;
                        for _ in 0..30 {
                            let t = Instant::now();
                            window_regions(&marks, bytes.len() as u64, t0, t1, &mut regions);
                            plan(&regions, per * th, 8 << 10, &mut tasks);
                            let n = tasks.len();
                            let mut res = vec![0u64; n * 128];
                            let out = res.as_mut_ptr() as usize;
                            let (rs, ts) = (&regions, &tasks);
                            unievent_evt::evt3_tiles::pool::run(n, th, &|k: usize| {
                                let a = unsafe { std::slice::from_raw_parts_mut((out as *mut u64).add(k * 128), 128) };
                                let t = &ts[k];
                                scan_task(&g, bytes, &rs[t.region], t, t0, t1, a);
                            });
                            v.push(t.elapsed().as_nanos() as f64 / 1e3);
                            std::hint::black_box(&res);
                        }
                    }
                    let (p50, p95, _) = pct(v);
                    println!("per threads {th} per {per} p50 {p50:.1} p95 {p95:.1}");
                }
            }
            return;
        }
        for th in [1usize, 4, 8, 16, 24] {
            for gap in [0u64, 2000] {
                let mut v = Vec::new();
                let mut nt = 0;
                for wi in 0..20 {
                    let t0 = tf + (tl - tf - 60_000) * wi / 20;
                    let t1 = t0 + 50_000;
                    for _ in 0..30 {
                        if gap > 0 {
                            let s = Instant::now();
                            while s.elapsed().as_micros() < gap as u128 {}
                        }
                        let t = Instant::now();
                        let mut acc = vec![0u64; 2 * g.tiles()];
                        window_regions(&marks, bytes.len() as u64, t0, t1, &mut regions);
                        scan_regions_parallel(&g, bytes, &regions, t0, t1, &mut acc, th, 16 << 10);
                        v.push(t.elapsed().as_nanos() as f64 / 1e3);
                        std::hint::black_box(&acc);
                    }
                    plan(&regions, 4 * th, 16 << 10, &mut tasks);
                    nt += tasks.len();
                }
                let (p50, p95, p99) = pct(v);
                println!("win threads {th} gap_us {gap} tasks_mean {:.1} p50 {p50:.1} p95 {p95:.1} p99 {p99:.1}", nt as f64 / 20.0);
            }
        }
        return;
    }
    let (w, h): (u32, u32) = (a[2].parse().unwrap(), a[3].parse().unwrap());
    let windows: usize = a.get(4).map_or(400, |s| s.parse().unwrap());
    let reps: usize = a.get(5).map_or(9, |s| s.parse().unwrap());
    let threads: Vec<usize> = a.get(6).map_or(vec![8, 12, 16, 24], |s| s.split(',').map(|v| v.parse().unwrap()).collect());
    let data = std::fs::read(&a[1]).unwrap();
    let mut at = 0;
    while data[at] == b'%' {
        at += data[at..].iter().position(|&b| b == 10).unwrap() + 1;
    }
    let bytes = &data[at..at + ((data.len() - at) & !1)];
    let cpu = std::fs::read_to_string("/proc/cpuinfo").ok().and_then(|s| s.lines().find(|l| l.starts_with("model name")).map(|l| l.split(':').nth(1).unwrap().trim().to_string())).unwrap_or_default();
    println!("{{\"file\": \"{}\", \"payload_bytes\": {}, \"windows\": {windows}, \"reps\": {reps}, \"cpu\": \"{cpu}\"}}", a[1], bytes.len());
    for grid in [8usize, 16] {
        let g = TileGrid::new(w, h, grid).unwrap();
        let gs = g.clone().without_wide();
        let mut marks: Vec<(u64, TileState)> = Vec::new();
        let mut acc = vec![0u64; 2 * g.tiles()];
        scan::<false, _>(&g, bytes, &mut TileState::default(), 0, 0, &mut acc, &mut |o: usize, s: &TileState| marks.push((o as u64, *s)));
        let (t_first, t_last) = (marks[0].1.time(), marks[marks.len() - 1].1.time());
        let mut r = 0x9E3779B97F4A7C15u64;
        let mut cols: Vec<(String, Vec<f64>)> = Vec::new();
        let mut col = |name: String, v: f64| match cols.iter_mut().find(|c| c.0 == name) {
            Some(c) => c.1.push(v),
            None => cols.push((name, vec![v])),
        };
        let (mut diffs, mut events, mut wbytes) = (0u64, 0u64, Vec::new());
        let mut regions: Vec<Region> = Vec::new();
        let mut tasks: Vec<Task> = Vec::new();
        for _ in 0..windows {
            r = r.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let t0 = t_first + ((r >> 11) as i64).rem_euclid(t_last - t_first - 50_000);
            let t1 = t0 + 50_000;
            let k = marks.partition_point(|m| m.1.time() <= t0);
            let e = marks.partition_point(|m| m.1.time() < t1);
            let s = if k == 0 { 0 } else { marks[k - 1].0 as usize };
            let f = if e < marks.len() { marks[e].0 as usize } else { bytes.len() };
            let sl = &bytes[s..f];
            wbytes.push(sl.len() as f64);
            let st0 = if k == 0 { TileState::default() } else { marks[k - 1].1 };
            let (us, want) = med(
                &mut || {
                    let mut acc = vec![0u64; 2 * g.tiles()];
                    scan::<true, _>(&g, sl, &mut st0.clone(), t0, t1, &mut acc, &mut unievent_evt::evt3_tiles::NoMarks);
                    acc
                },
                reps,
            );
            col("serial_timed_wide".into(), us);
            events += want.iter().sum::<u64>();
            let (us, _) = med(
                &mut || {
                    let mut acc = vec![0u64; 2 * g.tiles()];
                    tile_activity(&g, sl, true, &mut acc);
                    acc
                },
                reps,
            );
            col("slice_1thread_wide".into(), us);
            let (us, _) = med(
                &mut || {
                    let mut acc = vec![0u64; 2 * g.tiles()];
                    tile_activity(&gs, sl, true, &mut acc);
                    acc
                },
                reps.min(3),
            );
            col("slice_1thread_scalar".into(), us);
            window_regions(&marks, bytes.len() as u64, t0, t1, &mut regions);
            for &th in &threads {
                plan(&regions, th * PER, 16 << 10, &mut tasks);
                let mut tmax = 0f64;
                let mut tsum = 0f64;
                for t in &tasks {
                    let (us, _) = med(
                        &mut || {
                            let mut acc = vec![0u64; 2 * g.tiles()];
                            scan_task(&g, bytes, &regions[t.region], t, t0, t1, &mut acc);
                            acc
                        },
                        reps,
                    );
                    tmax = tmax.max(us);
                    tsum += us;
                }
                col(format!("task_max_t{th}"), tmax);
                col(format!("task_sum_t{th}"), tsum);
                col(format!("tasks_t{th}"), tasks.len() as f64);
                let (us, _) = med(
                    &mut || {
                        unievent_evt::evt3_tiles::pool::run(th, th, &|_k: usize| {});
                        Vec::new()
                    },
                    reps,
                );
                col(format!("dispatch_t{th}"), us);
                let (us, got) = med(
                    &mut || {
                        let mut acc = vec![0u64; 2 * g.tiles()];
                        window_regions(&marks, bytes.len() as u64, t0, t1, &mut regions);
                        scan_regions_parallel(&g, bytes, &regions, t0, t1, &mut acc, th, 16 << 10);
                        acc
                    },
                    reps,
                );
                col(format!("pool_t{th}"), us);
                diffs += got.iter().zip(&want).map(|(a, b)| a.abs_diff(*b)).sum::<u64>();
                let pool = unievent_parallel::pool_for(th).unwrap();
                let (us, got) = med(
                    &mut || {
                        window_regions(&marks, bytes.len() as u64, t0, t1, &mut regions);
                        plan(&regions, th * PER, 16 << 10, &mut tasks);
                        let g2 = 2 * g.tiles();
                        let mut res = vec![0u64; tasks.len() * g2];
                        let (rs, ts) = (&regions, &tasks);
                        pool.scope(|sc| {
                            for (k, chunk) in res.chunks_mut(g2).enumerate() {
                                let g = &g;
                                sc.spawn(move |_| {
                                    let t = &ts[k];
                                    scan_task(g, bytes, &rs[t.region], t, t0, t1, chunk);
                                });
                            }
                        });
                        let mut acc = vec![0u64; g2];
                        for c in res.chunks(g2) {
                            for (a, b) in acc.iter_mut().zip(c) {
                                *a += b;
                            }
                        }
                        acc
                    },
                    reps,
                );
                col(format!("rayon_t{th}"), us);
                diffs += got.iter().zip(&want).map(|(a, b)| a.abs_diff(*b)).sum::<u64>();
            }
        }
        let wb = pct(wbytes);
        let mut line = format!("{{\"grid\": {grid}, \"wide\": {}, \"window_bytes_p50\": {:.0}, \"events_per_window_mean\": {:.0}, \"tile_diffs_vs_serial\": {diffs}", g.wide(), wb.0, events as f64 / windows as f64);
        for (name, v) in cols {
            let (p50, p95, p99) = pct(v);
            line += &format!(", \"{name}\": {{\"p50\": {p50:.1}, \"p95\": {p95:.1}, \"p99\": {p99:.1}}}");
        }
        println!("{line}}}");
    }
}
