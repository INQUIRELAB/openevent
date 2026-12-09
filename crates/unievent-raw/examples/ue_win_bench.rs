use sha2::{Digest, Sha256};
use std::env;
use std::fs::File;
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::time::Instant;
use unievent_evt::TimeBase;
use unievent_raw::ueidx4::{
    build_ueidx4, build_ueidx5, ueidx4_path, ueidx5_path, UeIdx4Reader, WinArena, WinCols,
    UEIDX4_DEFAULT_STEP, UEIDX5_DEFAULT_STEP,
};

fn hex_digest(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    const H: &[u8; 16] = b"0123456789abcdef";
    for &b in bytes {
        s.push(H[(b >> 4) as usize] as char);
        s.push(H[(b & 0xF) as usize] as char);
    }
    s
}

fn sha256_cols(x: &[u16], y: &[u16], p: &[u8], t: &[i64]) -> String {
    let mut h = Sha256::new();
    let n = t.len() as u64;
    h.update(n.to_le_bytes());
    if n > 0 {
        let xb = unsafe { core::slice::from_raw_parts(x.as_ptr() as *const u8, x.len() * 2) };
        let yb = unsafe { core::slice::from_raw_parts(y.as_ptr() as *const u8, y.len() * 2) };
        let tb = unsafe { core::slice::from_raw_parts(t.as_ptr() as *const u8, t.len() * 8) };
        h.update(xb);
        h.update(yb);
        h.update(p);
        h.update(tb);
    }
    hex_digest(&h.finalize())
}

fn sha256_batch(offsets: &[i64], c: &WinCols) -> String {
    let csha = sha256_cols(c.x.as_slice(), c.y.as_slice(), c.p.as_slice(), c.t.as_slice());
    let mut h = Sha256::new();
    let nw = offsets.len() as u64;
    h.update(nw.to_le_bytes());
    let ob = unsafe { core::slice::from_raw_parts(offsets.as_ptr() as *const u8, offsets.len() * 8) };
    h.update(ob);
    h.update(csha.as_bytes());
    hex_digest(&h.finalize())
}

fn sha256_batch_views(starts: &[i64], ends: &[i64], c: &WinCols) -> String {
    let mut h = Sha256::new();
    let k = starts.len();
    let mut offsets = Vec::with_capacity(k + 1);
    offsets.push(0i64);
    let mut total = 0usize;
    for i in 0..k {
        total += (ends[i] - starts[i]).max(0) as usize;
        offsets.push(total as i64);
    }
    let mut ch = Sha256::new();
    ch.update((total as u64).to_le_bytes());
    let sx = c.x.as_slice();
    let sy = c.y.as_slice();
    let sp = c.p.as_slice();
    let st = c.t.as_slice();
    for i in 0..k {
        let (a, b) = (starts[i] as usize, ends[i] as usize);
        if b > a {
            let xb = unsafe { core::slice::from_raw_parts(sx[a..b].as_ptr() as *const u8, (b - a) * 2) };
            ch.update(xb);
        }
    }
    for i in 0..k {
        let (a, b) = (starts[i] as usize, ends[i] as usize);
        if b > a {
            let yb = unsafe { core::slice::from_raw_parts(sy[a..b].as_ptr() as *const u8, (b - a) * 2) };
            ch.update(yb);
        }
    }
    for i in 0..k {
        let (a, b) = (starts[i] as usize, ends[i] as usize);
        if b > a {
            ch.update(&sp[a..b]);
        }
    }
    for i in 0..k {
        let (a, b) = (starts[i] as usize, ends[i] as usize);
        if b > a {
            let tb = unsafe { core::slice::from_raw_parts(st[a..b].as_ptr() as *const u8, (b - a) * 8) };
            ch.update(tb);
        }
    }
    let csha = hex_digest(&ch.finalize());
    h.update((offsets.len() as u64).to_le_bytes());
    let ob = unsafe { core::slice::from_raw_parts(offsets.as_ptr() as *const u8, offsets.len() * 8) };
    h.update(ob);
    h.update(csha.as_bytes());
    hex_digest(&h.finalize())
}

fn dump_cols(path: &str, x: &[u16], y: &[u16], p: &[u8], t: &[i64]) {
    let mut f = File::create(path).expect("dump create");
    let n = t.len() as u64;
    f.write_all(&n.to_le_bytes()).unwrap();
    if n > 0 {
        let xb = unsafe { core::slice::from_raw_parts(x.as_ptr() as *const u8, x.len() * 2) };
        let yb = unsafe { core::slice::from_raw_parts(y.as_ptr() as *const u8, y.len() * 2) };
        let tb = unsafe { core::slice::from_raw_parts(t.as_ptr() as *const u8, t.len() * 8) };
        f.write_all(xb).unwrap();
        f.write_all(yb).unwrap();
        f.write_all(p).unwrap();
        f.write_all(tb).unwrap();
    }
}

fn read_ivs(path: &str) -> Vec<(i64, i64)> {
    let f = File::open(path).expect("open ivs");
    let mut ivs = Vec::new();
    for line in BufReader::new(f).lines() {
        let l = line.unwrap();
        let mut it = l.split_whitespace();
        if let (Some(a), Some(b)) = (it.next(), it.next()) {
            ivs.push((a.parse::<i64>().unwrap(), b.parse::<i64>().unwrap()));
        }
    }
    ivs
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: ue_win_bench <build|build5|one|multi|multi_view|batch|batch_views> <raw> ...");
        std::process::exit(2);
    }
    let mode = args[1].as_str();
    let raw = PathBuf::from(&args[2]);

    if mode == "build" || mode == "build5" {
        let v5 = mode == "build5";
        let def_step = if v5 { UEIDX5_DEFAULT_STEP } else { UEIDX4_DEFAULT_STEP };
        let step: u32 = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(def_step);
        let workers: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(0);
        let out_p = args
            .get(5)
            .map(PathBuf::from)
            .unwrap_or_else(|| if v5 { ueidx5_path(&raw) } else { ueidx4_path(&raw) });
        let t0 = Instant::now();
        let meta = if v5 {
            build_ueidx5(&raw, &out_p, TimeBase::Absolute, step, workers).expect("build5")
        } else {
            build_ueidx4(&raw, &out_p, TimeBase::Absolute, step, workers).expect("build4")
        };
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        let idx_sz = std::fs::metadata(&out_p).map(|m| m.len()).unwrap_or(0);
        println!(
            "{{\"mode\":\"{}\",\"ms\":{:.3},\"raw_bytes\":{},\"idx_bytes\":{},\"pct\":{:.5},\"rows\":{},\"events\":{},\"mono\":{},\"clock_ok\":{},\"t_first\":{},\"t_last\":{}}}",
            mode,
            ms,
            meta.raw_file_len,
            idx_sz,
            100.0 * idx_sz as f64 / meta.raw_file_len.max(1) as f64,
            meta.n_rows,
            meta.total_events,
            meta.monotone(),
            meta.clock_ok(),
            meta.t_first,
            meta.t_last
        );
        return;
    }

    let open_rd = || -> UeIdx4Reader {
        if let Ok(ip) = env::var("UE_IDX_PATH") {
            UeIdx4Reader::open(&raw, &PathBuf::from(ip), TimeBase::Absolute).expect("open")
        } else {
            UeIdx4Reader::open_auto(&raw, TimeBase::Absolute).expect("open")
        }
    };

    if mode == "one" && args.len() >= 5 {
        let w0: i64 = args[3].parse().unwrap();
        let w1: i64 = args[4].parse().unwrap();
        let dump_p = args.get(5).map(|s| s.as_str()).unwrap_or("");
        let t_start = Instant::now();
        let rd = open_rd();
        let t_open = Instant::now();
        let (cols, prof) = rd.read_window_profiled(w0, w1).expect("read");
        let t_end = Instant::now();
        if !dump_p.is_empty() {
            dump_cols(dump_p, cols.x.as_slice(), cols.y.as_slice(), cols.p.as_slice(), cols.t.as_slice());
        }
        let sha = sha256_cols(cols.x.as_slice(), cols.y.as_slice(), cols.p.as_slice(), cols.t.as_slice());
        println!(
            "{{\"mode\":\"one\",\"open_ms\":{:.4},\"read_ms\":{:.4},\"total_ms\":{:.4},\"idx_us\":{:.2},\"io_us\":{:.2},\"seek_us\":{:.2},\"alloc_us\":{:.2},\"dec_us\":{:.2},\"raw_bytes\":{},\"skipped_bytes\":{},\"n\":{},\"sha256\":\"{}\"}}",
            (t_open - t_start).as_secs_f64() * 1000.0,
            (t_end - t_open).as_secs_f64() * 1000.0,
            (t_end - t_start).as_secs_f64() * 1000.0,
            prof.idx_us,
            prof.io_us,
            prof.seek_us,
            prof.alloc_us,
            prof.dec_us,
            prof.raw_bytes,
            prof.skipped_bytes,
            cols.len(),
            sha
        );
        return;
    }

    if (mode == "multi" || mode == "multi_view" || mode == "multi_view_warm" || mode == "multi_view_prof") && args.len() >= 4 {
        let ivs = read_ivs(&args[3]);
        let dump_prefix = args.get(4).map(|s| s.as_str()).unwrap_or("");
        let t_start = Instant::now();
        let rd = open_rd();
        let t_open = Instant::now();
        let mut arena = WinArena::new();
        if mode == "multi_view_warm" {
            for &(a, b) in &ivs {
                let _ = rd.read_window_view(a, b, &mut arena).expect("prime");
            }
        }
        print!("{{\"mode\":\"{}\",\"open_ms\":{:.4},\"windows\":[", mode, (t_open - t_start).as_secs_f64() * 1000.0);
        for (i, &(a, b)) in ivs.iter().enumerate() {
            if i > 0 {
                print!(",");
            }
            if mode == "multi_view" || mode == "multi_view_warm" {
                let ws = Instant::now();
                let view = rd.read_window_view(a, b, &mut arena).expect("read");
                let we = Instant::now();
                if !dump_prefix.is_empty() {
                    dump_cols(&format!("{dump_prefix}_{i}.bin"), view.x, view.y, view.p, view.t);
                }
                let sha = sha256_cols(view.x, view.y, view.p, view.t);
                print!(
                    "{{\"ms\":{:.4},\"n\":{},\"sha256\":\"{}\"}}",
                    (we - ws).as_secs_f64() * 1000.0,
                    view.len(),
                    sha
                );
            } else if mode == "multi_view_prof" {
                let ws = Instant::now();
                let prof = rd.read_window_into_profiled(a, b, &mut arena.cols).expect("read");
                let we = Instant::now();
                let view = arena.view();
                if !dump_prefix.is_empty() {
                    dump_cols(&format!("{dump_prefix}_{i}.bin"), view.x, view.y, view.p, view.t);
                }
                let sha = sha256_cols(view.x, view.y, view.p, view.t);
                print!(
                    "{{\"ms\":{:.4},\"idx_us\":{:.2},\"io_us\":{:.2},\"seek_us\":{:.2},\"alloc_us\":{:.2},\"dec_us\":{:.2},\"raw_bytes\":{},\"skipped_bytes\":{},\"n\":{},\"sha256\":\"{}\"}}",
                    (we - ws).as_secs_f64() * 1000.0,
                    prof.idx_us,
                    prof.io_us,
                    prof.seek_us,
                    prof.alloc_us,
                    prof.dec_us,
                    prof.raw_bytes,
                    prof.skipped_bytes,
                    view.len(),
                    sha
                );
            } else {
                let ws = Instant::now();
                let (cols, prof) = rd.read_window_profiled(a, b).expect("read");
                let we = Instant::now();
                if !dump_prefix.is_empty() {
                    dump_cols(&format!("{dump_prefix}_{i}.bin"), cols.x.as_slice(), cols.y.as_slice(), cols.p.as_slice(), cols.t.as_slice());
                }
                let sha = sha256_cols(cols.x.as_slice(), cols.y.as_slice(), cols.p.as_slice(), cols.t.as_slice());
                print!(
                    "{{\"ms\":{:.4},\"idx_us\":{:.2},\"io_us\":{:.2},\"seek_us\":{:.2},\"alloc_us\":{:.2},\"dec_us\":{:.2},\"raw_bytes\":{},\"skipped_bytes\":{},\"n\":{},\"sha256\":\"{}\"}}",
                    (we - ws).as_secs_f64() * 1000.0,
                    prof.idx_us,
                    prof.io_us,
                    prof.seek_us,
                    prof.alloc_us,
                    prof.dec_us,
                    prof.raw_bytes,
                    prof.skipped_bytes,
                    cols.len(),
                    sha
                );
                drop(cols);
            }
        }
        println!("]}}");
        return;
    }

    if (mode == "batch" || mode == "batch_views") && args.len() >= 4 {
        let ivs = read_ivs(&args[3]);
        let t0s: Vec<i64> = ivs.iter().map(|v| v.0).collect();
        let t1s: Vec<i64> = ivs.iter().map(|v| v.1).collect();
        let t_start = Instant::now();
        let rd = open_rd();
        let t_open = Instant::now();
        if mode == "batch" {
            let b_s = Instant::now();
            let (offsets, cols) = rd.read_batch(&t0s, &t1s).expect("batch");
            let b_e = Instant::now();
            let sha = sha256_batch(&offsets, &cols);
            println!(
                "{{\"mode\":\"batch\",\"open_ms\":{:.4},\"batch_ms\":{:.4},\"total_ms\":{:.4},\"n_wins\":{},\"total_events\":{},\"sha256\":\"{}\"}}",
                (t_open - t_start).as_secs_f64() * 1000.0,
                (b_e - b_s).as_secs_f64() * 1000.0,
                (b_e - t_start).as_secs_f64() * 1000.0,
                ivs.len(),
                cols.len(),
                sha
            );
        } else {
            let b_s = Instant::now();
            let (starts, ends, cols) = rd.read_batch_views(&t0s, &t1s).expect("batch_views");
            let b_e = Instant::now();
            let total_events: usize = starts.iter().zip(ends.iter()).map(|(&a, &b)| (b - a).max(0) as usize).sum();
            let sha = sha256_batch_views(&starts, &ends, &cols);
            println!(
                "{{\"mode\":\"batch_views\",\"open_ms\":{:.4},\"batch_ms\":{:.4},\"total_ms\":{:.4},\"n_wins\":{},\"decoded_events\":{},\"total_events\":{},\"sha256\":\"{}\"}}",
                (t_open - t_start).as_secs_f64() * 1000.0,
                (b_e - b_s).as_secs_f64() * 1000.0,
                (b_e - t_start).as_secs_f64() * 1000.0,
                ivs.len(),
                cols.len(),
                total_events,
                sha
            );
        }
        return;
    }

    std::process::exit(2);
}
