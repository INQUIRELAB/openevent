use std::time::Instant;
use unievent_store::*;

fn med(v: &mut Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn pct(v: &[f64], q: f64) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    s[((s.len() as f64 - 1.0) * q).round() as usize]
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (src, dst, w, h, reps) = (&a[1], &a[2], a[3].parse::<u32>().unwrap(), a[4].parse::<u32>().unwrap(), a[5].parse::<usize>().unwrap());
    let raw = std::fs::read(src).unwrap();
    let n = raw.len() / 16;
    let mut ev = vec![Event::default(); n];
    unsafe { std::ptr::copy_nonoverlapping(raw.as_ptr(), ev.as_mut_ptr() as *mut u8, n * 16) };
    drop(raw);
    for e in ev.iter_mut() {
        e.pad = 0;
    }
    let t = Instant::now();
    let b = encode(&ev, w, h).unwrap();
    let enc_s = t.elapsed().as_secs_f64();
    std::fs::write(dst, &b).unwrap();
    let hd = header(&b).unwrap();
    let ok_par = decode(&b).unwrap() == ev;
    let ok_ser = decode_serial(&b).unwrap() == ev;
    let pool1 = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    let mut s1 = Vec::new();
    let mut sa = Vec::new();
    for _ in 0..reps {
        let t = Instant::now();
        let o = decode_serial(&b).unwrap();
        s1.push(t.elapsed().as_secs_f64());
        std::hint::black_box(&o);
        drop(o);
        let t = Instant::now();
        let o = decode(&b).unwrap();
        sa.push(t.elapsed().as_secs_f64());
        std::hint::black_box(&o);
    }
    let _ = pool1;
    let mut reuse = vec![Event::default(); n];
    let mut s1r = Vec::new();
    for _ in 0..reps {
        let t = Instant::now();
        decode_serial_into(&b, &mut reuse).unwrap();
        s1r.push(t.elapsed().as_secs_f64());
        std::hint::black_box(&reuse);
    }
    let ok_reuse = reuse == ev;
    let mut sk = Vec::new();
    let mut tsum = 0i64;
    for _ in 0..reps {
        let t = Instant::now();
        let mut acc = 0i64;
        let mut cnt = 0usize;
        for_each_block(&b, |blk| {
            cnt += blk.len();
            for e in blk {
                acc = acc.wrapping_add(e.t);
            }
        })
        .unwrap();
        sk.push(t.elapsed().as_secs_f64());
        tsum = std::hint::black_box(acc) ^ cnt as i64;
    }
    drop(reuse);
    let mut st = Store::open(dst).unwrap();
    let (t0, t1) = (hd.t_min, hd.t_max);
    let mut seed = 12345u64;
    let mut lat = Vec::new();
    let mut ok_win = true;
    let mut win_events = 0usize;
    let wins = 200usize;
    let span = 33_000i64;
    let mut starts = Vec::new();
    for _ in 0..wins {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = (seed >> 11) as f64 / (1u64 << 53) as f64;
        starts.push(t0 + ((t1 - t0 - span).max(1) as f64 * u) as i64);
    }
    for &s in &starts {
        let t = Instant::now();
        let o = st.window(s, s + span).unwrap();
        lat.push(t.elapsed().as_secs_f64() * 1e3);
        win_events += o.len();
        let lo = ev.partition_point(|e| e.t < s);
        let hi = ev.partition_point(|e| e.t < s + span);
        if o[..] != ev[lo..hi] {
            ok_win = false;
        }
    }
    let wmed = { let mut l = lat.clone(); med(&mut l) };
    println!(
        "{{\"src\":\"{}\",\"events\":{},\"bytes\":{},\"bits_per_event\":{:.4},\"blocks\":{},\"monotonic\":{},\"encode_s\":{:.4},\"roundtrip_parallel\":{},\"roundtrip_serial\":{},\"decode_1t_s\":{:.5},\"decode_1t_mev_s\":{:.1},\"decode_all_s\":{:.5},\"decode_all_mev_s\":{:.1},\"threads\":{},\"win_ms_median\":{:.4},\"win_ms_p99\":{:.4},\"win_events_mean\":{:.0},\"windows_equal\":{},\"decode_1t_reused_mev_s\":{:.1},\"roundtrip_reused\":{},\"decode_1t_sink_mev_s\":{:.1},\"tsum\":{}}}",
        src, n, b.len(), b.len() as f64 * 8.0 / n as f64, hd.blocks, hd.monotonic(), enc_s, ok_par, ok_ser,
        med(&mut s1.clone()), n as f64 / med(&mut s1) / 1e6, med(&mut sa.clone()), n as f64 / med(&mut sa) / 1e6,
        rayon::current_num_threads(), wmed, pct(&lat, 0.99), win_events as f64 / wins as f64, ok_win, n as f64 / med(&mut s1r) / 1e6, ok_reuse, n as f64 / med(&mut sk) / 1e6, tsum
    );
}
