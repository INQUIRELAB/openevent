use std::time::Instant;
use unievent_evt::evt3_exact::{boundary, decode, even_cuts, fold_parallel, reference, start, Clock, Cols, Columns, SLACK};

const CAP: usize = 8192;
const B: u64 = 0x9E37_79B9_7F4A_7C15 | 1;

fn load(path: &str) -> (Vec<u16>, u32, u32) {
    let b = std::fs::read(path).expect("read");
    let mut pos = 0;
    let (mut w, mut h) = (1280u32, 720u32);
    while pos < b.len() && b[pos] == b'%' {
        let nl = b[pos..].iter().position(|&c| c == b'\n').map(|k| pos + k + 1).unwrap_or(b.len());
        let line = String::from_utf8_lossy(&b[pos..nl]).to_string();
        for part in line.split(|c| c == ';' || c == ' ' || c == '\n' || c == '\r') {
            if let Some(v) = part.strip_prefix("width=") {
                w = v.trim().parse().unwrap_or(w);
            }
            if let Some(v) = part.strip_prefix("height=") {
                h = v.trim().parse().unwrap_or(h);
            }
        }
        if let Some(g) = line.strip_prefix("% geometry ") {
            let mut it = g.trim().split('x');
            if let (Some(a), Some(c)) = (it.next(), it.next()) {
                w = a.trim().parse().unwrap_or(w);
                h = c.trim().parse().unwrap_or(h);
            }
        }
        let end = b[pos..nl].starts_with(b"% end");
        pos = nl;
        if end {
            break;
        }
    }
    if let Ok(v) = std::env::var("W") {
        w = v.parse().unwrap();
    }
    if let Ok(v) = std::env::var("H") {
        h = v.parse().unwrap();
    }
    (b[pos..].chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect(), w, h)
}

fn fnv(h: u64, x: u16, y: u16, p: u8, t: i64) -> u64 {
    let h = (h ^ (x as u64 | (y as u64) << 16 | (p as u64) << 32)).wrapping_mul(0x100000001b3);
    (h ^ t as u64).wrapping_mul(0x100000001b3)
}

fn mix(x: u16, y: u16, p: u8, t: i64) -> u64 {
    let mut z = (x as u64 | (y as u64) << 16 | (p as u64) << 32) ^ (t as u64).rotate_left(23).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
struct P {
    h: u64,
    pw: u64,
    n: u64,
    xs: u64,
}

impl P {
    fn push(&mut self, x: u16, y: u16, p: u8, t: i64) {
        self.h = self.h.wrapping_mul(B).wrapping_add(mix(x, y, p, t));
        self.pw = self.pw.wrapping_mul(B);
        self.n += 1;
        self.xs += x as u64;
    }
    fn new() -> P {
        P { h: 0, pw: 1, n: 0, xs: 0 }
    }
    fn then(self, o: P) -> P {
        P { h: self.h.wrapping_mul(o.pw).wrapping_add(o.h), pw: self.pw.wrapping_mul(o.pw), n: self.n + o.n, xs: self.xs + o.xs }
    }
}

fn serial(w: &[u16], wd: u32, ht: u32, mode: &str) -> (u64, u64, u64, Clock) {
    let (mut bx, mut by, mut bp, mut bt) = (vec![0u16; CAP + SLACK], vec![0u16; CAP + SLACK], vec![0u8; CAP + SLACK], vec![0i64; CAP + SLACK]);
    let o = Cols { x: bx.as_mut_ptr(), y: by.as_mut_ptr(), p: bp.as_mut_ptr(), t: bt.as_mut_ptr() };
    let (mut n, mut xs, mut h) = (0u64, 0u64, 0xcbf29ce484222325u64);
    let mut clk = Clock::default();
    let Some((mut pos, mut s)) = start(w) else { return (0, 0, h, clk) };
    if mode == "mat" {
        let mut c = Columns::default();
        c.x.reserve(w.len());
        c.y.reserve(w.len());
        c.p.reserve(w.len());
        c.t.reserve(w.len());
        while pos < w.len() {
            let k = c.x.len();
            c.x.reserve(CAP + SLACK);
            c.y.reserve(CAP + SLACK);
            c.p.reserve(CAP + SLACK);
            c.t.reserve(CAP + SLACK);
            unsafe {
                let oo = Cols { x: c.x.as_mut_ptr().add(k), y: c.y.as_mut_ptr().add(k), p: c.p.as_mut_ptr().add(k), t: c.t.as_mut_ptr().add(k) };
                let got = decode(w, &mut pos, &mut s, &mut clk, oo, CAP + SLACK, wd, ht);
                c.x.set_len(k + got);
                c.y.set_len(k + got);
                c.p.set_len(k + got);
                c.t.set_len(k + got);
            }
        }
        n = c.len() as u64;
        xs = c.x.iter().map(|&v| v as u64).sum();
        return (n, xs, h, clk);
    }
    while pos < w.len() {
        let k = unsafe { decode(w, &mut pos, &mut s, &mut clk, o, CAP + SLACK, wd, ht) };
        n += k as u64;
        if mode == "hash" {
            for i in 0..k {
                h = fnv(h, bx[i], by[i], bp[i], bt[i]);
            }
        }
        for &v in &bx[..k] {
            xs += v as u64;
        }
    }
    clk.finish(w, &s);
    (n, xs, h, clk)
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Ev {
    x: u16,
    y: u16,
    p: i16,
    t: i64,
}

#[inline(never)]
fn to_aos(dst: &mut [Ev], x: &[u16], y: &[u16], p: &[u8], t: &[i64]) {
    let n = x.len();
    let (dst, y, p, t) = (&mut dst[..n], &y[..n], &p[..n], &t[..n]);
    for i in 0..n {
        dst[i] = Ev { x: x[i], y: y[i], p: p[i] as i16, t: t[i] };
    }
}

fn serial_aos(w: &[u16], wd: u32, ht: u32, dst: &mut [Ev]) -> (u64, Clock) {
    let (mut bx, mut by, mut bp, mut bt) = (vec![0u16; CAP + SLACK], vec![0u16; CAP + SLACK], vec![0u8; CAP + SLACK], vec![0i64; CAP + SLACK]);
    let o = Cols { x: bx.as_mut_ptr(), y: by.as_mut_ptr(), p: bp.as_mut_ptr(), t: bt.as_mut_ptr() };
    let mut clk = Clock::default();
    let Some((mut pos, mut s)) = start(w) else { return (0, clk) };
    let mut n = 0usize;
    while pos < w.len() {
        let k = unsafe { decode(w, &mut pos, &mut s, &mut clk, o, CAP + SLACK, wd, ht) };
        to_aos(&mut dst[n..n + k], &bx[..k], &by[..k], &bp[..k], &bt[..k]);
        n += k;
    }
    clk.finish(w, &s);
    (n as u64, clk)
}

fn serial_aos2(w: &[u16], wd: u32, ht: u32, dst: &mut [Ev]) -> (u64, Clock) {
    let mut clk = Clock::default();
    let Some((mut pos, mut s)) = start(w) else { return (0, clk) };
    let mut n = 0usize;
    let out = dst.as_mut_ptr() as *mut unievent_evt::evt3_exact::EventCD;
    while pos < w.len() {
        n += unsafe { unievent_evt::evt3_exact::decode_aos(w, &mut pos, &mut s, &mut clk, out.add(n), dst.len() - n, wd, ht) };
    }
    clk.finish(w, &s);
    (n as u64, clk)
}

fn aos_fnv(v: &[Ev]) -> (u64, u64) {
    let mut h = 0xcbf29ce484222325u64;
    let mut xs = 0u64;
    for e in v {
        h = fnv(h, e.x, e.y, e.p as u8, e.t);
        xs += e.x as u64;
    }
    (h, xs)
}

fn par_xsum(w: &[u16], cuts: &[usize], wd: u32, ht: u32) -> (u64, u64, bool, Clock) {
    let Some((v, pl, ok)) = fold_parallel(w, cuts, wd, ht, || (0u64, 0u64), |a, x, _, _, _| {
        a.0 += x.len() as u64;
        for &v in x {
            a.1 += v as u64;
        }
    }) else {
        return (0, 0, true, Clock::default());
    };
    (v.iter().map(|a| a.0).sum(), v.iter().map(|a| a.1).sum(), ok, pl.clock)
}

fn par_mat(w: &[u16], cuts: &[usize], wd: u32, ht: u32) -> (u64, u64, bool, Clock) {
    let d = unievent_evt::evt3_exact::decode_parallel_cuts(w, cuts, wd, ht);
    let n: u64 = d.blocks.iter().map(|c| c.len() as u64).sum();
    (n, 0, d.certified, d.clock)
}

fn par_p(w: &[u16], cuts: &[usize], wd: u32, ht: u32) -> (P, bool, Clock, usize, bool) {
    let (v, pl, ok) = fold_parallel(w, cuts, wd, ht, P::new, |a, x, y, p, t| {
        for i in 0..x.len() {
            a.push(x[i], y[i], p[i], t[i]);
        }
    })
    .unwrap();
    (v.into_iter().fold(P::new(), |a, b| a.then(b)), ok, pl.clock, pl.bounds.len() - 1, pl.fast)
}

fn rng(s: &mut u64) -> u64 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    *s
}

fn clock_json(c: &Clock) -> String {
    format!("{{\"high_changes\":{},\"wraps\":{},\"bad\":{},\"max_adv_ticks\":{},\"max_gap_s\":{:.6},\"hypothesis_holds\":{}}}", c.changes, c.wraps, c.bad, c.max_adv, c.max_gap_us() as f64 / 1e6, c.hypothesis_holds())
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (file, mode) = (&a[1], a[2].as_str());
    let reps: usize = a.get(3).map(|v| v.parse().unwrap()).unwrap_or(5);
    let warm: usize = a.get(4).map(|v| v.parse().unwrap()).unwrap_or(1);
    let threads: usize = std::env::var("THREADS").ok().map(|v| v.parse().unwrap()).unwrap_or(1);
    let (w, wd, ht) = load(file);
    if mode == "pause" {
        let mut mid = w.len() / 2;
        while mid + 1 < w.len() && !(w[mid] >> 12 == 8 && w[mid + 1] >> 12 == 6 && boundary(&w, mid)) {
            mid += 1;
        }
        let hprev = (0..mid).rev().find(|&i| w[i] >> 12 == 8).map(|i| (w[i] & 0xFFF) as u32).unwrap();
        let a0 = ((w[mid] & 0xFFF) as u32 + 4096 - hprev) % 4096;
        let mut t0s = Vec::new();
        reference(&w, wd, ht, |_, _, _, t| t0s.push(t));
        let mut e_mid = 0usize;
        reference(&w[..mid], wd, ht, |_, _, _, _| e_mid += 1);
        let mut seed = 77u64;
        for m in [1u32, 1024, 2000, 2047, 2048, 2049, 3000, 4095, 4096, 4097, 6000, 8192] {
            let mut w2 = w.clone();
            for v in w2[mid..].iter_mut() {
                if *v >> 12 == 8 {
                    *v = 0x8000 | (((*v & 0xFFF) as u32 + m) & 0xFFF) as u16;
                }
            }
            let mut rp = P::new();
            let mut i = 0usize;
            let mut wrong = 0usize;
            let shift = m as i64 * 4096;
            reference(&w2, wd, ht, |x, y, p, t| {
                rp.push(x, y, p, t);
                let want = t0s[i] + if i >= e_mid { shift } else { 0 };
                wrong += (t != want) as usize;
                i += 1;
            });
            let (_, _, _, c1) = serial(&w2, wd, ht, "xsum");
            let mut par_ok = true;
            for _ in 0..20 {
                let k = 1 + (rng(&mut seed) % 64) as usize;
                let mut cuts: Vec<usize> = (0..k).map(|_| (rng(&mut seed) % w2.len() as u64) as usize).collect();
                cuts.push(mid);
                let (pp, ok, c, _, _) = par_p(&w2, &cuts, wd, ht);
                par_ok &= pp == rp && ok && c == c1;
            }
            let adv = a0 + m;
            println!(
                r#"{{"mode":"pause","file":"{}","cut_word":{},"shift_ticks":{},"true_adv_ticks":{},"true_gap_s":{:.6},"events":{},"events_after_cut":{},"events_time_wrong":{},"parallel_equals_serial_20_layouts":{},"clock":{},"theorem_predicts_exact":{}}}"#,
                file, mid, m, adv, adv as f64 * 4096e-6, i, i - e_mid, wrong, par_ok, clock_json(&c1), adv <= 2048
            );
        }
        return;
    }
    if mode == "verify" {
        let layouts: usize = std::env::var("LAYOUTS").ok().map(|v| v.parse().unwrap()).unwrap_or(100);
        let t0 = Instant::now();
        let mut rp = P::new();
        let mut rh = 0xcbf29ce484222325u64;
        reference(&w, wd, ht, |x, y, p, t| {
            rp.push(x, y, p, t);
            rh = fnv(rh, x, y, p, t);
        });
        let (n1, xs1, h1, c1) = serial(&w, wd, ht, "hash");
        let serial_ok = n1 == rp.n && xs1 == rp.xs && h1 == rh;
        let mut bad_layouts = 0usize;
        let mut uncert = 0usize;
        let mut clock_mismatch = 0usize;
        let mut runs = 0usize;
        let mut max_blocks = 0usize;
        let mut seed = 0x1234_5678_9abc_def1u64 ^ w.len() as u64;
        let mut fast_used = 0usize;
        let mut check = |cuts: Vec<usize>, bad: &mut usize, unc: &mut usize, cm: &mut usize, mb: &mut usize| {
            let (p, ok, c, k, fast) = par_p(&w, &cuts, wd, ht);
            fast_used += fast as usize;
            *bad += (p != rp) as usize;
            *unc += (!ok) as usize;
            *cm += (c != c1) as usize;
            *mb = (*mb).max(k);
        };
        for t in [2usize, 3, 7, 16, 64, 256] {
            check(even_cuts(&w, t), &mut bad_layouts, &mut uncert, &mut clock_mismatch, &mut max_blocks);
            runs += 1;
        }
        let wraps: Vec<usize> = {
            let mut v = Vec::new();
            let mut last: Option<u32> = None;
            for (i, &x) in w.iter().enumerate() {
                if x >> 12 == 8 {
                    let c = (x & 0xFFF) as u32;
                    if let Some(l) = last {
                        if c != l {
                            v.push(i);
                            v.push(i + 1);
                        }
                    }
                    last = Some(c);
                }
            }
            v
        };
        let wrap_cuts: Vec<usize> = wraps.iter().copied().step_by((wraps.len() / 512).max(1)).collect();
        check(wrap_cuts, &mut bad_layouts, &mut uncert, &mut clock_mismatch, &mut max_blocks);
        runs += 1;
        for _ in 0..layouts {
            let k = 1 + (rng(&mut seed) % 200) as usize;
            let cuts: Vec<usize> = (0..k).map(|_| (rng(&mut seed) % w.len().max(1) as u64) as usize).collect();
            check(cuts, &mut bad_layouts, &mut uncert, &mut clock_mismatch, &mut max_blocks);
            runs += 1;
        }
        println!(
            "{{\"mode\":\"verify\",\"file\":\"{}\",\"width\":{},\"height\":{},\"words\":{},\"events\":{},\"x_sum\":{},\"fnv\":\"{:016x}\",\"serial_fast_equals_reference\":{},\"layouts\":{},\"layouts_differing\":{},\"layouts_uncertified\":{},\"layouts_clock_differs\":{},\"max_blocks\":{},\"layouts_fast_plan\":{},\"clock\":{},\"seconds\":{:.1}}}",
            file, wd, ht, w.len(), rp.n, rp.xs, rh, serial_ok, runs, bad_layouts, uncert, clock_mismatch, max_blocks, fast_used, clock_json(&c1), t0.elapsed().as_secs_f64()
        );
        return;
    }
    let mut times = Vec::new();
    let (mut n, mut xs, mut h, mut ok, mut clk) = (0, 0, 0, true, Clock::default());
    let mut dst: Vec<Ev> = Vec::new();
    if mode == "aos" || mode == "aos2" {
        let cnt = serial(&w, wd, ht, "xsum").0 as usize;
        dst = vec![Ev { x: 1, y: 1, p: 1, t: 1 }; cnt + 2 * SLACK + 256];
    }
    for r in 0..warm + reps {
        let t0 = Instant::now();
        let out = match mode {
            "aos" => {
                let (k, c) = serial_aos(&w, wd, ht, &mut dst);
                (k, 0, 0, true, c)
            }
            "aos2" => {
                let (k, c) = serial_aos2(&w, wd, ht, &mut dst);
                (k, 0, 0, true, c)
            }
            "par_xsum" => {
                let (a1, b1, c1, d1) = par_xsum(&w, &even_cuts(&w, threads), wd, ht);
                (a1, b1, 0, c1, d1)
            }
            "par_mat" => {
                let (a1, b1, c1, d1) = par_mat(&w, &even_cuts(&w, threads), wd, ht);
                (a1, b1, 0, c1, d1)
            }
            m => {
                let (a1, b1, c1, d1) = serial(&w, wd, ht, m);
                (a1, b1, c1, true, d1)
            }
        };
        let dt = t0.elapsed().as_secs_f64();
        (n, xs, h, ok, clk) = out;
        if r >= warm {
            times.push(dt);
        }
    }
    if mode == "aos" || mode == "aos2" {
        (h, xs) = aos_fnv(&dst[..n as usize]);
    }
    let mut so = times.clone();
    so.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med = so[so.len() / 2];
    let ts: Vec<String> = times.iter().map(|t| format!("{:.6}", t)).collect();
    println!(
        "{{\"lib\":\"ours_exact\",\"mode\":\"{}\",\"threads\":{},\"file\":\"{}\",\"words\":{},\"events\":{},\"x_sum\":{},\"hash\":\"{:016x}\",\"certified\":{},\"reps\":{},\"median_s\":{:.6},\"mev_per_s\":{:.3},\"clock\":{},\"times_s\":[{}]}}",
        mode, threads, file, w.len(), n, xs, h, ok, reps, med, n as f64 / med / 1e6, clock_json(&clk), ts.join(",")
    );
}
