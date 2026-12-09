use std::io::Write;
use unievent_evt::evt3_exact::{decode_parallel_cuts, decode_serial, even_cuts, fold_parallel, reference, Columns};

fn rng(s: &mut u64) -> u64 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    *s
}

fn fnv(h: u64, x: u16, y: u16, p: u8, t: i64) -> u64 {
    let h = (h ^ (x as u64 | (y as u64) << 16 | (p as u64) << 32)).wrapping_mul(0x100000001b3);
    (h ^ t as u64).wrapping_mul(0x100000001b3)
}

const STEPS: [u32; 12] = [0, 1, 2047, 2048, 2049, 3000, 4094, 4095, 4096, 4097, 6000, 8191];

struct Gen {
    w: Vec<u16>,
    marks: Vec<(usize, usize)>,
    steps: [u64; 12],
}

fn gen(seed: u64, long: bool) -> (Gen, u32, u32) {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    for _ in 0..4 {
        rng(&mut s);
    }
    let (wd, ht) = [(1280u32, 720u32), (640, 480), (304, 240), (1280, 720), (346, 260)][(rng(&mut s) % 5) as usize];
    let mut g = Gen { w: Vec::new(), marks: Vec::new(), steps: [0; 12] };
    let junk = rng(&mut s) % 4;
    for _ in 0..junk {
        let v = rng(&mut s) as u16;
        g.w.push(if v >> 12 == 8 { v & 0x7FFF } else { v });
    }
    let mut hi = (rng(&mut s) % 4096) as u32;
    if rng(&mut s) % 8 == 0 {
        hi = 4090 + (rng(&mut s) % 6) as u32;
    }
    g.w.push(0x8000 | hi as u16);
    let len = if long { 40_000 + (rng(&mut s) % 260_000) as usize } else { 4 + (rng(&mut s) % 400) as usize };
    let quiet = rng(&mut s) % 3 == 0;
    while g.w.len() < len {
        let r = rng(&mut s);
        let k = r % 1000;
        let c = (r >> 16) as u16 & 0xFFF;
        let r2 = r >> 32;
        if k < 190 {
            g.w.push((r2 % (ht as u64 + 40)) as u16 & 0x7FF);
        } else if k < 450 {
            g.w.push(0x2000 | c);
        } else if k < 530 {
            g.w.push(0x6000 | c);
        } else if k < 560 {
            g.w.push(0x8000 | hi as u16);
        } else if k < 600 {
            hi = (hi + 1) & 0xFFF;
            g.w.push(0x8000 | hi as u16);
        } else if k < 606 + if long { 0 } else { 10 } {
            let i = (r2 % 12) as usize;
            g.steps[i] += 1;
            hi = (hi + STEPS[i]) & 0xFFF;
            g.marks.push((g.w.len(), i));
            g.w.push(0x8000 | hi as u16);
        } else if k < 608 {
            hi = 4093 + (r2 % 3) as u32;
            g.marks.push((g.w.len(), 12));
            g.w.push(0x8000 | hi as u16);
        } else if k < 720 {
            if r2 & 3 != 0 {
                g.w.push(0x3000 | (r2 >> 2) as u16 % (wd as u16 + 40) & 0x7FF | (r2 >> 20) as u16 & 0x800);
            }
            let m = r2 >> 4;
            g.w.push(0x4000 | m as u16 & 0xFFF);
            match (r2 >> 40) % 16 {
                0 => g.w.push(0x2000 | c),
                1 => {
                    g.w.push(0x4000 | (m >> 12) as u16 & 0xFFF);
                    g.w.push(0x8000 | hi as u16);
                }
                _ => {
                    g.w.push(0x4000 | (m >> 12) as u16 & 0xFFF);
                    g.w.push(0x5000 | (m >> 24) as u16 & 0xFF);
                }
            }
        } else if k < 760 && !quiet {
            g.w.push(0xE000 | c);
            match (r2 >> 3) % 8 {
                0..=2 => {}
                3 | 4 => g.w.extend_from_slice(&[0xF000 | c, 0xF000, 0x7000 | (c & 0xF)]),
                5 => g.w.push(0xF000 | c),
                6 => g.w.extend_from_slice(&[0xF000 | c, 0xF001]),
                _ => g.w.extend_from_slice(&[0xF000 | c, 0x2000 | c, 0x6000 | c]),
            }
        } else if k < 780 {
            g.w.push(0x1000 | c);
        } else if k < 800 {
            g.w.push(0xA000 | c);
        } else if k < 830 && !quiet {
            g.w.push(r2 as u16);
        } else {
            g.w.push(0x2000 | c & 0x7FF | (r2 as u16 & 0x800));
        }
    }
    g.w.truncate(len);
    let tail = rng(&mut s) % 5;
    const END: [u16; 17] = [0xE000, 0xE001, 0xF000, 0x7000, 0x4001, 0x5001, 0x3010, 0x2008, 0x0005, 0x6009, 0x1000, 0xA000, 0x8000, 0x9000, 0xB000, 0xC000, 0xD000];
    for _ in 0..tail {
        let v = END[(rng(&mut s) % 17) as usize];
        if v == 0x8000 {
            let i = (rng(&mut s) % 12) as usize;
            g.steps[i] += 1;
            hi = (hi + STEPS[i]) & 0xFFF;
            g.marks.push((g.w.len(), i));
            g.w.push(0x8000 | hi as u16);
        } else {
            g.w.push(v);
        }
    }
    (g, wd, ht)
}

fn oe_cut(w: &[u16]) -> usize {
    let Some(mut p) = w.iter().position(|&v| v >> 12 == 8) else { return w.len() };
    let n = w.len();
    while p < n {
        match w[p] >> 12 {
            4 => {
                if p + 3 > n {
                    return n;
                }
                p += 3;
            }
            0xE => {
                if p + 4 > n {
                    return p;
                }
                p += if w[p + 1] >> 12 == 0xF { 4 } else { 1 };
            }
            _ => p += 1,
        }
    }
    n
}

fn hash_cols(cs: &[Columns]) -> (u64, u64) {
    let mut h = 0xcbf29ce484222325u64;
    let mut n = 0u64;
    for c in cs {
        for i in 0..c.len() {
            h = fnv(h, c.x[i], c.y[i], c.p[i], c.t[i]);
        }
        n += c.len() as u64;
    }
    (n, h)
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let lo: u64 = a[1].parse().unwrap();
    let hi: u64 = a[2].parse().unwrap();
    let out = &a[3];
    let mut bf = std::io::BufWriter::new(std::fs::File::create(format!("{out}.words")).unwrap());
    let mut ef = std::io::BufWriter::new(std::fs::File::create(format!("{out}.want")).unwrap());
    let (mut streams, mut layouts, mut par_bad, mut clk_bad, mut uncert, mut ref_bad, mut fold_bad, mut fast_used, mut eof_rule, mut oe_written) = (0u64, 0u64, 0u64, 0u64, 0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
    let mut steps = [0u64; 12];
    let mut end_cov = [[0u64; 4]; 16];
    let mut cut_cov = [[0u64; 6]; 16];
    let mut step_at_cut = [0u64; 13];
    let (mut holds_false, mut tails, mut words) = (0u64, 0u64, 0u64);
    let mut first_bad: Vec<u64> = Vec::new();
    for seed in lo..hi {
        let long = seed % 100 == 37;
        let (g, wd, ht) = gen(seed, long);
        let w = &g.w;
        let n = w.len();
        streams += 1;
        words += n as u64;
        for (i, s) in g.steps.iter().enumerate() {
            steps[i] += s;
        }
        for k in 0..4.min(n) {
            end_cov[(w[n - 1 - k] >> 12) as usize][k] += 1;
        }
        let (cols, ck) = decode_serial(w, wd, ht);
        holds_false += !ck.hypothesis_holds() as u64;
        tails += (ck.tail > 0) as u64;
        let want = hash_cols(std::slice::from_ref(&cols));
        let mut rh = (0u64, 0xcbf29ce484222325u64);
        reference(w, wd, ht, |x, y, p, t| {
            rh.0 += 1;
            rh.1 = fnv(rh.1, x, y, p, t);
        });
        let mut bad = rh != want;
        ref_bad += bad as u64;
        let mut r = seed ^ 0x5555;
        let mut lays: Vec<Vec<usize>> = Vec::new();
        let k = 1 + (rng(&mut r) % 7) as usize;
        lays.push((0..k).map(|_| (rng(&mut r) % n as u64) as usize).collect());
        lays.push((1..=5).filter(|&d| d < n).map(|d| n - d).collect());
        if !g.marks.is_empty() {
            let m = g.marks[(rng(&mut r) % g.marks.len() as u64) as usize].0;
            lays.push(vec![m.saturating_sub(1), m, m + 1, m + 2]);
            lays.push(g.marks.iter().flat_map(|&(m, _)| [m, m + 1]).collect());
        }
        lays.push(even_cuts(w, 2 + (rng(&mut r) % 7) as usize));
        if long {
            lays.push(even_cuts(w, 64));
        }
        for cuts in &lays {
            let d = decode_parallel_cuts(w, cuts, wd, ht);
            layouts += 1;
            let pb = hash_cols(&d.blocks) != want;
            let cb = d.clock != ck;
            par_bad += pb as u64;
            clk_bad += cb as u64;
            uncert += !d.certified as u64;
            bad |= pb | cb | !d.certified;
            for &j in cuts {
                for o in 0..6 {
                    let q = j + o;
                    if q >= 3 && q - 3 < n {
                        cut_cov[(w[q - 3] >> 12) as usize][o] += 1;
                    }
                }
            }
            for &j in d.bounds.iter().skip(1).take(d.bounds.len().saturating_sub(2)) {
                for &(m, i) in &g.marks {
                    if m == j || m + 1 == j {
                        step_at_cut[i] += 1;
                    }
                }
            }
        }
        let fc = &lays[0];
        let fr = fold_parallel(w, fc, wd, ht, Columns::default, |a: &mut Columns, x, y, p, t| {
            a.x.extend_from_slice(x);
            a.y.extend_from_slice(y);
            a.p.extend_from_slice(p);
            a.t.extend_from_slice(t);
        });
        if let Some((v, pl, ok)) = fr {
            let fb = hash_cols(&v) != want || pl.clock != ck || !ok;
            fold_bad += fb as u64;
            fast_used += pl.fast as u64;
            bad |= fb;
        }
        let cut = oe_cut(w);
        eof_rule += (cut < n) as u64;
        if !long || seed % 1000 == 37 {
            let (oc, _) = decode_serial(&w[..cut], wd, ht);
            let oh = hash_cols(std::slice::from_ref(&oc));
            bf.write_all(&(n as u32).to_le_bytes()).unwrap();
            bf.write_all(&wd.to_le_bytes()).unwrap();
            bf.write_all(&ht.to_le_bytes()).unwrap();
            for &v in w.iter() {
                bf.write_all(&v.to_le_bytes()).unwrap();
            }
            ef.write_all(&seed.to_le_bytes()).unwrap();
            ef.write_all(&oh.0.to_le_bytes()).unwrap();
            ef.write_all(&oh.1.to_le_bytes()).unwrap();
            oe_written += 1;
        }
        if bad && first_bad.len() < 20 {
            first_bad.push(seed);
        }
    }
    bf.flush().unwrap();
    ef.flush().unwrap();
    let mn_end = end_cov.iter().enumerate().flat_map(|(t, r)| r.iter().map(move |&c| (c, t))).min().unwrap();
    let mn_cut = cut_cov.iter().enumerate().flat_map(|(t, r)| r.iter().map(move |&c| (c, t))).min().unwrap();
    println!(
        "{{\"lo\":{lo},\"hi\":{hi},\"streams\":{streams},\"words\":{words},\"layouts\":{layouts},\"reference_differs\":{ref_bad},\"parallel_differs\":{par_bad},\"clock_differs\":{clk_bad},\"uncertified\":{uncert},\"fold_differs\":{fold_bad},\"fold_fast_plan\":{fast_used},\"streams_hypothesis_false\":{holds_false},\"streams_with_tail\":{tails},\"streams_openeb_eof_rule\":{eof_rule},\"openeb_records\":{oe_written},\"planted_steps\":{steps:?},\"planted_step_at_cut\":{step_at_cut:?},\"min_end_count_and_type\":[{},{}],\"min_cut_count_and_type\":[{},{}],\"end_cov\":{end_cov:?},\"cut_cov\":{cut_cov:?},\"first_bad\":{first_bad:?}}}", mn_end.0, mn_end.1, mn_cut.0, mn_cut.1
    );
}
