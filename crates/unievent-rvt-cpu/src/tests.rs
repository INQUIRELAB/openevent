use super::*;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

fn word(t: u16, c: u32) -> u16 {
    (t << 12) | (c & 0xFFF) as u16
}

fn gen_evt3(seed: u64, n: usize, h: u32, w: u32, l: i64, outside: bool, back: bool) -> Vec<u16> {
    let mut r = Rng(seed | 1);
    let mut v = Vec::with_capacity(n + 16);
    for _ in 0..r.below(4) {
        v.push(word(r.below(8) as u16, r.below(4096) as u32));
    }
    let mut hv = r.below(4096) as u32;
    v.push(word(8, hv));
    let mut loops = 0i64;
    let shift = ((hv as i64 - 1).max(0)) << 12;
    while v.len() < n {
        let k = r.below(100);
        if k < 3 {
            let step = if r.below(10) == 0 { 0 } else { 1 + r.below(3) as u32 };
            let nh = (hv + step) % 4096;
            if nh < hv {
                loops += 1;
            }
            hv = nh;
            v.push(word(8, hv));
        } else if back && k < 4 {
            v.push(word(8, hv.saturating_sub(5)));
        } else if k < 12 {
            let base = ((loops << 24) | ((hv as i64) << 12)) - shift;
            let low = if r.below(3) == 0 {
                let e = (base / l + 1) * l - 1 - base;
                if (0..4096).contains(&e) { e as u32 } else { r.below(4096) as u32 }
            } else {
                r.below(4096) as u32
            };
            v.push(word(6, low));
        } else if k < 30 {
            let y = if r.below(20) == 0 { h + r.below(8) as u32 } else { r.below(h as u64) as u32 };
            v.push(word(if r.below(25) == 0 { 1 } else { 0 }, y));
        } else if k < 60 {
            let x = if outside && r.below(500) == 0 { w + 3 } else { r.below(w as u64) as u32 };
            v.push(word(2, x | ((r.below(2) as u32) << 11)));
        } else if k < 70 {
            let x = r.below(w as u64) as u32;
            v.push(word(3, x | ((r.below(2) as u32) << 11)));
        } else if k < 92 {
            v.push(word(4, r.below(4096) as u32));
            if r.below(8) != 0 {
                v.push(word(4, r.below(4096) as u32));
                v.push(word(if r.below(10) == 0 { 4 } else { 5 }, r.below(4096) as u32));
            }
        } else if k < 96 {
            v.push(word(5, r.below(4096) as u32));
        } else {
            v.push(word([7u16, 9, 10, 11, 12, 13, 14, 15][r.below(8) as usize], r.below(4096) as u32));
        }
    }
    v
}

fn ref_evt3(w: &[u16], h: u32, sw: u32) -> (Option<Vec<(u32, u32, u32, i64)>>, bool) {
    let n = w.len();
    let Some(f0) = w.iter().position(|&x| x >> 12 == 8) else { return (None, false) };
    let shift = ((cc(w, f0) as i64 - 1).max(0)) << 12;
    let (mut loops, mut prev) = (0i64, (cc(w, f0) as i32 - 1).max(0));
    let (mut base, mut low) = (0i64, 0i64);
    let (mut row, mut yv, mut hasvb, mut vbc, mut g) = (false, 0u32, false, 0u32, 0u32);
    let mut ev = Vec::new();
    let mut bad = false;
    for i in f0..n {
        let (t, c) = (ty(w, i), cc(w, i));
        match t {
            0 | 1 => {
                row = t == 0 && c < h;
                yv = c;
            }
            2 => {
                if row {
                    ev.push((c & 0x7FF, yv, (c >> 11) & 1, base + low));
                }
            }
            3 => {
                hasvb = true;
                vbc = c;
                g = 0;
            }
            4 => {
                if i + 2 < n && ty(w, i + 1) == 4 && ty(w, i + 2) == 5 && row {
                    let bx = (vbc & 0x7FF) + 32 * g;
                    g += 1;
                    if hasvb && bx + 32 <= sw {
                        let m = c | (cc(w, i + 1) << 12) | ((cc(w, i + 2) & 0xFF) << 24);
                        for bit in 0..32 {
                            if m >> bit & 1 == 1 {
                                ev.push((bx + bit, yv, (vbc >> 11) & 1, base + low));
                            }
                        }
                    }
                }
            }
            6 => low = c as i64,
            8 => {
                let hv = c as i32;
                let wr = prev >= hv + 2048;
                bad |= hv < prev && !wr;
                if wr {
                    loops += 1;
                }
                if hv != prev {
                    low = 0;
                }
                prev = hv;
                base = ((loops << 24) | ((hv as i64) << 12)) - shift;
            }
            _ => {}
        }
    }
    (Some(ev), bad)
}

fn ref_fill(ev: &[(u32, u32, u32, i64)], bad: bool, p: &Params) -> (Plan, Vec<u8>) {
    if bad {
        return (Plan::Fallback(Fallback::TimeHighOrder), vec![]);
    }
    if ev.is_empty() {
        return (Plan::Windows { windows: 0, events: 0 }, vec![]);
    }
    let (f, wo, ho) = (p.downsample, p.width, p.height);
    if ev.iter().any(|e| e.0 / f >= wo || e.1 / f >= ho) {
        return (Plan::Fallback(Fallback::OutsideGeometry), vec![]);
    }
    if !p.closed && ev.windows(2).any(|q| q[1].3 < q[0].3) {
        return (Plan::Fallback(Fallback::Unsorted), vec![]);
    }
    let l = p.window_us;
    let mut rm = i64::MIN;
    let ts: Vec<i64> = ev
        .iter()
        .map(|e| {
            if p.closed {
                rm = rm.max(e.3);
                rm
            } else {
                e.3
            }
        })
        .collect();
    let tmax = *ts.iter().max().unwrap();
    let nw = ((tmax + 1) as u64).div_ceil(l as u64) as usize;
    let mut lo = vec![i64::MAX; nw + 2];
    let mut hi = vec![i64::MIN; nw + 2];
    let c = p.closed as i64;
    for &t in &ts {
        let ww = ((t + c) / l) as usize;
        lo[ww] = lo[ww].min(t);
        hi[ww] = hi[ww].max(t);
        if p.closed && (t + 1) % l == 0 && ww >= 1 {
            lo[ww - 1] = lo[ww - 1].min(t);
            hi[ww - 1] = hi[ww - 1].max(t);
        }
    }
    let bins = p.bins as i64;
    let plane = (ho * wo) as usize;
    let cell = 2 * p.bins as usize * plane;
    let mut out = vec![0u8; nw * cell];
    let cut = p.cutoff as u8;
    let bump = |ww: usize, t: i64, pix: usize, out: &mut Vec<u8>| {
        let (l0, s) = (lo[ww], (hi[ww] - lo[ww]).max(1));
        let bb = ((t - l0) * bins / s).min(bins - 1) as usize;
        let cc = &mut out[ww * cell + bb * plane + pix];
        if p.closed {
            *cc = cc.wrapping_add(1);
        } else if *cc < cut {
            *cc += 1;
        }
    };
    for (e, &t) in ev.iter().zip(&ts) {
        let pix = (e.2 > 0) as usize * p.bins as usize * plane + (e.1 / f * wo) as usize + (e.0 / f) as usize;
        let ww = ((t + c) / l) as usize;
        if ww < nw {
            bump(ww, t, pix, &mut out);
        }
        if p.closed && (t + 1) % l == 0 && ww >= 1 && ww - 1 < nw {
            bump(ww - 1, t, pix, &mut out);
        }
    }
    if p.closed {
        for v in out.iter_mut() {
            *v = (*v).min(cut);
        }
    }
    (Plan::Windows { windows: nw as u64, events: ev.len() as u64 }, out)
}

static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn with_simd<R>(off: bool, f: impl FnOnce() -> R) -> R {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    NO_SIMD.store(off, std::sync::atomic::Ordering::Relaxed);
    let r = f();
    NO_SIMD.store(false, std::sync::atomic::Ordering::Relaxed);
    r
}

fn bytes16(w: &[u16]) -> Vec<u8> {
    w.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn check_evt3(w: &[u16], p: &Params, tag: &str) -> bool {
    let (ev, bad) = ref_evt3(w, p.sensor_height, p.sensor_width);
    let mut windows = false;
    let b = bytes16(w);
    for (t, off) in [(1usize, false), (1, true), (2, false), (3, true), (5, false), (8, false), (16, true)] {
        let mut out = Vec::new();
        let got = with_simd(off, || fill(&b, Format::Evt3, p, t, &mut out).unwrap());
        match &ev {
            None => assert_eq!(got, Plan::Fallback(Fallback::NoTimeHigh), "{tag} t={t}"),
            Some(ev) => {
                let (want, wo) = ref_fill(ev, bad, p);
                assert_eq!(got, want, "{tag} t={t}");
                if let Plan::Windows { windows: nw, .. } = want {
                    windows = nw > 1;
                    let m = nw as usize * p.window_bytes();
                    if m > 0 {
                        let first = (0..m).find(|&i| out[i] != wo[i]);
                        assert!(first.is_none(), "{tag} t={t}: first differing byte {:?} of {m}", first);
                    }
                }
            }
        }
    }
    windows
}

#[test]
fn evt3_matches_reference_closed_and_open() {
    let mut tensors = 0;
    for seed in 1..40u64 {
        let (h, w) = (24u32, 70u32);
        let l = 9_000 + (seed as i64 % 5) * 7_000;
        let words = gen_evt3(seed * 7919, 20_000 + (seed as usize % 7) * 5_000, h, w, l, false, false);
        for closed in [true, false] {
            for f in [1u32, 2] {
                let mut p = Params::rvt(h, w, f, closed);
                p.window_us = l;
                p.bins = 1 + (seed as u32 % 12);
                p.cutoff = (seed as u32 * 37) % 256;
                tensors += check_evt3(&words, &p, &format!("seed {seed} closed {closed} f {f}")) as usize;
            }
        }
    }
    assert!(tensors >= 70, "only {tensors} of 156 cases built tensors");
}

#[test]
fn evt3_fallbacks_match_reference() {
    for seed in 1..12u64 {
        let words = gen_evt3(seed * 104_729, 30_000, 20, 40, 12_000, true, false);
        check_evt3(&words, &Params { window_us: 12_000, ..Params::rvt(20, 40, 1, true) }, &format!("outside {seed}"));
        let words = gen_evt3(seed * 15_485_863, 30_000, 20, 40, 12_000, false, true);
        check_evt3(&words, &Params { window_us: 12_000, ..Params::rvt(20, 40, 1, true) }, &format!("back {seed}"));
    }
    check_evt3(&[word(2, 5), word(0, 3)], &Params::rvt(20, 40, 1, true), "no time high");
    check_evt3(&[word(8, 7), word(6, 3)], &Params::rvt(20, 40, 1, true), "no events");
}

#[test]
fn smaller_output_geometry_crops_through_fallback() {
    let words = gen_evt3(99, 40_000, 30, 64, 10_000, false, false);
    let p = Params { height: 10, width: 20, window_us: 10_000, ..Params::rvt(30, 64, 1, true) };
    check_evt3(&words, &p, "crop");
}

fn gen_dat(seed: u64, n: usize, h: u32, w: u32, l: i64, jitter: bool) -> Vec<[u32; 2]> {
    let mut r = Rng(seed | 1);
    let mut t = r.below(3 * l as u64) as i64;
    (0..n)
        .map(|_| {
            let k = r.below(40);
            if k == 0 {
                t = (t / l + 1) * l - 1;
            } else if k < 3 {
                t += r.below(4 * l as u64) as i64;
            } else {
                t += r.below(30) as i64;
            }
            let tt = if jitter && r.below(30) == 0 { (t - r.below(200) as i64).max(0) } else { t };
            let d = (r.below(w as u64) as u32) | ((r.below(h as u64) as u32) << 14) | ((r.below(2) as u32) << 28);
            [tt as u32, d]
        })
        .collect()
}

fn check_dat(rs: &[[u32; 2]], p: &Params, tag: &str) {
    let ev: Vec<(u32, u32, u32, i64)> = rs.iter().map(|q| (q[1] & 0x3FFF, (q[1] >> 14) & 0x3FFF, (q[1] >> 28) & 0xF, q[0] as i64)).collect();
    let (want, wo) = ref_fill(&ev, false, p);
    let b: Vec<u8> = rs.iter().flat_map(|q| q[0].to_le_bytes().into_iter().chain(q[1].to_le_bytes())).collect();
    for t in [1usize, 2, 4, 7, 16] {
        let mut out = Vec::new();
        let got = fill(&b, Format::Dat, p, t, &mut out).unwrap();
        assert_eq!(got, want, "{tag} t={t}");
        if let Plan::Windows { windows, .. } = want {
            let m = windows as usize * p.window_bytes();
            assert!(out[..m] == wo[..m], "{tag} t={t}");
        }
    }
}

#[test]
fn dat_matches_reference() {
    for seed in 1..20u64 {
        for (closed, jitter) in [(true, true), (true, false), (false, false), (false, true)] {
            let rs = gen_dat(seed * 31, 30_000, 20, 50, 5_000, jitter);
            let p = Params { window_us: 5_000, ..Params::rvt(20, 50, 1 + (seed as u32 % 2), closed) };
            check_dat(&rs, &p, &format!("dat {seed} {closed} {jitter}"));
        }
    }
}

#[test]
fn packed_kind_reads_headers() {
    let mut raw = b"% evt 3.0\n% format EVT3;height=720;width=1280\n% end\n".to_vec();
    let pos = raw.len();
    raw.extend_from_slice(&[0, 0x80]);
    assert_eq!(packed_kind("a.raw", &raw), Some((Format::Evt3, pos)));
    let mut dat = b"% Data file\n".to_vec();
    let pd = dat.len();
    dat.extend_from_slice(&[0x0C, 8, 1, 2]);
    assert_eq!(packed_kind("a.dat", &dat), Some((Format::Dat, pd + 2)));
    assert_eq!(packed_kind("a.h5", &raw), None);
    assert_eq!(packed_kind("b.raw", b"% evt 2.0\n"), None);
}

#[test]
fn reused_buffer_gives_the_same_tensor() {
    let p = Params { window_us: 9_000, ..Params::rvt(24, 70, 1, true) };
    let b = (1..100u64)
        .map(|s| bytes16(&gen_evt3(s, 30_000, 24, 70, 9_000, false, false)))
        .find(|b| matches!(fill(b, Format::Evt3, &p, 1, &mut Vec::new()), Ok(Plan::Windows { windows: 2.., .. })))
        .unwrap();
    let (mut a, mut c) = (Vec::new(), vec![0xABu8; 1 << 20]);
    assert_eq!(fill(&b, Format::Evt3, &p, 4, &mut a).unwrap(), fill(&b, Format::Evt3, &p, 4, &mut c).unwrap());
    let got = fill(&b, Format::Evt3, &p, 1, &mut a).unwrap();
    let Plan::Windows { windows, .. } = got else { panic!("{got:?}") };
    let m = windows as usize * p.window_bytes();
    assert!(a[..m] == c[..m]);
}

fn gen_dense(seed: u64, n: usize, h: u32, w: u32, back: bool) -> Vec<u16> {
    let mut r = Rng(seed | 1);
    let mut v = Vec::with_capacity(n + 16);
    let mut hv = 1 + r.below(4000) as u32;
    v.push(word(8, hv));
    let mut low = 0u32;
    while v.len() < n {
        let k = r.below(1000);
        if k < 4 {
            hv = (hv + 1) % 4096;
            low = 0;
            v.push(word(8, hv));
        } else if k < 300 {
            low = if back && r.below(40) == 0 { low.saturating_sub(r.below(30) as u32) } else { (low + r.below(3) as u32).min(4095) };
            v.push(word(6, low));
        } else if k < 600 {
            let y = if r.below(200) == 0 { h + r.below(4) as u32 } else { r.below(h as u64) as u32 };
            v.push(word(if r.below(300) == 0 { 1 } else { 0 }, y));
        } else if k < 985 {
            v.push(word(2, r.below(w as u64) as u32 | ((r.below(2) as u32) << 11)));
        } else if k < 995 {
            let x = r.below(w as u64) as u32;
            v.push(word(3, x | ((r.below(2) as u32) << 11)));
            for _ in 0..1 + r.below(3) {
                v.push(word(4, r.below(4096) as u32));
                v.push(word(4, if r.below(5) == 0 { 0 } else { r.below(4096) as u32 }));
                v.push(word(5, r.below(4096) as u32));
            }
        } else {
            v.push(word(4, r.below(4096) as u32));
        }
    }
    v
}

#[test]
fn simd_and_scalar_paths_match_reference_on_sensor_like_streams() {
    let mut tensors = 0;
    for seed in 1..25u64 {
        let (h, w) = (40u32, 200u32);
        let words = gen_dense(seed * 6151, 60_000 + (seed as usize % 5) * 20_000, h, w, seed % 3 == 0);
        for closed in [true, false] {
            for f in [1u32, 2, 3] {
                let mut p = Params::rvt(h, w, f, closed);
                p.window_us = 2_000 + (seed as i64 % 4) * 1_500;
                p.bins = 1 + (seed as u32 % 10);
                p.cutoff = (seed as u32 * 53) % 256;
                if seed % 5 == 0 {
                    p.height = h / f - 2;
                }
                let tag = format!("dense {seed} closed {closed} f {f}");
                tensors += check_evt3(&words, &p, &tag) as usize;
            }
        }
    }
    assert!(tensors >= 60, "only {tensors} of 144 cases built tensors");
}

#[test]
fn window_past_the_first_buffer_capacity() {
    let mut v = vec![word(8, 3)];
    let mut r = Rng(77);
    for k in 0..400_000u32 {
        if k % 3 == 0 {
            v.push(word(6, (k / 100).min(4095)));
        }
        v.push(word(0, r.below(30) as u32));
        v.push(word(2, r.below(60) as u32));
    }
    let p = Params { window_us: 1_000_000, ..Params::rvt(30, 60, 1, true) };
    assert!(check_evt3(&v, &p, "big window") || matches!(fill(&bytes16(&v), Format::Evt3, &p, 1, &mut Vec::new()), Ok(Plan::Windows { windows: 1, events: 400_000 })));
}

#[test]
fn fill_path_reads_mapped_and_unaligned_files() {
    let words = gen_dense(5, 50_000, 40, 200, false);
    let p = Params { window_us: 3_000, ..Params::rvt(40, 200, 1, true) };
    let mut want = Vec::new();
    let plan = fill(&bytes16(&words), Format::Evt3, &p, 1, &mut want).unwrap();
    let Plan::Windows { windows, .. } = plan else { panic!("{plan:?}") };
    let m = windows as usize * p.window_bytes();
    for head in [&b"% evt 3.0\n"[..], &b"% evt 3.0 \n"[..]] {
        let path = std::env::temp_dir().join(format!("rvt_cpu_test_{}_{}.raw", std::process::id(), head.len()));
        let mut b = head.to_vec();
        b.extend(bytes16(&words));
        std::fs::write(&path, &b).unwrap();
        let (mut out, mut buf) = (Vec::new(), Vec::new());
        let got = fill_path(path.to_str().unwrap(), &p, 3, &mut out, &mut buf);
        std::fs::remove_file(&path).unwrap();
        assert_eq!(got.unwrap(), plan);
        assert!(out[..m] == want[..m]);
    }
}
