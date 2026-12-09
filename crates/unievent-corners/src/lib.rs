pub mod stream;

pub const NEVER: i64 = i64::MIN;

const RX3: [i32; 16] = [0, 1, 2, 3, 3, 3, 2, 1, 0, -1, -2, -3, -3, -3, -2, -1];
const RY3: [i32; 16] = [3, 3, 2, 1, 0, -1, -2, -3, -3, -3, -2, -1, 0, 1, 2, 3];
const RX4: [i32; 20] = [0, 1, 2, 3, 4, 4, 4, 3, 2, 1, 0, -1, -2, -3, -4, -4, -4, -3, -2, -1];
const RY4: [i32; 20] = [4, 4, 3, 2, 1, 0, -1, -2, -3, -4, -4, -4, -3, -2, -1, 0, 1, 2, 3, 4];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error(pub String);

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

fn check(w: usize, h: usize, x: &[i64], y: &[i64], p: &[i64], t: &[i64], out: &[bool]) -> Result<(), Error> {
    let n = t.len();
    if x.len() != n || y.len() != n || p.len() != n || out.len() != n {
        return Err(Error(format!("column lengths differ: x {} y {} p {} t {} out {}", x.len(), y.len(), p.len(), n, out.len())));
    }
    if let Some(i) = (0..n).find(|&i| x[i] < 0 || y[i] < 0 || x[i] as usize >= w || y[i] as usize >= h) {
        return Err(Error(format!("event {i} at ({}, {}) is outside the {w}x{h} sensor", x[i], y[i])));
    }
    Ok(())
}

#[inline(always)]
fn rotl<const N: usize>(m: u32, k: usize) -> u32 {
    let full = (1u32 << N) - 1;
    ((m << k) | (m >> (N - k))) & full
}

#[inline(always)]
fn chord_arc<T: Copy + Ord, const N: usize, const MN: usize, const MX: usize>(a: &[T; N]) -> bool {
    let mut tau = a[0].min(a[MX]);
    for u in 0..N {
        for d in MX..=N / 2 {
            tau = tau.max(a[u].min(a[(u + d) % N]));
        }
    }
    let mut m = 0u32;
    for k in 0..N {
        m |= ((a[k] > tau) as u32) << k;
    }
    for _ in 0..4 {
        let mut t = m;
        for j in 1..MN {
            t &= rotl::<N>(m, j);
        }
        if t == 0 {
            return false;
        }
        let r = m & !rotl::<N>(m, 1);
        if r & r.wrapping_sub(1) == 0 {
            return true;
        }
        let mut kk = t;
        for j in 1..MN {
            kk |= rotl::<N>(t, N - j);
        }
        let mut d = m & !kk;
        let mut tau1 = a[d.trailing_zeros() as usize];
        d &= d - 1;
        while d != 0 {
            tau1 = tau1.max(a[d.trailing_zeros() as usize]);
            d &= d - 1;
        }
        let mut m1 = 0u32;
        let mut q = kk;
        while q != 0 {
            let i = q.trailing_zeros() as usize;
            m1 |= ((a[i] > tau1) as u32) << i;
            q &= q - 1;
        }
        m = m1;
    }
    false
}

#[inline(always)]
fn ring<T: Copy, const N: usize>(s: &[T], c: usize, o: &[isize; N]) -> [T; N] {
    std::array::from_fn(|k| s[(c as isize + o[k]) as usize])
}

const B: usize = 8;

fn stride(w: usize) -> usize {
    let mut s = (w + 8 + 7) & !7;
    if (s >> 3) & 1 == 0 {
        s += 8;
    }
    s
}

pub struct Efast {
    w: usize,
    h: usize,
    s: usize,
    plane: usize,
    o3: [isize; 16],
    o4: [isize; 20],
    fast: Vec<u32>,
    base: Option<i64>,
    wide: Option<Vec<i64>>,
}

impl Efast {
    pub fn new(width: usize, height: usize) -> Self {
        let s = stride(width);
        let plane = s * (height + 8);
        let o3 = std::array::from_fn(|k| RY3[k] as isize * s as isize + RX3[k] as isize);
        let o4 = std::array::from_fn(|k| RY4[k] as isize * s as isize + RX4[k] as isize);
        Efast { w: width, h: height, s, plane, o3, o4, fast: vec![0; 2 * plane], base: None, wide: None }
    }

    fn cell(&self, x: usize, y: usize, p: bool) -> usize {
        (p as usize) * self.plane + (y + 4) * self.s + x + 4
    }

    pub fn surface(&self) -> Vec<i64> {
        let mut out = vec![NEVER; 2 * self.w * self.h];
        for p in 0..2 {
            for y in 0..self.h {
                for x in 0..self.w {
                    let c = self.cell(x, y, p == 1);
                    out[p * self.w * self.h + y * self.w + x] = match (&self.wide, self.base) {
                        (Some(v), _) => v[c],
                        (None, Some(b)) if self.fast[c] != 0 => b + self.fast[c] as i64 - 1,
                        _ => NEVER,
                    };
                }
            }
        }
        out
    }

    fn widen(&mut self) {
        let b = self.base.unwrap_or(0);
        self.wide = Some(self.fast.iter().map(|&v| if v == 0 { NEVER } else { b + v as i64 - 1 }).collect());
        self.fast = Vec::new();
    }

    pub fn run(&mut self, x: &[i64], y: &[i64], p: &[i64], t: &[i64], out: &mut [bool]) -> Result<usize, Error> {
        let n = t.len();
        if x.len() != n || y.len() != n || p.len() != n || out.len() != n {
            check(self.w, self.h, x, y, p, t, out)?;
        }
        let mut nc = 0;
        let mut a = 0;
        while a < n {
            let b = (a + 8192).min(n);
            nc += self.run_chunk(&x[a..b], &y[a..b], &p[a..b], &t[a..b], &mut out[a..b]).map_err(|e| Error(format!("{} (block starting at event {a})", e.0)))?;
            a = b;
        }
        Ok(nc)
    }

    fn run_chunk(&mut self, x: &[i64], y: &[i64], p: &[i64], t: &[i64], out: &mut [bool]) -> Result<usize, Error> {
        let n = t.len();
        let (w, h) = (self.w as u64, self.h as u64);
        let (mut bad, mut lo, mut hi) = (false, i64::MAX, i64::MIN);
        for i in 0..n {
            bad |= (x[i] as u64) >= w || (y[i] as u64) >= h;
            lo = lo.min(t[i]);
            hi = hi.max(t[i]);
        }
        if bad {
            check(self.w, self.h, x, y, p, t, out)?;
        }
        if self.wide.is_none() {
            let b = *self.base.get_or_insert(lo);
            let fits = lo >= b && (hi as i128 - b as i128) < u32::MAX as i128;
            if !fits {
                self.widen();
            }
        }
        if self.wide.is_some() {
            return Ok(self.run_wide(x, y, p, t, out));
        }
        Ok(dispatch(self, x, y, p, t, out))
    }

    fn run_wide(&mut self, x: &[i64], y: &[i64], p: &[i64], t: &[i64], out: &mut [bool]) -> usize {
        let (w, h) = (self.w, self.h);
        let (o3, o4) = (self.o3, self.o4);
        let cells: Vec<usize> = (0..t.len()).map(|i| self.cell(x[i] as usize, y[i] as usize, p[i] > 0)).collect();
        let s = self.wide.as_mut().unwrap();
        let mut nc = 0;
        for i in 0..t.len() {
            let (xi, yi) = (x[i] as usize, y[i] as usize);
            let c = cells[i];
            let hit = xi >= 4 && yi >= 4 && xi + 4 < w && yi + 4 < h && chord_arc::<i64, 16, 3, 6>(&ring(s, c, &o3)) && chord_arc::<i64, 20, 4, 8>(&ring(s, c, &o4));
            s[c] = t[i];
            out[i] = hit;
            nc += hit as usize;
        }
        nc
    }
}

#[inline(always)]
fn efast_fast(e: &mut Efast, x: &[i64], y: &[i64], p: &[i64], t: &[i64], out: &mut [bool]) -> usize {
    let (w, h, plane, st) = (e.w as i64, e.h as i64, e.plane, e.s);
    let (o3, o4) = (e.o3, e.o4);
    let base = e.base.unwrap() - 1;
    let s = &mut e.fast[..];
    let n = t.len();
    let mut nc = 0usize;
    for i in 0..n {
        let (xi, yi) = (x[i], y[i]);
        let ci = ((p[i] > 0) as usize) * plane + (yi as usize + 4) * st + xi as usize + 4;
        let hit = xi >= 4 && yi >= 4 && xi + 4 < w && yi + 4 < h && chord_arc::<u32, 16, 3, 6>(&ring(s, ci, &o3)) && chord_arc::<u32, 20, 4, 8>(&ring(s, ci, &o4));
        s[ci] = (t[i] - base) as u32;
        out[i] = hit;
        nc += hit as usize;
    }
    nc
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::*;
    use std::arch::x86_64::*;

    #[inline(always)]
    unsafe fn rot(m: __m256i, k: i32, n: i32) -> __m256i {
        _mm256_and_si256(_mm256_or_si256(_mm256_sllv_epi32(m, _mm256_set1_epi32(k)), _mm256_srlv_epi32(m, _mm256_set1_epi32(n - k))), _mm256_set1_epi32((1 << n) - 1))
    }

    #[inline(always)]
    unsafe fn bits(v: &[__m256i], tau: __m256i) -> __m256i {
        let mut m = _mm256_setzero_si256();
        for (k, vk) in v.iter().enumerate() {
            let le = _mm256_cmpeq_epi32(_mm256_max_epu32(*vk, tau), tau);
            m = _mm256_or_si256(m, _mm256_andnot_si256(le, _mm256_set1_epi32(1 << k)));
        }
        m
    }

    #[inline(always)]
    unsafe fn resolve<const N: usize, const MN: usize, const STEPS: usize>(v: &[__m256i; N], mut m: __m256i) -> u32 {
        let n = N as i32;
        let ones = _mm256_set1_epi32(-1);
        let zero = _mm256_setzero_si256();
        let mut decided = zero;
        let mut pass = zero;
        for step in 0..=STEPS {
            let mut t = m;
            for j in 1..MN {
                t = _mm256_and_si256(t, rot(m, j as i32, n));
            }
            let r = _mm256_andnot_si256(rot(m, 1, n), m);
            let single = _mm256_cmpeq_epi32(_mm256_and_si256(r, _mm256_sub_epi32(r, _mm256_set1_epi32(1))), zero);
            let none = _mm256_cmpeq_epi32(t, zero);
            let open = _mm256_andnot_si256(decided, ones);
            pass = _mm256_or_si256(pass, _mm256_and_si256(open, _mm256_andnot_si256(none, single)));
            decided = _mm256_or_si256(decided, _mm256_and_si256(open, _mm256_or_si256(none, single)));
            if step == STEPS || _mm256_movemask_ps(_mm256_castsi256_ps(decided)) == 0xFF {
                break;
            }
            let mut kk = t;
            for j in 1..MN {
                kk = _mm256_or_si256(kk, rot(t, n - j as i32, n));
            }
            let d = _mm256_andnot_si256(kk, m);
            let mut tau = zero;
            for (k, vk) in v.iter().enumerate() {
                let b = _mm256_set1_epi32(1 << k);
                let on = _mm256_cmpeq_epi32(_mm256_and_si256(d, b), b);
                tau = _mm256_max_epu32(tau, _mm256_and_si256(*vk, on));
            }
            m = _mm256_and_si256(bits(v, tau), kk);
        }
        _mm256_movemask_ps(_mm256_castsi256_ps(pass)) as u32
    }

    #[inline(always)]
    pub(super) unsafe fn hazards_avx2(xs: &[i32; B], ys: &[i32; B], ps: &[i32; B]) -> (u32, u32) {
        let xv = _mm256_loadu_si256(xs.as_ptr() as *const __m256i);
        let yv = _mm256_loadu_si256(ys.as_ptr() as *const __m256i);
        let pv = _mm256_loadu_si256(ps.as_ptr() as *const __m256i);
        let lane = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        let (mut h3, mut h4) = (0u32, 0u32);
        for j in 0..B - 1 {
            let dx = _mm256_sub_epi32(xv, _mm256_set1_epi32(xs[j]));
            let dy = _mm256_sub_epi32(yv, _mm256_set1_epi32(ys[j]));
            let d = _mm256_add_epi32(_mm256_mullo_epi32(dx, dx), _mm256_mullo_epi32(dy, dy));
            let ok = _mm256_and_si256(_mm256_cmpeq_epi32(pv, _mm256_set1_epi32(ps[j])), _mm256_cmpgt_epi32(lane, _mm256_set1_epi32(j as i32)));
            let in3 = _mm256_and_si256(_mm256_cmpgt_epi32(d, _mm256_set1_epi32(7)), _mm256_cmpgt_epi32(_mm256_set1_epi32(11), d));
            let in4 = _mm256_and_si256(_mm256_cmpgt_epi32(d, _mm256_set1_epi32(12)), _mm256_cmpgt_epi32(_mm256_set1_epi32(18), d));
            h3 |= _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_and_si256(ok, in3))) as u32;
            h4 |= _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_and_si256(ok, in4))) as u32;
        }
        (h3, h4)
    }

    #[inline(always)]
    unsafe fn gather<const N: usize>(base: *const i32, cv: __m256i, o: &[isize; N]) -> [__m256i; N] {
        std::array::from_fn(|k| _mm256_i32gather_epi32::<4>(base, _mm256_add_epi32(cv, _mm256_set1_epi32(o[k] as i32))))
    }

    #[inline(always)]
    pub(super) unsafe fn classify(s: &[u32], c: &[usize; B], o3: &[isize; 16], o4: &[isize; 20]) -> (u32, u32) {
        let base = s.as_ptr() as *const i32;
        let ci: [i32; B] = std::array::from_fn(|l| c[l] as i32);
        let cv = _mm256_loadu_si256(ci.as_ptr() as *const __m256i);
        let v = gather::<16>(base, cv, o3);
        let pm: [__m256i; 16] = std::array::from_fn(|k| _mm256_max_epu32(v[k], v[(k + 1) & 15]));
        let mut tau = _mm256_setzero_si256();
        for k in 0..8 {
            tau = _mm256_max_epu32(tau, _mm256_min_epu32(v[k], _mm256_max_epu32(pm[k + 6], v[k + 8])));
        }
        for k in 8..16 {
            tau = _mm256_max_epu32(tau, _mm256_min_epu32(v[k], pm[(k + 6) & 15]));
        }
        let p3 = resolve::<16, 3, 1>(&v, bits(&v, tau));
        if p3 == 0 {
            return (0, 0);
        }
        let live = _mm256_cmpgt_epi32(_mm256_and_si256(_mm256_set1_epi32(p3 as i32), _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128)), _mm256_setzero_si256());
        let u: [__m256i; 20] = std::array::from_fn(|k| _mm256_mask_i32gather_epi32::<4>(_mm256_setzero_si256(), base, _mm256_add_epi32(cv, _mm256_set1_epi32(o4[k] as i32)), live));
        let qm: [__m256i; 20] = std::array::from_fn(|k| _mm256_max_epu32(u[(k + 8) % 20], u[(k + 9) % 20]));
        let mut tau4 = _mm256_setzero_si256();
        for k in 0..10 {
            tau4 = _mm256_max_epu32(tau4, _mm256_min_epu32(u[k], _mm256_max_epu32(qm[k], u[k + 10])));
        }
        for k in 10..20 {
            tau4 = _mm256_max_epu32(tau4, _mm256_min_epu32(u[k], qm[k]));
        }
        (p3, resolve::<20, 4, 2>(&u, bits(&u, tau4)))
    }

    #[target_feature(enable = "avx2,bmi1,bmi2,popcnt,lzcnt")]
    pub(super) unsafe fn efast_avx2(e: &mut Efast, x: &[i64], y: &[i64], p: &[i64], t: &[i64], out: &mut [bool]) -> usize {
        let (w, h, plane, st) = (e.w as i64, e.h as i64, e.plane, e.s);
        let (o3, o4) = (e.o3, e.o4);
        let base = e.base.unwrap() - 1;
        let n = t.len();
        let mut nc = 0usize;
        let mut i = 0;
        {
            let s = &mut e.fast[..];
            while i + B <= n {
                let mut xs = [0i32; B];
                let mut ys = [0i32; B];
                let mut ps = [0i32; B];
                let mut c = [0usize; B];
                let mut inb = 0u32;
                for l in 0..B {
                    let (xi, yi) = (x[i + l], y[i + l]);
                    let pi = (p[i + l] > 0) as usize;
                    xs[l] = xi as i32;
                    ys[l] = yi as i32;
                    ps[l] = pi as i32;
                    c[l] = pi * plane + (yi as usize + 4) * st + xi as usize + 4;
                    inb |= ((xi >= 4 && yi >= 4 && xi + 4 < w && yi + 4 < h) as u32) << l;
                }
                let (h3, h4) = hazards_avx2(&xs, &ys, &ps);
                let (p3, p4) = classify(s, &c, &o3, &o4);
                let hz = (h3 | (h4 & p3)) & inb;
                let k = if hz == 0 { B } else { hz.trailing_zeros() as usize };
                let fast = p3 & p4 & inb;
                for l in 0..k {
                    let hit = (fast >> l) & 1 == 1;
                    s[c[l]] = (t[i + l] - base) as u32;
                    out[i + l] = hit;
                    nc += hit as usize;
                }
                i += k;
            }
        }
        if i < n {
            nc += efast_fast(e, &x[i..], &y[i..], &p[i..], &t[i..], &mut out[i..]);
        }
        nc
    }
}

#[cfg(target_arch = "x86_64")]
mod x86_vl {
    use super::*;
    use std::arch::x86_64::*;

    #[inline(always)]
    unsafe fn rot_imm<const K: i32, const NK: i32>(m: __m256i, full: __m256i) -> __m256i {
        _mm256_ternarylogic_epi32::<0xA8>(_mm256_slli_epi32::<K>(m), _mm256_srli_epi32::<NK>(m), full)
    }

    #[inline(always)]
    unsafe fn bits_vl<const N: usize>(v: &[__m256i; N], tau: __m256i) -> __m256i {
        let mut m0 = _mm256_setzero_si256();
        let mut m1 = _mm256_setzero_si256();
        let mut m2 = _mm256_setzero_si256();
        let mut m3 = _mm256_setzero_si256();
        let mut k = 0;
        while k < N {
            let le0 = _mm256_cmpeq_epi32(_mm256_max_epu32(v[k], tau), tau);
            let le1 = _mm256_cmpeq_epi32(_mm256_max_epu32(v[k + 1], tau), tau);
            let le2 = _mm256_cmpeq_epi32(_mm256_max_epu32(v[k + 2], tau), tau);
            let le3 = _mm256_cmpeq_epi32(_mm256_max_epu32(v[k + 3], tau), tau);
            m0 = _mm256_or_si256(m0, _mm256_andnot_si256(le0, _mm256_set1_epi32(1 << k)));
            m1 = _mm256_or_si256(m1, _mm256_andnot_si256(le1, _mm256_set1_epi32(1 << (k + 1))));
            m2 = _mm256_or_si256(m2, _mm256_andnot_si256(le2, _mm256_set1_epi32(1 << (k + 2))));
            m3 = _mm256_or_si256(m3, _mm256_andnot_si256(le3, _mm256_set1_epi32(1 << (k + 3))));
            k += 4;
        }
        _mm256_or_si256(_mm256_or_si256(m0, m1), _mm256_or_si256(m2, m3))
    }

    #[inline(always)]
    unsafe fn resolve_vl<const N: usize, const MN: usize, const STEPS: usize>(v: &[__m256i; N], mut m: __m256i) -> u8 {
        let full = _mm256_set1_epi32((1 << N) - 1);
        let zero = _mm256_setzero_si256();
        let one = _mm256_set1_epi32(1);
        let mut decided = 0u8;
        let mut pass = 0u8;
        for step in 0..=STEPS {
            let r1 = if N == 16 { rot_imm::<1, 15>(m, full) } else { rot_imm::<1, 19>(m, full) };
            let t = if N == 16 {
                let r2 = rot_imm::<2, 14>(m, full);
                _mm256_ternarylogic_epi32::<0x80>(m, r1, r2)
            } else {
                let r2 = rot_imm::<2, 18>(m, full);
                let r3 = rot_imm::<3, 17>(m, full);
                _mm256_and_si256(_mm256_ternarylogic_epi32::<0x80>(m, r1, r2), r3)
            };
            let r = _mm256_andnot_si256(r1, m);
            let single = _mm256_testn_epi32_mask(r, _mm256_sub_epi32(r, one));
            let none = _mm256_cmpeq_epi32_mask(t, zero);
            let open = !decided;
            pass |= open & (!none) & single;
            decided |= open & (none | single);
            if step == STEPS || decided == 0xFF {
                break;
            }
            let kk = if N == 16 {
                let b1 = rot_imm::<15, 1>(t, full);
                let b2 = rot_imm::<14, 2>(t, full);
                _mm256_ternarylogic_epi32::<0xFE>(t, b1, b2)
            } else {
                let b1 = rot_imm::<19, 1>(t, full);
                let b2 = rot_imm::<18, 2>(t, full);
                let b3 = rot_imm::<17, 3>(t, full);
                _mm256_or_si256(_mm256_ternarylogic_epi32::<0xFE>(t, b1, b2), b3)
            };
            let d = _mm256_andnot_si256(kk, m);
            let mut tau = zero;
            for k in 0..N {
                let on = _mm256_test_epi32_mask(d, _mm256_set1_epi32(1 << k));
                tau = _mm256_mask_max_epu32(tau, on, tau, v[k]);
            }
            m = _mm256_and_si256(bits_vl::<N>(v, tau), kk);
        }
        pass
    }

    #[inline(always)]
    unsafe fn hazards_vl(xs: &[i32; B], ys: &[i32; B], ps: &[i32; B]) -> (u8, u8) {
        let xv = _mm256_loadu_si256(xs.as_ptr() as *const __m256i);
        let yv = _mm256_loadu_si256(ys.as_ptr() as *const __m256i);
        let pv = _mm256_loadu_si256(ps.as_ptr() as *const __m256i);
        let c8 = _mm256_set1_epi32(8);
        let c2 = _mm256_set1_epi32(2);
        let c13 = _mm256_set1_epi32(13);
        let c4 = _mm256_set1_epi32(4);
        let (mut h3, mut h4) = (0u8, 0u8);
        for j in 0..B - 1 {
            let ok = _mm256_cmpeq_epi32_mask(pv, _mm256_set1_epi32(ps[j])) & (0xFFu8 << (j + 1));
            if ok == 0 {
                continue;
            }
            let dx = _mm256_sub_epi32(xv, _mm256_set1_epi32(xs[j]));
            let dy = _mm256_sub_epi32(yv, _mm256_set1_epi32(ys[j]));
            let d = _mm256_add_epi32(_mm256_mullo_epi32(dx, dx), _mm256_mullo_epi32(dy, dy));
            h3 |= _mm256_mask_cmple_epu32_mask(ok, _mm256_sub_epi32(d, c8), c2);
            h4 |= _mm256_mask_cmple_epu32_mask(ok, _mm256_sub_epi32(d, c13), c4);
        }
        (h3, h4)
    }

    #[inline(always)]
    unsafe fn eval_batch_vl(s: &[u32], ci: &[i32; B], o3: &[i32; 16], o4: &[i32; 20], h3: u8, h4: u8, inb: u8) -> (usize, u8) {
        let base = s.as_ptr() as *const i32;
        let h3c = h3 & inb;
        let k3 = if h3c == 0 { B } else { h3c.trailing_zeros() as usize };
        let keep3 = ((1u16 << k3) - 1) as u8;
        let m3 = keep3 & inb;
        if m3 == 0 {
            return (k3, 0);
        }
        let cv = _mm256_loadu_si256(ci.as_ptr() as *const __m256i);
        let v: [__m256i; 16] = std::array::from_fn(|k| _mm256_mmask_i32gather_epi32::<4>(_mm256_setzero_si256(), m3, _mm256_add_epi32(cv, _mm256_set1_epi32(o3[k])), base));
        let pm: [__m256i; 16] = std::array::from_fn(|k| _mm256_max_epu32(v[k], v[(k + 1) & 15]));
        let mut tau = _mm256_setzero_si256();
        for k in 0..8 {
            tau = _mm256_max_epu32(tau, _mm256_min_epu32(v[k], _mm256_max_epu32(pm[k + 6], v[k + 8])));
        }
        for k in 8..16 {
            tau = _mm256_max_epu32(tau, _mm256_min_epu32(v[k], pm[(k + 6) & 15]));
        }
        let p3 = resolve_vl::<16, 3, 1>(&v, bits_vl::<16>(&v, tau)) & m3;
        let hz = h3c | (h4 & p3);
        let k = if hz == 0 { B } else { hz.trailing_zeros() as usize };
        let keep4 = ((1u16 << k) - 1) as u8;
        let p3_live = p3 & keep4;
        if p3_live == 0 {
            return (k, 0);
        }
        let u: [__m256i; 20] = std::array::from_fn(|j| _mm256_mmask_i32gather_epi32::<4>(_mm256_setzero_si256(), p3_live, _mm256_add_epi32(cv, _mm256_set1_epi32(o4[j])), base));
        let qm: [__m256i; 20] = std::array::from_fn(|j| _mm256_max_epu32(u[(j + 8) % 20], u[(j + 9) % 20]));
        let mut tau4 = _mm256_setzero_si256();
        for j in 0..10 {
            tau4 = _mm256_max_epu32(tau4, _mm256_min_epu32(u[j], _mm256_max_epu32(qm[j], u[j + 10])));
        }
        for j in 10..20 {
            tau4 = _mm256_max_epu32(tau4, _mm256_min_epu32(u[j], qm[j]));
        }
        let p4 = resolve_vl::<20, 4, 2>(&u, bits_vl::<20>(&u, tau4));
        (k, p3_live & p4)
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,bmi1,bmi2,popcnt,lzcnt")]
    pub(super) unsafe fn efast_vl_i64(e: &mut Efast, x: &[i64], y: &[i64], p: &[i64], t: &[i64], out: &mut [bool]) -> usize {
        let (w, h, plane, st) = (e.w as i64, e.h as i64, e.plane, e.s);
        let o3: [i32; 16] = std::array::from_fn(|k| e.o3[k] as i32);
        let o4: [i32; 20] = std::array::from_fn(|k| e.o4[k] as i32);
        let base = e.base.unwrap() - 1;
        let n = t.len();
        let mut nc = 0usize;
        let mut i = 0;
        {
            let s = &mut e.fast[..];
            while i + B <= n {
                let mut xs = [0i32; B];
                let mut ys = [0i32; B];
                let mut ps = [0i32; B];
                let mut ci = [0i32; B];
                let mut inb = 0u8;
                for l in 0..B {
                    let (xi, yi) = (*x.get_unchecked(i + l), *y.get_unchecked(i + l));
                    let pi = (*p.get_unchecked(i + l) > 0) as usize;
                    xs[l] = xi as i32;
                    ys[l] = yi as i32;
                    ps[l] = pi as i32;
                    ci[l] = (pi * plane + (yi as usize + 4) * st + xi as usize + 4) as i32;
                    inb |= ((xi >= 4 && yi >= 4 && xi + 4 < w && yi + 4 < h) as u8) << l;
                }
                let (h3, h4) = hazards_vl(&xs, &ys, &ps);
                let (k, fast) = eval_batch_vl(s, &ci, &o3, &o4, h3, h4, inb);
                for l in 0..k {
                    let hit = (fast >> l) & 1 == 1;
                    *s.get_unchecked_mut(ci[l] as usize) = (*t.get_unchecked(i + l) - base) as u32;
                    *out.get_unchecked_mut(i + l) = hit;
                    nc += hit as usize;
                }
                i += k;
            }
        }
        if i < n {
            nc += efast_fast(e, &x[i..], &y[i..], &p[i..], &t[i..], &mut out[i..]);
        }
        nc
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,bmi1,bmi2,popcnt,lzcnt")]
    pub(super) unsafe fn efast_vl_u32(e: &mut Efast, x: &[u16], y: &[u16], p: &[u8], t: &[u32], out: &mut [u8]) -> usize {
        let (w, h, plane, st) = (e.w as u16, e.h as u16, e.plane, e.s);
        let o3: [i32; 16] = std::array::from_fn(|k| e.o3[k] as i32);
        let o4: [i32; 20] = std::array::from_fn(|k| e.o4[k] as i32);
        let off = (1i64 - e.base.unwrap()) as u32;
        let n = t.len();
        let mut nc = 0usize;
        let mut i = 0;
        {
            let s = &mut e.fast[..];
            while i + B <= n {
                let mut xs = [0i32; B];
                let mut ys = [0i32; B];
                let mut ps = [0i32; B];
                let mut ci = [0i32; B];
                let mut inb = 0u8;
                for l in 0..B {
                    let (xi, yi) = (*x.get_unchecked(i + l), *y.get_unchecked(i + l));
                    let pi = (*p.get_unchecked(i + l) != 0) as usize;
                    xs[l] = xi as i32;
                    ys[l] = yi as i32;
                    ps[l] = pi as i32;
                    ci[l] = (pi * plane + (yi as usize + 4) * st + xi as usize + 4) as i32;
                    inb |= ((xi >= 4 && yi >= 4 && xi + 4 < w && yi + 4 < h) as u8) << l;
                }
                let (h3, h4) = hazards_vl(&xs, &ys, &ps);
                let (k, fast) = eval_batch_vl(s, &ci, &o3, &o4, h3, h4, inb);
                for l in 0..k {
                    let hit = (fast >> l) & 1;
                    *s.get_unchecked_mut(ci[l] as usize) = (*t.get_unchecked(i + l)).wrapping_add(off);
                    *out.get_unchecked_mut(i + l) = hit;
                    nc += hit as usize;
                }
                i += k;
            }
        }
        if i < n {
            nc += efast_compact_u32_fast(e, &x[i..], &y[i..], &p[i..], &t[i..], &mut out[i..]);
        }
        nc
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,bmi1,bmi2,popcnt,lzcnt")]
    pub(super) unsafe fn efast_vl_compact_i64(e: &mut Efast, x: &[u16], y: &[u16], p: &[u8], t: &[i64], out: &mut [u8]) -> usize {
        let (w, h, plane, st) = (e.w as u16, e.h as u16, e.plane, e.s);
        let o3: [i32; 16] = std::array::from_fn(|k| e.o3[k] as i32);
        let o4: [i32; 20] = std::array::from_fn(|k| e.o4[k] as i32);
        let base = e.base.unwrap() - 1;
        let n = t.len();
        let mut nc = 0usize;
        let mut i = 0;
        {
            let s = &mut e.fast[..];
            while i + B <= n {
                let mut xs = [0i32; B];
                let mut ys = [0i32; B];
                let mut ps = [0i32; B];
                let mut ci = [0i32; B];
                let mut inb = 0u8;
                for l in 0..B {
                    let (xi, yi) = (*x.get_unchecked(i + l), *y.get_unchecked(i + l));
                    let pi = (*p.get_unchecked(i + l) != 0) as usize;
                    xs[l] = xi as i32;
                    ys[l] = yi as i32;
                    ps[l] = pi as i32;
                    ci[l] = (pi * plane + (yi as usize + 4) * st + xi as usize + 4) as i32;
                    inb |= ((xi >= 4 && yi >= 4 && xi + 4 < w && yi + 4 < h) as u8) << l;
                }
                let (h3, h4) = hazards_vl(&xs, &ys, &ps);
                let (k, fast) = eval_batch_vl(s, &ci, &o3, &o4, h3, h4, inb);
                for l in 0..k {
                    let hit = (fast >> l) & 1;
                    *s.get_unchecked_mut(ci[l] as usize) = (*t.get_unchecked(i + l) - base) as u32;
                    *out.get_unchecked_mut(i + l) = hit;
                    nc += hit as usize;
                }
                i += k;
            }
        }
        if i < n {
            nc += efast_compact_i64_fast(e, &x[i..], &y[i..], &p[i..], &t[i..], &mut out[i..]);
        }
        nc
    }
}

#[cfg(target_arch = "x86_64")]
fn has_avx512vl() -> bool {
    std::arch::is_x86_feature_detected!("avx512f")
        && std::arch::is_x86_feature_detected!("avx512bw")
        && std::arch::is_x86_feature_detected!("avx512dq")
        && std::arch::is_x86_feature_detected!("avx512vl")
        && std::arch::is_x86_feature_detected!("bmi2")
}

#[inline(always)]
fn efast_compact_u32_fast(e: &mut Efast, x: &[u16], y: &[u16], p: &[u8], t: &[u32], out: &mut [u8]) -> usize {
    let (w, h, plane, st) = (e.w as u16, e.h as u16, e.plane, e.s);
    let (o3, o4) = (e.o3, e.o4);
    let off = (1i64 - e.base.unwrap()) as u32;
    let s = &mut e.fast[..];
    let mut nc = 0usize;
    for i in 0..t.len() {
        let (xi, yi) = (x[i], y[i]);
        let ci = ((p[i] != 0) as usize) * plane + (yi as usize + 4) * st + xi as usize + 4;
        let hit = xi >= 4 && yi >= 4 && xi + 4 < w && yi + 4 < h && chord_arc::<u32, 16, 3, 6>(&ring(s, ci, &o3)) && chord_arc::<u32, 20, 4, 8>(&ring(s, ci, &o4));
        s[ci] = t[i].wrapping_add(off);
        out[i] = hit as u8;
        nc += hit as usize;
    }
    nc
}

#[inline(always)]
fn efast_compact_i64_fast(e: &mut Efast, x: &[u16], y: &[u16], p: &[u8], t: &[i64], out: &mut [u8]) -> usize {
    let (w, h, plane, st) = (e.w as u16, e.h as u16, e.plane, e.s);
    let (o3, o4) = (e.o3, e.o4);
    let base = e.base.unwrap() - 1;
    let s = &mut e.fast[..];
    let mut nc = 0usize;
    for i in 0..t.len() {
        let (xi, yi) = (x[i], y[i]);
        let ci = ((p[i] != 0) as usize) * plane + (yi as usize + 4) * st + xi as usize + 4;
        let hit = xi >= 4 && yi >= 4 && xi + 4 < w && yi + 4 < h && chord_arc::<u32, 16, 3, 6>(&ring(s, ci, &o3)) && chord_arc::<u32, 20, 4, 8>(&ring(s, ci, &o4));
        s[ci] = (t[i] - base) as u32;
        out[i] = hit as u8;
        nc += hit as usize;
    }
    nc
}

fn dispatch(e: &mut Efast, x: &[i64], y: &[i64], p: &[i64], t: &[i64], out: &mut [bool]) -> usize {
    #[cfg(target_arch = "x86_64")]
    if e.fast.len() < i32::MAX as usize {
        if has_avx512vl() {
            return unsafe { x86_vl::efast_vl_i64(e, x, y, p, t, out) };
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("bmi2") {
            return unsafe { x86::efast_avx2(e, x, y, p, t, out) };
        }
    }
    efast_fast(e, x, y, p, t, out)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi1,bmi2,popcnt,lzcnt")]
unsafe fn efast_avx2_u32(e: &mut Efast, x: &[u16], y: &[u16], p: &[u8], t: &[u32], out: &mut [u8]) -> usize {
    let (w, h, plane, st) = (e.w as u16, e.h as u16, e.plane, e.s);
    let (o3, o4) = (e.o3, e.o4);
    let off = (1i64 - e.base.unwrap()) as u32;
    let n = t.len();
    let mut nc = 0usize;
    let mut i = 0;
    {
        let s = &mut e.fast[..];
        while i + B <= n {
            let mut xs = [0i32; B];
            let mut ys = [0i32; B];
            let mut ps = [0i32; B];
            let mut c = [0usize; B];
            let mut inb = 0u32;
            for l in 0..B {
                let (xi, yi) = (x[i + l], y[i + l]);
                let pi = (p[i + l] != 0) as usize;
                xs[l] = xi as i32;
                ys[l] = yi as i32;
                ps[l] = pi as i32;
                c[l] = pi * plane + (yi as usize + 4) * st + xi as usize + 4;
                inb |= ((xi >= 4 && yi >= 4 && xi + 4 < w && yi + 4 < h) as u32) << l;
            }
            let (h3, h4) = x86::hazards_avx2(&xs, &ys, &ps);
            let (p3, p4) = x86::classify(s, &c, &o3, &o4);
            let hz = (h3 | (h4 & p3)) & inb;
            let k = if hz == 0 { B } else { hz.trailing_zeros() as usize };
            let fast = p3 & p4 & inb;
            for l in 0..k {
                let hit = ((fast >> l) & 1) as u8;
                s[c[l]] = t[i + l].wrapping_add(off);
                out[i + l] = hit;
                nc += hit as usize;
            }
            i += k;
        }
    }
    if i < n {
        nc += efast_compact_u32_fast(e, &x[i..], &y[i..], &p[i..], &t[i..], &mut out[i..]);
    }
    nc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi1,bmi2,popcnt,lzcnt")]
unsafe fn efast_avx2_compact_i64(e: &mut Efast, x: &[u16], y: &[u16], p: &[u8], t: &[i64], out: &mut [u8]) -> usize {
    let (w, h, plane, st) = (e.w as u16, e.h as u16, e.plane, e.s);
    let (o3, o4) = (e.o3, e.o4);
    let base = e.base.unwrap() - 1;
    let n = t.len();
    let mut nc = 0usize;
    let mut i = 0;
    {
        let s = &mut e.fast[..];
        while i + B <= n {
            let mut xs = [0i32; B];
            let mut ys = [0i32; B];
            let mut ps = [0i32; B];
            let mut c = [0usize; B];
            let mut inb = 0u32;
            for l in 0..B {
                let (xi, yi) = (x[i + l], y[i + l]);
                let pi = (p[i + l] != 0) as usize;
                xs[l] = xi as i32;
                ys[l] = yi as i32;
                ps[l] = pi as i32;
                c[l] = pi * plane + (yi as usize + 4) * st + xi as usize + 4;
                inb |= ((xi >= 4 && yi >= 4 && xi + 4 < w && yi + 4 < h) as u32) << l;
            }
            let (h3, h4) = x86::hazards_avx2(&xs, &ys, &ps);
            let (p3, p4) = x86::classify(s, &c, &o3, &o4);
            let hz = (h3 | (h4 & p3)) & inb;
            let k = if hz == 0 { B } else { hz.trailing_zeros() as usize };
            let fast = p3 & p4 & inb;
            for l in 0..k {
                let hit = ((fast >> l) & 1) as u8;
                s[c[l]] = (t[i + l] - base) as u32;
                out[i + l] = hit;
                nc += hit as usize;
            }
            i += k;
        }
    }
    if i < n {
        nc += efast_compact_i64_fast(e, &x[i..], &y[i..], &p[i..], &t[i..], &mut out[i..]);
    }
    nc
}

impl Efast {
    pub fn run_compact_u32(&mut self, x: &[u16], y: &[u16], p: &[u8], t: &[u32], out: &mut [u8]) -> Result<usize, Error> {
        let n = t.len();
        if x.len() != n || y.len() != n || p.len() != n || out.len() != n {
            return Err(Error(format!("column lengths differ: x {} y {} p {} t {} out {}", x.len(), y.len(), p.len(), n, out.len())));
        }
        let mut nc = 0usize;
        let mut a = 0usize;
        while a < n {
            let b = (a + 8192).min(n);
            nc += self.run_compact_u32_chunk(&x[a..b], &y[a..b], &p[a..b], &t[a..b], &mut out[a..b])?;
            a = b;
        }
        Ok(nc)
    }

    fn run_compact_u32_chunk(&mut self, x: &[u16], y: &[u16], p: &[u8], t: &[u32], out: &mut [u8]) -> Result<usize, Error> {
        let n = t.len();
        if n == 0 {
            return Ok(0);
        }
        let (w, h) = (self.w as u32, self.h as u32);
        let (mut bad, mut lo, mut hi) = (false, u32::MAX, 0u32);
        for i in 0..n {
            bad |= (x[i] as u32) >= w || (y[i] as u32) >= h;
            lo = lo.min(t[i]);
            hi = hi.max(t[i]);
        }
        if bad {
            if let Some(i) = (0..n).find(|&i| (x[i] as u32) >= w || (y[i] as u32) >= h) {
                return Err(Error(format!("event {i} at ({}, {}) is outside the {}x{} sensor", x[i], y[i], self.w, self.h)));
            }
        }
        if self.wide.is_none() {
            let b = *self.base.get_or_insert(lo as i64);
            let fits = (lo as i64) >= b && ((hi as i64) as i128 - b as i128) < u32::MAX as i128;
            if !fits {
                self.widen();
            }
        }
        if self.wide.is_some() {
            let (w, h, o3, o4) = (self.w, self.h, self.o3, self.o4);
            let plane = self.plane;
            let st = self.s;
            let s = self.wide.as_mut().unwrap();
            let mut nc = 0usize;
            for i in 0..n {
                let (xi, yi) = (x[i] as usize, y[i] as usize);
                let c = ((p[i] != 0) as usize) * plane + (yi + 4) * st + xi + 4;
                let hit = xi >= 4 && yi >= 4 && xi + 4 < w && yi + 4 < h && chord_arc::<i64, 16, 3, 6>(&ring(s, c, &o3)) && chord_arc::<i64, 20, 4, 8>(&ring(s, c, &o4));
                s[c] = t[i] as i64;
                out[i] = hit as u8;
                nc += hit as usize;
            }
            return Ok(nc);
        }
        #[cfg(target_arch = "x86_64")]
        if self.fast.len() < i32::MAX as usize {
            if has_avx512vl() {
                return Ok(unsafe { x86_vl::efast_vl_u32(self, x, y, p, t, out) });
            }
            if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("bmi2") {
                return Ok(unsafe { efast_avx2_u32(self, x, y, p, t, out) });
            }
        }
        Ok(efast_compact_u32_fast(self, x, y, p, t, out))
    }

    pub fn run_compact_i64(&mut self, x: &[u16], y: &[u16], p: &[u8], t: &[i64], out: &mut [u8]) -> Result<usize, Error> {
        let n = t.len();
        if x.len() != n || y.len() != n || p.len() != n || out.len() != n {
            return Err(Error(format!("column lengths differ: x {} y {} p {} t {} out {}", x.len(), y.len(), p.len(), n, out.len())));
        }
        let mut nc = 0usize;
        let mut a = 0usize;
        while a < n {
            let b = (a + 8192).min(n);
            nc += self.run_compact_i64_chunk(&x[a..b], &y[a..b], &p[a..b], &t[a..b], &mut out[a..b])?;
            a = b;
        }
        Ok(nc)
    }

    fn run_compact_i64_chunk(&mut self, x: &[u16], y: &[u16], p: &[u8], t: &[i64], out: &mut [u8]) -> Result<usize, Error> {
        let n = t.len();
        if n == 0 {
            return Ok(0);
        }
        let (w, h) = (self.w as u32, self.h as u32);
        let (mut bad, mut lo, mut hi) = (false, i64::MAX, i64::MIN);
        for i in 0..n {
            bad |= (x[i] as u32) >= w || (y[i] as u32) >= h;
            lo = lo.min(t[i]);
            hi = hi.max(t[i]);
        }
        if bad {
            if let Some(i) = (0..n).find(|&i| (x[i] as u32) >= w || (y[i] as u32) >= h) {
                return Err(Error(format!("event {i} at ({}, {}) is outside the {}x{} sensor", x[i], y[i], self.w, self.h)));
            }
        }
        if self.wide.is_none() {
            let b = *self.base.get_or_insert(lo);
            let fits = lo >= b && (hi as i128 - b as i128) < u32::MAX as i128;
            if !fits {
                self.widen();
            }
        }
        if self.wide.is_some() {
            let (w, h, o3, o4) = (self.w, self.h, self.o3, self.o4);
            let plane = self.plane;
            let st = self.s;
            let s = self.wide.as_mut().unwrap();
            let mut nc = 0usize;
            for i in 0..n {
                let (xi, yi) = (x[i] as usize, y[i] as usize);
                let c = ((p[i] != 0) as usize) * plane + (yi + 4) * st + xi + 4;
                let hit = xi >= 4 && yi >= 4 && xi + 4 < w && yi + 4 < h && chord_arc::<i64, 16, 3, 6>(&ring(s, c, &o3)) && chord_arc::<i64, 20, 4, 8>(&ring(s, c, &o4));
                s[c] = t[i];
                out[i] = hit as u8;
                nc += hit as usize;
            }
            return Ok(nc);
        }
        #[cfg(target_arch = "x86_64")]
        if self.fast.len() < i32::MAX as usize {
            if has_avx512vl() {
                return Ok(unsafe { x86_vl::efast_vl_compact_i64(self, x, y, p, t, out) });
            }
            if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("bmi2") {
                return Ok(unsafe { efast_avx2_compact_i64(self, x, y, p, t, out) });
            }
        }
        Ok(efast_compact_i64_fast(self, x, y, p, t, out))
    }
}

struct Shared<T>(*mut T);
unsafe impl<T> Send for Shared<T> {}
unsafe impl<T> Sync for Shared<T> {}

pub fn efast_tiled(width: usize, height: usize, x: &[i64], y: &[i64], p: &[i64], t: &[i64], out: &mut [bool], threads: usize, tiles: usize) -> Result<usize, Error> {
    check(width, height, x, y, p, t, out)?;
    let n = t.len();
    let threads = threads.max(1);
    if threads == 1 || n < 1 << 16 || n >= u32::MAX as usize || width < 18 || height < 18 {
        return Efast::new(width, height).run(x, y, p, t, out);
    }
    let (w, h) = (width, height);
    let tx = ((tiles.max(1) as f64 * w as f64 / h as f64).sqrt().round() as usize).clamp(1, w / 9);
    let ty = tiles.max(1).div_ceil(tx).clamp(1, h / 9);
    let (tw, th) = (w.div_ceil(tx), h.div_ceil(ty));
    let (tx, ty) = (w.div_ceil(tw), h.div_ceil(th));
    let nt = tx * ty;
    let cs = n.div_ceil(threads);
    let span = |i: usize| {
        let (xi, yi) = (x[i] as usize, y[i] as usize);
        ((xi.saturating_sub(4) / tw, (xi + 4).min(w - 1) / tw), (yi.saturating_sub(4) / th, (yi + 4).min(h - 1) / th))
    };
    let counts: Vec<Vec<usize>> = std::thread::scope(|sc| {
        let hs: Vec<_> = (0..threads)
            .map(|c| {
                sc.spawn(move || {
                    let mut k = vec![0usize; nt];
                    for i in c * cs..((c + 1) * cs).min(n) {
                        let ((a, b), (u, v)) = span(i);
                        for yy in u..=v {
                            for xx in a..=b {
                                k[yy * tx + xx] += 1;
                            }
                        }
                    }
                    k
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut start = vec![0usize; nt + 1];
    for j in 0..nt {
        start[j + 1] = start[j] + (0..threads).map(|c| counts[c][j]).sum::<usize>();
    }
    let mut idx = vec![0u32; start[nt]];
    let ip = Shared(idx.as_mut_ptr());
    std::thread::scope(|sc| {
        for c in 0..threads {
            let mut pos: Vec<usize> = (0..nt).map(|j| start[j] + (0..c).map(|q| counts[q][j]).sum::<usize>()).collect();
            let ip = &ip;
            sc.spawn(move || {
                for i in c * cs..((c + 1) * cs).min(n) {
                    let ((a, b), (u, v)) = span(i);
                    for yy in u..=v {
                        for xx in a..=b {
                            let j = yy * tx + xx;
                            unsafe { *ip.0.add(pos[j]) = i as u32 };
                            pos[j] += 1;
                        }
                    }
                }
            });
        }
    });
    let mut order: Vec<usize> = (0..nt).collect();
    order.sort_by_key(|&j| std::cmp::Reverse(start[j + 1] - start[j]));
    let next = std::sync::atomic::AtomicUsize::new(0);
    let op = Shared(out.as_mut_ptr());
    let total = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|sc| {
        for _ in 0..threads {
            let (op, next, total, order, start, idx) = (&op, &next, &total, &order, &start, &idx);
            sc.spawn(move || {
                let (mut lx, mut ly, mut lp, mut lt, mut lo) = (vec![], vec![], vec![], vec![], vec![]);
                let mut nc = 0usize;
                loop {
                    let q = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if q >= nt {
                        break;
                    }
                    let j = order[q];
                    let (x0, y0) = ((j % tx) * tw, (j / tx) * th);
                    let list = &idx[start[j]..start[j + 1]];
                    lx.clear();
                    ly.clear();
                    lp.clear();
                    lt.clear();
                    for &i in list {
                        let i = i as usize;
                        lx.push(x[i] + 4 - x0 as i64);
                        ly.push(y[i] + 4 - y0 as i64);
                        lp.push(p[i]);
                        lt.push(t[i]);
                    }
                    lo.clear();
                    lo.resize(list.len(), false);
                    Efast::new(tw + 8, th + 8).run(&lx, &ly, &lp, &lt, &mut lo).expect("tile-local coordinates lie inside the tile");
                    for (k, &i) in list.iter().enumerate() {
                        let (xi, yi) = (x[i as usize] as usize, y[i as usize] as usize);
                        if xi >= x0 && xi < x0 + tw && yi >= y0 && yi < y0 + th {
                            let hit = lo[k] && xi >= 4 && yi >= 4 && xi + 4 < w && yi + 4 < h;
                            unsafe { *op.0.add(i as usize) = hit };
                            nc += hit as usize;
                        }
                    }
                }
                total.fetch_add(nc, std::sync::atomic::Ordering::Relaxed);
            });
        }
    });
    Ok(total.into_inner())
}

const G: usize = 4;

pub struct Harris {
    w: usize,
    h: usize,
    toff: i64,
    scale: f64,
    thr: f64,
    sae: Vec<i64>,
    g: Vec<[f64; 4]>,
}

impl Harris {
    pub fn new(width: usize, height: usize, threshold: f64, scale: f64, time_offset: i64) -> Self {
        Harris { w: width, h: height, toff: time_offset, scale, thr: threshold, sae: vec![NEVER; width * height], g: vec![[0.0; 4]; width * height] }
    }

    #[inline(always)]
    fn val(&self, q: usize) -> i64 {
        let r = self.sae[q];
        if r == NEVER {
            NEVER
        } else {
            r + self.toff
        }
    }

    #[inline(always)]
    fn refresh(&mut self, px: usize, py: usize) {
        let w = self.w;
        if px < 1 || py < 1 || px + 1 >= w || py + 1 >= self.h {
            return;
        }
        let q = py * w + px;
        let (c, l, r, u, d) = (self.val(q), self.val(q - 1), self.val(q + 1), self.val(q - w), self.val(q + w));
        self.g[q] = if c == NEVER || l == NEVER || r == NEVER || u == NEVER || d == NEVER {
            [0.0; 4]
        } else {
            let s = self.scale;
            let gx = (r as f64 * s - l as f64 * s) / 2.0;
            let gy = (d as f64 * s - u as f64 * s) / 2.0;
            [gx * gx, gy * gy, gx * gy, 1.0]
        };
    }

    fn update(&mut self, xi: usize, yi: usize, ti: i64) {
        self.sae[yi * self.w + xi] = ti;
        self.refresh(xi, yi);
        if xi >= 1 {
            self.refresh(xi - 1, yi);
        }
        self.refresh(xi + 1, yi);
        if yi >= 1 {
            self.refresh(xi, yi - 1);
        }
        self.refresh(xi, yi + 1);
    }

    #[inline(always)]
    fn sums<const L: usize>(&self, c: &[usize; G]) -> [[f64; 4]; L] {
        let (w, g) = (self.w, &self.g[..]);
        let mut a = [[0.0f64; 4]; L];
        for dy in 0..9 {
            for dx in 0..9 {
                for l in 0..L {
                    let e = unsafe { g.get_unchecked(c[l] + dy * w + dx) };
                    a[l][0] += e[0];
                    a[l][1] += e[1];
                    a[l][2] += e[2];
                    a[l][3] += e[3];
                }
            }
        }
        a
    }

    #[inline(always)]
    fn score(&self, a: &[f64; 4]) -> bool {
        if a[3] < 3.0 {
            return false;
        }
        let det = a[0] * a[1] - a[2] * a[2];
        let tr = a[0] + a[1];
        tr > 0.0 && det / (tr * tr) - 0.04 > self.thr
    }

    pub fn run(&mut self, x: &[i64], y: &[i64], p: &[i64], t: &[i64], out: &mut [bool]) -> Result<usize, Error> {
        let (w, h) = (self.w, self.h);
        check(w, h, x, y, p, t, out)?;
        let n = t.len();
        let mut nc = 0usize;
        let mut i = 0;
        while i < n {
            let mut m = 1;
            while m < G && i + m < n {
                let (cx, cy) = (x[i + m], y[i + m]);
                if (i..i + m).any(|j| (x[j] - cx).abs() <= 5 && (y[j] - cy).abs() <= 5) {
                    break;
                }
                m += 1;
            }
            let mut c = [0usize; G];
            let mut who = [0usize; G];
            let mut k = 0;
            for j in i..i + m {
                let (xi, yi) = (x[j] as usize, y[j] as usize);
                self.update(xi, yi, t[j]);
                out[j] = false;
                if xi >= 5 && yi >= 5 && xi + 5 < w && yi + 5 < h {
                    c[k] = (yi - 4) * w + xi - 4;
                    who[k] = j;
                    k += 1;
                }
            }
            macro_rules! lanes {
                ($l:literal) => {{
                    let a = self.sums::<$l>(&c);
                    for l in 0..$l {
                        let hit = self.score(&a[l]);
                        out[who[l]] = hit;
                        nc += hit as usize;
                    }
                }};
            }
            match k {
                0 => {}
                1 => lanes!(1),
                2 => lanes!(2),
                3 => lanes!(3),
                _ => lanes!(4),
            }
            i += m;
        }
        Ok(nc)
    }
}

pub struct Tracker {
    w: usize,
    cell: usize,
    gw: usize,
    r2: i64,
    gap: i64,
    grid: Vec<Vec<u32>>,
    pos: Vec<(i64, i64, i64)>,
}

impl Tracker {
    pub fn new(width: usize, height: usize, radius: f64, max_gap: i64) -> Self {
        let cell = (radius.ceil() as usize).max(1);
        let (gw, gh) = (width.div_ceil(cell), height.div_ceil(cell));
        Tracker { w: width, cell, gw, r2: (radius * radius).floor() as i64, gap: max_gap, grid: vec![Vec::new(); gw * gh], pos: Vec::new() }
    }

    pub fn tracks(&self) -> usize {
        self.pos.len()
    }

    pub fn run(&mut self, x: &[i64], y: &[i64], t: &[i64], corner: &[bool], ids: &mut [i64]) -> Result<usize, Error> {
        let n = t.len();
        if x.len() != n || y.len() != n || corner.len() != n || ids.len() != n {
            return Err(Error(format!("column lengths differ: x {} y {} t {} corner {} ids {}", x.len(), y.len(), n, corner.len(), ids.len())));
        }
        let h = self.grid.len() / self.gw * self.cell;
        let start = self.pos.len();
        for i in 0..n {
            if !corner[i] {
                ids[i] = -1;
                continue;
            }
            let (xi, yi, ti) = (x[i], y[i], t[i]);
            if xi < 0 || yi < 0 || xi as usize >= self.w || yi as usize >= h {
                return Err(Error(format!("corner {i} at ({xi}, {yi}) is outside the sensor")));
            }
            let (cx, cy) = (xi as usize / self.cell, yi as usize / self.cell);
            let gh = self.grid.len() / self.gw;
            let mut best: Option<(i64, u32)> = None;
            for gy in cy.saturating_sub(1)..(cy + 2).min(gh) {
                for gx in cx.saturating_sub(1)..(cx + 2).min(self.gw) {
                    let pos = &self.pos;
                    let gap = self.gap;
                    let c = &mut self.grid[gy * self.gw + gx];
                    c.retain(|&k| ti - pos[k as usize].2 <= gap);
                    for &k in c.iter() {
                        let (px, py, _) = pos[k as usize];
                        let d2 = (px - xi) * (px - xi) + (py - yi) * (py - yi);
                        if d2 <= self.r2 && best.is_none_or(|(bd, bk)| d2 < bd || (d2 == bd && k < bk)) {
                            best = Some((d2, k));
                        }
                    }
                }
            }
            let k = match best {
                Some((_, k)) => {
                    let (px, py, _) = self.pos[k as usize];
                    let old = (py as usize / self.cell) * self.gw + px as usize / self.cell;
                    let new = cy * self.gw + cx;
                    if old != new {
                        self.grid[old].retain(|&q| q != k);
                        self.grid[new].push(k);
                    }
                    self.pos[k as usize] = (xi, yi, ti);
                    k
                }
                None => {
                    let k = self.pos.len() as u32;
                    self.pos.push((xi, yi, ti));
                    self.grid[cy * self.gw + cx].push(k);
                    k
                }
            };
            ids[i] = k as i64;
        }
        Ok(self.pos.len() - start)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[inline(always)]
    fn arc<const N: usize>(v: &[i64; N], mn: usize, mx: usize) -> bool {
        let mut ord = [0u8; N];
        for (i, o) in ord.iter_mut().enumerate() {
            *o = i as u8;
        }
        for i in 1..N {
            let k = ord[i];
            let kv = v[k as usize];
            let mut j = i;
            while j > 0 && v[ord[j - 1] as usize] < kv {
                ord[j] = ord[j - 1];
                j -= 1;
            }
            ord[j] = k;
        }
        let full: u32 = (1u32 << N) - 1;
        let mut m: u32 = 0;
        for l in 1..=mx {
            m |= 1u32 << ord[l - 1];
            if l >= mn && v[ord[l - 1] as usize] > v[ord[l] as usize] {
                let rot = ((m << 1) | (m >> (N - 1))) & full;
                if (m & !rot).count_ones() == 1 {
                    return true;
                }
            }
        }
        false
    }

    fn naive_ring<const N: usize>(v: &[i64; N], mn: usize, mx: usize) -> bool {
        for len in mn..=mx {
            for s in 0..N {
                let amin = (0..len).map(|q| v[(s + q) % N]).min().unwrap();
                let rmax = (len..N).map(|q| v[(s + q) % N]).max().unwrap();
                if amin > rmax {
                    return true;
                }
            }
        }
        false
    }

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            self.0 >> 33
        }
    }

    #[test]
    fn rank_arc_test_equals_exhaustive_arc_test() {
        let mut r = Lcg(7);
        for _ in 0..200_000 {
            let k = 1 + r.next() % 6;
            let mut v16 = [0i64; 16];
            for e in v16.iter_mut() {
                *e = if r.next() % 5 == 0 { NEVER } else { (r.next() % k) as i64 };
            }
            assert_eq!(arc::<16>(&v16, 3, 6), naive_ring::<16>(&v16, 3, 6), "{v16:?}");
            let mut v20 = [0i64; 20];
            for e in v20.iter_mut() {
                *e = if r.next() % 5 == 0 { NEVER } else { (r.next() % (k + 3)) as i64 };
            }
            assert_eq!(arc::<20>(&v20, 4, 8), naive_ring::<20>(&v20, 4, 8), "{v20:?}");
        }
    }

    fn naive_harris(w: usize, h: usize, x: &[i64], y: &[i64], t: &[i64], thr: f64, scale: f64, toff: i64) -> Vec<bool> {
        let mut sae = vec![NEVER; w * h];
        let mut out = vec![false; t.len()];
        for i in 0..t.len() {
            let (xi, yi) = (x[i] as usize, y[i] as usize);
            sae[yi * w + xi] = t[i];
            if xi < 5 || yi < 5 || xi + 5 >= w || yi + 5 >= h {
                continue;
            }
            let v = |dx: i64, dy: i64| {
                let r = sae[(yi as i64 + dy) as usize * w + (xi as i64 + dx) as usize];
                if r == NEVER { NEVER } else { r + toff }
            };
            let (mut sxx, mut syy, mut sxy, mut n) = (0.0f64, 0.0f64, 0.0f64, 0);
            for dy in -4..=4i64 {
                for dx in -4..=4i64 {
                    if [v(dx, dy), v(dx + 1, dy), v(dx - 1, dy), v(dx, dy + 1), v(dx, dy - 1)].contains(&NEVER) {
                        continue;
                    }
                    let gx = (v(dx + 1, dy) as f64 * scale - v(dx - 1, dy) as f64 * scale) / 2.0;
                    let gy = (v(dx, dy + 1) as f64 * scale - v(dx, dy - 1) as f64 * scale) / 2.0;
                    sxx += gx * gx;
                    syy += gy * gy;
                    sxy += gx * gy;
                    n += 1;
                }
            }
            if n >= 3 {
                let det = sxx * syy - sxy * sxy;
                let tr = sxx + syy;
                out[i] = tr > 0.0 && det / (tr * tr) - 0.04 > thr;
            }
        }
        out
    }

    fn synth(n: usize, w: usize, h: usize, seed: u64) -> (Vec<i64>, Vec<i64>, Vec<i64>, Vec<i64>) {
        let mut r = Lcg(seed);
        let (mut x, mut y, mut p, mut t) = (vec![], vec![], vec![], vec![]);
        let mut tt = 1_000_000i64;
        for k in 0..n {
            tt += (r.next() % 3) as i64;
            let cx = (8 + k * 40 / n) % w;
            let cy = (6 + k * 30 / n) % h;
            let on = r.next() % 10 < 7;
            let xi = if on { (cx + (r.next() % 7) as usize).min(w - 1) } else { (r.next() % w as u64) as usize };
            let yi = if on { (cy + (r.next() % 7) as usize).min(h - 1) } else { (r.next() % h as u64) as usize };
            x.push(xi as i64);
            y.push(yi as i64);
            p.push((r.next() % 2) as i64);
            t.push(tt);
        }
        (x, y, p, t)
    }

    #[test]
    fn cached_harris_equals_window_harris_bit_for_bit() {
        let (w, h) = (64, 48);
        let (x, y, p, t) = synth(60_000, w, h, 3);
        for thr in [0.0, 0.05, -0.02] {
            let mut d = Harris::new(w, h, thr, 1e-3, 1_234_567);
            let mut out = vec![false; t.len()];
            let nc = d.run(&x, &y, &p, &t, &mut out).unwrap();
            let r = naive_harris(w, h, &x, &y, &t, thr, 1e-3, 1_234_567);
            assert_eq!(out, r);
            assert!(nc > 0);
        }
    }

    #[test]
    fn batches_carry_the_surface() {
        let (w, h) = (64, 48);
        let (x, y, p, t) = synth(40_000, w, h, 5);
        let mut whole = vec![false; t.len()];
        Efast::new(w, h).run(&x, &y, &p, &t, &mut whole).unwrap();
        let mut d = Efast::new(w, h);
        let k = t.len() / 3;
        let mut parts = vec![false; t.len()];
        d.run(&x[..k], &y[..k], &p[..k], &t[..k], &mut parts[..k]).unwrap();
        d.run(&x[k..], &y[k..], &p[k..], &t[k..], &mut parts[k..]).unwrap();
        assert_eq!(whole, parts);
        let mut hw = vec![false; t.len()];
        Harris::new(w, h, 0.0, 1e-3, 0).run(&x, &y, &p, &t, &mut hw).unwrap();
        let mut hd = Harris::new(w, h, 0.0, 1e-3, 0);
        let mut hp = vec![false; t.len()];
        hd.run(&x[..k], &y[..k], &p[..k], &t[..k], &mut hp[..k]).unwrap();
        hd.run(&x[k..], &y[k..], &p[k..], &t[k..], &mut hp[k..]).unwrap();
        assert_eq!(hw, hp);
    }

    fn naive_efast(w: usize, h: usize, x: &[i64], y: &[i64], p: &[i64], t: &[i64]) -> Vec<bool> {
        let mut sae = vec![NEVER; 2 * w * h];
        let mut out = vec![false; t.len()];
        for i in 0..t.len() {
            let (xi, yi) = (x[i] as usize, y[i] as usize);
            let pl = if p[i] > 0 { w * h } else { 0 };
            if xi >= 4 && yi >= 4 && xi + 4 < w && yi + 4 < h {
                let g3: [i64; 16] = std::array::from_fn(|k| sae[pl + (yi as i64 + RY3[k] as i64) as usize * w + (xi as i64 + RX3[k] as i64) as usize]);
                let g4: [i64; 20] = std::array::from_fn(|k| sae[pl + (yi as i64 + RY4[k] as i64) as usize * w + (xi as i64 + RX4[k] as i64) as usize]);
                out[i] = naive_ring::<16>(&g3, 3, 6) && naive_ring::<20>(&g4, 4, 8);
            }
            sae[pl + yi * w + xi] = t[i];
        }
        out
    }

    fn hot(n: usize, w: usize, h: usize, seed: u64, span: u64, tick: u64) -> (Vec<i64>, Vec<i64>, Vec<i64>, Vec<i64>) {
        let mut r = Lcg(seed);
        let (mut x, mut y, mut p, mut t) = (vec![], vec![], vec![], vec![]);
        let mut tt = 5i64;
        for _ in 0..n {
            tt += (r.next() % tick) as i64;
            x.push(((w as u64 / 2 - span / 2) + r.next() % span).min(w as u64 - 1) as i64);
            y.push(((h as u64 / 2 - span / 2) + r.next() % span).min(h as u64 - 1) as i64);
            p.push((r.next() % 2) as i64);
            t.push(tt);
        }
        (x, y, p, t)
    }

    #[test]
    fn chord_arc_test_equals_exhaustive_arc_test() {
        let mut r = Lcg(11);
        for _ in 0..300_000 {
            let k = 1 + r.next() % 7;
            let v16: [i64; 16] = std::array::from_fn(|_| if r.next() % 5 == 0 { NEVER } else { (r.next() % k) as i64 });
            assert_eq!(chord_arc::<i64, 16, 3, 6>(&v16), naive_ring::<16>(&v16, 3, 6), "{v16:?}");
            let u16v: [u32; 16] = std::array::from_fn(|q| if v16[q] == NEVER { 0 } else { v16[q] as u32 + 1 });
            assert_eq!(chord_arc::<u32, 16, 3, 6>(&u16v), naive_ring::<16>(&v16, 3, 6));
            let v20: [i64; 20] = std::array::from_fn(|_| if r.next() % 5 == 0 { NEVER } else { (r.next() % (k + 3)) as i64 });
            assert_eq!(chord_arc::<i64, 20, 4, 8>(&v20), naive_ring::<20>(&v20, 4, 8), "{v20:?}");
            let u20v: [u32; 20] = std::array::from_fn(|q| if v20[q] == NEVER { 0 } else { v20[q] as u32 + 1 });
            assert_eq!(chord_arc::<u32, 20, 4, 8>(&u20v), naive_ring::<20>(&v20, 4, 8));
        }
    }

    #[test]
    fn batched_efast_equals_serial_reference_on_dense_and_sparse_streams() {
        for (w, h, span, tick, seed) in [(64, 48, 12, 3, 1), (240, 180, 9, 2, 2), (1280, 720, 7, 1, 3), (37, 23, 20, 4, 4), (64, 48, 40, 1, 5)] {
            let (x, y, p, t) = hot(120_000, w, h, seed, span, tick);
            let want = naive_efast(w, h, &x, &y, &p, &t);
            let mut got = vec![false; t.len()];
            let nc = Efast::new(w, h).run(&x, &y, &p, &t, &mut got).unwrap();
            assert_eq!(got, want, "{w}x{h}");
            assert_eq!(nc, want.iter().filter(|&&b| b).count());
            assert!(nc > 0, "{w}x{h}");
        }
    }

    #[test]
    fn wide_fallback_keeps_flags_on_regressions_and_huge_ranges() {
        let (w, h) = (64, 48);
        let (x, y, p, mut t) = hot(60_000, w, h, 9, 14, 3);
        for v in t[30_000..].iter_mut() {
            *v += 1i64 << 40;
        }
        t.swap(1000, 1500);
        let want = naive_efast(w, h, &x, &y, &p, &t);
        let mut d = Efast::new(w, h);
        let mut got = vec![false; t.len()];
        for (a, b) in [(0, 777), (777, 29_999), (29_999, 45_001), (45_001, 60_000)] {
            d.run(&x[a..b], &y[a..b], &p[a..b], &t[a..b], &mut got[a..b]).unwrap();
        }
        assert_eq!(got, want);
        let mut e = Efast::new(w, h);
        let mut g2 = vec![false; 20_000];
        e.run(&x[..20_000], &y[..20_000], &p[..20_000], &t[..20_000], &mut g2).unwrap();
        let s = e.surface();
        assert_eq!(s[(p[19_999] > 0) as usize * w * h + y[19_999] as usize * w + x[19_999] as usize], t[19_999]);
    }

    #[test]
    fn portable_path_equals_serial_reference() {
        let (w, h) = (240, 180);
        let (x, y, p, t) = hot(50_000, w, h, 21, 10, 2);
        let want = naive_efast(w, h, &x, &y, &p, &t);
        let mut e = Efast::new(w, h);
        e.base = Some(t.iter().copied().min().unwrap());
        let mut got = vec![false; t.len()];
        efast_fast(&mut e, &x, &y, &p, &t, &mut got);
        assert_eq!(got, want);
        assert!(want.iter().any(|&b| b));
    }

    #[test]
    fn tiled_threads_equal_serial_reference() {
        for (w, h, span, seed) in [(240, 180, 60, 31), (346, 260, 120, 32), (64, 48, 30, 33)] {
            let (x, y, p, t) = hot(150_000, w, h, seed, span, 2);
            let want = naive_efast(w, h, &x, &y, &p, &t);
            for (th, tl) in [(2, 2), (4, 16), (7, 40), (16, 64)] {
                let mut got = vec![false; t.len()];
                let nc = efast_tiled(w, h, &x, &y, &p, &t, &mut got, th, tl).unwrap();
                assert_eq!(got, want, "{w}x{h} {th} {tl}");
                assert_eq!(nc, want.iter().filter(|&&b| b).count());
            }
        }
    }

    #[test]
    fn outside_event_is_an_error() {
        let mut d = Efast::new(8, 8);
        let mut o = vec![false; 1];
        assert!(d.run(&[8], &[0], &[0], &[1], &mut o).is_err());
    }

    #[test]
    fn tracker_links_a_moving_corner_and_splits_far_ones() {
        let mut tr = Tracker::new(64, 48, 3.0, 100);
        let x = [10, 11, 12, 40, 13, 14, 40];
        let y = [10, 10, 11, 30, 11, 12, 30];
        let t = [0, 10, 20, 25, 30, 40, 500];
        let c = [true, true, true, true, false, true, true];
        let mut ids = [0i64; 7];
        let made = tr.run(&x, &y, &t, &c, &mut ids).unwrap();
        assert_eq!(ids, [0, 0, 0, 1, -1, 0, 2]);
        assert_eq!(made, 3);
        assert_eq!(tr.tracks(), 3);
    }

    #[test]
    fn tracker_batches_equal_one_run() {
        let (w, h) = (64, 48);
        let (x, y, p, t) = synth(40_000, w, h, 9);
        let mut c = vec![false; t.len()];
        Efast::new(w, h).run(&x, &y, &p, &t, &mut c).unwrap();
        let mut a = vec![0i64; t.len()];
        Tracker::new(w, h, 4.0, 2_000).run(&x, &y, &t, &c, &mut a).unwrap();
        let mut tr = Tracker::new(w, h, 4.0, 2_000);
        let mut b = vec![0i64; t.len()];
        let k = t.len() / 2;
        tr.run(&x[..k], &y[..k], &t[..k], &c[..k], &mut b[..k]).unwrap();
        tr.run(&x[k..], &y[k..], &t[k..], &c[k..], &mut b[k..]).unwrap();
        assert_eq!(a, b);
        assert!(a.iter().any(|&v| v > 0));
    }

    #[test]
    fn compact_u32_and_i64_equal_serial_reference() {
        for (w, h, span, tick, seed) in [(64, 48, 12, 3, 7), (240, 180, 9, 2, 8), (1280, 720, 7, 1, 9)] {
            let (x, y, p, t) = hot(80_000, w, h, seed, span, tick);
            let want = naive_efast(w, h, &x, &y, &p, &t);
            let xu: Vec<u16> = x.iter().map(|&v| v as u16).collect();
            let yu: Vec<u16> = y.iter().map(|&v| v as u16).collect();
            let pu: Vec<u8> = p.iter().map(|&v| (v > 0) as u8).collect();
            let tu: Vec<u32> = t.iter().map(|&v| v as u32).collect();
            let mut g32 = vec![0u8; t.len()];
            let n32 = Efast::new(w, h).run_compact_u32(&xu, &yu, &pu, &tu, &mut g32).unwrap();
            assert_eq!(g32.iter().map(|&b| b != 0).collect::<Vec<_>>(), want);
            assert_eq!(n32, want.iter().filter(|&&b| b).count());
            let mut g64 = vec![0u8; t.len()];
            let n64 = Efast::new(w, h).run_compact_i64(&xu, &yu, &pu, &t, &mut g64).unwrap();
            assert_eq!(g64, g32);
            assert_eq!(n64, n32);
        }
    }
}
