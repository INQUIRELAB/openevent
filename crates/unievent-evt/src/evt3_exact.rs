#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;
use std::vec;
use std::vec::Vec;

pub const INVALID_Y: u32 = 0xFFF;
pub const THETA: u32 = 2048;
pub const SLACK: usize = 400;
const CHUNK: usize = 8192;

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct State {
    pub y: u32,
    pub vb: u32,
    pub hvb: bool,
    pub t: u64,
}

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct Clock {
    pub changes: u64,
    pub wraps: u64,
    pub bad: u64,
    pub max_adv: u32,
    pub tail: u64,
}

impl Clock {
    #[inline(always)]
    fn pair(&mut self, prev: u32, c: u32) -> bool {
        self.changes += 1;
        let wrap = prev >= THETA + c;
        let adv = if wrap {
            c + 4096 - prev
        } else if c >= prev {
            c - prev
        } else {
            self.bad += 1;
            0
        };
        self.wraps += wrap as u64;
        self.max_adv = self.max_adv.max(adv);
        wrap
    }

    pub fn merge(&mut self, o: &Clock) {
        self.changes += o.changes;
        self.wraps += o.wraps;
        self.bad += o.bad;
        self.max_adv = self.max_adv.max(o.max_adv);
        self.tail += o.tail;
    }

    pub fn finish(&mut self, w: &[u16], s: &State) {
        let mut hi = (s.t >> 12 & 0xFFF) as u32;
        for &v in &w[w.len() - (self.tail as usize).min(w.len())..] {
            let c = (v & 0xFFF) as u32;
            if v >> 12 == 8 && c != hi {
                self.pair(hi, c);
                hi = c;
            }
        }
    }

    pub fn hypothesis_holds(&self) -> bool {
        self.bad == 0 && self.max_adv <= 4096 - THETA
    }

    pub fn max_gap_us(&self) -> u64 {
        self.max_adv as u64 * 4096
    }
}

#[derive(Clone, Copy)]
pub struct Cols {
    pub x: *mut u16,
    pub y: *mut u16,
    pub p: *mut u8,
    pub t: *mut i64,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct EventCD {
    pub x: u16,
    pub y: u16,
    pub p: i16,
    pub t: i64,
}

impl Cols {
    fn aos(e: *mut EventCD) -> Cols {
        Cols { x: e as *mut u16, y: core::ptr::null_mut(), p: core::ptr::null_mut(), t: core::ptr::null_mut() }
    }

    #[inline(always)]
    fn ev(self) -> *mut EventCD {
        self.x as *mut EventCD
    }
}

#[derive(Clone, Default, Debug, PartialEq, Eq)]
pub struct Columns {
    pub x: Vec<u16>,
    pub y: Vec<u16>,
    pub p: Vec<u8>,
    pub t: Vec<i64>,
}

impl Columns {
    pub fn len(&self) -> usize {
        self.x.len()
    }

    pub fn is_empty(&self) -> bool {
        self.x.is_empty()
    }

    fn fill(&mut self, w: &[u16], pos: &mut usize, s: &mut State, clk: &mut Clock, width: u32, height: u32) {
        while *pos < w.len() {
            let k = self.x.len();
            self.x.reserve(CHUNK + SLACK);
            self.y.reserve(CHUNK + SLACK);
            self.p.reserve(CHUNK + SLACK);
            self.t.reserve(CHUNK + SLACK);
            unsafe {
                let o = Cols { x: self.x.as_mut_ptr().add(k), y: self.y.as_mut_ptr().add(k), p: self.p.as_mut_ptr().add(k), t: self.t.as_mut_ptr().add(k) };
                let got = decode(w, pos, s, clk, o, CHUNK + SLACK, width, height);
                self.x.set_len(k + got);
                self.y.set_len(k + got);
                self.p.set_len(k + got);
                self.t.set_len(k + got);
            }
        }
    }
}

pub fn decode_serial(w: &[u16], width: u32, height: u32) -> (Columns, Clock) {
    let mut cols = Columns::default();
    let mut clk = Clock::default();
    if let Some((mut pos, mut s)) = start(w) {
        cols.fill(w, &mut pos, &mut s, &mut clk, width, height);
        clk.finish(w, &s);
    }
    (cols, clk)
}

pub fn start(w: &[u16]) -> Option<(usize, State)> {
    let f = w.iter().position(|&v| v >> 12 == 8)?;
    let c = (w[f] & 0xFFF) as u64;
    Some((f + 1, State { y: INVALID_Y, vb: 0, hvb: false, t: c << 12 }))
}

pub fn reference<F: FnMut(u16, u16, u8, i64)>(w: &[u16], width: u32, height: u32, mut f: F) {
    let mut p = 0;
    while p < w.len() && w[p] >> 12 != 8 {
        p += 1;
    }
    if p >= w.len() {
        return;
    }
    let (mut lo, mut hi, mut lp) = (0u64, ((w[p] & 0xFFF) as u64).saturating_sub(1), 0u64);
    let mut st = [0u32; 16];
    let (mut valid, mut cd, mut hvb) = (false, false, false);
    while p < w.len() {
        let ty = (w[p] >> 12) as usize;
        let c = (w[p] & 0xFFF) as u32;
        let ts = (lp << 24 | hi << 12 | lo) as i64;
        match ty {
            2 => {
                if valid {
                    f((c & 0x7FF) as u16, st[0] as u16, (c >> 11) as u8, ts);
                }
                p += 1;
            }
            4 => {
                if p + 3 > w.len() {
                    break;
                }
                if valid {
                    let base = st[3] & 0xF7FF;
                    if hvb && base + 32 <= width {
                        let m = c | ((w[p + 1] & 0xFFF) as u32) << 12 | ((w[p + 2] & 0xFF) as u32) << 24;
                        for b in 0..32 {
                            if m >> b & 1 == 1 {
                                f((base as u16).wrapping_add(b), st[0] as u16, (st[3] >> 11 & 1) as u8, ts);
                            }
                        }
                    } else {
                        hvb = false;
                    }
                    st[3] = st[3].wrapping_add(32);
                }
                p += 3;
            }
            8 => {
                let c = c as u64;
                lp += (hi >= 2048 + c) as u64;
                lo = if hi == c { lo } else { 0 };
                hi = c;
                p += 1;
            }
            0xA => p += 1,
            0xE => {
                if p + 1 < w.len() && w[p + 1] >> 12 == 0xF {
                    if p + 4 > w.len() {
                        break;
                    }
                    p += 4;
                } else {
                    p += 1;
                }
            }
            _ => {
                st[ty] = c;
                if ty < 2 {
                    cd = ty == 0;
                }
                valid = cd && st[0] < height;
                if ty == 6 {
                    lo = c as u64;
                }
                if ty == 3 {
                    hvb = true;
                }
                p += 1;
            }
        }
    }
}

#[inline(always)]
unsafe fn group_scalar<const A: bool>(o: Cols, n: usize, m: u32, vb: u32, y: u32, t: u64) -> usize {
    unsafe {
        let base = (vb & 0xF7FF) as u16;
        let pol = (vb >> 11 & 1) as u8;
        let mut mm = m;
        let mut k = n;
        while mm != 0 {
            if A {
                *o.ev().add(k) = EventCD { x: base.wrapping_add(mm.trailing_zeros() as u16), y: y as u16, p: pol as i16, t: t as i64 };
            } else {
                *o.x.add(k) = base.wrapping_add(mm.trailing_zeros() as u16);
                *o.y.add(k) = y as u16;
                *o.p.add(k) = pol;
                *o.t.add(k) = t as i64;
            }
            mm &= mm - 1;
            k += 1;
        }
        k
    }
}

#[inline(always)]
unsafe fn unit<const WIDE: bool, const A: bool>(w: &[u16], p: &mut usize, y: &mut u32, vb: &mut u32, hvb: &mut bool, t: &mut u64, clk: &mut Clock, o: Cols, n: &mut usize, width: u32, height: u32) -> bool {
    unsafe {
        let nw = w.len();
        let v = *w.get_unchecked(*p) as u32;
        let c = v & 0xFFF;
        match v >> 12 {
            0 => *y = c,
            2 => {
                if A {
                    *o.ev().add(*n) = EventCD { x: (c & 0x7FF) as u16, y: *y as u16, p: (c >> 11) as i16, t: *t as i64 };
                } else {
                    *o.x.add(*n) = (c & 0x7FF) as u16;
                    *o.y.add(*n) = *y as u16;
                    *o.p.add(*n) = (c >> 11) as u8;
                    *o.t.add(*n) = *t as i64;
                }
                *n += (*y < height) as usize;
            }
            6 => *t = (*t & !0xFFF) | c as u64,
            4 => {
                if *p + 3 > nw {
                    clk.tail += (nw - *p) as u64;
                    *p = nw;
                    return false;
                }
                if *y < height {
                    if *hvb && (*vb & 0xF7FF) + 32 <= width {
                        let m = c | ((*w.get_unchecked(*p + 1) & 0xFFF) as u32) << 12 | ((*w.get_unchecked(*p + 2) & 0xFF) as u32) << 24;
                        #[cfg(target_arch = "x86_64")]
                        {
                            *n = if WIDE {
                                if A {
                                    group_aos_avx(o, *n, m, *vb, *y, *t)
                                } else {
                                    group_avx(o, *n, m, *vb, *y, *t)
                                }
                            } else {
                                group_scalar::<A>(o, *n, m, *vb, *y, *t)
                            };
                        }
                        #[cfg(not(target_arch = "x86_64"))]
                        {
                            *n = group_scalar::<A>(o, *n, m, *vb, *y, *t);
                        }
                    } else {
                        *hvb = false;
                    }
                    *vb = vb.wrapping_add(32);
                }
                *p += 3;
                return true;
            }
            8 => {
                let hi = (*t >> 12 & 0xFFF) as u32;
                if hi != c {
                    let wrap = clk.pair(hi, c);
                    *t = ((*t >> 24) + wrap as u64) << 24 | (c as u64) << 12;
                }
            }
            3 => {
                *vb = c;
                *hvb = true;
            }
            1 => *y = INVALID_Y,
            0xE => {
                if *p + 1 < nw && *w.get_unchecked(*p + 1) >> 12 == 0xF {
                    if *p + 4 > nw {
                        clk.tail += (nw - *p) as u64;
                        *p = nw;
                        return false;
                    }
                    *p += 4;
                } else {
                    *p += 1;
                }
                return true;
            }
            _ => {}
        }
        *p += 1;
        true
    }
}

unsafe fn decode_scalar<const A: bool>(w: &[u16], pos: &mut usize, s: &mut State, clk: &mut Clock, o: Cols, cap: usize, width: u32, height: u32) -> usize {
    let State { mut y, mut vb, mut hvb, mut t } = *s;
    let (mut p, mut n) = (*pos, 0usize);
    while p < w.len() && n + SLACK <= cap {
        if !unsafe { unit::<false, A>(w, &mut p, &mut y, &mut vb, &mut hvb, &mut t, clk, o, &mut n, width, height) } {
            break;
        }
    }
    *s = State { y, vb, hvb, t };
    *pos = p;
    n
}

#[cfg(target_arch = "x86_64")]
static IOTA0: [u16; 32] = {
    let mut a = [0u16; 32];
    let mut i = 0;
    while i < 32 {
        a[i] = i as u16;
        i += 1;
    }
    a
};

#[cfg(target_arch = "x86_64")]
static IOTAB: [u16; 32] = {
    let mut a = [0u16; 32];
    let mut i = 0;
    while i < 32 {
        a[i] = 32 + i as u16;
        i += 1;
    }
    a
};

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi2,bmi1,bmi2,popcnt,lzcnt")]
unsafe fn group_avx(o: Cols, n: usize, m: u32, vb: u32, y: u32, t: u64) -> usize {
    unsafe {
        let cnt = m.count_ones() as usize;
        let base = _mm512_set1_epi16((vb & 0xF7FF) as u16 as i16);
        let xs = _mm512_maskz_compress_epi16(m, _mm512_add_epi16(base, _mm512_loadu_si512(IOTA0.as_ptr() as *const _)));
        _mm512_storeu_si512(o.x.add(n) as *mut _, xs);
        _mm512_storeu_si512(o.y.add(n) as *mut _, _mm512_set1_epi16(y as u16 as i16));
        _mm256_storeu_si256(o.p.add(n) as *mut _, _mm256_set1_epi8((vb >> 11 & 1) as i8));
        let tv = _mm512_set1_epi64(t as i64);
        let tp = o.t.add(n) as *mut __m512i;
        _mm512_storeu_si512(tp as *mut _, tv);
        if cnt > 8 {
            _mm512_storeu_si512(tp.add(1) as *mut _, tv);
            if cnt > 16 {
                _mm512_storeu_si512(tp.add(2) as *mut _, tv);
                if cnt > 24 {
                    _mm512_storeu_si512(tp.add(3) as *mut _, tv);
                }
            }
        }
        n + cnt
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi2,bmi1,bmi2,popcnt,lzcnt")]
unsafe fn singles(o: Cols, n: usize, m: u32, c: __m512i, y_at: __m512i, l_at: __m512i, th: __m512i) -> usize {
    unsafe {
        let cnt = m.count_ones() as usize;
        let xs = _mm512_maskz_compress_epi16(m, c);
        let ys = _mm512_maskz_compress_epi16(m, y_at);
        let ls = _mm512_maskz_compress_epi16(m, l_at);
        _mm512_storeu_si512(o.x.add(n) as *mut _, _mm512_and_si512(xs, _mm512_set1_epi16(0x07FF)));
        _mm512_storeu_si512(o.y.add(n) as *mut _, ys);
        _mm256_storeu_si256(o.p.add(n) as *mut _, _mm512_cvtepi16_epi8(_mm512_srli_epi16::<11>(xs)));
        let tp = o.t.add(n) as *mut __m512i;
        _mm512_storeu_si512(tp as *mut _, _mm512_add_epi64(th, _mm512_cvtepu16_epi64(_mm512_castsi512_si128(ls))));
        if cnt > 8 {
            _mm512_storeu_si512(tp.add(1) as *mut _, _mm512_add_epi64(th, _mm512_cvtepu16_epi64(_mm512_extracti32x4_epi32::<1>(ls))));
            if cnt > 16 {
                _mm512_storeu_si512(tp.add(2) as *mut _, _mm512_add_epi64(th, _mm512_cvtepu16_epi64(_mm512_extracti32x4_epi32::<2>(ls))));
                if cnt > 24 {
                    _mm512_storeu_si512(tp.add(3) as *mut _, _mm512_add_epi64(th, _mm512_cvtepu16_epi64(_mm512_extracti32x4_epi32::<3>(ls))));
                }
            }
        }
        n + cnt
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi2,bmi1,bmi2,popcnt,lzcnt")]
unsafe fn store8(e: *mut EventCD, hdr: __m512i, tt: __m512i) {
    unsafe {
        let lo = _mm512_set_epi64(11, 3, 10, 2, 9, 1, 8, 0);
        let hi = _mm512_set_epi64(15, 7, 14, 6, 13, 5, 12, 4);
        let q = e as *mut __m512i;
        _mm512_storeu_si512(q as *mut _, _mm512_permutex2var_epi64(hdr, lo, tt));
        _mm512_storeu_si512(q.add(1) as *mut _, _mm512_permutex2var_epi64(hdr, hi, tt));
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi2,bmi1,bmi2,popcnt,lzcnt")]
unsafe fn group_aos_avx(o: Cols, n: usize, m: u32, vb: u32, y: u32, t: u64) -> usize {
    unsafe {
        let cnt = m.count_ones() as usize;
        let base = _mm512_set1_epi16((vb & 0xF7FF) as u16 as i16);
        let xs = _mm512_maskz_compress_epi16(m, _mm512_add_epi16(base, _mm512_loadu_si512(IOTA0.as_ptr() as *const _)));
        let yp = _mm512_set1_epi64(((y as u64 & 0xFFFF) << 16 | ((vb >> 11 & 1) as u64) << 32) as i64);
        let tv = _mm512_set1_epi64(t as i64);
        let e = o.ev().add(n);
        store8(e, _mm512_or_si512(yp, _mm512_cvtepu16_epi64(_mm512_castsi512_si128(xs))), tv);
        if cnt > 8 {
            store8(e.add(8), _mm512_or_si512(yp, _mm512_cvtepu16_epi64(_mm512_extracti32x4_epi32::<1>(xs))), tv);
            if cnt > 16 {
                store8(e.add(16), _mm512_or_si512(yp, _mm512_cvtepu16_epi64(_mm512_extracti32x4_epi32::<2>(xs))), tv);
                if cnt > 24 {
                    store8(e.add(24), _mm512_or_si512(yp, _mm512_cvtepu16_epi64(_mm512_extracti32x4_epi32::<3>(xs))), tv);
                }
            }
        }
        n + cnt
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi2,bmi1,bmi2,popcnt,lzcnt")]
unsafe fn single8(e: *mut EventCD, x: __m128i, y: __m128i, l: __m128i, th: __m512i) {
    unsafe {
        let x64 = _mm512_cvtepu16_epi64(x);
        let hdr = _mm512_or_si512(_mm512_or_si512(_mm512_and_si512(x64, _mm512_set1_epi64(0x7FF)), _mm512_slli_epi64::<32>(_mm512_srli_epi64::<11>(x64))), _mm512_slli_epi64::<16>(_mm512_cvtepu16_epi64(y)));
        store8(e, hdr, _mm512_add_epi64(th, _mm512_cvtepu16_epi64(l)));
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi2,bmi1,bmi2,popcnt,lzcnt")]
unsafe fn singles_aos(o: Cols, n: usize, m: u32, c: __m512i, y_at: __m512i, l_at: __m512i, th: __m512i) -> usize {
    unsafe {
        let cnt = m.count_ones() as usize;
        let xs = _mm512_maskz_compress_epi16(m, c);
        let ys = _mm512_maskz_compress_epi16(m, y_at);
        let ls = _mm512_maskz_compress_epi16(m, l_at);
        let e = o.ev().add(n);
        single8(e, _mm512_castsi512_si128(xs), _mm512_castsi512_si128(ys), _mm512_castsi512_si128(ls), th);
        if cnt > 8 {
            single8(e.add(8), _mm512_extracti32x4_epi32::<1>(xs), _mm512_extracti32x4_epi32::<1>(ys), _mm512_extracti32x4_epi32::<1>(ls), th);
            if cnt > 16 {
                single8(e.add(16), _mm512_extracti32x4_epi32::<2>(xs), _mm512_extracti32x4_epi32::<2>(ys), _mm512_extracti32x4_epi32::<2>(ls), th);
                if cnt > 24 {
                    single8(e.add(24), _mm512_extracti32x4_epi32::<3>(xs), _mm512_extracti32x4_epi32::<3>(ys), _mm512_extracti32x4_epi32::<3>(ls), th);
                }
            }
        }
        n + cnt
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi2,bmi1,bmi2,popcnt,lzcnt")]
unsafe fn decode_avx<const A: bool>(w: &[u16], pos: &mut usize, s: &mut State, clk: &mut Clock, o: Cols, cap: usize, width: u32, height: u32) -> usize {
    unsafe {
        let nw = w.len();
        let wp = w.as_ptr();
        let State { mut y, mut vb, mut hvb, mut t } = *s;
        let (mut p, mut n) = (*pos, 0usize);
        let iotab = _mm512_loadu_si512(IOTAB.as_ptr() as *const _);
        let iota0 = _mm512_loadu_si512(IOTA0.as_ptr() as *const _);
        let sh1 = _mm512_sub_epi16(iota0, _mm512_set1_epi16(1));
        let sh2 = _mm512_sub_epi16(iota0, _mm512_set1_epi16(2));
        let sh4 = _mm512_sub_epi16(iota0, _mm512_set1_epi16(4));
        let sh8 = _mm512_sub_epi16(iota0, _mm512_set1_epi16(8));
        let sh16 = _mm512_sub_epi16(iota0, _mm512_set1_epi16(16));
        let k0fff = _mm512_set1_epi16(0x0FFF);
        let zero = _mm512_setzero_si512();
        let one = _mm512_set1_epi16(1);
        let two = _mm512_set1_epi16(2);
        let three = _mm512_set1_epi16(3);
        let four = _mm512_set1_epi16(4);
        let five = _mm512_set1_epi16(5);
        let six = _mm512_set1_epi16(6);
        let eight = _mm512_set1_epi16(8);
        let fourteen = _mm512_set1_epi16(14);
        let hv = _mm512_set1_epi16(height.min(0xFFFF) as u16 as i16);
        let mut yarr = [0u16; 32];
        let mut larr = [0u16; 32];
        while p < nw && n + SLACK <= cap {
            if p + 32 <= nw {
                let v = _mm512_loadu_si512(wp.add(p) as *const _);
                let ty = _mm512_srli_epi16::<12>(v);
                let thv = _mm512_set1_epi16((0x8000 | (t >> 12 & 0xFFF)) as u16 as i16);
                let ky = _mm512_cmpeq_epi16_mask(ty, zero);
                let k1 = _mm512_cmpeq_epi16_mask(ty, one);
                let kx = _mm512_cmpeq_epi16_mask(ty, two);
                let k3 = _mm512_cmpeq_epi16_mask(ty, three);
                let k4 = _mm512_cmpeq_epi16_mask(ty, four);
                let k5 = _mm512_cmpeq_epi16_mask(ty, five);
                let kl = _mm512_cmpeq_epi16_mask(ty, six);
                let k8 = _mm512_cmpeq_epi16_mask(ty, eight);
                let ke = _mm512_cmpeq_epi16_mask(ty, fourteen);
                let kh = _mm512_cmpeq_epi16_mask(v, thv);
                let heads = k4 & (k4 >> 1) & (k5 >> 2);
                let covered = heads | heads << 1 | heads << 2;
                let k = ((k8 & !kh) | ke | (k4 & !covered)).trailing_zeros();
                if k > 0 {
                    let lm: u32 = if k == 32 { !0 } else { (1u32 << k) - 1 };
                    let c = _mm512_and_si512(v, k0fff);
                    let cy = _mm512_mask_mov_epi16(c, k1, k0fff);
                    let mut iy = _mm512_maskz_mov_epi16((ky | k1) & lm, iotab);
                    let mut il = _mm512_maskz_mov_epi16(kl & lm, iotab);
                    iy = _mm512_max_epu16(iy, _mm512_maskz_permutexvar_epi16(!1u32, sh1, iy));
                    il = _mm512_max_epu16(il, _mm512_maskz_permutexvar_epi16(!1u32, sh1, il));
                    iy = _mm512_max_epu16(iy, _mm512_maskz_permutexvar_epi16(!3u32, sh2, iy));
                    il = _mm512_max_epu16(il, _mm512_maskz_permutexvar_epi16(!3u32, sh2, il));
                    iy = _mm512_max_epu16(iy, _mm512_maskz_permutexvar_epi16(!15u32, sh4, iy));
                    il = _mm512_max_epu16(il, _mm512_maskz_permutexvar_epi16(!15u32, sh4, il));
                    iy = _mm512_max_epu16(iy, _mm512_maskz_permutexvar_epi16(!255u32, sh8, iy));
                    il = _mm512_max_epu16(il, _mm512_maskz_permutexvar_epi16(!255u32, sh8, il));
                    iy = _mm512_max_epu16(iy, _mm512_maskz_permutexvar_epi16(!65535u32, sh16, iy));
                    il = _mm512_max_epu16(il, _mm512_maskz_permutexvar_epi16(!65535u32, sh16, il));
                    let y_at = _mm512_permutex2var_epi16(_mm512_set1_epi16(y as u16 as i16), iy, cy);
                    let l_at = _mm512_permutex2var_epi16(_mm512_set1_epi16((t & 0xFFF) as u16 as i16), il, c);
                    let kev = kx & lm & _mm512_cmplt_epu16_mask(y_at, hv);
                    let th = _mm512_set1_epi64((t & !0xFFF) as i64);
                    let hd = heads & lm;
                    let kv = k3 & lm;
                    if hd | kv == 0 {
                        n = if A { singles_aos(o, n, kev, c, y_at, l_at, th) } else { singles(o, n, kev, c, y_at, l_at, th) };
                    } else {
                        _mm512_storeu_si512(yarr.as_mut_ptr() as *mut _, y_at);
                        _mm512_storeu_si512(larr.as_mut_ptr() as *mut _, l_at);
                        let mut done = 0u32;
                        let mut hh = hd;
                        while hh != 0 {
                            let h = hh.trailing_zeros();
                            hh &= hh - 1;
                            let below = (1u32 << h) - 1;
                            let sm = kev & below & !done;
                            if sm != 0 {
                                n = if A { singles_aos(o, n, sm, c, y_at, l_at, th) } else { singles(o, n, sm, c, y_at, l_at, th) };
                            }
                            let vv = kv & below & !done;
                            let j = (31u32.wrapping_sub(vv.leading_zeros())) & 31;
                            let cand = (*wp.add(p + j as usize) & 0xFFF) as u32;
                            vb = core::hint::select_unpredictable(vv != 0, cand, vb);
                            hvb |= vv != 0;
                            done = below | 7 << h;
                            let yh = *yarr.get_unchecked(h as usize) as u32;
                            if yh < height {
                                if hvb && (vb & 0xF7FF) + 32 <= width {
                                    let q = p + h as usize;
                                    let mm = (*wp.add(q) & 0xFFF) as u32 | ((*wp.add(q + 1) & 0xFFF) as u32) << 12 | ((*wp.add(q + 2) & 0xFF) as u32) << 24;
                                    let tt = (t & !0xFFF) | *larr.get_unchecked(h as usize) as u64;
                                    n = if A { group_aos_avx(o, n, mm, vb, yh, tt) } else { group_avx(o, n, mm, vb, yh, tt) };
                                } else {
                                    hvb = false;
                                }
                                vb = vb.wrapping_add(32);
                            }
                        }
                        let sm = kev & !done;
                        if sm != 0 {
                            n = if A { singles_aos(o, n, sm, c, y_at, l_at, th) } else { singles(o, n, sm, c, y_at, l_at, th) };
                        }
                        let vv = kv & !done;
                        let j = (31u32.wrapping_sub(vv.leading_zeros())) & 31;
                        let cand = (*wp.add(p + j as usize) & 0xFFF) as u32;
                        vb = core::hint::select_unpredictable(vv != 0, cand, vb);
                        hvb |= vv != 0;
                    }
                    let last = _mm512_set1_epi16((k - 1) as i16);
                    y = (_mm_cvtsi128_si32(_mm512_castsi512_si128(_mm512_permutexvar_epi16(last, y_at))) as u32) & 0xFFFF;
                    let lo = (_mm_cvtsi128_si32(_mm512_castsi512_si128(_mm512_permutexvar_epi16(last, l_at))) as u64) & 0xFFFF;
                    t = (t & !0xFFF) | lo;
                    p += k as usize;
                    if k == 32 || n + SLACK > cap {
                        continue;
                    }
                }
            }
            if !unit::<true, A>(w, &mut p, &mut y, &mut vb, &mut hvb, &mut t, clk, o, &mut n, width, height) {
                break;
            }
        }
        *s = State { y, vb, hvb, t };
        *pos = p;
        n
    }
}

fn forced_scalar() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| std::env::var_os("EVT3_EXACT_SCALAR").is_some())
}

#[cfg(target_arch = "x86_64")]
fn wide() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| !forced_scalar() && std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx512bw") && std::is_x86_feature_detected!("avx512vbmi2") && std::is_x86_feature_detected!("avx512vl") && std::is_x86_feature_detected!("lzcnt") && std::is_x86_feature_detected!("bmi2"))
}

pub unsafe fn decode(w: &[u16], pos: &mut usize, s: &mut State, clk: &mut Clock, o: Cols, cap: usize, width: u32, height: u32) -> usize {
    assert!(cap > SLACK + 192, "cap must exceed SLACK + 192");
    #[cfg(target_arch = "x86_64")]
    {
        if wide() {
            return unsafe { decode_avx::<false>(w, pos, s, clk, o, cap, width, height) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if !forced_scalar() {
            let mut b = crate::evt3_block::State { y: s.y, vb: s.vb, hvb: s.hvb, t: s.t, started: true };
            let o2 = crate::evt3_block::Cols { x: o.x, y: o.y, p: o.p, t: o.t };
            let n = unsafe {
                crate::evt3_block::decode_with(w, pos, &mut b, o2, cap, width, height, &mut |a, c| {
                    clk.pair(a, c);
                })
            };
            *s = State { y: b.y, vb: b.vb, hvb: b.hvb, t: b.t };
            return n;
        }
    }
    unsafe { decode_scalar::<false>(w, pos, s, clk, o, cap, width, height) }
}

pub unsafe fn decode_aos(w: &[u16], pos: &mut usize, s: &mut State, clk: &mut Clock, out: *mut EventCD, cap: usize, width: u32, height: u32) -> usize {
    assert!(cap > SLACK + 192, "cap must exceed SLACK + 192");
    let o = Cols::aos(out);
    #[cfg(target_arch = "x86_64")]
    {
        if wide() {
            return unsafe { decode_avx::<true>(w, pos, s, clk, o, cap, width, height) };
        }
    }
    unsafe { decode_scalar::<true>(w, pos, s, clk, o, cap, width, height) }
}

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct Summary {
    pub row: Option<u32>,
    pub vb_seen: bool,
    pub vlast: u32,
    pub a: u32,
    pub b: u32,
    pub h_first: Option<u32>,
    pub h_last: u32,
    pub clk: Clock,
    pub low_any: Option<u32>,
    pub low_p1: Option<u32>,
    pub low_pc: Option<u32>,
    pub pc: bool,
}

impl Summary {
    #[inline(always)]
    fn step(&mut self, w: &[u16], p: &mut usize, height: u32) -> bool {
        let nw = w.len();
        let v = w[*p] as u32;
        let c = v & 0xFFF;
        match v >> 12 {
            0 => self.row = Some(c),
            1 => self.row = Some(INVALID_Y),
            3 => {
                self.vb_seen = true;
                self.vlast = c;
                self.a = 0;
                self.b = 0;
            }
            4 => {
                if *p + 3 > nw {
                    self.clk.tail += (nw - *p) as u64;
                    *p = nw;
                    return false;
                }
                match self.row {
                    None => self.a += 1,
                    Some(y) => self.b += (y < height) as u32,
                }
                *p += 3;
                return true;
            }
            6 => self.low(c),
            8 => self.high(c),
            0xE => {
                if *p + 1 < nw && w[*p + 1] >> 12 == 0xF {
                    if *p + 4 > nw {
                        self.clk.tail += (nw - *p) as u64;
                        *p = nw;
                        return false;
                    }
                    *p += 4;
                } else {
                    *p += 1;
                }
                return true;
            }
            _ => {}
        }
        *p += 1;
        true
    }

    #[inline(always)]
    fn low(&mut self, c: u32) {
        self.low_any = Some(c);
        if self.h_first.is_some() {
            self.low_p1 = Some(c);
        }
        if self.pc {
            self.low_pc = Some(c);
        }
    }

    #[inline(always)]
    fn high(&mut self, c: u32) {
        if self.h_first.is_none() {
            self.h_first = Some(c);
            self.low_p1 = None;
        } else if c != self.h_last {
            self.clk.pair(self.h_last, c);
            self.pc = true;
            self.low_pc = None;
        }
        self.h_last = c;
    }

    pub fn apply(&self, s: &State, clk: &mut Clock, width: u32, height: u32) -> State {
        let rho = s.y < height;
        let g = self.b + if rho { self.a } else { 0 };
        let (v0, h0) = if self.vb_seen { (self.vlast, true) } else { (s.vb, s.hvb) };
        let mut hvb = h0;
        let mut i = 0;
        while hvb && i < g {
            hvb = (v0.wrapping_add(32 * i) & 0xF7FF) + 32 <= width;
            i += 1;
        }
        let vb = v0.wrapping_add(32u32.wrapping_mul(g));
        let (lp, hi, lo) = (s.t >> 24, (s.t >> 12 & 0xFFF) as u32, (s.t & 0xFFF) as u32);
        let t = match self.h_first {
            None => lp << 24 | (hi as u64) << 12 | self.low_any.unwrap_or(lo) as u64,
            Some(h1) => {
                let changed = hi != h1;
                let wrap = if changed { clk.pair(hi, h1) } else { false };
                let lo2 = if self.pc {
                    self.low_pc.unwrap_or(0)
                } else if changed {
                    self.low_p1.unwrap_or(0)
                } else {
                    self.low_any.unwrap_or(lo)
                };
                (lp + wrap as u64 + self.clk.wraps) << 24 | (self.h_last as u64) << 12 | lo2 as u64
            }
        };
        clk.merge(&self.clk);
        State { y: self.row.unwrap_or(s.y), vb, hvb, t }
    }
}

pub fn scan(w: &[u16], lo: usize, hi: usize, height: u32) -> Summary {
    #[cfg(target_arch = "x86_64")]
    {
        if wide() {
            return unsafe { scan_avx(w, lo, hi, height) };
        }
    }
    let ww = &w[..hi];
    let mut s = Summary::default();
    let mut p = lo;
    while p < hi && s.step(ww, &mut p, height) {}
    s
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,bmi1,bmi2,popcnt,lzcnt")]
unsafe fn scan_avx(w: &[u16], lo: usize, hi: usize, height: u32) -> Summary {
    unsafe {
        let ww = &w[..hi];
        let wp = ww.as_ptr();
        let mut s = Summary::default();
        let mut p = lo;
        let zero = _mm512_setzero_si512();
        let one = _mm512_set1_epi16(1);
        let three = _mm512_set1_epi16(3);
        let four = _mm512_set1_epi16(4);
        let six = _mm512_set1_epi16(6);
        let eight = _mm512_set1_epi16(8);
        let fourteen = _mm512_set1_epi16(14);
        while p < hi {
            if p + 32 <= hi {
                let ty = _mm512_srli_epi16::<12>(_mm512_loadu_si512(wp.add(p) as *const _));
                let kc = _mm512_cmpeq_epi16_mask(ty, one) | _mm512_cmpeq_epi16_mask(ty, three) | _mm512_cmpeq_epi16_mask(ty, four) | _mm512_cmpeq_epi16_mask(ty, eight) | _mm512_cmpeq_epi16_mask(ty, fourteen);
                let k = kc.trailing_zeros();
                if k > 0 {
                    let lm: u32 = if k == 32 { !0 } else { (1u32 << k) - 1 };
                    let ky = _mm512_cmpeq_epi16_mask(ty, zero) & lm;
                    if ky != 0 {
                        s.row = Some((*wp.add(p + 31 - ky.leading_zeros() as usize) & 0xFFF) as u32);
                    }
                    let kl = _mm512_cmpeq_epi16_mask(ty, six) & lm;
                    if kl != 0 {
                        s.low((*wp.add(p + 31 - kl.leading_zeros() as usize) & 0xFFF) as u32);
                    }
                    p += k as usize;
                    if k == 32 {
                        continue;
                    }
                }
            }
            if !s.step(ww, &mut p, height) {
                break;
            }
        }
        s
    }
}

pub fn boundary(w: &[u16], j: usize) -> bool {
    j >= 3 && {
        let (a, b, c) = (w[j - 1] >> 12, w[j - 2] >> 12, w[j - 3] >> 12);
        a != 4 && a != 0xE && b != 4 && b != 0xE && c != 0xE
    }
}

pub fn snap(w: &[u16], from: usize, cuts: &[usize]) -> Vec<usize> {
    let mut out = vec![from];
    for &c in cuts {
        let mut j = c.max(out[out.len() - 1] + 1);
        while j < w.len() && !boundary(w, j) {
            j += 1;
        }
        if j < w.len() {
            out.push(j);
        }
    }
    out.push(w.len());
    out
}

#[derive(Clone, Debug, Default)]
pub struct Plan {
    pub bounds: Vec<usize>,
    pub entries: Vec<State>,
    pub clock: Clock,
    pub fast: bool,
}

pub fn plan(w: &[u16], cuts: &[usize], width: u32, height: u32) -> Option<Plan> {
    let (p0, s0) = start(w)?;
    let mut sorted: Vec<usize> = cuts.iter().copied().filter(|&c| c > p0).collect();
    sorted.sort_unstable();
    let bounds = snap(w, p0, &sorted);
    let k = bounds.len() - 1;
    let sums: Vec<Summary> = std::thread::scope(|sc| {
        let hs: Vec<_> = (0..k).map(|i| {
            let (lo, hi) = (bounds[i], bounds[i + 1]);
            sc.spawn(move || scan(w, lo, hi, height))
        }).collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut entries = Vec::with_capacity(k + 1);
    entries.push(s0);
    let mut clock = Clock::default();
    for sm in &sums {
        let e = sm.apply(&entries[entries.len() - 1], &mut clock, width, height);
        entries.push(e);
    }
    clock.finish(w, &entries[k]);
    Some(Plan { bounds, entries, clock, fast: false })
}

fn lookback(w: &[u16], p0: usize, s0: &State, j: usize, width: u32, height: u32) -> (State, bool) {
    let mut len = 256usize;
    loop {
        let mut b = j.saturating_sub(len).max(p0);
        while b > p0 && !boundary(w, b) {
            b -= 1;
        }
        let sm = scan(w, b, j, height);
        if b == p0 {
            return (sm.apply(s0, &mut Clock::default(), width, height), true);
        }
        if sm.row.is_some() && sm.vb_seen && sm.a == 0 && sm.pc | sm.low_p1.is_some() {
            if let Some(h1) = sm.h_first {
                let e = sm.apply(&State { y: 0, vb: 0, hvb: false, t: (h1 as u64) << 12 }, &mut Clock::default(), width, height);
                return (State { t: e.t & 0xFF_FFFF, ..e }, false);
            }
        }
        len *= 4;
    }
}

pub fn plan_fast(w: &[u16], cuts: &[usize], width: u32, height: u32) -> Option<Plan> {
    const S: usize = 1 << 15;
    let (p0, s0) = start(w)?;
    let mut sorted: Vec<usize> = cuts.iter().copied().filter(|&c| c > p0).collect();
    sorted.sort_unstable();
    let bounds = snap(w, p0, &sorted);
    let k = bounds.len() - 1;
    let mut entries = Vec::with_capacity(k + 1);
    entries.push(s0);
    let (mut lp, mut prev, mut pos) = (0u64, (s0.t >> 12 & 0xFFF) as u32, p0);
    for &j in &bounds[1..k] {
        let (e, exact) = lookback(w, p0, &s0, j, width, height);
        let hi = (e.t >> 12 & 0xFFF) as u32;
        if exact {
            lp = e.t >> 24;
        } else {
            let mut q = pos;
            while q + S < j {
                q += S;
                match w[q..j].iter().position(|&v| v >> 12 == 8) {
                    Some(r) => {
                        q += r;
                        let c = (w[q] & 0xFFF) as u32;
                        lp += (prev >= c + THETA) as u64;
                        prev = c;
                    }
                    None => break,
                }
            }
            lp += (prev >= hi + THETA) as u64;
        }
        prev = hi;
        pos = j;
        entries.push(State { t: lp << 24 | (e.t & 0xFF_FFFF), ..e });
    }
    entries.push(State::default());
    Some(Plan { bounds, entries, clock: Clock::default(), fast: true })
}

pub fn even_cuts(w: &[u16], parts: usize) -> Vec<usize> {
    (1..parts.max(1)).map(|k| w.len() * k / parts).collect()
}

pub struct Decoded {
    pub blocks: Vec<Columns>,
    pub clock: Clock,
    pub bounds: Vec<usize>,
    pub certified: bool,
}

fn certify<T>(pl: &mut Plan, outs: &[(T, State, Clock)]) -> bool {
    let k = outs.len();
    let mut ok = true;
    for i in 0..k {
        if i + 1 < k || !pl.fast {
            ok &= outs[i].1 == pl.entries[i + 1];
        }
        ok &= i + 1 == k || outs[i].2.tail == 0;
    }
    if pl.fast {
        pl.entries[k] = outs[k - 1].1;
        pl.clock = Clock::default();
        for o in outs {
            pl.clock.merge(&o.2);
        }
    }
    ok
}

fn run_blocks<T: Send, G: Fn(usize, usize, State) -> (T, State, Clock) + Sync>(pl: &Plan, g: G) -> Vec<(T, State, Clock)> {
    let k = pl.bounds.len() - 1;
    let g = &g;
    std::thread::scope(|sc| {
        let hs: Vec<_> = (0..k).map(|i| {
            let (lo, hi, e) = (pl.bounds[i], pl.bounds[i + 1], pl.entries[i]);
            sc.spawn(move || g(lo, hi, e))
        }).collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    })
}

fn certified_run<T: Send, G: Fn(usize, usize, State) -> (T, State, Clock) + Sync>(w: &[u16], cuts: &[usize], width: u32, height: u32, g: G) -> Option<(Vec<T>, Plan, bool)> {
    let mut pl = plan_fast(w, cuts, width, height)?;
    let outs = run_blocks(&pl, &g);
    let mut ok = certify(&mut pl, &outs);
    let outs = if ok {
        outs
    } else {
        pl = plan(w, cuts, width, height)?;
        let outs = run_blocks(&pl, &g);
        ok = certify(&mut pl, &outs);
        outs
    };
    if pl.fast {
        let last = pl.entries[pl.entries.len() - 1];
        pl.clock.finish(w, &last);
    }
    Some((outs.into_iter().map(|o| o.0).collect(), pl, ok))
}

pub fn decode_parallel_cuts(w: &[u16], cuts: &[usize], width: u32, height: u32) -> Decoded {
    let r = certified_run(w, cuts, width, height, |lo, hi, e| {
        let mut cols = Columns::default();
        let (mut s, mut pos, mut clk) = (e, lo, Clock::default());
        cols.fill(&w[..hi], &mut pos, &mut s, &mut clk, width, height);
        (cols, s, clk)
    });
    match r {
        Some((blocks, pl, certified)) => Decoded { blocks, clock: pl.clock, bounds: pl.bounds, certified },
        None => Decoded { blocks: vec![], clock: Clock::default(), bounds: vec![], certified: true },
    }
}

pub fn decode_parallel(w: &[u16], threads: usize, width: u32, height: u32) -> Decoded {
    decode_parallel_cuts(w, &even_cuts(w, threads), width, height)
}

pub fn fold_parallel<T: Send, I: Fn() -> T + Sync, F: Fn(&mut T, &[u16], &[u16], &[u8], &[i64]) + Sync>(w: &[u16], cuts: &[usize], width: u32, height: u32, init: I, f: F) -> Option<(Vec<T>, Plan, bool)> {
    let (init, f) = (&init, &f);
    certified_run(w, cuts, width, height, |lo, hi, e| {
        let mut acc = init();
        let (mut bx, mut by, mut bp, mut bt) = (vec![0u16; CHUNK + SLACK], vec![0u16; CHUNK + SLACK], vec![0u8; CHUNK + SLACK], vec![0i64; CHUNK + SLACK]);
        let o = Cols { x: bx.as_mut_ptr(), y: by.as_mut_ptr(), p: bp.as_mut_ptr(), t: bt.as_mut_ptr() };
        let (mut s, mut pos, mut clk) = (e, lo, Clock::default());
        let ww = &w[..hi];
        while pos < hi {
            let n = unsafe { decode(ww, &mut pos, &mut s, &mut clk, o, CHUNK + SLACK, width, height) };
            f(&mut acc, &bx[..n], &by[..n], &bp[..n], &bt[..n]);
        }
        (acc, s, clk)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rng(seed: &mut u64) -> u64 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        *seed
    }

    fn stream(seed: u64, len: usize, mix: u32) -> Vec<u16> {
        let mut s = seed | 1;
        let mut w = vec![0x8000 | 5];
        let mut hi = 5u16;
        while w.len() < len {
            let r = rng(&mut s);
            let k = (r % 100) as u32;
            let c = (r >> 8) as u16 & 0xFFF;
            if k < 25 {
                w.push(c % 800);
            } else if k < 55 {
                w.push(0x2000 | (c & 0xFFF) % 1400 | (c & 0x800));
            } else if k < 62 {
                w.push(0x6000 | c);
            } else if k < 66 {
                w.push(0x8000 | hi);
            } else if k < 67 {
                hi = (hi + if r >> 40 & 7 == 0 { 3000 } else { 1 }) & 0xFFF;
                w.push(0x8000 | hi);
            } else if k < 67 + mix {
                if r >> 60 & 3 != 0 {
                    w.push(0x3000 | c % 1300 | (r >> 9) as u16 & 0x800);
                }
                w.push(0x4000 | (r >> 20) as u16 & 0xFFF);
                w.push(0x4000 | (r >> 32) as u16 & 0xFFF);
                w.push(0x5000 | (r >> 44) as u16 & 0xFF);
                if r >> 56 & 15 == 0 {
                    w.push(0x4000 | c);
                }
                if r >> 56 & 15 == 1 {
                    w.push(0x5000 | c);
                }
            } else if k < 80 + mix {
                w.push(0xE000 | c);
                if r >> 50 & 3 == 0 {
                    w.push(0xF000 | c);
                    w.push(0xF000 | c);
                    w.push(0x7000 | c);
                }
            } else if k < 83 + mix {
                w.push((r >> 12) as u16);
            } else if k < 85 + mix {
                w.push(0x1000 | c);
            } else {
                w.push(0x2000 | c & 0x7FF);
            }
        }
        w.truncate(len);
        w
    }

    fn reference_vec(w: &[u16], width: u32, height: u32) -> Vec<(u16, u16, u8, i64)> {
        let mut v = Vec::new();
        reference(w, width, height, |x, y, p, t| v.push((x, y, p, t)));
        v
    }

    fn flat(blocks: &[Columns]) -> Vec<(u16, u16, u8, i64)> {
        blocks.iter().flat_map(|c| (0..c.len()).map(move |i| (c.x[i], c.y[i], c.p[i], c.t[i]))).collect()
    }

    fn serial(w: &[u16], width: u32, height: u32) -> (Vec<(u16, u16, u8, i64)>, Clock) {
        let (cols, clk) = decode_serial(w, width, height);
        (flat(&[cols]), clk)
    }

    fn serial_aos(w: &[u16], width: u32, height: u32) -> (Vec<(u16, u16, u8, i64)>, Clock) {
        let mut clk = Clock::default();
        let Some((mut pos, mut s)) = start(w) else { return (Vec::new(), clk) };
        let mut buf = vec![EventCD::default(); w.len() * 32 + 2 * SLACK + 256];
        let mut n = 0usize;
        while pos < w.len() {
            n += unsafe { decode_aos(w, &mut pos, &mut s, &mut clk, buf.as_mut_ptr().add(n), buf.len() - n, width, height) };
        }
        clk.finish(w, &s);
        (buf[..n].iter().map(|e| (e.x, e.y, e.p as u8, e.t)).collect(), clk)
    }

    #[test]
    fn decode_aos_matches_serial() {
        for seed in 1..400u64 {
            for mix in [0u32, 3, 8, 15] {
                let w = stream(seed * 7919 + mix as u64, 50 + (seed as usize * 37) % 3000, mix);
                for (wd, ht) in [(1280u32, 720u32), (640, 480), (304, 240)] {
                    assert_eq!(serial_aos(&w, wd, ht), serial(&w, wd, ht), "seed {seed} mix {mix} {wd}x{ht}");
                }
            }
        }
    }

    #[test]
    fn checker_eof_counterexamples_are_fixed() {
        let base = [0x8064u16, 0x6005, 0x000a, 0x2007, 0xe000];
        for (tail, changes, holds) in [(&[0x8865u16, 0x6009][..], 1u64, false), (&[0x8063, 0x6009][..], 1, false), (&[0x8864, 0x6009][..], 1, true)] {
            let w: Vec<u16> = base.iter().chain(tail).copied().collect();
            let (ev, c) = serial(&w, 1280, 720);
            assert_eq!(ev, reference_vec(&w, 1280, 720));
            assert_eq!((c.changes, c.hypothesis_holds(), c.tail), (changes, holds, 0), "{tail:x?}");
            let d = decode_parallel_cuts(&w, &[4], 1280, 720);
            assert!(d.certified);
            assert_eq!((flat(&d.blocks), d.clock), (ev, c));
            let (_, pl, ok) = fold_parallel(&w, &[4], 1280, 720, || 0usize, |a, x, _, _, _| *a += x.len()).unwrap();
            assert!(ok);
            assert_eq!(pl.clock, c);
        }
        let w = [0x8064u16, 0x6005, 0x000a, 0x2007, 0xe000, 0x6009, 0x2808];
        let (ev, _) = serial(&w, 1280, 720);
        assert_eq!(ev, vec![(7, 10, 0, 100 << 12 | 5), (8, 10, 1, 100 << 12 | 9)]);
        assert_eq!(flat(&decode_parallel_cuts(&w, &[4], 1280, 720).blocks), ev);
    }

    #[test]
    fn truncated_units_at_the_end_are_counted_and_their_time_high_reported() {
        let base = [0x8064u16, 0x6005, 0x000a, 0x3007, 0x2007];
        for (tail, left, changes) in [(&[0x4001u16][..], 1u64, 0u64), (&[0x4001, 0x8865][..], 2, 1), (&[0xe000, 0xf000][..], 2, 0), (&[0xe000, 0xf000, 0x8865][..], 3, 1), (&[0xe000][..], 0, 0)] {
            let w: Vec<u16> = base.iter().chain(tail).copied().collect();
            let (_, c) = serial(&w, 1280, 720);
            assert_eq!((c.tail, c.changes), (left, changes), "{tail:x?}");
            for cut in 1..w.len() {
                let d = decode_parallel_cuts(&w, &[cut], 1280, 720);
                assert!(d.certified);
                assert_eq!(d.clock, c, "{tail:x?} cut {cut}");
            }
        }
    }

    #[test]
    fn every_ending_and_every_cut_match_serial() {
        let alpha = [0x0005u16, 0x02D0, 0x1003, 0x2007, 0x2A07, 0x3010, 0x34F0, 0x4FFF, 0x4001, 0x5081, 0x6003, 0x7001, 0x8064, 0x8065, 0x8865, 0x8863, 0x8864, 0xA001, 0xE000, 0xE001, 0xF00F, 0x9000, 0xB000, 0xC000, 0xD000];
        let mut seed = 99u64;
        for b in 0..10u64 {
            let pre = stream(b * 7 + 3, 24 + (b as usize % 9), 30);
            for &a in &alpha {
                for &c in &alpha {
                    for &d in alpha.iter().step_by(1 + (rng(&mut seed) % 5) as usize) {
                        for t in 1..=3usize {
                            let mut w = pre.clone();
                            w.extend_from_slice(&[a, c, d][..t]);
                            let (ev, ck) = serial(&w, 1280, 720);
                            assert_eq!(ev, reference_vec(&w, 1280, 720), "{w:x?}");
                            for cut in [w.len() - 1, w.len() - 2, w.len() - 3, w.len() - 4, (rng(&mut seed) % w.len() as u64) as usize] {
                                let dd = decode_parallel_cuts(&w, &[cut, cut / 2], 1280, 720);
                                assert!(dd.certified);
                                assert_eq!((flat(&dd.blocks), dd.clock), (ev.clone(), ck), "{w:x?} cut {cut}");
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn decode_matches_reference_on_random_streams() {
        for seed in 1..300u64 {
            for mix in [0u32, 3, 10, 30] {
                for (wd, ht) in [(1280u32, 720u32), (304, 240)] {
                    let w = stream(seed * 7919, 3000 + (seed as usize % 97), mix);
                    assert_eq!(serial(&w, wd, ht).0, reference_vec(&w, wd, ht), "seed {seed} mix {mix} {wd}");
                }
            }
        }
    }

    #[test]
    fn parallel_matches_reference_on_random_cuts() {
        for seed in 1..80u64 {
            for mix in [0u32, 10, 30] {
                let w = stream(seed * 104729, 20000 + seed as usize * 37, mix);
                let want = reference_vec(&w, 1280, 720);
                let mut r = seed * 31 + 7;
                for parts in [1usize, 2, 3, 7, 16, 64, 300] {
                    let d = decode_parallel(&w, parts, 1280, 720);
                    assert!(d.certified, "seed {seed} mix {mix} parts {parts}");
                    assert_eq!(flat(&d.blocks), want, "seed {seed} mix {mix} parts {parts}");
                    let cuts: Vec<usize> = (0..parts).map(|_| (rng(&mut r) % w.len() as u64) as usize).collect();
                    let d = decode_parallel_cuts(&w, &cuts, 1280, 720);
                    assert!(d.certified);
                    assert_eq!(flat(&d.blocks), want, "random cuts seed {seed} mix {mix} parts {parts}");
                }
            }
        }
    }

    #[test]
    fn parallel_clock_matches_serial_clock() {
        for seed in 1..60u64 {
            let w = stream(seed * 15485863, 30000, 10);
            let (_, c1) = serial(&w, 1280, 720);
            for parts in [2usize, 5, 33] {
                let d = decode_parallel(&w, parts, 1280, 720);
                assert_eq!(d.clock, c1, "seed {seed} parts {parts}");
            }
        }
    }

    #[test]
    fn serial_clock_equals_scan_clock() {
        for seed in 1..12u64 {
            let w = stepped(stream(seed * 104729, 360000, 10), 3);
            let c = serial(&w, 1280, 720).1;
            assert!(c.changes > 0 && c.wraps > 0);
            assert_eq!(c, plan(&w, &[], 1280, 720).unwrap().clock, "seed {seed}");
        }
    }

    #[test]
    fn exact_and_fast_plans_agree_on_entries() {
        for seed in 1..20u64 {
            let w = stepped(stream(seed * 3571, 360000, 10), 3);
            let (p0, s0) = start(&w).unwrap();
            assert_eq!(s0.t, (w[p0 - 1] as u64 & 0xFFF) << 12);
            assert!(serial(&w, 1280, 720).1.wraps > 0);
            for parts in [3usize, 17, 120] {
                let cuts = even_cuts(&w, parts);
                assert_eq!(cuts.len(), parts - 1);
                let a = plan(&w, &cuts, 1280, 720).unwrap();
                let b = plan_fast(&w, &cuts, 1280, 720).unwrap();
                let k = a.bounds.len() - 1;
                assert_eq!(a.bounds, b.bounds);
                assert!(!a.fast && b.fast);
                assert_eq!(a.entries[..k], b.entries[..k], "seed {seed} parts {parts}");
                let whole = scan(&w, p0, w.len(), 720).apply(&s0, &mut Clock::default(), 1280, 720);
                assert_eq!(whole, a.entries[k]);
            }
        }
    }

    fn stepped(mut w: Vec<u16>, step: u16) -> Vec<u16> {
        let (mut last, mut h) = (u16::MAX, 0u16);
        for v in w.iter_mut() {
            if *v >> 12 == 8 {
                if *v != last {
                    last = *v;
                    h = (h + step) & 0xFFF;
                }
                *v = 0x8000 | h;
            }
        }
        w
    }

    #[test]
    fn sparse_wrap_samples_fall_back_to_the_exact_plan() {
        for seed in 1..10u64 {
            let w = stepped(stream(seed * 3571, 120000, 10), 7);
            let want = reference_vec(&w, 1280, 720);
            let (v, pl, ok) = fold_parallel(&w, &even_cuts(&w, 3), 1280, 720, Vec::new, |a: &mut Vec<(u16, u16, u8, i64)>, x, y, p, t| a.extend((0..x.len()).map(|i| (x[i], y[i], p[i], t[i])))).unwrap();
            assert!(ok);
            assert_eq!(v.concat(), want, "seed {seed}");
            if seed == 2 {
                assert!(!pl.fast);
            }
        }
    }

    #[test]
    fn fast_plan_certifies_when_pauses_are_short() {
        for seed in 1..25u64 {
            let mut w = stream(seed * 7177, 600000, 10);
            let (mut last, mut h) = (u16::MAX, 0u16);
            for v in w.iter_mut() {
                if *v >> 12 == 8 {
                    if *v != last {
                        last = *v;
                        h = (h + 1) & 0xFFF;
                    }
                    *v = 0x8000 | h;
                }
            }
            let want = reference_vec(&w, 1280, 720);
            let (_, c1) = serial(&w, 1280, 720);
            assert!(c1.wraps > 0 && c1.hypothesis_holds());
            for parts in [2usize, 9, 64] {
                let (v, pl, ok) = fold_parallel(&w, &even_cuts(&w, parts), 1280, 720, Vec::new, |a: &mut Vec<(u16, u16, u8, i64)>, x, y, p, t| a.extend((0..x.len()).map(|i| (x[i], y[i], p[i], t[i])))).unwrap();
                assert!(ok && pl.fast, "seed {seed} parts {parts}");
                assert_eq!(pl.clock, c1);
                assert_eq!(v.concat(), want, "seed {seed} parts {parts}");
            }
        }
    }

    #[test]
    fn scalar_decode_matches_reference() {
        for seed in 1..200u64 {
            for mix in [0u32, 10, 30] {
                let w = stream(seed * 3571, 4000, mix);
                let mut out = Vec::new();
                let (mut x, mut y, mut p, mut t) = (vec![0u16; 300 + SLACK], vec![0u16; 300 + SLACK], vec![0u8; 300 + SLACK], vec![0i64; 300 + SLACK]);
                let o = Cols { x: x.as_mut_ptr(), y: y.as_mut_ptr(), p: p.as_mut_ptr(), t: t.as_mut_ptr() };
                let mut clk = Clock::default();
                if let Some((mut pos, mut s)) = start(&w) {
                    while pos < w.len() {
                        let k = unsafe { decode_scalar::<false>(&w, &mut pos, &mut s, &mut clk, o, 300 + SLACK, 1280, 720) };
                        out.extend((0..k).map(|i| (x[i], y[i], p[i], t[i])));
                    }
                }
                assert_eq!(out, reference_vec(&w, 1280, 720), "seed {seed} mix {mix}");
                let sm = scan(&w, start(&w).unwrap().0, w.len(), 720);
                let mut c2 = Clock::default();
                sm.apply(&start(&w).unwrap().1, &mut c2, 1280, 720);
                assert_eq!(c2, clk);
            }
        }
    }

    #[test]
    fn pause_bound_is_sharp() {
        let mk = |h0: u16, h1: u16| vec![0x8000 | h0, 0x6000 | 5, 0x0000 | 10, 0x2000 | 7, 0x8000 | h1, 0x6000 | 9, 0x2000 | 8, 0x2000 | 9, 0x2000 | 10];
        for (h0, h1, wraps, bad, adv) in [(4000u16, 1952u16, 1u64, 0u64, 2048u32), (4000, 1953, 0, 1, 0), (100, 2148, 0, 0, 2048), (100, 3000, 0, 0, 2900), (100, 100, 0, 0, 0)] {
            let w = mk(h0, h1);
            let (_, c) = serial(&w, 1280, 720);
            assert_eq!((c.wraps, c.bad, c.max_adv), (wraps, bad, adv), "{h0} {h1}");
            let d = decode_parallel_cuts(&w, &[4, 5], 1280, 720);
            assert_eq!(d.clock, c);
            assert_eq!(c.hypothesis_holds(), bad == 0 && adv <= 2048);
        }
    }

    #[test]
    fn boundary_rejects_positions_inside_units() {
        let w = [0x8000u16, 0x4000, 0x4000, 0x5000, 0xE000, 0xF000, 0xF000, 0x7000, 0x2000];
        let got: Vec<usize> = (0..w.len()).filter(|&j| boundary(&w, j)).collect();
        assert_eq!(got, vec![8]);
        assert_eq!(snap(&w, 1, &[2, 5]), vec![1, 8, 9]);
    }
}
