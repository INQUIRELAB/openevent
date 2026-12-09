#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;
use std::vec::Vec;
use crate::evt3_exact::{Clock, Cols, State, INVALID_Y, SLACK, THETA};

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FineRow {
    pub packed: u64,
    pub t_state: i64,
}

const _: () = assert!(core::mem::size_of::<FineRow>() == 16);

impl FineRow {
    #[inline(always)]
    pub fn pack(word_off: u64, s: State, flag63: bool) -> Self {
        let p = (word_off & ((1u64 << 38) - 1))
            | (((s.y & 0xFFF) as u64) << 38)
            | (((s.vb & 0xFFF) as u64) << 50)
            | ((s.hvb as u64) << 62)
            | ((flag63 as u64) << 63);
        Self { packed: p, t_state: s.t as i64 }
    }

    #[inline(always)]
    pub fn word_off(self) -> u64 {
        self.packed & ((1u64 << 38) - 1)
    }

    #[inline(always)]
    pub fn y(self) -> u32 {
        ((self.packed >> 38) & 0xFFF) as u32
    }

    #[inline(always)]
    pub fn vb(self) -> u32 {
        ((self.packed >> 50) & 0xFFF) as u32
    }

    #[inline(always)]
    pub fn hvb(self) -> bool {
        (self.packed >> 62) & 1 != 0
    }

    #[inline(always)]
    pub fn started(self) -> bool {
        (self.packed >> 63) & 1 != 0
    }

    #[inline(always)]
    pub fn exact_ts(self) -> bool {
        (self.packed >> 63) & 1 != 0
    }

    #[inline(always)]
    pub fn state(self) -> State {
        State { y: self.y(), vb: self.vb(), hvb: self.hvb(), t: self.t_state as u64 }
    }
}

#[inline(always)]
pub unsafe fn load_word(bp: *const u8, idx: usize) -> u16 {
    let p = bp.add(idx << 1);
    u16::from_le_bytes([*p, *p.add(1)])
}

#[inline(always)]
pub fn word_at(raw: &[u8], idx: usize) -> u16 {
    let o = idx << 1;
    u16::from_le_bytes([raw[o], raw[o + 1]])
}

pub fn start_bytes(raw: &[u8]) -> Option<(usize, State, i64)> {
    let nw = raw.len() >> 1;
    let bp = raw.as_ptr();
    let mut i = 0usize;
    while i < nw {
        let v = unsafe { load_word(bp, i) };
        if v >> 12 == 8 {
            let c = (v & 0xFFF) as u64;
            let shift = (c.saturating_sub(1) << 12) as i64;
            return Some((i + 1, State { y: INVALID_Y, vb: 0, hvb: false, t: c << 12 }, shift));
        }
        i += 1;
    }
    None
}

#[inline(always)]
pub fn boundary_bytes(raw: &[u8], j: usize) -> bool {
    j >= 3 && {
        let a = word_at(raw, j - 1) >> 12;
        let b = word_at(raw, j - 2) >> 12;
        let c = word_at(raw, j - 3) >> 12;
        a != 4 && a != 0xE && b != 4 && b != 0xE && c != 0xE
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct HighSpan {
    pub first: Option<u32>,
    pub last: u32,
    pub wraps: u64,
    pub bad: u64,
    pub changes: u64,
    pub max_adv: u32,
}

#[cfg(target_arch = "x86_64")]
fn has_avx512() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| {
        std::env::var_os("EVT3_EXACT_SCALAR").is_none()
            && std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vbmi2")
            && std::is_x86_feature_detected!("avx512vl")
            && std::is_x86_feature_detected!("lzcnt")
            && std::is_x86_feature_detected!("bmi2")
    })
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,bmi1,bmi2,popcnt,lzcnt")]
unsafe fn scan_highs_avx(raw: &[u8], lo: usize, hi: usize) -> HighSpan {
    let bp = raw.as_ptr();
    let mut p = lo;
    let mut out = HighSpan::default();
    let eight = _mm512_set1_epi16(8);
    let four = _mm512_set1_epi16(4);
    let fourteen = _mm512_set1_epi16(14);
    while p < hi {
        if p + 32 <= hi {
            let v = _mm512_loadu_si512(bp.add(p << 1) as *const _);
            let ty = _mm512_srli_epi16::<12>(v);
            let k8 = _mm512_cmpeq_epi16_mask(ty, eight);
            let k4 = _mm512_cmpeq_epi16_mask(ty, four);
            let ke = _mm512_cmpeq_epi16_mask(ty, fourteen);
            let m = k8 | k4 | ke;
            if m == 0 {
                p += 32;
                continue;
            }
            let z = m.trailing_zeros() as usize;
            if z > 0 {
                p += z;
            }
        }
        let v = load_word(bp, p) as u32;
        match v >> 12 {
            4 => {
                if p + 3 > hi {
                    break;
                }
                p += 3;
            }
            0xE => {
                if p + 1 < hi && (load_word(bp, p + 1) >> 12) == 0xF {
                    if p + 4 > hi {
                        break;
                    }
                    p += 4;
                } else {
                    p += 1;
                }
            }
            8 => {
                let c = v & 0xFFF;
                match out.first {
                    None => {
                        out.first = Some(c);
                        out.last = c;
                    }
                    Some(_) => {
                        if c != out.last {
                            out.changes += 1;
                            let wrap = out.last >= THETA + c;
                            let adv = if wrap {
                                c + 4096 - out.last
                            } else if c >= out.last {
                                c - out.last
                            } else {
                                out.bad += 1;
                                0
                            };
                            out.wraps += wrap as u64;
                            out.max_adv = out.max_adv.max(adv);
                            out.last = c;
                        }
                    }
                }
                p += 1;
            }
            _ => {
                p += 1;
            }
        }
    }
    out
}

pub fn scan_highs_bytes(raw: &[u8], lo: usize, hi: usize) -> HighSpan {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512() {
            return unsafe { scan_highs_avx(raw, lo, hi) };
        }
    }
    let bp = raw.as_ptr();
    let mut p = lo;
    let mut out = HighSpan::default();
    while p < hi {
        let v = unsafe { load_word(bp, p) } as u32;
        match v >> 12 {
            4 => {
                if p + 3 > hi {
                    break;
                }
                p += 3;
            }
            0xE => {
                if p + 1 < hi && (unsafe { load_word(bp, p + 1) } >> 12) == 0xF {
                    if p + 4 > hi {
                        break;
                    }
                    p += 4;
                } else {
                    p += 1;
                }
            }
            8 => {
                let c = v & 0xFFF;
                match out.first {
                    None => {
                        out.first = Some(c);
                        out.last = c;
                    }
                    Some(_) => {
                        if c != out.last {
                            out.changes += 1;
                            let wrap = out.last >= THETA + c;
                            let adv = if wrap {
                                c + 4096 - out.last
                            } else if c >= out.last {
                                c - out.last
                            } else {
                                out.bad += 1;
                                0
                            };
                            out.wraps += wrap as u64;
                            out.max_adv = out.max_adv.max(adv);
                            out.last = c;
                        }
                    }
                }
                p += 1;
            }
            _ => {
                p += 1;
            }
        }
    }
    out
}

#[inline(always)]
fn step_state_exact(raw: &[u8], p: &mut usize, hi: usize, s: &mut State, clk: &mut Clock, width: u32, height: u32) -> bool {
    let bp = raw.as_ptr();
    let v = unsafe { load_word(bp, *p) } as u32;
    let c = v & 0xFFF;
    match v >> 12 {
        0 => {
            s.y = c;
            *p += 1;
        }
        1 => {
            s.y = INVALID_Y;
            *p += 1;
        }
        2 | 0xA => {
            *p += 1;
        }
        3 => {
            s.vb = c;
            s.hvb = true;
            *p += 1;
        }
        4 => {
            if *p + 3 > hi {
                *p = hi;
                return false;
            }
            if s.y < height {
                if !(s.hvb && (s.vb & 0xF7FF) + 32 <= width) {
                    s.hvb = false;
                }
                s.vb = s.vb.wrapping_add(32);
            }
            *p += 3;
        }
        6 => {
            s.t = (s.t & !0xFFF) | c as u64;
            *p += 1;
        }
        8 => {
            let prev = ((s.t >> 12) & 0xFFF) as u32;
            if c != prev {
                let wrap = prev >= THETA + c;
                let adv = if wrap {
                    c + 4096 - prev
                } else if c >= prev {
                    c - prev
                } else {
                    clk.bad += 1;
                    0
                };
                clk.changes += 1;
                clk.wraps += wrap as u64;
                clk.max_adv = clk.max_adv.max(adv);
                let lp = (s.t >> 24) + wrap as u64;
                s.t = (lp << 24) | ((c as u64) << 12);
            }
            *p += 1;
        }
        0xE => {
            if *p + 1 < hi && (unsafe { load_word(bp, *p + 1) } >> 12) == 0xF {
                if *p + 4 > hi {
                    *p = hi;
                    return false;
                }
                *p += 4;
            } else {
                *p += 1;
            }
        }
        _ => {
            *p += 1;
        }
    }
    true
}

pub fn lookback_state(raw: &[u8], p0: usize, s0: State, j: usize, loops: u64, hi_at_j: u32, width: u32, height: u32) -> State {
    let mut back = 2048usize;
    loop {
        let mut b = j.saturating_sub(back).max(p0);
        while b > p0 && !boundary_bytes(raw, b) {
            b -= 1;
        }
        if b == p0 {
            let mut st = s0;
            let mut pos = p0;
            let mut clk = Clock::default();
            while pos < j {
                if !step_state_exact(raw, &mut pos, j, &mut st, &mut clk, width, height) {
                    break;
                }
            }
            return st;
        }
        let mut st = State { y: INVALID_Y, vb: 0, hvb: false, t: (loops << 24) | ((hi_at_j as u64) << 12) };
        let mut saw_y = false;
        let mut saw_vb = false;
        let mut saw_low = false;
        let mut saw_h = false;
        let bp = raw.as_ptr();
        let mut pos = b;
        let mut clk = Clock::default();
        while pos < j {
            let ty = unsafe { load_word(bp, pos) } >> 12;
            match ty {
                0 | 1 => saw_y = true,
                3 => saw_vb = true,
                6 => saw_low = true,
                8 => {
                    if !saw_h {
                        let hc = (unsafe { load_word(bp, pos) } & 0xFFF) as u64;
                        st.t = (loops << 24) | (hc << 12);
                        saw_h = true;
                        saw_low = true;
                    }
                }
                _ => {}
            }
            if !step_state_exact(raw, &mut pos, j, &mut st, &mut clk, width, height) {
                break;
            }
        }
        if saw_y && saw_vb && saw_low {
            let final_lo = st.t & 0xFFF;
            st.t = (loops << 24) | ((hi_at_j as u64) << 12) | final_lo;
            return st;
        }
        back *= 4;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,bmi1,bmi2,popcnt,lzcnt")]
unsafe fn seek_t0_avx(raw: &[u8], pos: &mut usize, s: &mut State, t0: u64, width: u32, height: u32) {
    let nw = raw.len() >> 1;
    let bp = raw.as_ptr();
    let mut p = *pos;
    let mut clk = Clock::default();
    let zero = _mm512_setzero_si512();
    let one = _mm512_set1_epi16(1);
    let three = _mm512_set1_epi16(3);
    let four = _mm512_set1_epi16(4);
    let six = _mm512_set1_epi16(6);
    let eight = _mm512_set1_epi16(8);
    let fourteen = _mm512_set1_epi16(14);
    let k0fff = _mm512_set1_epi16(0x0FFF);
    let t0_hi = t0 & !0xFFF;
    let t0_lo_v = _mm512_set1_epi16((t0 & 0xFFF) as i16);

    while p < nw && s.t < t0 {
        if p + 32 <= nw {
            let v = _mm512_loadu_si512(bp.add(p << 1) as *const _);
            let ty = _mm512_srli_epi16::<12>(v);
            let thv = _mm512_set1_epi16((0x8000 | ((s.t >> 12) & 0xFFF)) as u16 as i16);
            let k8 = _mm512_cmpeq_epi16_mask(ty, eight);
            let kh = _mm512_cmpeq_epi16_mask(v, thv);
            let k1 = _mm512_cmpeq_epi16_mask(ty, one);
            let k4 = _mm512_cmpeq_epi16_mask(ty, four);
            let ke = _mm512_cmpeq_epi16_mask(ty, fourteen);
            let kl = _mm512_cmpeq_epi16_mask(ty, six);
            let k_hit = if (s.t & !0xFFF) == t0_hi {
                let c = _mm512_and_si512(v, k0fff);
                kl & _mm512_cmpge_epu16_mask(c, t0_lo_v)
            } else {
                0
            };
            let kc = (k8 & !kh) | k1 | k4 | ke | k_hit;
            let k = kc.trailing_zeros();
            if k > 0 {
                let lm: u32 = if k == 32 { !0 } else { (1u32 << k) - 1 };
                let ky = _mm512_cmpeq_epi16_mask(ty, zero) & lm;
                if ky != 0 {
                    s.y = (load_word(bp, p + 31 - ky.leading_zeros() as usize) & 0xFFF) as u32;
                }
                let k3 = _mm512_cmpeq_epi16_mask(ty, three) & lm;
                if k3 != 0 {
                    s.vb = (load_word(bp, p + 31 - k3.leading_zeros() as usize) & 0xFFF) as u32;
                    s.hvb = true;
                }
                let klm = kl & lm;
                if klm != 0 {
                    let lc = (load_word(bp, p + 31 - klm.leading_zeros() as usize) & 0xFFF) as u64;
                    s.t = (s.t & !0xFFF) | lc;
                }
                p += k as usize;
                if k == 32 {
                    continue;
                }
            }
        }
        if !step_state_exact(raw, &mut p, nw, s, &mut clk, width, height) {
            break;
        }
    }
    *pos = p;
}

pub fn seek_t0(raw: &[u8], pos: &mut usize, s: &mut State, t0: u64, width: u32, height: u32) {
    if s.t >= t0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512() {
            unsafe { seek_t0_avx(raw, pos, s, t0, width, height) };
            return;
        }
    }
    let nw = raw.len() >> 1;
    let mut clk = Clock::default();
    while *pos < nw && s.t < t0 {
        if !step_state_exact(raw, pos, nw, s, &mut clk, width, height) {
            break;
        }
    }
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
static TAG10: [u16; 32] = {
    let mut a = [0u16; 32];
    let mut i = 0;
    while i < 32 {
        a[i] = ((i + 1) as u16) << 10;
        i += 1;
    }
    a
};

#[cfg(target_arch = "x86_64")]
static XLANE1: [u16; 32] = [
    0, 0, 0, 0, 0, 0, 0, 0,
    7, 7, 7, 7, 7, 7, 7, 7,
    15, 15, 15, 15, 15, 15, 15, 15,
    23, 23, 23, 23, 23, 23, 23, 23,
];

#[cfg(target_arch = "x86_64")]
static XLANE2: [u16; 32] = [
    0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0,
    15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15,
];

#[inline(always)]
unsafe fn group_scalar(o: Cols, n: usize, m: u32, vb: u32, y: u32, t_out: i64) -> usize {
    let base = (vb & 0xF7FF) as u16;
    let pol = ((vb >> 11) & 1) as u8;
    let y16 = y as u16;
    let mut mm = m;
    let mut k = n;
    while mm != 0 {
        *o.x.add(k) = base.wrapping_add(mm.trailing_zeros() as u16);
        *o.y.add(k) = y16;
        *o.p.add(k) = pol;
        *o.t.add(k) = t_out;
        mm &= mm - 1;
        k += 1;
    }
    k
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi2,bmi1,bmi2,popcnt,lzcnt")]
unsafe fn group_avx(o: Cols, n: usize, m: u32, vb: u32, y: u32, t_out: i64) -> usize {
    let cnt = m.count_ones() as usize;
    if cnt <= 4 {
        return group_scalar(o, n, m, vb, y, t_out);
    }
    let base = _mm512_set1_epi16((vb & 0xF7FF) as u16 as i16);
    let xs = _mm512_maskz_compress_epi16(m, _mm512_add_epi16(base, _mm512_loadu_si512(IOTA0.as_ptr() as *const _)));
    let yv = _mm512_set1_epi16(y as u16 as i16);
    let pv = _mm256_set1_epi8(((vb >> 11) & 1) as i8);
    let tv = _mm512_set1_epi64(t_out);
    let tp = o.t.add(n) as *mut __m512i;
    _mm512_storeu_si512(o.x.add(n) as *mut _, xs);
    _mm512_storeu_si512(o.y.add(n) as *mut _, yv);
    _mm256_storeu_si256(o.p.add(n) as *mut _, pv);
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

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi2,bmi1,bmi2,popcnt,lzcnt")]
unsafe fn singles_const_fast(o: Cols, n: usize, m: u32, c: __m512i, y_at: __m512i, tv: __m512i, v_07ff: __m512i) -> usize {
    let cnt = m.count_ones() as usize;
    let xs = _mm512_maskz_compress_epi16(m, c);
    let ys = _mm512_maskz_compress_epi16(m, y_at);
    _mm512_storeu_si512(o.x.add(n) as *mut _, _mm512_and_si512(xs, v_07ff));
    _mm512_storeu_si512(o.y.add(n) as *mut _, ys);
    _mm256_storeu_si256(o.p.add(n) as *mut _, _mm512_cvtepi16_epi8(_mm512_srli_epi16::<11>(xs)));
    let tp = o.t.add(n) as *mut __m512i;
    _mm512_storeu_si512(tp as *mut _, tv);
    _mm512_storeu_si512(tp.add(1) as *mut _, tv);
    if cnt > 16 {
        _mm512_storeu_si512(tp.add(2) as *mut _, tv);
        if cnt > 24 {
            _mm512_storeu_si512(tp.add(3) as *mut _, tv);
        }
    }
    n + cnt
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi2,bmi1,bmi2,popcnt,lzcnt")]
unsafe fn singles_var_fast(o: Cols, n: usize, m: u32, c: __m512i, y_at: __m512i, l_at: __m512i, th: __m512i, v_07ff: __m512i) -> usize {
    let cnt = m.count_ones() as usize;
    let xs = _mm512_maskz_compress_epi16(m, c);
    let ys = _mm512_maskz_compress_epi16(m, y_at);
    let ls = _mm512_maskz_compress_epi16(m, l_at);
    _mm512_storeu_si512(o.x.add(n) as *mut _, _mm512_and_si512(xs, v_07ff));
    _mm512_storeu_si512(o.y.add(n) as *mut _, ys);
    _mm256_storeu_si256(o.p.add(n) as *mut _, _mm512_cvtepi16_epi8(_mm512_srli_epi16::<11>(xs)));
    let tp = o.t.add(n) as *mut __m512i;
    _mm512_storeu_si512(tp as *mut _, _mm512_add_epi64(th, _mm512_cvtepu16_epi64(_mm512_castsi512_si128(ls))));
    _mm512_storeu_si512(tp.add(1) as *mut _, _mm512_add_epi64(th, _mm512_cvtepu16_epi64(_mm512_extracti32x4_epi32::<1>(ls))));
    if cnt > 16 {
        _mm512_storeu_si512(tp.add(2) as *mut _, _mm512_add_epi64(th, _mm512_cvtepu16_epi64(_mm512_extracti32x4_epi32::<2>(ls))));
        if cnt > 24 {
            _mm512_storeu_si512(tp.add(3) as *mut _, _mm512_add_epi64(th, _mm512_cvtepu16_epi64(_mm512_extracti32x4_epi32::<3>(ls))));
        }
    }
    n + cnt
}

#[inline(always)]
unsafe fn unit_emit<const WIDE: bool>(
    bp: *const u8,
    nw: usize,
    p: &mut usize,
    y: &mut u32,
    vb: &mut u32,
    hvb: &mut bool,
    t: &mut u64,
    shift: i64,
    o: Cols,
    n: &mut usize,
    width: u32,
    height: u32,
) -> bool {
    let v = load_word(bp, *p) as u32;
    let c = v & 0xFFF;
    match v >> 12 {
        0 => *y = c,
        1 => *y = INVALID_Y,
        2 => {
            let t_out = (*t as i64).wrapping_sub(shift);
            *o.x.add(*n) = (c & 0x7FF) as u16;
            *o.y.add(*n) = *y as u16;
            *o.p.add(*n) = (c >> 11) as u8;
            *o.t.add(*n) = t_out;
            *n += (*y < height) as usize;
        }
        3 => {
            *vb = c;
            *hvb = true;
        }
        4 => {
            if *p + 3 > nw {
                *p = nw;
                return false;
            }
            if *y < height {
                if *hvb && (*vb & 0xF7FF) + 32 <= width {
                    let m = c
                        | ((load_word(bp, *p + 1) & 0xFFF) as u32) << 12
                        | ((load_word(bp, *p + 2) & 0xFF) as u32) << 24;
                    let t_out = (*t as i64).wrapping_sub(shift);
                    #[cfg(target_arch = "x86_64")]
                    {
                        *n = if WIDE {
                            group_avx(o, *n, m, *vb, *y, t_out)
                        } else {
                            group_scalar(o, *n, m, *vb, *y, t_out)
                        };
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    {
                        *n = group_scalar(o, *n, m, *vb, *y, t_out);
                    }
                } else {
                    *hvb = false;
                }
                *vb = vb.wrapping_add(32);
            }
            *p += 3;
            return true;
        }
        6 => *t = (*t & !0xFFF) | c as u64,
        8 => {
            let prev = ((*t >> 12) & 0xFFF) as u32;
            if c != prev {
                let wrap = prev >= THETA + c;
                let lp = (*t >> 24) + wrap as u64;
                *t = (lp << 24) | ((c as u64) << 12);
            }
        }
        0xE => {
            if *p + 1 < nw && (load_word(bp, *p + 1) >> 12) == 0xF {
                if *p + 4 > nw {
                    *p = nw;
                    return false;
                }
                *p += 4;
                return true;
            }
        }
        _ => {}
    }
    *p += 1;
    true
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn prefix_max_u16(mut v: __m512i, xlane1: __m512i, xlane2: __m512i) -> __m512i {
    v = _mm512_max_epu16(v, _mm512_bslli_epi128::<2>(v));
    v = _mm512_max_epu16(v, _mm512_bslli_epi128::<4>(v));
    v = _mm512_max_epu16(v, _mm512_bslli_epi128::<8>(v));
    v = _mm512_max_epu16(v, _mm512_maskz_permutexvar_epi16(0xFFFF_FF00u32, xlane1, v));
    v = _mm512_max_epu16(v, _mm512_maskz_permutexvar_epi16(0xFFFF_0000u32, xlane2, v));
    v
}

#[cfg(target_arch = "x86_64")]
#[cold]
#[inline(never)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi2,bmi1,bmi2,popcnt,lzcnt")]
unsafe fn decode_window_avx_slow_step(
    bp: *const u8,
    nw: usize,
    p: &mut usize,
    s: &mut State,
    t1: u64,
    shift: i64,
    o: Cols,
    n: &mut usize,
    cap: usize,
    width: u32,
    height: u32,
) -> (bool, bool) {
    let State { mut y, mut vb, mut hvb, mut t } = *s;
    let fast_y = height <= 1023;
    let t1_hi = t1 & !0xFFF;
    let t1_lo_v = _mm512_set1_epi16((t1 & 0xFFF) as i16);
    let iotab = _mm512_loadu_si512(IOTAB.as_ptr() as *const _);
    let tag10 = _mm512_loadu_si512(TAG10.as_ptr() as *const _);
    let xlane1 = _mm512_loadu_si512(XLANE1.as_ptr() as *const _);
    let xlane2 = _mm512_loadu_si512(XLANE2.as_ptr() as *const _);
    let v_d000 = _mm512_set1_epi16(0xD000u16 as i16);
    let v_f000 = _mm512_set1_epi16(0xF000u16 as i16);
    let v_1000 = _mm512_set1_epi16(0x1000i16);
    let v_2000 = _mm512_set1_epi16(0x2000i16);
    let v_3000 = _mm512_set1_epi16(0x3000i16);
    let v_4000 = _mm512_set1_epi16(0x4000i16);
    let v_5000 = _mm512_set1_epi16(0x5000i16);
    let v_6000 = _mm512_set1_epi16(0x6000i16);
    let v_8000 = _mm512_set1_epi16(0x8000u16 as i16);
    let v_e000 = _mm512_set1_epi16(0xE000u16 as i16);
    let k0fff = _mm512_set1_epi16(0x0FFF);
    let k07ff = _mm512_set1_epi16(0x07FF);
    let k03ff = _mm512_set1_epi16(0x03FF);
    let hv = _mm512_set1_epi16(height.min(0xFFFF) as u16 as i16);
    let mut yarr = [0u16; 32];
    let mut larr = [0u16; 32];

    if *p + 32 <= nw {
        let v = _mm512_loadu_si512(bp.add(*p << 1) as *const _);
        let thv = _mm512_set1_epi16((0x8000 | ((t >> 12) & 0xFFF)) as u16 as i16);
        let kh = _mm512_cmpeq_epi16_mask(v, thv);
        let k_non = _mm512_test_epi16_mask(v, v_d000) & !kh;
        let ty = _mm512_and_si512(v, v_f000);
        let kl = _mm512_cmpeq_epi16_mask(ty, v_6000);
        let c = _mm512_and_si512(v, k0fff);
        let k_t1 = if (t & !0xFFF) == t1_hi {
            kl & _mm512_cmpge_epu16_mask(c, t1_lo_v)
        } else {
            0
        };
        let k1 = _mm512_cmpeq_epi16_mask(ty, v_1000);
        let k3 = _mm512_cmpeq_epi16_mask(ty, v_3000);
        let k4 = _mm512_cmpeq_epi16_mask(ty, v_4000);
        let k5 = _mm512_cmpeq_epi16_mask(ty, v_5000);
        let k8 = _mm512_cmpeq_epi16_mask(ty, v_8000);
        let ke = _mm512_cmpeq_epi16_mask(ty, v_e000);
        let heads = k4 & (k4 >> 1) & (k5 >> 2);
        let covered = heads | (heads << 1) | (heads << 2);
        let k = ((k8 & !kh) | ke | (k4 & !covered) | k_t1).trailing_zeros();
        if k > 0 {
            let lm: u32 = if k == 32 { !0 } else { (1u32 << k) - 1 };
            let kx = _mm512_test_epi16_mask(v, v_2000) & !(k_non | kh) & lm;
            let ky_m = !(k_non | kh) & !kx & lm;
            let k1_m = k1 & lm;
            let y_at = if (ky_m | k1_m) == 0 {
                _mm512_set1_epi16(y as u16 as i16)
            } else if fast_y && k1_m == 0 {
                let clamped = _mm512_min_epu16(c, k03ff);
                let tagged = _mm512_or_si512(clamped, tag10);
                let init_y = _mm512_set1_epi16(y.min(1023) as i16);
                let ym = prefix_max_u16(_mm512_mask_mov_epi16(init_y, ky_m, tagged), xlane1, xlane2);
                _mm512_and_si512(ym, k03ff)
            } else {
                let cy = _mm512_mask_mov_epi16(c, k1_m, k0fff);
                let iy = prefix_max_u16(_mm512_maskz_mov_epi16(ky_m | k1_m, iotab), xlane1, xlane2);
                _mm512_permutex2var_epi16(_mm512_set1_epi16(y as u16 as i16), iy, cy)
            };
            let kl_m = kl & lm;
            let l_at = if kl_m == 0 {
                _mm512_set1_epi16((t & 0xFFF) as u16 as i16)
            } else {
                let il = prefix_max_u16(_mm512_maskz_mov_epi16(kl_m, iotab), xlane1, xlane2);
                _mm512_permutex2var_epi16(_mm512_set1_epi16((t & 0xFFF) as u16 as i16), il, c)
            };
            let kev = kx & _mm512_cmplt_epu16_mask(y_at, hv);
            let khd = heads & lm;
            let kv = k3 & lm;
            let th_base = ((t & !0xFFF) as i64).wrapping_sub(shift);
            let th = _mm512_set1_epi64(th_base);
            if khd == 0 {
                if kev != 0 {
                    *n = singles_var_fast(o, *n, kev, c, y_at, l_at, th, k07ff);
                }
                if kv != 0 {
                    let j = 31 - kv.leading_zeros() as usize;
                    vb = (load_word(bp, *p + j) & 0xFFF) as u32;
                    hvb = true;
                }
            } else {
                _mm512_storeu_si512(yarr.as_mut_ptr() as *mut _, y_at);
                _mm512_storeu_si512(larr.as_mut_ptr() as *mut _, l_at);
                let mut rem = khd;
                let mut done = 0u32;
                while rem != 0 {
                    let h = rem.trailing_zeros();
                    rem &= rem - 1;
                    let below = (1u32 << h) - 1;
                    let sm = kev & below & !done;
                    if sm != 0 {
                        *n = singles_var_fast(o, *n, sm, c, y_at, l_at, th, k07ff);
                    }
                    let vv = kv & below & !done;
                    let j = (31u32.wrapping_sub(vv.leading_zeros())) & 31;
                    let cand = (load_word(bp, *p + j as usize) & 0xFFF) as u32;
                    vb = core::hint::select_unpredictable(vv != 0, cand, vb);
                    hvb |= vv != 0;
                    done = below | (7 << h);
                    let yh = *yarr.get_unchecked(h as usize) as u32;
                    if yh < height {
                        if hvb && (vb & 0xF7FF) + 32 <= width {
                            let q = *p + h as usize;
                            let mm = (load_word(bp, q) & 0xFFF) as u32
                                | ((load_word(bp, q + 1) & 0xFFF) as u32) << 12
                                | ((load_word(bp, q + 2) & 0xFF) as u32) << 24;
                            let t_out = th_base + *larr.get_unchecked(h as usize) as i64;
                            *n = group_avx(o, *n, mm, vb, yh, t_out);
                        } else {
                            hvb = false;
                        }
                        vb = vb.wrapping_add(32);
                    }
                }
                let sm = kev & !done;
                if sm != 0 {
                    *n = singles_var_fast(o, *n, sm, c, y_at, l_at, th, k07ff);
                }
                let vv = kv & !done;
                let j = (31u32.wrapping_sub(vv.leading_zeros())) & 31;
                let cand = (load_word(bp, *p + j as usize) & 0xFFF) as u32;
                vb = core::hint::select_unpredictable(vv != 0, cand, vb);
                hvb |= vv != 0;
            }
            let ky_any = ky_m | k1_m;
            if ky_any != 0 {
                let jy = 31 - ky_any.leading_zeros() as usize;
                let wv = load_word(bp, *p + jy) as u32;
                y = if (wv >> 12) == 0 { wv & 0xFFF } else { INVALID_Y };
            }
            if kl_m != 0 {
                let last_lo = (load_word(bp, *p + 31 - kl_m.leading_zeros() as usize) & 0xFFF) as u64;
                t = (t & !0xFFF) | last_lo;
            }
            *p += k as usize;
            if k == 32 || *n + SLACK > cap || (k >= 29 && ((k4 >> k) & 1 != 0) && ((k_t1 >> k) & 1 == 0)) {
                *s = State { y, vb, hvb, t };
                return (true, false);
            }
            if t >= t1 {
                *s = State { y, vb, hvb, t };
                return (false, true);
            }
        }
    }
    if !unit_emit::<true>(bp, nw, p, &mut y, &mut vb, &mut hvb, &mut t, shift, o, n, width, height) {
        *s = State { y, vb, hvb, t };
        return (false, false);
    }
    let hit = t >= t1;
    *s = State { y, vb, hvb, t };
    (!hit, hit)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi2,bmi1,bmi2,popcnt,lzcnt")]
unsafe fn decode_window_avx(
    raw: &[u8],
    pos: &mut usize,
    s: &mut State,
    t1: u64,
    shift: i64,
    o: Cols,
    cap: usize,
    width: u32,
    height: u32,
) -> (usize, bool) {
    let nw = raw.len() >> 1;
    let bp = raw.as_ptr();
    let mut st = *s;
    let (mut p, mut n) = (*pos, 0usize);
    let mut hit_end = false;

    if height > 1023 || width > 2048 {
        while p < nw && n + SLACK <= cap {
            if st.t >= t1 {
                hit_end = true;
                break;
            }
            let (cont, hit) = decode_window_avx_slow_step(bp, nw, &mut p, &mut st, t1, shift, o, &mut n, cap, width, height);
            if hit {
                hit_end = true;
                break;
            }
            if !cont {
                break;
            }
        }
        *s = st;
        *pos = p;
        return (n, hit_end);
    }

    let State { mut y, mut vb, mut hvb, mut t } = st;
    let iotab = _mm512_loadu_si512(IOTAB.as_ptr() as *const _);
    let tag10 = _mm512_loadu_si512(TAG10.as_ptr() as *const _);
    let xlane1 = _mm512_loadu_si512(XLANE1.as_ptr() as *const _);
    let xlane2 = _mm512_loadu_si512(XLANE2.as_ptr() as *const _);
    let v_d000 = _mm512_set1_epi16(0xD000u16 as i16);
    let v_f000 = _mm512_set1_epi16(0xF000u16 as i16);
    let v_1000 = _mm512_set1_epi16(0x1000i16);
    let v_2000 = _mm512_set1_epi16(0x2000i16);
    let v_3000 = _mm512_set1_epi16(0x3000i16);
    let v_4000 = _mm512_set1_epi16(0x4000i16);
    let v_5000 = _mm512_set1_epi16(0x5000i16);
    let v_6000 = _mm512_set1_epi16(0x6000i16);
    let v_8000 = _mm512_set1_epi16(0x8000u16 as i16);
    let k0fff = _mm512_set1_epi16(0x0FFF);
    let k07ff = _mm512_set1_epi16(0x07FF);
    let k03ff = _mm512_set1_epi16(0x03FF);
    let hv = _mm512_set1_epi16(height as u16 as i16);
    let t1_hi = t1 & !0xFFF;
    let t1_lo_v = _mm512_set1_epi16((t1 & 0xFFF) as i16);

    while p < nw && n + SLACK <= cap {
        if t >= t1 {
            hit_end = true;
            break;
        }
        if p + 32 <= nw {
            let v = _mm512_loadu_si512(bp.add(p << 1) as *const _);
            let thv = _mm512_set1_epi16((0x8000 | ((t >> 12) & 0xFFF)) as u16 as i16);
            let kh = _mm512_cmpeq_epi16_mask(v, thv);
            let k_non = _mm512_test_epi16_mask(v, v_d000) & !kh;
            let ty = _mm512_and_si512(v, v_f000);
            let kl = _mm512_cmpeq_epi16_mask(ty, v_6000);
            let c = _mm512_and_si512(v, k0fff);
            let k_t1 = if (t & !0xFFF) == t1_hi {
                kl & _mm512_cmpge_epu16_mask(c, t1_lo_v)
            } else {
                0
            };
            let k_hi = _mm512_test_epi16_mask(v, v_8000) & !kh;
            let k1 = _mm512_cmpeq_epi16_mask(ty, v_1000);
            let k4 = _mm512_cmpeq_epi16_mask(ty, v_4000);
            let k5 = _mm512_cmpeq_epi16_mask(ty, v_5000);
            let heads = k4 & (k4 >> 1) & (k5 >> 2);
            let cov = heads | (heads << 1) | (heads << 2);
            let k_bad = k_hi | k1 | (k4 & !cov) | k_t1;
            if k_bad == 0 {
                let kx = _mm512_test_epi16_mask(v, v_2000) & !(k_non | kh);
                let ky = !(k_non | kh | kx);
                let clamped = _mm512_min_epu16(c, k03ff);
                let tagged = _mm512_or_si512(clamped, tag10);
                let init_y = _mm512_set1_epi16(y.min(1023) as i16);
                let ym = prefix_max_u16(_mm512_mask_mov_epi16(init_y, ky, tagged), xlane1, xlane2);
                let y_at = _mm512_and_si512(ym, k03ff);
                let y_ok = _mm512_cmplt_epu16_mask(y_at, hv);
                let kv = _mm512_cmpeq_epi16_mask(ty, v_3000);
                let mut c_out = c;
                let mut kev = kx & y_ok;
                let mut fell_back = false;
                if heads != 0 {
                    let orig_vb = vb;
                    let orig_hvb = hvb;
                    let mut rem = heads;
                    let mut done = 0u32;
                    while rem != 0 {
                        let h = rem.trailing_zeros();
                        rem &= rem - 1;
                        let below = (1u32 << h) - 1;
                        let vv = kv & below & !done;
                        let j = 31u32.wrapping_sub(vv.leading_zeros()) & 31;
                        let cand = (load_word(bp, p + j as usize) & 0xFFF) as u32;
                        vb = core::hint::select_unpredictable(vv != 0, cand, vb);
                        hvb |= vv != 0;
                        done = below | (7 << h);
                        if ((y_ok >> h) & 1) != 0 {
                            if hvb && (vb & 0xF7FF) + 32 <= width {
                                let q = p + h as usize;
                                let mm = (load_word(bp, q) & 0xFFF) as u32
                                    | ((load_word(bp, q + 1) & 0xFFF) as u32) << 12
                                    | ((load_word(bp, q + 2) & 0xFF) as u32) << 24;
                                let m1 = mm & mm.wrapping_sub(1);
                                let m2 = m1 & m1.wrapping_sub(1);
                                let m3 = m2 & m2.wrapping_sub(1);
                                if m3 == 0 {
                                    let b0 = mm.trailing_zeros();
                                    let b1 = m1.trailing_zeros();
                                    let b2 = m2.trailing_zeros();
                                    let pk = (vb.wrapping_add(b0) as u64)
                                        | ((vb.wrapping_add(b1) as u64) << 16)
                                        | ((vb.wrapping_add(b2) as u64) << 32);
                                    let em = ((mm != 0) as u32)
                                        | (((m1 != 0) as u32) << 1)
                                        | (((m2 != 0) as u32) << 2);
                                    let pv = _mm512_set1_epi64(pk.rotate_left((h & 3) * 16) as i64);
                                    c_out = _mm512_mask_mov_epi16(c_out, em << h, pv);
                                    kev |= em << h;
                                } else {
                                    vb = orig_vb;
                                    hvb = orig_hvb;
                                    fell_back = true;
                                    break;
                                }
                            } else {
                                hvb = false;
                            }
                            vb = vb.wrapping_add(32);
                        }
                    }
                    if !fell_back {
                        let vv = kv & !done;
                        let j = 31u32.wrapping_sub(vv.leading_zeros()) & 31;
                        let cand = (load_word(bp, p + j as usize) & 0xFFF) as u32;
                        vb = core::hint::select_unpredictable(vv != 0, cand, vb);
                        hvb |= vv != 0;
                    }
                } else if kv != 0 {
                    let j = 31 - kv.leading_zeros() as usize;
                    vb = (load_word(bp, p + j) & 0xFFF) as u32;
                    hvb = true;
                }
                if !fell_back {
                    if kev != 0 {
                        if kl != 0 {
                            let il = prefix_max_u16(_mm512_maskz_mov_epi16(kl, iotab), xlane1, xlane2);
                            let l_at = _mm512_permutex2var_epi16(_mm512_set1_epi16((t & 0xFFF) as u16 as i16), il, c);
                            let th = _mm512_set1_epi64(((t & !0xFFF) as i64).wrapping_sub(shift));
                            n = singles_var_fast(o, n, kev, c_out, y_at, l_at, th, k07ff);
                        } else {
                            let tv = _mm512_set1_epi64((t as i64).wrapping_sub(shift));
                            n = singles_const_fast(o, n, kev, c_out, y_at, tv, k07ff);
                        }
                    }
                    if ky != 0 {
                        y = (load_word(bp, p + 31 - ky.leading_zeros() as usize) & 0xFFF) as u32;
                    }
                    if kl != 0 {
                        t = (t & !0xFFF) | (load_word(bp, p + 31 - kl.leading_zeros() as usize) & 0xFFF) as u64;
                    }
                    p += 32;
                    continue;
                }
            }
        }
        let mut st_cur = State { y, vb, hvb, t };
        let (cont, hit) = decode_window_avx_slow_step(bp, nw, &mut p, &mut st_cur, t1, shift, o, &mut n, cap, width, height);
        y = st_cur.y;
        vb = st_cur.vb;
        hvb = st_cur.hvb;
        t = st_cur.t;
        if hit {
            hit_end = true;
            break;
        }
        if !cont {
            break;
        }
    }
    *s = State { y, vb, hvb, t };
    *pos = p;
    (n, hit_end)
}

pub unsafe fn decode_window_chunk(
    raw: &[u8],
    pos: &mut usize,
    s: &mut State,
    t1: u64,
    shift: i64,
    o: Cols,
    cap: usize,
    width: u32,
    height: u32,
) -> (usize, bool) {
    assert!(cap > SLACK + 192);
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512() {
            return decode_window_avx(raw, pos, s, t1, shift, o, cap, width, height);
        }
    }
    let nw = raw.len() >> 1;
    let bp = raw.as_ptr();
    let State { mut y, mut vb, mut hvb, mut t } = *s;
    let (mut p, mut n) = (*pos, 0usize);
    let mut hit_end = false;
    while p < nw && n + SLACK <= cap {
        if t >= t1 {
            hit_end = true;
            break;
        }
        if !unit_emit::<false>(bp, nw, &mut p, &mut y, &mut vb, &mut hvb, &mut t, shift, o, &mut n, width, height) {
            break;
        }
        if t >= t1 {
            hit_end = true;
            break;
        }
    }
    *s = State { y, vb, hvb, t };
    *pos = p;
    (n, hit_end)
}

pub unsafe fn decode_window_exact(
    raw: &[u8],
    pos: &mut usize,
    s: &mut State,
    t1: u64,
    shift: i64,
    o: Cols,
    exact_cap: usize,
    width: u32,
    height: u32,
) -> (usize, bool) {
    let nw = raw.len() >> 1;
    let bp = raw.as_ptr();
    let mut n = 0usize;
    let mut hit_end = false;
    if exact_cap > SLACK + 256 {
        let avx_cap = exact_cap - 64;
        let (got, end_now) = decode_window_chunk(raw, pos, s, t1, shift, o, avx_cap, width, height);
        n += got;
        if end_now || *pos >= nw || n >= exact_cap {
            return (n, end_now);
        }
    }
    let State { mut y, mut vb, mut hvb, mut t } = *s;
    let mut p = *pos;
    while p < nw && n < exact_cap {
        if t >= t1 {
            hit_end = true;
            break;
        }
        let v = load_word(bp, p) as u32;
        let c = v & 0xFFF;
        match v >> 12 {
            0 => {
                y = c;
                p += 1;
            }
            1 => {
                y = INVALID_Y;
                p += 1;
            }
            2 => {
                if y < height {
                    *o.x.add(n) = (c & 0x7FF) as u16;
                    *o.y.add(n) = y as u16;
                    *o.p.add(n) = (c >> 11) as u8;
                    *o.t.add(n) = (t as i64).wrapping_sub(shift);
                    n += 1;
                }
                p += 1;
            }
            3 => {
                vb = c;
                hvb = true;
                p += 1;
            }
            4 => {
                if p + 3 > nw {
                    p = nw;
                    break;
                }
                if y < height {
                    if hvb && (vb & 0xF7FF) + 32 <= width {
                        let m = c
                            | ((load_word(bp, p + 1) & 0xFFF) as u32) << 12
                            | ((load_word(bp, p + 2) & 0xFF) as u32) << 24;
                        let cnt = m.count_ones() as usize;
                        if n + cnt > exact_cap {
                            break;
                        }
                        let t_out = (t as i64).wrapping_sub(shift);
                        n = group_scalar(o, n, m, vb, y, t_out);
                    } else {
                        hvb = false;
                    }
                    vb = vb.wrapping_add(32);
                }
                p += 3;
            }
            6 => {
                t = (t & !0xFFF) | c as u64;
                p += 1;
            }
            8 => {
                let prev = ((t >> 12) & 0xFFF) as u32;
                if c != prev {
                    let wrap = prev >= THETA + c;
                    let lp = (t >> 24) + wrap as u64;
                    t = (lp << 24) | ((c as u64) << 12);
                }
                p += 1;
            }
            0xE => {
                if p + 1 < nw && (load_word(bp, p + 1) >> 12) == 0xF {
                    if p + 4 > nw {
                        p = nw;
                        break;
                    }
                    p += 4;
                } else {
                    p += 1;
                }
            }
            _ => {
                p += 1;
            }
        }
        if t >= t1 {
            hit_end = true;
            break;
        }
    }
    *s = State { y, vb, hvb, t };
    *pos = p;
    (n, hit_end)
}

#[derive(Clone, Debug)]
pub struct ChunkBuildOut {
    pub rows: Vec<FineRow>,
    pub events: u64,
    pub t_min: i64,
    pub t_max: i64,
    pub mono: bool,
    pub first_ev_t: Option<i64>,
    pub last_ev_t: Option<i64>,
    pub exit: State,
    pub clock: Clock,
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,bmi1,bmi2,popcnt,lzcnt")]
unsafe fn build_rows_chunk_avx(
    raw: &[u8],
    lo: usize,
    hi: usize,
    s_in: State,
    step_words: usize,
    ms_step_us: u64,
    shift: i64,
    width: u32,
    height: u32,
) -> ChunkBuildOut {
    let bp = raw.as_ptr();
    let mut s = s_in;
    let mut p = lo;
    let mut clk = Clock::default();
    let mut rows = Vec::with_capacity((hi.saturating_sub(lo)) / step_words.max(1) + 256);
    let mut next_cut = lo + step_words;
    let mut cur_ms = if ms_step_us > 0 {
        (s.t as i64).wrapping_sub(shift).div_euclid(ms_step_us as i64)
    } else {
        i64::MIN
    };
    let mut events = 0u64;
    let mut t_min = i64::MAX;
    let mut t_max = i64::MIN;
    let mut mono = true;
    let mut prev_t = i64::MIN;
    let mut first_ev_t: Option<i64> = None;
    let mut last_ev_t: Option<i64> = None;

    let zero = _mm512_setzero_si512();
    let one = _mm512_set1_epi16(1);
    let two = _mm512_set1_epi16(2);
    let three = _mm512_set1_epi16(3);
    let four = _mm512_set1_epi16(4);
    let six = _mm512_set1_epi16(6);
    let eight = _mm512_set1_epi16(8);
    let fourteen = _mm512_set1_epi16(14);

    while p < hi {
        if p >= next_cut && boundary_bytes(raw, p) {
            rows.push(FineRow::pack(p as u64, s, ms_step_us == 0));
            next_cut = p + step_words;
        }
        let lim = hi.min(next_cut);
        if p + 32 <= lim {
            let v = _mm512_loadu_si512(bp.add(p << 1) as *const _);
            let ty = _mm512_srli_epi16::<12>(v);
            let kc = _mm512_cmpeq_epi16_mask(ty, one)
                | _mm512_cmpeq_epi16_mask(ty, three)
                | _mm512_cmpeq_epi16_mask(ty, four)
                | _mm512_cmpeq_epi16_mask(ty, six)
                | _mm512_cmpeq_epi16_mask(ty, eight)
                | _mm512_cmpeq_epi16_mask(ty, fourteen);
            let k = kc.trailing_zeros();
            if k > 0 {
                let lm: u32 = if k == 32 { !0 } else { (1u32 << k) - 1 };
                let ky = _mm512_cmpeq_epi16_mask(ty, zero) & lm;
                let kx = _mm512_cmpeq_epi16_mask(ty, two) & lm;
                if kx != 0 {
                    if ky == 0 {
                        if s.y < height {
                            let cnt = kx.count_ones() as u64;
                            let tv = s.t as i64;
                            events += cnt;
                            if first_ev_t.is_none() {
                                first_ev_t = Some(tv);
                            }
                            last_ev_t = Some(tv);
                            mono &= tv >= prev_t;
                            prev_t = tv;
                            t_min = t_min.min(tv);
                            t_max = t_max.max(tv);
                        }
                    } else {
                        let mut cur_y = s.y;
                        for j in 0..k as usize {
                            let wv = load_word(bp, p + j) as u32;
                            match wv >> 12 {
                                0 => cur_y = wv & 0xFFF,
                                2 => {
                                    if cur_y < height {
                                        let tv = s.t as i64;
                                        events += 1;
                                        if first_ev_t.is_none() {
                                            first_ev_t = Some(tv);
                                        }
                                        last_ev_t = Some(tv);
                                        mono &= tv >= prev_t;
                                        prev_t = tv;
                                        t_min = t_min.min(tv);
                                        t_max = t_max.max(tv);
                                    }
                                }
                                _ => {}
                            }
                        }
                        s.y = cur_y;
                    }
                } else if ky != 0 {
                    s.y = (load_word(bp, p + 31 - ky.leading_zeros() as usize) & 0xFFF) as u32;
                }
                p += k as usize;
                if k == 32 {
                    continue;
                }
                if p >= next_cut && boundary_bytes(raw, p) {
                    rows.push(FineRow::pack(p as u64, s, ms_step_us == 0));
                    next_cut = p + step_words;
                }
                if p >= hi {
                    break;
                }
            }
        }
        let v = load_word(bp, p) as u32;
        let c = v & 0xFFF;
        match v >> 12 {
            0 => { s.y = c; p += 1; }
            1 => { s.y = INVALID_Y; p += 1; }
            2 => {
                if s.y < height {
                    let tv = s.t as i64;
                    events += 1;
                    if first_ev_t.is_none() { first_ev_t = Some(tv); }
                    last_ev_t = Some(tv);
                    mono &= tv >= prev_t;
                    prev_t = tv;
                    t_min = t_min.min(tv);
                    t_max = t_max.max(tv);
                }
                p += 1;
            }
            3 => { s.vb = c; s.hvb = true; p += 1; }
            4 => {
                if p + 3 > hi { break; }
                if s.y < height {
                    if s.hvb && (s.vb & 0xF7FF) + 32 <= width {
                        let m = c
                            | ((load_word(bp, p + 1) & 0xFFF) as u32) << 12
                            | ((load_word(bp, p + 2) & 0xFF) as u32) << 24;
                        let cnt = m.count_ones() as u64;
                        if cnt > 0 {
                            let tv = s.t as i64;
                            events += cnt;
                            if first_ev_t.is_none() { first_ev_t = Some(tv); }
                            last_ev_t = Some(tv);
                            mono &= tv >= prev_t;
                            prev_t = tv;
                            t_min = t_min.min(tv);
                            t_max = t_max.max(tv);
                        }
                    } else {
                        s.hvb = false;
                    }
                    s.vb = s.vb.wrapping_add(32);
                }
                p += 3;
            }
            6 => {
                let new_t = (s.t & !0xFFF) | c as u64;
                if (new_t as i64) < (s.t as i64) { mono = false; }
                s.t = new_t;
                p += 1;
                if ms_step_us > 0 {
                    let nm = (new_t as i64).wrapping_sub(shift).div_euclid(ms_step_us as i64);
                    if nm > cur_ms {
                        cur_ms = nm;
                        if p < hi {
                            rows.push(FineRow::pack(p as u64, s, true));
                            next_cut = p + step_words;
                        }
                    }
                }
            }
            8 => {
                let prev = ((s.t >> 12) & 0xFFF) as u32;
                if c != prev {
                    let wrap = prev >= THETA + c;
                    let adv = if wrap {
                        c + 4096 - prev
                    } else if c >= prev {
                        c - prev
                    } else {
                        clk.bad += 1;
                        mono = false;
                        0
                    };
                    clk.changes += 1;
                    clk.wraps += wrap as u64;
                    clk.max_adv = clk.max_adv.max(adv);
                    let lp = (s.t >> 24) + wrap as u64;
                    let new_t = (lp << 24) | ((c as u64) << 12);
                    if (new_t as i64) < (s.t as i64) { mono = false; }
                    s.t = new_t;
                    p += 1;
                    if ms_step_us > 0 {
                        let nm = (new_t as i64).wrapping_sub(shift).div_euclid(ms_step_us as i64);
                        if nm > cur_ms {
                            cur_ms = nm;
                            if p < hi {
                                rows.push(FineRow::pack(p as u64, s, true));
                                next_cut = p + step_words;
                            }
                        }
                    }
                } else {
                    p += 1;
                }
            }
            0xE => {
                if p + 1 < hi && (load_word(bp, p + 1) >> 12) == 0xF {
                    if p + 4 > hi { break; }
                    p += 4;
                } else {
                    p += 1;
                }
            }
            _ => { p += 1; }
        }
    }
    ChunkBuildOut { rows, events, t_min, t_max, mono, first_ev_t, last_ev_t, exit: s, clock: clk }
}

pub fn build_rows_chunk_ex(
    raw: &[u8],
    lo: usize,
    hi: usize,
    s_in: State,
    step_words: usize,
    ms_step_us: u64,
    shift: i64,
    width: u32,
    height: u32,
) -> ChunkBuildOut {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512() {
            return unsafe { build_rows_chunk_avx(raw, lo, hi, s_in, step_words, ms_step_us, shift, width, height) };
        }
    }
    let bp = raw.as_ptr();
    let mut s = s_in;
    let mut p = lo;
    let mut clk = Clock::default();
    let mut rows = Vec::with_capacity((hi.saturating_sub(lo)) / step_words.max(1) + 256);
    let mut next_cut = lo + step_words;
    let mut cur_ms = if ms_step_us > 0 {
        (s.t as i64).wrapping_sub(shift).div_euclid(ms_step_us as i64)
    } else {
        i64::MIN
    };
    let mut events = 0u64;
    let mut t_min = i64::MAX;
    let mut t_max = i64::MIN;
    let mut mono = true;
    let mut prev_t = i64::MIN;
    let mut first_ev_t: Option<i64> = None;
    let mut last_ev_t: Option<i64> = None;
    while p < hi {
        if p >= next_cut && boundary_bytes(raw, p) {
            rows.push(FineRow::pack(p as u64, s, ms_step_us == 0));
            next_cut = p + step_words;
        }
        let v = unsafe { load_word(bp, p) } as u32;
        let c = v & 0xFFF;
        match v >> 12 {
            0 => { s.y = c; p += 1; }
            1 => { s.y = INVALID_Y; p += 1; }
            2 => {
                if s.y < height {
                    let tv = s.t as i64;
                    events += 1;
                    if first_ev_t.is_none() { first_ev_t = Some(tv); }
                    last_ev_t = Some(tv);
                    mono &= tv >= prev_t;
                    prev_t = tv;
                    t_min = t_min.min(tv);
                    t_max = t_max.max(tv);
                }
                p += 1;
            }
            3 => { s.vb = c; s.hvb = true; p += 1; }
            4 => {
                if p + 3 > hi { break; }
                if s.y < height {
                    if s.hvb && (s.vb & 0xF7FF) + 32 <= width {
                        let m = c
                            | ((unsafe { load_word(bp, p + 1) } & 0xFFF) as u32) << 12
                            | ((unsafe { load_word(bp, p + 2) } & 0xFF) as u32) << 24;
                        let cnt = m.count_ones() as u64;
                        if cnt > 0 {
                            let tv = s.t as i64;
                            events += cnt;
                            if first_ev_t.is_none() { first_ev_t = Some(tv); }
                            last_ev_t = Some(tv);
                            mono &= tv >= prev_t;
                            prev_t = tv;
                            t_min = t_min.min(tv);
                            t_max = t_max.max(tv);
                        }
                    } else {
                        s.hvb = false;
                    }
                    s.vb = s.vb.wrapping_add(32);
                }
                p += 3;
            }
            6 => {
                let new_t = (s.t & !0xFFF) | c as u64;
                if (new_t as i64) < (s.t as i64) { mono = false; }
                s.t = new_t;
                p += 1;
                if ms_step_us > 0 {
                    let nm = (new_t as i64).wrapping_sub(shift).div_euclid(ms_step_us as i64);
                    if nm > cur_ms {
                        cur_ms = nm;
                        if p < hi {
                            rows.push(FineRow::pack(p as u64, s, true));
                            next_cut = p + step_words;
                        }
                    }
                }
            }
            8 => {
                let prev = ((s.t >> 12) & 0xFFF) as u32;
                if c != prev {
                    let wrap = prev >= THETA + c;
                    let adv = if wrap {
                        c + 4096 - prev
                    } else if c >= prev {
                        c - prev
                    } else {
                        clk.bad += 1;
                        mono = false;
                        0
                    };
                    clk.changes += 1;
                    clk.wraps += wrap as u64;
                    clk.max_adv = clk.max_adv.max(adv);
                    let lp = (s.t >> 24) + wrap as u64;
                    let new_t = (lp << 24) | ((c as u64) << 12);
                    if (new_t as i64) < (s.t as i64) { mono = false; }
                    s.t = new_t;
                    p += 1;
                    if ms_step_us > 0 {
                        let nm = (new_t as i64).wrapping_sub(shift).div_euclid(ms_step_us as i64);
                        if nm > cur_ms {
                            cur_ms = nm;
                            if p < hi {
                                rows.push(FineRow::pack(p as u64, s, true));
                                next_cut = p + step_words;
                            }
                        }
                    }
                } else {
                    p += 1;
                }
            }
            0xE => {
                if p + 1 < hi && (unsafe { load_word(bp, p + 1) } >> 12) == 0xF {
                    if p + 4 > hi { break; }
                    p += 4;
                } else {
                    p += 1;
                }
            }
            _ => { p += 1; }
        }
    }
    ChunkBuildOut { rows, events, t_min, t_max, mono, first_ev_t, last_ev_t, exit: s, clock: clk }
}

pub fn build_rows_chunk(
    raw: &[u8],
    lo: usize,
    hi: usize,
    s_in: State,
    step_words: usize,
    width: u32,
    height: u32,
) -> ChunkBuildOut {
    build_rows_chunk_ex(raw, lo, hi, s_in, step_words, 0, 0, width, height)
}

pub fn count_events_window(raw: &[u8], s_in: State, t1: u64, width: u32, height: u32) -> usize {
    let nw = raw.len() >> 1;
    let bp = raw.as_ptr();
    let mut s = s_in;
    let mut p = 0usize;
    let mut cnt = 0usize;
    let mut clk = Clock::default();
    while p < nw && s.t < t1 {
        let v = unsafe { load_word(bp, p) } as u32;
        let c = v & 0xFFF;
        match v >> 12 {
            0 => { s.y = c; p += 1; }
            1 => { s.y = INVALID_Y; p += 1; }
            2 => { cnt += (s.y < height) as usize; p += 1; }
            3 => { s.vb = c; s.hvb = true; p += 1; }
            4 => {
                if p + 3 > nw { break; }
                if s.y < height {
                    if s.hvb && (s.vb & 0xF7FF) + 32 <= width {
                        let m = c
                            | ((unsafe { load_word(bp, p + 1) } & 0xFFF) as u32) << 12
                            | ((unsafe { load_word(bp, p + 2) } & 0xFF) as u32) << 24;
                        cnt += m.count_ones() as usize;
                    } else {
                        s.hvb = false;
                    }
                    s.vb = s.vb.wrapping_add(32);
                }
                p += 3;
            }
            6 => { s.t = (s.t & !0xFFF) | c as u64; p += 1; }
            8 => {
                let prev = ((s.t >> 12) & 0xFFF) as u32;
                if c != prev {
                    let wrap = prev >= THETA + c;
                    let lp = (s.t >> 24) + wrap as u64;
                    s.t = (lp << 24) | ((c as u64) << 12);
                    let _ = &mut clk;
                }
                p += 1;
            }
            0xE => {
                if p + 1 < nw && (unsafe { load_word(bp, p + 1) } >> 12) == 0xF {
                    if p + 4 > nw { break; }
                    p += 4;
                } else {
                    p += 1;
                }
            }
            _ => { p += 1; }
        }
    }
    cnt
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::vec;
    use crate::evt3_exact::reference;

    fn make_stream(seed: u64, n_words: usize) -> Vec<u16> {
        let mut x = seed | 1;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let mut w = vec![0x8000 | 3];
        let mut hi = 3u16;
        let mut lo = 0u16;
        while w.len() < n_words {
            let r = next();
            let k = r % 100;
            let c = ((r >> 8) as u16) & 0xFFF;
            if k < 15 {
                w.push(c % 750);
            } else if k < 55 {
                w.push(0x2000 | ((c & 0x7FF) % 1280) | (c & 0x800));
            } else if k < 66 {
                lo = (lo + 1 + (c % 20)).min(4095);
                w.push(0x6000 | lo);
            } else if k < 70 {
                hi = (hi + 1) & 0xFFF;
                lo = 0;
                w.push(0x8000 | hi);
            } else if k < 88 {
                if (r >> 40) & 3 != 0 {
                    w.push(0x3000 | ((c & 0x7FF) % 1248) | (c & 0x800));
                }
                w.push(0x4000 | ((r >> 16) as u16 & 0xFFF));
                w.push(0x4000 | ((r >> 28) as u16 & 0xFFF));
                w.push(0x5000 | ((r >> 44) as u16 & 0xFF));
            } else if k < 94 {
                w.push(0xE000 | c);
                if (r >> 50) & 1 == 0 {
                    w.push(0xF000 | c);
                    w.push(0xF000 | c);
                    w.push(0x7000 | c);
                }
            } else if k < 96 {
                w.push(0x1000 | (c % 750));
            } else {
                w.push(0xA000 | c);
            }
        }
        w
    }

    #[test]
    fn fine_rows_and_exact_window_match_reference_odd_offset() {
        let w = make_stream(42, 120_000);
        let mut raw_padded = vec![0x5Au8];
        for &u in &w {
            raw_padded.extend_from_slice(&u.to_le_bytes());
        }
        let raw = &raw_padded[1..];
        let mut all = Vec::new();
        reference(&w, 1280, 720, |x, y, p, t| all.push((x, y, p, t)));
        let (p0, s0, shift) = start_bytes(raw).unwrap();
        let out = build_rows_chunk_ex(raw, p0, w.len(), s0, 512, 1000, 0, 1280, 720);
        assert!(out.mono);
        assert_eq!(out.events as usize, all.len());
        let mut rows = vec![FineRow::pack(p0 as u64, s0, true)];
        rows.extend(out.rows);
        let t_first = all.first().unwrap().3;
        let t_last = all.last().unwrap().3;
        for &dur in &[250i64, 1000, 3700, 15000] {
            for step in 0..30i64 {
                let t0 = t_first + ((t_last - t_first) * step) / 31;
                let t1 = t0 + dur;
                let r_idx = rows.partition_point(|r| r.t_state < t0);
                let s_idx = if r_idx < rows.len() && rows[r_idx].exact_ts() && rows[r_idx].t_state == t0 {
                    r_idx
                } else {
                    r_idx.saturating_sub(1)
                };
                let e_idx = rows.partition_point(|r| r.t_state < t1);
                let w0 = rows[s_idx].word_off() as usize;
                let w1 = if e_idx < rows.len() { rows[e_idx].word_off() as usize } else { w.len() };
                let sub = &raw[w0 * 2..w1 * 2];
                let mut pos = 0usize;
                let mut st = rows[s_idx].state();
                seek_t0(sub, &mut pos, &mut st, t0 as u64, 1280, 720);
                let cap = sub.len() * 2 + SLACK + 512;
                let (mut ox, mut oy, mut op, mut ot) = (vec![0u16; cap], vec![0u16; cap], vec![0u8; cap], vec![0i64; cap]);
                let cols = Cols { x: ox.as_mut_ptr(), y: oy.as_mut_ptr(), p: op.as_mut_ptr(), t: ot.as_mut_ptr() };
                let (got, _) = unsafe { decode_window_chunk(sub, &mut pos, &mut st, t1 as u64, 0, cols, cap, 1280, 720) };
                let ours: Vec<_> = (0..got).map(|i| (ox[i], oy[i], op[i], ot[i])).collect();
                let want: Vec<_> = all.iter().copied().filter(|e| e.3 >= t0 && e.3 < t1).collect();
                assert_eq!(ours, want, "mismatch dur={dur} step={step} [{t0},{t1})");
                let mut pos2 = 0usize;
                let mut st2 = rows[s_idx].state();
                seek_t0(sub, &mut pos2, &mut st2, t0 as u64, 1280, 720);
                let (got2, _) = unsafe { decode_window_chunk(sub, &mut pos2, &mut st2, t1 as u64, shift, cols, cap, 1280, 720) };
                let ours2: Vec<_> = (0..got2).map(|i| (ox[i], oy[i], op[i], ot[i])).collect();
                let want2: Vec<_> = want.iter().map(|&(x, y, p, t)| (x, y, p, t - shift)).collect();
                assert_eq!(ours2, want2, "shifted mismatch dur={dur} step={step}");
            }
        }
    }
}
