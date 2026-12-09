pub const MAX_GRID: usize = 64;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TileState {
    pub started: bool,
    pub valid: bool,
    pub has_vb: bool,
    pub y: u32,
    pub vb: u32,
    pub high: u64,
    pub low: u64,
    pub loops: u64,
    pub shift: u64,
}

impl TileState {
    pub fn mid_stream() -> Self {
        Self { started: true, ..Self::default() }
    }

    #[inline(always)]
    pub fn time(&self) -> i64 {
        ((self.loops << 24) | (self.high << 12) | self.low).wrapping_sub(self.shift) as i64
    }

    pub fn to_words(&self) -> [u64; 6] {
        [
            self.started as u64 | (self.valid as u64) << 1 | (self.has_vb as u64) << 2,
            self.y as u64 | (self.vb as u64) << 32,
            self.high,
            self.low,
            self.loops,
            self.shift,
        ]
    }

    pub fn from_words(w: &[u64; 6]) -> Self {
        Self {
            started: w[0] & 1 != 0,
            valid: w[0] & 2 != 0,
            has_vb: w[0] & 4 != 0,
            y: w[1] as u32,
            vb: (w[1] >> 32) as u32,
            high: w[2],
            low: w[3],
            loops: w[4],
            shift: w[5],
        }
    }
}

#[derive(Clone, Debug)]
pub struct TileGrid {
    pub width: u32,
    pub height: u32,
    pub grid: usize,
    xt: [u8; 2048],
    xend: [u16; MAX_GRID],
    yrow: [u16; 4096],
    xmul: u16,
    ymul: u16,
    xsh: u16,
    ysh: u16,
    wide: bool,
}

impl TileGrid {
    pub fn new(width: u32, height: u32, grid: usize) -> Option<Self> {
        if grid == 0 || grid > MAX_GRID || width == 0 || height == 0 || width > 2048 || height > 4096 {
            return None;
        }
        let mut g = Self { width, height, grid, xt: [0; 2048], xend: [2048; MAX_GRID], yrow: [0; 4096], xmul: 0, ymul: 0, xsh: 0, ysh: 0, wide: false };
        let gw = grid as u32;
        let mut t = 0u32;
        for x in 0..width {
            while (t + 1) * width <= x * gw {
                g.xend[t as usize] = x as u16;
                t += 1;
            }
            g.xt[x as usize] = t as u8;
        }
        while t + 1 < gw {
            g.xend[t as usize] = width as u16;
            t += 1;
        }
        g.xend[grid - 1] = 2048;
        for x in width..2048 {
            g.xt[x as usize] = (grid - 1) as u8;
        }
        let mut r = 0u32;
        for y in 0..height {
            while (r + 1) * height <= y * gw {
                r += 1;
            }
            g.yrow[y as usize] = (r * gw) as u16;
        }
        let exact = |top: u32, size: u32, ok: &dyn Fn(u32, u32) -> bool| {
            (0..16u32).rev().flat_map(|s| (0..4u64).map(move |d| (s, ((gw as u64) << (16 + s)).div_ceil(size as u64) + d))).find(|&(s, m)| m <= 0xFFFF && (0..top).all(|v| ok(v, ((v as u64 * m) >> (16 + s)) as u32))).map(|(s, m)| (s, m as u32))
        };
        let xmul = exact(2048, width, &|x, t| t.min(gw - 1) == g.xt[x as usize] as u32);
        let ymul = exact(height, height, &|y, t| t * gw == g.yrow[y as usize] as u32);
        if let (Some((xs, xm)), Some((ys, ym))) = (xmul, ymul) {
            (g.xmul, g.ymul, g.xsh, g.ysh) = (xm as u16, ym as u16, xs as u16, ys as u16);
            g.wide = grid <= WIDE_GRID && wide::usable();
        }
        Some(g)
    }

    pub fn without_wide(mut self) -> Self {
        self.wide = false;
        self
    }

    pub fn wide(&self) -> bool {
        self.wide
    }

    pub fn tiles(&self) -> usize {
        self.grid * self.grid
    }

    #[inline(always)]
    pub fn tile_of(&self, x: u32, y: u32) -> usize {
        self.yrow[y as usize] as usize + self.xt[x as usize] as usize
    }

    #[inline(always)]
    fn add_vector(&self, acc: &mut [u64], at: usize, row: usize, base: u32, bits: u32, mask: u32) {
        let t0 = self.xt[base as usize];
        if t0 == self.xt[(base + bits - 1) as usize] {
            acc[at + row + t0 as usize] += mask.count_ones() as u64;
            return;
        }
        let (mut x, mut m) = (base, mask);
        while m != 0 {
            let t = self.xt[x as usize] as usize;
            let span = self.xend[t] as u32 - x;
            if span >= 32 {
                acc[at + row + t] += m.count_ones() as u64;
                break;
            }
            acc[at + row + t] += (m & ((1u32 << span) - 1)).count_ones() as u64;
            m >>= span;
            x += span;
        }
    }
}

pub struct NoMarks;

pub trait Marks {
    fn mark(&mut self, after: usize, state: &TileState);
}

impl Marks for NoMarks {
    #[inline(always)]
    fn mark(&mut self, _: usize, _: &TileState) {}
}

impl<F: FnMut(usize, &TileState)> Marks for F {
    #[inline(always)]
    fn mark(&mut self, after: usize, state: &TileState) {
        self(after, state)
    }
}

const POL: u32 = 1 << 11;
const NOT_POL: u32 = 0xF7FF;
const WIDE_GRID: usize = 16;
const HIST: usize = 2 * WIDE_GRID * WIDE_GRID + 1;
const HIST8: usize = 2 * 8 * 8 + 1;
const LANES: usize = 32;

struct Hist<const H: usize> {
    sub: [[u32; H]; 4],
    used: bool,
}

impl<const H: usize> Hist<H> {
    fn add_into(&self, acc: &mut [u64], g2: usize) {
        if self.used {
            for k in 0..2 * g2 {
                acc[k] += self.sub.iter().map(|s| s[k] as u64).sum::<u64>();
            }
        }
    }

    fn flush(&mut self, acc: &mut [u64], g2: usize) {
        if self.used {
            self.add_into(acc, g2);
            self.sub = [[0; H]; 4];
            self.used = false;
        }
    }
}

#[cfg(all(target_arch = "x86_64", feature = "std"))]
mod wide {
    use super::{Hist, TileGrid, LANES};
    use core::arch::x86_64::*;

    pub(super) fn usable() -> bool {
        !cfg!(miri) && std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx512bw") && std::is_x86_feature_detected!("avx512vbmi2")
    }

    #[target_feature(enable = "avx512f,avx512bw")]
    #[inline]
    unsafe fn up<const S: u32>(v: __m512i) -> __m512i {
        let z = _mm512_setzero_si512();
        match S {
            1 => _mm512_alignr_epi8::<14>(v, _mm512_alignr_epi64::<6>(v, z)),
            2 => _mm512_alignr_epi32::<15>(v, z),
            4 => _mm512_alignr_epi64::<7>(v, z),
            8 => _mm512_alignr_epi64::<6>(v, z),
            _ => _mm512_alignr_epi64::<4>(v, z),
        }
    }

    #[target_feature(enable = "avx512f,avx512bw")]
    #[inline]
    unsafe fn fill(v: __m512i, k: u32) -> __m512i {
        let (mut v, mut f) = (v, k);
        v = _mm512_mask_mov_epi16(v, !f, up::<1>(v));
        f |= f << 1;
        v = _mm512_mask_mov_epi16(v, !f, up::<2>(v));
        f |= f << 2;
        v = _mm512_mask_mov_epi16(v, !f, up::<4>(v));
        f |= f << 4;
        v = _mm512_mask_mov_epi16(v, !f, up::<8>(v));
        f |= f << 8;
        _mm512_mask_mov_epi16(v, !f, up::<16>(v))
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vbmi2,popcnt,sse4.1")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn run<const TIMED: bool, const SKIP_HIGH: bool, const H: usize>(g: &TileGrid, bytes: &[u8], mut i: usize, y: &mut u32, low: &mut u64, hist: &mut Hist<H>, lap: &mut usize, win: (u16, u16)) -> (usize, usize) {
        let n = bytes.len() / 2;
        let (lo, hi) = (_mm512_set1_epi16(win.0 as i16), _mm512_set1_epi16(win.1 as i16));
        while i + LANES <= n && *lap < 1 << 31 {
            let (done, bad) = block::<TIMED, SKIP_HIGH, H>(g, bytes.as_ptr().add(2 * i), y, low, hist, lap, lo, hi);
            i += done;
            if bad != 0 {
                return (i, bad);
            }
        }
        (i, 0)
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vbmi2,popcnt,sse4.1")]
    #[inline]
    #[allow(clippy::too_many_arguments)]
    unsafe fn block<const TIMED: bool, const SKIP_HIGH: bool, const H: usize>(g: &TileGrid, words: *const u8, y: &mut u32, low: &mut u64, hist: &mut Hist<H>, lap: &mut usize, lo: __m512i, hi: __m512i) -> (usize, usize) {
        let v = _mm512_loadu_si512(words.cast());
        let ty = _mm512_srli_epi16::<12>(v);
        let c = _mm512_and_si512(v, _mm512_set1_epi16(0x0FFF));
        let my = _mm512_cmpeq_epi16_mask(ty, _mm512_setzero_si512());
        let mx = _mm512_cmpeq_epi16_mask(ty, _mm512_set1_epi16(2));
        let ml = _mm512_cmpeq_epi16_mask(ty, _mm512_set1_epi16(6));
        let mh = if SKIP_HIGH { _mm512_cmpeq_epi16_mask(ty, _mm512_set1_epi16(8)) } else { 0 };
        let tall = _mm512_mask_cmpge_epu16_mask(my, c, _mm512_set1_epi16(g.height as i16));
        let good = (my & !tall) | mx | ml | mh;
        let (done, bad, my, mut mx, ml) = if good == u32::MAX {
            (LANES, 0, my, mx, ml)
        } else {
            let at = (!good).trailing_zeros();
            let rest = good >> at;
            let bad = if rest == 0 { LANES - at as usize } else { rest.trailing_zeros() as usize };
            let keep = (1u32 << at) - 1;
            (at as usize, bad, my & keep, mx & keep, ml & keep)
        };
        if TIMED && mx != 0 {
            let lv = fill(_mm512_mask_mov_epi16(_mm512_set1_epi16(*low as i16), ml, c), ml | 1);
            mx = _mm512_mask_cmpge_epu16_mask(mx, lv, lo) & _mm512_mask_cmplt_epu16_mask(mx, lv, hi);
        }
        if mx != 0 {
            let x = _mm512_and_si512(c, _mm512_set1_epi16(0x07FF));
            let tx = _mm512_min_epu16(_mm512_srlv_epi16(_mm512_mulhi_epu16(x, _mm512_set1_epi16(g.xmul as i16)), _mm512_set1_epi16(g.xsh as i16)), _mm512_set1_epi16(g.grid as i16 - 1));
            let pos = _mm512_mask_test_epi16_mask(mx, c, _mm512_set1_epi16(0x0800));
            let last_x = 31 - mx.leading_zeros();
            let mr = my & ((1u32 << last_x) - 1);
            let cur = g.yrow[*y as usize] as usize;
            if mr == 0 {
                let base = cur;
                let g2 = g.grid * g.grid;
                let sub = &mut hist.sub[*lap & 3];
                let tf = _mm512_permutexvar_epi16(_mm512_set1_epi16(mx.trailing_zeros() as i16), tx);
                let tl = _mm512_permutexvar_epi16(_mm512_set1_epi16(last_x as i16), tx);
                let (lo, hi) = (_mm512_min_epu16(tf, tl), _mm512_max_epu16(tf, tl));
                let inside = _mm512_mask_cmplt_epu16_mask(mx, tx, lo) | _mm512_mask_cmpgt_epu16_mask(mx, tx, hi) == 0;
                let (lo, hi) = if inside {
                    (_mm_cvtsi128_si32(_mm512_castsi512_si128(lo)) as u16 as usize, _mm_cvtsi128_si32(_mm512_castsi512_si128(hi)) as u16 as usize + 1)
                } else {
                    (0, g.grid)
                };
                for t in lo..hi {
                    let e = _mm512_mask_cmpeq_epi16_mask(mx, tx, _mm512_set1_epi16(t as i16));
                    let np = (e & pos).count_ones();
                    sub[base + t] += e.count_ones() - np;
                    sub[g2 + base + t] += np;
                }
                *lap += mx.count_ones() as usize;
            } else {
                let rc = _mm512_mullo_epi16(_mm512_srlv_epi16(_mm512_mulhi_epu16(c, _mm512_set1_epi16(g.ymul as i16)), _mm512_set1_epi16(g.ysh as i16)), _mm512_set1_epi16(g.grid as i16));
                let row = fill(_mm512_mask_mov_epi16(_mm512_set1_epi16(cur as i16), my, rc), my | 1);
                let pol = _mm512_maskz_mov_epi16(pos, _mm512_set1_epi16((g.grid * g.grid) as i16));
                let idx = _mm512_add_epi16(_mm512_add_epi16(row, tx), pol);
                let comp = _mm512_mask_compress_epi16(_mm512_set1_epi16(H as i16 - 1), mx, idx);
                let n = mx.count_ones() as usize;
                let mut add = |w: u64| {
                    hist.sub[0][(w & 0xFFFF) as usize] += 1;
                    hist.sub[1][(w >> 16 & 0xFFFF) as usize] += 1;
                    hist.sub[2][(w >> 32 & 0xFFFF) as usize] += 1;
                    hist.sub[3][(w >> 48) as usize] += 1;
                };
                let q = _mm512_castsi512_si128(comp);
                add(_mm_cvtsi128_si64(q) as u64);
                if n > 4 {
                    add(_mm_extract_epi64::<1>(q) as u64);
                }
                if n > 8 {
                    let q = _mm512_extracti32x4_epi32::<1>(comp);
                    add(_mm_cvtsi128_si64(q) as u64);
                    if n > 12 {
                        add(_mm_extract_epi64::<1>(q) as u64);
                    }
                }
                if n > 16 {
                    let q = _mm512_extracti32x4_epi32::<2>(comp);
                    add(_mm_cvtsi128_si64(q) as u64);
                    if n > 20 {
                        add(_mm_extract_epi64::<1>(q) as u64);
                    }
                }
                if n > 24 {
                    let q = _mm512_extracti32x4_epi32::<3>(comp);
                    add(_mm_cvtsi128_si64(q) as u64);
                    if n > 28 {
                        add(_mm_extract_epi64::<1>(q) as u64);
                    }
                }
                *lap += n;
            }
            hist.used = true;
        }
        if my != 0 {
            *y = _mm_cvtsi128_si32(_mm512_castsi512_si128(_mm512_permutexvar_epi16(_mm512_set1_epi16(31 - my.leading_zeros() as i16), c))) as u16 as u32;
        }
        if ml != 0 {
            *low = _mm_cvtsi128_si32(_mm512_castsi512_si128(_mm512_permutexvar_epi16(_mm512_set1_epi16(31 - ml.leading_zeros() as i16), c))) as u16 as u64;
        }
        (done, bad)
    }
}

#[cfg(not(all(target_arch = "x86_64", feature = "std")))]
mod wide {
    use super::{Hist, TileGrid};

    pub(super) fn usable() -> bool {
        false
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn run<const TIMED: bool, const SKIP_HIGH: bool, const H: usize>(_: &TileGrid, _: &[u8], i: usize, _: &mut u32, _: &mut u64, _: &mut Hist<H>, _: &mut usize, _: (u16, u16)) -> (usize, usize) {
        (i, 0)
    }
}

#[inline(always)]
fn live_lows(loops: u64, high: u64, shift: u64, t0: i64, t1: i64) -> Option<(u16, u16)> {
    let base = ((loops << 24) | (high << 12)).wrapping_sub(shift) as i64;
    base.checked_add(4095)?;
    let clamp = |t: i64| (t as i128 - base as i128).clamp(0, 4096) as u16;
    Some((clamp(t0), clamp(t1)))
}

#[inline(always)]
fn scan_impl<const TIMED: bool, const CLOCK: bool, const H: usize, M: Marks>(g: &TileGrid, bytes: &[u8], st: &mut TileState, t0: i64, t1: i64, acc: &mut [u64], marks: &mut M) -> u64 {
    let n = bytes.len() / 2;
    let g2 = g.tiles();
    assert!(acc.len() >= 2 * g2);
    let (width, height) = (g.width, g.height);
    let rd = |i: usize| u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]) as u32;
    let mut i = 0usize;
    if !st.started {
        while i < n {
            let w = rd(i);
            if w >> 12 == 0x8 {
                let t = ((w & 0xFFF) as u64).saturating_sub(1);
                st.shift = t << 12;
                st.high = t;
                st.started = true;
                break;
            }
            i += 1;
        }
        if !st.started {
            return n as u64;
        }
    }
    let TileState { mut valid, mut has_vb, mut y, mut vb, mut high, mut low, mut loops, mut shift, .. } = *st;
    let mut row = if valid { g.yrow[y as usize] as usize } else { 0 };
    let mut t = ((loops << 24) | (high << 12) | low).wrapping_sub(shift) as i64;
    let mut live = !TIMED || (t >= t0 && t < t1);
    let wide = g.wide;
    let mut hist = Hist::<H> { sub: [[0; H]; 4], used: false };
    let mut lap = 0usize;
    let mut stop = if wide { i } else { n };
    macro_rules! single {
        ($mask:expr, $bits:expr) => {{
            if valid {
                let base = vb & NOT_POL;
                if !has_vb || base + $bits > width {
                    has_vb = false;
                } else if live && $mask != 0 {
                    g.add_vector(acc, if vb & POL != 0 { g2 } else { 0 }, row, base, $bits, $mask);
                }
                vb = vb.wrapping_add($bits);
            }
        }};
    }
    while i < n {
        if i >= stop {
            let win = if TIMED { live_lows(loops, high, shift, t0, t1) } else { Some((0, 0)) };
            match win {
                Some(win) if valid => {
                    let (j, bad) = unsafe {
                        if !TIMED && !CLOCK {
                            wide::run::<false, true, H>(g, &bytes[..2 * n], i, &mut y, &mut low, &mut hist, &mut lap, win)
                        } else {
                            wide::run::<TIMED, false, H>(g, &bytes[..2 * n], i, &mut y, &mut low, &mut hist, &mut lap, win)
                        }
                    };
                    if lap >= 1 << 31 {
                        hist.flush(acc, g2);
                        lap = 0;
                    }
                    if j > i {
                        row = g.yrow[y as usize] as usize;
                        i = j;
                        if TIMED {
                            t = ((loops << 24) | (high << 12) | low).wrapping_sub(shift) as i64;
                            live = t >= t0 && t < t1;
                        }
                    }
                    stop = if bad != 0 {
                        i + bad
                    } else if i + LANES > n {
                        n
                    } else {
                        i + 1
                    };
                    if i >= n {
                        break;
                    }
                }
                _ => stop = i + LANES,
            }
        }
        let w = rd(i);
        let c = w & 0xFFF;
        match w >> 12 {
            0x2 => {
                if valid && live {
                    let x = c & 0x7FF;
                    acc[((c >> 11) as usize) * g2 + row + g.xt[x as usize] as usize] += 1;
                }
                i += 1;
            }
            0x6 => {
                low = c as u64;
                if TIMED {
                    t = ((loops << 24) | (high << 12) | low).wrapping_sub(shift) as i64;
                    live = t >= t0 && t < t1;
                }
                i += 1;
            }
            0x0 => {
                y = c;
                valid = y < height;
                if valid {
                    row = g.yrow[y as usize] as usize;
                }
                i += 1;
            }
            0x4 => {
                let grouped = i + 2 < n && rd(i + 1) >> 12 == 0x4 && rd(i + 2) >> 12 == 0x5;
                if !grouped {
                    single!(c, 12);
                    i += 1;
                    continue;
                }
                if valid {
                    let base = vb & NOT_POL;
                    if !has_vb || base + 32 > width {
                        has_vb = false;
                    } else if live {
                        let m = c | (rd(i + 1) & 0xFFF) << 12 | (rd(i + 2) & 0xFF) << 24;
                        if m != 0 {
                            g.add_vector(acc, if vb & POL != 0 { g2 } else { 0 }, row, base, 32, m);
                        }
                    }
                    vb = vb.wrapping_add(32);
                }
                i += 3;
            }
            0x3 => {
                vb = c;
                has_vb = true;
                i += 1;
            }
            0x5 => {
                single!(c & 0xFF, 8);
                i += 1;
            }
            0x8 => {
                let new = c as u64;
                let prev = high;
                if prev >= 2048 + new {
                    loops += 1;
                } else if new < prev {
                    loops = 0;
                    shift = new.saturating_sub(1) << 12;
                }
                if prev != new {
                    low = 0;
                }
                high = new;
                i += 1;
                if prev != new {
                    t = ((loops << 24) | (high << 12) | low).wrapping_sub(shift) as i64;
                    if TIMED {
                        live = t >= t0 && t < t1;
                    }
                    marks.mark(2 * i, &TileState { started: true, valid, has_vb, y, vb, high, low, loops, shift });
                }
            }
            0x1 => {
                valid = false;
                i += 1;
            }
            _ => i += 1,
        }
    }
    hist.add_into(acc, g2);
    *st = TileState { started: true, valid, has_vb, y, vb, high, low, loops, shift };
    n as u64
}

#[inline(never)]
pub fn scan<const TIMED: bool, M: Marks>(g: &TileGrid, bytes: &[u8], st: &mut TileState, t0: i64, t1: i64, acc: &mut [u64], marks: &mut M) -> u64 {
    if g.wide && g.grid > 8 {
        scan_impl::<TIMED, true, HIST, M>(g, bytes, st, t0, t1, acc, marks)
    } else {
        scan_impl::<TIMED, true, HIST8, M>(g, bytes, st, t0, t1, acc, marks)
    }
}

/// Counts like [`scan`] without marks. Untimed counting skips clock words inside vector blocks, so the clock
/// fields of `st` are unspecified afterwards; the row and vector fields stay exact.
#[inline(never)]
pub fn count<const TIMED: bool>(g: &TileGrid, bytes: &[u8], st: &mut TileState, t0: i64, t1: i64, acc: &mut [u64]) -> u64 {
    if g.wide && g.grid > 8 {
        scan_impl::<TIMED, false, HIST, NoMarks>(g, bytes, st, t0, t1, acc, &mut NoMarks)
    } else {
        scan_impl::<TIMED, false, HIST8, NoMarks>(g, bytes, st, t0, t1, acc, &mut NoMarks)
    }
}

pub fn tile_activity(g: &TileGrid, bytes: &[u8], mid_stream: bool, acc: &mut [u64]) -> u64 {
    let mut st = if mid_stream { TileState::mid_stream() } else { TileState::default() };
    count::<false>(g, bytes, &mut st, 0, 0, acc)
}

/// A byte range scanned from an exact state. Timed regions must lie between two consecutive clock changes.
#[derive(Clone, Copy, Debug)]
pub struct Region {
    pub at: usize,
    pub len: usize,
    pub state: TileState,
    pub timed: bool,
}

/// One parallel piece of a region: nominal byte offsets `lo..hi` within the region, resolved to exact
/// resynchronisation points by [`resolve`].
#[derive(Clone, Copy, Debug)]
pub struct Task {
    pub region: usize,
    pub lo: usize,
    pub hi: usize,
}

/// Where a nominal cut resolves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cut {
    /// A resynchronisation point at this region offset, with the clock low word in force there.
    At(usize, u64),
    /// The window `win` ends before the answer is known; read further.
    Short,
}

/// Resolves the nominal region offset `from` to the first exact resynchronisation point at or after it: an
/// ADDR_Y word whose next vector-class word (VECT_BASE_X, VECT_12, VECT_8) is a VECT_BASE_X, or the region end.
/// Timed regions also need the TIME_LOW in force, found looking back without crossing a TIME_HIGH word.
/// `win` holds region bytes `win_at..win_at + win.len()`.
pub fn resolve(win: &[u8], win_at: usize, from: usize, region: &Region) -> Cut {
    let end = win_at + (win.len() & !1);
    let stop = region.len & !1;
    let word = |at: usize| u16::from_le_bytes([win[at - win_at], win[at - win_at + 1]]);
    let back = |j: usize| -> Option<Option<u64>> {
        let mut k = j;
        while k > win_at {
            k -= 2;
            match word(k) >> 12 {
                0x6 => return Some(Some((word(k) & 0xFFF) as u64)),
                0x8 => return Some(None),
                _ => {}
            }
        }
        if win_at == 0 {
            Some(Some(region.state.low))
        } else {
            None
        }
    };
    let pick = |c0: usize, q: usize| -> Option<Cut> {
        if !region.timed {
            return Some(Cut::At(c0, 0));
        }
        let Some(mut clock) = back(c0) else { return Some(Cut::Short) };
        let mut j = c0;
        while j < q {
            let w = word(j);
            match w >> 12 {
                0x0 => {
                    if let Some(l) = clock {
                        return Some(Cut::At(j, l));
                    }
                }
                0x6 => clock = Some((w & 0xFFF) as u64),
                0x8 => clock = None,
                _ => {}
            }
            j += 2;
        }
        None
    };
    let mut cand = None;
    let mut at = from & !1;
    while at < end.min(stop) {
        match word(at) >> 12 {
            0x0 => {
                if cand.is_none() {
                    cand = Some(at);
                }
            }
            0x3 => {
                if let Some(c0) = cand.take() {
                    if let Some(c) = pick(c0, at) {
                        return c;
                    }
                }
            }
            0x4 | 0x5 => cand = None,
            _ => {}
        }
        at += 2;
    }
    if at < stop {
        return Cut::Short;
    }
    if let Some(c0) = cand {
        if let Some(c) = pick(c0, stop) {
            return c;
        }
    }
    Cut::At(stop, 0)
}

/// Splits `regions` into at most about `pieces` byte-balanced tasks; every region boundary is a task boundary.
pub fn plan(regions: &[Region], pieces: usize, min_bytes: usize, out: &mut alloc::vec::Vec<Task>) {
    out.clear();
    let total: usize = regions.iter().map(|r| r.len).sum();
    let unit = (total / pieces.max(1)).max(min_bytes).max(2);
    for (k, r) in regions.iter().enumerate() {
        if r.len < 2 {
            continue;
        }
        let q = if r.state.started { r.len.div_ceil(unit).max(1) } else { 1 };
        for i in 0..q {
            out.push(Task { region: k, lo: (r.len * i / q) & !1, hi: if i + 1 == q { r.len } else { (r.len * (i + 1) / q) & !1 } });
        }
    }
}

/// Splits `regions` into about `pieces` jobs of equal bytes, none under `min_bytes`; job `j` is the run of
/// tasks `tasks[jobs[j]..jobs[j + 1]]`, in payload order, and may cross region boundaries.
pub fn plan_jobs(regions: &[Region], pieces: usize, min_bytes: usize, tasks: &mut alloc::vec::Vec<Task>, jobs: &mut alloc::vec::Vec<usize>) {
    tasks.clear();
    jobs.clear();
    jobs.push(0);
    let total: usize = regions.iter().map(|r| r.len).sum();
    let n = (total / min_bytes.max(2)).clamp(1, pieces.max(1));
    let (mut base, mut j) = (0usize, 1usize);
    for (k, r) in regions.iter().enumerate() {
        let end = base + r.len;
        if r.len >= 2 {
            let mut lo = 0usize;
            while j < n && total * j / n < end {
                let off = (total * j / n - base) & !1;
                if off == 0 {
                    if tasks.len() > jobs[jobs.len() - 1] {
                        jobs.push(tasks.len());
                    }
                } else if r.state.started && off > lo {
                    tasks.push(Task { region: k, lo, hi: off });
                    jobs.push(tasks.len());
                    lo = off;
                }
                j += 1;
            }
            tasks.push(Task { region: k, lo, hi: r.len });
        }
        base = end;
    }
    if tasks.len() > jobs[jobs.len() - 1] {
        jobs.push(tasks.len());
    }
}

/// The exact start state of a task beginning at a resolved cut.
pub fn task_state(region: &Region, first: bool, low: u64) -> TileState {
    if first {
        region.state
    } else {
        TileState { started: true, valid: false, has_vb: false, y: 0, vb: 0, low, ..region.state }
    }
}

/// Scans one task with the whole region in memory, adding into `acc`; returns the words scanned.
pub fn scan_task(g: &TileGrid, bytes: &[u8], region: &Region, task: &Task, t0: i64, t1: i64, acc: &mut [u64]) -> u64 {
    scan_task_in(g, &bytes[region.at..region.at + region.len], 0, region, task, t0, t1, acc).expect("a whole region decides every cut")
}

/// [`scan_task`] over `win`, the bytes of `region` from region offset `win_at`; `None`, with `acc` untouched,
/// when `win` is too short to place both cuts.
pub fn scan_task_in(g: &TileGrid, win: &[u8], win_at: usize, region: &Region, task: &Task, t0: i64, t1: i64, acc: &mut [u64]) -> Option<u64> {
    let (start, low) = if task.lo == 0 {
        (0, region.state.low)
    } else {
        match resolve(win, win_at, task.lo, region) {
            Cut::At(j, l) => (j, l),
            Cut::Short => return None,
        }
    };
    let end = if task.hi >= region.len {
        region.len
    } else {
        match resolve(win, win_at, task.hi, region) {
            Cut::At(j, _) => j,
            Cut::Short => return None,
        }
    };
    if start >= end {
        return Some(0);
    }
    if start < win_at || end > win_at + win.len() {
        return None;
    }
    let mut st = task_state(region, task.lo == 0, low);
    let s = &win[start - win_at..end - win_at];
    Some(if region.timed { count::<true>(g, s, &mut st, t0, t1, acc) } else { count::<false>(g, s, &mut st, t0, t1, acc) })
}

/// The region list of an untimed in-memory scan: the bytes before the first TIME_HIGH count nothing.
pub fn whole_region(bytes: &[u8], mid_stream: bool) -> Option<Region> {
    let len = bytes.len() & !1;
    if mid_stream {
        return Some(Region { at: 0, len, state: TileState::mid_stream(), timed: false });
    }
    let f = (0..len / 2).find(|&i| bytes[2 * i + 1] >> 4 == 0x8)?;
    let t = ((u16::from_le_bytes([bytes[2 * f], bytes[2 * f + 1]]) & 0xFFF) as u64).saturating_sub(1);
    Some(Region { at: 2 * f, len: len - 2 * f, state: TileState { started: true, high: t, shift: t << 12, ..TileState::default() }, timed: false })
}

/// The regions of the window `[t0, t1)` from index marks (payload offset after each TIME_HIGH change and the
/// scan state there, times increasing) over a payload of `len` bytes. Intervals wholly inside the window are
/// untimed and merged; the others are timed single intervals.
pub fn window_regions(marks: &[(u64, TileState)], len: u64, t0: i64, t1: i64, out: &mut alloc::vec::Vec<Region>) {
    out.clear();
    let k = marks.partition_point(|(_, s)| s.time() <= t0);
    let e = marks.partition_point(|(_, s)| s.time() < t1);
    let a = marks.partition_point(|(_, s)| s.time() < t0);
    let b = marks.partition_point(|(_, s)| s.time() <= t1);
    let end = len & !1;
    let to = if e < marks.len() { marks[e].0 } else { end };
    let mut push = |from: u64, upto: u64, state: TileState, timed: bool| {
        if upto <= from {
            return;
        }
        if let Some(last) = out.last_mut() {
            if !timed && !last.timed && (last.at + last.len) as u64 == from {
                last.len += (upto - from) as usize;
                return;
            }
        }
        out.push(Region { at: from as usize, len: (upto - from) as usize, state, timed });
    };
    if k == 0 {
        push(0, marks.first().map_or(to, |m| m.0.min(to)), TileState::default(), true);
    }
    for idx in k.saturating_sub(1)..e {
        let upto = marks.get(idx + 1).map_or(end, |m| m.0).min(to);
        push(marks[idx].0, upto, marks[idx].1, !(a <= idx && idx + 1 < b));
    }
}

/// Scans `regions` of `bytes` across `threads` workers of the tile pool, adding into `acc`; returns the words.
#[cfg(feature = "std")]
#[allow(clippy::too_many_arguments)]
pub fn scan_regions_parallel(g: &TileGrid, bytes: &[u8], regions: &[Region], t0: i64, t1: i64, acc: &mut [u64], threads: usize, min_bytes: usize) -> u64 {
    use core::sync::atomic::{AtomicU64, Ordering};
    use std::cell::RefCell;
    std::thread_local! {
        static SCRATCH: RefCell<(alloc::vec::Vec<Task>, alloc::vec::Vec<usize>, alloc::vec::Vec<u64>)> = const { RefCell::new((alloc::vec::Vec::new(), alloc::vec::Vec::new(), alloc::vec::Vec::new())) };
    }
    let g2 = 2 * g.tiles();
    SCRATCH.with(|s| {
        let Ok(mut s) = s.try_borrow_mut() else {
            return regions.iter().map(|r| scan_task(g, bytes, r, &Task { region: 0, lo: 0, hi: r.len }, t0, t1, acc)).sum();
        };
        let (tasks, jobs, res) = &mut *s;
        plan_jobs(regions, threads.max(1), min_bytes, tasks, jobs);
        let n = jobs.len() - 1;
        res.clear();
        res.resize(n * g2, 0);
        let words = AtomicU64::new(0);
        let out = Shared(res.as_mut_ptr());
        let (tasks, jobs) = (&tasks[..], &jobs[..]);
        let job = |k: usize| {
            let o = out;
            let a = unsafe { core::slice::from_raw_parts_mut(o.0.add(k * g2), g2) };
            let w: u64 = tasks[jobs[k]..jobs[k + 1]].iter().map(|t| scan_task(g, bytes, &regions[t.region], t, t0, t1, a)).sum();
            words.fetch_add(w, Ordering::Relaxed);
        };
        pool::run(n, threads, &job);
        for k in 0..n {
            for (a, r) in acc[..g2].iter_mut().zip(&res[k * g2..(k + 1) * g2]) {
                *a += r;
            }
        }
        words.into_inner()
    })
}

/// [`tile_activity`] across `threads` workers; buffers under 128 KiB or one thread scan serially.
#[cfg(feature = "std")]
pub fn tile_activity_parallel(g: &TileGrid, bytes: &[u8], mid_stream: bool, acc: &mut [u64], threads: usize) -> u64 {
    if threads <= 1 || bytes.len() < 128 << 10 {
        return tile_activity(g, bytes, mid_stream, acc);
    }
    let n = (bytes.len() / 2) as u64;
    let Some(r) = whole_region(bytes, mid_stream) else { return n };
    scan_regions_parallel(g, bytes, &[r], 0, 0, acc, threads, 8 << 10);
    n
}

#[cfg(feature = "std")]
#[derive(Clone, Copy)]
struct Shared(*mut u64);
#[cfg(feature = "std")]
unsafe impl Send for Shared {}
#[cfg(feature = "std")]
unsafe impl Sync for Shared {}

/// A small persistent pool for microsecond-scale fan-out: workers spin briefly between jobs, then park.
#[cfg(feature = "std")]
pub mod pool {
    use core::cell::UnsafeCell;
    use core::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering::*};
    use std::boxed::Box;
    use std::sync::{Mutex, OnceLock};
    use std::thread::Thread;
    use std::time::{Duration, Instant};

    const OPEN: u64 = 1 << 31;
    const REFS: u64 = OPEN - 1;
    const MAX_WORKERS: usize = 63;
    const SPIN: Duration = Duration::from_millis(1);

    #[repr(align(128))]
    struct Line<T>(T);

    struct Job<'a> {
        f: &'a (dyn Fn(usize) + Sync),
        tasks: usize,
        panicked: AtomicBool,
        next: Line<AtomicUsize>,
        done: Line<AtomicUsize>,
    }

    struct Pool {
        pid: u32,
        state: AtomicU64,
        want: AtomicU64,
        job: UnsafeCell<*const Job<'static>>,
        workers: AtomicUsize,
        sleepers: AtomicUsize,
        handles: [OnceLock<Thread>; MAX_WORKERS],
        busy: Mutex<()>,
        grow: Mutex<()>,
    }

    unsafe impl Sync for Pool {}
    unsafe impl Send for Pool {}

    static POOL: AtomicPtr<Pool> = AtomicPtr::new(core::ptr::null_mut());

    fn pool() -> &'static Pool {
        let pid = std::process::id();
        loop {
            let old = POOL.load(Acquire);
            if !old.is_null() && unsafe { (*old).pid } == pid {
                return unsafe { &*old };
            }
            let new = Box::into_raw(Box::new(Pool {
                pid,
                state: AtomicU64::new(0),
                want: AtomicU64::new(0),
                job: UnsafeCell::new(core::ptr::null()),
                workers: AtomicUsize::new(0),
                sleepers: AtomicUsize::new(0),
                handles: [const { OnceLock::new() }; MAX_WORKERS],
                busy: Mutex::new(()),
                grow: Mutex::new(()),
            }));
            if POOL.compare_exchange(old, new, AcqRel, Acquire).is_ok() {
                return unsafe { &*new };
            }
            unsafe { drop(Box::from_raw(new)) };
        }
    }

    fn work(p: &'static Pool) {
        let mut seen = p.state.load(Acquire) >> 32;
        loop {
            let began = Instant::now();
            let mut spins = 0u32;
            while p.state.load(Acquire) >> 32 == seen {
                spins = spins.wrapping_add(1);
                if spins & 127 == 0 && began.elapsed() > SPIN {
                    p.sleepers.fetch_add(1, SeqCst);
                    while p.state.load(SeqCst) >> 32 == seen {
                        std::thread::park();
                    }
                    p.sleepers.fetch_sub(1, SeqCst);
                    break;
                }
                core::hint::spin_loop();
            }
            let mut s = p.state.load(Acquire);
            loop {
                if s & OPEN == 0 || s & REFS >= p.want.load(Acquire) {
                    seen = s >> 32;
                    break;
                }
                match p.state.compare_exchange_weak(s, s + 1, AcqRel, Acquire) {
                    Ok(_) => {
                        seen = s >> 32;
                        let job = unsafe { &**p.job.get() };
                        drain(job);
                        p.state.fetch_sub(1, Release);
                        break;
                    }
                    Err(x) => s = x,
                }
            }
        }
    }

    fn drain(job: &Job<'_>) {
        let mut ran = 0;
        loop {
            let k = job.next.0.fetch_add(1, Relaxed);
            if k >= job.tasks {
                break;
            }
            if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| (job.f)(k))).is_err() {
                job.panicked.store(true, Relaxed);
            }
            ran += 1;
        }
        if ran > 0 {
            job.done.0.fetch_add(ran, Release);
        }
    }

    fn ensure(p: &'static Pool, n: usize) -> usize {
        let n = n.min(MAX_WORKERS);
        if p.workers.load(Acquire) >= n {
            return n;
        }
        let _g = p.grow.lock().unwrap_or_else(|e| e.into_inner());
        while p.workers.load(Acquire) < n {
            let k = p.workers.load(Acquire);
            let Ok(h) = std::thread::Builder::new().name(std::format!("oe-tiles-{k}")).spawn(move || work(p)) else {
                break;
            };
            let _ = p.handles[k].set(h.thread().clone());
            p.workers.fetch_add(1, Release);
        }
        p.workers.load(Acquire).min(n)
    }

    /// Runs `f(0..tasks)` on the caller and up to `threads - 1` pool workers; returns when every task is done.
    /// A concurrent or nested caller runs its tasks serially.
    pub fn run(tasks: usize, threads: usize, f: &(dyn Fn(usize) + Sync)) {
        let serial = || (0..tasks).for_each(f);
        if tasks <= 1 || threads <= 1 {
            return serial();
        }
        let p = pool();
        let Ok(_busy) = p.busy.try_lock() else { return serial() };
        let helpers = ensure(p, (threads - 1).min(tasks - 1));
        if helpers == 0 {
            return serial();
        }
        let job = Job { f, tasks, panicked: AtomicBool::new(false), next: Line(AtomicUsize::new(0)), done: Line(AtomicUsize::new(0)) };
        unsafe { *p.job.get() = &job as *const Job<'_> as *const Job<'static> };
        p.want.store(helpers as u64, Release);
        let s = p.state.load(Relaxed);
        p.state.store((((s >> 32) + 1) << 32) | OPEN, SeqCst);
        if p.sleepers.load(SeqCst) > 0 {
            for h in p.handles[..p.workers.load(Acquire)].iter().filter_map(OnceLock::get) {
                h.unpark();
            }
        }
        drain(&job);
        while job.done.0.load(Acquire) < tasks {
            core::hint::spin_loop();
        }
        p.state.fetch_and(!OPEN, AcqRel);
        while p.state.load(Acquire) & REFS != 0 {
            core::hint::spin_loop();
        }
        unsafe { *p.job.get() = core::ptr::null() };
        if job.panicked.load(Relaxed) {
            panic!("a tile worker panicked");
        }
    }

    /// Workers currently started in this process.
    pub fn workers() -> usize {
        pool().workers.load(Acquire)
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use crate::{Decoder, Evt3Decoder};
    use alloc::vec::Vec;
    use unievent_core::{ClockEpoch, Geometry, Sink, Timestamp};

    struct Tiles<'a> {
        g: &'a TileGrid,
        acc: Vec<u64>,
        range: Option<(i64, i64)>,
    }

    impl Sink for Tiles<'_> {
        fn cd_vector(&mut self, x0: u16, y: u16, p: u8, t: Timestamp, mut mask: u32) {
            while mask != 0 {
                let x = x0 as u32 + mask.trailing_zeros();
                self.cd(x as u16, y, p, t);
                mask &= mask - 1;
            }
        }
        fn cd(&mut self, x: u16, y: u16, p: u8, t: Timestamp) {
            if self.range.is_some_and(|(a, b)| t < a || t >= b) {
                return;
            }
            let at = p as usize * self.g.tiles() + self.g.tile_of(x as u32, y as u32);
            self.acc[at] += 1;
        }
        fn trigger(&mut self, _: i64, _: u8, _: bool) {}
        fn others(&mut self, _: i64, _: u16, _: u32) {}
        fn clock_epoch(&mut self, _: ClockEpoch, _: i64) {}
        fn flush(&mut self) {}
    }

    fn decoded(g: &TileGrid, bytes: &[u8], range: Option<(i64, i64)>) -> Vec<u64> {
        let mut s = Tiles { g, acc: alloc::vec![0; 2 * g.tiles()], range };
        let mut d = Evt3Decoder::new(Geometry::new(g.width as u16, g.height as u16));
        d.decode(bytes, &mut s);
        d.finish(&mut s);
        s.acc
    }

    fn scanned(g: &TileGrid, bytes: &[u8]) -> Vec<u64> {
        let mut acc = alloc::vec![0; 2 * g.tiles()];
        tile_activity(g, bytes, false, &mut acc);
        acc
    }

    fn le(words: &[u16]) -> Vec<u8> {
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 33) as u32
        }
    }

    fn random_stream(seed: u64, width: u32, height: u32, n: usize) -> Vec<u16> {
        let mut r = Lcg(seed);
        let mut w = alloc::vec![0x3000u16 | 5, 0x2000 | 7, 0x8003];
        let mut high = 3u32;
        for _ in 0..n {
            match r.next() % 16 {
                0..=3 => w.push((0x2000 | (r.next() % (width + 8)) | (r.next() & 1) << 11) as u16),
                4..=5 => w.push((r.next() % (height + 4)) as u16),
                6 => w.push((0x3000 | (r.next() % width) | (r.next() & 1) << 11) as u16),
                7 => w.extend([(0x4000 | r.next() & 0xFFF) as u16, (0x4000 | r.next() & 0xFFF) as u16, (0x5000 | r.next() & 0xFF) as u16]),
                8 => w.push((0x4000 | r.next() & 0xFFF) as u16),
                9 => w.push((0x5000 | r.next() & 0xFF) as u16),
                10 => w.push((0x6000 | r.next() & 0xFFF) as u16),
                11 => {
                    high = (high + r.next() % 3) & 0xFFF;
                    w.push((0x8000 | high) as u16);
                }
                12 => w.push((0x1000 | r.next() % height) as u16),
                13 => w.extend([0xE00Au16, 0xF123, 0xF456, 0x7003]),
                14 => w.push((0xA000 | r.next() & 0xF01) as u16),
                _ => w.extend([(0x4000 | r.next() & 0xFFF) as u16, (0x5000 | r.next() & 0xFF) as u16]),
            }
        }
        w
    }

    #[test]
    fn evt3_tiles_match_the_decoder_on_edge_words() {
        let g = TileGrid::new(64, 48, 8).unwrap();
        let w = [
            0x2001u16, 0x8002, 0x0005, 0x2003, 0x2A07, 0x2008, 0x203F, 0x2040, 0x6123,
            0x3004, 0x4FFF, 0x4FFF, 0x50FF,
            0x3806, 0x4FFF,
            0x5081,
            0x300C, 0x4ABC, 0x5011,
            0x303E, 0x4FFF,
            0x0030, 0x2001, 0x3000, 0x4FFF,
            0x1004, 0x2002, 0x0007, 0x3020, 0x4001, 0x4002, 0x5003,
            0x8001, 0x2010, 0x8FF0, 0x8002, 0x2011,
            0xE00A, 0xF000, 0x2005, 0x4123,
        ];
        let bytes = le(&w);
        let want = decoded(&g, &bytes, None);
        assert_eq!(scanned(&g, &bytes), want);
        assert!(want.iter().sum::<u64>() > 40);
    }

    #[test]
    fn evt3_tiles_split_vectors_across_tile_borders() {
        let g = TileGrid::new(80, 16, 8).unwrap();
        for base in 0..48u16 {
            let w = [0x8001u16, 0x0003, 0x3000 | base, 0x4FFF, 0x4FFF, 0x50FF, 0x3800 | base, 0x4FFF, 0x5055];
            let bytes = le(&w);
            assert_eq!(scanned(&g, &bytes), decoded(&g, &bytes, None), "base {base}");
        }
        let fine = TileGrid::new(304, 240, 64).unwrap();
        for base in [0u16, 3, 100, 270, 272] {
            let w = [0x8001u16, 0x00EF, 0x3000 | base, 0x4FFF, 0x4FFF, 0x50FF];
            let bytes = le(&w);
            assert_eq!(scanned(&fine, &bytes), decoded(&fine, &bytes, None), "base {base}");
        }
    }

    #[test]
    fn evt3_tiles_match_the_decoder_on_random_streams() {
        for (seed, (width, height, grid)) in [(304, 240, 8), (1280, 720, 8), (640, 480, 16), (346, 260, 5), (1280, 720, 64)].into_iter().enumerate() {
            let g = TileGrid::new(width, height, grid).unwrap();
            let bytes = le(&random_stream(seed as u64 + 1, width, height, 40_000));
            let want = decoded(&g, &bytes, None);
            assert_eq!(scanned(&g, &bytes), want, "{width}x{height} grid {grid}");
            assert!(want.iter().sum::<u64>() > 10_000);
        }
    }

    #[test]
    fn evt3_tiles_timed_scan_matches_decoded_windows() {
        let g = TileGrid::new(640, 480, 8).unwrap();
        let bytes = le(&random_stream(99, 640, 480, 60_000));
        let mut marks = Vec::new();
        let mut st = TileState::default();
        let mut sink = alloc::vec![0; 2 * g.tiles()];
        scan::<false, _>(&g, &bytes, &mut st, 0, 0, &mut sink, &mut |at: usize, s: &TileState| marks.push((at, *s)));
        assert!(marks.len() > 100);
        for (k, (t0, t1)) in [(0i64, 5_000i64), (8_000, 40_000), (30_000, 30_001), (-5, i64::MAX)].into_iter().enumerate() {
            let want = decoded(&g, &bytes, Some((t0, t1)));
            let mut acc = alloc::vec![0; 2 * g.tiles()];
            let mut st = TileState::default();
            scan::<true, _>(&g, &bytes, &mut st, t0, t1, &mut acc, &mut NoMarks);
            assert_eq!(acc, want, "window {k}");
            let from = marks.iter().rev().find(|(_, s)| s.time() <= t0);
            if let Some((at, s)) = from {
                let mut acc = alloc::vec![0; 2 * g.tiles()];
                let mut st = *s;
                scan::<true, _>(&g, &bytes[*at..], &mut st, t0, t1, &mut acc, &mut NoMarks);
                assert_eq!(acc, want, "window {k} from a mark");
            }
        }
    }

    fn address_stream(seed: u64, width: u32, height: u32, n: usize) -> Vec<u16> {
        let mut r = Lcg(seed);
        let mut w = alloc::vec![0x8005u16, 0x0000];
        let mut high = 5u32;
        for k in 0..n {
            match r.next() % 64 {
                0 => {
                    high = (high + 1) & 0xFFF;
                    w.push((0x8000 | high) as u16);
                }
                1 => w.extend([(0x3000 | r.next() % (width - 40)) as u16, (0x4000 | r.next() & 0xFFF) as u16, (0x4000 | r.next() & 0xFFF) as u16, (0x5000 | r.next() & 0xFF) as u16]),
                2 => w.push((r.next() % (height + 3)) as u16),
                3..=9 => w.push((r.next() % height) as u16),
                10..=13 => w.push((0x6000 | r.next() & 0xFFF) as u16),
                14 if k % 7 == 0 => w.push(0x1000),
                _ => w.push((0x2000 | (r.next() % (width + 3)) | (r.next() & 1) << 11) as u16),
            }
        }
        w
    }

    #[test]
    fn evt3_tiles_wide_blocks_match_the_scalar_scan_and_the_decoder() {
        for (seed, (width, height, grid)) in [(1280, 720, 8), (304, 240, 8), (640, 480, 16), (346, 260, 5), (1280, 720, 1), (1280, 720, 32)].into_iter().enumerate() {
            let g = TileGrid::new(width, height, grid).unwrap();
            let words = address_stream(seed as u64 + 11, width, height, 200_000);
            for cut in [0usize, 1, 17, 31] {
                let bytes = le(&words[cut..]);
                let want = decoded(&g, &bytes, None);
                assert_eq!(scanned(&g, &bytes), want, "{width}x{height} grid {grid} cut {cut}");
                assert_eq!(scanned(&g.clone().without_wide(), &bytes), want);
                let mut a = alloc::vec![0; 2 * g.tiles()];
                let mut b = a.clone();
                let mut sa = TileState::mid_stream();
                let mut sb = sa;
                scan::<false, _>(&g, &bytes, &mut sa, 0, 0, &mut a, &mut NoMarks);
                scan::<false, _>(&g.clone().without_wide(), &bytes, &mut sb, 0, 0, &mut b, &mut NoMarks);
                assert_eq!((a, sa), (b, sb));
            }
        }
        #[cfg(all(target_arch = "x86_64", feature = "std"))]
        if std::is_x86_feature_detected!("avx512vbmi2") && std::is_x86_feature_detected!("avx512bw") {
            assert!(TileGrid::new(1280, 720, 8).unwrap().wide(), "WIDE_TILE_BLOCKS_MUST_RUN_WHERE_CPUID_REPORTS_AVX512_VBMI2");
        }
    }

    fn split_scan(g: &TileGrid, bytes: &[u8], regions: &[Region], t0: i64, t1: i64, pieces: usize) -> Vec<u64> {
        let mut tasks = Vec::new();
        plan(regions, pieces, 2, &mut tasks);
        let mut acc = alloc::vec![0; 2 * g.tiles()];
        let mut last = alloc::vec![0usize; regions.len()];
        for t in &tasks {
            let r = &regions[t.region];
            let rb = &bytes[r.at..r.at + r.len];
            let lo = if t.lo == 0 {
                0
            } else {
                match resolve(rb, 0, t.lo, r) {
                    Cut::At(j, _) => j,
                    Cut::Short => panic!("short"),
                }
            };
            assert!(lo >= last[t.region], "cuts must not go back");
            last[t.region] = lo;
            scan_task(g, bytes, r, t, t0, t1, &mut acc);
        }
        acc
    }

    #[test]
    fn evt3_tiles_parallel_splits_match_the_serial_scan() {
        for (seed, (width, height, grid)) in [(304, 240, 8), (1280, 720, 8), (640, 480, 16), (346, 260, 5), (1280, 720, 64)].into_iter().enumerate() {
            let g = TileGrid::new(width, height, grid).unwrap();
            for words in [random_stream(seed as u64 + 5, width, height, 30_000), address_stream(seed as u64 + 9, width, height, 60_000)] {
                for cut in [0usize, 1, 3] {
                    let bytes = le(&words[cut..]);
                    for mid in [false, true] {
                        let mut want = alloc::vec![0; 2 * g.tiles()];
                        tile_activity(&g.clone().without_wide(), &bytes, mid, &mut want);
                        let Some(r) = whole_region(&bytes, mid) else {
                            assert!(want.iter().all(|&v| v == 0));
                            continue;
                        };
                        for pieces in [2usize, 7, 61, 400] {
                            assert_eq!(split_scan(&g, &bytes, &[r], 0, 0, pieces), want, "{width}x{height} grid {grid} cut {cut} mid {mid} pieces {pieces}");
                        }
                        #[cfg(feature = "std")]
                        for threads in [2usize, 5, 16] {
                            let mut got = alloc::vec![0; 2 * g.tiles()];
                            scan_regions_parallel(&g, &bytes, &[r], 0, 0, &mut got, threads, 64);
                            assert_eq!(got, want, "threads {threads}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn evt3_tiles_resolve_reads_further_when_the_window_is_short() {
        let bytes = le(&address_stream(3, 640, 480, 20_000));
        for timed in [false, true] {
            let r = Region { at: 0, len: bytes.len(), state: TileState::mid_stream(), timed };
            for from in (2..bytes.len()).step_by(997) {
                let from = from & !1;
                let whole = resolve(&bytes, 0, from, &r);
                for (lo, hi) in [(from, (from + 64).min(bytes.len())), (from.saturating_sub(40) & !1, (from + 400).min(bytes.len())), (from, bytes.len())] {
                    match resolve(&bytes[lo..hi], lo, from, &r) {
                        Cut::Short => {}
                        c => assert_eq!(c, whole, "from {from} window {lo}..{hi}"),
                    }
                }
            }
        }
    }

    fn timed_parity(g: &TileGrid, bytes: &[u8], windows: &[(i64, i64)]) {
        let mut marks = Vec::new();
        let mut sink = alloc::vec![0; 2 * g.tiles()];
        scan::<false, _>(g, bytes, &mut TileState::default(), 0, 0, &mut sink, &mut |at: usize, s: &TileState| marks.push((at as u64, *s)));
        let marks: Vec<(u64, TileState)> = marks;
        let mut regions = Vec::new();
        for &(t0, t1) in windows {
            let want = decoded(g, bytes, Some((t0, t1)));
            window_regions(&marks, bytes.len() as u64, t0, t1, &mut regions);
            for pieces in [1usize, 3, 17, 300] {
                assert_eq!(split_scan(g, bytes, &regions, t0, t1, pieces), want, "window {t0}..{t1} pieces {pieces}");
                let (mut tasks, mut jobs) = (Vec::new(), Vec::new());
                plan_jobs(&regions, pieces, 2, &mut tasks, &mut jobs);
                assert!(jobs.len() - 1 <= pieces.max(1) && jobs.windows(2).all(|w| w[0] < w[1]) && *jobs.last().unwrap() == tasks.len());
                let mut got = alloc::vec![0; 2 * g.tiles()];
                for t in &tasks {
                    scan_task(g, bytes, &regions[t.region], t, t0, t1, &mut got);
                }
                assert_eq!(got, want, "window {t0}..{t1} jobs {pieces}");
            }
            #[cfg(feature = "std")]
            {
                let mut got = alloc::vec![0; 2 * g.tiles()];
                scan_regions_parallel(g, bytes, &regions, t0, t1, &mut got, 8, 64);
                assert_eq!(got, want, "window {t0}..{t1} parallel");
            }
        }
    }

    #[test]
    fn evt3_tiles_parallel_windows_match_the_decoder() {
        let g = TileGrid::new(640, 480, 8).unwrap();
        let bytes = le(&address_stream(42, 640, 480, 300_000));
        let mut marks = Vec::new();
        scan::<false, _>(&g, &bytes, &mut TileState::default(), 0, 0, &mut alloc::vec![0; 128], &mut |_: usize, s: &TileState| marks.push(s.time()));
        let (first, last) = (marks[0], *marks.last().unwrap());
        let mut w = alloc::vec![(first - 10, first + 5), (first, last), (last - 3, last + 9_000), (first + 1, first + 2)];
        for k in 0..12 {
            let t0 = first + (last - first) * k / 12 + 777;
            w.push((t0, t0 + 50_000));
            w.push((t0, t0 + 4096));
        }
        timed_parity(&g, &bytes, &w);
        let g16 = TileGrid::new(640, 480, 16).unwrap().without_wide();
        timed_parity(&g16, &bytes, &w[..8]);
    }

    #[test]
    fn evt3_tiles_timed_wide_blocks_match_the_scalar_scan() {
        for (width, height, grid) in [(1280u32, 720u32, 8usize), (640, 480, 16), (346, 260, 5)] {
            let g = TileGrid::new(width, height, grid).unwrap();
            let bytes = le(&address_stream(7, width, height, 120_000));
            for (t0, t1) in [(0i64, i64::MAX), (9_000, 20_000), (12_345, 12_346), (i64::MIN, 0)] {
                let mut a = alloc::vec![0; 2 * g.tiles()];
                let mut b = a.clone();
                scan::<true, _>(&g, &bytes, &mut TileState::default(), t0, t1, &mut a, &mut NoMarks);
                scan::<true, _>(&g.clone().without_wide(), &bytes, &mut TileState::default(), t0, t1, &mut b, &mut NoMarks);
                assert_eq!(a, b, "{width}x{height} window {t0}..{t1}");
                assert_eq!(a, decoded(&g, &bytes, Some((t0, t1))));
            }
        }
    }


    #[test]
    fn evt3_tiles_match_the_decoder_on_a_real_recording() {
        let (Ok(path), Ok(geometry)) = (std::env::var("OPENEVENT_TILES_REAL_EVT3"), std::env::var("OPENEVENT_TILES_REAL_GEOMETRY")) else {
            std::eprintln!("REAL_EVT3_SKIPPED");
            return;
        };
        let (w, h) = geometry.split_once('x').unwrap();
        let (width, height): (u32, u32) = (w.parse().unwrap(), h.parse().unwrap());
        let data = std::fs::read(&path).unwrap();
        let mut at = 0;
        while data.get(at) == Some(&b'%') {
            at += data[at..].iter().position(|&b| b == b'\n').unwrap() + 1;
        }
        let bytes = &data[at..at + ((data.len() - at).min(96 << 20) & !1)];
        for grid in [8, 16, 13] {
            let g = TileGrid::new(width, height, grid).unwrap();
            let want = decoded(&g, bytes, None);
            assert_eq!(scanned(&g, bytes), want, "grid {grid}");
            assert_eq!(scanned(&g.clone().without_wide(), bytes), want, "grid {grid} scalar");
            assert!(want.iter().sum::<u64>() > 1_000_000);
        }
        let g = TileGrid::new(width, height, 8).unwrap();
        let mut marks = alloc::vec::Vec::new();
        let mut acc = alloc::vec![0; 2 * g.tiles()];
        scan::<false, _>(&g, bytes, &mut TileState::default(), 0, 0, &mut acc, &mut |at: usize, s: &TileState| marks.push((at, *s)));
        let (first, last) = (marks[0].1.time(), marks[marks.len() - 1].1.time());
        for k in 0..6 {
            let t0 = first + (last - first) * k / 6;
            let t1 = t0 + 50_000;
            let want = decoded(&g, bytes, Some((t0, t1)));
            let (at, mut st) = *marks.iter().rev().find(|(_, s)| s.time() <= t0).unwrap();
            let mut got = alloc::vec![0; 2 * g.tiles()];
            scan::<true, _>(&g, &bytes[at..], &mut st, t0, t1, &mut got, &mut NoMarks);
            assert_eq!(got, want, "window {t0}");
        }
        let r = whole_region(bytes, false).unwrap();
        for grid in [8usize, 16] {
            let g = TileGrid::new(width, height, grid).unwrap();
            let want = decoded(&g, bytes, None);
            let mut tasks = alloc::vec::Vec::new();
            plan(&[r], 37, 4096, &mut tasks);
            let mut got = alloc::vec![0; 2 * g.tiles()];
            for t in &tasks {
                scan_task(&g, bytes, &r, t, 0, 0, &mut got);
            }
            assert_eq!(got, want, "split grid {grid}");
            #[cfg(feature = "std")]
            for threads in [4usize, 16] {
                let mut got = alloc::vec![0; 2 * g.tiles()];
                scan_regions_parallel(&g, bytes, &[r], 0, 0, &mut got, threads, 16 << 10);
                assert_eq!(got, want, "parallel grid {grid} threads {threads}");
            }
        }
        let marks64: alloc::vec::Vec<(u64, TileState)> = marks.iter().map(|&(a, s)| (a as u64, s)).collect();
        let mut regions = alloc::vec::Vec::new();
        for k in 0..24 {
            let t0 = first + (last - first) * k / 24 + 1_234;
            let t1 = t0 + 50_000;
            let want = decoded(&g, bytes, Some((t0, t1)));
            window_regions(&marks64, bytes.len() as u64, t0, t1, &mut regions);
            let mut got = alloc::vec![0; 2 * g.tiles()];
            for r in &regions {
                let mut tasks = alloc::vec::Vec::new();
                plan(core::slice::from_ref(r), 7, 4096, &mut tasks);
                for t in &tasks {
                    scan_task(&g, bytes, r, t, t0, t1, &mut got);
                }
            }
            assert_eq!(got, want, "split window {t0}");
            #[cfg(feature = "std")]
            {
                let mut got = alloc::vec![0; 2 * g.tiles()];
                scan_regions_parallel(&g, bytes, &regions, t0, t1, &mut got, 16, 16 << 10);
                assert_eq!(got, want, "parallel window {t0}");
            }
        }
        std::eprintln!("REAL_EVT3_PARITY {path} {} bytes", bytes.len());
    }

    #[test]
    fn evt3_tiles_state_round_trips() {
        let s = TileState { started: true, valid: true, has_vb: false, y: 719, vb: 0x9FF, high: 4095, low: 17, loops: 3, shift: 8192 };
        assert_eq!(TileState::from_words(&s.to_words()), s);
        assert!(TileGrid::new(1280, 720, 0).is_none());
        assert!(TileGrid::new(1280, 720, 65).is_none());
    }
}
