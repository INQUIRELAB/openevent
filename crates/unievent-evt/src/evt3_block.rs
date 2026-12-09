use core::arch::aarch64::*;
use core::hint::select_unpredictable as sel;

pub const SLACK: usize = 192;

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct State {
    pub y: u32,
    pub vb: u32,
    pub hvb: bool,
    pub t: u64,
    pub started: bool,
}

#[derive(Clone, Copy)]
pub struct Cols {
    pub x: *mut u16,
    pub y: *mut u16,
    pub p: *mut u8,
    pub t: *mut i64,
}

impl Cols {
    #[inline(always)]
    pub unsafe fn at(&self, n: usize) -> Cols {
        unsafe { Cols { x: self.x.add(n), y: self.y.add(n), p: self.p.add(n), t: self.t.add(n) } }
    }
}

struct Luts {
    comp: [[u8; 16]; 256],
    cnt: [u8; 256],
    bits: [[u8; 8]; 256],
}

const fn make_luts() -> Luts {
    let mut l = Luts { comp: [[0xFF; 16]; 256], cnt: [0; 256], bits: [[0; 8]; 256] };
    let mut m = 0;
    while m < 256 {
        let mut k = 0;
        let mut i = 0;
        while i < 8 {
            if m >> i & 1 == 1 {
                l.comp[m][2 * k] = 2 * i as u8;
                l.comp[m][2 * k + 1] = 2 * i as u8 + 1;
                l.bits[m][k] = i as u8;
                k += 1;
            }
            i += 1;
        }
        l.cnt[m] = k as u8;
        m += 1;
    }
    l
}

static LUTS: Luts = make_luts();

const CLS: [u8; 16] = [0x01, 0x40, 0x02, 0x40, 0x40, 0x40, 0x04, 0x40, 0x80, 0x40, 0x40, 0x40, 0x40, 0x40, 0x08, 0x40];
const IOTA12: [u16; 8] = [1 << 12, 2 << 12, 3 << 12, 4 << 12, 5 << 12, 6 << 12, 7 << 12, 8 << 12];
const LANEBIT: [u16; 8] = [1, 2, 4, 8, 16, 32, 64, 128];
const SPECIAL: u32 = !(1 << 0x0 | 1 << 0x2 | 1 << 0x3 | 1 << 0x6) & 0xFFFF;
const INVALID_Y: u32 = 0xFFF;

#[inline(always)]
unsafe fn group(o: Cols, n: usize, m: u32, vb: u32, y: u32, t: u64) -> usize {
    unsafe {
        let total = m.count_ones() as usize;
        let yv = vdupq_n_u16(y as u16);
        let pv = vdup_n_u8((vb >> 11 & 1) as u8);
        let tv = vdupq_n_u64(t);
        let base = (vb & 0xF7FF) as u16;
        if total <= 4 {
            vst1q_u16(o.y.add(n), yv);
            vst1_u8(o.p.add(n), pv);
            let tp = o.t.add(n) as *mut u64;
            vst1q_u64(tp, tv);
            vst1q_u64(tp.add(2), tv);
            let mut mm = m;
            let mut k = 0;
            while k < 4 {
                *o.x.add(n + k) = base.wrapping_add(mm.trailing_zeros() as u16);
                mm &= mm.wrapping_sub(1);
                k += 1;
            }
            return n + total;
        }
        let mut j = 0;
        loop {
            vst1q_u16(o.y.add(n + j), yv);
            vst1_u8(o.p.add(n + j), pv);
            let tp = o.t.add(n + j) as *mut u64;
            vst1q_u64(tp, tv);
            vst1q_u64(tp.add(2), tv);
            vst1q_u64(tp.add(4), tv);
            vst1q_u64(tp.add(6), tv);
            j += 8;
            if j >= total {
                break;
            }
        }
        let mut n = n;
        let mut k = 0;
        while k < 4 {
            let b = (m >> (8 * k) & 0xFF) as usize;
            let xv = vaddq_u16(vmovl_u8(vld1_u8(LUTS.bits[b].as_ptr())), vdupq_n_u16(base.wrapping_add(8 * k as u16)));
            vst1q_u16(o.x.add(n), xv);
            n += LUTS.cnt[b] as usize;
            k += 1;
        }
        n
    }
}

pub unsafe fn decode(w: &[u16], pos: &mut usize, s: &mut State, o: Cols, cap: usize, width: u32, height: u32) -> usize {
    unsafe { decode_with(w, pos, s, o, cap, width, height, &mut |_, _| {}) }
}

#[inline(always)]
pub unsafe fn decode_with<F: FnMut(u32, u32)>(w: &[u16], pos: &mut usize, s: &mut State, o: Cols, cap: usize, width: u32, height: u32, on_high: &mut F) -> usize {
    let nw = w.len();
    let wp = w.as_ptr();
    let mut p = *pos;
    let mut n = 0usize;
    if !s.started {
        while p < nw && w[p] >> 12 != 8 {
            p += 1;
        }
        if p >= nw {
            *pos = nw;
            return 0;
        }
        let mut t = (w[p] & 0xFFF) as u64;
        t = t.saturating_sub(1);
        s.t = t << 12;
        s.started = true;
        s.y = INVALID_Y;
    }
    let (mut y, mut vb, mut hvb, mut t) = (s.y, s.vb, s.hvb, s.t);
    let mut slow_len = 8usize;
    unsafe {
        let cls_t = vld1q_u8(CLS.as_ptr());
        let iota = vld1q_u16(IOTA12.as_ptr());
        let lanebit = vld1q_u16(LANEBIT.as_ptr());
        let k0fff = vdupq_n_u16(0x0FFF);
        let k7ff = vdupq_n_u16(0x07FF);
        let hv = vdupq_n_u16(height as u16);
        let zero = vdupq_n_u16(0);
        let one = vdupq_n_u16(1);
        let two = vdupq_n_u16(2);
        let four = vdupq_n_u16(4);
        let badm = vdup_n_u8(0xC0);
        let thm = vdup_n_u8(0x80);
        while n + SLACK <= cap && p < nw {
            if p + 12 <= nw {
                let start = p;
                let mut ycv = vdupq_n_u16(y as u16);
                let mut tcv = vdupq_n_u16((t & 0xFFF) as u16);
                let thv = vdupq_n_u16(0x8000 | (t >> 12 & 0xFFF) as u16);
                let th64 = vdupq_n_u64(t & !0xFFF);
                while p + 12 <= nw && n + SLACK <= cap {
                    let v = vld1q_u16(wp.add(p));
                    let cls = vqtbl1_u8(cls_t, vmovn_u16(vshrq_n_u16::<12>(v)));
                    let same = vmovn_u16(vceqq_u16(v, thv));
                    let bad = vbic_u8(vand_u8(cls, badm), vand_u8(same, thm));
                    if vget_lane_u64::<0>(vreinterpret_u64_u8(bad)) != 0 {
                        break;
                    }
                    let c = vandq_u16(v, k0fff);
                    let c16 = vmovl_u8(cls);
                    let is_y = vtstq_u16(c16, one);
                    let is_x = vtstq_u16(c16, two);
                    let is_tl = vtstq_u16(c16, four);
                    let ci = vorrq_u16(c, iota);
                    let mut ky = vandq_u16(is_y, ci);
                    let mut kt = vandq_u16(is_tl, ci);
                    ky = vmaxq_u16(ky, vextq_u16::<7>(zero, ky));
                    kt = vmaxq_u16(kt, vextq_u16::<7>(zero, kt));
                    ky = vmaxq_u16(ky, vextq_u16::<6>(zero, ky));
                    kt = vmaxq_u16(kt, vextq_u16::<6>(zero, kt));
                    ky = vmaxq_u16(ky, vextq_u16::<4>(zero, ky));
                    kt = vmaxq_u16(kt, vextq_u16::<4>(zero, kt));
                    let y_at = vandq_u16(vmaxq_u16(ky, ycv), k0fff);
                    let tl_at = vandq_u16(vmaxq_u16(kt, tcv), k0fff);
                    ycv = vandq_u16(vmaxq_u16(vdupq_laneq_u16::<7>(ky), ycv), k0fff);
                    tcv = vandq_u16(vmaxq_u16(vdupq_laneq_u16::<7>(kt), tcv), k0fff);
                    let xm = vandq_u16(is_x, vcltq_u16(y_at, hv));
                    let m = vaddvq_u16(vandq_u16(xm, lanebit)) as usize;
                    let sh = vld1q_u8(LUTS.comp.get_unchecked(m).as_ptr());
                    let cc = vreinterpretq_u16_u8(vqtbl1q_u8(vreinterpretq_u8_u16(c), sh));
                    let yc = vreinterpretq_u16_u8(vqtbl1q_u8(vreinterpretq_u8_u16(y_at), sh));
                    let tc = vreinterpretq_u16_u8(vqtbl1q_u8(vreinterpretq_u8_u16(tl_at), sh));
                    vst1q_u16(o.x.add(n), vandq_u16(cc, k7ff));
                    vst1q_u16(o.y.add(n), yc);
                    vst1_u8(o.p.add(n), vmovn_u16(vshrq_n_u16::<11>(cc)));
                    let t0 = vmovl_u16(vget_low_u16(tc));
                    let t1 = vmovl_high_u16(tc);
                    let tp = o.t.add(n) as *mut u64;
                    vst1q_u64(tp, vaddw_u32(th64, vget_low_u32(t0)));
                    vst1q_u64(tp.add(2), vaddw_high_u32(th64, t0));
                    vst1q_u64(tp.add(4), vaddw_u32(th64, vget_low_u32(t1)));
                    vst1q_u64(tp.add(6), vaddw_high_u32(th64, t1));
                    n += *LUTS.cnt.get_unchecked(m) as usize;
                    p += 8;
                }
                if p != start {
                    y = vgetq_lane_u16::<0>(ycv) as u32;
                    t = (t & !0xFFF) | vgetq_lane_u16::<0>(tcv) as u64;
                    slow_len = 8;
                    if *wp.add(p - 1) >> 12 == 0xE && p < nw && *wp.add(p) >> 12 == 0xF {
                        if p + 3 > nw {
                            p = nw;
                            break;
                        }
                        p += 3;
                    }
                } else {
                    slow_len = (slow_len * 2).min(64);
                }
            }
            let stop = (p + slow_len).min(nw);
            while p < stop && n + 48 <= cap {
                let v = *wp.add(p) as u32;
                let ty = v >> 12;
                let c = v & 0xFFF;
                if SPECIAL >> ty & 1 != 0 {
                    match ty {
                        4 => {
                            if p + 3 > nw {
                                p = nw;
                                break;
                            }
                            if y < height {
                                if hvb && (vb & 0xF7FF) + 32 <= width {
                                    let m = c | ((*wp.add(p + 1) & 0xFFF) as u32) << 12 | ((*wp.add(p + 2) & 0xFF) as u32) << 24;
                                    n = group(o, n, m, vb, y, t);
                                } else {
                                    hvb = false;
                                }
                                vb = vb.wrapping_add(32);
                            }
                            p += 3;
                        }
                        8 => {
                            let hi = t >> 12 & 0xFFF;
                            let c64 = c as u64;
                            if hi != c64 {
                                on_high(hi as u32, c);
                            }
                            let lp = (t >> 24) + (hi >= 2048 + c64) as u64;
                            let lo = if hi == c64 { t & 0xFFF } else { 0 };
                            t = lp << 24 | c64 << 12 | lo;
                            p += 1;
                        }
                        0xE => {
                            if p + 1 < nw && *wp.add(p + 1) >> 12 == 0xF {
                                if p + 4 > nw {
                                    p = nw;
                                    break;
                                }
                                p += 4;
                            } else {
                                p += 1;
                            }
                        }
                        1 => {
                            y = INVALID_Y;
                            p += 1;
                        }
                        _ => p += 1,
                    }
                    continue;
                }
                *o.x.add(n) = (c & 0x7FF) as u16;
                *o.y.add(n) = y as u16;
                *o.p.add(n) = (c >> 11) as u8;
                *o.t.add(n) = t as i64;
                n += ((ty == 2) & (y < height)) as usize;
                y = sel(ty == 0, c, y);
                vb = sel(ty == 3, c, vb);
                hvb |= ty == 3;
                t = sel(ty == 6, (t & !0xFFF) | c as u64, t);
                p += 1;
            }
        }
    }
    *s = State { y, vb, hvb, t, started: s.started };
    *pos = p;
    n
}

#[cfg(feature = "std")]
pub mod par {
    use super::{decode, Cols, State, INVALID_Y, SLACK};
    use core::arch::aarch64::*;
    use std::vec;
    use std::vec::Vec;

    const CHUNK: usize = 4096;
    const BACK: usize = 1 << 16;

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

        fn fill(&mut self, w: &[u16], pos: &mut usize, end: usize, s: &mut State, width: u32, height: u32) {
            let ww = &w[..end];
            while *pos < end {
                let k = self.x.len();
                self.x.reserve(CHUNK + SLACK);
                self.y.reserve(CHUNK + SLACK);
                self.p.reserve(CHUNK + SLACK);
                self.t.reserve(CHUNK + SLACK);
                unsafe {
                    let o = Cols { x: self.x.as_mut_ptr().add(k), y: self.y.as_mut_ptr().add(k), p: self.p.as_mut_ptr().add(k), t: self.t.as_mut_ptr().add(k) };
                    let got = decode(ww, pos, s, o, CHUNK + SLACK, width, height);
                    self.x.set_len(k + got);
                    self.y.set_len(k + got);
                    self.p.set_len(k + got);
                    self.t.set_len(k + got);
                }
            }
        }

        fn splice_prefix(&mut self, prefix: Columns, cut: usize) {
            let mut x = prefix.x;
            let mut y = prefix.y;
            let mut p = prefix.p;
            let mut t = prefix.t;
            x.extend_from_slice(&self.x[cut..]);
            y.extend_from_slice(&self.y[cut..]);
            p.extend_from_slice(&self.p[cut..]);
            t.extend_from_slice(&self.t[cut..]);
            *self = Columns { x, y, p, t };
        }
    }

    #[derive(Clone, Copy)]
    struct Part {
        lo: usize,
        hi: usize,
        y: u32,
        vb: u32,
        hvb: bool,
        prev_high: u64,
    }

    fn prev_th(w: &[u16], q: usize) -> Option<u16> {
        w[q.saturating_sub(BACK)..q].iter().rev().find(|&&v| v >> 12 == 8).map(|v| v & 0xFFF)
    }

    fn cut_ok(w: &[u16], q: usize) -> bool {
        w[q] >> 12 == 8 && ![4u16, 0xE].contains(&(w[q - 1] >> 12)) && ![4u16, 0xE].contains(&(w[q - 2] >> 12)) && w[q - 3] >> 12 != 0xE && prev_th(w, q).is_some_and(|h| h != w[q] & 0xFFF)
    }

    fn plan(w: &[u16], parts: usize, width: u32) -> Vec<Part> {
        let mut cuts = vec![0usize];
        for k in 1..parts {
            let mut q = (w.len() * k / parts).max(cuts[cuts.len() - 1] + 4);
            while q < w.len() && !cut_ok(w, q) {
                q += 1;
            }
            if q >= w.len() {
                break;
            }
            cuts.push(q);
        }
        cuts.push(w.len());
        cuts.windows(2)
            .map(|c| {
                let (lo, hi) = (c[0], c[1]);
                let back = &w[lo.saturating_sub(BACK)..lo];
                let y = match back.iter().rev().find(|&&v| v >> 12 <= 1) {
                    Some(&v) if v >> 12 == 0 => (v & 0xFFF) as u32,
                    _ => INVALID_Y,
                };
                let (mut vb, mut hvb) = (0u32, false);
                if let Some(k) = back.iter().rposition(|&v| v >> 12 == 3) {
                    vb = (back[k] & 0xFFF) as u32;
                    hvb = true;
                    let mut j = k + 1;
                    while j < back.len() {
                        if back[j] >> 12 == 4 {
                            if hvb && (vb & 0xF7FF) + 32 > width {
                                hvb = false;
                            }
                            vb = vb.wrapping_add(32);
                            j += 3;
                        } else {
                            j += 1;
                        }
                    }
                }
                let prev_high = if lo > 0 { prev_th(w, lo).unwrap_or(0) as u64 } else { 0 };
                Part { lo, hi, y, vb, hvb, prev_high }
            })
            .collect()
    }

    fn unit_start(w: &[u16], lo: usize, j: usize) -> bool {
        (1..=3).all(|k| j < lo + k || (w[j - k] >> 12 != 0xE && (k == 3 || w[j - k] >> 12 != 4)))
    }

    fn fix_scan(w: &[u16], lo: usize, hi: usize) -> (usize, bool) {
        let mut p = lo;
        let mut seen4 = false;
        loop {
            unsafe {
                let (three, four) = (vdupq_n_u16(3), vdupq_n_u16(4));
                while p + 8 <= hi {
                    let ty = vshrq_n_u16::<12>(vld1q_u16(w.as_ptr().add(p)));
                    let m = if seen4 { vceqq_u16(ty, three) } else { vorrq_u16(vceqq_u16(ty, three), vceqq_u16(ty, four)) };
                    if vmaxvq_u16(m) != 0 {
                        break;
                    }
                    p += 8;
                }
            }
            if p >= hi {
                return (hi, seen4);
            }
            let end = (p + 8).min(hi);
            while p < end {
                let ty = w[p] >> 12;
                seen4 |= ty == 4;
                if ty == 3 && unit_start(w, lo, p) {
                    return (p, seen4);
                }
                p += 1;
            }
        }
    }

    struct Scan {
        first: Option<u16>,
        last: Option<u16>,
        wraps: u64,
        mid: usize,
        seen4: bool,
    }

    fn th_scan(w: &[u16], lo: usize, hi: usize) -> Scan {
        let (mid, seen4) = fix_scan(w, lo, hi);
        let (mut first, mut last, mut wraps) = (None, None::<u16>, 0u64);
        let mut step = |x: u16| {
            if x >> 12 == 8 {
                let c = x & 0xFFF;
                if let Some(l) = last {
                    wraps += (l >= 2048 + c) as u64;
                } else {
                    first = Some(c);
                }
                last = Some(c);
            }
        };
        let mut p = lo;
        unsafe {
            let eight = vdupq_n_u16(8);
            while p + 8 <= hi {
                if vmaxvq_u16(vceqq_u16(vshrq_n_u16::<12>(vld1q_u16(w.as_ptr().add(p))), eight)) != 0 {
                    w[p..p + 8].iter().for_each(|&x| step(x));
                }
                p += 8;
            }
        }
        w[p..hi].iter().for_each(|&x| step(x));
        Scan { first, last, wraps, mid, seen4 }
    }

    struct Out {
        cols: Columns,
        s: State,
        pos: usize,
        n1: usize,
    }

    fn run_part(w: &[u16], lo: usize, mid: usize, hi: usize, entry: State, width: u32, height: u32) -> Out {
        let mut cols = Columns::default();
        let (mut s, mut pos) = (entry, lo);
        cols.fill(w, &mut pos, mid, &mut s, width, height);
        let n1 = cols.len();
        cols.fill(w, &mut pos, hi, &mut s, width, height);
        Out { cols, s, pos, n1 }
    }

    pub fn decode_parallel(w: &[u16], threads: usize, width: u32, height: u32) -> Vec<Columns> {
        let parts = plan(w, threads.max(1), width);
        if parts.len() == 1 {
            return vec![run_part(w, 0, 0, w.len(), State::default(), width, height).cols];
        }
        let t = parts.len();
        let scans: Vec<Scan> = std::thread::scope(|sc| {
            let hs: Vec<_> = parts.iter().map(|&pt| sc.spawn(move || th_scan(w, pt.lo, pt.hi))).collect();
            hs.into_iter().map(|j| j.join().unwrap()).collect()
        });
        let mut entries = vec![State::default(); t];
        let (mut run, mut prev) = (0u64, None::<u16>);
        for i in 0..t {
            if i > 0 {
                let pt = parts[i];
                let high = prev.map(|v| v as u64).unwrap_or(pt.prev_high);
                entries[i] = State { y: pt.y, vb: pt.vb, hvb: pt.hvb, t: run << 24 | high << 12, started: true };
            }
            let sc = &scans[i];
            if let (Some(pv), Some(f)) = (prev, sc.first) {
                run += (pv >= 2048 + f) as u64;
            }
            run += sc.wraps;
            if sc.last.is_some() {
                prev = sc.last;
            }
        }
        let mut outs: Vec<Out> = std::thread::scope(|sc| {
            let hs: Vec<_> = parts.iter().zip(&entries).zip(&scans).map(|((&pt, &e), s)| {
                let mid = s.mid;
                sc.spawn(move || run_part(w, pt.lo, mid, pt.hi, e, width, height))
            }).collect();
            hs.into_iter().map(|j| j.join().unwrap()).collect()
        });
        let mut f = outs[0].s;
        for i in 0..t - 1 {
            let (pt, e) = (parts[i + 1], entries[i + 1]);
            let (mid, seen4) = (scans[i + 1].mid, scans[i + 1].seen4);
            let cut_c = (w[pt.lo] & 0xFFF) as u64;
            let base = outs[i].pos == parts[i].hi && f.started && f.y == e.y && f.t >> 12 == e.t >> 12 && (f.t >> 12 & 0xFFF) != cut_c;
            if !base {
                outs[i + 1] = run_part(w, pt.lo, pt.lo, pt.hi, f, width, height);
                f = outs[i + 1].s;
                continue;
            }
            let (tv, th) = (f.vb, f.hvb);
            if (f.vb != e.vb || f.hvb != e.hvb) && seen4 {
                let r = run_part(w, pt.lo, mid, mid, f, width, height);
                let o = &mut outs[i + 1];
                let cut = o.n1;
                o.cols.splice_prefix(r.cols, cut);
                if mid == pt.hi {
                    o.s = r.s;
                }
            }
            f = outs[i + 1].s;
            if mid == pt.hi && !seen4 {
                f.vb = tv;
                f.hvb = th;
            }
        }
        outs.into_iter().map(|o| o.cols).collect()
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use std::vec;
    use std::vec::Vec;

    fn reference(w: &[u16], width: u32, height: u32) -> Vec<(u16, u16, u8, i64)> {
        let mut out = Vec::new();
        let mut p = 0;
        while p < w.len() && w[p] >> 12 != 8 {
            p += 1;
        }
        if p >= w.len() {
            return out;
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
                        out.push(((c & 0x7FF) as u16, st[0] as u16, (c >> 11) as u8, ts));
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
                                    out.push(((base as u16).wrapping_add(b), st[0] as u16, (st[3] >> 11 & 1) as u8, ts));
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
        out
    }

    fn run(w: &[u16], cap: usize) -> Vec<(u16, u16, u8, i64)> {
        let mut out = Vec::new();
        let (mut x, mut y, mut p, mut t) = (vec![0u16; cap], vec![0u16; cap], vec![0u8; cap], vec![0i64; cap]);
        let o = Cols { x: x.as_mut_ptr(), y: y.as_mut_ptr(), p: p.as_mut_ptr(), t: t.as_mut_ptr() };
        let mut s = State::default();
        let mut pos = 0;
        while pos < w.len() {
            let k = unsafe { decode(w, &mut pos, &mut s, o, cap, 1280, 720) };
            for i in 0..k {
                out.push((x[i], y[i], p[i], t[i]));
            }
        }
        out
    }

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

    #[test]
    fn decode_matches_reference_on_random_streams() {
        for seed in 1..400u64 {
            for mix in [0u32, 3, 10, 30] {
                let w = stream(seed * 7919, 3000 + (seed as usize % 97), mix);
                assert_eq!(run(&w, 4096), reference(&w, 1280, 720), "seed {seed} mix {mix}");
                assert_eq!(run(&w, SLACK + 1), reference(&w, 1280, 720), "small cap seed {seed} mix {mix}");
            }
        }
    }

    #[test]
    fn decode_with_reports_every_time_high_change() {
        for seed in 1..200u64 {
            let w = stream(seed * 6151, 20000, 10);
            let (mut pos, e) = crate::evt3_exact::start(&w).unwrap();
            let mut s = State { y: e.y, vb: e.vb, hvb: e.hvb, t: e.t, started: true };
            let cap = 4096;
            let (mut x, mut y, mut p, mut t) = (vec![0u16; cap], vec![0u16; cap], vec![0u8; cap], vec![0i64; cap]);
            let o = Cols { x: x.as_mut_ptr(), y: y.as_mut_ptr(), p: p.as_mut_ptr(), t: t.as_mut_ptr() };
            let mut pairs = Vec::new();
            while pos < w.len() {
                unsafe { decode_with(&w, &mut pos, &mut s, o, cap, 1280, 720, &mut |a, c| pairs.push((a, c))) };
            }
            let want = crate::evt3_exact::plan(&w, &[], 1280, 720).unwrap().clock;
            assert_eq!(pairs.len() as u64, want.changes, "seed {seed}");
            assert!(pairs.iter().all(|&(a, c)| a != c));
            assert!(pairs.windows(2).all(|q| q[0].1 == q[1].0));
        }
    }

    #[test]
    fn decode_keeps_writes_inside_cap_on_dense_groups() {
        let mut w = vec![0x8000 | 3, 0x6000 | 1, 100];
        for i in 0..4000u16 {
            if i % 50 == 0 {
                w.push(0x3000 | 64 | (i & 1) << 11);
            }
            w.extend_from_slice(&[0x4FFF, 0x4FFF, 0x50FF]);
        }
        let cap = SLACK + 1;
        let mut want = reference(&w, 1280, 720);
        let mut got = Vec::new();
        let (mut x, mut y, mut p, mut t) = (vec![0xABu16; cap + 2048], vec![0u16; cap + 2048], vec![0u8; cap + 2048], vec![0i64; cap + 2048]);
        let o = Cols { x: x.as_mut_ptr(), y: y.as_mut_ptr(), p: p.as_mut_ptr(), t: t.as_mut_ptr() };
        let (mut s, mut pos) = (State::default(), 0);
        while pos < w.len() {
            x[cap..].fill(0xABCD);
            let k = unsafe { decode(&w, &mut pos, &mut s, o, cap, 1280, 720) };
            assert!(k <= cap);
            assert!(x[cap..].iter().all(|&v| v == 0xABCD));
            got.extend((0..k).map(|i| (x[i], y[i], p[i], t[i])));
        }
        assert!(want.len() > 10 * cap);
        assert_eq!(got, std::mem::take(&mut want));
    }

    #[test]
    fn decode_matches_reference_on_regular_pairs() {
        let mut w = vec![0x8000 | 3, 0x6000 | 10];
        for i in 0..5000u16 {
            w.push(i % 700);
            w.push(0x2000 | (i * 7) % 1280 | (i & 1) << 11);
            if i % 9 == 0 {
                w.push(0x6000 | i & 0xFFF);
            }
            if i % 31 == 0 {
                w.push(0x8000 | 3 + i / 1000);
            }
            if i % 13 == 0 {
                w.push(0xE000);
            }
        }
        assert_eq!(run(&w, 4096), reference(&w, 1280, 720));
    }

    #[cfg(feature = "std")]
    fn flat(cols: &[par::Columns]) -> Vec<(u16, u16, u8, i64)> {
        cols.iter().flat_map(|c| (0..c.len()).map(move |i| (c.x[i], c.y[i], c.p[i], c.t[i]))).collect()
    }

    #[cfg(feature = "std")]
    #[test]
    fn decode_parallel_matches_reference_on_random_streams() {
        for seed in 1..40u64 {
            for mix in [0u32, 10, 30] {
                let w = stream(seed * 104729, 20000 + seed as usize * 37, mix);
                let want = reference(&w, 1280, 720);
                for threads in [1usize, 2, 3, 6, 9] {
                    assert_eq!(flat(&par::decode_parallel(&w, threads, 1280, 720)), want, "seed {seed} mix {mix} threads {threads}");
                }
            }
        }
    }

    #[cfg(feature = "std")]
    #[test]
    fn decode_parallel_matches_reference_when_vector_base_is_far_back() {
        let mut w = vec![0x8000 | 1, 0x3000 | 0x1A0 | 0x800, 100];
        let mut hi = 1u16;
        let mut tick = |w: &mut Vec<u16>, i: usize| {
            if i % 512 == 0 {
                hi = (hi + 1) & 0xFFF;
                w.push(0x8000 | hi);
            }
        };
        for i in 0..100_000usize {
            tick(&mut w, i);
            w.push((i % 700) as u16);
            w.push(0x2000 | (i * 7 % 1280) as u16);
        }
        for i in 0..10_000usize {
            tick(&mut w, i);
            w.push((i % 700) as u16);
            w.extend_from_slice(&[0x4000 | (i as u16 & 0xFFF), 0x4123, 0x5011]);
        }
        for i in 0..10_000usize {
            tick(&mut w, i);
            if i % 5 == 0 {
                w.push(0x3000 | (i % 1200) as u16);
            }
            w.extend_from_slice(&[0x4000 | (i as u16 & 0xFFF), 0x4321, 0x5022, (i % 700) as u16]);
        }
        let want = reference(&w, 1280, 720);
        for threads in [2usize, 4, 6, 8, 16] {
            assert_eq!(flat(&par::decode_parallel(&w, threads, 1280, 720)), want, "threads {threads}");
        }
    }
}
