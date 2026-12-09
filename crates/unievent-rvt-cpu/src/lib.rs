use std::thread;

const BAD: u32 = 0x8000_0000;
const NONE: i64 = i64::MIN;
const NOROW: u32 = 0x4000_0000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Evt3,
    Dat,
}

#[derive(Clone, Copy, Debug)]
pub struct Params {
    pub sensor_height: u32,
    pub sensor_width: u32,
    pub height: u32,
    pub width: u32,
    pub downsample: u32,
    pub bins: u32,
    pub cutoff: u32,
    pub closed: bool,
    pub window_us: i64,
}

impl Params {
    pub fn rvt(sensor_height: u32, sensor_width: u32, downsample: u32, closed: bool) -> Params {
        let f = downsample.max(1);
        Params { sensor_height, sensor_width, height: sensor_height.div_ceil(f), width: sensor_width.div_ceil(f), downsample: f, bins: 10, cutoff: 10, closed, window_us: 50_000 }
    }

    pub fn window_bytes(&self) -> usize {
        2 * self.bins as usize * self.height as usize * self.width as usize
    }

    fn check(&self) -> Result<(), String> {
        if !(1..=255).contains(&self.bins) || self.cutoff > 255 || self.window_us <= 0 || self.window_us >= 1 << 31 || self.downsample == 0 || self.height == 0 || self.width == 0 {
            return Err("bad RVT parameters".into());
        }
        if self.window_bytes() > u32::MAX as usize / 2 {
            return Err("one window must hold under 2^31 cells".into());
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fallback {
    NoTimeHigh,
    TimeHighOrder,
    OutsideGeometry,
    Unsorted,
}

impl Fallback {
    pub fn as_str(self) -> &'static str {
        match self {
            Fallback::NoTimeHigh => "no TIME_HIGH word",
            Fallback::TimeHighOrder => "TIME_HIGH goes back without a wrap",
            Fallback::OutsideGeometry => "an event lies outside the geometry",
            Fallback::Unsorted => "timestamps go back",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Plan {
    Windows { windows: u64, events: u64 },
    Fallback(Fallback),
}

pub fn packed_kind(path: &str, head: &[u8]) -> Option<(Format, usize)> {
    if !(path.ends_with(".dat") || path.ends_with(".raw")) {
        return None;
    }
    let mut pos = 0;
    let mut text = Vec::new();
    while pos < head.len() && head[pos] == b'%' {
        let e = pos + head[pos..].iter().position(|&c| c == b'\n')?;
        if !text.is_empty() {
            text.push(b'\n');
        }
        text.extend(head[pos..e].iter().map(|c| c.to_ascii_lowercase()));
        pos = e + 1;
    }
    if path.ends_with(".dat") {
        if pos + 2 > head.len() || head[pos + 1] != 8 || (head[pos] != 0 && head[pos] != 0x0C) {
            return None;
        }
        return Some((Format::Dat, pos + 2));
    }
    let has = |n: &[u8]| text.windows(n.len()).any(|w| w == n);
    if has(b"evt3") || has(b"evt 3.0") {
        return Some((Format::Evt3, pos));
    }
    None
}

struct Geo {
    bins: usize,
    plane: usize,
    cell: usize,
    cutoff: u8,
    closed: bool,
    l: i64,
    h: u32,
    w: u32,
    pol: u32,
    xm: Vec<u32>,
    ym: Vec<u32>,
    xmp: Vec<u32>,
    yr: Vec<u32>,
    dm: u32,
    ho: u32,
    wo: u32,
}

impl Geo {
    fn new(p: &Params) -> Geo {
        let (f, wo, ho) = (p.downsample, p.width, p.height);
        let xm: Vec<u32> = (0..1u32 << 14).map(|x| if x / f < wo { x / f } else { BAD }).collect();
        let ym: Vec<u32> = (0..1u32 << 14).map(|y| if y / f < ho { (y / f) * wo } else { BAD }).collect();
        let plane = (ho * wo) as usize;
        let pol = plane as u32;
        let xmp = (0..1u32 << 12).map(|c| { let x: u32 = xm[(c & 0x7FF) as usize]; if x == BAD { BAD } else { x + (c >> 11) * pol } }).collect();
        let yr = (0..1u32 << 12).map(|c| if c >= p.sensor_height { NOROW } else { ym[c as usize] }).collect();
        Geo { bins: p.bins as usize, plane, cell: 2 * p.bins as usize * plane, cutoff: p.cutoff as u8, closed: p.closed, l: p.window_us, h: p.sensor_height, w: p.sensor_width, pol, xm, ym, xmp, yr, dm: if f < 256 { (1u32 << 20).div_ceil(f) } else { 0 }, ho, wo }
    }

    fn start(&self, w: i64) -> i64 {
        w * self.l - self.closed as i64
    }
}

#[derive(Clone, Copy)]
struct Out(*mut u8, u64);
unsafe impl Send for Out {}
unsafe impl Sync for Out {}

impl Out {
    fn at(&self, k: usize) -> *mut u8 {
        unsafe { self.0.add(k) }
    }
}


struct Scratch {
    buf: Vec<u8>,
    cl: Vec<u32>,
}

thread_local! {
    static BYTES: std::cell::RefCell<Vec<Vec<u8>>> = const { std::cell::RefCell::new(Vec::new()) };
    static WORDS: std::cell::RefCell<Vec<Vec<u64>>> = const { std::cell::RefCell::new(Vec::new()) };
}

impl Scratch {
    fn new(cell: usize) -> Scratch {
        let buf = BYTES.with(|p| {
            let mut p = p.borrow_mut();
            match p.iter().position(|b| b.len() == cell) {
                Some(i) => p.swap_remove(i),
                None => vec![0u8; cell],
            }
        });
        Scratch { buf, cl: Vec::new() }
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let b = std::mem::take(&mut self.buf);
        BYTES.with(|p| {
            let mut p = p.borrow_mut();
            if p.len() < 4 {
                p.push(b);
            }
        });
    }
}

fn take_words() -> Vec<u64> {
    WORDS.with(|p| p.borrow_mut().pop()).unwrap_or_else(|| Vec::with_capacity(1 << 16))
}

fn give_words(mut v: Vec<u64>) {
    if v.capacity() >= 1 << 16 {
        v.clear();
        WORDS.with(|p| {
            let mut p = p.borrow_mut();
            if p.len() < 4 {
                p.push(v);
            }
        });
    }
}

fn copy_out(dst: *mut u8, src: Option<&[u8]>, n: usize) {
    #[cfg(target_arch = "x86_64")]
    if simd_ok() {
        unsafe { stream_avx(dst, src, n) };
        return;
    }
    unsafe {
        match src {
            Some(s) => std::ptr::copy_nonoverlapping(s.as_ptr(), dst, n),
            None => std::ptr::write_bytes(dst, 0, n),
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn stream_avx(dst: *mut u8, src: Option<&[u8]>, n: usize) {
    use std::arch::x86_64::*;
    let head = dst.align_offset(64).min(n);
    let z = _mm512_setzero_si512();
    let one = |a: usize, k: usize| match src {
        Some(s) => std::ptr::copy_nonoverlapping(s.as_ptr().add(a), dst.add(a), k),
        None => std::ptr::write_bytes(dst.add(a), 0, k),
    };
    one(0, head);
    let mut i = head;
    match src {
        Some(s) => {
            while i + 64 <= n {
                _mm512_stream_si512(dst.add(i) as *mut __m512i, _mm512_loadu_si512(s.as_ptr().add(i) as *const __m512i));
                i += 64;
            }
        }
        None => {
            while i + 64 <= n {
                _mm512_stream_si512(dst.add(i) as *mut __m512i, z);
                i += 64;
            }
        }
    }
    one(i, n - i);
    _mm_sfence();
}

fn fill_window(g: &Geo, dst: *mut u8, ev: &mut [u64], sc: &mut Scratch) {
    if ev.is_empty() {
        copy_out(dst, None, g.cell);
        return;
    }
    let n = ev.len();
    let lo = ev[0] >> 32;
    let s = (ev[n - 1] >> 32).saturating_sub(lo).max(1) as u128;
    let (bins, plane, cut) = (g.bins, g.plane, g.cutoff);
    let cut1 = cut.wrapping_add(1);
    let Scratch { buf, cl } = sc;
    let region = &mut buf[..2 * plane];
    if g.closed && cl.len() < n {
        cl.resize(n, 0);
    }
    let mut j = 0usize;
    for b in 0..bins {
        let nx = if b + 1 < bins { ((b as u128 + 1) * s).div_ceil(bins as u128) as u64 } else { u64::MAX };
        let mut k = j;
        if g.closed {
            let mut m = 0usize;
            while k < n {
                let e = unsafe { *ev.get_unchecked(k) };
                if (e >> 32).saturating_sub(lo) >= nx {
                    break;
                }
                let i = e as u32 as usize;
                let c = unsafe { region.get_unchecked_mut(i) };
                let v = c.wrapping_add(1);
                *c = v;
                unsafe { *cl.get_unchecked_mut(m) = i as u32 };
                m += (v == cut1) as usize;
                k += 1;
            }
            for &i in cl[..m].iter() {
                let c = unsafe { region.get_unchecked_mut(i as usize) };
                if *c > cut {
                    *c = cut;
                }
            }
        } else {
            while k < n {
                let e = unsafe { *ev.get_unchecked(k) };
                if (e >> 32).saturating_sub(lo) >= nx {
                    break;
                }
                let c = unsafe { region.get_unchecked_mut(e as u32 as usize) };
                if *c < cut {
                    *c += 1;
                }
                k += 1;
            }
        }
        let (d0, d1) = unsafe { (dst.add(b * plane), dst.add((bins + b) * plane)) };
        if k == j {
            copy_out(d0, None, plane);
            copy_out(d1, None, plane);
            continue;
        }
        copy_out(d0, Some(&region[..plane]), plane);
        copy_out(d1, Some(&region[plane..]), plane);
        for &e in ev[j..k].iter() {
            unsafe { *region.get_unchecked_mut(e as u32 as usize) = 0 };
        }
        j = k;
    }
}

struct Coll<'a> {
    g: &'a Geo,
    out: Out,
    cw: i64,
    start: i64,
    edge: i64,
    cur: Vec<u64>,
    nxt: Vec<u64>,
    lb: i64,
    partial: Vec<(i64, Vec<u64>)>,
    written: Vec<i64>,
    events: u64,
    tmax: i64,
    last: i64,
    flags: u32,
    sc: Scratch,
}

impl Drop for Coll<'_> {
    fn drop(&mut self) {
        give_words(std::mem::take(&mut self.cur));
        give_words(std::mem::take(&mut self.nxt));
    }
}

impl<'a> Coll<'a> {
    fn new(g: &'a Geo, out: Out, lb: i64) -> Self {
        Coll { g, out, cw: NONE, start: 0, edge: NONE, cur: take_words(), nxt: take_words(), lb, partial: Vec::new(), written: Vec::new(), events: 0, tmax: NONE, last: NONE, flags: 0, sc: Scratch::new(2 * g.plane) }
    }

    #[inline(always)]
    fn push(&mut self, t: i64, pix: u32) {
        if self.flags != 0 {
            return;
        }
        if t <= self.edge {
            self.cur.push((((t - self.start) as u64) << 32) | pix as u64);
            if self.g.closed && t == self.edge {
                self.nxt.push(pix as u64);
            }
        } else {
            self.slow(t, pix);
        }
    }

    #[inline(never)]
    fn slow(&mut self, t: i64, pix: u32) {
        let (l, c) = (self.g.l, self.g.closed as i64);
        let k = (t + c).div_euclid(l);
        let dup = self.g.closed && (t + 1).rem_euclid(l) == 0 && k >= 1;
        let wl = if dup { k - 1 } else { k };
        if self.cw != NONE {
            let mut cur = std::mem::take(&mut self.cur);
            self.finalize(self.cw, &mut cur, false);
            cur.clear();
            self.cur = cur;
            if wl == self.cw + 1 {
                std::mem::swap(&mut self.cur, &mut self.nxt);
            } else if !self.nxt.is_empty() {
                let mut nxt = std::mem::take(&mut self.nxt);
                self.finalize(self.cw + 1, &mut nxt, false);
                self.nxt = nxt;
            }
            self.nxt.clear();
        }
        self.cw = wl;
        self.start = self.g.start(wl);
        self.edge = (wl + 1) * l - 1;
        self.push(t, pix);
    }

    fn finalize(&mut self, w: i64, ev: &mut Vec<u64>, end: bool) {
        if ev.is_empty() {
            return;
        }
        if end || self.g.start(w) < self.lb {
            self.partial.push((w, ev.clone()));
            return;
        }
        if w < 0 || w as u64 >= self.out.1 {
            return;
        }
        let cell = self.g.cell;
        fill_window(self.g, self.out.at(w as usize * cell), ev, &mut self.sc);
        self.written.push(w);
    }

    fn end(&mut self) {
        if self.cw == NONE {
            return;
        }
        let mut cur = std::mem::take(&mut self.cur);
        self.finalize(self.cw, &mut cur, true);
        let mut nxt = std::mem::take(&mut self.nxt);
        self.finalize(self.cw + 1, &mut nxt, true);
    }

    #[inline(always)]
    fn event(&mut self, xo: u32, rowoff: u32, p: u32, t: i64, rm: &mut i64) {
        let t = if self.g.closed {
            if t > *rm {
                *rm = t;
            }
            *rm
        } else {
            if t < self.last {
                self.flags |= 1;
            }
            self.last = t;
            t
        };
        self.events += 1;
        if t > self.tmax {
            self.tmax = t;
        }
        let pix = xo | rowoff;
        if pix & BAD != 0 {
            self.flags |= 2;
            return;
        }
        self.push(t, (xo + rowoff) + if p != 0 { self.g.pol } else { 0 });
    }
}

struct Entry {
    loops: i64,
    prev: i32,
    row: bool,
    yv: u32,
    vb: Option<(bool, u32, i64)>,
}

#[inline(always)]
fn ty(w: &[u16], i: usize) -> u32 {
    (w[i] >> 12) as u32
}

#[inline(always)]
fn cc(w: &[u16], i: usize) -> u32 {
    (w[i] & 0xFFF) as u32
}

fn qual4(w: &[u16], i: usize) -> bool {
    i + 2 < w.len() && ty(w, i + 1) == 4 && ty(w, i + 2) == 5
}

fn y_before(w: &[u16], f0: usize, i: usize, h: u32) -> (bool, u32) {
    let mut k = i;
    while k > f0 {
        k -= 1;
        let t = ty(w, k);
        if t <= 1 {
            let c = cc(w, k);
            return (t == 0 && c < h, c);
        }
    }
    (false, 0)
}

fn resolve_vb(w: &[u16], f0: usize, i: usize, h: u32) -> (bool, u32, i64) {
    let mut v = i;
    loop {
        if v <= f0 {
            return (false, 0, 0);
        }
        v -= 1;
        if ty(w, v) == 3 {
            break;
        }
    }
    let (mut row, _) = y_before(w, f0, v, h);
    let mut g = 0i64;
    for k in v + 1..i {
        match ty(w, k) {
            0 => row = cc(w, k) < h,
            1 => row = false,
            4 if row && qual4(w, k) => g += 1,
            _ => {}
        }
    }
    (true, cc(w, v), g)
}

const SLACK: usize = 16384;
const BLOCK: usize = 1024;

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn general(col: &mut Coll, cur: &mut Vec<u64>, n: usize, nsync: usize, last: i64, tmax: i64, xo: u32, rowoff: u32, pol: u32, t: i64, mut rm: i64) -> (usize, i64) {
    unsafe { cur.set_len(n) };
    col.events += (n - nsync) as u64;
    col.cur = std::mem::take(cur);
    col.last = last;
    col.tmax = tmax;
    col.event(xo, rowoff, pol, t, &mut rm);
    *cur = std::mem::take(&mut col.cur);
    if cur.capacity() < cur.len() + SLACK {
        cur.reserve(SLACK);
    }
    (cur.len(), rm)
}

#[cold]
#[inline(never)]
fn grow(cur: &mut Vec<u64>, n: usize) {
    unsafe { cur.set_len(n) };
    cur.reserve(SLACK);
}

static NO_SIMD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn simd_ok() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        !NO_SIMD.load(std::sync::atomic::Ordering::Relaxed) && is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512vl") && is_x86_feature_detected!("avx512cd")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[cfg(target_arch = "x86_64")]
mod vx {
    use std::arch::x86_64::*;

    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    pub unsafe fn prefmax(v: __m512i) -> __m512i {
        let neg = _mm512_set1_epi32(-1);
        let v = _mm512_max_epi32(v, _mm512_alignr_epi32::<15>(v, neg));
        let v = _mm512_max_epi32(v, _mm512_alignr_epi32::<14>(v, neg));
        let v = _mm512_max_epi32(v, _mm512_alignr_epi32::<12>(v, neg));
        _mm512_max_epi32(v, _mm512_alignr_epi32::<8>(v, neg))
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512cd")]
    unsafe fn lastset(m: u16) -> __m512i {
        let lm = _mm512_setr_epi32(1, 3, 7, 15, 31, 63, 127, 255, 511, 1023, 2047, 4095, 8191, 16383, 32767, 65535);
        _mm512_sub_epi32(_mm512_set1_epi32(31), _mm512_lzcnt_epi32(_mm512_and_si512(_mm512_set1_epi32(m as i32), lm)))
    }

    pub type Vb = Option<(bool, u32, i64)>;

    pub struct St {
        pub row: u32,
        pub low: i32,
        pub carry: i32,
        pub vb: Vb,
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,popcnt")]
    unsafe fn put(p: *mut u64, m: u16, pix: __m512i, dt: __m512i) -> usize {
        let pc = _mm512_maskz_compress_epi32(m, pix);
        let dc = _mm512_maskz_compress_epi32(m, dt);
        let il = _mm512_setr_epi32(0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
        let ih = _mm512_setr_epi32(8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31);
        _mm512_storeu_si512(p as *mut __m512i, _mm512_permutex2var_epi32(pc, il, dc));
        _mm512_storeu_si512(p.add(8) as *mut __m512i, _mm512_permutex2var_epi32(pc, ih, dc));
        m.count_ones() as usize
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512cd,popcnt,bmi1")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn run<const C: bool>(w: &[u16], mut i: usize, end: usize, f0: usize, g: &super::Geo, st: &mut St, lim: i32, bs: i32, p: *mut u64, mut n: usize) -> (usize, usize) {
        let mut rowc = _mm512_set1_epi32(st.row as i32);
        let mut lowc = _mm512_set1_epi32(st.low);
        let mut carc = _mm512_set1_epi32(st.carry);
        let limv = _mm512_set1_epi32(lim);
        let bsv = _mm512_set1_epi32(bs);
        let neg = _mm512_set1_epi32(-1);
        let z = _mm512_setzero_si512();
        let f15 = _mm512_set1_epi32(15);
        let (dmv, wov, hov, hv0, polv) = (_mm512_set1_epi32(g.dm as i32), _mm512_set1_epi32(g.wo as i32), _mm512_set1_epi32(g.ho as i32), _mm512_set1_epi32(g.h as i32), _mm512_set1_epi32(g.pol as i32));
        let (badv, norv) = (_mm512_set1_epi32(super::BAD as i32), _mm512_set1_epi32(super::NOROW as i32));
        let mut vb = st.vb;
        let mut info = [(0u32, 0u32, 0u32); 16];
        let mut ra = [0u32; 16];
        let mut da = [0u32; 16];
        while i + 16 <= end {
            let wp = w.as_ptr().add(i);
            let v = _mm512_cvtepu16_epi32(_mm256_loadu_si256(wp as *const __m256i));
            let tyv = _mm512_srli_epi32::<12>(v);
            let cv = _mm512_and_si512(v, _mm512_set1_epi32(0xFFF));
            let bit = _mm512_sllv_epi32(_mm512_set1_epi32(1), tyv);
            if _mm512_test_epi32_mask(bit, _mm512_set1_epi32(0x7D)) != 0xFFFF {
                break;
            }
            let my = _mm512_cmpeq_epi32_mask(tyv, z);
            let m6 = _mm512_cmpeq_epi32_mask(tyv, _mm512_set1_epi32(6));
            let mx = _mm512_cmpeq_epi32_mask(tyv, _mm512_set1_epi32(2));
            let m3 = _mm512_cmpeq_epi32_mask(tyv, _mm512_set1_epi32(3));
            let m4 = _mm512_cmpeq_epi32_mask(tyv, _mm512_set1_epi32(4));
            let yd = _mm512_srli_epi32::<20>(_mm512_mullo_epi32(cv, dmv));
            let r0 = _mm512_mask_mov_epi32(_mm512_mullo_epi32(yd, wov), _mm512_cmpge_epu32_mask(yd, hov), badv);
            let rowv = _mm512_mask_mov_epi32(r0, _mm512_cmpge_epu32_mask(cv, hv0), norv);
            let iy = lastset(my);
            let rows = _mm512_mask_permutexvar_epi32(rowc, _mm512_cmpge_epi32_mask(iy, z), iy, rowv);
            let i6 = lastset(m6);
            let lows = _mm512_mask_permutexvar_epi32(lowc, _mm512_cmpge_epi32_mask(i6, z), i6, cv);
            let norow = _mm512_test_epi32_mask(rows, _mm512_set1_epi32(super::NOROW as i32));
            let em = mx & !norow;
            let mut eq = 0u16;
            let mut vbn = vb;
            if (m3 | m4) != 0 {
                if i + 18 > w.len() {
                    break;
                }
                let t1 = _mm512_srli_epi32::<12>(_mm512_cvtepu16_epi32(_mm256_loadu_si256(wp.add(1) as *const __m256i)));
                let t2 = _mm512_srli_epi32::<12>(_mm512_cvtepu16_epi32(_mm256_loadu_si256(wp.add(2) as *const __m256i)));
                let q = m4 & !norow & _mm512_cmpeq_epi32_mask(t1, _mm512_set1_epi32(4)) & _mm512_cmpeq_epi32_mask(t2, _mm512_set1_epi32(5));
                if q != 0 {
                    _mm512_storeu_si512(ra.as_mut_ptr() as *mut __m512i, rows);
                }
                let mut it = m3 | q;
                let mut bad = false;
                while it != 0 {
                    let j = it.trailing_zeros() as usize;
                    it &= it - 1;
                    let c = super::cc(w, i + j);
                    if (m3 >> j) & 1 != 0 {
                        vbn = Some((true, c, 0));
                        continue;
                    }
                    let (hv, vbc, gg) = match vbn {
                        Some(x) => x,
                        None => super::resolve_vb(w, f0, i + j, g.h),
                    };
                    let bx = (vbc & 0x7FF) + 32 * gg as u32;
                    vbn = Some((hv, vbc, gg + 1));
                    if hv && bx + 32 <= g.w {
                        let m = c | (super::cc(w, i + j + 1) << 12) | ((super::cc(w, i + j + 2) & 0xFF) << 24);
                        if m != 0 {
                            if (g.xm[(bx + 31) as usize] | ra[j]) & super::BAD != 0 {
                                bad = true;
                                break;
                            }
                            eq |= 1 << j;
                            info[j] = (bx, m, (vbc >> 11) & 1);
                        }
                    }
                }
                if bad {
                    break;
                }
            }
            let tm = em | eq;
            let xd = _mm512_srli_epi32::<20>(_mm512_mullo_epi32(_mm512_and_si512(cv, _mm512_set1_epi32(0x7FF)), dmv));
            let x0 = _mm512_add_epi32(xd, _mm512_maskz_mov_epi32(_mm512_test_epi32_mask(cv, _mm512_set1_epi32(0x800)), polv));
            let xo = _mm512_mask_mov_epi32(x0, _mm512_cmpge_epu32_mask(xd, wov), badv);
            if _mm512_mask_test_epi32_mask(em, _mm512_or_si512(xo, rows), _mm512_set1_epi32(super::BAD as i32)) != 0 {
                break;
            }
            let tv = _mm512_mask_blend_epi32(tm, neg, lows);
            let inc = _mm512_max_epi32(prefmax(tv), carc);
            let ts = if C {
                if _mm512_mask_cmpgt_epi32_mask(tm, inc, limv) != 0 {
                    break;
                }
                inc
            } else {
                let ex = _mm512_max_epi32(prefmax(_mm512_alignr_epi32::<15>(tv, neg)), carc);
                if _mm512_mask_cmplt_epi32_mask(tm, lows, ex) | _mm512_mask_cmpgt_epi32_mask(tm, lows, limv) != 0 {
                    break;
                }
                lows
            };
            vb = vbn;
            let pix = _mm512_add_epi32(xo, rows);
            let dt = _mm512_add_epi32(ts, bsv);
            if eq == 0 {
                n += put(p.add(n), em, pix, dt);
            } else {
                _mm512_storeu_si512(da.as_mut_ptr() as *mut __m512i, dt);
                let mut rest = em;
                let mut qs = eq;
                while qs != 0 {
                    let j = qs.trailing_zeros() as usize;
                    qs &= qs - 1;
                    let before = rest & ((1u32 << j) - 1) as u16;
                    if before != 0 {
                        n += put(p.add(n), before, pix, dt);
                        rest &= !before;
                    }
                    let (bx, mut m, pol) = info[j];
                    let sb = (da[j] as u64) << 32;
                    let off = ra[j] + if pol != 0 { g.pol } else { 0 };
                    while m != 0 {
                        let b = m.trailing_zeros();
                        m &= m - 1;
                        *p.add(n) = sb | (*g.xm.get_unchecked((bx + b) as usize) + off) as u64;
                        n += 1;
                    }
                }
                if rest != 0 {
                    n += put(p.add(n), rest, pix, dt);
                }
            }
            rowc = _mm512_permutexvar_epi32(f15, rows);
            lowc = _mm512_permutexvar_epi32(f15, lows);
            carc = _mm512_permutexvar_epi32(f15, inc);
            i += 16;
        }
        st.row = _mm512_cvtsi512_si32(rowc) as u32;
        st.low = _mm512_cvtsi512_si32(lowc);
        st.carry = _mm512_cvtsi512_si32(carc);
        st.vb = vb;
        (i, n)
    }
}

#[inline(always)]
fn rel(x: i64, base: i64) -> i32 {
    if x < base {
        -1
    } else {
        (x - base).min(4096) as i32
    }
}

macro_rules! walk_fn {
    ($name:ident, $s:expr $(, $m:meta)*) => {
        $(#[$m])*
        unsafe fn $name<const C: bool>(w: &[u16], a: usize, b: usize, f0: usize, e: Entry, g: &Geo, col: &mut Coll) {
            let nw = w.len();
            let shift = ((cc(w, f0) as i64 - 1).max(0)) << 12;
            let (h, sw, pols) = (g.h, g.w, g.pol);
            let (mut loops, mut prev) = (e.loops, e.prev);
            let mut base = 0i64;
            let mut tcur = 0i64;
            let mut rowoff = if e.row { g.ym[e.yv as usize] } else { NOROW };
            let mut vb = e.vb;
            let mut rm = NONE;
            let (xm, xmp, yr) = (&g.xm[..], &g.xmp[..], &g.yr[..]);
            let mut cur = std::mem::take(&mut col.cur);
            cur.reserve(SLACK);
            let (mut p, mut n, mut cap) = (cur.as_mut_ptr(), cur.len(), cur.capacity());
            let mut nsync = n;
            let mut start = col.start;
            let mut limt = if col.flags != 0 || col.edge == NONE { NONE } else { col.edge - C as i64 };
            let (mut last, mut tmax) = (col.last, col.tmax);
            macro_rules! general {
                ($tr:expr, $xo:expr, $pol:expr) => {{
                    (n, rm) = general(col, &mut cur, n, nsync, last, tmax, $xo, rowoff, $pol, $tr, rm);
                    nsync = n;
                    last = col.last;
                    tmax = col.tmax;
                    p = cur.as_mut_ptr();
                    cap = cur.capacity();
                    start = col.start;
                    limt = if col.flags != 0 || col.edge == NONE { NONE } else { col.edge - C as i64 };
                }};
            }
            let mut i = a;
            let mut scal = 0usize;
            while i < b {
                if cap - n < SLACK {
                    grow(&mut cur, n);
                    p = cur.as_mut_ptr();
                    cap = cur.capacity();
                }
                let blk = (i + BLOCK).min(b);
                while i < blk {
                    #[cfg(target_arch = "x86_64")]
                    if $s && i >= scal && i + 16 <= blk {
                        let mut st = vx::St { row: rowoff, low: (tcur - base) as i32, carry: if C { rel(rm, base) } else { rel(last, base) }, vb };
                        let (ni, nn) = vx::run::<C>(w, i, blk, f0, g, &mut st, rel(limt, base), base.wrapping_sub(start) as i32, p, n);
                        rowoff = st.row;
                        tcur = base + st.low as i64;
                        vb = st.vb;
                        if nn > n {
                            if C {
                                rm = base + st.carry as i64;
                            } else {
                                last = base + st.carry as i64;
                                tmax = tmax.max(last);
                            }
                        }
                        n = nn;
                        if ni + 16 <= blk {
                            scal = ni + 16;
                        }
                        i = ni;
                        continue;
                    }
                    let wd = *w.get_unchecked(i);
                    let ty = (wd >> 12) as u32;
                    let c = (wd & 0xFFF) as u32;
                    if (0x45u32 >> ty) & 1 != 0 {
                        let yo = *yr.get_unchecked(c as usize);
                        rowoff = std::hint::select_unpredictable(ty == 0, yo, rowoff);
                        tcur = std::hint::select_unpredictable(ty == 6, base + c as i64, tcur);
                        let em = (ty == 2) & (rowoff & NOROW == 0);
                        let xo = *xmp.get_unchecked(c as usize);
                        let pix = xo.wrapping_add(rowoff);
                        let t = if C {
                            rm = std::hint::select_unpredictable(em & (tcur > rm), tcur, rm);
                            rm
                        } else {
                            tcur
                        };
                        let ok = (t <= limt) & ((xo | rowoff) & BAD == 0) & (C | (t >= last));
                        *p.add(n) = ((t.wrapping_sub(start) as u64) << 32) | pix as u64;
                        let take = em & ok;
                        n += take as usize;
                        if !C {
                            last = std::hint::select_unpredictable(take, t, last);
                            tmax = std::hint::select_unpredictable(take & (t > tmax), t, tmax);
                        }
                        if (em as u8 & !ok as u8) != 0 {
                            general!(tcur, xm[(c & 0x7FF) as usize], c >> 11);
                        }
                        i += 1;
                        continue;
                    }
                    match ty {
                        1 => rowoff = NOROW,
                        3 => vb = Some((true, c, 0)),
                        4 => {
                            if rowoff & NOROW == 0 && i + 2 < nw && (w[i + 1] >> 12) == 4 && (w[i + 2] >> 12) == 5 {
                                let (hv, vbc, gg) = match vb {
                                    Some(v) => v,
                                    None => resolve_vb(w, f0, i, h),
                                };
                                let bx = (vbc & 0x7FF) + 32 * gg as u32;
                                vb = Some((hv, vbc, gg + 1));
                                if hv && bx + 32 <= sw {
                                    let mut m = c | (((w[i + 1] & 0xFFF) as u32) << 12) | (((w[i + 2] & 0xFF) as u32) << 24);
                                    let pol = (vbc >> 11) & 1;
                                    let t = if C { rm.max(tcur) } else { tcur };
                                    let ok = (t <= limt) & (C | (t >= last)) & ((xm[(bx + 31) as usize] | rowoff) & BAD == 0);
                                    if ok && m != 0 {
                                        let sb = ((t - start) as u64) << 32;
                                        let off = rowoff + if pol != 0 { pols } else { 0 };
                                        while m != 0 {
                                            let bit = m.trailing_zeros();
                                            m &= m - 1;
                                            *p.add(n) = sb | (xm[(bx + bit) as usize] + off) as u64;
                                            n += 1;
                                        }
                                        if C {
                                            rm = t;
                                        } else {
                                            last = t;
                                            tmax = tmax.max(t);
                                        }
                                    } else {
                                        while m != 0 {
                                            let bit = m.trailing_zeros();
                                            m &= m - 1;
                                            general!(tcur, xm[(bx + bit) as usize], pol);
                                        }
                                    }
                                }
                            }
                        }
                        8 => {
                            let hv = c as i32;
                            let wr = prev >= hv + 2048;
                            if hv < prev && !wr {
                                col.flags |= 8;
                                limt = NONE;
                            }
                            if wr {
                                loops += 1;
                            }
                            if hv != prev {
                                tcur = base;
                            }
                            prev = hv;
                            let nb = ((loops << 24) | ((hv as i64) << 12)) - shift;
                            tcur += nb - base;
                            base = nb;
                        }
                        _ => {}
                    }
                    i += 1;
                }
            }
            cur.set_len(n);
            col.events += (n - nsync) as u64;
            col.cur = cur;
            col.last = last;
            col.tmax = if C { col.tmax.max(rm) } else { tmax };
        }
    };
}

walk_fn!(walk_plain, false);
#[cfg(target_arch = "x86_64")]
walk_fn!(walk_avx, true, target_feature(enable = "avx512f,avx512bw,avx512vl,avx512cd,bmi1,bmi2,popcnt"));

fn walk_evt3<const C: bool>(w: &[u16], a: usize, b: usize, f0: usize, e: Entry, g: &Geo, col: &mut Coll) {
    #[cfg(target_arch = "x86_64")]
    if g.dm != 0 && simd_ok() {
        return unsafe { walk_avx::<C>(w, a, b, f0, e, g, col) };
    }
    unsafe { walk_plain::<C>(w, a, b, f0, e, g, col) }
}

fn walk_dat(r: &[[u32; 2]], a: usize, b: usize, te: i64, col: &mut Coll) {
    let g = col.g;
    let mut rm = te;
    if !g.closed {
        col.last = te;
    }
    for q in &r[a..b] {
        let d = q[1];
        let x = d & 0x3FFF;
        let y = (d >> 14) & 0x3FFF;
        let p = (d >> 28) & 0xF;
        col.event(g.xm[x as usize], g.ym[y as usize], p, q[0] as i64, &mut rm);
    }
}

fn words16(b: &[u8]) -> std::borrow::Cow<'_, [u16]> {
    let n = b.len() / 2;
    if cfg!(target_endian = "little") && (b.as_ptr() as usize) % 2 == 0 {
        std::borrow::Cow::Borrowed(unsafe { std::slice::from_raw_parts(b.as_ptr() as *const u16, n) })
    } else {
        std::borrow::Cow::Owned((0..n).map(|i| u16::from_le_bytes([b[2 * i], b[2 * i + 1]])).collect())
    }
}

fn recs(b: &[u8]) -> std::borrow::Cow<'_, [[u32; 2]]> {
    let n = b.len() / 8;
    if cfg!(target_endian = "little") && (b.as_ptr() as usize) % 4 == 0 {
        std::borrow::Cow::Borrowed(unsafe { std::slice::from_raw_parts(b.as_ptr() as *const [u32; 2], n) })
    } else {
        let u = |i: usize| u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]);
        std::borrow::Cow::Owned((0..n).map(|i| [u(8 * i), u(8 * i + 4)]).collect())
    }
}

struct Chunk {
    a: usize,
    b: usize,
    lb: i64,
    entry_prev: i32,
    te: i64,
}

fn evt3_chunks(w: &[u16], f0: usize, t: usize) -> Vec<Chunk> {
    let n = w.len();
    let prev0 = (cc(w, f0) as i32 - 1).max(0);
    let mut cs = vec![Chunk { a: f0, b: n, lb: NONE, entry_prev: prev0, te: NONE }];
    let len = (n - f0) / t.max(1);
    for j in 1..t {
        let q = f0 + j * len;
        if q <= cs.last().unwrap().a {
            continue;
        }
        let mut k = q;
        while ty(w, k - 1) != 8 {
            k -= 1;
        }
        let mut v = cc(w, k - 1) as i32;
        let mut i = q;
        let mut found = None;
        while i < n {
            if ty(w, i) == 8 {
                let c = cc(w, i) as i32;
                if c != v {
                    found = Some(i);
                    break;
                }
                v = c;
            }
            i += 1;
        }
        let Some(i) = found else { break };
        if i <= cs.last().unwrap().a {
            continue;
        }
        cs.last_mut().unwrap().b = i;
        cs.push(Chunk { a: i, b: n, lb: 0, entry_prev: v, te: NONE });
    }
    cs
}

fn scope_map<T: Send, R: Send>(items: Vec<T>, f: impl Fn(T) -> R + Sync) -> Vec<R> {
    if items.len() <= 1 {
        return items.into_iter().map(f).collect();
    }
    thread::scope(|s| {
        let hs: Vec<_> = items.into_iter().map(|it| s.spawn(|| f(it))).collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    })
}

fn wraps(w: &[u16], c: &Chunk) -> (i64, i32) {
    #[cfg(target_arch = "x86_64")]
    if simd_ok() {
        return unsafe { wraps_avx(w, c) };
    }
    wraps_from(w, c.a, c.b, c.entry_prev, 0)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn wraps_avx(w: &[u16], c: &Chunk) -> (i64, i32) {
    use std::arch::x86_64::*;
    let (mut prev, mut k, mut i) = (c.entry_prev, 0i64, c.a);
    let eight = _mm512_set1_epi16(8);
    while i + 32 <= c.b {
        let v = _mm512_loadu_si512(w.as_ptr().add(i) as *const __m512i);
        let mut m = _mm512_cmpeq_epi16_mask(_mm512_srli_epi16::<12>(v), eight);
        while m != 0 {
            let hv = cc(w, i + m.trailing_zeros() as usize) as i32;
            m &= m - 1;
            if prev >= hv + 2048 {
                k += 1;
            }
            prev = hv;
        }
        i += 32;
    }
    wraps_from(w, i, c.b, prev, k)
}

fn wraps_from(w: &[u16], a: usize, b: usize, entry: i32, k0: i64) -> (i64, i32) {
    let mut prev = entry;
    let mut k = k0;
    for &wd in &w[a..b] {
        if wd >> 12 == 8 {
            let hv = (wd & 0xFFF) as i32;
            if prev >= hv + 2048 {
                k += 1;
            }
            prev = hv;
        }
    }
    (k, prev)
}

struct Done {
    partial: Vec<(i64, Vec<u64>)>,
    written: Vec<i64>,
    events: u64,
    tmax: i64,
    flags: u32,
    first: i64,
}

pub fn fill(payload: &[u8], format: Format, p: &Params, threads: usize, out: &mut Vec<u8>) -> Result<Plan, String> {
    p.check()?;
    let g = Geo::new(p);
    let t = threads.max(1);
    let cell = g.cell;
    let l = g.l;
    let (dones, cap) = match format {
        Format::Evt3 => {
            let w = words16(payload);
            let w = &w[..];
            let Some(f0) = w.iter().position(|&x| x >> 12 == 8) else { return Ok(Plan::Fallback(Fallback::NoTimeHigh)) };
            let cs = evt3_chunks(w, f0, t);
            let wr: Vec<(i64, i32)> = scope_map(cs.iter().collect(), |c| wraps(w, c));
            let shift = ((cc(w, f0) as i64 - 1).max(0)) << 12;
            let mut loops = Vec::with_capacity(cs.len());
            let mut acc = 0i64;
            for &(k, _) in &wr {
                loops.push(acc);
                acc += k;
            }
            let hl = wr.last().unwrap().1 as i64;
            let tub = ((acc << 24) | (hl << 12)) - shift + 4095;
            let cap = ((tub + 1).max(0) as u64).div_ceil(l as u64) + 1;
            if out.len() < cap as usize * cell {
                out.resize(cap as usize * cell, 0);
            }
            let o = Out(out.as_mut_ptr(), cap);
            let gr = &g;
            let items: Vec<(usize, &Chunk)> = cs.iter().enumerate().collect();
            let dones = scope_map(items, |(j, c)| {
                let (row, yv) = if j == 0 { (false, 0) } else { y_before(w, f0, c.a, gr.h) };
                let vb = if j == 0 { Some((false, 0, 0)) } else { None };
                let e = Entry { loops: loops[j], prev: c.entry_prev, row, yv, vb };
                let lb = if j == 0 { NONE } else { ((loops[j] << 24) | ((cc(w, c.a) as i64) << 12)) - shift + if cc(w, c.a) as i32 <= c.entry_prev - 2048 { 1 << 24 } else { 0 } };
                let mut col = Coll::new(gr, o, lb);
                if gr.closed {
                    walk_evt3::<true>(w, c.a, c.b, f0, e, gr, &mut col);
                } else {
                    walk_evt3::<false>(w, c.a, c.b, f0, e, gr, &mut col);
                }
                col.end();
                Done { partial: std::mem::take(&mut col.partial), written: std::mem::take(&mut col.written), events: col.events, tmax: col.tmax, flags: col.flags, first: NONE }
            });
            (dones, cap)
        }
        Format::Dat => {
            let r = recs(payload);
            let r = &r[..];
            let n = r.len();
            if n == 0 {
                return Ok(Plan::Windows { windows: 0, events: 0 });
            }
            let len = n.div_ceil(t);
            let mut cs: Vec<Chunk> = (0..n.div_ceil(len)).map(|j| Chunk { a: j * len, b: ((j + 1) * len).min(n), lb: NONE, entry_prev: 0, te: NONE }).collect();
            let st: Vec<(i64, i64)> = scope_map(cs.iter().collect(), |c| {
                let mx = r[c.a..c.b].iter().map(|q| q[0] as i64).max().unwrap_or(NONE);
                (mx, r[c.a][0] as i64)
            });
            let mut acc = NONE;
            for (c, &(mx, _)) in cs.iter_mut().zip(&st) {
                c.te = acc;
                c.lb = if acc == NONE { NONE } else { acc + 1 };
                acc = acc.max(mx);
            }
            let cap = ((acc + 1).max(0) as u64).div_ceil(l as u64) + 1;
            if out.len() < cap as usize * cell {
                out.resize(cap as usize * cell, 0);
            }
            let o = Out(out.as_mut_ptr(), cap);
            let gr = &g;
            let dones = scope_map(cs.iter().collect(), |c| {
                let mut col = Coll::new(gr, o, c.lb);
                walk_dat(r, c.a, c.b, if gr.closed { c.te } else { NONE }, &mut col);
                col.end();
                Done { partial: std::mem::take(&mut col.partial), written: std::mem::take(&mut col.written), events: col.events, tmax: col.tmax, flags: col.flags, first: r[c.a][0] as i64 }
            });
            let mut flags = 0;
            if !g.closed {
                for (c, d) in cs.iter().zip(&dones) {
                    if c.te != NONE && c.te > d.first {
                        flags |= 4;
                    }
                }
            }
            let mut dones = dones;
            if flags != 0 {
                dones[0].flags |= flags;
            }
            (dones, cap)
        }
    };
    let flags = dones.iter().fold(0, |a, d| a | d.flags);
    let events: u64 = dones.iter().map(|d| d.events).sum();
    if flags & 8 != 0 {
        return Ok(Plan::Fallback(Fallback::TimeHighOrder));
    }
    if events == 0 {
        return Ok(Plan::Windows { windows: 0, events: 0 });
    }
    if flags & 2 != 0 {
        return Ok(Plan::Fallback(Fallback::OutsideGeometry));
    }
    if !g.closed && flags & 5 != 0 {
        return Ok(Plan::Fallback(Fallback::Unsorted));
    }
    let tmax = dones.iter().map(|d| d.tmax).max().unwrap();
    let nw = ((tmax + 1).max(0) as u64).div_ceil(l as u64);
    let mut map: std::collections::BTreeMap<i64, Vec<u64>> = std::collections::BTreeMap::new();
    let mut seen = vec![false; cap as usize];
    for d in dones {
        for w in d.written {
            seen[w as usize] = true;
        }
        for (w, ev) in d.partial {
            map.entry(w).or_default().extend_from_slice(&ev);
        }
    }
    let groups: Vec<(i64, Vec<u64>)> = map.into_iter().filter(|(w, _)| *w >= 0 && (*w as u64) < nw).collect();
    for (w, _) in &groups {
        seen[*w as usize] = true;
    }
    let zero: Vec<i64> = (0..nw as i64).filter(|&w| !seen[w as usize]).collect();
    let o = Out(out.as_mut_ptr(), cap);
    let gr = &g;
    let per = groups.len().div_ceil(t).max(1);
    let mut gs: Vec<Vec<(i64, Vec<u64>)>> = Vec::new();
    let mut it = groups.into_iter().peekable();
    while it.peek().is_some() {
        gs.push(it.by_ref().take(per).collect());
    }
    let zper = zero.len().div_ceil(t).max(1);
    let zs: Vec<&[i64]> = zero.chunks(zper).collect();
    let mut work: Vec<(Vec<(i64, Vec<u64>)>, &[i64])> = Vec::new();
    for k in 0..gs.len().max(zs.len()) {
        work.push((gs.get_mut(k).map(std::mem::take).unwrap_or_default(), zs.get(k).copied().unwrap_or(&[])));
    }
    scope_map(work, |(grp, zw)| {
        let mut sc = Scratch::new(2 * gr.plane);
        for (w, mut ev) in grp {
            fill_window(gr, o.at(w as usize * cell), &mut ev, &mut sc);
        }
        for &w in zw {
            copy_out(o.at(w as usize * cell), None, cell);
        }
    });
    Ok(Plan::Windows { windows: nw, events })
}

pub fn read_into(path: &str, threads: usize, buf: &mut Vec<u8>) -> Result<(Format, std::ops::Range<usize>), String> {
    use std::io::Read;
    let er = |e: std::io::Error| format!("{path}: {e}");
    let mut f = std::fs::File::open(path).map_err(er)?;
    let len = f.metadata().map_err(er)?.len() as usize;
    let mut head = vec![0u8; len.min(1 << 16)];
    f.read_exact(&mut head).map_err(er)?;
    let (fmt, pos) = packed_kind(path, &head).ok_or_else(|| format!("{path}: not a raw EVT 3.0 or DAT file"))?;
    let lead = (8 - pos % 8) % 8;
    if buf.len() < lead + len {
        buf.resize(lead + len, 0);
    }
    let dst = &mut buf[lead..lead + len];
    let part = len.div_ceil(threads.max(1)).max(8 << 20);
    let fr = &f;
    let res: Vec<std::io::Result<()>> = scope_map(dst.chunks_mut(part).enumerate().collect(), |(k, d)| read_at(fr, d, (k * part) as u64));
    for r in res {
        r.map_err(er)?;
    }
    Ok((fmt, lead + pos..lead + len))
}

#[cfg(unix)]
fn read_at(f: &std::fs::File, d: &mut [u8], off: u64) -> std::io::Result<()> {
    std::os::unix::fs::FileExt::read_exact_at(f, d, off)
}

#[cfg(windows)]
fn read_at(f: &std::fs::File, mut d: &mut [u8], mut off: u64) -> std::io::Result<()> {
    while !d.is_empty() {
        let k = std::os::windows::fs::FileExt::seek_read(f, d, off)?;
        if k == 0 {
            return Err(std::io::ErrorKind::UnexpectedEof.into());
        }
        d = &mut d[k..];
        off += k as u64;
    }
    Ok(())
}

pub fn fill_path(path: &str, p: &Params, threads: usize, out: &mut Vec<u8>, buf: &mut Vec<u8>) -> Result<Plan, String> {
    #[cfg(target_os = "linux")]
    if let Some(plan) = fill_mapped(path, p, threads, out)? {
        return Ok(plan);
    }
    let (fmt, r) = read_into(path, threads, buf)?;
    fill(&buf[r], fmt, p, threads, out)
}

#[cfg(target_os = "linux")]
struct Map(*mut libc::c_void, usize);

#[cfg(target_os = "linux")]
impl Drop for Map {
    fn drop(&mut self) {
        unsafe { libc::munmap(self.0, self.1) };
    }
}

#[cfg(target_os = "linux")]
fn fill_mapped(path: &str, p: &Params, threads: usize, out: &mut Vec<u8>) -> Result<Option<Plan>, String> {
    use std::os::unix::io::AsRawFd;
    let er = |e: std::io::Error| format!("{path}: {e}");
    let f = std::fs::File::open(path).map_err(er)?;
    let len = f.metadata().map_err(er)?.len() as usize;
    if len == 0 {
        return Ok(None);
    }
    let a = unsafe { libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ, libc::MAP_PRIVATE, f.as_raw_fd(), 0) };
    if a == libc::MAP_FAILED {
        return Ok(None);
    }
    let m = Map(a, len);
    let b = unsafe { std::slice::from_raw_parts(m.0 as *const u8, len) };
    let (fmt, pos) = packed_kind(path, &b[..len.min(1 << 16)]).ok_or_else(|| format!("{path}: not a raw EVT 3.0 or DAT file"))?;
    if pos % if fmt == Format::Dat { 4 } else { 2 } != 0 {
        return Ok(None);
    }
    fill(&b[pos..], fmt, p, threads, out).map(Some)
}

#[cfg(test)]
mod tests;
