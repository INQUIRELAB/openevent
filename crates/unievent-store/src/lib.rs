pub mod oes2;
pub mod oes5;
pub mod oes6;
use rayon::prelude::*;
use std::fs::File;
use std::os::unix::fs::FileExt;

pub const MAGIC: [u8; 8] = *b"OESTORE1";
pub const VERSION: u32 = 1;
pub const BLOCK_EVENTS: usize = 4096;
pub const MAX_RUN: usize = 64;
pub const HEADER_BYTES: usize = 64;
pub const DIR_ENTRY_BYTES: usize = 32;
pub const BLOCK_HEADER_BYTES: usize = 24;
pub const COL_HEADER_BYTES: usize = 8;
const FLAG_MONOTONIC: u32 = 1;
const FLAG_X_DELTA: u8 = 1;
const FLAG_P_SIGNED: u8 = 2;
const MAX_STEP: i64 = (i32::MAX / 2) as i64;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Event {
    pub x: u16,
    pub y: u16,
    pub p: i16,
    pub pad: u16,
    pub t: i64,
}

#[derive(Debug)]
pub enum Error {
    Polarity(usize),
    Format(&'static str),
    Io(std::io::Error),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Polarity(i) => write!(f, "event {i}: polarity must be all 0/1 or all -1/1"),
            Error::Format(s) => write!(f, "store format: {s}"),
            Error::Io(e) => write!(f, "store io: {e}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Header {
    pub flags: u32,
    pub width: u32,
    pub height: u32,
    pub events: u64,
    pub blocks: u64,
    pub dir_offset: u64,
    pub t_min: i64,
    pub t_max: i64,
}

impl Header {
    pub fn monotonic(&self) -> bool {
        self.flags & FLAG_MONOTONIC != 0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Entry {
    pub offset: u64,
    pub first: u64,
    pub t_min: i64,
    pub t_max: i64,
}

#[inline]
fn rd16(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([b[o], b[o + 1]])
}
#[inline]
fn rd32(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}
#[inline]
fn rd64(b: &[u8], o: usize) -> u64 {
    u64::from_le_bytes(b[o..o + 8].try_into().unwrap())
}

fn width_of(v: u64) -> u32 {
    64 - v.leading_zeros()
}

struct Plan {
    bias: i32,
    w: u32,
    full: u32,
    exc: u64,
}

fn plan(vals: &[i64]) -> Plan {
    if vals.is_empty() {
        return Plan { bias: 0, w: 0, full: 0, exc: 0 };
    }
    let lo = *vals.iter().min().unwrap();
    let hi = *vals.iter().max().unwrap();
    if hi == lo {
        return Plan { bias: lo as i32, w: 0, full: 0, exc: 0 };
    }
    let mut hist = [0u64; 34];
    for &v in vals {
        hist[width_of((v - lo) as u64) as usize] += 1;
    }
    let n = vals.len() as u64;
    let full = width_of((hi - lo) as u64);
    let mut over = [0u64; 34];
    let mut above = 0u64;
    for k in (0..34).rev() {
        over[k] = above;
        above += hist[k];
    }
    let mut best = (u64::MAX, full, 0u64);
    for w in 1..=full {
        let exc = over[w as usize];
        let cost = w as u64 * n + exc * (full as u64 + POS_BITS as u64) + if exc > 0 { 64 } else { 0 };
        if cost < best.0 {
            best = (cost, w, exc);
        }
    }
    Plan { bias: lo as i32, w: best.1, full, exc: best.2 }
}

const POS_BITS: u32 = 12;

fn col_cost(vals: &[i64]) -> u64 {
    let p = plan(vals);
    p.w as u64 * vals.len() as u64 + p.exc * (p.full as u64 + POS_BITS as u64)
}

fn pack(vals: impl Iterator<Item = u64>, w: u32, count: usize) -> Vec<u32> {
    let words = (count * w as usize + 31) / 32 + 1;
    let mut packed = vec![0u32; words];
    let mask = if w >= 32 { u32::MAX as u64 } else { (1u64 << w) - 1 };
    if w > 0 {
        for (i, code) in vals.enumerate() {
            let code = code & mask;
            let bit = i * w as usize;
            let (wi, sh) = (bit >> 5, bit & 31);
            let wide = code << sh;
            packed[wi] |= wide as u32;
            if sh + w as usize > 32 {
                packed[wi + 1] |= (wide >> 32) as u32;
            }
        }
    }
    packed
}

fn put_words(out: &mut Vec<u8>, words: Vec<u32>) {
    for w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
}

fn put_col(out: &mut Vec<u8>, vals: &[i64]) {
    let p = plan(vals);
    let offs: Vec<u64> = vals.iter().map(|&v| (v - p.bias as i64) as u64).collect();
    let exc: Vec<(u64, u64)> = offs.iter().enumerate().filter(|&(_, &u)| width_of(u) > p.w).map(|(i, &u)| (i as u64, u)).collect();
    out.extend_from_slice(&p.bias.to_le_bytes());
    out.push(p.w as u8);
    out.push(p.full as u8);
    out.extend_from_slice(&(exc.len() as u16).to_le_bytes());
    put_words(out, pack(offs.iter().copied(), p.w, offs.len()));
    if !exc.is_empty() {
        put_words(out, pack(exc.iter().map(|e| e.0), POS_BITS, exc.len()));
        put_words(out, pack(exc.iter().map(|e| e.1), p.full, exc.len()));
    }
}

#[inline(always)]
fn unpack_at(base: *const u8, bit: usize, mask: u64) -> u32 {
    let pair = u64::from_le(unsafe { std::ptr::read_unaligned(base.add((bit >> 5) << 2) as *const u64) });
    ((pair >> (bit & 31)) & mask) as u32
}

#[inline(always)]
fn unpack_w<const W: usize>(base: *const u8, bias: u32, out: &mut [i32]) {
    let mask: u64 = if W >= 32 { u32::MAX as u64 } else { (1u64 << W) - 1 };
    for (i, o) in out.iter_mut().enumerate() {
        *o = unpack_at(base, i * W, mask).wrapping_add(bias) as i32;
    }
}

fn unpack_fixed(base: *const u8, w: u32, bias: u32, out: &mut [i32]) {
    macro_rules! go {
        ($($k:literal)*) => {
            match w {
                $($k => unpack_w::<$k>(base, bias, out),)*
                _ => unreachable!(),
            }
        };
    }
    go!(1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32)
}

fn get_col(b: &[u8], at: usize, n: usize, out: &mut [i32]) -> usize {
    let bias = rd32(b, at);
    let w = b[at + 4] as u32;
    let full = b[at + 5] as u32;
    let n_exc = rd16(b, at + 6) as usize;
    let data = at + COL_HEADER_BYTES;
    let words = (n * w as usize + 31) / 32 + 1;
    let out = &mut out[..n];
    if w == 0 {
        out.fill(bias as i32);
        return data + words * 4;
    }
    let src = &b[data..data + words * 4];
    unpack_fixed(src.as_ptr(), w, bias, out);
    let mut at = data + words * 4;
    if n_exc > 0 {
        let pw = (n_exc * POS_BITS as usize + 31) / 32 + 1;
        let vw = (n_exc * full as usize + 31) / 32 + 1;
        let ps = &b[at..at + pw * 4];
        let vs = &b[at + pw * 4..at + (pw + vw) * 4];
        let fmask: u64 = if full >= 32 { u32::MAX as u64 } else { (1u64 << full) - 1 };
        for k in 0..n_exc {
            let i = unpack_at(ps.as_ptr(), k * POS_BITS as usize, (1 << POS_BITS) - 1) as usize;
            out[i] = unpack_at(vs.as_ptr(), k * full as usize, fmask).wrapping_add(bias) as i32;
        }
        at += (pw + vw) * 4;
    }
    at
}

struct Run {
    start: usize,
    len: usize,
}

fn runs_of(ev: &[Event]) -> Vec<Run> {
    let mut runs = Vec::with_capacity(ev.len() / 2 + 1);
    let mut i = 0;
    while i < ev.len() {
        let mut l = 1;
        while i + l < ev.len() && l < MAX_RUN && ev[i + l].t == ev[i].t && ev[i + l].y == ev[i].y {
            l += 1;
        }
        runs.push(Run { start: i, len: l });
        i += l;
    }
    runs
}

fn block_ranges(ev: &[Event], runs: &[Run]) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut r0 = 0;
    let mut n = 0;
    for (r, run) in runs.iter().enumerate() {
        let step_ok = r == r0 || (ev[run.start].t - ev[runs[r - 1].start].t).abs() <= MAX_STEP;
        if r > r0 && (n + run.len > BLOCK_EVENTS || !step_ok) {
            out.push((r0, r));
            r0 = r;
            n = 0;
        }
        n += run.len;
    }
    if r0 < runs.len() {
        out.push((r0, runs.len()));
    }
    out
}

fn encode_block(ev: &[Event], runs: &[Run], signed: bool) -> Vec<u8> {
    let first = &ev[runs[0].start];
    let n_ev: usize = runs.iter().map(|r| r.len).sum();
    let nr = runs.len();
    let mut dt = Vec::with_capacity(nr);
    let mut dy = Vec::with_capacity(nr);
    let mut xa = Vec::with_capacity(nr);
    let mut xd = Vec::with_capacity(nr);
    let mut ln = Vec::with_capacity(nr);
    let mut dx = Vec::with_capacity(n_ev - nr);
    let (mut pt, mut py, mut px) = (first.t, first.y as i64, first.x as i64);
    for run in runs {
        let e = &ev[run.start];
        dt.push(e.t - pt);
        dy.push(e.y as i64 - py);
        xa.push(e.x as i64);
        xd.push(e.x as i64 - px);
        ln.push(run.len as i64 - 1);
        pt = e.t;
        py = e.y as i64;
        px = e.x as i64;
        for k in 1..run.len {
            dx.push(ev[run.start + k].x as i64 - ev[run.start + k - 1].x as i64);
        }
    }
    let delta = col_cost(&xd) < col_cost(&xa);
    let mut out = Vec::with_capacity(n_ev * 3 + 128);
    out.extend_from_slice(&(n_ev as u16).to_le_bytes());
    out.extend_from_slice(&(nr as u16).to_le_bytes());
    out.push(if delta { FLAG_X_DELTA } else { 0 } | if signed { FLAG_P_SIGNED } else { 0 });
    out.extend_from_slice(&[0, 0, 0]);
    out.extend_from_slice(&first.t.to_le_bytes());
    out.extend_from_slice(&first.y.to_le_bytes());
    out.extend_from_slice(&first.x.to_le_bytes());
    out.extend_from_slice(&[0, 0, 0, 0]);
    put_col(&mut out, &dt);
    put_col(&mut out, &dy);
    put_col(&mut out, if delta { &xd } else { &xa });
    put_col(&mut out, &ln);
    put_col(&mut out, &dx);
    let mut pw = vec![0u32; (n_ev + 31) / 32];
    let mut i = 0;
    for run in runs {
        for k in 0..run.len {
            if ev[run.start + k].p > 0 {
                pw[i >> 5] |= 1 << (i & 31);
            }
            i += 1;
        }
    }
    for w in pw {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

pub fn encode(ev: &[Event], width: u32, height: u32) -> Result<Vec<u8>, Error> {
    let signed = ev.par_iter().any(|e| e.p < 0);
    if let Some(i) = ev.par_iter().position_first(|e| if signed { e.p != -1 && e.p != 1 } else { e.p != 0 && e.p != 1 }) {
        return Err(Error::Polarity(i));
    }
    let monotonic = ev.par_windows(2).all(|w| w[0].t <= w[1].t);
    let runs = runs_of(ev);
    let ranges = block_ranges(ev, &runs);
    let bodies: Vec<Vec<u8>> = ranges.par_iter().map(|&(a, b)| encode_block(ev, &runs[a..b], signed)).collect();
    let total: usize = bodies.iter().map(|b| b.len()).sum();
    let mut out = Vec::with_capacity(HEADER_BYTES + total + ranges.len() * DIR_ENTRY_BYTES);
    out.resize(HEADER_BYTES, 0);
    let mut dir = Vec::with_capacity(ranges.len() * DIR_ENTRY_BYTES);
    let (mut gmin, mut gmax) = (i64::MAX, i64::MIN);
    for (&(a, b), body) in ranges.iter().zip(bodies.iter()) {
        let s = runs[a].start;
        let e = runs[b - 1].start + runs[b - 1].len;
        let (mut lo, mut hi) = (i64::MAX, i64::MIN);
        for q in &ev[s..e] {
            lo = lo.min(q.t);
            hi = hi.max(q.t);
        }
        gmin = gmin.min(lo);
        gmax = gmax.max(hi);
        dir.extend_from_slice(&(out.len() as u64).to_le_bytes());
        dir.extend_from_slice(&(s as u64).to_le_bytes());
        dir.extend_from_slice(&lo.to_le_bytes());
        dir.extend_from_slice(&hi.to_le_bytes());
        out.extend_from_slice(body);
    }
    let dir_offset = out.len() as u64;
    out.extend_from_slice(&dir);
    if ev.is_empty() {
        gmin = 0;
        gmax = 0;
    }
    let mut h = Vec::with_capacity(HEADER_BYTES);
    h.extend_from_slice(&MAGIC);
    h.extend_from_slice(&VERSION.to_le_bytes());
    h.extend_from_slice(&(if monotonic { FLAG_MONOTONIC } else { 0 }).to_le_bytes());
    h.extend_from_slice(&width.to_le_bytes());
    h.extend_from_slice(&height.to_le_bytes());
    h.extend_from_slice(&(ev.len() as u64).to_le_bytes());
    h.extend_from_slice(&(ranges.len() as u64).to_le_bytes());
    h.extend_from_slice(&dir_offset.to_le_bytes());
    h.extend_from_slice(&gmin.to_le_bytes());
    h.extend_from_slice(&gmax.to_le_bytes());
    out[..HEADER_BYTES].copy_from_slice(&h);
    Ok(out)
}

pub fn header(b: &[u8]) -> Result<Header, Error> {
    if b.len() < HEADER_BYTES || b[..8] != MAGIC {
        return Err(Error::Format("bad magic"));
    }
    if rd32(b, 8) != VERSION {
        return Err(Error::Format("unknown version"));
    }
    Ok(Header {
        flags: rd32(b, 12),
        width: rd32(b, 16),
        height: rd32(b, 20),
        events: rd64(b, 24),
        blocks: rd64(b, 32),
        dir_offset: rd64(b, 40),
        t_min: rd64(b, 48) as i64,
        t_max: rd64(b, 56) as i64,
    })
}

pub fn directory(dir: &[u8], blocks: usize) -> Vec<Entry> {
    (0..blocks)
        .map(|i| {
            let o = i * DIR_ENTRY_BYTES;
            Entry { offset: rd64(dir, o), first: rd64(dir, o + 8), t_min: rd64(dir, o + 16) as i64, t_max: rd64(dir, o + 24) as i64 }
        })
        .collect()
}

pub fn block_events(block: &[u8]) -> usize {
    rd16(block, 0) as usize
}

pub fn decode_block(b: &[u8], out: &mut [Event]) -> usize {
    let n_ev = rd16(b, 0) as usize;
    let nr = rd16(b, 2) as usize;
    let delta = b[4] & FLAG_X_DELTA != 0;
    let signed = b[4] & FLAG_P_SIGNED != 0;
    let t = rd64(b, 8) as i64;
    let y = rd16(b, 16) as i32;
    let x0 = rd16(b, 18) as i32;
    SCRATCH.with(|c| {
        let mut g = c.borrow_mut();
        let (dt, rest) = g.split_at_mut(BLOCK_EVENTS);
        let (dy, rest) = rest.split_at_mut(BLOCK_EVENTS);
        let (xc, rest) = rest.split_at_mut(BLOCK_EVENTS);
        let (ln, dx) = rest.split_at_mut(BLOCK_EVENTS);
        decode_cols(b, n_ev, nr, delta, signed, (t, y, x0), dt, dy, xc, ln, dx, out)
    })
}

thread_local! {
    static SCRATCH: std::cell::RefCell<Vec<i32>> = std::cell::RefCell::new(vec![0i32; 5 * BLOCK_EVENTS]);
}

#[allow(clippy::too_many_arguments)]
fn decode_cols(b: &[u8], n_ev: usize, nr: usize, delta: bool, signed: bool, start: (i64, i32, i32), dt: &mut [i32], dy: &mut [i32], xc: &mut [i32], ln: &mut [i32], dx: &mut [i32], out: &mut [Event]) -> usize {
    let (mut t, mut y, mut x0) = start;
    let mut at = BLOCK_HEADER_BYTES;
    at = get_col(b, at, nr, dt);
    at = get_col(b, at, nr, dy);
    at = get_col(b, at, nr, xc);
    at = get_col(b, at, nr, ln);
    at = get_col(b, at, n_ev - nr, dx);
    let pol = &b[at..at + 4 * ((n_ev + 31) / 32)];
    let out = &mut out[..n_ev];
    let dt = &dt[..nr];
    let dy = &dy[..nr];
    let xc = &xc[..nr];
    let ln = &ln[..nr];
    let pb = pol.as_ptr();
    let (pm, pa) = if signed { (2i16, -1i16) } else { (1, 0) };
    let bit = |i: usize| -> i16 { unsafe { ((*pb.add(i >> 3) >> (i & 7)) & 1) as i16 * pm + pa } };
    let op = out.as_mut_ptr();
    if nr == n_ev {
        for r in 0..nr {
            t += dt[r] as i64;
            y += dy[r];
            x0 = if delta { x0 + xc[r] } else { xc[r] };
            unsafe { *op.add(r) = Event { x: x0 as u16, y: y as u16, p: bit(r), pad: 0, t } };
        }
        return n_ev;
    }
    let dx = &dx[..n_ev - nr];
    let mut e = 0usize;
    let mut d = 0usize;
    for r in 0..nr {
        t += dt[r] as i64;
        y += dy[r];
        x0 = if delta { x0 + xc[r] } else { xc[r] };
        let len = ln[r] as usize + 1;
        let mut x = x0;
        unsafe { *op.add(e) = Event { x: x as u16, y: y as u16, p: bit(e), pad: 0, t } };
        for k in 1..len {
            x += unsafe { *dx.get_unchecked(d) };
            d += 1;
            unsafe { *op.add(e + k) = Event { x: x as u16, y: y as u16, p: bit(e + k), pad: 0, t } };
        }
        e += len;
    }
    assert!(e == n_ev && d == dx.len());
    n_ev
}

struct SendPtr(*mut Event);
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}

pub fn decode(b: &[u8]) -> Result<Vec<Event>, Error> {
    let h = header(b)?;
    let dir = directory(&b[h.dir_offset as usize..], h.blocks as usize);
    let n = h.events as usize;
    let mut out: Vec<Event> = Vec::with_capacity(n);
    let ptr = SendPtr(out.as_mut_ptr());
    let ends: Vec<u64> = dir.iter().skip(1).map(|e| e.offset).chain(std::iter::once(h.dir_offset)).collect();
    dir.par_iter().zip(ends.par_iter()).for_each(|(e, &end)| {
        let p = &ptr;
        let blk = &b[e.offset as usize..end as usize];
        let m = block_events(blk);
        let dst = unsafe { std::slice::from_raw_parts_mut(p.0.add(e.first as usize), m) };
        decode_block(blk, dst);
    });
    unsafe { out.set_len(n) };
    Ok(out)
}

pub fn decode_serial_into(b: &[u8], out: &mut [Event]) -> Result<usize, Error> {
    let h = header(b)?;
    let n = h.events as usize;
    if out.len() < n {
        return Err(Error::Format("output too small"));
    }
    let dir = directory(&b[h.dir_offset as usize..], h.blocks as usize);
    for (i, e) in dir.iter().enumerate() {
        let end = if i + 1 < dir.len() { dir[i + 1].offset } else { h.dir_offset } as usize;
        decode_block(&b[e.offset as usize..end], &mut out[e.first as usize..]);
    }
    Ok(n)
}

pub fn for_each_block(b: &[u8], mut f: impl FnMut(&[Event])) -> Result<usize, Error> {
    let h = header(b)?;
    let dir = directory(&b[h.dir_offset as usize..], h.blocks as usize);
    let mut buf = vec![Event::default(); BLOCK_EVENTS];
    for (i, e) in dir.iter().enumerate() {
        let end = if i + 1 < dir.len() { dir[i + 1].offset } else { h.dir_offset } as usize;
        let m = decode_block(&b[e.offset as usize..end], &mut buf);
        f(&buf[..m]);
    }
    Ok(h.events as usize)
}

pub fn decode_serial(b: &[u8]) -> Result<Vec<Event>, Error> {
    let h = header(b)?;
    let dir = directory(&b[h.dir_offset as usize..], h.blocks as usize);
    let n = h.events as usize;
    let mut out: Vec<Event> = Vec::with_capacity(n);
    unsafe { out.set_len(n) };
    for (i, e) in dir.iter().enumerate() {
        let end = if i + 1 < dir.len() { dir[i + 1].offset } else { h.dir_offset } as usize;
        let blk = &b[e.offset as usize..end];
        let m = block_events(blk);
        decode_block(blk, &mut out[e.first as usize..e.first as usize + m]);
    }
    Ok(out)
}

pub struct Store {
    file: File,
    pub header: Header,
    pub dir: Vec<Entry>,
    buf: Vec<u8>,
}

impl Store {
    pub fn open(path: &str) -> Result<Store, Error> {
        let file = File::open(path)?;
        let mut hb = [0u8; HEADER_BYTES];
        file.read_exact_at(&mut hb, 0)?;
        let header = header(&hb)?;
        let mut db = vec![0u8; header.blocks as usize * DIR_ENTRY_BYTES];
        file.read_exact_at(&mut db, header.dir_offset)?;
        let dir = directory(&db, header.blocks as usize);
        Ok(Store { file, header, dir, buf: Vec::new() })
    }

    fn end_of(&self, i: usize) -> u64 {
        if i + 1 < self.dir.len() { self.dir[i + 1].offset } else { self.header.dir_offset }
    }

    pub fn blocks_for(&self, t0: i64, t1: i64) -> (usize, usize) {
        let a = self.dir.partition_point(|e| e.t_max < t0);
        let b = self.dir.partition_point(|e| e.t_min < t1);
        (a, b.max(a))
    }

    pub fn window(&mut self, t0: i64, t1: i64) -> Result<Vec<Event>, Error> {
        if !self.header.monotonic() {
            return Err(Error::Format("window needs nondecreasing timestamps"));
        }
        let (a, b) = self.blocks_for(t0, t1);
        if a >= b {
            return Ok(Vec::new());
        }
        let lo = self.dir[a].offset;
        let hi = self.end_of(b - 1);
        self.buf.resize((hi - lo) as usize, 0);
        self.file.read_exact_at(&mut self.buf, lo)?;
        let n = (self.dir.get(b).map(|e| e.first).unwrap_or(self.header.events) - self.dir[a].first) as usize;
        let mut out: Vec<Event> = Vec::with_capacity(n);
        let ptr = SendPtr(out.as_mut_ptr());
        let base = self.dir[a].first;
        let buf = &self.buf;
        let ends: Vec<u64> = (a..b).map(|i| self.end_of(i)).collect();
        let job = |(i, &end): (usize, &u64)| {
            let p = &ptr;
            let e = &self.dir[a + i];
            let blk = &buf[(e.offset - lo) as usize..(end - lo) as usize];
            let m = block_events(blk);
            let dst = unsafe { std::slice::from_raw_parts_mut(p.0.add((e.first - base) as usize), m) };
            decode_block(blk, dst);
        };
        if b - a > 8 {
            ends.par_iter().enumerate().for_each(job);
        } else {
            ends.iter().enumerate().for_each(job);
        }
        unsafe { out.set_len(n) };
        let s = out.partition_point(|e| e.t < t0);
        let f = out.partition_point(|e| e.t < t1);
        out.truncate(f);
        out.drain(..s);
        Ok(out)
    }

    pub fn read_all(&mut self) -> Result<Vec<Event>, Error> {
        let mut b = vec![0u8; self.header.dir_offset as usize + self.dir.len() * DIR_ENTRY_BYTES];
        self.file.read_exact_at(&mut b, 0)?;
        decode(&b)
    }
}

pub fn decode_any(b: &[u8]) -> Result<Vec<Event>, Error> {
    if b.len() >= 8 && b[..8] == oes5::MAGIC5 {
        return oes5::decode5(b);
    }
    if b.len() >= 8 && b[..8] == oes2::MAGIC2 {
        return oes2::decode2(b);
    }
    decode(b)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(s: &mut u64) -> u64 {
        *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *s >> 33
    }

    fn sample(n: usize, seed: u64) -> Vec<Event> {
        let mut s = seed;
        let mut t = 1_000i64;
        let mut v = Vec::with_capacity(n);
        while v.len() < n {
            let r = lcg(&mut s);
            if r % 4 == 0 {
                t += (lcg(&mut s) % 50) as i64;
            }
            if r % 997 == 0 {
                t += 5_000_000_000;
            }
            let y = (lcg(&mut s) % 720) as u16;
            let mut x = (lcg(&mut s) % 1200) as u16;
            let k = 1 + (lcg(&mut s) % 9) as usize;
            for _ in 0..k {
                if v.len() == n {
                    break;
                }
                v.push(Event { x, y, p: (lcg(&mut s) & 1) as i16, pad: 0, t });
                x = (x + 1 + (lcg(&mut s) % 3) as u16).min(1279);
            }
        }
        v
    }

    #[test]
    fn round_trip_parallel_and_serial() {
        for &n in &[0usize, 1, 2, 4095, 4096, 4097, 100_000] {
            let ev = sample(n, n as u64 + 7);
            let b = encode(&ev, 1280, 720).unwrap();
            assert_eq!(decode(&b).unwrap(), ev);
            assert_eq!(decode_serial(&b).unwrap(), ev);
        }
    }

    #[test]
    fn extremes_and_nonmonotonic() {
        let ev = vec![
            Event { x: 1279, y: 719, p: 0, pad: 0, t: 0 },
            Event { x: 0, y: 719, p: 1, pad: 0, t: 0 },
            Event { x: 0, y: 0, p: 1, pad: 0, t: -5 },
            Event { x: 65535, y: 65535, p: 0, pad: 0, t: i64::MAX / 4 },
            Event { x: 3, y: 3, p: 1, pad: 0, t: i64::MIN / 4 },
        ];
        let b = encode(&ev, 65535, 65535).unwrap();
        assert!(!header(&b).unwrap().monotonic());
        assert_eq!(decode(&b).unwrap(), ev);
    }

    #[test]
    fn polarity_sets() {
        let ev = vec![Event { x: 1, y: 1, p: 0, pad: 0, t: 0 }, Event { x: 1, y: 1, p: -1, pad: 0, t: 1 }];
        assert!(matches!(encode(&ev, 2, 2), Err(Error::Polarity(0))));
        let ev = vec![Event { x: 1, y: 1, p: 2, pad: 0, t: 0 }];
        assert!(matches!(encode(&ev, 2, 2), Err(Error::Polarity(0))));
        let mut ev = sample(9000, 5);
        for e in ev.iter_mut() {
            e.p = 2 * e.p - 1;
        }
        let b = encode(&ev, 1280, 720).unwrap();
        assert_eq!(decode(&b).unwrap(), ev);
    }

    #[test]
    fn isolated_blocks_decode_alone() {
        let ev = sample(50_000, 3);
        let b = encode(&ev, 1280, 720).unwrap();
        let h = header(&b).unwrap();
        let dir = directory(&b[h.dir_offset as usize..], h.blocks as usize);
        for i in (0..dir.len()).rev() {
            let end = if i + 1 < dir.len() { dir[i + 1].offset } else { h.dir_offset } as usize;
            let copy = b[dir[i].offset as usize..end].to_vec();
            let mut out = vec![Event::default(); block_events(&copy)];
            decode_block(&copy, &mut out);
            assert_eq!(&out[..], &ev[dir[i].first as usize..dir[i].first as usize + out.len()]);
        }
    }

    #[test]
    fn windows_match_filter() {
        let mut ev = sample(200_000, 11);
        ev.sort_by_key(|e| e.t);
        let b = encode(&ev, 1280, 720).unwrap();
        let path = std::env::temp_dir().join(format!("store_test_{}.oes", std::process::id()));
        std::fs::write(&path, &b).unwrap();
        let mut s = Store::open(path.to_str().unwrap()).unwrap();
        let (t0, t1) = (ev[0].t, ev[ev.len() - 1].t);
        for k in 0..50i64 {
            let a = t0 + (t1 - t0) * k / 50;
            let w = 33_000 + k * 1000;
            let want: Vec<Event> = ev.iter().copied().filter(|e| e.t >= a && e.t < a + w).collect();
            assert_eq!(s.window(a, a + w).unwrap(), want);
        }
        assert_eq!(s.window(t1 + 1, t1 + 10).unwrap(), vec![]);
        assert_eq!(s.read_all().unwrap(), ev);
        std::fs::remove_file(path).unwrap();
    }
}
