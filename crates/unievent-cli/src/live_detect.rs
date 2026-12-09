use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::io::Write;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{channel, sync_channel};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};
use unievent_backend::{Backend, Poll};
use unievent_backend_imx636::capture::decoder;
use unievent_backend_imx636::control::{Setting, ADJUSTABLE};
use unievent_backend_imx636::protocol::BIASES;
use unievent_backend_imx636::{Imx636, Options};
use unievent_contract::Record;
use unievent_core::{ClockEpoch, Sink, Timestamp};
use unievent_evt::evt3::{Evt3Highs, Evt3Seam, VectorBase};
use unievent_evt::{Decoder, Evt3Decoder};
use super::replay;
use unievent_gpu::live::{Geometry, LiveFill, Win as GWin, MAXW};

static DS2_ON: AtomicBool = AtomicBool::new(false);

#[inline(always)]
fn geo() -> (usize, usize, bool) {
    if DS2_ON.load(Ordering::Relaxed) { (640, 384, true) } else { (320, 256, false) }
}

const CLIP: f32 = 10.0;
const BIN_US: i64 = 100;
const PIPE: usize = 4;
const LOOK: usize = 4 << 10;

#[derive(Clone, Copy)]
enum Op {
    Seg(u32, u32, u32, u32),
    Close,
}

#[inline(always)]
fn scatter(buf: *mut u8, w: u64, tb: usize, bins: usize) {
    let (tensor_w, tensor_h, ds2) = geo();
    let ys = (w >> 46 & 0x1FF) as usize;
    if ys >= tensor_h {
        return;
    }
    let base = ((w >> 55 & 1) as usize * bins + tb) * tensor_h * tensor_w + ys * tensor_w;
    let mut m = w & 0xF_FFFF_FFFF;
    let mut xs = (w >> 36 & 0x3FF) as usize;
    if ds2 {
        while m != 0 {
            let x = xs + (m.trailing_zeros() >> 1) as usize;
            m &= m - 1;
            if x < tensor_w {
                unsafe {
                    let v = buf.add(base + x);
                    *v = (*v + 1).min(CLIP as u8);
                }
            }
        }
        return;
    }
    while m != 0 {
        let k = (m.trailing_zeros() >> 2) as usize;
        m >>= 4 * k;
        xs += k;
        let c = (m & 0xF) as u8;
        m >>= 4;
        if xs < tensor_w {
            unsafe {
                let v = buf.add(base + xs);
                *v = (*v + c).min(CLIP as u8);
            }
        }
        xs += 1;
    }
}

#[inline(always)]
fn scatter_f32(buf: *mut f32, w: u64, tb: usize, bins: usize) {
    let (tensor_w, tensor_h, ds2) = geo();
    let ys = (w >> 46 & 0x1FF) as usize;
    if ys >= tensor_h {
        return;
    }
    let base = ((w >> 55 & 1) as usize * bins + tb) * tensor_h * tensor_w + ys * tensor_w;
    let mut m = w & 0xF_FFFF_FFFF;
    let mut xs = (w >> 36 & 0x3FF) as usize;
    if ds2 {
        while m != 0 {
            let x = xs + (m.trailing_zeros() >> 1) as usize;
            m &= m - 1;
            if x < tensor_w {
                unsafe {
                    let v = buf.add(base + x);
                    *v = (*v + 1.0).min(CLIP);
                }
            }
        }
        return;
    }
    while m != 0 {
        let k = (m.trailing_zeros() >> 2) as usize;
        m >>= 4 * k;
        xs += k;
        let c = (m & 0xF) as u8;
        m >>= 4;
        if xs < tensor_w {
            unsafe {
                let v = buf.add(base + xs);
                *v = (*v + f32::from(c)).min(CLIP);
            }
        }
        xs += 1;
    }
}

const DIRECT: u32 = 1 << 31;

#[derive(Clone, Copy)]
struct Vrec {
    t: i64,
    w: u64,
}

#[inline(always)]
fn pack(x0: u16, y: u16, p: u8, mask: u32) -> u64 {
    let ds2 = geo().2;
    if ds2 {
        let m = if y & 1 == 1 { (u64::from(mask) << (x0 & 1)) >> 1 & 0x5_5555_5555 } else { 0 };
        return m | u64::from(x0 >> 1) << 36 | u64::from(y >> 1) << 46 | u64::from(p & 1) << 55 | u64::from(mask.count_ones()) << 56;
    }
    let m = u64::from(mask) << (x0 & 3);
    let v = m - ((m >> 1) & 0x5555_5555_5555_5555);
    let v = (v & 0x3333_3333_3333_3333) + ((v >> 2) & 0x3333_3333_3333_3333);
    v | u64::from(x0 >> 2) << 36 | u64::from(y >> 2) << 46 | u64::from(p & 1) << 55 | u64::from(mask.count_ones()) << 56
}

struct Col {
    v: Vec<Vrec>,
    epochs: u32,
}

impl Sink for Col {
    #[inline(always)]
    fn cd_vector(&mut self, x0: u16, y: u16, p: u8, t: Timestamp, mask: u32) {
        self.v.push(Vrec { t, w: pack(x0, y, p, mask) });
    }
    #[inline(always)]
    fn cd(&mut self, x: u16, y: u16, p: u8, t: Timestamp) {
        let w = if geo().2 {
            u64::from(x & y & 1) | u64::from(x >> 1) << 36 | u64::from(y >> 1) << 46 | u64::from(p & 1) << 55 | 1 << 56
        } else {
            1 | u64::from(x >> 2) << 36 | u64::from(y >> 2) << 46 | u64::from(p & 1) << 55 | 1 << 56
        };
        self.v.push(Vrec { t, w });
    }
    fn trigger(&mut self, _: Timestamp, _: u8, _: bool) {}
    fn others(&mut self, _: Timestamp, _: u16, _: u32) {}
    fn clock_epoch(&mut self, _: ClockEpoch, _: i64) {
        self.epochs += 1;
    }
    fn flush(&mut self) {}
}

struct Nop;

impl Sink for Nop {
    #[inline(always)]
    fn cd_vector(&mut self, _: u16, _: u16, _: u8, _: Timestamp, _: u32) {}
    fn trigger(&mut self, _: Timestamp, _: u8, _: bool) {}
    fn others(&mut self, _: Timestamp, _: u16, _: u32) {}
    fn clock_epoch(&mut self, _: ClockEpoch, _: i64) {}
    fn flush(&mut self) {}
}

struct Item {
    raw: Vec<u8>,
    h: i64,
    look: Vec<u8>,
    entry: Option<(u64, u64)>,
    seq: usize,
    tick: Option<i64>,
}

struct Out {
    seq: usize,
    wi: usize,
    raw: Vec<u8>,
    h: i64,
    v: Vec<Vrec>,
    cum: Vec<u32>,
    mono: bool,
    spec: Option<(Evt3Seam, Evt3Decoder, VectorBase, bool)>,
    tick: Option<i64>,
}

#[derive(Default)]
struct Gate {
    on: bool,
    admit: Mutex<std::collections::HashMap<i64, Option<i64>>>,
}

impl Gate {
    fn skipped(&self, end: i64) -> bool {
        self.on && matches!(self.admit.lock().unwrap().get(&end), Some(None))
    }
    fn due(&self, end: i64) -> Option<i64> {
        self.admit.lock().unwrap().get(&end).copied().flatten()
    }
}

struct Policy {
    budget_ns: i64,
    ready_ns: f64,
    serve_ns: f64,
    free_at: i64,
    inflight: std::collections::HashMap<i64, i64>,
    recent: std::collections::VecDeque<(i64, bool)>,
    next: Option<(usize, i64)>,
    admitted: u64,
    skipped: u64,
    last: Option<(i64, bool)>,
    spaced: u64,
    spacing: f64,
    query: Option<QueryClock>,
    skip_ns: i64,
}

#[derive(Default)]
struct QueryClock {
    times: Vec<i64>,
    seen: usize,
    fixed: i64,
    period: i64,
    anchor: Option<i64>,
    lock_at: Option<i64>,
    relocks: u64,
    before_lock: u64,
}

impl QueryClock {
    fn observe(&mut self, qi: i64) {
        if self.anchor == Some(qi) {
            return;
        }
        if self.fixed > 0 {
            self.period = self.fixed;
        } else if let Some(a) = self.anchor {
            let d = qi - a;
            if d > 0 {
                self.period = if self.period == 0 { d } else { self.period.min(d) };
            }
        }
        if let Some(a) = self.anchor {
            if self.period > 0 && (qi - a).rem_euclid(self.period) != 0 {
                self.relocks += 1;
            }
        }
        self.anchor = Some(qi);
        if self.period > 0 && self.lock_at.is_none() {
            self.lock_at = Some(qi);
        }
    }

    fn arrive(&mut self, now: i64, index: impl Fn(i64) -> i64) {
        while self.seen < self.times.len() && self.times[self.seen] <= now {
            let qi = index(self.times[self.seen]);
            self.seen += 1;
            self.observe(qi);
        }
    }

    fn ahead(&self, qi: i64) -> Option<(i64, i64)> {
        let a = self.anchor?;
        (self.period > 0).then(|| ((a - qi).rem_euclid(self.period), self.period))
    }
}

fn latest_start_late(now: i64, close: i64, latest_ns: i64, deadline_ns: i64) -> bool {
    now + latest_ns - close > deadline_ns
}

fn nearest(ends: &[i64], t: i64) -> i64 {
    let k = ends.partition_point(|&x| x < t);
    if k > 0 && (k == ends.len() || t - ends[k - 1] <= ends[k] - t) { k as i64 - 1 } else { k as i64 }
}

impl Policy {
    fn learn(&mut self, end: i64, buf: bool, got: i64, close: i64, ack: i64, done: i64, due: Option<i64>) {
        let Some(fin) = self.inflight.remove(&end) else { return };
        if !buf {
            return;
        }
        if let Some(c) = due {
            let ready = close + (ack - got).max(0) - c;
            self.ready_ns += 0.25 * (ready as f64 - self.ready_ns);
        }
        if done <= 0 {
            return;
        }
        self.serve_ns += 0.25 * ((done - ack) as f64 - self.serve_ns);
        if done > fin {
            self.free_at += done - fin;
        }
    }

    fn decide(&mut self, end: i64, c: i64) -> bool {
        let ready = c + self.ready_ns as i64;
        let fin = ready.max(self.free_at) + self.serve_ns as i64;
        let tight = self.last.is_some_and(|(lc, la)| la && self.serve_ns * self.spacing > (c - lc) as f64);
        let admit = !tight && (self.inflight.is_empty() || (self.free_at <= ready && fin - c <= self.budget_ns));
        self.spaced += u64::from(tight);
        self.last = Some((c, admit));
        if admit {
            self.free_at = fin;
            self.inflight.insert(end, fin);
            self.admitted += 1;
        } else {
            self.skipped += 1;
        }
        admit
    }

    fn decide_query(&mut self, end: i64, c: i64, on: bool, c_next: i64) -> bool {
        let ready = c + self.ready_ns as i64;
        let fin = ready.max(self.free_at) + self.serve_ns as i64;
        let admit = if on { self.skip_ns <= 0 || fin - c <= self.skip_ns } else { fin <= c_next };
        self.last = Some((c, admit));
        if admit {
            self.free_at = fin;
            self.inflight.insert(end, fin);
            self.admitted += 1;
        } else {
            self.skipped += 1;
        }
        admit
    }
}

#[derive(Default)]
struct Chain {
    at: Option<(u64, u64)>,
    based: bool,
    broken: bool,
}

impl Chain {
    fn step(&mut self, h: &Evt3Highs) {
        if self.broken {
            return;
        }
        if h.serial {
            (self.broken, self.at) = (true, None);
            return;
        }
        match self.at {
            Some(a) => match Evt3Decoder::after_highs(a, h) {
                Some(n) => self.at = Some(n),
                None => (self.broken, self.at) = (true, None),
            },
            None if h.first.is_some() => {
                if self.based {
                    self.broken = true;
                } else {
                    (self.based, self.at) = (true, Some((h.last, h.wraps)));
                }
            }
            None => {}
        }
    }
}

fn pin_from_env(role: usize) {
    let Some(cpu) = std::env::var("LIVE_CPUS").ok().and_then(|v| v.split(',').nth(role).and_then(|c| c.trim().parse::<usize>().ok())) else { return };
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_SET(cpu, &mut set);
        libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
    }
}

pub fn wants(args: &[String]) -> bool {
    args.first().is_some_and(|c| c == "live-detect")
}

#[derive(Clone, Copy)]
struct Buf(*mut f32);
unsafe impl Send for Buf {}

#[derive(Clone, Copy)]
struct Cnt(*mut u8);
unsafe impl Send for Cnt {}

fn publish(c: Cnt, b: Buf, n: usize) {
    let (c, b) = unsafe { (std::slice::from_raw_parts_mut(c.0, n), std::slice::from_raw_parts_mut(b.0, n)) };
    for (o, &v) in b.iter_mut().zip(c.iter()) {
        *o = f32::from(v);
    }
    c.fill(0);
}

fn addns(a: &AtomicU64, t: Instant) {
    a.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
}

fn publish_sum(cs: &[Cnt], b: Buf, n: usize) {
    let (c0, b) = unsafe { (std::slice::from_raw_parts_mut(cs[0].0, n), std::slice::from_raw_parts_mut(b.0, n)) };
    for c in &cs[1..] {
        let c = unsafe { std::slice::from_raw_parts_mut(c.0, n) };
        for (a, x) in c0.iter_mut().zip(c.iter_mut()) {
            *a += *x;
            *x = 0;
        }
    }
    for (ob, ab) in b.chunks_mut(64).zip(c0.chunks_mut(64)) {
        if ab.iter().fold(0u8, |x, &y| x | y) == 0 {
            continue;
        }
        for (o, a) in ob.iter_mut().zip(ab.iter_mut()) {
            *o = f32::from((*a).min(CLIP as u8));
            *a = 0;
        }
    }
}

type OpenFn = unsafe extern "C" fn(*const c_char, c_int, *mut c_char, c_int) -> *mut c_void;
type InputFn = unsafe extern "C" fn(*mut c_void, c_int) -> *mut f32;
type SizeFn = unsafe extern "C" fn(*mut c_void) -> usize;
type DevFn = unsafe extern "C" fn(*mut c_void, c_int) -> *mut c_void;
type PredsFn = unsafe extern "C" fn(*mut c_void) -> *const f32;
type StepFn = unsafe extern "C" fn(*mut c_void, c_int) -> c_int;
type RunFn = unsafe extern "C" fn(*mut c_void) -> c_int;
type NmsFn = unsafe extern "C" fn(*const f32, usize, c_int, f32, f32) -> c_int;
type NmsOutFn = unsafe extern "C" fn(*const f32, usize, c_int, f32, f32, *mut f32, c_int) -> c_int;

struct Trt {
    reset: Option<RunFn>,
    nms: Option<NmsFn>,
    nms_out: Option<NmsOutFn>,
    ctx: *mut c_void,
    preds: PredsFn,
    preds_floats: SizeFn,
    upload: StepFn,
    run: RunFn,
}
unsafe impl Send for Trt {}

fn load(shim: &str, engine: &str, nbuf: usize) -> Result<(Trt, Vec<Buf>, usize, Vec<u64>), String> {
    let c = |s: &str| CString::new(s).map_err(|e| e.to_string());
    unsafe {
        let lib = libc::dlopen(c(shim)?.as_ptr(), libc::RTLD_NOW);
        if lib.is_null() {
            return Err(format!("dlopen {shim}: {}", CStr::from_ptr(libc::dlerror()).to_string_lossy()));
        }
        let sym = |n: &str| -> Result<*mut c_void, String> {
            let p = libc::dlsym(lib, c(n)?.as_ptr());
            if p.is_null() { Err(format!("{shim} has no {n}")) } else { Ok(p) }
        };
        let open: OpenFn = std::mem::transmute(sym("trt_open")?);
        let input: InputFn = std::mem::transmute(sym("trt_input")?);
        let input_floats: SizeFn = std::mem::transmute(sym("trt_input_floats")?);
        let mut err = [0 as c_char; 512];
        let ctx = open(c(engine)?.as_ptr(), nbuf as c_int, err.as_mut_ptr(), err.len() as c_int);
        if ctx.is_null() {
            return Err(format!("{engine}: {}", CStr::from_ptr(err.as_ptr()).to_string_lossy()));
        }
        let floats = input_floats(ctx);
        let bufs = (0..nbuf).map(|b| Buf(input(ctx, b as c_int))).collect();
        let devs: Vec<u64> = match sym("trt_input_dev") {
            Ok(p) => {
                let dev: DevFn = std::mem::transmute(p);
                (0..nbuf).map(|b| dev(ctx, b as c_int) as u64).collect()
            }
            Err(_) => Vec::new(),
        };
        let devs = if devs.iter().all(|&d| d != 0) { devs } else { Vec::new() };
        let t = Trt { reset: sym("trt_reset").ok().map(|p| std::mem::transmute(p)), nms: sym("trt_nms").ok().map(|p| std::mem::transmute(p)), nms_out: sym("trt_nms_out").ok().map(|p| std::mem::transmute(p)), ctx, preds: std::mem::transmute(sym("trt_preds")?), preds_floats: std::mem::transmute(sym("trt_preds_floats")?), upload: std::mem::transmute(sym("trt_upload")?), run: std::mem::transmute(sym("trt_run")?) };
        Ok((t, bufs, floats, devs))
    }
}

struct Win {
    w_us: i64,
    bins: i64,
    end: Option<i64>,
    cur: Option<usize>,
    cnts: Vec<Cnt>,
    free: Vec<usize>,
    tx: std::sync::mpsc::SyncSender<(Option<usize>, i64, u64, i64)>,
    t0: Instant,
    in_win: u64,
    newest: i64,
    first: Option<i64>,
    counts: Vec<u32>,
    track: bool,
    bin_end: i64,
    tb: usize,
    skipped: u64,
    trig: Vec<i64>,
    fill: bool,
    ops: Vec<Op>,
    direct: bool,
    direct_max: u64,
    dflags: Arc<Vec<AtomicBool>>,
    ends: Vec<i64>,
    ei: usize,
    grid: bool,
    span: i64,
    gate: Arc<Gate>,
    policy_skipped: u64,
}

impl Win {
    fn take(&mut self) -> Option<usize> {
        let b = self.free.pop();
        if b.is_none() {
            self.skipped += 1;
        }
        b
    }

    fn open(&mut self, end: i64) -> Option<usize> {
        if self.gate.skipped(end) {
            self.policy_skipped += 1;
            return None;
        }
        self.take()
    }

    fn advance(&mut self, t: i64) -> i64 {
        let Some(mut end) = self.end else { return t };
        while t >= end {
            let h = Instant::now().duration_since(self.t0).as_nanos() as i64;
            let _ = self.tx.send((self.cur, end, self.in_win, h));
            if self.fill && self.cur.is_some() {
                self.ops.push(Op::Close);
            }
            self.trig.push(t);
            if self.cur.is_some() {
                self.direct = self.fill && self.in_win < self.direct_max;
            }
            self.in_win = 0;
            if self.ends.is_empty() {
                end += self.w_us;
            } else {
                self.ei += 1;
                end = self.ends.get(self.ei).map_or(i64::MAX / 2, |e| e + 1);
            }
            self.cur = self.open(end);
            if let Some(b) = self.cur {
                self.dflags[b].store(self.direct, Ordering::SeqCst);
            }
            self.tb = 0;
            self.bin_end = end - self.span + self.w_us / self.bins;
        }
        self.end = Some(end);
        end
    }
}

fn stream_time(raw: &[u8], newest: i64) -> Option<i64> {
    let words: Vec<u16> = raw.chunks_exact(2).rev().take(4096).map(|w| u16::from_le_bytes([w[0], w[1]])).collect();
    let hi = words.iter().position(|w| w >> 12 == 0x8)?;
    let low = words[..hi].iter().find(|w| *w >> 12 == 0x6).map_or(0, |w| i64::from(w & 0x0FFF));
    let v = (i64::from(words[hi] & 0x0FFF) << 12) | low;
    let wrap = 1i64 << 24;
    let base = newest - newest.rem_euclid(wrap);
    [base - wrap, base, base + wrap].into_iter().map(|b| b + v).min_by_key(|c| (c - newest).abs())
}

impl Win {
    #[inline(always)]
    fn rec(&mut self, i: u32, t: i64, w: u64) {
        if self.end.is_none() {
            let start = if self.grid { t.div_euclid(self.w_us) * self.w_us } else { t };
            let e0 = self.ends.first().map_or(start + self.w_us, |e| e + 1);
            self.cur = self.open(e0);
            self.end = Some(e0);
            self.bin_end = e0 - self.span + self.w_us / self.bins;
        }
        let end = self.advance(t);
        let n = (w >> 56) as u32;
        self.in_win += u64::from(n);
        self.newest = t;
        let first = *self.first.get_or_insert(t);
        if self.track {
            let bin = ((t - first) / BIN_US) as usize;
            if bin >= self.counts.len() {
                self.counts.resize(bin + 1, 0);
            }
            self.counts[bin] += n;
        }
        let Some(b) = self.cur else { return };
        if !self.ends.is_empty() && t < end - self.span {
            return;
        }
        let last = self.bins as usize - 1;
        while t >= self.bin_end && self.tb < last {
            self.tb += 1;
            self.bin_end += self.w_us / self.bins;
        }
        let tb = if t >= end - self.span { self.tb } else { 0 };
        if !self.fill {
            scatter(self.cnts[b].0, w, tb, self.bins as usize);
            return;
        }
        let (b, tb) = (b as u32 | if self.direct { DIRECT } else { 0 }, tb as u32);
        if let Some(Op::Seg(_, hi, sb, st)) = self.ops.last_mut() {
            if *hi == i && *sb == b && *st == tb {
                *hi = i + 1;
                return;
            }
        }
        self.ops.push(Op::Seg(i, i + 1, b, tb));
    }

    fn rec_packet(&mut self, v: &[Vrec], cum: &[u32]) {
        let n = v.len();
        let mut i = 0;
        while i < n {
            self.rec(i as u32, v[i].t, v[i].w);
            i += 1;
            if i >= n {
                break;
            }
            let Some(end) = self.end else { continue };
            if v[i].t < end - self.span {
                continue;
            }
            let lim = if self.cur.is_some() && self.tb < self.bins as usize - 1 { end.min(self.bin_end) } else { end };
            let j = i + v[i..].partition_point(|e| e.t < lim);
            if j > i {
                self.in_win += u64::from(cum[j] - cum[i]);
                self.newest = v[j - 1].t;
                if let Some(b) = self.cur {
                    self.ops.push(Op::Seg(i as u32, j as u32, b as u32 | if self.direct { DIRECT } else { 0 }, self.tb as u32));
                }
                i = j;
            }
        }
    }
}

struct Done {
    buf: Option<usize>,
    end_us: i64,
    events: u64,
    close_ns: i64,
    ack_ns: Option<i64>,
    pub_ns: Option<i64>,
    gpu_ns: Option<i64>,
    pred_ns: Option<i64>,
    nms_ns: Option<i64>,
    kept: i32,
    dets: u32,
    packed: Option<u64>,
}

fn fnv(b: &[u8]) -> u64 {
    b.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &x| (h ^ u64::from(x)).wrapping_mul(0x0100_0000_01b3))
}

fn pct(v: &mut [f64], q: f64) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    v[((q * (v.len() - 1) as f64).round()) as usize]
}

fn stats(name: &str, v: &mut Vec<f64>) -> String {
    let n = v.len();
    let (p50, p99, max) = (pct(v, 0.5), pct(v, 0.99), pct(v, 1.0));
    format!("\"{name}\":{{\"n\":{n},\"p50_ms\":{},\"p99_ms\":{},\"max_ms\":{}}}", j(p50 / 1e6), j(p99 / 1e6), j(max / 1e6))
}

fn j(x: f64) -> String {
    if x.is_finite() { format!("{x:.4}") } else { "null".into() }
}

struct GJob {
    a: u64,
    b: u64,
    v: u64,
    emit: bool,
    wins: Vec<GWin>,
    closes: Vec<(i64, Option<usize>, i64)>,
    reset: Option<(i64, i32)>,
    sent: i64,
}

const MARGIN: u64 = 64;

struct GIn {
    ring: *mut u8,
    rbytes: u64,
    wpos: u64,
    jpos: u64,
    consumed: Arc<AtomicU64>,
    tx: std::sync::mpsc::SyncSender<GJob>,
    freed: std::sync::mpsc::Receiver<usize>,
    t_last: Option<i64>,
    high: Option<u16>,
    low: i64,
    cur: Option<GWin>,
    pend: Vec<GWin>,
    pend_h: Vec<i64>,
    pre: i64,
    job_words: u64,
    step_words: u64,
    t0: Instant,
    span: i64,
    packets: Vec<(i64, i64)>,
    npk: u64,
    ticks: u64,
    ring_waits: u64,
    no_time: u64,
    odd: u64,
    late_spill: u64,
    gap: bool,
    rst: Option<(i64, i32)>,
    gaps: u64,
    gap_no_chain: u64,
    ibusy: Arc<AtomicBool>,
    idle_step: bool,
}

impl GIn {
    fn word(&self, i: u64) -> u16 {
        let at = ((i * 2) & (self.rbytes - 1)) as usize;
        unsafe { u16::from_le_bytes([*self.ring.add(at), *self.ring.add(at + 1)]) }
    }

    fn send(&mut self, emit: bool, end: bool) -> bool {
        let mut b = self.wpos;
        if !end && b > self.jpos && self.word(b - 1) >> 12 == 4 {
            b -= 1;
            if b > self.jpos && self.word(b - 1) >> 12 == 4 {
                b -= 1;
            }
        }
        let mut wins = self.pend.clone();
        wins.extend(self.cur);
        let closes = self.pend.drain(..).zip(self.pend_h.drain(..)).map(|(w, h)| (w.e, w.buf, h)).collect();
        let reset = if b > self.jpos { self.rst.take() } else { None };
        let job = GJob { a: self.jpos, b, v: self.wpos, emit, wins, closes, reset, sent: self.t0.elapsed().as_nanos() as i64 };
        self.jpos = b;
        self.tx.send(job).is_ok()
    }

    fn time(&mut self, v: &[u8], hi: Option<(u64, u64)>) -> Option<i64> {
        let w = |i: usize| u16::from_le_bytes([v[2 * i], v[2 * i + 1]]);
        let (mut th, mut prev_th, mut tl_mid, mut exact) = (None, None, None, None);
        let mut i = v.len() / 2;
        while i > 0 {
            i -= 1;
            let x = w(i);
            match x >> 12 {
                6 if th.is_none() => {
                    exact = Some(i64::from(x & 0xFFF));
                    break;
                }
                6 if tl_mid.is_none() => tl_mid = Some(i64::from(x & 0xFFF)),
                8 if th.is_none() => th = Some(x & 0xFFF),
                8 => {
                    prev_th = Some(x & 0xFFF);
                    break;
                }
                _ => {}
            }
        }
        let Some((high, wraps)) = hi else {
            self.no_time += 1;
            return None;
        };
        let low = match (exact, th) {
            (Some(l), _) => l,
            (None, None) => self.low,
            (None, Some(h)) if prev_th.or(self.high) != Some(h) => 0,
            (None, Some(_)) => tl_mid.unwrap_or(if prev_th.is_some() { 0 } else { self.low }),
        };
        (self.high, self.low) = (Some(high as u16), low);
        Some(((wraps << 24) | (high << 12)) as i64 + low)
    }

    fn packet(&mut self, v: &[u8], tick: bool, h: i64, lo: Option<(u64, u64)>, hi: Option<(u64, u64)>, win: &mut Win) -> bool {
        win.free.extend(self.freed.try_iter());
        self.npk += 1;
        if v.len() % 2 != 0 {
            self.odd += 1;
        }
        let n = (v.len() / 2) as u64;
        if tick {
            self.ticks += 1;
            if !self.gap {
                self.gap = true;
                self.gaps += 1;
                if self.wpos > self.jpos && !self.send(true, true) {
                    return false;
                }
            }
        } else {
            if self.gap {
                self.gap = false;
                match lo {
                    Some((high, wraps)) => self.rst = Some((wraps as i64, high as i32)),
                    None => self.gap_no_chain += 1,
                }
            }
            let mut waited = 0u64;
            while self.wpos + n + MARGIN > self.consumed.load(Ordering::Acquire) + self.rbytes / 2 {
                if self.wpos > self.jpos && !self.send(true, false) {
                    return false;
                }
                self.ring_waits += 1;
                waited += 1;
                if waited > 200_000 {
                    return false;
                }
                std::thread::sleep(Duration::from_micros(50));
            }
            let mut at = self.wpos * 2;
            let mut src = &v[..2 * n as usize];
            while !src.is_empty() {
                let pos = (at & (self.rbytes - 1)) as usize;
                let len = src.len().min(self.rbytes as usize - pos);
                unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), self.ring.add(pos), len) };
                src = &src[len..];
                at += len as u64;
            }
            self.wpos += n;
        }
        if let Some(t) = self.time(v, hi) {
            let t = self.t_last.map_or(t, |p| p.max(t));
            self.t_last = Some(t);
            if win.end.is_none() {
                let start = if win.grid { t.div_euclid(win.w_us) * win.w_us } else { t };
                let e0 = win.ends.first().map_or(start + win.w_us, |e| e + 1);
                let buf = win.open(e0);
                self.cur = Some(GWin { lo: i64::MIN, s: e0 - self.span, e: e0, buf });
                win.end = Some(e0);
                win.first = Some(t);
            }
            while let Some(c) = self.cur.filter(|c| t >= c.e) {
                if self.pend.len() + 1 >= MAXW {
                    self.late_spill += 1;
                    if !self.send(true, false) {
                        return false;
                    }
                }
                win.trig.push(t);
                self.pend.push(c);
                self.pend_h.push(h);
                let e = if win.ends.is_empty() {
                    c.e + win.w_us
                } else {
                    win.ei += 1;
                    win.ends.get(win.ei).map_or(i64::MAX / 2, |e| e + 1)
                };
                let buf = win.open(e);
                self.cur = Some(GWin { lo: c.e, s: e - self.span, e, buf });
                win.end = Some(e);
            }
            self.packets.push((h, t));
        }
        let step = self.step_words > 0 && self.cur.is_some_and(|c| c.buf.is_some()) && self.wpos - self.jpos >= self.step_words && !(self.idle_step && self.ibusy.load(Ordering::Acquire));
        let pre = self.pre > 0 && self.wpos > self.jpos && matches!((self.cur, self.t_last), (Some(c), Some(t)) if c.buf.is_some() && t >= c.e - self.pre);
        let due = step || pre || self.pend.iter().any(|w| w.buf.is_some()) || self.wpos - self.jpos >= self.job_words || self.pend.len() >= 6;
        !due || self.send(true, false)
    }
}

pub fn run(args: &[String]) -> super::R {
    let get = |k: &str| args.windows(2).find(|w| w[0] == k).map(|w| w[1].as_str());
    let flag = |k: &str| args.iter().any(|a| a == k);
    DS2_ON.store(flag("--ds2"), Ordering::SeqCst);
    let (tensor_w, tensor_h, ds2) = geo();
    let grid = flag("--grid");
    let closed = i64::from(flag("--closed"));
    let usage = "live-detect --out DIR [--secs N] [--window-ms 50] [--bins 10] [--ds2] [--classes N] [--window-ends FILE | --grid] [--closed] [--nms-conf C] [--detections-fd FD] [--queue N] [--bias NAME=OFFSET,...] [--engine FILE --shim FILE.so] [--transfer-kb 128 --in-flight 20] [--stim NAME=VALUE --stim-ms MS --stim-every-ms MS] [--record-raw FILE]";
    let out = get("--out").ok_or_else(|| super::usage_error(usage))?;
    let f = |k: &str, d: f64| -> Result<f64, Box<dyn std::error::Error>> { get(k).map_or(Ok(d), |v| v.parse::<f64>().map_err(|e| super::usage_error(format!("{k}: {e}")))) };
    let secs = f("--secs", 30.0)?;
    let replay_path = get("--replay").map(str::to_string);
    let speed = f("--speed", 1.0)?;
    let replay_secs = f("--replay-secs", 8.0)?;
    let ends: Vec<i64> = match get("--window-ends") {
        Some(p) => std::fs::read_to_string(p)?.lines().filter_map(|l| l.trim().parse().ok()).collect(),
        None => Vec::new(),
    };
    let w_scale = if replay_path.is_some() && ends.is_empty() && !grid { speed } else { 1.0 };
    let cols = f("--classes", if ds2 { 3.0 } else { 2.0 })? as usize + 5;
    let nms_conf = f("--nms-conf", 0.001)? as f32;
    let w_us = (f("--window-ms", 50.0)? * 1000.0 * w_scale) as i64;
    let bins = f("--bins", 10.0)? as i64;
    let nbuf = (f("--buffers", 3.0)? as usize).max(1);
    let gpu_mode = flag("--gpu-tensor") || std::env::var("LIVE_GPU").is_ok_and(|v| v == "1");
    if gpu_mode && ends.is_empty() && !grid {
        return Err(super::usage_error("--gpu-tensor needs --window-ends or --grid"));
    }
    let gpu_inputs = get("--gpu-inputs").unwrap_or("device");
    if !matches!(gpu_inputs, "device" | "mapped") {
        return Err(super::usage_error("--gpu-inputs device|mapped"));
    }
    let gpu_publish = f("--gpu-publish", 0.0)? != 0.0;
    if gpu_mode && gpu_inputs == "device" {
        std::env::set_var("TRTSHIM_DEVICE", "1");
    }
    let mut o = Options::default();
    o.queue = (f("--queue", 256.0)? as usize).saturating_sub(2 * PIPE).max(1);
    if let Some(list) = get("--bias") {
        for item in list.split(',').filter(|i| !i.is_empty()) {
            let (name, value) = item.split_once('=').ok_or_else(|| super::usage_error(format!("--bias {item:?}")))?;
            let i = BIASES.iter().position(|&(n, _)| n == name).ok_or_else(|| super::usage_error(format!("--bias: no bias {name:?}")))?;
            o.bias_offsets[i] = value.trim_start_matches('+').parse().map_err(|e| super::usage_error(format!("--bias {name}: {e}")))?;
        }
    }
    let stim = match get("--stim") {
        Some(s) => {
            let (name, value) = s.split_once('=').ok_or_else(|| super::usage_error("--stim NAME=VALUE"))?;
            let i = BIASES.iter().position(|&(n, _)| n == name).ok_or_else(|| super::usage_error(format!("--stim: no bias {name:?}")))?;
            Some((i, value.parse::<u8>().map_err(|e| super::usage_error(format!("--stim: {e}")))?))
        }
        None => None,
    };
    let stim_ms = f("--stim-ms", 20.0)?;
    let stim_every = f("--stim-every-ms", 500.0)?;
    let (trt, bufs, floats, tdev) = match (get("--engine"), get("--shim")) {
        (Some(e), Some(s)) => {
            let (t, b, n, dv) = load(s, e, nbuf)?;
            for k in 0..50 {
                unsafe {
                    if (t.upload)(t.ctx, (k % nbuf) as c_int) != 0 || (t.run)(t.ctx) != 0 {
                        return Err(std::io::Error::other("the engine failed its warm-up run").into());
                    }
                }
            }
            if let Some(r) = t.reset {
                if unsafe { r(t.ctx) } != 0 {
                    return Err(std::io::Error::other("the engine state reset failed").into());
                }
            }
            if n != 2 * bins as usize * tensor_h * tensor_w {
                return Err(super::usage_error(format!("the engine input holds {n} floats, the tensor {}", 2 * bins as usize * tensor_h * tensor_w)));
            }
            (Some(t), b, n, dv)
        }
        (None, None) => {
            let n = 2 * bins as usize * tensor_h * tensor_w;
            (None, (0..nbuf).map(|_| Buf(Box::leak(vec![0f32; n].into_boxed_slice()).as_mut_ptr())).collect(), n, Vec::new())
        }
        _ => return Err(super::usage_error("--engine and --shim go together")),
    };
    let job_kb = f("--gpu-job-kb", 16384.0)? as u64;
    let step_kb = f("--gpu-step-kb", 0.0)? as u64;
    let idle_step = f("--gpu-step-idle", 0.0)? != 0.0;
    let gpu_seg = f("--gpu-seg", 32.0)? as u64;
    let gpu_group = f("--gpu-group", 1.0)? != 0.0;
    let preclose_us = f("--gpu-preclose-us", 2000.0)?;
    let fuse_kb = f("--gpu-fuse-kb", 1024.0)? as u64;
    let fuse_seg = f("--gpu-fuse-seg", 8.0)? as u64;
    let gpu_spin = f("--gpu-spin", 1.0)? as u8;
    let (lf, bufs, gdst, zer) = if gpu_mode {
        let mut nv: Vec<std::path::PathBuf> = std::env::var("LIVE_NVRTC").map(|v| v.split(':').filter(|s| !s.is_empty()).map(std::path::PathBuf::from).collect()).unwrap_or_default();
        nv.push("/usr/local/cuda/lib64/libnvrtc.so".into());
        let copy = match get("--gpu-copy") {
            Some("auto") => None,
            Some("off") => Some(false),
            _ => Some(true),
        };
        let geo = Geometry { bins: bins as i32, h: tensor_h as i32, w: tensor_w as i32, ds2, bin_us: w_us / bins, seg: gpu_seg, group: gpu_group, fuse_words: (fuse_kb << 10) / 2, fuse_seg, spin: gpu_spin };
        let mut lf = LiveFill::new(f("--gpu-device", 0.0)? as i32, &nv, (f("--gpu-ring-mb", 256.0)? as usize) << 20, copy, nbuf, geo)?;
        let device = gpu_inputs == "device";
        let bufs = if trt.is_none() { (0..nbuf).map(|_| lf.alloc_mapped(floats * 4).map(|p| Buf(p as *mut f32))).collect::<Result<Vec<_>, _>>()? } else { bufs };
        let (gdst, dev_in) = if device && trt.is_none() {
            ((0..nbuf).map(|_| lf.alloc_device(floats * 4)).collect::<Result<Vec<_>, _>>()?, true)
        } else if device && !tdev.is_empty() {
            (tdev.clone(), true)
        } else {
            (bufs.iter().map(|b| lf.device_ptr(b.0 as *mut c_void)).collect::<Result<Vec<_>, _>>().map_err(|e| std::io::Error::other(format!("{e}: the GPU tensor path writes into device engine inputs (TRTSHIM_DEVICE=1) or mapped ones (TRTSHIM_MAPPED=1)")))?, false)
        };
        lf.set_inputs(if gpu_publish { vec![0; nbuf] } else { gdst.clone() });
        let zer = lf.zeroer()?;
        (Some(lf), bufs, gdst, Some((zer, dev_in)))
    } else {
        (None, bufs, Vec::new(), None)
    };
    let gz = gdst.clone();
    let dev_inputs = zer.as_ref().is_some_and(|z| z.1);
    std::fs::create_dir_all(out)?;
    unsafe {
        libc::mallopt(libc::M_MMAP_THRESHOLD, 32 << 20);
        libc::mallopt(libc::M_TRIM_THRESHOLD, 256 << 20);
    }
    let (tkb, inflight) = (f("--transfer-kb", 128.0)? as usize, f("--in-flight", 20.0)? as usize);
    let rsh = Arc::new(replay::Shared::default());
    let (link, plan) = match &replay_path {
        Some(p) => {
            let plan = Arc::new(replay::Plan::load(p, tkb << 10, speed, replay_secs, (f("--chunk-wall-us", 1000.0)? * if ends.is_empty() && !grid { speed } else { 1.0 }) as i64)?);
            (replay::AnyLink::Replay(replay::ReplayLink::new(plan.clone(), rsh.clone())), Some(plan))
        }
        None => (replay::AnyLink::Usb(unievent_usb_host::preflight::open_on_this_host(|| unievent_backend_imx636::usb::UsbLink::find(None))?.with_transfers(tkb << 10, inflight)), None),
    };
    let secs = plan.as_ref().map_or(secs, |p| p.wall_secs() + 1.5);
    if plan.is_some() {
        o.queue = o.queue.saturating_sub(replay::SRC_QUEUE).max(1);
    }
    let nwork = if gpu_mode { 1 } else { (f("--decode-workers", 3.0)? as usize).max(1) };
    let mut warm: Vec<(Vec<Vrec>, Vec<u32>)> = (0..16 * nwork)
        .map(|_| {
            let mut v = vec![Vrec { t: 1, w: 1 }; 1 << 16];
            v.clear();
            let mut c = vec![1u32; (1 << 16) + 1];
            c.clear();
            (v, c)
        })
        .collect();
    let mut b = Imx636::open(link, o)?;
    let resting: Vec<u8> = b.biases().iter().map(|&(_, v)| v).collect();
    let ctl = b.controls();
    let steps = match stim {
        Some((i, v)) => {
            let name = BIASES[i].0;
            let base = ADJUSTABLE.iter().position(|a| a.0 == name).map_or(0, |k| ctl.settings().offsets[k]);
            let to = |o: i16| Setting::bias(name, o).map_err(|e| super::usage_error(format!("--stim: {e}")));
            Some((to(base + i16::from(v) - i16::from(resting[i]))?, to(base)?))
        }
        None => None,
    };
    let t0 = Instant::now();
    let ns = move |t: Instant| t.duration_since(t0).as_nanos() as i64;
    let (to_gpu, from_main) = sync_channel::<(Option<usize>, i64, u64, i64)>(64);
    let (back, freed) = channel::<usize>();
    let clear = bufs.clone();
    let clear_f = bufs.clone();
    let cnts: Vec<Cnt> = (0..nbuf).map(|_| Cnt(Box::leak(vec![0u8; floats].into_boxed_slice()).as_mut_ptr())).collect();
    let gcnts = cnts.clone();
    let nfill = if gpu_mode { 0 } else { f("--fill-workers", 2.0)? as usize };
    let fcnts: Vec<Vec<Cnt>> = (0..nfill).map(|_| (0..nbuf).map(|_| Cnt(Box::leak(vec![0u8; floats].into_boxed_slice()).as_mut_ptr())).collect()).collect();
    let (ack_tx, acks): (Vec<_>, Vec<_>) = (0..nfill).map(|_| channel::<()>()).unzip();
    let gfcnts = fcnts.clone();
    for c in cnts.iter().chain(fcnts.iter().flatten()) {
        for i in (0..floats).step_by(4096) {
            unsafe { c.0.add(i).write_volatile(0) };
        }
    }
    let blk: Arc<Vec<AtomicU64>> = Arc::new((0..6).map(|_| AtomicU64::new(0)).collect());
    let persist_path = get("--persist").map(str::to_string);
    let (to_disk, disk_rx) = sync_channel::<Vec<u8>>(64);
    let writer = persist_path.clone().map(|path| {
        std::thread::spawn(move || -> std::io::Result<(u64, f64)> {
            let f = std::fs::File::create(&path)?;
            let mut w = std::io::BufWriter::with_capacity(4 << 20, f);
            let (mut n, t) = (0u64, Instant::now());
            while let Ok(chunk) = disk_rx.recv() {
                w.write_all(&chunk)?;
                n += 1;
            }
            w.flush()?;
            w.get_ref().sync_all()?;
            Ok((n, t.elapsed().as_secs_f64()))
        })
    });
    let persisting = persist_path.is_some();
    let record_path = get("--record-raw").map(str::to_string);
    let (rec_tx, rec_rx) = sync_channel::<Vec<u8>>(4096);
    let rec_writer = record_path.clone().map(|path| {
        std::thread::spawn(move || -> std::io::Result<(u64, u64)> {
            let mut w = std::io::BufWriter::with_capacity(8 << 20, std::fs::File::create(&path)?);
            w.write_all(b"% evt 3.0
% format EVT3;height=720;width=1280
% geometry 1280x720
% end
")?;
            let (mut n, mut bytes) = (0u64, 0u64);
            while let Ok(chunk) = rec_rx.recv() {
                w.write_all(&chunk)?;
                n += 1;
                bytes += chunk.len() as u64;
            }
            w.flush()?;
            w.get_ref().sync_all()?;
            Ok((n, bytes))
        })
    });
    let rec_tx = rec_writer.as_ref().map(|_| rec_tx);
    let (mut rec_sent, mut rec_dropped, mut rec_recv) = (0u64, 0u64, 0u64);
    let preds_path = get("--preds").map(str::to_string);
    let mut preds_out = preds_path.as_ref().map(|_| Vec::<u8>::with_capacity(256 << 20));
    let sparse = nfill > 0;
    let dflags: Arc<Vec<AtomicBool>> = Arc::new((0..nbuf).map(|_| AtomicBool::new(false)).collect());
    let gdflags = dflags.clone();
    let gpu_tid = Arc::new(AtomicU64::new(0));
    let gtid = gpu_tid.clone();
    let (det_tx, det_writer) = match get("--detections-fd") {
        Some(v) => {
            use std::os::fd::FromRawFd;
            let fd: i32 = v.parse().map_err(|e| super::usage_error(format!("--detections-fd: {e}")))?;
            let (tx, rx) = sync_channel::<Vec<u8>>(256);
            let h = std::thread::Builder::new().name("live-detect-out".into()).spawn(move || {
                let mut o = unsafe { std::fs::File::from_raw_fd(fd) };
                while let Ok(b) = rx.recv() {
                    if o.write_all(&b).is_err() {
                        break;
                    }
                }
            })?;
            (Some(tx), Some(h))
        }
        None => (None, None),
    };
    let deadline_ns = (f("--deadline-ms", 0.0)? * 1e6) as i64;
    let margin_ns = (f("--deadline-margin-ms", 5.0)? * 1e6) as i64;
    let query_every = f("--query-every", 0.0)? as i64;
    let query_skip_ns = (f("--query-skip-ms", 0.0)? * 1e6) as i64;
    let latest_ns = (f("--query-latest-start-ms", 0.0)? * 1e6) as i64;
    if latest_ns > 0 && deadline_ns <= 0 {
        return Err(super::usage_error("--query-latest-start-ms needs --deadline-ms".to_string()));
    }
    let query_times: Option<Vec<i64>> = match get("--query-times") {
        Some(p) => {
            let mut v: Vec<i64> = std::fs::read_to_string(p)?.lines().filter_map(|l| l.trim().parse().ok()).collect();
            v.sort_unstable();
            Some(v)
        }
        None if query_every > 0 => return Err(super::usage_error("--query-every needs --query-times: the phase is learned from the consumer's queries".to_string())),
        None => None,
    };
    let gate = Arc::new(Gate { on: (deadline_ns > 0 || query_times.is_some()) && (!ends.is_empty() || grid), admit: Mutex::new(std::collections::HashMap::new()) });
    let (fb_tx, fb_rx) = channel::<(i64, bool, i64, i64, i64, i64)>();
    let ggate = gate.clone();
    let guard_dropped = Arc::new(AtomicU64::new(0));
    let gguard = guard_dropped.clone();
    let (gplan, grsh) = (plan.clone(), rsh.clone());
    let ibusy = Arc::new(AtomicBool::new(false));
    let gibusy = ibusy.clone();
    let gpu = std::thread::Builder::new().name("live-detect-gpu".into()).spawn(move || {
        gtid.store(unsafe { libc::syscall(libc::SYS_gettid) } as u64, Ordering::SeqCst);
        pin_from_env(2);
        let mut done = Vec::new();
        let (mut pack_errors, mut persist_dropped) = (0u64, 0u64);
        let mut det_rows: Vec<f32> = Vec::new();
        let mut infer_min = i64::MAX;
        let mut streak = 0u32;
        while let Ok((buf, end_us, events, close_ns)) = from_main.recv() {
            let got_ns = ns(Instant::now());
            if buf.is_some() {
                gibusy.store(true, Ordering::Release);
            }
            let mut d = Done { buf, end_us, events, close_ns, ack_ns: None, pub_ns: None, gpu_ns: None, pred_ns: None, nms_ns: None, kept: -1, dets: 0, packed: None };
            let limit = if query_skip_ns > 0 { query_skip_ns } else { deadline_ns };
            let late = |now: i64| {
                ggate.on
                    && if latest_ns > 0 {
                        ggate.due(end_us).is_some_and(|c| latest_start_late(now, c, latest_ns, deadline_ns))
                    } else {
                        limit > 0 && infer_min < i64::MAX && ggate.due(end_us).is_some_and(|c| now + infer_min - c > limit)
                    }
            };
            let mut stale = buf.is_some() && late(got_ns);
            if let Some(i) = buf {
                if gpu_mode {
                } else if acks.is_empty() {
                    publish(gcnts[i], clear[i], floats);
                } else {
                    for a in &acks {
                        let _ = a.recv();
                    }
                    d.ack_ns = Some(ns(Instant::now()));
                    if !gdflags[i].load(Ordering::SeqCst) {
                        let cs: Vec<Cnt> = gfcnts.iter().map(|c| c[i]).collect();
                        publish_sum(&cs, clear[i], floats);
                    }
                }
                d.pub_ns = Some(ns(Instant::now()));
                stale = stale || late(ns(Instant::now()));
            }
            if stale && streak >= 3 && query_skip_ns <= 0 && latest_ns <= 0 {
                stale = false;
            }
            if stale {
                streak += 1;
                gguard.fetch_add(1, Ordering::Relaxed);
            } else if buf.is_some() {
                streak = 0;
            }
            if let (Some(t), Some(i), false) = (&trt, buf, stale) {
                unsafe {
                    if (t.upload)(t.ctx, i as c_int) == 0 {
                        d.gpu_ns = Some(ns(Instant::now()));
                        if (t.run)(t.ctx) == 0 {
                            d.pred_ns = Some(ns(Instant::now()));
                            infer_min = infer_min.min(d.pred_ns.unwrap_or(0) - d.gpu_ns.unwrap_or(0));
                            let p = std::slice::from_raw_parts((t.preds)(t.ctx), (t.preds_floats)(t.ctx));
                            let rows_in = p.len() / cols;
                            match (&det_tx, t.nms_out, t.nms) {
                                (Some(_), Some(nms), _) => {
                                    det_rows.resize(rows_in * 7, 0.0);
                                    d.kept = nms(p.as_ptr(), rows_in, cols as c_int, nms_conf, 0.45, det_rows.as_mut_ptr(), rows_in as c_int);
                                    d.nms_ns = Some(ns(Instant::now()));
                                }
                                (_, _, Some(nms)) => {
                                    d.kept = nms(p.as_ptr(), rows_in, cols as c_int, nms_conf, 0.45);
                                    d.nms_ns = Some(ns(Instant::now()));
                                }
                                _ => {}
                            }
                            if let (Some(tx), true) = (&det_tx, d.kept >= 0) {
                                let lat = match (&gplan, grsh.start.get()) {
                                    (Some(pl), Some(s)) => d.nms_ns.unwrap_or(0) - (s.duration_since(t0).as_nanos() as i64 + pl.sched_ns(end_us)),
                                    _ => -1,
                                };
                                let n = d.kept as usize;
                                let mut rec = Vec::with_capacity(20 + 28 * n);
                                rec.extend_from_slice(&end_us.to_le_bytes());
                                rec.extend_from_slice(&lat.to_le_bytes());
                                rec.extend_from_slice(&(n as u32).to_le_bytes());
                                for v in &det_rows[..7 * n] {
                                    rec.extend_from_slice(&v.to_le_bytes());
                                }
                                let _ = tx.try_send(rec);
                            }
                            d.dets = p.chunks_exact(cols).filter(|a| a[4] > 0.5).count() as u32;
                            if let Some(w) = &mut preds_out {
                                let rows: Vec<&[f32]> = p.chunks_exact(cols).filter(|a| a[4] > 0.001).collect();
                                let _ = w.write_all(&end_us.to_le_bytes());
                                let _ = w.write_all(&d.nms_ns.or(d.pred_ns).unwrap_or(0).to_le_bytes());
                                let _ = w.write_all(&(rows.len() as u32).to_le_bytes());
                                for r in rows {
                                    for v in r {
                                        let _ = w.write_all(&v.to_le_bytes());
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if let (true, Some(i), Some((z, true))) = (persisting, buf, &zer) {
                z.read(clear[i].0 as *mut c_void, gz[i], floats * 4).unwrap_or_else(|e| panic!("reading the tensor back: {}", e.0));
            }
            if let (true, Some(i)) = (persisting, buf) {
                let v = unsafe { std::slice::from_raw_parts(clear[i].0, floats) };
                let packed: Vec<u8> = v
                    .chunks_exact(2)
                    .map(|p| {
                        let mut q = |x: f32| {
                            if !(0.0..=15.0).contains(&x) || x.fract() != 0.0 {
                                pack_errors += 1;
                            }
                            x as u8 & 0x0F
                        };
                        let lo = q(p[0]);
                        lo | q(p[1]) << 4
                    })
                    .collect();
                let h = fnv(&packed);
                match to_disk.try_send(packed) {
                    Ok(()) => d.packed = Some(h),
                    Err(_) => persist_dropped += 1,
                }
            }
            if let Some(i) = buf {
                if sparse {
                    unsafe { std::slice::from_raw_parts_mut(clear[i].0, floats) }.fill(0.0);
                }
                if let (Some((z, _)), false) = (&zer, gpu_publish) {
                    z.zero(i, gz[i]).unwrap_or_else(|e| panic!("zeroing a tensor buffer: {}", e.0));
                }
                let _ = back.send(i);
            }
            if ggate.on {
                let fin = d.nms_ns.or(d.pred_ns).unwrap_or(0);
                let _ = fb_tx.send((end_us, buf.is_some(), got_ns, close_ns, d.ack_ns.or(d.pub_ns).unwrap_or(got_ns), fin));
            }
            gibusy.store(false, Ordering::Release);
            done.push(d);
        }
        drop(to_disk);
        if let (Some(w), Some(path)) = (&preds_out, &preds_path) {
            let _ = std::fs::write(path, w);
        }
        (done, pack_errors, persist_dropped)
    })?;
    let gate_ends = ends.clone();
    let direct_max = f("--direct-max", 1e6)? as u64;
    let mk_win = |tx| Win { w_us, bins, end: None, cur: None, cnts: cnts.clone(), free: (0..nbuf).rev().collect(), tx, t0, in_win: 0, newest: 0, first: None, counts: Vec::new(), track: steps.is_some(), bin_end: 0, tb: 0, skipped: 0, trig: Vec::new(), fill: nfill > 0, ops: Vec::new(), direct: false, direct_max, dflags: dflags.clone(), ends: ends.clone(), ei: 0, grid, span: w_us + closed, gate: gate.clone(), policy_skipped: 0 };
    let mut gwin = gpu_mode.then(|| mk_win(to_gpu.clone()));
    let g_to = gpu_mode.then(|| to_gpu.clone());
    let mut win = mk_win(to_gpu);
    let (freed, freed_main) = if gpu_mode { (channel::<usize>().1, Some(freed)) } else { (freed, None) };
    let wq = (f("--work-queue", 32.0)? as usize).max(1);
    let nice = f("--worker-nice", 10.0)? as c_int;
    let tpl: Arc<OnceLock<Evt3Decoder>> = Arc::new(OnceLock::new());
    let serial_only = Arc::new(AtomicBool::new(false));
    let (raw_back, raw_pool) = channel::<Vec<u8>>();
    for _ in 0..16 {
        let mut r = vec![1u8; 1 << 18];
        r.clear();
        let _ = raw_back.send(r);
    }
    let raw_back_main = raw_back.clone();
    let (look_back, look_pool) = channel::<Vec<u8>>();
    let (to_work, wrx) = sync_channel::<Item>(wq * nwork);
    let wrx = Arc::new(Mutex::new(wrx));
    let (otx, from_work) = sync_channel::<Out>(wq * nwork);
    let mut vec_backs = Vec::new();
    let mut workers = Vec::new();
    let mut dec_tids = Vec::new();
    for wi in 0..nwork {
        let (wrx, otx) = (wrx.clone(), otx.clone());
        let (vback, vpool) = channel::<(Vec<Vrec>, Vec<u32>)>();
        vec_backs.push(vback);
        let tid = Arc::new(AtomicU64::new(0));
        dec_tids.push(tid.clone());
        let wb = blk.clone();
        let (tpl, serial_only, look_back) = (tpl.clone(), serial_only.clone(), look_back.clone());
        workers.push(std::thread::Builder::new().name(format!("live-detect-decode{wi}")).spawn(move || {
            tid.store(unsafe { libc::syscall(libc::SYS_gettid) } as u64, Ordering::SeqCst);
            pin_from_env(3 + wi);
            unsafe { libc::setpriority(libc::PRIO_PROCESS, 0, nice) };
            let mut col = Col { v: Vec::new(), epochs: 0 };
            let mut hot = Vec::new();
            while let Ok(it) = {
                let tw = Instant::now();
                let r = wrx.lock().unwrap().recv();
                addns(&wb[2], tw);
                r
            } {
                hot.extend(vpool.try_iter());
                let (mut v, mut cum) = hot.pop().unwrap_or_default();
                v.clear();
                cum.clear();
                let spec = match (it.entry, tpl.get()) {
                    _ if it.tick.is_some() => None,
                    (Some(e), Some(t)) if !serial_only.load(Ordering::Relaxed) => {
                        let mut fk = t.fork_at(e);
                        fk.decode(&it.look, &mut Nop);
                        let guess = fk.seam();
                        fk.restart_counters();
                        col.v = v;
                        col.epochs = 0;
                        fk.decode(&it.raw, &mut col);
                        v = std::mem::take(&mut col.v);
                        let used = guess.vector_base_use(&it.raw);
                        Some((guess, fk, used, col.epochs > 0))
                    }
                    _ => None,
                };
                let mut mono = false;
                if spec.is_some() {
                    mono = true;
                    let (mut s, mut pt) = (0u32, i64::MIN);
                    cum.push(0);
                    for e in &v {
                        s += (e.w >> 56) as u32;
                        cum.push(s);
                        mono &= e.t >= pt;
                        pt = e.t;
                    }
                }
                let _ = look_back.send(it.look);
                let out = Out { seq: it.seq, wi, raw: it.raw, h: it.h, v, cum, mono, spec, tick: it.tick };
                let tw = Instant::now();
                let r = otx.send(out);
                addns(&wb[3], tw);
                if r.is_err() {
                    break;
                }
            }
        })?);
    }
    drop(look_back);
    drop(otx);
    for vb in &vec_backs {
        for _ in 0..16 {
            if let Some(x) = warm.pop() {
                let _ = vb.send(x);
            }
        }
    }
    let mut to_fill = Vec::new();
    let mut fillers = Vec::new();
    let mut fill_tids = Vec::new();
    for (fi, (atx, fc)) in ack_tx.into_iter().zip(fcnts).enumerate() {
        let (ftx, frx) = sync_channel::<(Option<(Vec<Vrec>, Vec<u32>, usize)>, Vec<Op>)>(64);
        to_fill.push(ftx);
        let vb = vec_backs.clone();
        let fb = blk.clone();
        let tid = Arc::new(AtomicU64::new(0));
        fill_tids.push(tid.clone());
        let nb = bins as usize;
        let fbufs = clear_f.clone();
        fillers.push(std::thread::Builder::new().name(format!("live-detect-fill{fi}")).spawn(move || {
            tid.store(unsafe { libc::syscall(libc::SYS_gettid) } as u64, Ordering::SeqCst);
            pin_from_env(3 + nwork + fi);
            unsafe { libc::setpriority(libc::PRIO_PROCESS, 0, nice) };
            while let Ok((v, ops)) = {
                let tw = Instant::now();
                let r = frx.recv();
                addns(&fb[5], tw);
                r
            } {
                for op in ops {
                    match op {
                        Op::Seg(lo, hi, b, tb) => {
                            if let Some((v, _, _)) = &v {
                                if b & DIRECT != 0 {
                                    let o = fbufs[(b & !DIRECT) as usize].0;
                                    for e in &v[lo as usize..hi as usize] {
                                        scatter_f32(o, e.w, tb as usize, nb);
                                    }
                                } else {
                                    for e in &v[lo as usize..hi as usize] {
                                        scatter(fc[b as usize].0, e.w, tb as usize, nb);
                                    }
                                }
                            }
                        }
                        Op::Close => {
                            let _ = atx.send(());
                        }
                    }
                }
                if let Some((v, c, wi)) = v {
                    let _ = vb[wi].send((v, c));
                }
            }
        })?);
    }
    let (stpl, sserial) = (tpl.clone(), serial_only.clone());
    let sink_tid = Arc::new(AtomicU64::new(0));
    let stid = sink_tid.clone();
    let sb = blk.clone();
    let sink = std::thread::Builder::new().name("live-detect-sink".into()).spawn(move || {
        stid.store(unsafe { libc::syscall(libc::SYS_gettid) } as u64, Ordering::SeqCst);
        pin_from_env(1);
        let mut packets: Vec<(i64, i64)> = Vec::new();
        let mut d = decoder();
        let mut col = Col { v: Vec::new(), epochs: 0 };
        let (mut newest, mut seen) = (0i64, false);
        let mut tally = [0u64; 4];
        let mut gap = false;
        let mut k = 0usize;
        let mut pend = std::collections::BTreeMap::new();
        while let Some(o) = {
            let tw = Instant::now();
            let mut got = pend.remove(&k);
            while got.is_none() {
                match from_work.recv() {
                    Ok(o) if o.seq == k => got = Some(o),
                    Ok(o) => {
                        pend.insert(o.seq, o);
                    }
                    Err(_) => break,
                }
            }
            addns(&sb[4], tw);
            got
        } {
            let wi = o.wi;
            k += 1;
            let mut v = o.v;
            if let Some(t) = o.tick {
                gap = true;
                tally[3] += 1;
                if win.end.is_some() {
                    win.advance(t);
                }
                if win.ops.is_empty() {
                    let _ = vec_backs[wi].send((v, o.cum));
                } else {
                    let ops = std::mem::take(&mut win.ops);
                    let closes = ops.iter().filter(|o| matches!(o, Op::Close)).count();
                    for f in &to_fill[1..] {
                        let _ = f.send((None, vec![Op::Close; closes]));
                    }
                    let _ = to_fill[0].send((Some((v, o.cum, wi)), ops));
                }
                win.free.extend(freed.try_iter());
                continue;
            }
            let after_gap = std::mem::take(&mut gap);
            let took = match &o.spec {
                Some((_, fk, _, ep)) if !*ep && after_gap => {
                    d.absorb(fk);
                    true
                }
                Some((guess, fk, used, ep)) if !*ep && (*guess == d.seam() || (*used != VectorBase::Read && guess.equal_but_vector_base(&d.seam()))) => {
                    let entry = d.seam();
                    d.absorb(fk);
                    if *used == VectorBase::Untouched {
                        d.keep_vector_base(&entry);
                    }
                    true
                }
                _ => false,
            };
            if took {
                tally[0] += 1;
            } else {
                tally[if o.spec.is_some() { 1 } else { 2 }] += 1;
                v.clear();
                col.v = v;
                col.epochs = 0;
                d.decode(&o.raw, &mut col);
                v = std::mem::take(&mut col.v);
                if stpl.get().is_some() {
                    if col.epochs > 0 {
                        sserial.store(true, Ordering::Relaxed);
                    }
                } else if d.high_loops().is_some() {
                    let _ = stpl.set(d.clone());
                }
            }
            let before = newest;
            let cum = o.cum;
            if took && o.mono && win.fill && !win.track {
                win.rec_packet(&v, &cum);
            } else {
                for (i, e) in v.iter().enumerate() {
                    win.rec(i as u32, e.t, e.w);
                }
            }
            if let Some(e) = v.last() {
                (newest, seen) = (e.t, true);
            }
            let st = if seen && newest == before { stream_time(&o.raw, newest) } else { None };
            let _ = raw_back.send(o.raw);
            if win.first.is_some() {
                packets.push((o.h, win.newest));
            }
            if let Some(t) = st {
                win.advance(t);
            }
            if win.ops.is_empty() {
                let _ = vec_backs[wi].send((v, cum));
            } else {
                let ops = std::mem::take(&mut win.ops);
                let closes = ops.iter().filter(|o| matches!(o, Op::Close)).count();
                let fi = if win.direct || ops.iter().any(|o| matches!(o, Op::Seg(_, _, b, _) if b & DIRECT != 0)) { 0 } else { k % to_fill.len() };
                for (j, f) in to_fill.iter().enumerate() {
                    if j != fi && closes > 0 {
                        let _ = f.send((None, vec![Op::Close; closes]));
                    }
                }
                let _ = to_fill[fi].send((Some((v, cum, wi)), ops));
            }
            win.free.extend(freed.try_iter());
        }
        (win, packets, tally)
    })?;
    let consumed = Arc::new(AtomicU64::new(0));
    let mut gin = None;
    let mut gfill = None;
    let mut gcopy = false;
    if let (Some(mut lf), Some(to), Some(fm)) = (lf, g_to, freed_main) {
        let (ring, rbytes) = lf.ring();
        gcopy = lf.copies();
        let (jtx, jrx) = sync_channel::<GJob>(256);
        let tid = Arc::new(AtomicU64::new(0));
        fill_tids.push(tid.clone());
        let cons = consumed.clone();
        gfill = Some(std::thread::Builder::new().name("live-detect-gfill".into()).spawn(move || -> Result<(u64, u64, u64, u64, u64, u64, (i32, i32), Vec<[f64; 8]>, [f64; 9], u64), String> {
            tid.store(unsafe { libc::syscall(libc::SYS_gettid) } as u64, Ordering::SeqCst);
            pin_from_env(3);
            let mut acc = std::collections::HashMap::<i64, u64>::new();
            let mut lat = Vec::new();
            while let Ok(j) = jrx.recv() {
                let r0 = ns(Instant::now());
                let c = lf.run(j.a, j.b, j.v, j.emit, &j.wins, j.reset, !j.closes.is_empty()).map_err(|e| e.0)?;
                let r1 = ns(Instant::now());
                for (w, n) in j.wins.iter().zip(c) {
                    *acc.entry(w.e).or_default() += n;
                }
                cons.store(j.b.saturating_sub(MARGIN), Ordering::Release);
                for (e, buf, h) in j.closes {
                    let n = acc.remove(&e).unwrap_or(0);
                    if let Some(i) = buf {
                        if gpu_publish {
                            lf.publish(i, gdst[i]).map_err(|e| e.0)?;
                        }
                        let r2 = ns(Instant::now());
                        lat.push([(r0 - j.sent) as f64, (r1 - r0) as f64, (r2 - r1) as f64, (r2 - j.sent) as f64, (j.b - j.a) as f64 * 1e6, (r2 - h) as f64, (j.sent - h) as f64, e as f64]);
                    }
                    if to.send((buf, e, n, ns(Instant::now()))).is_err() {
                        return Err("the inference thread ended".into());
                    }
                }
            }
            let (falls, part) = lf.stats().map_err(|e| e.0)?;
            Ok((acc.values().sum(), lf.jobs, lf.words, falls, part, lf.resets, lf.prio, lat, lf.kms, lf.fused))
        })?);
        gin = Some(GIn { ring, rbytes: rbytes as u64, wpos: 0, jpos: 0, consumed: consumed.clone(), tx: jtx, freed: fm, t_last: None, high: None, low: 0, cur: None, pend: Vec::new(), pend_h: Vec::new(), pre: (preclose_us * speed) as i64, job_words: (job_kb << 10) / 2, step_words: (step_kb << 10) / 2, t0, span: w_us + closed, packets: Vec::new(), npk: 0, ticks: 0, ring_waits: 0, no_time: 0, odd: 0, late_spill: 0, gap: false, rst: None, gaps: 0, gap_no_chain: 0, ibusy: ibusy.clone(), idle_step });
    }
    pin_from_env(0);
    let mut chain = Chain::default();
    let spacing = f("--policy-spacing", 1.1)?;
    let mut pol = gate.on.then(|| Policy { budget_ns: deadline_ns - margin_ns, ready_ns: 6e6, serve_ns: 17e6, free_at: 0, inflight: std::collections::HashMap::new(), recent: std::collections::VecDeque::new(), next: None, admitted: 0, skipped: 0, last: None, spaced: 0, spacing, query: query_times.clone().map(|times| QueryClock { times, fixed: query_every, ..Default::default() }), skip_ns: query_skip_ns });
    let mut dropped_bytes = 0u64;
    let (mut off, mut seq) = (0usize, 0usize);
    let mut prev: (Option<(u64, u64)>, Vec<u8>) = (None, Vec::new());
    let mut slots: Vec<(i64, i64, bool)> = Vec::new();
    let mut write_errors = 0u64;
    let end = t0 + Duration::from_secs_f64(secs);
    let mut next_stim = t0 + Duration::from_secs(2);
    let mut restore: Option<Instant> = None;
    let mut stopped = false;
    let main_tid = unsafe { libc::syscall(libc::SYS_gettid) } as u64;
    let snap = |src: u64| (Instant::now(), replay::cpu_ticks(None), replay::cpu_ticks(Some(main_tid)), replay::cpu_ticks(Some(gpu_tid.load(Ordering::SeqCst))), src, dec_tids.iter().map(|t| replay::cpu_ticks(Some(t.load(Ordering::SeqCst)))).sum::<u64>(), replay::cpu_ticks(Some(sink_tid.load(Ordering::SeqCst))), fill_tids.iter().map(|t| replay::cpu_ticks(Some(t.load(Ordering::SeqCst)))).sum::<u64>());
    let (mut cpu_a, mut cpu_b) = (None, None);
    let mut pend_h = None::<i64>;
    let mut spare = None::<Vec<u8>>;
    loop {
        let now = Instant::now();
        if plan.is_some() {
            if cpu_a.is_none() && rsh.start.get().is_some() {
                cpu_a = Some(snap(replay::cpu_ticks(Some(rsh.tid.load(Ordering::SeqCst)))));
            }
            if cpu_b.is_none() && rsh.done.load(Ordering::SeqCst) {
                cpu_b = Some(snap(rsh.src_ticks.load(Ordering::SeqCst)));
            }
        }
        if !stopped && now >= end {
            if let (Some((_, down)), Some(_)) = (steps, restore.take()) {
                if slots.last().is_some_and(|s| s.2) && ctl.apply(&down).is_err() {
                    write_errors += 1;
                }
            }
            b.stop();
            stopped = true;
        }
        if let (Some((up, down)), false) = (steps, stopped) {
            if restore.is_some_and(|t| now >= t) {
                restore = None;
                if slots.last().is_some_and(|s| s.2) && ctl.apply(&down).is_err() {
                    write_errors += 1;
                }
            } else if restore.is_none() && now >= next_stim {
                let real = slots.len() % 2 == 1;
                let w0 = ns(Instant::now());
                if real && ctl.apply(&up).is_err() {
                    write_errors += 1;
                }
                slots.push((w0, ns(Instant::now()), real));
                restore = Some(Instant::now() + Duration::from_secs_f64(stim_ms / 1000.0));
                let jitter = (slots.len() as u64 * 7919 % 200) as f64;
                next_stim = Instant::now() + Duration::from_secs_f64((stim_every + jitter) / 1000.0);
            }
        }
        let tp = Instant::now();
        let mut took_raw = false;
        let pr = b.poll(now + Duration::from_millis(5))?;
        if matches!(pr, Poll::Pending) {
            addns(&blk[1], tp);
        }
        match pr {
            Poll::Packet(p) => {
                if let Record::RawPacket(_) = p.record {
                    pend_h.get_or_insert_with(|| ns(Instant::now()));
                    took_raw = true;
                }
            }
            Poll::Pending => {}
            Poll::Ended => break,
        }
        if took_raw {
            let s = spare.take().or_else(|| raw_pool.try_recv().ok()).unwrap_or_default();
            match b.take_drained(s) {
                Err(s) => spare = Some(s),
                Ok(v) => {
                    let h = pend_h.take().unwrap_or_else(|| ns(Instant::now()));
                    rec_recv += v.len() as u64;
                    if let Some(tx) = &rec_tx {
                        match tx.try_send(v.clone()) {
                            Ok(()) => rec_sent += v.len() as u64,
                            Err(_) => rec_dropped += v.len() as u64,
                        }
                    }
                    let mut look = look_pool.try_recv().unwrap_or_default();
                    look.clear();
                    let mut mid = None;
                    let lo_at = if chain.broken { None } else { chain.at };
                    if off % 2 != 0 || v.len() % 2 != 0 {
                        (chain.broken, chain.at) = (true, None);
                    } else if !chain.broken {
                        let split = v.len() - v.len().min(LOOK);
                        look.extend_from_slice(&v[split..]);
                        chain.step(&Evt3Decoder::highs_through_marks(&v[..split]));
                        mid = chain.at;
                        chain.step(&Evt3Decoder::highs_through_marks(&v[split..]));
                    }
                    off += v.len();
                    let (entry, lb) = std::mem::replace(&mut prev, (mid, look));
                    let entry = if chain.broken { None } else { entry };
                    let hi_at = if chain.broken { None } else { chain.at };
                    let mut tick = None;
                    if let (Some(p), Some(lo), Some(hi)) = (pol.as_mut(), lo_at, hi_at) {
                        for (e, buf, got, close, ack, fin) in fb_rx.try_iter() {
                            p.learn(e, buf, got, close, ack, fin, gate.due(e));
                        }
                        if (gpu_mode || tpl.get().is_some()) && !serial_only.load(Ordering::Relaxed) {
                            let tus = |a: (u64, u64)| ((a.1 << 24) | (a.0 << 12)) as i64;
                            let (t_lo, t_now) = (tus(lo), tus(hi));
                            let t_hi = t_now + 4095;
                            let (mut k, mut e) = p.next.unwrap_or_else(|| {
                                if gate_ends.is_empty() {
                                    (0, (t_lo.div_euclid(w_us) + 1) * w_us)
                                } else {
                                    let k = gate_ends.partition_point(|&x| x < t_lo);
                                    (k, gate_ends.get(k).map_or(i64::MAX, |x| x + 1))
                                }
                            });
                            let span = if gate_ends.is_empty() { w_us } else { w_us + closed };
                            while e < i64::MAX && e - span <= t_hi {
                                let c = match (&plan, rsh.start.get()) {
                                    (Some(pl), Some(s)) => s.duration_since(t0).as_nanos() as i64 + pl.sched_ns(e),
                                    _ => ns(Instant::now()) + ((e - t_now) as f64 * 1000.0 / speed) as i64,
                                };
                                let qi = if gate_ends.is_empty() { e.div_euclid(w_us) } else { k as i64 };
                                if let Some(q) = p.query.as_mut() {
                                    q.arrive(t_now, |t| if gate_ends.is_empty() { (t + w_us / 2).div_euclid(w_us) } else { nearest(&gate_ends, t) });
                                }
                                let lock = p.query.as_ref().map(|q| q.ahead(qi));
                                let admit = match lock {
                                    Some(Some((ahead, n))) => {
                                        let step = if ahead == 0 { n } else { ahead };
                                        let en = if gate_ends.is_empty() { e + step * w_us } else { gate_ends.get(k + step as usize).map_or(i64::MAX, |x| x + 1) };
                                        let cn = if en == i64::MAX { i64::MAX } else { c + ((en - e) as f64 * 1000.0 / speed) as i64 };
                                        p.decide_query(e, c, ahead == 0, cn)
                                    }
                                    Some(None) => {
                                        if let Some(q) = p.query.as_mut() {
                                            q.before_lock += 1;
                                        }
                                        p.decide(e, c)
                                    }
                                    None => p.decide(e, c),
                                };
                                gate.admit.lock().unwrap().insert(e, admit.then_some(c));
                                p.recent.push_back((e, admit));
                                if gate_ends.is_empty() {
                                    e += w_us;
                                } else {
                                    k += 1;
                                    e = gate_ends.get(k).map_or(i64::MAX, |x| x + 1);
                                }
                            }
                            p.next = Some((k, e));
                            while p.recent.front().is_some_and(|r| r.0 <= t_lo) {
                                p.recent.pop_front();
                            }
                            if !p.recent.is_empty() && p.recent.iter().all(|r| !r.1) {
                                tick = Some(t_lo);
                            }
                        }
                    }
                    if let (Some(g), Some(gw)) = (gin.as_mut(), gwin.as_mut()) {
                        if tick.is_some() {
                            dropped_bytes += v.len() as u64;
                        }
                        let ok = g.packet(&v, tick.is_some(), h, lo_at, hi_at, gw);
                        let _ = raw_back_main.send(v);
                        seq += 1;
                        if !ok {
                            break;
                        }
                        continue;
                    }
                    let v = if tick.is_some() {
                        dropped_bytes += v.len() as u64;
                        let _ = raw_back_main.send(v);
                        Vec::new()
                    } else {
                        v
                    };
                    let tw = Instant::now();
                    let r = to_work.send(Item { raw: v, h, look: lb, entry, seq, tick });
                    addns(&blk[0], tw);
                    if r.is_err() {
                        break;
                    }
                    seq += 1;
                }
            }
        }
    }
    drop(rec_tx);
    if let (Some(w), Some(path)) = (rec_writer, &record_path) {
        let (chunks, written) = w.join().map_err(|_| std::io::Error::other("the raw recorder panicked"))??;
        std::fs::write(format!("{out}/record_raw.json"), format!("{{\"path\":{path:?},\"bytes_received\":{rec_recv},\"bytes_sent\":{rec_sent},\"bytes_dropped\":{rec_dropped},\"bytes_written\":{written},\"chunks\":{chunks},\"complete\":{}}}
", rec_dropped == 0 && written == rec_recv))?;
    }
    let src_overrun = rsh.src_overrun_bytes.load(Ordering::SeqCst);
    let overrun = b.overrun_bytes() + src_overrun;
    let raw = b.drops();
    let lost = b.lost().map(str::to_string);
    drop(b);
    drop(to_work);
    for w in workers {
        w.join().map_err(|_| std::io::Error::other("a decode thread panicked"))?;
    }
    let (win, packets, tally) = sink.join().map_err(|_| std::io::Error::other("the sink thread panicked"))?;
    let mut gpu_s = String::from("null");
    let (mut win, packets, tally) = match (gin.take(), gwin.take(), gfill.take()) {
        (Some(mut g), Some(mut gw), Some(h)) => {
            let sent = g.send(true, true);
            let GIn { tx, packets, npk, ticks, ring_waits, no_time, odd, late_spill, gaps, gap_no_chain, .. } = g;
            drop(tx);
            drop(win);
            let (tail, jobs, words, falls, part, resets, prio, lat, kms, fused) = h.join().map_err(|_| std::io::Error::other("the GPU fill thread panicked"))?.map_err(std::io::Error::other)?;
            gw.in_win = tail;
            gpu_s = format!("{{\"jobs\":{jobs},\"words\":{words},\"th_falls\":{falls},\"partial_groups\":{part},\"ring_waits\":{ring_waits},\"no_time_packets\":{no_time},\"odd_packets\":{odd},\"spill_jobs\":{late_spill},\"final_sent\":{sent},\"copy\":{gcopy},\"job_kb\":{job_kb},\"gaps\":{gaps},\"resets\":{resets},\"gap_no_chain\":{gap_no_chain},\"stream_priority_range\":[{},{}],\"step_kb\":{step_kb},\"step_idle\":{idle_step},\"seg\":{gpu_seg},\"group\":{gpu_group},\"preclose_us\":{preclose_us},\"publish\":{gpu_publish},\"inputs\":\"{}\",\"fuse_kb\":{fuse_kb},\"fuse_seg\":{fuse_seg},\"spin\":{gpu_spin},\"fused_jobs\":{fused},\"kernel_ms\":[{}],\"close\":{{{}}}}}", prio.0, prio.1, if dev_inputs { "device" } else { "mapped" }, kms.iter().map(|v| format!("{v:.1}")).collect::<Vec<_>>().join(","), ["wait", "run", "publish", "ready", "words_x1e6", "from_arrival", "send"].iter().enumerate().map(|(k, n)| stats(n, &mut lat.iter().map(|l| l[k]).collect())).collect::<Vec<_>>().join(","));
            let mut csv = String::from("end_us,send_ns,wait_ns,run_ns,publish_ns,ready_ns,from_arrival_ns,words\n");
            for l in &lat {
                csv.push_str(&format!("{},{},{},{},{},{},{},{}\n", l[7] as i64, l[6] as i64, l[0] as i64, l[1] as i64, l[2] as i64, l[3] as i64, l[5] as i64, (l[4] / 1e6) as i64));
            }
            std::fs::write(std::path::Path::new(out).join("gpu_close.csv"), csv)?;
            (gw, packets, [npk - ticks, 0, 0, ticks])
        }
        _ => (win, packets, tally),
    };
    for w in fillers {
        w.join().map_err(|_| std::io::Error::other("a fill thread panicked"))?;
    }
    let counts = std::mem::take(&mut win.counts);
    let policy_s = match &pol {
        Some(p) => format!("{{\"query_every\":{},\"query_period\":{},\"query_anchor\":{},\"query_lock_at\":{},\"query_relocks\":{},\"query_before_lock\":{},\"query_skip_ms\":{},\"queries_seen\":{},\"deadline_ms\":{},\"margin_ms\":{},\"windows_admitted\":{},\"windows_skipped\":{},\"spacing_skips\":{},\"spacing\":{},\"windows_skipped_at_sink\":{},\"packets_dropped\":{},\"bytes_dropped\":{dropped_bytes},\"gpu_late_dropped\":{},\"ready_ms\":{},\"serve_ms\":{}}}", p.query.as_ref().map_or(0, |q| q.fixed), p.query.as_ref().map_or(0, |q| q.period), p.query.as_ref().and_then(|q| q.anchor).unwrap_or(-1), p.query.as_ref().and_then(|q| q.lock_at).unwrap_or(-1), p.query.as_ref().map_or(0, |q| q.relocks), p.query.as_ref().map_or(0, |q| q.before_lock), j(p.skip_ns as f64 / 1e6), p.query.as_ref().map_or(0, |q| q.seen), j(deadline_ns as f64 / 1e6), j(margin_ns as f64 / 1e6), p.admitted, p.skipped, p.spaced, p.spacing, win.policy_skipped, tally[3], guard_dropped.load(Ordering::Relaxed), j(p.ready_ns / 1e6), j(p.serve_ns / 1e6)),
        None => "null".into(),
    };
    let (skipped, first_t) = (win.skipped, win.first);
    let trig = std::mem::take(&mut win.trig);
    let tail_open = win.in_win;
    drop(win);
    let (done, pack_errors, persist_dropped) = gpu.join().map_err(|_| std::io::Error::other("the GPU thread panicked"))?;
    if let Some(h) = det_writer {
        h.join().map_err(|_| std::io::Error::other("the detections writer panicked"))?;
    }
    let mut persist = String::from("null");
    if let (Some(w), Some(path)) = (writer, &persist_path) {
        let (written, wsecs) = w.join().map_err(|_| std::io::Error::other("the persist writer panicked"))??;
        let want: Vec<u64> = done.iter().filter_map(|d| d.packed).collect();
        let chunk = floats / 2;
        let mut f = std::io::BufReader::new(std::fs::File::open(path)?);
        let mut b = vec![0u8; chunk];
        let (mut equal, mut read) = (0u64, 0u64);
        use std::io::Read;
        while f.read_exact(&mut b).is_ok() {
            if want.get(read as usize) == Some(&fnv(&b)) {
                equal += 1;
            }
            read += 1;
        }
        let bytes = std::fs::metadata(path)?.len();
        persist = format!("{{\"windows_closed\":{},\"windows_written\":{written},\"windows_read_back\":{read},\"read_back_equal\":{equal},\"dropped_before_disk\":{persist_dropped},\"pack_errors\":{pack_errors},\"file_bytes\":{bytes},\"write_mb_per_s\":{:.2}}}", done.len(), bytes as f64 / wsecs.max(1e-9) / 1e6);
    }
    let block = 1_000_000_000i64;
    let mut off_hi = std::collections::BTreeMap::<i64, i64>::new();
    for &(h, s) in &packets {
        let o = h - s * 1000;
        off_hi.entry(h / block).and_modify(|m| *m = (*m).min(o)).or_insert(o);
    }
    let off = |h: i64| -> Option<i64> { off_hi.get(&(h / block)).copied() };
    let mut age: Vec<f64> = packets.iter().filter_map(|&(h, s)| off(h).map(|o| (h - s * 1000 - o) as f64)).collect();
    let (mut cpu, mut gpu_l, mut pred, mut infer) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let (mut gpu_c, mut pred_c) = (Vec::new(), Vec::new());
    let real_w0: Vec<i64> = slots.iter().filter(|s| s.2).map(|s| s.0).collect();
    let near = |h: i64| real_w0.iter().any(|&w| h >= w && h < w + 500_000_000);
    let mut wl = std::io::BufWriter::new(std::fs::File::create(format!("{out}/windows.csv"))?);
    writeln!(wl, "end_us,events,close_ns,gpu_ns,pred_ns,dets,tensor_cpu_lo_ns,tensor_gpu_lo_ns,pred_lo_ns")?;
    for w in &done {
        let Some(o) = off(w.close_ns) else { continue };
        let refn = w.end_us * 1000 + o;
        let l = |x: Option<i64>| x.map(|v| v - refn);
        if w.buf.is_some() {
            cpu.push((w.close_ns - refn) as f64);
        }
        if let Some(v) = l(w.gpu_ns) {
            gpu_l.push(v as f64);
        }
        if let Some(v) = l(w.pred_ns) {
            pred.push(v as f64);
        }
        if !near(w.close_ns) {
            gpu_c.extend(l(w.gpu_ns).map(|v| v as f64));
            pred_c.extend(l(w.pred_ns).map(|v| v as f64));
        }
        if let (Some(g), Some(p)) = (w.gpu_ns, w.pred_ns) {
            infer.push((p - g) as f64);
        }
        let s = |x: Option<i64>| x.map_or(String::new(), |v| v.to_string());
        writeln!(wl, "{},{},{},{},{},{},{},{},{}", w.end_us, w.events, w.close_ns, s(w.gpu_ns), s(w.pred_ns), w.dets, w.close_ns - refn, s(l(w.gpu_ns)), s(l(w.pred_ns)))?;
    }
    wl.flush()?;
    let first = first_t.unwrap_or(0);
    let mut sl = std::io::BufWriter::new(std::fs::File::create(format!("{out}/stim.csv"))?);
    writeln!(sl, "w0_ns,w1_ns,real,detected,onset_end_us,thr,bg_max,min_transport_hi_ns")?;
    let (mut deltas, mut real_hits, mut real_n, mut ctrl_hits, mut ctrl_n) = (Vec::new(), 0u32, 0u32, 0u32, 0u32);
    for &(w0, w1, real) in &slots {
        let Some(o) = off(w0) else { continue };
        let sw = (w0 - o) / 1000 - first;
        let bin = |us: i64| (us.max(0) / BIN_US) as usize;
        let bg: Vec<u32> = counts.get(bin(sw - 200_000)..bin(sw - 10_000)).unwrap_or(&[]).to_vec();
        if bg.len() < 100 {
            continue;
        }
        let m = bg.iter().map(|&c| f64::from(c)).sum::<f64>() / bg.len() as f64;
        let mx = *bg.iter().max().unwrap_or(&0);
        let thr = (2.0 * f64::from(mx)).max(m + 10.0 * m.sqrt());
        let hit = (bin(sw)..bin(sw + 50_000).min(counts.len())).find(|&k| f64::from(counts[k]) > thr);
        let (onset, delta) = match hit {
            Some(k) => {
                let end_us = (k as i64 + 1) * BIN_US + first;
                (Some(end_us), Some(o - (w0 - end_us * 1000)))
            }
            None => (None, None),
        };
        if real {
            real_n += 1;
            real_hits += u32::from(hit.is_some());
            if let Some(dl) = delta {
                deltas.push(dl as f64);
            }
        } else {
            ctrl_n += 1;
            ctrl_hits += u32::from(hit.is_some());
        }
        writeln!(sl, "{w0},{w1},{real},{},{},{thr:.1},{mx},{}", hit.is_some(), onset.map_or(String::new(), |v| v.to_string()), delta.map_or(String::new(), |v| v.to_string()))?;
    }
    sl.flush()?;
    let span = |v: &Vec<(i64, i64)>| v.last().zip(v.first()).map_or(0.0, |(a, z)| (a.0 - z.0) as f64 / 1e9);
    let total: u64 = done.iter().map(|w| w.events).sum();
    let mut dl = deltas.clone();
    let summary = format!(
        "{{\"seconds\":{:.3},\"events_in_windows\":{total},\"events_per_s\":{:.0},\"windows\":{},\"windows_skipped_no_buffer\":{},\"windows_with_prediction\":{},\"overrun_bytes\":{overrun},\"lost\":{},\"write_errors\":{write_errors},\"engine\":{},\"window_ms\":{},\"bins\":{bins},{},{},{},{},{},{},{},\"stim\":{{\"real\":{real_n},\"real_detected\":{real_hits},\"controls\":{ctrl_n},\"control_detected\":{ctrl_hits},{}}},\"min_transport_hi_ns_max\":{},\"persist\":{persist},\"raw_loss\":{{\"stage\":\"Transport\",\"cause\":\"QueueOverflow\",\"bytes\":{},\"events_exact\":{}}}}}\n",
        span(&packets),
        total as f64 / span(&packets).max(1e-9),
        done.len(),
        skipped,
        pred.len(),
        lost.map_or("null".into(), |l| format!("{l:?}")),
        get("--engine").map_or("null".into(), |e| format!("{e:?}")),
        w_us as f64 / 1000.0,
        stats("packet_age_lo", &mut age),
        stats("tensor_cpu_lo", &mut cpu),
        stats("tensor_gpu_lo", &mut gpu_l),
        stats("prediction_lo", &mut pred),
        stats("tensor_gpu_lo_away_from_stim", &mut gpu_c),
        stats("prediction_lo_away_from_stim", &mut pred_c),
        stats("inference", &mut infer),
        stats("min_transport_hi", &mut dl),
        j(deltas.iter().cloned().fold(f64::NAN, f64::max)),
        raw.bytes,
        raw.events,
    );
    std::fs::write(format!("{out}/summary.json"), &summary)?;
    print!("{summary}");
    if let (Some(p), Some(start)) = (&plan, rsh.start.get()) {
        let s0 = start.duration_since(t0).as_nanos() as i64;
        let (mut lc, mut lg, mut lp, mut pc, mut pp) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let (mut sa, mut sb, mut su, mut si) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let mut rl = std::io::BufWriter::new(std::fs::File::create(format!("{out}/replay_windows.csv"))?);
        writeln!(rl, "end_us,events,sched_ns,close_lat_ns,upload_lat_ns,pred_lat_ns,trigger_us,pipe_close_ns,pipe_pred_ns")?;
        let mut w3 = std::io::BufWriter::new(std::fs::File::create(format!("{out}/windows3.csv"))?);
        writeln!(w3, "end_us,events,has_buf,sched_ns,close_lat_ns,pub_lat_ns,gpu_lat_ns,run_lat_ns,done_lat_ns,kept")?;
        for (i, w) in done.iter().enumerate() {
            let r = s0 + p.sched_ns(w.end_us);
            let tg = trig.get(i).copied().unwrap_or(w.end_us).max(w.end_us);
            if let (Some(a), Some(b)) = (w.ack_ns, w.pub_ns) {
                sa.push((a - w.close_ns) as f64);
                sb.push((b - a) as f64);
            }
            if let (Some(b), Some(g)) = (w.pub_ns, w.gpu_ns) {
                su.push((g - b) as f64);
            }
            if let (Some(g), Some(q)) = (w.gpu_ns, w.pred_ns) {
                si.push((q - g) as f64);
            }
            let r2 = s0 + p.sched_ns(tg);
            if w.buf.is_some() {
                pc.push((w.close_ns - r2) as f64);
            }
            pp.extend(w.pred_ns.map(|v| (v - r2) as f64));
            let l = |x: Option<i64>| x.map(|v| v - r);
            if w.buf.is_some() {
                lc.push((w.close_ns - r) as f64);
            }
            lg.extend(l(w.gpu_ns).map(|v| v as f64));
            lp.extend(l(w.pred_ns).map(|v| v as f64));
            let s = |x: Option<i64>| x.map_or(String::new(), |v| v.to_string());
            writeln!(w3, "{},{},{},{r},{},{},{},{},{},{}", w.end_us, w.events, i32::from(w.buf.is_some()), w.close_ns - r, s(l(w.pub_ns)), s(l(w.gpu_ns)), s(l(w.pred_ns)), s(l(w.nms_ns)), w.kept)?;
            writeln!(rl, "{},{},{r},{},{},{},{tg},{},{}", w.end_us, w.events, w.close_ns - r, s(l(w.gpu_ns)), s(l(w.pred_ns)), w.close_ns - r2, s(w.pred_ns.map(|v| v - r2)))?;
        }
        rl.flush()?;
        w3.flush()?;
        let tck = replay::ticks_per_s();
        let cpu = match (cpu_a, cpu_b) {
            (Some(a), Some(z)) => {
                let wall = z.0.duration_since(a.0).as_secs_f64();
                let c = |x: u64, y: u64| j(y.saturating_sub(x) as f64 / tck / wall);
                format!("{{\"wall_s\":{wall:.3},\"process_cores\":{},\"decode_main_cores\":{},\"gpu_thread_cores\":{},\"replay_source_cores\":{},\"decode_thread_cores\":{},\"sink_thread_cores\":{},\"fill_thread_cores\":{},\"process_minus_source_cores\":{}}}", c(a.1, z.1), c(a.2, z.2), c(a.3, z.3), c(a.4, z.4), c(a.5, z.5), c(a.6, z.6), c(a.7, z.7), j(((z.1 - a.1) as f64 - z.4.saturating_sub(a.4) as f64) / tck / wall))
            }
            _ => "null".into(),
        };
        let offered = p.events_per_loop * p.loops as u64;
        let wall = p.wall_secs();
        let late_ms = rsh.late_max_ns.load(Ordering::SeqCst) as f64 / 1e6;
        let late_n = rsh.late_over_1ms.load(Ordering::SeqCst);
        let zero = overrun == 0 && skipped == 0 && late_n == 0 && raw.bytes == 0;
        let blk_s = format!("[{}]", blk.iter().map(|a| format!("{:.1}", a.load(Ordering::Relaxed) as f64 / 1e6)).collect::<Vec<_>>().join(","));
        let rj = format!(
            "{{\"speed\":{speed},\"loops\":{},\"replay_wall_s\":{wall:.3},\"events_offered\":{offered},\"offered_events_per_s\":{:.0},\"events_in_windows\":{},\"events_closed_windows\":{total},\"events_tail_open\":{tail_open},\"chunks_planned\":{},\"chunks_delivered\":{},\"source_late_max_ms\":{late_ms:.3},\"source_late_over_1ms\":{late_n},\"overrun_bytes\":{overrun},\"source_queue_overrun_bytes\":{src_overrun},\"raw_drop_bytes\":{},\"windows\":{},\"windows_skipped\":{skipped},\"windows_with_prediction\":{},\"window_ms_recording\":{},\"zero_drop\":{zero},\"decode_workers\":{nwork},\"packets_parallel\":{},\"packets_redone\":{},\"packets_serial\":{},{},{},{},{},{},{},{},{},{},\"policy\":{policy_s},\"tensor\":\"{}\",\"gpu\":{gpu_s},\"blocked_ms\":{blk_s},\"cpu\":{cpu}}}
",
            p.loops, offered as f64 / wall, total + tail_open, p.cuts.len() * p.loops, rsh.delivered.load(Ordering::SeqCst), raw.bytes, done.len(), pred.len(), w_us as f64 / 1000.0, tally[0], tally[1], tally[2],
            stats("tensor_ready_lat", &mut lc), stats("upload_lat", &mut lg), stats("prediction_lat", &mut lp), stats("pipeline_tensor_lat", &mut pc), stats("pipeline_prediction_lat", &mut pp),
            stats("close_to_ack", &mut sa), stats("publish", &mut sb), stats("upload", &mut su), stats("inference", &mut si),
            if gpu_mode { "gpu" } else { "cpu" },
        );
        std::fs::write(format!("{out}/replay.json"), &rj)?;
        replay::dump_stalls(&rsh, &format!("{out}/replay_stalls.csv"))?;
        print!("{rj}");
    }
    Ok(())
}

#[cfg(test)]
mod query_clock_tests {
    use super::{latest_start_late, nearest, Policy, QueryClock};

    fn latest_start_own_rate(t: i64, s: &[i64], d: i64, r: i64, n: i64) -> f64 {
        let h = d - r - t;
        let (mut now, mut hits) = (0i64, 0i64);
        for k in 0..n {
            let close = k * t;
            if latest_start_late(now.max(close + r), close, h, d) {
                continue;
            }
            now = now.max(close + r) + s[k as usize % s.len()];
            hits += i64::from(now <= close + d);
        }
        hits as f64 / n as f64
    }

    #[test]
    fn latest_start_late_is_strict_at_the_latest_start() {
        assert!(!latest_start_late(30, 0, 20, 50));
        assert!(latest_start_late(31, 0, 20, 50));
    }

    #[test]
    fn latest_start_reaches_the_service_rate_bound_under_overload() {
        let rate = latest_start_own_rate(10_000_000, &[15_000_000], 50_000_000, 1_000_000, 6000);
        assert!((rate - 10.0 / 15.0).abs() < 0.01, "{rate}");
        let rate = latest_start_own_rate(10_000_000, &[12_000_000, 18_000_000, 15_000_000], 50_000_000, 1_000_000, 6000);
        assert!(rate >= 10.0 / 15.0 - 0.01, "{rate}");
    }

    const W: i64 = 8_333_333;

    fn pol(serve_ms: f64, fixed: i64, queries: Vec<i64>) -> Policy {
        Policy { budget_ns: -5_000_000, ready_ns: 1e6, serve_ns: serve_ms * 1e6, free_at: 0, inflight: Default::default(), recent: Default::default(), next: None, admitted: 0, skipped: 0, last: None, spaced: 0, spacing: 1.1, query: Some(QueryClock { times: queries, fixed, ..Default::default() }), skip_ns: 0 }
    }

    fn overload(skip_ms: f64, serve_ms: f64, w: i64, n: i64) -> Vec<bool> {
        let q: Vec<i64> = (1..n + 4).step_by(2).collect();
        let mut p = pol(serve_ms, 2, q);
        p.skip_ns = (skip_ms * 1e6) as i64;
        (0..n)
            .map(|i| {
                p.query.as_mut().unwrap().arrive(i, |t| t);
                match p.query.as_ref().unwrap().ahead(i) {
                    Some((ahead, per)) => {
                        let step = if ahead == 0 { per } else { ahead };
                        p.decide_query(i, i * w, ahead == 0, (i + step) * w)
                    }
                    None => false,
                }
            })
            .collect()
    }

    #[test]
    fn skip_off_runs_every_query_window_under_overload() {
        let got = overload(0.0, 30.0, W, 400);
        assert!((1..400).step_by(2).all(|i| got[i as usize]));
    }

    #[test]
    fn skip_admits_the_optimal_share_of_query_windows_under_overload() {
        let got = overload(50.0, 30.0, W, 4001);
        let on: Vec<bool> = (3..4001).step_by(2).map(|i| got[i as usize]).collect();
        let rate = on.iter().filter(|&&a| a).count() as f64 / on.len() as f64;
        assert!((rate - 2.0 * W as f64 / 30e6).abs() < 0.01, "{rate}");
        assert!((0..4001).filter(|i| i % 2 == 0).all(|i| !got[i as usize]));
    }

    #[test]
    fn skip_admits_every_query_window_when_the_engine_keeps_up() {
        let got = overload(50.0, 12.0, W, 400);
        assert!((1..400).step_by(2).all(|i| got[i as usize]));
    }

    #[test]
    fn skip_drops_every_query_window_whose_finish_is_past_the_deadline() {
        let got = overload(10.0, 12.0, W, 40);
        assert!((1..40).step_by(2).all(|i| !got[i as usize]));
    }

    fn run(p: &mut Policy, n: i64, done_after: i64) -> Vec<bool> {
        (0..n)
            .map(|i| {
                p.query.as_mut().unwrap().arrive(i, |t| t);
                p.inflight.retain(|&e, _| e + done_after > i);
                match p.query.as_ref().unwrap().ahead(i) {
                    Some((ahead, per)) => {
                        let step = if ahead == 0 { per } else { ahead };
                        p.decide_query(i, i * W, ahead == 0, (i + step) * W)
                    }
                    None => {
                        p.query.as_mut().unwrap().before_lock += 1;
                        p.decide(i, i * W)
                    }
                }
            })
            .collect()
    }

    #[test]
    fn phase_is_learned_from_the_first_query() {
        let q: Vec<i64> = (1..40).step_by(2).collect();
        let mut p = pol(12.0, 2, q);
        let got = run(&mut p, 24, 2);
        assert_eq!(&got[1..], &(1..24).map(|i| i % 2 == 1).collect::<Vec<_>>()[..]);
        let c = p.query.as_ref().unwrap();
        assert_eq!((c.period, c.lock_at, c.relocks, c.before_lock), (2, Some(1), 0, 1));
    }

    #[test]
    fn the_other_phase_serves_the_other_windows() {
        let q: Vec<i64> = (2..40).step_by(2).collect();
        let mut p = pol(12.0, 2, q);
        let got = run(&mut p, 24, 2);
        assert_eq!(&got[2..], &(2..24).map(|i| i % 2 == 0).collect::<Vec<_>>()[..]);
    }

    #[test]
    fn period_is_learned_from_the_first_two_queries() {
        let q: Vec<i64> = (1..40).step_by(2).collect();
        let mut p = pol(12.0, 0, q);
        let got = run(&mut p, 24, 2);
        let c = p.query.as_ref().unwrap();
        assert_eq!((c.period, c.lock_at), (2, Some(3)));
        assert_eq!(&got[3..], &(3..24).map(|i| i % 2 == 1).collect::<Vec<_>>()[..]);
    }

    #[test]
    fn an_off_grid_query_relocks_the_phase() {
        let mut q: Vec<i64> = vec![1, 3, 5, 7];
        q.extend((10..40).step_by(2));
        let mut p = pol(12.0, 2, q);
        let got = run(&mut p, 24, 2);
        assert_eq!(p.query.as_ref().unwrap().relocks, 1);
        assert_eq!(&got[10..], &(10..24).map(|i| i % 2 == 0).collect::<Vec<_>>()[..]);
    }

    #[test]
    fn light_load_also_serves_windows_that_finish_before_the_next_query() {
        let q: Vec<i64> = (1..40).step_by(2).collect();
        let mut p = pol(12.0, 2, q);
        let w = 25_000_000;
        let got: Vec<bool> = (0..12)
            .map(|i| {
                p.query.as_mut().unwrap().arrive(i, |t| t);
                match p.query.as_ref().unwrap().ahead(i) {
                    Some((ahead, per)) => {
                        let step = if ahead == 0 { per } else { ahead };
                        p.decide_query(i, i * w, ahead == 0, (i + step) * w)
                    }
                    None => true,
                }
            })
            .collect();
        assert!(got.into_iter().all(|a| a));
    }

    #[test]
    fn query_times_map_to_the_nearest_window_end() {
        let ends = [50_000, 100_046, 150_093];
        assert_eq!(nearest(&ends, 100_045), 1);
        assert_eq!(nearest(&ends, 100_048), 1);
        assert_eq!(nearest(&ends, 49_998), 0);
        assert_eq!(nearest(&ends, 150_095), 2);
    }
}
