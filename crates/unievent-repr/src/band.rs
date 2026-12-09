use super::*;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Mutex;

const MIN_PER_THREAD: usize = 1 << 15;
const KEEP_BYTES: usize = 512 << 20;
const KEEP_MAX: usize = 96;

pub(crate) struct Spare<T> {
    pid: AtomicU32,
    free: Mutex<Vec<Vec<T>>>,
}

impl<T: Copy> Spare<T> {
    const fn new() -> Self {
        Spare { pid: AtomicU32::new(0), free: Mutex::new(Vec::new()) }
    }

    fn mine(&self) -> bool {
        let me = std::process::id();
        match self.pid.compare_exchange(0, me, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => true,
            Err(p) => p == me,
        }
    }

    fn filled(&self, n: usize, v: T) -> Vec<T> {
        let mut out = if self.mine() {
            let mut g = self.free.lock().unwrap_or_else(|e| e.into_inner());
            match g.iter().position(|b| b.capacity() >= n) {
                Some(i) => g.swap_remove(i),
                None => g.pop().unwrap_or_default(),
            }
        } else {
            Vec::new()
        };
        out.clear();
        out.resize(n, v);
        out
    }

    fn filled_uninit(&self, n: usize) -> Vec<T> {
        let mut out = if self.mine() {
            let mut g = self.free.lock().unwrap_or_else(|e| e.into_inner());
            match g.iter().position(|b| b.capacity() >= n) {
                Some(i) => g.swap_remove(i),
                None => g.pop().unwrap_or_default(),
            }
        } else {
            Vec::new()
        };
        out.clear();
        out.reserve(n);
        out
    }

    fn give(&self, mut b: Vec<T>) {
        if b.capacity() == 0 || b.capacity() * std::mem::size_of::<T>() > KEEP_BYTES || !self.mine() {
            return;
        }
        b.clear();
        let mut g = self.free.lock().unwrap_or_else(|e| e.into_inner());
        if g.len() < KEEP_MAX {
            g.push(b);
        }
    }
}

static F64: Spare<f64> = Spare::new();
static F32: Spare<f32> = Spare::new();
static I64: Spare<i64> = Spare::new();
static FLAG: Spare<bool> = Spare::new();
static U32: Spare<u32> = Spare::new();

pub(crate) trait Grid: Cell + Send + Sync + 'static {
    const ZERO: Self;
    fn spare() -> &'static Spare<Self>
    where
        Self: Sized;
    fn out(self) -> f32;
    const WIDE: bool = false;
}

impl Grid for f64 {
    const ZERO: Self = 0.0;
    const WIDE: bool = true;
    fn spare() -> &'static Spare<Self> {
        &F64
    }
    #[inline(always)]
    fn out(self) -> f32 {
        self as f32
    }
}

impl Grid for f32 {
    const ZERO: Self = 0.0;
    fn spare() -> &'static Spare<Self> {
        &F32
    }
    #[inline(always)]
    fn out(self) -> f32 {
        self
    }
}

#[derive(Clone, Copy)]
struct Dst(*mut f32);
unsafe impl Send for Dst {}
unsafe impl Sync for Dst {}

#[derive(Clone, Copy, Default)]
#[repr(C)]
pub(crate) struct Rec {
    pub t: i64,
    pub x: u16,
    pub y: u16,
    pub p: u8,
}

static REC: Spare<Rec> = Spare::new();

pub(crate) fn surface_scratch(n: usize) -> (Vec<i64>, Vec<bool>) {
    (I64.filled(n, i64::MIN), FLAG.filled(n, false))
}

pub(crate) fn surface_return(last: Vec<i64>, at_min: Vec<bool>) {
    I64.give(last);
    FLAG.give(at_min);
}

pub(crate) struct Split {
    pub lo: i64,
    pub hi: i64,
    pub oog: u64,
    pub bands: Vec<(usize, usize)>,
    pub idx: Vec<u32>,
    pub recs: Vec<Rec>,
    pub packed: bool,
    pub starts: Vec<usize>,
    pub threads: usize,
}

const MIN_PACK: usize = 1 << 16;

fn band_bytes() -> usize {
    static B: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *B.get_or_init(|| std::env::var("EVENT_VISION_SDK_BAND_BYTES").ok().and_then(|v| v.parse().ok()).filter(|&v: &usize| v >= 4096).unwrap_or(1 << 20))
}

pub(crate) fn cache_bands(n: usize, h: usize, grid_bytes: usize) -> usize {
    if n < MIN_PACK {
        return 1;
    }
    grid_bytes.div_ceil(band_bytes()).clamp(1, h.max(1)).min(u16::MAX as usize)
}

pub(crate) fn workers(n: usize, h: usize) -> usize {
    if unievent_parallel::in_worker() {
        return 1;
    }
    unievent_parallel::threads().min(64).min(n / MIN_PER_THREAD + 1).min(h.max(1)).max(1)
}

fn run<R: Send, F: Fn(usize) -> R + Sync>(tasks: usize, f: F) -> Vec<R> {
    run_on(tasks, tasks, f)
}

fn run_on<R: Send, F: Fn(usize) -> R + Sync>(tasks: usize, threads: usize, f: F) -> Vec<R> {
    let pool = if tasks > 1 && threads > 1 { unievent_parallel::pool_for(threads.min(tasks)) } else { None };
    match pool {
        Some(pool) => {
            let mut slots: Vec<Option<R>> = (0..tasks).map(|_| None).collect();
            pool.in_place_scope(|s| {
                for (k, slot) in slots.iter_mut().enumerate() {
                    let f = &f;
                    s.spawn(move |_| *slot = Some(f(k)));
                }
            });
            slots.into_iter().map(|s| s.expect("band task completed")).collect()
        }
        None => (0..tasks).map(f).collect(),
    }
}

pub(crate) fn split(ev: &EventSlice, threads: usize) -> Split {
    split_for(ev, threads, 1, false)
}

pub(crate) fn split_for(ev: &EventSlice, threads: usize, want: usize, pack: bool) -> Split {
    let (w, h) = (ev.geometry.width as usize, ev.geometry.height as usize);
    let n = ev.t.len();
    let threads = threads.max(1);
    let one = |lo, hi, oog, bands| Split { lo, hi, oog, bands, idx: Vec::new(), recs: Vec::new(), packed: false, starts: Vec::new(), threads };
    if threads <= 1 && want <= 1 {
        let (mut lo, mut hi, mut oog) = (i64::MAX, i64::MIN, 0u64);
        for i in 0..n {
            if (ev.x[i] as usize) < w && (ev.y[i] as usize) < h {
                lo = lo.min(ev.t[i]);
                hi = hi.max(ev.t[i]);
            } else {
                oog += 1;
            }
        }
        return one(lo, hi, oog, vec![(0, h)]);
    }
    let chunk = n.div_ceil(threads).max(1);
    let tasks = n.div_ceil(chunk).max(1);
    let pre = run(tasks, |k| {
        let (mut lo, mut hi, mut oog) = (i64::MAX, i64::MIN, 0u64);
        let mut rows = vec![0u32; h];
        for i in k * chunk..((k + 1) * chunk).min(n) {
            let (x, y) = (ev.x[i] as usize, ev.y[i] as usize);
            if x < w && y < h {
                rows[y] += 1;
                lo = lo.min(ev.t[i]);
                hi = hi.max(ev.t[i]);
            } else {
                oog += 1;
            }
        }
        (lo, hi, oog, rows)
    });
    let (mut lo, mut hi, mut oog) = (i64::MAX, i64::MIN, 0u64);
    let mut rows = vec![0u64; h];
    for (a, b, c, r) in &pre {
        lo = lo.min(*a);
        hi = hi.max(*b);
        oog += c;
        for (s, &v) in rows.iter_mut().zip(r) {
            *s += v as u64;
        }
    }
    let total: u64 = rows.iter().sum();
    let mut bands = Vec::new();
    if want > threads {
        let per = h.div_ceil(want.min(h.max(1))).max(1);
        let mut y = 0;
        while y < h {
            bands.push((y, (y + per).min(h)));
            y += per;
        }
    } else {
        let nb = threads.min(h.max(1));
        let (mut start, mut acc) = (0usize, 0u64);
        for (y, &c) in rows.iter().enumerate() {
            acc += c;
            if bands.len() + 1 < nb && acc > 0 && acc * nb as u64 >= total * (bands.len() as u64 + 1) {
                bands.push((start, y + 1));
                start = y + 1;
            }
        }
        if start < h || bands.is_empty() {
            bands.push((start, h));
        }
    }
    let nb = bands.len();
    if nb < 2 || n > u32::MAX as usize {
        return one(lo, hi, oog, bands);
    }
    let mut of_row = vec![0u16; h];
    for (b, &(y0, y1)) in bands.iter().enumerate() {
        of_row[y0..y1].iter_mut().for_each(|v| *v = b as u16);
    }
    let mut starts = vec![0usize; nb + 1];
    for (b, &(y0, y1)) in bands.iter().enumerate() {
        starts[b + 1] = starts[b] + rows[y0..y1].iter().sum::<u64>() as usize;
    }
    let mut offs = vec![0usize; tasks * nb];
    let mut run_b = starts[..nb].to_vec();
    for (k, p) in pre.iter().enumerate() {
        for (b, &(y0, y1)) in bands.iter().enumerate() {
            offs[k * nb + b] = run_b[b];
            run_b[b] += p.3[y0..y1].iter().map(|&v| v as usize).sum::<usize>();
        }
    }
    drop(pre);
    let (of_row, offs) = (&of_row, &offs);
    if pack {
        let mut recs = REC.filled_uninit(starts[nb]);
        let dst = RecDst(recs.as_mut_ptr());
        run(tasks, move |k| {
            let dst = dst;
            let mut o: Vec<usize> = offs[k * nb..(k + 1) * nb].to_vec();
            for i in k * chunk..((k + 1) * chunk).min(n) {
                let (x, y) = (ev.x[i], ev.y[i]);
                if (x as usize) < w && (y as usize) < h {
                    let b = of_row[y as usize] as usize;
                    unsafe { dst.0.add(o[b]).write(Rec { t: ev.t[i], x, y, p: ev.p[i] }) };
                    o[b] += 1;
                }
            }
        });
        unsafe { recs.set_len(starts[nb]) };
        return Split { lo, hi, oog, bands, idx: Vec::new(), recs, packed: true, starts, threads };
    }
    let mut idx = U32.filled_uninit(starts[nb]);
    let dst = Idx(idx.as_mut_ptr());
    run(tasks, move |k| {
        let dst = dst;
        let mut o: Vec<usize> = offs[k * nb..(k + 1) * nb].to_vec();
        for i in k * chunk..((k + 1) * chunk).min(n) {
            let (x, y) = (ev.x[i] as usize, ev.y[i] as usize);
            if x < w && y < h {
                let b = of_row[y] as usize;
                unsafe { dst.0.add(o[b]).write(i as u32) };
                o[b] += 1;
            }
        }
    });
    unsafe { idx.set_len(starts[nb]) };
    Split { lo, hi, oog, bands, idx, recs: Vec::new(), packed: false, starts, threads }
}

impl Split {
    pub(crate) fn give(self) {
        U32.give(self.idx);
        REC.give(self.recs);
    }

    #[inline(always)]
    fn each(&self, b: usize, ev: &EventSlice, mut f: impl FnMut(usize, usize, i64, u8)) {
        if self.packed {
            for r in &self.recs[self.starts[b]..self.starts[b + 1]] {
                f(r.x as usize, r.y as usize, r.t, r.p);
            }
        } else if self.starts.is_empty() {
            for i in 0..ev.t.len() {
                f(ev.x[i] as usize, ev.y[i] as usize, ev.t[i], ev.p[i]);
            }
        } else {
            for &i in &self.idx[self.starts[b]..self.starts[b + 1]] {
                let i = i as usize;
                f(ev.x[i] as usize, ev.y[i] as usize, ev.t[i], ev.p[i]);
            }
        }
    }
}

#[derive(Clone, Copy)]
struct RecDst(*mut Rec);
unsafe impl Send for RecDst {}
unsafe impl Sync for RecDst {}

#[derive(Clone, Copy)]
struct Idx(*mut u32);
unsafe impl Send for Idx {}
unsafe impl Sync for Idx {}

fn shape_into(out: &mut Tensor, shape: &[usize]) -> Result<usize, ReprError> {
    out.shape.clear();
    out.data.clear();
    let n = cells(shape)?;
    reserve(&mut out.data, n)?;
    out.shape.extend_from_slice(shape);
    Ok(n)
}

pub(crate) fn voxel_banded<T: Grid>(ev: &EventSlice, c: &VoxelCfg, out: &mut Tensor, threads: usize) -> Result<ReprReport, ReprError> {
    if threads <= 1 {
        if std::env::var_os("UE_VOXEL_OLD").is_none() {
            if let Some(r) = voxel_quarter_pair(ev, c, out)? {
                return Ok(r);
            }
        }
        if let Some(r) = voxel_tiled::<T>(ev, c, out)? {
            return Ok(r);
        }
    }
    let bins = c.bins as usize;
    let (w, h) = (ev.geometry.width as usize, ev.geometry.height as usize);
    let chans = VoxelPlan::channels(c);
    let shape: Vec<usize> = if chans == 2 { vec![2, bins, h, w] } else { vec![bins, h, w] };
    let grid = chans * bins * w * h * std::mem::size_of::<T>();
    let sp = split_for(ev, threads, cache_bands(ev.t.len(), h, grid), true);
    let span = if sp.lo > sp.hi { (0, 0) } else { (sp.lo, sp.hi) };
    let plan = VoxelPlan::new(ev, c, Some(span))?;
    let total = shape_into(out, &shape)?;
    let planes = chans * bins;
    let plane = w * h;
    let dst = Dst(out.data.as_mut_ptr());
    let spr = &sp;
    let bands = &sp.bands;
    let plan = &plan;
    let res = run_on(bands.len(), sp.threads, move |b| {
        let dst = dst;
        let (y0, y1) = bands[b];
        let cellsb = (y1 - y0) * w;
        let mut g = T::spare().filled(planes * cellsb, T::ZERO);
        let (mut used, mut outside) = (0u64, 0u64);
        let whole = bands.len() == 1;
        if spr.packed && matches!(plan.cfg.window, TimeWindow::All) {
            let recs = &spr.recs[spr.starts[b]..spr.starts[b + 1]];
            let (base, gp) = (y0 * w, g.as_mut_ptr());
            for r in recs {
                let k = plan.contrib(r.x as usize, r.y as usize, r.t, r.p);
                let local = k.pixel - base;
                for j in 0..k.n {
                    unsafe { (*gp.add(k.plane[j] as usize * cellsb + local)).add(k.val[j]) };
                }
            }
            used = recs.len() as u64;
        } else {
        spr.each(b, ev, |x, y, t, p| {
            if !whole && (y < y0 || y >= y1) {
                return;
            }
            if x >= w || y >= h {
                return;
            }
            if !in_window(&plan.cfg.window, t) {
                outside += 1;
                return;
            }
            let k = plan.contrib(x, y, t, p);
            let local = k.pixel - y0 * w;
            for j in 0..k.n {
                g[k.plane[j] as usize * cellsb + local].add(k.val[j]);
            }
            used += 1;
        });
        }
        for p in 0..planes {
            let src = &g[p * cellsb..(p + 1) * cellsb];
            unsafe {
                let d = dst.0.add(p * plane + y0 * w);
                for (o, &v) in src.iter().enumerate() {
                    d.add(o).write(v.out());
                }
            }
        }
        T::spare().give(g);
        (used, outside)
    });
    unsafe { out.data.set_len(total) };
    let mut r = ReprReport { out_of_geometry: sp.oog, ..Default::default() };
    for (u, o) in res {
        r.used += u;
        r.outside_window += o;
    }
    sp.give();
    normalize(&mut out.data, c.normalize);
    Ok(r)
}

pub(crate) fn surface_banded(ev: &EventSlice, c: &TimeSurfaceCfg, ch: usize, out: &mut Tensor, threads: usize) -> Result<ReprReport, ReprError> {
    let (w, h) = (ev.geometry.width as usize, ev.geometry.height as usize);
    let plane = w * h;
    let sp = split_for(ev, threads, cache_bands(ev.t.len(), h, ch * plane * 9), true);
    let spr = &sp;
    let bands = &sp.bands;
    let whole = bands.len() == 1;
    let first = run_on(bands.len(), sp.threads, |b| {
        let (y0, y1) = bands[b];
        let cellsb = (y1 - y0) * w;
        let mut last = I64.filled(ch * cellsb, i64::MIN);
        let mut at_min = FLAG.filled(ch * cellsb, false);
        let (mut used, mut outside, mut t_max) = (0u64, 0u64, i64::MIN);
        spr.each(b, ev, |x, y, t, p| {
            if !whole && (y < y0 || y >= y1) {
                return;
            }
            if x >= w || y >= h {
                return;
            }
            if !in_window(&c.window, t) {
                outside += 1;
                return;
            }
            if let TimeRef::At(tr) = c.t_ref {
                if t > tr {
                    outside += 1;
                    return;
                }
            }
            let k = if ch == 2 { (p as usize & 1) * cellsb } else { 0 } + (y - y0) * w + x;
            if t > last[k] {
                last[k] = t;
            } else if t == i64::MIN {
                at_min[k] = true;
            }
            if t > t_max {
                t_max = t;
            }
            used += 1;
        });
        (last, at_min, used, outside, t_max)
    });
    let mut r = ReprReport { out_of_geometry: sp.oog, ..Default::default() };
    let mut t_max = i64::MIN;
    for f in &first {
        r.used += f.2;
        r.outside_window += f.3;
        t_max = t_max.max(f.4);
    }
    let t_ref = match c.t_ref {
        TimeRef::LastEvent => t_max,
        TimeRef::At(tr) => tr,
    };
    let total = shape_into(out, &[ch, h, w])?;
    let dst = Dst(out.data.as_mut_ptr());
    let inv_tau = 1.0 / c.tau_us;
    let (decay, firsts) = (c.decay, &first);
    run_on(bands.len(), sp.threads, move |b| {
        let dst = dst;
        let (y0, y1) = bands[b];
        let cellsb = (y1 - y0) * w;
        let (last, at_min) = (&firsts[b].0, &firsts[b].1);
        for q in 0..ch {
            unsafe {
                let d = dst.0.add(q * plane + y0 * w);
                for o in 0..cellsb {
                    let (tl, m) = (last[q * cellsb + o], at_min[q * cellsb + o]);
                    let v = if tl != i64::MIN || m {
                        let dt = diff_f64(t_ref, tl);
                        match decay {
                            Decay::Exponential => (-dt * inv_tau).exp() as f32,
                            Decay::Linear => (1.0 - dt * inv_tau).max(0.0) as f32,
                        }
                    } else {
                        0.0
                    };
                    d.add(o).write(v);
                }
            }
        }
    });
    unsafe { out.data.set_len(total) };
    for (last, at_min, ..) in first {
        I64.give(last);
        FLAG.give(at_min);
    }
    sp.give();
    Ok(r)
}

const TILE_CELLS: usize = 56 << 10;

#[derive(Clone, Copy)]
#[repr(C)]
struct TRec {
    local: u16,
    plane: u8,
    taps: u8,
    v: [f32; 2],
}

static TREC: Spare<TRec> = Spare::new();

struct Bil<'a> {
    xs: &'a [u16],
    ys: &'a [u16],
    ts: &'a [i64],
    ps: &'a [u8],
    w: usize,
    h: usize,
    window: crate::TimeWindow,
    t0: i64,
    scale: f64,
    bins: usize,
    of_row: &'a [u16],
    off: &'a [u32],
    cp: *mut usize,
    rp: *mut TRec,
}

impl Bil<'_> {
    #[inline(always)]
    fn run(&self, sel: impl Fn(u8) -> (usize, f32)) -> u64 {
        let mut outside = 0u64;
        let n = self.ts.len();
        let (xs, ys, ps) = (&self.xs[..n], &self.ys[..n], &self.ps[..n]);
        for i in 0..n {
            let (x, y) = (xs[i] as usize, ys[i] as usize);
            if x >= self.w || y >= self.h {
                continue;
            }
            let t = self.ts[i];
            if !crate::in_window(&self.window, t) {
                outside += 1;
                continue;
            }
            let (chan, val) = sel(ps[i]);
            let tn = crate::diff_f64(t, self.t0) * self.scale;
            let lbi = (tn as i64).max(0);
            let lb = lbi as usize;
            let wr = (tn - lbi as f64) as f32;
            let one = lb < self.bins;
            let two = one && wr > 0.0 && lb + 1 < self.bins;
            let v1 = if two { val * wr } else { 0.0 };
            let rec = TRec { local: (unsafe { *self.off.get_unchecked(y) } as usize + x) as u16, plane: (chan * self.bins + lb) as u8, taps: one as u8 + two as u8, v: [val * (1.0 - wr), v1] };
            let tile = unsafe { *self.of_row.get_unchecked(y) } as usize;
            unsafe {
                let at = *self.cp.add(tile);
                self.rp.add(at).write(rec);
                *self.cp.add(tile) = at + 1;
            }
        }
        outside
    }
}

const CHUNK: usize = 512;

const BLOCK: usize = 2048;

static RECS: Spare<u64> = Spare::new();

struct Lanes {
    cur: Vec<usize>,
    end: Vec<usize>,
    chain: Vec<Vec<u32>>,
    next: usize,
}

struct Seen {
    lo: i64,
    hi: i64,
    dlo: i64,
    dhi: i64,
    oog: u64,
    outside: u64,
}

struct Pass<'a> {
    w: u32,
    h: u32,
    rows: u32,
    magic: u64,
    tiles: u32,
    base: i64,
    all: bool,
    wt0: i64,
    wt1: i64,
    xs: &'a [u16],
    ys: &'a [u16],
    ts: &'a [i64],
    ps: &'a [u8],
}

impl Pass<'_> {
    #[inline(always)]
    fn stage(&self, s: usize, tl: &mut [u32; CHUNK], rec: &mut [u64; CHUNK], seen: &mut Seen) -> Option<usize> {
        let e = (s + CHUNK).min(self.ts.len());
        let m = e - s;
        let (xs, ys, ts, ps) = (&self.xs[s..e], &self.ys[s..e], &self.ts[s..e], &self.ps[s..e]);
        let (tl, rec) = (&mut tl[..m], &mut rec[..m]);
        let (mut lo, mut hi, mut dlo, mut dhi) = (seen.lo, seen.hi, seen.dlo, seen.dhi);
        let (mut oog, mut outside, mut bad) = (0u64, 0u64, 0u64);
        for i in 0..m {
            let (x, y, t) = (xs[i] as u32, ys[i] as u32, ts[i]);
            let ing = (x < self.w) & (y < self.h);
            let win = self.all | ((t >= self.wt0) & (t < self.wt1));
            let valid = ing & win;
            lo = if ing { lo.min(t) } else { lo };
            hi = if ing { hi.max(t) } else { hi };
            oog += (!ing) as u64;
            outside += (ing & !win) as u64;
            let d = t.wrapping_sub(self.base);
            bad |= (valid & (d as i32 as i64 != d)) as u64;
            dlo = if valid { dlo.min(d) } else { dlo };
            dhi = if valid { dhi.max(d) } else { dhi };
            let yy = if ing { y } else { 0 };
            let tile = ((yy as u64 * self.magic) >> 32) as u32;
            let local = x.wrapping_add(yy.wrapping_sub(tile.wrapping_mul(self.rows)).wrapping_mul(self.w)) & 0xFFFF;
            tl[i] = if valid { tile } else { self.tiles };
            rec[i] = (d as u32 as u64) | ((local as u64) << 32) | ((ps[i] as u64) << 48);
        }
        if bad != 0 {
            return None;
        }
        seen.lo = lo;
        seen.hi = hi;
        seen.dlo = dlo;
        seen.dhi = dhi;
        seen.oog += oog;
        seen.outside += outside;
        Some(m)
    }

    #[inline(always)]
    fn run(&self, ln: &mut Lanes, rp: *mut u64) -> Option<Seen> {
        let mut seen = Seen { lo: i64::MAX, hi: i64::MIN, dlo: i64::MAX, dhi: i64::MIN, oog: 0, outside: 0 };
        let mut tl = [0u32; CHUNK];
        let mut rec = [0u64; CHUNK];
        let mut s = 0;
        while s < self.ts.len() {
            let m = self.stage(s, &mut tl, &mut rec, &mut seen)?;
            unsafe {
                let mut tile = tl[0] as usize;
                let mut at = *ln.cur.get_unchecked(tile);
                let mut stop = *ln.end.get_unchecked(tile);
                for i in 0..m {
                    let t = *tl.get_unchecked(i) as usize;
                    if t != tile {
                        *ln.cur.get_unchecked_mut(tile) = at;
                        tile = t;
                        at = *ln.cur.get_unchecked(tile);
                        stop = *ln.end.get_unchecked(tile);
                    }
                    if at == stop {
                        at = ln.next * BLOCK;
                        stop = at + BLOCK;
                        ln.chain.get_unchecked_mut(tile).push(ln.next as u32);
                        ln.next += 1;
                        *ln.end.get_unchecked_mut(tile) = stop;
                    }
                    rp.add(at).write(*rec.get_unchecked(i));
                    at += 1;
                }
                *ln.cur.get_unchecked_mut(tile) = at;
            }
            s += m;
        }
        Some(seen)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
unsafe fn pass_512(p: &Pass, ln: &mut Lanes, rp: *mut u64) -> Option<Seen> {
    p.run(ln, rp)
}

fn wide() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx512bw") && std::is_x86_feature_detected!("avx512dq") && std::is_x86_feature_detected!("avx512vl") && std::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

struct Weigh {
    c0: i32,
    scale: f64,
    bins: u32,
    cells: u32,
    dummy: u32,
}

struct Taps {
    i0: [u32; CHUNK],
    i1: [u32; CHUNK],
    v0: [f32; CHUNK],
    v1: [f32; CHUNK],
}

impl Weigh {
    #[inline(always)]
    fn block<const POL: u8>(&self, rs: &[u64], tp: &mut Taps) {
        let m = rs.len();
        let (i0, i1, v0, v1) = (&mut tp.i0[..m], &mut tp.i1[..m], &mut tp.v0[..m], &mut tp.v1[..m]);
        for k in 0..m {
            let r = rs[k];
            let dd = (r as u32 as i32).wrapping_sub(self.c0);
            let tn = dd as f64 * self.scale;
            let lbi = (tn as i32).max(0);
            let wr = (tn - lbi as f64) as f32;
            let p = (r >> 48) as u8;
            let (chan, val) = match POL {
                0 => ((p & 1) as u32, 1.0f32),
                1 => (0u32, if p != 0 { 1.0f32 } else { -1.0f32 }),
                _ => (0u32, 1.0f32),
            };
            let lb = lbi as u32;
            let one = lb < self.bins;
            let two = (wr > 0.0) & (lb.wrapping_add(1) < self.bins);
            let at = chan.wrapping_mul(self.bins).wrapping_add(lb).wrapping_mul(self.cells).wrapping_add((r >> 32) as u16 as u32);
            i0[k] = if one { at } else { self.dummy };
            i1[k] = if one { at.wrapping_add(self.cells) } else { self.dummy };
            v0[k] = val * (1.0 - wr);
            v1[k] = if two { val * wr } else { 0.0 };
        }
    }

    #[inline(always)]
    fn feed<T: Grid, const POL: u8>(&self, rs: &[u64], tp: &mut Taps, g: &mut [T]) {
        for c in rs.chunks(CHUNK) {
            self.block::<POL>(c, tp);
            for k in 0..c.len() {
                unsafe {
                    g.get_unchecked_mut(*tp.i0.get_unchecked(k) as usize).add(*tp.v0.get_unchecked(k));
                    g.get_unchecked_mut(*tp.i1.get_unchecked(k) as usize).add(*tp.v1.get_unchecked(k));
                }
            }
        }
    }

    #[inline(always)]
    fn tile<T: Grid>(&self, pol: crate::Polarity, parts: &[&[u64]], tp: &mut Taps, g: &mut [T]) {
        for rs in parts {
            match pol {
                crate::Polarity::Split => self.feed::<T, 0>(rs, tp, g),
                crate::Polarity::Signed => self.feed::<T, 1>(rs, tp, g),
                crate::Polarity::Merged => self.feed::<T, 2>(rs, tp, g),
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
unsafe fn tile_512<T: Grid>(wg: &Weigh, pol: crate::Polarity, parts: &[&[u64]], tp: &mut Taps, g: &mut [T]) {
    wg.tile(pol, parts, tp, g)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512vl")]
unsafe fn drain_512(src: &mut [f64], dst: *mut f32) {
    use core::arch::x86_64::*;
    let n = src.len();
    let p = src.as_mut_ptr();
    let mut i = 0;
    while i < n && (dst.add(i) as usize) & 63 != 0 {
        *dst.add(i) = *p.add(i) as f32;
        *p.add(i) = 0.0;
        i += 1;
    }
    let z = _mm512_setzero_pd();
    while i + 16 <= n {
        let a = _mm512_cvtpd_ps(_mm512_loadu_pd(p.add(i)));
        let b = _mm512_cvtpd_ps(_mm512_loadu_pd(p.add(i + 8)));
        _mm512_stream_ps(dst.add(i), _mm512_insertf32x8::<1>(_mm512_castps256_ps512(a), b));
        _mm512_storeu_pd(p.add(i), z);
        _mm512_storeu_pd(p.add(i + 8), z);
        i += 16;
    }
    while i < n {
        *dst.add(i) = *p.add(i) as f32;
        *p.add(i) = 0.0;
        i += 1;
    }
}

fn drain<T: Grid>(src: &mut [T], dst: *mut f32, wide: bool) {
    #[cfg(target_arch = "x86_64")]
    if wide && T::WIDE {
        unsafe { drain_512(std::slice::from_raw_parts_mut(src.as_mut_ptr() as *mut f64, src.len()), dst) };
        return;
    }
    let _ = wide;
    let d = unsafe { std::slice::from_raw_parts_mut(dst, src.len()) };
    for (o, v) in d.iter_mut().zip(src.iter_mut()) {
        *o = v.out();
        *v = T::ZERO;
    }
}

pub(crate) fn voxel_swc<T: Grid>(ev: &EventSlice, c: &VoxelCfg, out: &mut Tensor) -> Result<Option<ReprReport>, ReprError> {
    let bins = c.bins as usize;
    let (w, h) = (ev.geometry.width as usize, ev.geometry.height as usize);
    let chans = VoxelPlan::channels(c);
    let planes = chans * bins;
    let n = ev.t.len();
    if c.interp != crate::Interp::Bilinear || n == 0 || w == 0 || h == 0 || planes > 255 || w * planes > TILE_CELLS || n > u32::MAX as usize {
        return Ok(None);
    }
    let rows = (TILE_CELLS / (w * planes)).min(h);
    if rows * w > 1 << 16 {
        return Ok(None);
    }
    let tiles = h.div_ceil(rows);
    let lanes = tiles + 1;
    let blocks = n.div_ceil(BLOCK) + lanes + 1;
    let mut lines = RECS.filled_uninit(blocks * BLOCK);
    let lp = lines.as_mut_ptr();
    let mut ln = Lanes { cur: vec![0; lanes], end: vec![0; lanes], chain: vec![Vec::new(); lanes], next: 0 };
    let base = ev.t[0];
    let (all, wt0, wt1) = match c.window {
        crate::TimeWindow::All => (true, 0, 0),
        crate::TimeWindow::Range { t0, t1 } => (false, t0, t1),
    };
    let pass = Pass { w: w as u32, h: h as u32, rows: rows as u32, magic: (1u64 << 32).div_ceil(rows as u64), tiles: tiles as u32, base, all, wt0, wt1, xs: ev.x, ys: ev.y, ts: ev.t, ps: ev.p };
    let wide = wide();
    #[cfg(target_arch = "x86_64")]
    let seen = if wide { unsafe { pass_512(&pass, &mut ln, lp) } } else { pass.run(&mut ln, lp) };
    #[cfg(not(target_arch = "x86_64"))]
    let seen = pass.run(&mut ln, lp);
    let Some(seen) = seen else {
        RECS.give(lines);
        return Ok(None);
    };
    let span = if seen.lo > seen.hi { (0, 0) } else { (seen.lo, seen.hi) };
    let plan = VoxelPlan::new(ev, c, Some(span))?;
    let c0 = plan.t0.checked_sub(base).filter(|&c0| seen.dlo > seen.dhi || (seen.dlo.checked_sub(c0).is_some_and(|v| v >= i32::MIN as i64) && seen.dhi.checked_sub(c0).is_some_and(|v| v <= i32::MAX as i64)) && c0 >= i32::MIN as i64 && c0 <= i32::MAX as i64);
    let Some(c0) = c0 else {
        RECS.give(lines);
        return Ok(None);
    };
    let shape: Vec<usize> = if chans == 2 { vec![2, bins, h, w] } else { vec![bins, h, w] };
    let total = shape_into(out, &shape)?;
    let plane = w * h;
    let mut g = T::spare().filled(rows * w * (planes + 1) + 1, T::ZERO);
    let dst = out.data.as_mut_ptr();
    let mut used = 0u64;
    let mut tp = Box::new(Taps { i0: [0; CHUNK], i1: [0; CHUNK], v0: [0.0; CHUNK], v1: [0.0; CHUNK] });
    for tile in 0..tiles {
        let y0 = tile * rows;
        let cells = ((y0 + rows).min(h) - y0) * w;
        let gs = &mut g[..cells * (planes + 1) + 1];
        let wg = Weigh { c0: c0 as i32, scale: plan.scale, bins: bins as u32, cells: cells as u32, dummy: (cells * (planes + 1)) as u32 };
        let chain = &ln.chain[tile];
        let mut parts: Vec<&[u64]> = Vec::with_capacity(chain.len());
        for (j, &b) in chain.iter().enumerate() {
            let start = b as usize * BLOCK;
            let stop = if j + 1 == chain.len() { ln.cur[tile] } else { start + BLOCK };
            parts.push(unsafe { std::slice::from_raw_parts(lp.add(start) as *const u64, stop - start) });
        }
        used += parts.iter().map(|r| r.len() as u64).sum::<u64>();
        #[cfg(target_arch = "x86_64")]
        if wide {
            unsafe { tile_512(&wg, plan.cfg.polarity, &parts, &mut tp, gs) }
        } else {
            wg.tile(plan.cfg.polarity, &parts, &mut tp, gs)
        }
        #[cfg(not(target_arch = "x86_64"))]
        wg.tile(plan.cfg.polarity, &parts, &mut tp, gs);
        for p in 0..planes {
            drain(&mut gs[p * cells..(p + 1) * cells], unsafe { dst.add(p * plane + y0 * w) }, wide);
        }
        gs[planes * cells..].fill(T::ZERO);
    }
    #[cfg(target_arch = "x86_64")]
    if wide {
        unsafe { core::arch::x86_64::_mm_sfence() };
    }
    unsafe { out.data.set_len(total) };
    T::spare().give(g);
    RECS.give(lines);
    normalize(&mut out.data, c.normalize);
    Ok(Some(ReprReport { out_of_geometry: seen.oog, used, outside_window: seen.outside, ..Default::default() }))
}

pub(crate) fn voxel_tiled<T: Grid>(ev: &EventSlice, c: &VoxelCfg, out: &mut Tensor) -> Result<Option<ReprReport>, ReprError> {
    if std::env::var_os("UE_VOXEL_OLD").is_none() {
        if let Some(r) = voxel_swc::<T>(ev, c, out)? {
            return Ok(Some(r));
        }
    }
    let bins = c.bins as usize;
    let (w, h) = (ev.geometry.width as usize, ev.geometry.height as usize);
    let chans = VoxelPlan::channels(c);
    let planes = chans * bins;
    if w == 0 || h == 0 || planes > 255 || w * planes > TILE_CELLS || ev.t.len() > u32::MAX as usize {
        return Ok(None);
    }
    let rows = (TILE_CELLS / (w * planes)).min(h);
    let tiles = h.div_ceil(rows);
    let n = ev.t.len();
    let of_row: Vec<u16> = (0..h).map(|y| (y / rows) as u16).collect();
    let mut start = vec![0usize; tiles + 1];
    let (mut lo, mut hi, mut oog) = (i64::MAX, i64::MIN, 0u64);
    for i in 0..n {
        let (x, y) = (ev.x[i] as usize, ev.y[i] as usize);
        if x < w && y < h {
            let t = ev.t[i];
            lo = lo.min(t);
            hi = hi.max(t);
            start[of_row[y] as usize + 1] += 1;
        } else {
            oog += 1;
        }
    }
    for k in 0..tiles {
        start[k + 1] += start[k];
    }
    let span = if lo > hi { (0, 0) } else { (lo, hi) };
    let plan = VoxelPlan::new(ev, c, Some(span))?;
    let shape: Vec<usize> = if chans == 2 { vec![2, bins, h, w] } else { vec![bins, h, w] };
    let total = shape_into(out, &shape)?;
    let plane = w * h;
    let mut recs = TREC.filled_uninit(start[tiles]);
    let rp = recs.as_mut_ptr();
    let mut cur: Vec<usize> = start[..tiles].to_vec();
    let mut outside = 0u64;
    let (xs, ys, ts, ps) = (ev.x, ev.y, ev.t, ev.p);
    let off: Vec<u32> = (0..h).map(|y| ((y % rows) * w) as u32).collect();
    let cp = cur.as_mut_ptr();
    let bil = Bil { xs, ys, ts, ps, w, h, window: plan.cfg.window, t0: plan.t0, scale: plan.scale, bins, of_row: &of_row, off: &off, cp, rp };
    let fast = plan.cfg.interp == crate::Interp::Bilinear;
    if fast {
        outside = match plan.cfg.polarity {
            crate::Polarity::Split => bil.run(|p| ((p & 1) as usize, 1.0)),
            crate::Polarity::Signed => bil.run(|p| (0, if p != 0 { 1.0 } else { -1.0 })),
            crate::Polarity::Merged => bil.run(|_| (0, 1.0)),
        };
    }
    for i in 0..if fast { 0 } else { n } {
        let (x, y) = (xs[i] as usize, ys[i] as usize);
        if x >= w || y >= h {
            continue;
        }
        let t = ts[i];
        if !in_window(&plan.cfg.window, t) {
            outside += 1;
            continue;
        }
        let k = plan.contrib(x, y, t, ps[i]);
        let tile = of_row[y] as usize;
        let local = (off[y] as usize + x) as u16;
        unsafe {
            let at = *cp.add(tile);
            rp.add(at).write(TRec { local, plane: k.plane[0] as u8, taps: k.n as u8, v: k.val });
            *cp.add(tile) = at + 1;
        }
    }
    let mut g = T::spare().filled(rows * w * planes + 1, T::ZERO);
    let dst = out.data.as_mut_ptr();
    let mut used = 0u64;
    for tile in 0..tiles {
        let y0 = tile * rows;
        let cells = ((y0 + rows).min(h) - y0) * w;
        let gs = &mut g[..cells * planes + 1];
        if tile > 0 {
            gs.fill(T::ZERO);
        }
        let rs = unsafe { std::slice::from_raw_parts(rp.add(start[tile]), cur[tile] - start[tile]) };
        used += rs.len() as u64;
        for r in rs {
            if r.taps == 0 {
                continue;
            }
            let base = r.local as usize * planes + r.plane as usize;
            gs[base].add(r.v[0]);
            gs[base + 1].add(r.v[1]);
        }
        for p in 0..planes {
            unsafe {
                let d = dst.add(p * plane + y0 * w);
                for l in 0..cells {
                    d.add(l).write(gs[l * planes + p].out());
                }
            }
        }
    }
    unsafe { out.data.set_len(total) };
    T::spare().give(g);
    unsafe { recs.set_len(0) };
    TREC.give(recs);
    normalize(&mut out.data, c.normalize);
    Ok(Some(ReprReport { out_of_geometry: oog, used, outside_window: outside, ..Default::default() }))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn scan_mono_bounds_avx2(xs: &[u16], ys: &[u16], ts: &[i64], w: u16, h: u16) -> bool {
    use core::arch::x86_64::*;
    let n = ts.len();
    let (xp, yp, tp) = (xs.as_ptr(), ys.as_ptr(), ts.as_ptr());
    let mut mx = _mm256_setzero_si256();
    let mut my = _mm256_setzero_si256();
    let mut i = 0usize;
    while i + 16 <= n {
        mx = _mm256_max_epu16(mx, _mm256_loadu_si256(xp.add(i) as *const __m256i));
        my = _mm256_max_epu16(my, _mm256_loadu_si256(yp.add(i) as *const __m256i));
        i += 16;
    }
    let mut bx = [0u16; 16];
    let mut by = [0u16; 16];
    _mm256_storeu_si256(bx.as_mut_ptr() as *mut __m256i, mx);
    _mm256_storeu_si256(by.as_mut_ptr() as *mut __m256i, my);
    let mut max_x = bx.iter().copied().max().unwrap_or(0);
    let mut max_y = by.iter().copied().max().unwrap_or(0);
    while i < n {
        max_x = max_x.max(*xp.add(i));
        max_y = max_y.max(*yp.add(i));
        i += 1;
    }
    if max_x >= w || max_y >= h {
        return false;
    }
    let mut bad = _mm256_setzero_si256();
    let mut j = 1usize;
    while j + 4 <= n {
        let prev = _mm256_loadu_si256(tp.add(j - 1) as *const __m256i);
        let cur = _mm256_loadu_si256(tp.add(j) as *const __m256i);
        bad = _mm256_or_si256(bad, _mm256_cmpgt_epi64(prev, cur));
        j += 4;
    }
    if _mm256_testz_si256(bad, bad) == 0 {
        return false;
    }
    while j < n {
        if *tp.add(j) < *tp.add(j - 1) {
            return false;
        }
        j += 1;
    }
    true
}

fn scan_mono_bounds(xs: &[u16], ys: &[u16], ts: &[i64], w: u16, h: u16) -> bool {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        return unsafe { scan_mono_bounds_avx2(xs, ys, ts, w, h) };
    }
    let n = ts.len();
    for i in 0..n {
        if xs[i] >= w || ys[i] >= h {
            return false;
        }
    }
    for i in 1..n {
        if ts[i] < ts[i - 1] {
            return false;
        }
    }
    true
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn scatter_interval<const SIGNED: bool>(xs: *const u16, ys: *const u16, ps: *const u8, ts: *const i64, start: usize, end: usize, w: usize, t0: i64, scale: f64, bf: f64, pair: *mut f64) {
    for i in start..end {
        let tn = ((*ts.add(i)).wrapping_sub(t0) as i32 as f64) * scale;
        let wr = (tn - bf) as f32;
        let wl = 1.0f32 - wr;
        let q = pair.add(((*ys.add(i) as usize) * w + (*xs.add(i) as usize)) << 1);
        if SIGNED && *ps.add(i) == 0 {
            *q += (-wl) as f64;
            *q.add(1) += (-wr) as f64;
        } else {
            *q += wl as f64;
            *q.add(1) += wr as f64;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn scatter_interval_avx2<const SIGNED: bool>(xs: *const u16, ys: *const u16, ps: *const u8, ts: *const i64, start: usize, end: usize, w: usize, t0: i64, scale: f64, bf: f64, pair: *mut f64) {
    use core::arch::x86_64::*;
    let vscale = _mm256_set1_pd(scale);
    let vb = _mm256_set1_pd(bf);
    let vone = _mm_set1_ps(1.0f32);
    let vzero = _mm_setzero_si128();
    let vsignbit = _mm_set1_epi32(i32::MIN);
    let mut i = start;
    while i + 4 <= end {
        let d0 = (*ts.add(i)).wrapping_sub(t0) as i32;
        let d1 = (*ts.add(i + 1)).wrapping_sub(t0) as i32;
        let d2 = (*ts.add(i + 2)).wrapping_sub(t0) as i32;
        let d3 = (*ts.add(i + 3)).wrapping_sub(t0) as i32;
        let vd = _mm256_cvtepi32_pd(_mm_setr_epi32(d0, d1, d2, d3));
        let vwr = _mm256_cvtpd_ps(_mm256_sub_pd(_mm256_mul_pd(vd, vscale), vb));
        let vwl = _mm_sub_ps(vone, vwr);
        let (vwl, vwr) = if SIGNED {
            let p4 = core::ptr::read_unaligned(ps.add(i) as *const u32);
            let vp = _mm_cvtepu8_epi32(_mm_cvtsi32_si128(p4 as i32));
            let sm = _mm_castsi128_ps(_mm_and_si128(_mm_cmpeq_epi32(vp, vzero), vsignbit));
            (_mm_xor_ps(vwl, sm), _mm_xor_ps(vwr, sm))
        } else {
            (vwl, vwr)
        };
        let lo = _mm256_cvtps_pd(_mm_unpacklo_ps(vwl, vwr));
        let hi = _mm256_cvtps_pd(_mm_unpackhi_ps(vwl, vwr));
        let q0 = pair.add(((*ys.add(i) as usize) * w + (*xs.add(i) as usize)) << 1);
        _mm_storeu_pd(q0, _mm_add_pd(_mm_loadu_pd(q0), _mm256_castpd256_pd128(lo)));
        let q1 = pair.add(((*ys.add(i + 1) as usize) * w + (*xs.add(i + 1) as usize)) << 1);
        _mm_storeu_pd(q1, _mm_add_pd(_mm_loadu_pd(q1), _mm256_extractf128_pd::<1>(lo)));
        let q2 = pair.add(((*ys.add(i + 2) as usize) * w + (*xs.add(i + 2) as usize)) << 1);
        _mm_storeu_pd(q2, _mm_add_pd(_mm_loadu_pd(q2), _mm256_castpd256_pd128(hi)));
        let q3 = pair.add(((*ys.add(i + 3) as usize) * w + (*xs.add(i + 3) as usize)) << 1);
        _mm_storeu_pd(q3, _mm_add_pd(_mm_loadu_pd(q3), _mm256_extractf128_pd::<1>(hi)));
        i += 4;
    }
    scatter_interval::<SIGNED>(xs, ys, ps, ts, i, end, w, t0, scale, bf, pair);
}

static PAIR_ZERO: Mutex<(u32, Vec<Vec<f64>>)> = Mutex::new((0, Vec::new()));

fn take_zero_pair(n: usize) -> Vec<f64> {
    let me = std::process::id();
    let mut v = {
        let mut g = PAIR_ZERO.lock().unwrap_or_else(|e| e.into_inner());
        if g.0 != me {
            *g = (me, Vec::new());
        }
        match g.1.iter().position(|b| b.len() >= n) {
            Some(i) => g.1.swap_remove(i),
            None => g.1.pop().unwrap_or_default(),
        }
    };
    if v.len() < n {
        v.resize(n, 0.0f64);
    }
    v
}

fn give_zero_pair(v: Vec<f64>) {
    if v.capacity() == 0 || v.capacity() * 8 > (32 << 20) {
        return;
    }
    let me = std::process::id();
    let mut g = PAIR_ZERO.lock().unwrap_or_else(|e| e.into_inner());
    if g.0 != me {
        *g = (me, Vec::new());
    }
    if g.1.len() < 4 {
        g.1.push(v);
    }
}

#[inline(always)]
unsafe fn flush_shift(pair: *mut f64, dst: *mut f32, plane: usize) {
    for i in 0..plane {
        *dst.add(i) = *pair.add(i << 1) as f32;
        *pair.add(i << 1) = *pair.add((i << 1) + 1);
        *pair.add((i << 1) + 1) = 0.0;
    }
}

#[inline(always)]
unsafe fn flush_final(pair: *mut f64, dst0: *mut f32, dst1: *mut f32, plane: usize) {
    for i in 0..plane {
        *dst0.add(i) = *pair.add(i << 1) as f32;
        *dst1.add(i) = *pair.add((i << 1) + 1) as f32;
        *pair.add(i << 1) = 0.0;
        *pair.add((i << 1) + 1) = 0.0;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn flush_shift_avx2(pair: *mut f64, dst: *mut f32, plane: usize) {
    use core::arch::x86_64::*;
    let zero = _mm256_setzero_pd();
    let mut i = 0usize;
    while i + 4 <= plane {
        let a = _mm256_loadu_pd(pair.add(i << 1));
        let b = _mm256_loadu_pd(pair.add((i << 1) + 4));
        _mm_storeu_ps(dst.add(i), _mm256_cvtpd_ps(_mm256_permute4x64_pd::<0xD8>(_mm256_unpacklo_pd(a, b))));
        let odd = _mm256_unpackhi_pd(a, b);
        _mm256_storeu_pd(pair.add(i << 1), _mm256_unpacklo_pd(odd, zero));
        _mm256_storeu_pd(pair.add((i << 1) + 4), _mm256_unpackhi_pd(odd, zero));
        i += 4;
    }
    flush_shift(pair.add(i << 1), dst.add(i), plane - i);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn flush_final_avx2(pair: *mut f64, dst0: *mut f32, dst1: *mut f32, plane: usize) {
    use core::arch::x86_64::*;
    let zero = _mm256_setzero_pd();
    let mut i = 0usize;
    while i + 4 <= plane {
        let a = _mm256_loadu_pd(pair.add(i << 1));
        let b = _mm256_loadu_pd(pair.add((i << 1) + 4));
        _mm_storeu_ps(dst0.add(i), _mm256_cvtpd_ps(_mm256_permute4x64_pd::<0xD8>(_mm256_unpacklo_pd(a, b))));
        _mm_storeu_ps(dst1.add(i), _mm256_cvtpd_ps(_mm256_permute4x64_pd::<0xD8>(_mm256_unpackhi_pd(a, b))));
        _mm256_storeu_pd(pair.add(i << 1), zero);
        _mm256_storeu_pd(pair.add((i << 1) + 4), zero);
        i += 4;
    }
    flush_final(pair.add(i << 1), dst0.add(i), dst1.add(i), plane - i);
}

pub(crate) fn voxel_quarter_pair(ev: &EventSlice, c: &VoxelCfg, out: &mut Tensor) -> Result<Option<ReprReport>, ReprError> {
    let bins = c.bins as usize;
    let (w, h) = (ev.geometry.width as usize, ev.geometry.height as usize);
    let n = ev.t.len();
    if c.interp != crate::Interp::Bilinear
        || c.polarity == crate::Polarity::Split
        || !matches!(c.window, crate::TimeWindow::All)
        || n < 4096
        || bins < 2
        || bins > 16
        || w == 0
        || h == 0
        || ev.x.len() < n
        || ev.y.len() < n
        || ev.p.len() < n
    {
        return Ok(None);
    }
    let Some(plane) = w.checked_mul(h) else { return Ok(None) };
    if plane.checked_mul(16).is_none_or(|b| b > (32 << 20)) {
        return Ok(None);
    }
    if !scan_mono_bounds(&ev.x[..n], &ev.y[..n], &ev.t[..n], ev.geometry.width, ev.geometry.height) {
        return Ok(None);
    }
    let (t0, t1) = (ev.t[0], ev.t[n - 1]);
    let span = t1 as i128 - t0 as i128;
    if span <= 0 || span > i32::MAX as i128 {
        return Ok(None);
    }
    let scale = (bins - 1) as f64 / span as f64;
    let mut q = [0usize; 17];
    for b in 1..bins {
        q[b] = ev.t.partition_point(|&t| ((crate::diff_f64(t, t0) * scale) as usize) < b);
    }
    let total = shape_into(out, &[bins, h, w])?;
    let mut pair = take_zero_pair(plane * 2);
    let dst = out.data.as_mut_ptr();
    let pp = pair.as_mut_ptr();
    let signed = c.polarity == crate::Polarity::Signed;
    #[cfg(target_arch = "x86_64")]
    let has_avx2 = is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let has_avx2 = false;
    let (xp, yp, pq, tp) = (ev.x.as_ptr(), ev.y.as_ptr(), ev.p.as_ptr(), ev.t.as_ptr());
    for b in 0..bins - 1 {
        let (s, e) = (q[b], q[b + 1]);
        let bf = b as f64;
        unsafe {
            #[cfg(target_arch = "x86_64")]
            if has_avx2 {
                if signed {
                    scatter_interval_avx2::<true>(xp, yp, pq, tp, s, e, w, t0, scale, bf, pp);
                } else {
                    scatter_interval_avx2::<false>(xp, yp, pq, tp, s, e, w, t0, scale, bf, pp);
                }
            }
            if !has_avx2 {
                if signed {
                    scatter_interval::<true>(xp, yp, pq, tp, s, e, w, t0, scale, bf, pp);
                } else {
                    scatter_interval::<false>(xp, yp, pq, tp, s, e, w, t0, scale, bf, pp);
                }
            }
            if b + 2 < bins {
                #[cfg(target_arch = "x86_64")]
                if has_avx2 {
                    flush_shift_avx2(pp, dst.add(b * plane), plane);
                }
                if !has_avx2 {
                    flush_shift(pp, dst.add(b * plane), plane);
                }
            }
        }
    }
    for i in q[bins - 1]..n {
        let tn = crate::diff_f64(ev.t[i], t0) * scale;
        let lb = tn as usize;
        if lb < bins {
            let wr = (tn - lb as f64) as f32;
            let val = if signed { if ev.p[i] != 0 { 1.0f32 } else { -1.0f32 } } else { 1.0f32 };
            let px = (ev.y[i] as usize * w + ev.x[i] as usize) << 1;
            pair[px + 1] += (val * (1.0 - wr)) as f64;
        }
    }
    unsafe {
        #[cfg(target_arch = "x86_64")]
        if has_avx2 {
            flush_final_avx2(pp, dst.add((bins - 2) * plane), dst.add((bins - 1) * plane), plane);
        }
        if !has_avx2 {
            flush_final(pp, dst.add((bins - 2) * plane), dst.add((bins - 1) * plane), plane);
        }
    }
    unsafe { out.data.set_len(total) };
    give_zero_pair(pair);
    normalize(&mut out.data, c.normalize);
    Ok(Some(ReprReport { used: n as u64, out_of_geometry: 0, outside_window: 0 }))
}
