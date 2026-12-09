use std::ffi::{c_int, c_void, CString};
use std::path::PathBuf;

use crate::cuda::{driver, Ptr};
use crate::{arg, up, Error, Format, Input, Plan, RvtGpu, TB};

const SRC: &str = concat!(include_str!("evt3_decode.cuh"), include_str!("rvt.cu"), include_str!("cmax.cu"));
const CHUNK: u64 = 4096;
const THREADS: u32 = 512;

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Camera {
    pub fx: f32,
    pub fy: f32,
    pub cx: f32,
    pub cy: f32,
    pub k1: f32,
    pub k2: f32,
    pub p1: f32,
    pub p2: f32,
    pub k3: f32,
}

impl Camera {
    pub fn pinhole(fx: f32, fy: f32, cx: f32, cy: f32) -> Self {
        Camera { fx, fy, cx, cy, ..Default::default() }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Model {
    Rotation,
    Translation,
}

impl Model {
    pub fn dims(self) -> usize {
        match self {
            Model::Rotation => 3,
            Model::Translation => 2,
        }
    }

    fn id(self) -> i32 {
        match self {
            Model::Rotation => 0,
            Model::Translation => 1,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Level {
    pub n: u32,
    pub step: f32,
    pub downsample: u32,
    pub max_events: u64,
    pub blur: bool,
    pub gate: f32,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct Refine {
    pub radius: u32,
    pub passes: u32,
    pub levels: Vec<Level>,
    pub local: Vec<Level>,
    pub gate: f32,
    pub sparse: f32,
}

pub fn default_levels(model: Model) -> Vec<Level> {
    let l = |n, step, downsample, max_events, blur| Level { n, step, downsample, max_events, blur, gate: 0.0 };
    match model {
        Model::Rotation => vec![l(9, 3.5, 4, 16384, false), l(5, 1.2, 4, 16384, false), l(3, 0.5, 2, 0, true), l(3, 0.25, 2, 0, true), l(3, 0.12, 2, 0, true), l(3, 0.06, 2, 0, true), l(3, 0.03, 2, 0, true)],
        Model::Translation => vec![l(41, 50.0, 4, 0, false), l(9, 12.0, 2, 0, true), l(9, 3.0, 1, 0, true), l(9, 0.8, 1, 0, true), l(5, 0.25, 1, 0, true)],
    }
}

pub fn default_refine(model: Model) -> Refine {
    let l = |n, step, downsample, max_events, blur| Level { n, step, downsample, max_events, blur, gate: 0.0 };
    match model {
        Model::Rotation => Refine { radius: 0, passes: 0, levels: vec![], local: vec![l(3, 0.4, 2, 0, true), l(3, 0.2, 2, 0, true), l(3, 0.1, 2, 0, true), l(3, 0.05, 2, 0, true), l(3, 0.03, 2, 0, true)], gate: 0.0, sparse: 0.05 },
        Model::Translation => Refine { radius: 0, passes: 0, levels: vec![], local: vec![], gate: 0.0, sparse: 0.0 },
    }
}

#[derive(Debug, Clone)]
pub struct Solution {
    pub dims: usize,
    pub params: Vec<f32>,
    pub score: Vec<f32>,
    pub events: Vec<u64>,
}

struct Fns {
    count: Ptr,
    scan: Ptr,
    lut: Ptr,
    events: Ptr,
    wstart: Ptr,
    score: Ptr,
    next: Ptr,
    cand: Ptr,
    mid: Ptr,
    shift: Ptr,
    stash: Ptr,
    gate: Ptr,
}

#[derive(Default)]
struct Dev {
    ptr: u64,
    cap: usize,
}

struct Loaded {
    windows: u64,
    events: u64,
    w: u32,
    h: u32,
    cam: Camera,
    ws: u64,
    ev: u64,
    ctr: u64,
    best: u64,
}

pub struct CmaxGpu {
    rvt: RvtGpu,
    f: Fns,
    smem: usize,
    raw: Dev,
    work: Dev,
    sc: Dev,
    tb: Dev,
    loaded: Option<Loaded>,
}

unsafe impl Send for CmaxGpu {}

unsafe fn reserve(b: &mut Dev, need: u64) -> Result<u64, Error> {
    let d = driver()?;
    if (b.cap as u64) < need {
        d.check((d.sync)(std::ptr::null_mut()), "cuStreamSynchronize")?;
        if b.ptr != 0 {
            d.check((d.free)(b.ptr), "cuMemFree")?;
            b.ptr = 0;
            b.cap = 0;
        }
        let cap = (need + need / 8).max(256) as usize;
        let mut p = 0u64;
        d.check((d.alloc)(&mut p, cap), "cuMemAlloc")?;
        b.ptr = p;
        b.cap = cap;
    }
    Ok(b.ptr)
}

unsafe fn go(f: Ptr, gx: u64, gy: u64, block: u32, smem: usize, args: &[Ptr]) -> Result<(), Error> {
    go3(f, (gx, gy, 1), block, smem, args)
}

unsafe fn go3(f: Ptr, g: (u64, u64, u64), block: u32, smem: usize, args: &[Ptr]) -> Result<(), Error> {
    if g.0 == 0 || g.1 == 0 || g.2 == 0 {
        return Ok(());
    }
    let d = driver()?;
    let mut a = args.to_vec();
    d.check((d.launch)(f, g.0 as u32, g.1 as u32, g.2 as u32, block, 1, 1, smem as u32, std::ptr::null_mut(), a.as_mut_ptr(), std::ptr::null_mut()), "cuLaunchKernel")
}

unsafe fn dtoh<T: Copy + Default>(src: u64, n: usize) -> Result<Vec<T>, Error> {
    let d = driver()?;
    let mut v = vec![T::default(); n];
    if n > 0 {
        d.check((d.dtoh)(v.as_mut_ptr() as Ptr, src, n * std::mem::size_of::<T>(), std::ptr::null_mut()), "cuMemcpyDtoHAsync")?;
    }
    d.check((d.sync)(std::ptr::null_mut()), "cuStreamSynchronize")?;
    Ok(v)
}

impl CmaxGpu {
    pub fn new(device: i32, nvrtc: &[PathBuf]) -> Result<Self, Error> {
        let rvt = RvtGpu::with_source(device, nvrtc, SRC)?;
        let d = driver()?;
        unsafe {
            let f = |name: &str| -> Result<Ptr, Error> {
                let c = CString::new(name).unwrap();
                let mut p: Ptr = std::ptr::null_mut();
                d.check((d.function)(&mut p, rvt.module, c.as_ptr()), name)?;
                Ok(p)
            };
            let f = Fns {
                count: f("cm_count")?,
                scan: f("cm_scan")?,
                lut: f("cm_lut")?,
                events: f("cm_events")?,
                wstart: f("cm_wstart")?,
                score: f("cm_score")?,
                next: f("cm_next")?,
                cand: f("cm_cand")?,
                mid: f("cm_mid")?,
                shift: f("cm_shift")?,
                stash: f("cm_stash")?,
                gate: f("cm_gate")?,
            };
            let mut optin: c_int = 0;
            d.check((d.attribute)(&mut optin, 97, rvt.dev), "shared memory opt-in")?;
            let smem = (optin as usize).saturating_sub(1024);
            d.check((d.func_attr)(f.score, 8, smem as c_int), "cuFuncSetAttribute")?;
            Ok(CmaxGpu { rvt, f, smem, raw: Dev::default(), work: Dev::default(), sc: Dev::default(), tb: Dev::default(), loaded: None })
        }
    }

    pub fn windows(&self) -> u64 {
        self.loaded.as_ref().map_or(0, |l| l.windows)
    }

    pub fn events(&self) -> u64 {
        self.loaded.as_ref().map_or(0, |l| l.events)
    }

    pub fn load_host(&mut self, words: &[u8], format: Format, sensor_height: u32, sensor_width: u32, cam: Camera, window_us: i64) -> Result<(u64, u64), Error> {
        unsafe {
            self.rvt.enter(0)?;
            let d = driver()?;
            let p = reserve(&mut self.raw, words.len() as u64)?;
            d.check((d.htod_sync)(p, words.as_ptr() as *const c_void, words.len()), "cuMemcpyHtoD")?;
            self.load(p, words.len() as u64, format, sensor_height, sensor_width, cam, window_us)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn load(&mut self, data: u64, bytes: u64, format: Format, sensor_height: u32, sensor_width: u32, cam: Camera, window_us: i64) -> Result<(u64, u64), Error> {
        self.loaded = None;
        let input = Input {
            data,
            bytes,
            format,
            sensor_height,
            sensor_width,
            height: sensor_height,
            width: sensor_width,
            downsample: 1,
            bins: 1,
            cutoff: 255,
            closed: false,
            window_us,
        };
        let (windows, events) = match self.rvt.plan(&input, 0)? {
            Plan::Windows { windows, events } => (windows, events),
            Plan::Fallback(f) => return Err(Error(format!("raw input not indexable on the GPU: {}", f.as_str()))),
        };
        let p = self.rvt.planned.as_ref().ok_or_else(|| Error("no plan".into()))?;
        let (ctx, nblk) = (p.ctx, p.nblk);
        let nseg = ctx.nseg as u64;
        let pix = sensor_width as u64 * sensor_height as u64;
        let sizes = [nseg * 8, nseg * 8, pix * 8, events.max(1) * 16, (windows + 1) * 8, windows.max(1) * 12, windows.max(1) * 4];
        let mut off = Vec::new();
        let mut at = 0u64;
        for s in sizes {
            off.push(at);
            at += up(s, 256) * 256;
        }
        let base = reserve(&mut self.work, at)?;
        let q: Vec<u64> = off.iter().map(|o| base + o).collect();
        let (cnt, offs, lut, ev, ws, ctr, best) = (q[0], q[1], q[2], q[3], q[4], q[5], q[6]);
        let d = driver()?;
        let nb = nseg as i64;
        go(self.f.count, nblk, 1, TB, 0, &[arg(&ctx), arg(&cnt)])?;
        go(self.f.scan, 1, 1, TB, 0, &[arg(&cnt), arg(&offs), arg(&nb)])?;
        let (w, h) = (sensor_width as c_int, sensor_height as c_int);
        go(self.f.lut, up(pix, 256), 1, 256, 0, &[arg(&w), arg(&h), arg(&cam.fx), arg(&cam.fy), arg(&cam.cx), arg(&cam.cy), arg(&cam.k1), arg(&cam.k2), arg(&cam.p1), arg(&cam.p2), arg(&cam.k3), arg(&lut)])?;
        go(self.f.events, nblk, 1, TB, 0, &[arg(&ctx), arg(&offs), arg(&lut), arg(&window_us), arg(&ev)])?;
        let (n, nw) = (events as i64, windows as i64);
        go(self.f.wstart, up(events, 256), 1, 256, 0, &[arg(&ev), arg(&n), arg(&nw), arg(&ws)])?;
        go(self.f.mid, up(windows, 256), 1, 256, 0, &[arg(&ev), arg(&ws), arg(&nw), arg(&best)])?;
        go(self.f.shift, up(events, 256), 1, 256, 0, &[arg(&ev), arg(&n), arg(&best)])?;
        d.check((d.sync)(std::ptr::null_mut()), "cuStreamSynchronize")?;
        self.loaded = Some(Loaded { windows, events, w: sensor_width, h: sensor_height, cam, ws, ev, ctr, best });
        Ok((windows, events))
    }

    pub fn solve(&mut self, model: Model, levels: &[Level]) -> Result<Solution, Error> {
        self.solve_full(model, levels, None, None)
    }

    pub fn solve_refined(&mut self, model: Model, levels: &[Level], refine: &Refine) -> Result<Solution, Error> {
        self.solve_full(model, levels, Some(refine), None)
    }

    pub fn solve_from(&mut self, model: Model, init: &[f32], levels: &[Level]) -> Result<Solution, Error> {
        self.solve_full(model, levels, None, Some(init))
    }

    fn check(&self, lv: &Level, w: u32) -> Result<(), Error> {
        if lv.n == 0 || lv.n % 2 == 0 || lv.downsample == 0 || !(lv.gate >= 0.0) {
            return Err(Error(format!("level {lv:?}: n must be odd, downsample positive and gate non-negative")));
        }
        let wi = up(w as u64, lv.downsample as u64);
        if (wi * 4 * 3) as usize > self.smem {
            return Err(Error(format!("three image rows of {wi} pixels at downsample {} exceed {} bytes of shared memory", lv.downsample, self.smem)));
        }
        Ok(())
    }

    unsafe fn level(&mut self, mid: i32, lv: &Level, k: u64, tab: u64, below: i64) -> Result<(), Error> {
        let l = self.loaded.as_ref().unwrap();
        let (windows, w, h, cam, ws, ev, ctr, best) = (l.windows, l.w, l.h, l.cam, l.ws, l.ev, l.ctr, l.best);
        let (wi, hi) = (up(w as u64, lv.downsample as u64), up(h as u64, lv.downsample as u64));
        let hb = if lv.blur { 2 } else { 0 };
        let rmax = (self.smem as u64 / (wi * 4)).saturating_sub(hb).max(1);
        let t = up(hi, rmax);
        let r = up(hi, t);
        let t = up(hi, r);
        let sc = reserve(&mut self.sc, CHUNK * k * t * 8)?;
        let smem = (wi * (r + hb).min(hi) * 4) as usize;
        let (wi, hi, rr, tt, pp) = (wi as c_int, hi as c_int, r as c_int, t as c_int, (wi * hi) as f32);
        let (n, s, kk, bl) = (lv.n as c_int, lv.downsample as c_int, k as c_int, lv.blur as c_int);
        let cap = lv.max_events as i64;
        let mut c0 = 0u64;
        while c0 < windows {
            let cs = CHUNK.min(windows - c0);
            let s0 = c0 as c_int;
            go3(
                self.f.score,
                (k, cs, t),
                THREADS,
                smem,
                &[arg(&ev), arg(&ws), arg(&ctr), arg(&tab), arg(&mid), arg(&n), arg(&lv.step), arg(&s), arg(&wi), arg(&hi), arg(&rr), arg(&bl), arg(&cam.fx), arg(&cam.fy), arg(&cam.cx), arg(&cam.cy), arg(&s0), arg(&cap), arg(&below), arg(&sc)],
            )?;
            go(self.f.next, cs, 1, 256, 0, &[arg(&sc), arg(&tab), arg(&kk), arg(&tt), arg(&pp), arg(&n), arg(&mid), arg(&lv.step), arg(&lv.gate), arg(&s0), arg(&ctr), arg(&best)])?;
            c0 += cs;
        }
        Ok(())
    }

    fn solve_full(&mut self, model: Model, levels: &[Level], refine: Option<&Refine>, init: Option<&[f32]>) -> Result<Solution, Error> {
        let l = self.loaded.as_ref().ok_or_else(|| Error("solve before load".into()))?;
        let (windows, w, ws, ctr, best) = (l.windows, l.w, l.ws, l.ctr, l.best);
        let dims = model.dims();
        if windows == 0 {
            return Ok(Solution { dims, params: vec![], score: vec![], events: vec![] });
        }
        for lv in levels.iter().chain(refine.map_or(&[][..], |r| &r.levels[..])).chain(refine.map_or(&[][..], |r| &r.local[..])) {
            self.check(lv, w)?;
        }
        if let Some(r) = refine {
            if r.passes > 0 && r.levels.is_empty() {
                return Err(Error("refine needs at least one level".into()));
            }
            if !(r.gate >= 0.0) || !(r.sparse >= 0.0) {
                return Err(Error("refine gate and sparse fraction must be non-negative".into()));
            }
        }
        if let Some(v) = init {
            if v.len() != windows as usize * dims {
                return Err(Error(format!("init holds {} values, expected {} windows x {dims}", v.len(), windows)));
            }
        }
        unsafe {
            self.rvt.enter(0)?;
            let d = driver()?;
            match init {
                Some(v) => {
                    let mut c = vec![0f32; windows as usize * 3];
                    for (i, x) in v.chunks(dims).enumerate() {
                        c[i * 3..i * 3 + dims].copy_from_slice(x);
                    }
                    d.check((d.htod_sync)(ctr, c.as_ptr() as *const c_void, c.len() * 4), "cuMemcpyHtoD")?;
                }
                None => d.check((d.memset)(ctr, 0, (windows * 12) as usize, std::ptr::null_mut()), "cuMemsetD8Async")?,
            }
            let mid = model.id();
            for lv in levels {
                self.level(mid, lv, (lv.n as u64).pow(dims as u32), 0, 0)?;
            }
            if let Some(r) = refine {
                let k = 2 * r.radius as u64 + 2;
                let tab = reserve(&mut self.tb, (windows * k * 12).max(windows * 16))?;
                for _ in 0..r.passes {
                    let (nw, rad) = (windows as i64, r.radius as c_int);
                    go(self.f.cand, up(windows, 256), 1, 256, 0, &[arg(&ctr), arg(&nw), arg(&rad), arg(&tab)])?;
                    let first = Level { n: 1, ..r.levels[0] };
                    self.level(mid, &first, k, tab, 0)?;
                    for lv in &r.levels {
                        self.level(mid, lv, (lv.n as u64).pow(dims as u32), 0, 0)?;
                    }
                }
                if !r.local.is_empty() {
                    let nw = windows as i64;
                    go(self.f.stash, up(windows, 256), 1, 256, 0, &[arg(&ctr), arg(&best), arg(&tab), arg(&nw)])?;
                    let below = if r.sparse > 0.0 {
                        let st: Vec<i64> = dtoh(ws, windows as usize + 1)?;
                        let mut n: Vec<i64> = st.windows(2).map(|x| x[1] - x[0]).collect();
                        n.sort_unstable();
                        ((n[n.len() / 2] as f64 * r.sparse as f64).ceil() as i64).max(1)
                    } else {
                        0
                    };
                    for lv in &r.local {
                        self.level(mid, lv, (lv.n as u64).pow(dims as u32), 0, below)?;
                    }
                    go(self.f.gate, up(windows, 256), 1, 256, 0, &[arg(&ctr), arg(&best), arg(&tab), arg(&ws), arg(&nw), arg(&r.gate), arg(&below)])?;
                }
            }
            let c: Vec<f32> = dtoh(ctr, windows as usize * 3)?;
            let score: Vec<f32> = dtoh(best, windows as usize)?;
            let st: Vec<i64> = dtoh(ws, windows as usize + 1)?;
            let params = c.chunks(3).flat_map(|x| x[..dims].to_vec()).collect();
            let events = st.windows(2).map(|x| (x[1] - x[0]) as u64).collect();
            Ok(Solution { dims, params, score, events })
        }
    }
}

impl Drop for CmaxGpu {
    fn drop(&mut self) {
        if let Ok(d) = driver() {
            unsafe {
                (d.set_current)(self.rvt.ctx);
                (d.sync)(std::ptr::null_mut());
                for b in [&self.raw, &self.work, &self.sc, &self.tb] {
                    if b.ptr != 0 {
                        (d.free)(b.ptr);
                    }
                }
            }
        }
    }
}
