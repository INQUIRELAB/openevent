mod cuda;
pub mod esim_fast;
pub use esim_fast::FastEsimGpu;

use std::ffi::{c_int, c_void, CString};
use std::fmt;
use std::path::PathBuf;

use cuda::{driver, Ptr};
use unievent_backend_video::{lin_log, Params, Stats};
use unievent_core::EventCD;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Error(pub String);

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

const SRC: &str = include_str!("sim.cu");
const BLOCK: u32 = 256;

#[repr(C)]
#[derive(Clone, Copy)]
struct DevP {
    pos_thres: f64,
    neg_thres: f64,
    cutoff_hz: f64,
    leak_rate_hz: f64,
    leak_jitter: f64,
    shot_rate: f64,
    lin_log_dn: f64,
    tau: f64,
    refractory_us: i64,
    seed: u64,
    w: i32,
    h: i32,
    n: i32,
    has_tau: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DevS {
    ta: f64,
    dt: f64,
    num: f64,
    of: f64,
    index: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct DevSt {
    on: u64,
    off: u64,
    dropped: u64,
    leak: u64,
    shot: u64,
}

fn splitmix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn draw(seed: u64, pixel: u64, step: u64, k: u64) -> f64 {
    let r = splitmix(seed ^ splitmix(pixel ^ splitmix(step.wrapping_mul(0x1000_0000_01b3) ^ k)));
    ((r >> 11) as f64 + 0.5) / (1u64 << 53) as f64
}

fn normal(seed: u64, pixel: u64, k: u64) -> f64 {
    let (u, v) = (draw(seed, pixel, u64::MAX, k), draw(seed, pixel, u64::MAX, k + 1));
    (-2.0 * u.ln()).sqrt() * (2.0 * core::f64::consts::PI * v).cos()
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Window {
    pub t_begin: i64,
    pub bin_us: i64,
    pub bins: u32,
}

struct Bufs {
    lut: u64,
    base: u64,
    lp: u64,
    dn: u64,
    last: u64,
    on: u64,
    off: u64,
    leak: u64,
    counts: u64,
    offs: u64,
    sums: u64,
    total: u64,
    slots: u64,
    stats: u64,
    run: u64,
    snap: u64,
}

pub struct GpuSimulator {
    p: Params,
    dp: DevP,
    width: u16,
    height: u16,
    device: c_int,
    ctx: Ptr,
    module: Ptr,
    k: [Ptr; 9],
    b: Bufs,
    frames: u64,
    frames_cap: usize,
    ftot: u64,
    out: u64,
    cap: usize,
    len: usize,
    seg: Vec<usize>,
    hist: u64,
    window: Option<Window>,
    t: Option<i64>,
    step: u64,
    pushed: u64,
}

unsafe impl Send for GpuSimulator {}

macro_rules! args {
    ($($a:expr),* $(,)?) => { [$(&$a as *const _ as *mut c_void),*] };
}

const STATE: usize = 4;

impl GpuSimulator {
    pub fn new(device: i32, width: u16, height: u16, p: Params, nvrtc: &[PathBuf]) -> Result<Self, Error> {
        p.check().map_err(Error)?;
        if width == 0 || height == 0 || width > 2048 || height > 2048 {
            return Err(Error(format!("geometry {width}x{height}: each side is 1 to 2048 pixels")));
        }
        let d = driver()?;
        let mut dev: c_int = 0;
        let mut ctx: Ptr = std::ptr::null_mut();
        let (mut major, mut minor) = (0, 0);
        unsafe {
            d.check((d.device_get)(&mut dev, device), "cuDeviceGet")?;
            d.check((d.attribute)(&mut major, 75, dev), "compute capability")?;
            d.check((d.attribute)(&mut minor, 76, dev), "compute capability")?;
            d.check((d.retain)(&mut ctx, dev), "cuDevicePrimaryCtxRetain")?;
            d.check((d.set_current)(ctx), "cuCtxSetCurrent")?;
        }
        let img = cuda::compile(SRC, (major, minor), nvrtc)?;
        let mut module: Ptr = std::ptr::null_mut();
        let mut k = [std::ptr::null_mut(); 9];
        unsafe {
            d.check((d.load)(&mut module, img.as_ptr() as *const c_void), "cuModuleLoadData")?;
            for (slot, name) in k.iter_mut().zip(["k_init", "k_esim", "k_slots", "k_v2e", "k_scan", "k_scan_sums", "k_scan_add", "k_acc", "k_zero"]) {
                let c = CString::new(name).unwrap();
                d.check((d.function)(slot, module, c.as_ptr()), name)?;
            }
        }
        let n = width as usize * height as usize;
        let thres = |mean: f64, k: u64| -> Vec<f64> { (0..n as u64).map(|i| (mean + p.sigma_thres * normal(p.seed, i, k)).max(unievent_backend_video::model::MIN_THRES)).collect() };
        let on = thres(p.pos_thres, 1);
        let off = thres(p.neg_thres, 3);
        let leak: Vec<f64> = (0..n as u64).map(|i| p.leak_rate_hz * 10f64.powf(p.rate_cov_decades * normal(p.seed, i, 5))).collect();
        let lut: Vec<f64> = (0..256).map(|v| lin_log(v as f64, p.lin_log_dn)).collect();
        let nb = n.div_ceil(1024);
        let alloc = |bytes: usize| -> Result<u64, Error> {
            let mut ptr = 0u64;
            unsafe { d.check((d.alloc)(&mut ptr, bytes.max(8)), "cuMemAlloc")? };
            Ok(ptr)
        };
        let state = alloc(STATE * n * 8)?;
        let b = Bufs {
            lut: alloc(256 * 8)?,
            base: state,
            lp: state + (n * 8) as u64,
            dn: state + (2 * n * 8) as u64,
            last: state + (3 * n * 8) as u64,
            on: alloc(n * 8)?,
            off: alloc(n * 8)?,
            leak: alloc(n * 8)?,
            counts: alloc(n * 4)?,
            offs: alloc(n * 4)?,
            sums: alloc(nb * 4)?,
            total: alloc(8)?,
            slots: alloc(8)?,
            stats: alloc(std::mem::size_of::<DevSt>())?,
            run: alloc(8)?,
            snap: alloc(STATE * n * 8 + std::mem::size_of::<DevSt>())?,
        };
        let tau = if p.cutoff_hz > 0.0 { 1.0 / (2.0 * core::f64::consts::PI * p.cutoff_hz) } else { 0.0 };
        let dp = DevP {
            pos_thres: p.pos_thres,
            neg_thres: p.neg_thres,
            cutoff_hz: p.cutoff_hz,
            leak_rate_hz: p.leak_rate_hz,
            leak_jitter: p.leak_jitter,
            shot_rate: p.shot_noise_rate_hz,
            lin_log_dn: p.lin_log_dn,
            tau,
            refractory_us: p.refractory_us as i64,
            seed: p.seed,
            w: width as i32,
            h: height as i32,
            n: n as i32,
            has_tau: (p.cutoff_hz > 0.0) as i32,
        };
        let s = GpuSimulator {
            p,
            dp,
            width,
            height,
            device: dev,
            ctx,
            module,
            k,
            b,
            frames: 0,
            frames_cap: 0,
            ftot: 0,
            out: 0,
            cap: 0,
            len: 0,
            seg: Vec::new(),
            hist: 0,
            window: None,
            t: None,
            step: 0,
            pushed: 0,
        };
        s.upload(s.b.lut, &lut)?;
        s.upload(s.b.on, &on)?;
        s.upload(s.b.off, &off)?;
        s.upload(s.b.leak, &leak)?;
        s.upload(s.b.last, &vec![i64::MIN; n])?;
        unsafe { d.check((d.memset)(s.b.stats, 0, std::mem::size_of::<DevSt>()), "cuMemset")? };
        Ok(s)
    }

    fn upload<T>(&self, dst: u64, src: &[T]) -> Result<(), Error> {
        let d = driver()?;
        unsafe { d.check((d.htod)(dst, src.as_ptr() as *const c_void, std::mem::size_of_val(src)), "cuMemcpyHtoD") }
    }

    fn read<T: Copy + Default>(&self, src: u64, n: usize) -> Result<Vec<T>, Error> {
        let d = driver()?;
        let mut v = vec![T::default(); n];
        unsafe { d.check((d.dtoh)(v.as_mut_ptr() as *mut c_void, src, std::mem::size_of_val(v.as_slice())), "cuMemcpyDtoH")? };
        Ok(v)
    }

    fn go(&self, f: usize, grid: u32, block: u32, args: &mut [*mut c_void]) -> Result<(), Error> {
        let d = driver()?;
        unsafe { d.check((d.launch)(self.k[f], grid, 1, 1, block, 1, 1, 0, std::ptr::null_mut(), args.as_mut_ptr(), std::ptr::null_mut()), "cuLaunchKernel") }
    }

    fn n(&self) -> usize {
        self.width as usize * self.height as usize
    }

    pub fn geometry(&self) -> (u16, u16) {
        (self.width, self.height)
    }

    pub fn params(&self) -> &Params {
        &self.p
    }

    pub fn stats(&self) -> Result<Stats, Error> {
        let s: Vec<DevSt> = self.read(self.b.stats, 1)?;
        Ok(Stats { frames: self.pushed, on: s[0].on, off: s[0].off, refractory_dropped: s[0].dropped, leak: s[0].leak, shot: s[0].shot })
    }

    pub fn set_window(&mut self, w: Option<Window>) -> Result<(), Error> {
        let d = driver()?;
        if self.hist != 0 {
            unsafe { d.check((d.free)(self.hist), "cuMemFree")? };
            self.hist = 0;
        }
        self.window = None;
        if let Some(w) = w {
            if w.bin_us <= 0 || w.bins == 0 {
                return Err(Error("a window has a positive bin width and at least one bin".into()));
            }
            let bytes = w.bins as usize * 2 * self.n() * 4;
            unsafe {
                d.check((d.alloc)(&mut self.hist, bytes), "cuMemAlloc")?;
                d.check((d.memset)(self.hist, 0, bytes), "cuMemset")?;
            }
        }
        self.window = w;
        Ok(())
    }

    pub fn tensor_ptr(&self) -> u64 {
        self.hist
    }

    pub fn tensor(&self) -> Result<Vec<f32>, Error> {
        let w = self.window.ok_or_else(|| Error("no window set".into()))?;
        self.sync()?;
        self.read(self.hist, w.bins as usize * 2 * self.n())
    }

    fn reserve(&mut self, total: usize) -> Result<(), Error> {
        if total <= self.cap {
            return Ok(());
        }
        let d = driver()?;
        let cap = total.next_power_of_two().max(1 << 16);
        unsafe {
            if self.out != 0 {
                d.check((d.free)(self.out), "cuMemFree")?;
                self.out = 0;
                self.cap = 0;
            }
            d.check((d.alloc)(&mut self.out, cap * 16), "cuMemAlloc")?;
        }
        self.cap = cap;
        Ok(())
    }

    fn frames_room(&mut self, count: usize) -> Result<(), Error> {
        if count <= self.frames_cap {
            return Ok(());
        }
        let d = driver()?;
        unsafe {
            for p in [self.frames, self.ftot] {
                if p != 0 {
                    d.check((d.free)(p), "cuMemFree")?;
                }
            }
            self.frames = 0;
            self.ftot = 0;
            self.frames_cap = 0;
            d.check((d.alloc)(&mut self.frames, count * self.n()), "cuMemAlloc")?;
            d.check((d.alloc)(&mut self.ftot, count * 8), "cuMemAlloc")?;
        }
        self.frames_cap = count;
        Ok(())
    }

    fn scan(&self) -> Result<(), Error> {
        let n = self.n() as i32;
        let nb = (self.n().div_ceil(1024)) as i32;
        let b = &self.b;
        self.go(4, nb as u32, 1024, &mut args![b.counts, b.offs, b.sums, n])?;
        self.go(5, 1, 1024, &mut args![b.sums, nb, b.total])?;
        self.go(6, nb as u32, 1024, &mut args![b.offs, b.sums, n])
    }

    fn snapshot(&self, save: bool) -> Result<(), Error> {
        let d = driver()?;
        let bytes = STATE * self.n() * 8;
        let st = std::mem::size_of::<DevSt>();
        let (dst, src) = if save { (self.b.snap, self.b.base) } else { (self.b.base, self.b.snap) };
        let (dst2, src2) = if save { (self.b.snap + bytes as u64, self.b.stats) } else { (self.b.stats, self.b.snap + bytes as u64) };
        unsafe {
            d.check((d.dtod)(dst, src, bytes), "cuMemcpyDtoD")?;
            d.check((d.dtod)(dst2, src2, st), "cuMemcpyDtoD")
        }
    }

    fn run(&mut self, ts: &[i64]) -> Result<u64, Error> {
        let n = self.n();
        let grid = (n as u32).div_ceil(BLOCK);
        let dp = self.dp;
        let (fill, wb, wbin, wn) = match self.window {
            Some(w) => (true, w.t_begin, w.bin_us, w.bins as i32),
            None => (false, 0i64, 1i64, 0i32),
        };
        let (hist, out, cap, ftot) = (self.hist, self.out, self.cap as u64, self.ftot);
        let b = &self.b;
        let zero = 0i32;
        let write = 1i32;
        let fillm = 2i32;
        self.go(8, 1, 1, &mut args![b.run])?;
        let mut t_prev = self.t;
        let mut step = self.step;
        for (k, &t) in ts.iter().enumerate() {
            let gray = self.frames + (k * n) as u64;
            let Some(t0) = t_prev else {
                self.go(0, grid, BLOCK, &mut args![dp, b.lut, gray, b.base, b.lp, b.dn])?;
                t_prev = Some(t);
                continue;
            };
            let m = self.p.interpolate as u64;
            let span = (t - t0) as f64 / m as f64;
            let index0 = step;
            step += m;
            t_prev = Some(t);
            let ki = k as i32;
            if !self.p.v2e_slots {
                let (t0f, mi) = (t0 as f64, m as i32);
                if fill {
                    self.go(1, grid, BLOCK, &mut args![dp, b.lut, gray, b.base, b.lp, b.dn, b.last, b.on, b.off, b.leak, t0f, span, index0, mi, fillm, b.counts, b.offs, b.run, cap, out, hist, wb, wbin, wn, b.stats])?;
                    continue;
                }
                self.go(1, grid, BLOCK, &mut args![dp, b.lut, gray, b.base, b.lp, b.dn, b.last, b.on, b.off, b.leak, t0f, span, index0, mi, zero, b.counts, b.offs, b.run, cap, out, hist, wb, wbin, wn, b.stats])?;
                self.scan()?;
                self.go(1, grid, BLOCK, &mut args![dp, b.lut, gray, b.base, b.lp, b.dn, b.last, b.on, b.off, b.leak, t0f, span, index0, mi, write, b.counts, b.offs, b.run, cap, out, hist, wb, wbin, wn, b.stats])?;
                self.go(7, 1, 1, &mut args![b.total, b.run, ftot, ki])?;
                continue;
            }
            for s in 0..m {
                let sp = DevS { ta: t0 as f64 + span * s as f64, dt: span, num: s as f64 + 1.0, of: m as f64, index: index0 + s };
                self.go(8, 1, 1, &mut args![b.slots])?;
                self.go(2, grid, BLOCK, &mut args![dp, b.lut, gray, b.base, b.lp, b.dn, b.on, b.off, b.leak, sp, b.slots])?;
                if fill {
                    self.go(3, grid, BLOCK, &mut args![dp, b.lut, gray, b.base, b.lp, b.dn, b.last, b.on, b.off, b.leak, sp, b.slots, fillm, b.counts, b.offs, b.run, cap, out, hist, wb, wbin, wn, b.stats])?;
                    continue;
                }
                self.go(3, grid, BLOCK, &mut args![dp, b.lut, gray, b.base, b.lp, b.dn, b.last, b.on, b.off, b.leak, sp, b.slots, zero, b.counts, b.offs, b.run, cap, out, hist, wb, wbin, wn, b.stats])?;
                self.scan()?;
                self.go(3, grid, BLOCK, &mut args![dp, b.lut, gray, b.base, b.lp, b.dn, b.last, b.on, b.off, b.leak, sp, b.slots, write, b.counts, b.offs, b.run, cap, out, hist, wb, wbin, wn, b.stats])?;
                self.go(7, 1, 1, &mut args![b.total, b.run, ftot, ki])?;
            }
        }
        self.t = t_prev;
        self.step = step;
        if fill {
            return Ok(0);
        }
        let r: Vec<u64> = self.read(self.b.run, 1)?;
        Ok(r[0])
    }

    pub fn push_frames(&mut self, ts: &[i64], frames: &[u8]) -> Result<&[usize], Error> {
        let n = self.n();
        if frames.len() != ts.len() * n {
            return Err(Error(format!("{} bytes for {} frames of a {}x{} sensor", frames.len(), ts.len(), self.width, self.height)));
        }
        let mut prev = self.t;
        for &t in ts {
            if let Some(p) = prev {
                if t <= p {
                    return Err(Error(format!("frame time {t} us does not follow {p} us")));
                }
            }
            prev = Some(t);
        }
        self.len = 0;
        self.seg.clear();
        if ts.is_empty() {
            return Ok(&self.seg);
        }
        let d = driver()?;
        unsafe { d.check((d.set_current)(self.ctx), "cuCtxSetCurrent")? };
        self.frames_room(ts.len())?;
        self.upload(self.frames, frames)?;
        unsafe { d.check((d.memset)(self.ftot, 0, ts.len() * 8), "cuMemset")? };
        let fill = self.window.is_some();
        if !fill {
            self.snapshot(true)?;
        }
        let (t_save, step_save) = (self.t, self.step);
        let mut total = self.run(ts)?;
        if !fill && total > self.cap as u64 {
            self.snapshot(false)?;
            (self.t, self.step) = (t_save, step_save);
            self.reserve(total as usize)?;
            unsafe { d.check((d.memset)(self.ftot, 0, ts.len() * 8), "cuMemset")? };
            total = self.run(ts)?;
            if total > self.cap as u64 {
                return Err(Error("event count changed between two runs of the same frames".into()));
            }
        }
        self.pushed += ts.len() as u64;
        if !fill {
            self.len = total as usize;
            let f: Vec<u64> = self.read(self.ftot, ts.len())?;
            self.seg = f.into_iter().map(|v| v as usize).collect();
        }
        Ok(&self.seg)
    }

    pub fn push_device(&mut self, t: i64, gray: &[u8]) -> Result<usize, Error> {
        self.push_frames(&[t], gray).map(|s| s.first().copied().unwrap_or(0))
    }

    pub fn events_ptr(&self) -> (u64, usize) {
        (self.out, self.len)
    }

    pub fn events(&self, out: &mut Vec<EventCD>) -> Result<(), Error> {
        if self.len == 0 {
            return Ok(());
        }
        let d = driver()?;
        let start = out.len();
        out.resize(start + self.len, EventCD::default());
        unsafe { d.check((d.dtoh)(out[start..].as_mut_ptr() as *mut c_void, self.out, self.len * 16), "cuMemcpyDtoH")? };
        let mut at = start;
        for &c in &self.seg {
            out[at..at + c].sort_unstable_by_key(|e| (e.t, e.y, e.x, e.p));
            at += c;
        }
        Ok(())
    }

    pub fn push(&mut self, t: i64, gray: &[u8], out: &mut Vec<EventCD>) -> Result<(), Error> {
        self.push_batch(&[t], gray, out)
    }

    pub fn push_batch(&mut self, ts: &[i64], frames: &[u8], out: &mut Vec<EventCD>) -> Result<(), Error> {
        if self.window.is_some() {
            return Err(Error("push returns events; clear the window first or use push_frames".into()));
        }
        self.push_frames(ts, frames)?;
        self.events(out)
    }

    pub fn sync(&self) -> Result<(), Error> {
        let d = driver()?;
        unsafe { d.check((d.sync)(), "cuCtxSynchronize") }
    }
}

impl Drop for GpuSimulator {
    fn drop(&mut self) {
        if let Ok(d) = driver() {
            unsafe {
                (d.set_current)(self.ctx);
                let b = &self.b;
                for p in [b.lut, b.base, b.on, b.off, b.leak, b.counts, b.offs, b.sums, b.total, b.slots, b.stats, b.run, b.snap, self.frames, self.ftot, self.out, self.hist] {
                    if p != 0 {
                        (d.free)(p);
                    }
                }
                (d.unload)(self.module);
                (d.release)(self.device);
            }
        }
    }
}
