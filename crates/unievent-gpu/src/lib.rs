#![allow(clippy::missing_safety_doc)]

pub mod corners;
mod cuda;
pub mod host;
pub mod cmax;
pub mod live;
pub mod stream;
pub mod stream_sparse;
pub mod win;

pub use cuda::used_ptx;

use std::ffi::{c_int, c_void, CString};
use std::fmt;
use std::path::PathBuf;
use std::sync::OnceLock;

use cuda::{driver, Ptr};

const K7HC: u64 = 16384;
pub const EVT3_DECODE: &str = include_str!("evt3_decode.cuh");
const SRC: &str = concat!(include_str!("evt3_decode.cuh"), include_str!("rvt.cu"));
pub const BAF_SRC: &str = include_str!("baf.cu");
pub const OPC_BASE: &str = include_str!("opc_base.cuh");
pub const OPC_CPU: &str = include_str!("opc_cpu.h");
pub const RECON_SRC: &str = concat!(include_str!("evt3_decode.cuh"), include_str!("rvt.cu"), include_str!("recon.cu"));
const PTX: &str = include_str!("rvt.ptx");
pub const NEAREST: u32 = 0x100;
pub(crate) const TB: u32 = 128;
const SEG: i64 = 512;
const K7S: i64 = 16;
const K7Q: i64 = 32;
const _: () = assert!(SEG == K7S * K7Q);
const MAXY: u64 = 65535;
const IMAX: i64 = i64::MAX;

#[derive(Debug, Clone)]
pub struct Error(pub String);

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    Evt3,
    Dat,
}

#[derive(Debug, Clone, Copy)]
pub struct Input {
    pub data: u64,
    pub bytes: u64,
    pub format: Format,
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fallback {
    NoTimeHigh,
    TimeHighOrder,
    OutsideGeometry,
    Unsorted,
    Unaligned,
}

impl Fallback {
    pub fn as_str(self) -> &'static str {
        match self {
            Fallback::NoTimeHigh => "no TIME_HIGH word",
            Fallback::TimeHighOrder => "TIME_HIGH goes back without a wrap",
            Fallback::OutsideGeometry => "an event lies outside the geometry",
            Fallback::Unsorted => "timestamps go back",
            Fallback::Unaligned => "input pointer not aligned",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Plan {
    Windows { windows: u64, events: u64 },
    Fallback(Fallback),
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Ctx {
    w: u64,
    n: i64,
    nseg: i64,
    seg: i32,
    fmt: i32,
    ent: u64,
    ft: u64,
    mt: u64,
    te: u64,
    wmin: u64,
    wmax: u64,
    info: u64,
    h: i32,
    w_: i32,
    ho: i32,
    wo: i32,
    f: i32,
    closed: i32,
    l: i64,
    ends: u64,
    nends: i64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Info {
    f0: i64,
    tmax: i64,
    events: i64,
    flags: i32,
    pad: i32,
}

struct Kernels {
    init: Ptr,
    p1: Ptr,
    s1: Ptr,
    p2: Ptr,
    s2: Ptr,
    stats: Ptr,
    s3: Ptr,
    bounds: Ptr,
    fill: Ptr,
    clamp: Ptr,
    lfill: Ptr,
    lgrad: Ptr,
    ldump: Ptr,
    lsplat: Ptr,
    k7sub: Ptr,
    k7stats: Ptr,
    k7bseg: Ptr,
    k7plane: Ptr,
    k7zero: Ptr,
    k7refill: Ptr,
    k7clamp: Ptr,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct K7 {
    ctx: Ctx,
    lo: u64,
    hi: u64,
    bseg: u64,
    ss: u64,
    windows: i64,
    f0: i64,
    bins: i32,
    cutoff: i32,
    ok: i32,
    pad: i32,
}

#[derive(Clone, Copy)]
struct K7Plan {
    host: K7,
    dev: u64,
    shm: u32,
}

struct Kept {
    ws: Buf,
    win: Buf,
    host: K7,
    shm: u32,
}

#[derive(Default)]
struct Buf {
    ptr: u64,
    cap: usize,
}

struct Planned {
    ctx: Ctx,
    nblk: u64,
    lo: u64,
    hi: u64,
    windows: u64,
    cell: u64,
    bins: i32,
    cutoff: i32,
    closed: bool,
    k7: Option<K7Plan>,
}

pub struct RvtGpu {
    dev: c_int,
    ctx: Ptr,
    #[allow(dead_code)]
    module: Ptr,
    k: Kernels,
    ws: Buf,
    win: Buf,
    fl: Buf,
    table: Buf,
    host: *mut Info,
    stream: usize,
    planned: Option<Planned>,
    smem: i32,
    smem_sm: i32,
    fast: bool,
    long_pause: bool,
    kept: Vec<Kept>,
    tabled: usize,
    shm_set: u32,
    tot: u64,
}

unsafe impl Send for RvtGpu {}

fn arg<T>(v: &T) -> Ptr {
    v as *const T as Ptr
}

fn up(a: u64, b: u64) -> u64 {
    a.div_ceil(b)
}

struct Layout {
    off: Vec<u64>,
    total: u64,
}

impl Layout {
    fn new(sizes: &[u64]) -> Self {
        let mut off = Vec::with_capacity(sizes.len());
        let mut at = 0u64;
        for s in sizes {
            off.push(at);
            at += up(*s, 256) * 256;
        }
        Layout { off, total: at.max(256) }
    }
}

impl RvtGpu {
    pub fn new(device: i32, nvrtc: &[PathBuf]) -> Result<Self, Error> {
        Self::with_source(device, nvrtc, SRC)
    }

    pub(crate) fn with_source(device: i32, nvrtc: &[PathBuf], src: &str) -> Result<Self, Error> {
        let d = driver()?;
        unsafe {
            let mut dev: c_int = 0;
            d.check((d.device_get)(&mut dev, device), "cuDeviceGet")?;
            let (mut major, mut minor) = (0, 0);
            d.check((d.attribute)(&mut major, 75, dev), "compute capability")?;
            d.check((d.attribute)(&mut minor, 76, dev), "compute capability")?;
            let mut smem = 0;
            d.check((d.attribute)(&mut smem, 97, dev), "shared memory per block")?;
            let mut smem_sm = 0;
            d.check((d.attribute)(&mut smem_sm, 82, dev), "shared memory per multiprocessor")?;
            let mut ctx: Ptr = std::ptr::null_mut();
            d.check((d.retain)(&mut ctx, dev), "cuDevicePrimaryCtxRetain")?;
            d.check((d.set_current)(ctx), "cuCtxSetCurrent")?;
            let module = match cuda::cached_module(dev, (major, minor), nvrtc, src, PTX) {
                Ok(m) => m,
                Err(e) => {
                    (d.release)(dev);
                    return Err(e);
                }
            };
            let f = |name: &str| -> Result<Ptr, Error> {
                let c = CString::new(name).unwrap();
                let mut p: Ptr = std::ptr::null_mut();
                d.check((d.function)(&mut p, module, c.as_ptr()), name)?;
                Ok(p)
            };
            let k = Kernels {
                init: f("k_init")?,
                p1: f("k_p1")?,
                s1: f("k_s1")?,
                p2: f("k_p2")?,
                s2: f("k_s2")?,
                stats: f("k_stats")?,
                s3: f("k_s3")?,
                bounds: f("k_bounds")?,
                fill: f("k_fill")?,
                clamp: f("k_clamp")?,
                lfill: f("k_lfill")?,
                lgrad: f("k_lgrad")?,
                ldump: f("k_ldump")?,
                lsplat: f("k_lsplat")?,
                k7sub: f("k7_sub")?,
                k7stats: f("k7_stats")?,
                k7bseg: f("k7_bseg")?,
                k7plane: f("k7_plane")?,
                k7zero: f("k7_zero")?,
                k7refill: f("k7_refill")?,
                k7clamp: f("k7_clamp")?,
            };
            let mut host: Ptr = std::ptr::null_mut();
            d.check((d.alloc_host)(&mut host, 256 + std::mem::size_of::<K7>()), "cuMemAllocHost")?;
            let mut tot = 0u64;
            d.check((d.alloc)(&mut tot, 8), "cuMemAlloc")?;
            d.check((d.memset)(tot, 0, 8, std::ptr::null_mut()), "cuMemsetD8Async")?;
            d.check((d.sync)(std::ptr::null_mut()), "cuStreamSynchronize")?;
            Ok(RvtGpu {
                dev,
                ctx,
                module,
                k,
                ws: Buf::default(),
                win: Buf::default(),
                fl: Buf::default(),
                table: Buf::default(),
                host: host as *mut Info,
                stream: 0,
                planned: None,
                smem,
                smem_sm,
                fast: true,
                long_pause: false,
                kept: Vec::new(),
                tabled: 0,
                shm_set: 0,
                tot,
            })
        }
    }

    unsafe fn enter(&mut self, stream: u64) -> Result<(), Error> {
        let d = driver()?;
        d.check((d.set_current)(self.ctx), "cuCtxSetCurrent")?;
        let s = stream as usize;
        if s != self.stream {
            d.check((d.sync)(self.stream as Ptr), "cuStreamSynchronize")?;
            self.stream = s;
        }
        Ok(())
    }

    unsafe fn reserve(&mut self, which: u8, need: u64) -> Result<u64, Error> {
        let d = driver()?;
        let stream = self.stream as Ptr;
        let b = match which {
            0 => &mut self.ws,
            1 => &mut self.win,
            2 => &mut self.fl,
            _ => &mut self.table,
        };
        if (b.cap as u64) < need {
            d.check((d.sync)(stream), "cuStreamSynchronize")?;
            if b.ptr != 0 {
                d.check((d.free)(b.ptr), "cuMemFree")?;
                b.ptr = 0;
                b.cap = 0;
            }
            let cap = (need + need / 4) as usize;
            let mut p = 0u64;
            d.check((d.alloc)(&mut p, cap), "cuMemAlloc")?;
            b.ptr = p;
            b.cap = cap;
        }
        Ok(b.ptr)
    }

    unsafe fn go(&self, f: Ptr, grid: u64, block: u32, args: &[Ptr]) -> Result<(), Error> {
        if grid == 0 {
            return Ok(());
        }
        let d = driver()?;
        let mut a = args.to_vec();
        d.check((d.launch)(f, grid as u32, 1, 1, block, 1, 1, 0, self.stream as Ptr, a.as_mut_ptr(), std::ptr::null_mut()), "cuLaunchKernel")
    }

    unsafe fn go2(&self, f: Ptr, gx: u32, gy: u32, block: u32, shm: u32, args: &[Ptr]) -> Result<(), Error> {
        if gx == 0 || gy == 0 {
            return Ok(());
        }
        let d = driver()?;
        let mut a = args.to_vec();
        d.check((d.launch)(f, gx, gy, 1, block, 1, 1, shm, self.stream as Ptr, a.as_mut_ptr(), std::ptr::null_mut()), "cuLaunchKernel")
    }

    pub fn set_fast(&mut self, on: bool) {
        self.fast = on;
    }

    pub fn pause_hypothesis_holds(&self) -> bool {
        !self.long_pause
    }

    pub fn kernel(&self) -> Option<&'static str> {
        self.planned.as_ref().map(|p| if p.k7.is_some() { "k7" } else { "base" })
    }

    unsafe fn shm(&mut self, shm: u32) -> Result<(), Error> {
        if shm > self.shm_set {
            let d = driver()?;
            d.check((d.func_attr)(self.k.k7plane, 8, shm as c_int), "cuFuncSetAttribute")?;
            self.shm_set = shm;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn run7(&mut self, fs: u64, fidx: u64, widx: u64, first: u64, out: u64, count: u64, shm: u32, bins: u32) -> Result<(), Error> {
        let d = driver()?;
        self.shm(shm)?;
        let bytes = (2 * count + 1) * 4;
        let fl = self.reserve(2, bytes)?;
        d.check((d.memset)(fl, 0, bytes as usize, self.stream as Ptr), "cuMemsetD8Async")?;
        let list = fl + count * 4;
        let tot = self.tot;
        let first = first as i64;
        let mut s0 = 0u64;
        while s0 < count {
            let m = (count - s0).min(MAXY) as u32;
            let s = s0 as i64;
            self.go2(self.k.k7plane, bins, m, plane_threads_for(shm, self.smem_sm), shm, &[arg(&fs), arg(&fidx), arg(&widx), arg(&first), arg(&s), arg(&out), arg(&fl), arg(&list), arg(&tot)])?;
            s0 += m as u64;
        }
        self.go2(self.k.k7zero, 8, 64, TB, 0, &[arg(&fs), arg(&fidx), arg(&out), arg(&list)])?;
        self.go2(self.k.k7refill, 16, 64, TB, 0, &[arg(&fs), arg(&fidx), arg(&widx), arg(&first), arg(&out), arg(&list)])?;
        self.go2(self.k.k7clamp, 8, 64, TB, 0, &[arg(&fs), arg(&fidx), arg(&out), arg(&list)])?;
        Ok(())
    }

    pub fn flagged(&mut self) -> Result<u64, Error> {
        let d = driver()?;
        let mut v = 0u64;
        unsafe {
            d.check((d.set_current)(self.ctx), "cuCtxSetCurrent")?;
            d.check((d.sync)(self.stream as Ptr), "cuStreamSynchronize")?;
            d.check((d.dtoh)(&mut v as *mut u64 as Ptr, self.tot, 8, self.stream as Ptr), "cuMemcpyDtoHAsync")?;
            d.check((d.sync)(self.stream as Ptr), "cuStreamSynchronize")?;
        }
        Ok(v)
    }

    pub fn keep(&mut self) -> Option<usize> {
        let p = self.planned.take()?;
        let Some(k7) = p.k7 else {
            self.planned = Some(p);
            return None;
        };
        if self.kept.first().is_some_and(|f| f.host.bins != k7.host.bins) {
            self.planned = Some(p);
            return None;
        }
        let ws = std::mem::take(&mut self.ws);
        let win = std::mem::take(&mut self.win);
        self.kept.push(Kept { ws, win, host: k7.host, shm: k7.shm });
        Some(self.kept.len() - 1)
    }

    pub fn kept(&self) -> usize {
        self.kept.len()
    }

    pub unsafe fn fill_sel(&mut self, out: u64, fidx: u64, widx: u64, count: u64, stream: u64) -> Result<(), Error> {
        if count == 0 {
            return Ok(());
        }
        if self.kept.is_empty() {
            return Err(Error("fill_sel without kept files".into()));
        }
        if out % 16 != 0 {
            return Err(Error("output not 16-byte aligned".into()));
        }
        self.enter(stream)?;
        let d = driver()?;
        if self.tabled != self.kept.len() {
            let n = self.kept.len();
            let host: Vec<K7> = self.kept.iter().map(|k| k.host).collect();
            let t = self.reserve(3, (n * std::mem::size_of::<K7>()) as u64)?;
            d.check((d.sync)(self.stream as Ptr), "cuStreamSynchronize")?;
            d.check((d.htod_sync)(t, host.as_ptr() as *const c_void, n * std::mem::size_of::<K7>()), "cuMemcpyHtoD")?;
            self.tabled = n;
        }
        let shm = self.kept.iter().map(|k| k.shm).max().unwrap_or(0);
        let gx = self.kept.iter().map(|k| plane_blocks(&k.host)).max().unwrap_or(0);
        let t = self.table.ptr;
        self.run7(t, fidx, widx, 0, out, count, shm, gx)
    }

    pub unsafe fn plan(&mut self, input: &Input, stream: u64) -> Result<Plan, Error> {
        self.plan_with_ends(input, stream, &[])
    }

    pub unsafe fn plan_with_ends(&mut self, input: &Input, stream: u64, ends: &[i64]) -> Result<Plan, Error> {
        self.planned = None;
        if !ends.is_empty() && (!input.closed || ends[0] < 0 || ends.windows(2).any(|pair| pair[0] >= pair[1])
            || ends[ends.len() - 1] == i64::MAX) {
            return Err(Error("scheduled RVT windows need strictly increasing, nonnegative ends and the closed preset".into()));
        }
        let i = input;
        if !(1..=255).contains(&i.bins) || i.cutoff > 255 || i.window_us <= 0 || i.downsample & 0xFF == 0 || i.height == 0 || i.width == 0 {
            return Err(Error("bad RVT parameters".into()));
        }
        let (n, fmt, align) = match i.format {
            Format::Evt3 => ((i.bytes / 2) as i64, 0, 2),
            Format::Dat => ((i.bytes / 8) as i64, 1, 8),
        };
        if n == 0 {
            return Ok(match i.format {
                Format::Evt3 => Plan::Fallback(Fallback::NoTimeHigh),
                Format::Dat => Plan::Windows { windows: 0, events: 0 },
            });
        }
        if i.data % align != 0 {
            return Ok(Plan::Fallback(Fallback::Unaligned));
        }
        self.enter(stream)?;
        let d = driver()?;
        let nseg = up(n as u64, SEG as u64);
        let nblk = up(nseg, TB as u64);
        let tile = i.height as u64 * i.width as u64;
        let hc = if i.closed { K7HC } else { 0 };
        let room = (self.smem.max(0) as u64).saturating_sub(hc + 64);
        let rb = band_rows(i.height as u64, i.width as u64, room);
        let want7 = self.fast && fmt == 0 && i.cutoff <= 15 && tile % 16 == 0 && rb.is_some();
        let lay = Layout::new(&[
            32,
            nseg * 32,
            nseg * 32,
            nseg * 64,
            nseg * 8,
            nseg * 8,
            nseg * 8,
            nseg * 8,
            nseg * 8,
            nblk * 32,
            nblk * 32,
            nblk * 32,
            nblk * 32,
            nblk * 24,
            nblk * 24,
            if want7 { nseg * (K7Q as u64 - 1) * 8 } else { 0 },
            ends.len() as u64 * 8,
        ]);
        let base = self.reserve(0, lay.total)?;
        let p: Vec<u64> = lay.off.iter().map(|o| base + o).collect();
        let (info, s1, s2, ent, ft, mt, te, wmin, wmax, agg1, pre1, agg2, pre2, agg3, pre3, ss) =
            (p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9], p[10], p[11], p[12], p[13], p[14], p[15]);
        let ends_ptr = if ends.is_empty() { 0 } else { p[16] };
        let ctx = Ctx {
            w: i.data,
            n,
            nseg: nseg as i64,
            seg: SEG as i32,
            fmt,
            ent,
            ft,
            mt,
            te,
            wmin,
            wmax,
            info,
            h: i.sensor_height as i32,
            w_: i.sensor_width as i32,
            ho: i.height as i32,
            wo: i.width as i32,
            f: if i.downsample & NEAREST != 0 { -((i.downsample & 0xFF) as i32) } else { i.downsample as i32 },
            closed: i.closed as i32,
            l: i.window_us,
            ends: ends_ptr,
            nends: ends.len() as i64,
        };
        let nb = nblk as i64;
        self.go(self.k.init, 1, 1, &[arg(&info)])?;
        if fmt == 0 {
            self.go(self.k.p1, nblk, TB, &[arg(&ctx), arg(&s1), arg(&agg1)])?;
            self.go(self.k.s1, 1, TB, &[arg(&agg1), arg(&pre1), arg(&nb)])?;
            self.go(self.k.p2, nblk, TB, &[arg(&ctx), arg(&s1), arg(&pre1), arg(&s2), arg(&agg2)])?;
            self.go(self.k.s2, 1, TB, &[arg(&agg2), arg(&pre2), arg(&nb)])?;
        }
        let st = self.stream as Ptr;
        if want7 {
            let bad = info + 28;
            d.check((d.memset)(bad, 0, 4, st), "cuMemsetD8Async")?;
            self.go(self.k.k7stats, nblk, TB, &[arg(&ctx), arg(&s2), arg(&pre2), arg(&agg3), arg(&ss), arg(&bad)])?;
        } else {
            self.go(self.k.stats, nblk, TB, &[arg(&ctx), arg(&s2), arg(&pre2), arg(&agg3)])?;
        }
        self.go(self.k.s3, 1, TB, &[arg(&agg3), arg(&pre3), arg(&nb), arg(&info)])?;
        d.check((d.dtoh)(self.host as Ptr, info, std::mem::size_of::<Info>(), st), "cuMemcpyDtoHAsync")?;
        d.check((d.sync)(st), "cuStreamSynchronize")?;
        let got = *self.host;
        self.long_pause = got.flags & 16 != 0;
        if fmt == 0 && got.f0 == IMAX {
            return Ok(Plan::Fallback(Fallback::NoTimeHigh));
        }
        if got.flags & 8 != 0 {
            return Ok(Plan::Fallback(Fallback::TimeHighOrder));
        }
        if got.events == 0 && ends.is_empty() {
            return Ok(Plan::Windows { windows: 0, events: 0 });
        }
        if got.flags & 2 != 0 {
            return Ok(Plan::Fallback(Fallback::OutsideGeometry));
        }
        if !i.closed && got.flags & 5 != 0 {
            return Ok(Plan::Fallback(Fallback::Unsorted));
        }
        if ends_ptr != 0 {
            d.check((d.htod_sync)(ends_ptr, ends.as_ptr() as *const c_void, std::mem::size_of_val(ends)), "cuMemcpyHtoD")?;
        }
        let windows = if ends.is_empty() { up(got.tmax as u64 + 1, i.window_us as u64) } else { ends.len() as u64 };
        let use7 = want7 && got.pad == 0 && got.flags & 5 == 0;
        let wb = (windows + 1) * 8;
        let lohi = up(wb, 256) * 256;
        let bsz = if use7 { up(windows * i.bins as u64 * 16, 256) * 256 } else { 0 };
        let wbase = self.reserve(1, 2 * lohi + if use7 { bsz + 256 } else { 0 })?;
        let (lo, hi) = (wbase, wbase + lohi);
        d.check((d.memset)(lo, 0x7F, wb as usize, st), "cuMemsetD8Async")?;
        d.check((d.memset)(hi, 0xFF, wb as usize, st), "cuMemsetD8Async")?;
        self.go(self.k.bounds, nblk, TB, &[arg(&ctx), arg(&pre3), arg(&lo), arg(&hi)])?;
        let k7 = if use7 {
            let bseg = wbase + 2 * lohi;
            let kdev = bseg + bsz;
            let (nw, bins) = (windows as i64, i.bins as i32);
            self.go(self.k.k7bseg, up(windows * i.bins as u64, TB as u64), TB, &[arg(&ctx), arg(&lo), arg(&hi), arg(&nw), arg(&bins), arg(&bseg)])?;
            let rb = rb.unwrap_or(0);
            let host = K7 { ctx, lo, hi, bseg, ss, windows: nw, f0: got.f0, bins, cutoff: i.cutoff as i32, ok: 1, pad: rb as i32 };
            let hp = (self.host as *mut u8).add(256) as *mut K7;
            *hp = host;
            d.check((d.htod)(kdev, hp as *const c_void, std::mem::size_of::<K7>(), st), "cuMemcpyHtoDAsync")?;
            Some(K7Plan { host, dev: kdev, shm: (if rb == 0 { tile } else { rb * i.width as u64 } + hc) as u32 })
        } else {
            None
        };
        let cell = 2 * i.bins as u64 * i.height as u64 * i.width as u64;
        self.planned = Some(Planned { ctx, nblk, lo, hi, windows, cell, bins: i.bins as i32, cutoff: i.cutoff as i32, closed: i.closed, k7 });
        Ok(Plan::Windows { windows, events: got.events as u64 })
    }

    pub fn window_bytes(&self) -> Option<u64> {
        self.planned.as_ref().map(|p| p.cell)
    }

    pub unsafe fn fill(&mut self, out: u64, first: u64, count: u64, stream: u64) -> Result<(), Error> {
        let Some(p) = self.planned.as_ref() else {
            return if count == 0 { Ok(()) } else { Err(Error("fill without a plan".into())) };
        };
        if first + count > p.windows {
            return Err(Error(format!("windows {first}..{} past {}", first + count, p.windows)));
        }
        if count == 0 {
            return Ok(());
        }
        let (ctx, nblk, lo, hi, cell, bins, cutoff, closed, k7) = (p.ctx, p.nblk, p.lo, p.hi, p.cell, p.bins, p.cutoff, p.closed, p.k7);
        self.enter(stream)?;
        if let Some(k) = k7 {
            if out % 16 == 0 {
                return self.run7(k.dev, 0, 0, first, out, count, k.shm, plane_blocks(&k.host));
            }
        }
        let d = driver()?;
        let bytes = count * cell;
        d.check((d.memset)(out, 0, bytes as usize, self.stream as Ptr), "cuMemsetD8Async")?;
        let (j0, nb) = (first as i64, count as i64);
        self.go(self.k.fill, nblk, TB, &[arg(&ctx), arg(&lo), arg(&hi), arg(&j0), arg(&nb), arg(&bins), arg(&cutoff), arg(&out)])?;
        if closed {
            let m = bytes as i64;
            self.go(self.k.clamp, up(up(bytes, 16), TB as u64), TB, &[arg(&out), arg(&m), arg(&cutoff)])?;
        }
        Ok(())
    }

    fn learn_args(&self, first: u64, count: u64, knots: u32, radius: f32) -> Result<(Ctx, u64, u64, u64, i32), Error> {
        let Some(p) = self.planned.as_ref() else { return Err(Error("learned fill without a plan".into())) };
        if first + count > p.windows {
            return Err(Error(format!("windows {first}..{} past {}", first + count, p.windows)));
        }
        if knots < 2 || 2 * p.bins as u32 * knots > 1024 || radius <= 0.0 {
            return Err(Error("bad learned kernel parameters".into()));
        }
        Ok((p.ctx, p.nblk, p.lo, p.hi, p.bins))
    }

    pub unsafe fn lfill(&mut self, out: u64, theta: u64, knots: u32, radius: f32, first: u64, count: u64, stream: u64) -> Result<(), Error> {
        let (ctx, nblk, lo, hi, bins) = self.learn_args(first, count, knots, radius)?;
        if count == 0 {
            return Ok(());
        }
        let cell = self.planned.as_ref().map(|p| p.cell).unwrap_or(0);
        self.enter(stream)?;
        let d = driver()?;
        d.check((d.memset)(out, 0, (count * cell * 4) as usize, self.stream as Ptr), "cuMemsetD8Async")?;
        let (j0, nb, kk) = (first as i64, count as i64, knots as i32);
        self.go(self.k.lfill, nblk, TB, &[arg(&ctx), arg(&lo), arg(&hi), arg(&j0), arg(&nb), arg(&bins), arg(&kk), arg(&radius), arg(&theta), arg(&out)])
    }

    pub unsafe fn lgrad(&mut self, grad: u64, gtheta: u64, knots: u32, radius: f32, first: u64, count: u64, stream: u64) -> Result<(), Error> {
        let (ctx, nblk, lo, hi, bins) = self.learn_args(first, count, knots, radius)?;
        self.enter(stream)?;
        let d = driver()?;
        d.check((d.memset)(gtheta, 0, (2 * bins as u64 * knots as u64 * 8) as usize, self.stream as Ptr), "cuMemsetD8Async")?;
        if count == 0 {
            return Ok(());
        }
        let (j0, nb, kk) = (first as i64, count as i64, knots as i32);
        self.go(self.k.lgrad, nblk, TB, &[arg(&ctx), arg(&lo), arg(&hi), arg(&j0), arg(&nb), arg(&bins), arg(&kk), arg(&radius), arg(&grad), arg(&gtheta)])
    }

    pub unsafe fn lsplat(&mut self, out: u64, nodes: u32, origin: f32, step: f32, first: u64, count: u64, stream: u64) -> Result<(), Error> {
        let (ctx, nblk, lo, hi, bins) = self.learn_args(first, count, 2, 1.0)?;
        if nodes == 0 || step <= 0.0 {
            return Err(Error("bad lattice parameters".into()));
        }
        if count == 0 {
            return Ok(());
        }
        let (h, w) = (ctx.ho as u64, ctx.wo as u64);
        self.enter(stream)?;
        let d = driver()?;
        d.check((d.memset)(out, 0, (count * 2 * nodes as u64 * h * w * 4) as usize, self.stream as Ptr), "cuMemsetD8Async")?;
        let (j0, nb, jj) = (first as i64, count as i64, nodes as i32);
        self.go(self.k.lsplat, nblk, TB, &[arg(&ctx), arg(&lo), arg(&hi), arg(&j0), arg(&nb), arg(&bins), arg(&jj), arg(&origin), arg(&step), arg(&out)])
    }

    pub unsafe fn ldump(&mut self, cnt: u64, cap: i64, cell: u64, u: u64, first: u64, count: u64, stream: u64) -> Result<(), Error> {
        let (ctx, nblk, lo, hi, bins) = self.learn_args(first, count, 2, 1.0)?;
        self.enter(stream)?;
        let d = driver()?;
        d.check((d.memset)(cnt, 0, 8, self.stream as Ptr), "cuMemsetD8Async")?;
        let (j0, nb) = (first as i64, count as i64);
        self.go(self.k.ldump, nblk, TB, &[arg(&ctx), arg(&lo), arg(&hi), arg(&j0), arg(&nb), arg(&bins), arg(&cnt), arg(&cap), arg(&cell), arg(&u)])
    }
}

pub fn band_rows(height: u64, width: u64, room: u64) -> Option<u64> {
    if height * width <= room {
        return Some(0);
    }
    if width % 16 != 0 || width > room {
        return None;
    }
    let mut nb = up(height * width, room);
    loop {
        let rb = up(height, nb);
        if rb * width <= room {
            return Some(rb);
        }
        nb += 1;
    }
}

fn plane_threads_for(shm: u32, smem_sm: i32) -> u32 {
    static T: OnceLock<Option<u32>> = OnceLock::new();
    T.get_or_init(|| std::env::var("EVENT_VISION_SDK_PLANE_THREADS").ok().and_then(|v| v.parse().ok()).filter(|t: &u32| t.is_power_of_two() && (64..=1024).contains(t))).unwrap_or_else(|| plane_threads(shm, smem_sm))
}

pub fn plane_threads(shm: u32, smem_sm: i32) -> u32 {
    if 2 * (shm as i64 + 1024) <= smem_sm as i64 { 512 } else { 1024 }
}

fn plane_blocks(h: &K7) -> u32 {
    let nband = if h.pad > 0 { up(h.ctx.ho as u64, h.pad as u64) } else { 1 };
    h.bins as u32 * nband as u32
}

impl Drop for RvtGpu {
    fn drop(&mut self) {
        if let Ok(d) = driver() {
            unsafe {
                (d.set_current)(self.ctx);
                (d.sync)(self.stream as Ptr);
                for b in [&self.ws, &self.win, &self.fl, &self.table].into_iter().chain(self.kept.iter().flat_map(|k| [&k.ws, &k.win])) {
                    if b.ptr != 0 {
                        (d.free)(b.ptr);
                    }
                }
                (d.free)(self.tot);
                (d.free_host)(self.host as Ptr);
                (d.release)(self.dev);
            }
        }
    }
}

#[cfg(test)]
mod plane_tests {
    use super::{band_rows, plane_threads};

    #[test]
    fn band_rows_splits_only_when_needed() {
        assert_eq!(band_rows(240, 304, 232_000), Some(0));
        assert_eq!(band_rows(360, 640, 200_000), Some(180));
        assert_eq!(band_rows(360, 641, 100_000), None);
        assert_eq!(band_rows(10, 300_000, 100_000), None);
        let rb = band_rows(720, 1280, 200_000).unwrap();
        assert!(rb > 0 && rb * 1280 <= 200_000);
    }

    #[test]
    fn plane_threads_halves_when_two_blocks_fit() {
        assert_eq!(plane_threads(80_000, 233_472), 512);
        assert_eq!(plane_threads(120_000, 233_472), 1024);
        assert_eq!(plane_threads(115_712, 233_472), 512);
        assert_eq!(plane_threads(115_713, 233_472), 1024);
    }
}

#[cfg(test)]
mod tests;
