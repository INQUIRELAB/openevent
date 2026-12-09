use std::ffi::{c_int, c_void, CString};
use std::path::PathBuf;

use crate::cuda::{driver, Ptr};
use crate::{Error, Format};

const SRC: &str = concat!(include_str!("corner.cu"), include_str!("corner_tile.cu"));
const TB: u32 = crate::TB;
const SEG: i64 = 512;
const CH: u64 = 4096;
const IMAX: i64 = i64::MAX;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Detector {
    Efast,
    Harris { threshold: f64, scale: f64, time_offset: i64 },
}

#[derive(Debug, Clone, Copy)]
pub struct CornerInput {
    pub data: u64,
    pub bytes: u64,
    pub format: Format,
    pub height: u32,
    pub width: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CornerRun {
    pub events: u64,
    pub corners: u64,
    pub flags: u64,
    pub xyp: u64,
    pub times: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Ctx {
    w: u64,
    n: i64,
    nseg: i64,
    seg: i32,
    fmt: i32,
    ent: u64,
    info: u64,
    h: i32,
    w_: i32,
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

struct K {
    init: Ptr,
    p1: Ptr,
    s1: Ptr,
    p2: Ptr,
    s2: Ptr,
    cnt: Ptr,
    xscan: Ptr,
    dec: Ptr,
    t0: Ptr,
    rel: Ptr,
    snap: Ptr,
    pscan: Ptr,
    copy: Ptr,
    bcount: Ptr,
    boff: Ptr,
    badd: Ptr,
    bscat: Ptr,
    efast: Ptr,
    harris: Ptr,
}

#[derive(Default)]
struct Buf {
    ptr: u64,
    cap: usize,
}

pub struct CornersGpu {
    dev: c_int,
    ctx: Ptr,
    module: Ptr,
    k: K,
    bufs: Vec<Buf>,
    host: *mut u64,
    stream: usize,
    carry: Option<(Detector, u32, u32)>,
    budget: u64,
}

unsafe impl Send for CornersGpu {}

fn arg<T>(v: &T) -> Ptr {
    v as *const T as Ptr
}

fn up(a: u64, b: u64) -> u64 {
    a.div_ceil(b)
}

const B_CTX: usize = 0;
const B_ENT: usize = 1;
const B_INFO: usize = 2;
const B_S1: usize = 3;
const B_AGG1: usize = 4;
const B_PRE1: usize = 5;
const B_S2: usize = 6;
const B_AGG2: usize = 7;
const B_PRE2: usize = 8;
const B_SEGCNT: usize = 9;
const B_SEGOFF: usize = 10;
const B_TOTAL: usize = 11;
const B_XYP: usize = 12;
const B_TS: usize = 13;
const B_T32: usize = 14;
const B_BAD: usize = 15;
const B_T0: usize = 16;
const B_SNAP: usize = 17;
const B_CARRY: usize = 18;
const B_CNT: usize = 19;
const B_OFF: usize = 20;
const B_TOT: usize = 21;
const B_SOFF: usize = 22;
const B_SOFF32: usize = 23;
const B_LIST: usize = 24;
const B_FLAG: usize = 25;
const B_NC: usize = 26;
const B_IN: usize = 27;
const NBUF: usize = 28;

impl CornersGpu {
    pub fn new(device: i32, nvrtc: &[PathBuf]) -> Result<Self, Error> {
        let d = driver()?;
        unsafe {
            let mut dev: c_int = 0;
            d.check((d.device_get)(&mut dev, device), "cuDeviceGet")?;
            let (mut major, mut minor) = (0, 0);
            d.check((d.attribute)(&mut major, 75, dev), "compute capability")?;
            d.check((d.attribute)(&mut minor, 76, dev), "compute capability")?;
            let img = crate::cuda::image((major, minor), nvrtc, SRC, "")?;
            let mut ctx: Ptr = std::ptr::null_mut();
            d.check((d.retain)(&mut ctx, dev), "cuDevicePrimaryCtxRetain")?;
            d.check((d.set_current)(ctx), "cuCtxSetCurrent")?;
            let mut module: Ptr = std::ptr::null_mut();
            if let Err(e) = d.check((d.load)(&mut module, img.as_ptr() as *const c_void), "cuModuleLoadData") {
                (d.release)(dev);
                return Err(e);
            }
            let f = |name: &str| -> Result<Ptr, Error> {
                let c = CString::new(name).unwrap();
                let mut p: Ptr = std::ptr::null_mut();
                d.check((d.function)(&mut p, module, c.as_ptr()), name)?;
                Ok(p)
            };
            let k = K {
                init: f("c_init")?,
                p1: f("c_p1")?,
                s1: f("c_s1")?,
                p2: f("c_p2")?,
                s2: f("c_s2")?,
                cnt: f("c_cnt")?,
                xscan: f("c_xscan")?,
                dec: f("c_dec")?,
                t0: f("c_t0")?,
                rel: f("c_rel")?,
                snap: f("c_snap")?,
                pscan: f("c_pscan")?,
                copy: f("c_copy")?,
                bcount: f("c_bcount")?,
                boff: f("c_boff")?,
                badd: f("c_badd")?,
                bscat: f("c_bscat")?,
                efast: f("c_rep_efast")?,
                harris: f("c_rep_harris")?,
            };
            let mut host: Ptr = std::ptr::null_mut();
            d.check((d.alloc_host)(&mut host, 64), "cuMemAllocHost")?;
            let bufs = (0..NBUF).map(|_| Buf::default()).collect();
            Ok(CornersGpu { dev, ctx, module, k, bufs, host: host as *mut u64, stream: 0, carry: None, budget: 5 << 28 })
        }
    }

    pub fn set_snapshot_budget(&mut self, bytes: u64) {
        self.budget = bytes.max(1 << 20);
    }

    pub fn reset(&mut self) {
        self.carry = None;
    }

    unsafe fn buf(&mut self, i: usize, need: u64) -> Result<u64, Error> {
        let d = driver()?;
        let need = need.max(8);
        let b = &mut self.bufs[i];
        if (b.cap as u64) < need {
            d.check((d.sync)(self.stream as Ptr), "cuStreamSynchronize")?;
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

    unsafe fn go(&self, f: Ptr, grid: (u64, u64), block: u32, shared: u32, args: &[Ptr]) -> Result<(), Error> {
        if grid.0 == 0 || grid.1 == 0 {
            return Ok(());
        }
        let d = driver()?;
        let mut a = args.to_vec();
        d.check((d.launch)(f, grid.0 as u32, grid.1 as u32, 1, block, 1, 1, shared, self.stream as Ptr, a.as_mut_ptr(), std::ptr::null_mut()), "cuLaunchKernel")
    }

    unsafe fn zero(&self, p: u64, bytes: u64) -> Result<(), Error> {
        let d = driver()?;
        d.check((d.memset)(p, 0, bytes as usize, self.stream as Ptr), "cuMemsetD8Async")
    }

    unsafe fn read(&self, src: u64, bytes: usize) -> Result<(), Error> {
        let d = driver()?;
        d.check((d.dtoh)(self.host as Ptr, src, bytes, self.stream as Ptr), "cuMemcpyDtoHAsync")?;
        d.check((d.sync)(self.stream as Ptr), "cuStreamSynchronize")
    }

    pub unsafe fn run(&mut self, input: &CornerInput, det: Detector, stream: u64) -> Result<CornerRun, Error> {
        let d = driver()?;
        d.check((d.set_current)(self.ctx), "cuCtxSetCurrent")?;
        if stream as usize != self.stream {
            d.check((d.sync)(self.stream as Ptr), "cuStreamSynchronize")?;
            self.stream = stream as usize;
        }
        let (h, w) = (input.height, input.width);
        if h == 0 || w == 0 || h > 16383 || w > 16383 {
            return Err(Error(format!("sensor {w}x{h} is outside 1..16383")));
        }
        if let Some((cd, ch, cw)) = self.carry {
            if std::mem::discriminant(&cd) != std::mem::discriminant(&det) || ch != h || cw != w {
                return Err(Error("detector or sensor changed between batches; call reset first".into()));
            }
        }
        let (n, fmt, align) = match input.format {
            Format::Evt3 => ((input.bytes / 2) as i64, 0i32, 2u64),
            Format::Dat => ((input.bytes / 8) as i64, 1i32, 8u64),
        };
        if input.data % align != 0 {
            return Err(Error("input is not aligned to its word size".into()));
        }
        let pol = matches!(det, Detector::Efast);
        let hw = h as u64 * w as u64;
        let kk = if pol { 2 * hw } else { hw };
        let first = self.carry.is_none();
        if first {
            let t0b = self.buf(B_T0, 16)?;
            self.zero(t0b, 16)?;
            let cb = self.buf(B_CARRY, kk * 4)?;
            self.zero(cb, kk * 4)?;
        }
        let nseg = up(n.max(1) as u64, SEG as u64);
        let nblk = up(nseg, TB as u64);
        let ent = self.buf(B_ENT, nseg * 64)?;
        let info = self.buf(B_INFO, 32)?;
        self.zero(info, 32)?;
        let s1 = self.buf(B_S1, nseg * 32)?;
        let agg1 = self.buf(B_AGG1, nblk * 32)?;
        let pre1 = self.buf(B_PRE1, nblk * 32)?;
        let s2 = self.buf(B_S2, nseg * 32)?;
        let agg2 = self.buf(B_AGG2, nblk * 32)?;
        let pre2 = self.buf(B_PRE2, nblk * 32)?;
        self.zero(s2, nseg * 32)?;
        self.zero(agg2, nblk * 32)?;
        self.zero(pre2, nblk * 32)?;
        let ctxb = self.buf(B_CTX, 64)?;
        let c = Ctx { w: input.data, n, nseg: nseg as i64, seg: SEG as i32, fmt, ent, info, h: h as i32, w_: w as i32 };
        d.check((d.htod)(ctxb, &c as *const Ctx as *const c_void, std::mem::size_of::<Ctx>(), self.stream as Ptr), "cuMemcpyHtoDAsync")?;
        d.check((d.sync)(self.stream as Ptr), "cuStreamSynchronize")?;
        let nb64 = nblk as i64;
        if fmt == 0 {
            self.go(self.k.init, (1, 1), 1, 0, &[arg(&ctxb)])?;
            self.go(self.k.p1, (nblk, 1), TB, 0, &[arg(&ctxb), arg(&s1), arg(&agg1)])?;
            self.go(self.k.s1, (1, 1), TB, 0, &[arg(&agg1), arg(&pre1), arg(&nb64)])?;
            self.go(self.k.p2, (nblk, 1), TB, 0, &[arg(&ctxb), arg(&s1), arg(&pre1), arg(&s2), arg(&agg2)])?;
            self.go(self.k.s2, (1, 1), TB, 0, &[arg(&agg2), arg(&pre2), arg(&nb64)])?;
            self.read(info, 32)?;
            let got: Info = std::ptr::read(self.host as *const Info);
            if got.f0 == IMAX && n > 0 {
                return Err(Error("EVT3 input has no time-high word".into()));
            }
            if got.flags & 8 != 0 {
                return Err(Error("EVT3 time-high words go backwards".into()));
            }
        }
        let segcnt = self.buf(B_SEGCNT, nseg * 4)?;
        let segoff = self.buf(B_SEGOFF, nseg * 8)?;
        let total = self.buf(B_TOTAL, 16)?;
        self.go(self.k.cnt, (nblk, 1), TB, 0, &[arg(&ctxb), arg(&s2), arg(&pre2), arg(&segcnt)])?;
        let nseg64 = nseg as i64;
        self.go(self.k.xscan, (1, 1), TB, 0, &[arg(&segcnt), arg(&segoff), arg(&nseg64), arg(&total)])?;
        self.read(total, 8)?;
        let ev = *self.host;
        let flag = self.buf(B_FLAG, ev)?;
        let nc = self.buf(B_NC, 8)?;
        self.zero(nc, 8)?;
        let xyp = self.buf(B_XYP, ev * 4)?;
        let ts = self.buf(B_TS, ev * 8)?;
        if ev == 0 {
            return Ok(CornerRun { events: 0, corners: 0, flags: flag, xyp, times: ts });
        }
        let t32 = self.buf(B_T32, ev * 4)?;
        let bad = self.buf(B_BAD, 8)?;
        self.zero(bad, 8)?;
        self.zero(flag, ev)?;
        self.go(self.k.dec, (nblk, 1), TB, 0, &[arg(&ctxb), arg(&segoff), arg(&xyp), arg(&ts)])?;
        let t0b = self.bufs[B_T0].ptr;
        let has = t0b + 8;
        self.go(self.k.t0, (1, 1), 1, 0, &[arg(&ts), arg(&t0b), arg(&has)])?;
        let n_ev = ev as i64;
        self.go(self.k.rel, (up(ev, 256), 1), 256, 0, &[arg(&ts), arg(&n_ev), arg(&t0b), arg(&t32), arg(&bad)])?;
        self.read(bad, 4)?;
        let b = *(self.host as *const i32);
        if b & 1 != 0 {
            return Err(Error("event times go backwards; the exact sort-free schedule needs nondecreasing times".into()));
        }
        if b & 2 != 0 {
            return Err(Error("event times span more than 2^32 microseconds since the first batch; call reset".into()));
        }
        let rows_cap = (self.budget / (kk * 4)).max(2) - 1;
        let mut cs = CH * 16;
        while up(ev, cs) > rows_cap {
            cs *= 2;
        }
        let s = up(ev, cs);
        let snap = self.buf(B_SNAP, (s + 1) * kk * 4)?;
        self.zero(snap + kk * 4, s * kk * 4)?;
        let carry = self.bufs[B_CARRY].ptr;
        let kk64 = kk as i64;
        self.go(self.k.copy, (up(kk, 256), 1), 256, 0, &[arg(&carry), arg(&snap), arg(&kk64)])?;
        let (cs64, w32, hw64, pol32, s32) = (cs as i64, w as i32, hw as i64, pol as i32, s as i32);
        self.go(self.k.snap, (up(ev, 256), 1), 256, 0, &[arg(&xyp), arg(&t32), arg(&n_ev), arg(&cs64), arg(&w32), arg(&hw64), arg(&pol32), arg(&snap)])?;
        self.go(self.k.pscan, (up(kk, 256), 1), 256, 0, &[arg(&snap), arg(&kk64), arg(&s32)])?;
        let last = snap + s * kk * 4;
        self.go(self.k.copy, (up(kk, 256), 1), 256, 0, &[arg(&last), arg(&carry), arg(&kk64)])?;
        let (sx, sy, r) = if pol { (64u32, 32u32, 4i32) } else { (32u32, 32u32, 5i32) };
        let (ntx, nty) = (up(w as u64, sx as u64) as i32, up(h as u64, sy as u64) as i32);
        let nb = ntx * nty * if pol { 2 } else { 1 };
        let cps = (cs / CH) as i32;
        let nch = s * cs / CH;
        let cnt = self.buf(B_CNT, nch * nb as u64 * 4)?;
        self.zero(cnt, nch * nb as u64 * 4)?;
        let off = self.buf(B_OFF, nch * nb as u64 * 4)?;
        let tot = self.buf(B_TOT, s * nb as u64 * 4)?;
        let soff = self.buf(B_SOFF, s * nb as u64 * 8)?;
        let soff32 = self.buf(B_SOFF32, s * nb as u64 * 4)?;
        let (sx32, sy32) = (sx as i32, sy as i32);
        let shm = nb as u32 * 4;
        self.go(self.k.bcount, (up(ev, CH), 1), 32, shm, &[arg(&xyp), arg(&n_ev), arg(&r), arg(&ntx), arg(&nty), arg(&sx32), arg(&sy32), arg(&pol32), arg(&nb), arg(&cnt)])?;
        let s64 = s as i64;
        self.go(self.k.boff, (up(s * nb as u64, 256), 1), 256, 0, &[arg(&cnt), arg(&off), arg(&s64), arg(&cps), arg(&nb), arg(&tot)])?;
        let ntask = (s * nb as u64) as i64;
        self.go(self.k.xscan, (1, 1), TB, 0, &[arg(&tot), arg(&soff), arg(&ntask), arg(&total)])?;
        self.go(self.k.badd, (up(s * nb as u64, 256), 1), 256, 0, &[arg(&off), arg(&soff), arg(&s64), arg(&cps), arg(&nb), arg(&soff32)])?;
        self.read(total, 8)?;
        let copies = *self.host;
        if copies >= u32::MAX as u64 {
            return Err(Error("batch too large for 32-bit bucket offsets; pass smaller batches".into()));
        }
        let list = self.buf(B_LIST, copies * 4)?;
        self.go(self.k.bscat, (up(ev, CH), 1), 32, shm, &[arg(&xyp), arg(&n_ev), arg(&r), arg(&ntx), arg(&nty), arg(&sx32), arg(&sy32), arg(&pol32), arg(&nb), arg(&off), arg(&list)])?;
        let (h32, grid) = (h as i32, (nb as u64, s));
        match det {
            Detector::Efast => {
                self.go(self.k.efast, grid, 32, 0, &[arg(&xyp), arg(&t32), arg(&list), arg(&soff32), arg(&tot), arg(&h32), arg(&w32), arg(&ntx), arg(&nty), arg(&snap), arg(&flag), arg(&nc)])?;
            }
            Detector::Harris { threshold, scale, time_offset } => {
                self.go(self.k.harris, grid, 32, 0, &[arg(&xyp), arg(&t32), arg(&list), arg(&soff32), arg(&tot), arg(&h32), arg(&w32), arg(&ntx), arg(&nty), arg(&snap), arg(&t0b), arg(&time_offset), arg(&scale), arg(&threshold), arg(&flag), arg(&nc)])?;
            }
        }
        self.read(nc, 4)?;
        let corners = *(self.host as *const u32) as u64;
        self.carry = Some((det, h, w));
        Ok(CornerRun { events: ev, corners, flags: flag, xyp, times: ts })
    }
}

impl CornersGpu {
    pub fn run_host(&mut self, bytes: &[u8], format: Format, height: u32, width: u32, det: Detector) -> Result<CornerRun, Error> {
        let d = driver()?;
        unsafe {
            d.check((d.set_current)(self.ctx), "cuCtxSetCurrent")?;
            let p = self.buf(B_IN, bytes.len() as u64)?;
            if !bytes.is_empty() {
                d.check((d.htod)(p, bytes.as_ptr() as *const c_void, bytes.len(), self.stream as Ptr), "cuMemcpyHtoDAsync")?;
                d.check((d.sync)(self.stream as Ptr), "cuStreamSynchronize")?;
            }
            self.run(&CornerInput { data: p, bytes: bytes.len() as u64, format, height, width }, det, self.stream as u64)
        }
    }

    pub fn download(&self, src: u64, out: &mut [u8]) -> Result<(), Error> {
        if out.is_empty() {
            return Ok(());
        }
        let d = driver()?;
        unsafe {
            d.check((d.set_current)(self.ctx), "cuCtxSetCurrent")?;
            d.check((d.dtoh)(out.as_mut_ptr() as Ptr, src, out.len(), self.stream as Ptr), "cuMemcpyDtoHAsync")?;
            d.check((d.sync)(self.stream as Ptr), "cuStreamSynchronize")
        }
    }
}

impl Drop for CornersGpu {
    fn drop(&mut self) {
        if let Ok(d) = driver() {
            unsafe {
                (d.set_current)(self.ctx);
                (d.sync)(self.stream as Ptr);
                for b in &self.bufs {
                    if b.ptr != 0 {
                        (d.free)(b.ptr);
                    }
                }
                (d.free_host)(self.host as Ptr);
                (d.unload)(self.module);
                (d.release)(self.dev);
            }
        }
    }
}
