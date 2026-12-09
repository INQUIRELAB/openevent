use std::ffi::{c_int, c_uint, c_void, CString};
use std::path::PathBuf;
use std::sync::OnceLock;

use libloading::Library;

use crate::cuda::{self, driver, Ptr};
use crate::Error;

pub(crate) const SRC: &str = concat!(include_str!("live.cu"), "\n", include_str!("stem.cu"));
const PTX: &str = include_str!("live.ptx");
const TB: u32 = crate::TB;
pub const MAXW: usize = 8;

type R = c_int;

struct Ext {
    _lib: Library,
    htod: unsafe extern "C" fn(u64, *const c_void, usize, Ptr) -> R,
    stream_create: unsafe extern "C" fn(*mut Ptr, c_uint, c_int) -> R,
    prio_range: unsafe extern "C" fn(*mut c_int, *mut c_int) -> R,
    event_create: unsafe extern "C" fn(*mut Ptr, c_uint) -> R,
    event_record: unsafe extern "C" fn(Ptr, Ptr) -> R,
    event_sync: unsafe extern "C" fn(Ptr) -> R,
    host_alloc: unsafe extern "C" fn(*mut Ptr, usize, c_uint) -> R,
    host_dev: unsafe extern "C" fn(*mut u64, Ptr, c_uint) -> R,
    elapsed: unsafe extern "C" fn(*mut f32, Ptr, Ptr) -> R,
    memset32: unsafe extern "C" fn(u64, c_uint, usize, Ptr) -> R,
    query: unsafe extern "C" fn(Ptr) -> R,
}

unsafe impl Send for Ext {}
unsafe impl Sync for Ext {}

fn ext() -> Result<&'static Ext, Error> {
    static E: OnceLock<Result<Ext, Error>> = OnceLock::new();
    E.get_or_init(|| {
        let names: &[&str] = if cfg!(windows) { &["nvcuda.dll"] } else { &["libcuda.so.1", "libcuda.so"] };
        let mut last = String::from("no candidates");
        for n in names {
            match unsafe { Library::new(n) } {
                Ok(lib) => unsafe {
                    let g = |s: &[u8]| -> Result<*const c_void, Error> {
                        lib.get::<*const c_void>(s).map(|p| *p).map_err(|e| Error(format!("symbol {}: {e}", String::from_utf8_lossy(&s[..s.len() - 1]))))
                    };
                    return Ok(Ext {
                        htod: std::mem::transmute(g(b"cuMemcpyHtoDAsync_v2\0")?),
                        stream_create: std::mem::transmute(g(b"cuStreamCreateWithPriority\0")?),
                        prio_range: std::mem::transmute(g(b"cuCtxGetStreamPriorityRange\0")?),
                        event_create: std::mem::transmute(g(b"cuEventCreate\0")?),
                        event_record: std::mem::transmute(g(b"cuEventRecord\0")?),
                        event_sync: std::mem::transmute(g(b"cuEventSynchronize\0")?),
                        host_alloc: std::mem::transmute(g(b"cuMemHostAlloc\0")?),
                        host_dev: std::mem::transmute(g(b"cuMemHostGetDevicePointer_v2\0")?),
                        elapsed: std::mem::transmute(g(b"cuEventElapsedTime\0")?),
                        memset32: std::mem::transmute(g(b"cuMemsetD32Async\0")?),
                        query: std::mem::transmute(g(b"cuEventQuery\0")?),
                        _lib: lib,
                    });
                },
                Err(e) => last = format!("{n}: {e}"),
            }
        }
        Err(Error(last))
    })
    .as_ref()
    .map_err(Clone::clone)
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Job {
    w: u64,
    m: u64,
    a: u64,
    n: i32,
    nv: i32,
    nseg: i32,
    seg: i32,
    emit: i32,
    bins: i32,
    h: i32,
    wd: i32,
    ds2: i32,
    grp: i32,
    bw: i64,
    cin: u64,
    cout: u64,
    cnt: u64,
    cnt2: u64,
    info: u64,
    stats: u64,
    q: u64,
    qn: u64,
    qn2: u64,
    qcap: u32,
    qpad: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct StemArgs {
    wq: u64,
    st: [u64; MAXW],
    f: i32,
    oh: i32,
    ow: i32,
    k: i32,
    s: i32,
    p: i32,
}

pub struct StemSpec {
    pub filters: usize,
    pub kernel: usize,
    pub stride: usize,
    pub pad: usize,
    pub out_h: usize,
    pub out_w: usize,
}

struct StemState {
    spec: StemSpec,
    wq: u64,
    acc: Vec<u64>,
    q: u64,
    qn: u64,
    qcap: u32,
    scale: i32,
    grid: u32,
}

pub fn stem_fixed(half_bits: &[u16], filters: usize, taps: usize) -> Result<(Vec<i64>, i32), Error> {
    if half_bits.len() != filters * taps {
        return Err(Error(format!("{} weights for {filters} filters of {taps} taps", half_bits.len())));
    }
    let mut out = vec![0i64; half_bits.len()];
    for f in 0..filters {
        for t in 0..taps {
            let h = half_bits[f * taps + t];
            let (e, m) = ((h >> 10) & 31, i64::from(h & 1023));
            if e == 31 {
                return Err(Error(format!("filter {f} tap {t} is not finite")));
            }
            let mag = if e == 0 { m } else { (m | 1024) << (e - 1) };
            out[t * filters + f] = if h & 0x8000 != 0 { -mag } else { mag };
        }
    }
    Ok((out, 24))
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Wins {
    lo: [i64; MAXW],
    s: [i64; MAXW],
    e: [i64; MAXW],
    buf: [u64; MAXW],
    fl: [u64; MAXW],
    n: i32,
    pad: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Tiles {
    ticket: u64,
    f1: u64,
    f2: u64,
    a1: u64,
    i1: u64,
    af: u64,
    inf: u64,
    a2: u64,
    i2: u64,
    base: u32,
    seq: u32,
}

const MAXT: u64 = 1 << 16;

#[derive(Clone, Copy, Debug)]
pub struct Win {
    pub lo: i64,
    pub s: i64,
    pub e: i64,
    pub buf: Option<usize>,
}

pub struct Geometry {
    pub bins: i32,
    pub h: i32,
    pub w: i32,
    pub ds2: bool,
    pub bin_us: i64,
    pub seg: u64,
    pub group: bool,
    pub fuse_words: u64,
    pub fuse_seg: u64,
    pub spin: u8,
}

pub struct Zeroer {
    ctx: Ptr,
    stream: Ptr,
    cnts: Vec<u64>,
    floats: usize,
}

unsafe impl Send for Zeroer {}

impl Zeroer {
    pub fn zero(&self, buf: usize, fl: u64) -> Result<(), Error> {
        let (d, x) = (driver()?, ext()?);
        unsafe {
            d.check((d.set_current)(self.ctx), "cuCtxSetCurrent")?;
            d.check((x.memset32)(self.cnts[buf], 0, self.floats / 2, self.stream), "cuMemsetD32Async counts")?;
            if fl != 0 {
                d.check((x.memset32)(fl, 0, self.floats, self.stream), "cuMemsetD32Async floats")?;
            }
            d.check((d.sync)(self.stream), "cuStreamSynchronize")
        }
    }

    pub fn read(&self, host: *mut c_void, dev: u64, bytes: usize) -> Result<(), Error> {
        let d = driver()?;
        unsafe {
            d.check((d.set_current)(self.ctx), "cuCtxSetCurrent")?;
            d.check((d.dtoh)(host, dev, bytes, self.stream), "cuMemcpyDtoHAsync")?;
            d.check((d.sync)(self.stream), "cuStreamSynchronize")
        }
    }
}

pub struct LiveFill {
    ctx: Ptr,
    k: [Ptr; 10],
    stream: Ptr,
    ev: Ptr,
    ring_h: *mut u8,
    ring_d: u64,
    rbytes: u64,
    copy: bool,
    copied: u64,
    cnts: Vec<u64>,
    floats: usize,
    carry: u64,
    par: u64,
    scratch: [u64; 6],
    cnt: u64,
    info: u64,
    stats: u64,
    host: *mut u64,
    geo: Geometry,
    fl: Vec<u64>,
    tiles: Tiles,
    pub fused: u64,
    pub jobs: u64,
    pub words: u64,
    pub prio: (i32, i32),
    pub resets: u64,
    prof: Vec<Ptr>,
    pub kms: [f64; 9],
    stem: Option<StemState>,
    sms: i32,
}

unsafe impl Send for LiveFill {}

fn arg<T>(v: &T) -> Ptr {
    v as *const T as Ptr
}

impl LiveFill {
    pub fn new(device: i32, nvrtc: &[PathBuf], ring_bytes: usize, copy: Option<bool>, nbuf: usize, geo: Geometry) -> Result<Self, Error> {
        let d = driver()?;
        let x = ext()?;
        if !ring_bytes.is_power_of_two() {
            return Err(Error(format!("the ring holds {ring_bytes} bytes, not a power of two")));
        }
        unsafe {
            let mut dev: c_int = 0;
            d.check((d.device_get)(&mut dev, device), "cuDeviceGet")?;
            let (mut major, mut minor, mut integrated) = (0, 0, 0);
            d.check((d.attribute)(&mut major, 75, dev), "compute capability")?;
            d.check((d.attribute)(&mut minor, 76, dev), "compute capability")?;
            d.check((d.attribute)(&mut integrated, 18, dev), "integrated")?;
            let mut sms = 0;
            d.check((d.attribute)(&mut sms, 16, dev), "multiprocessor count")?;
            let img = cuda::image((major, minor), nvrtc, SRC, PTX)?;
            let mut ctx: Ptr = std::ptr::null_mut();
            d.check((d.retain)(&mut ctx, dev), "cuDevicePrimaryCtxRetain")?;
            d.check((d.set_current)(ctx), "cuCtxSetCurrent")?;
            let mut module: Ptr = std::ptr::null_mut();
            d.check((d.load)(&mut module, img.as_ptr() as *const c_void), "cuModuleLoadData")?;
            let mut k = [std::ptr::null_mut(); 10];
            for (slot, name) in k.iter_mut().zip(["k_init", "k_p1", "k_s1", "k_p2", "k_s2", "k_fill", "k_pub", "k_one", "k_stem", "k_stem_pub"]) {
                let c = CString::new(name).unwrap();
                d.check((d.function)(slot, module, c.as_ptr()), name)?;
            }
            let (mut least, mut greatest) = (0, 0);
            d.check((x.prio_range)(&mut least, &mut greatest), "cuCtxGetStreamPriorityRange")?;
            let mut stream: Ptr = std::ptr::null_mut();
            d.check((x.stream_create)(&mut stream, 1, least), "cuStreamCreateWithPriority")?;
            let mut ev: Ptr = std::ptr::null_mut();
            d.check((x.event_create)(&mut ev, 3), "cuEventCreate")?;
            let copy = copy.unwrap_or(integrated == 0);
            let mut rh: Ptr = std::ptr::null_mut();
            d.check((x.host_alloc)(&mut rh, ring_bytes, 3), "cuMemHostAlloc ring")?;
            let ring_d = if copy {
                let mut p = 0u64;
                d.check((d.alloc)(&mut p, ring_bytes), "cuMemAlloc ring")?;
                p
            } else {
                let mut p = 0u64;
                d.check((x.host_dev)(&mut p, rh, 0), "cuMemHostGetDevicePointer ring")?;
                p
            };
            let floats = 2 * geo.bins as usize * geo.h as usize * geo.w as usize;
            let mut cnts = Vec::with_capacity(nbuf);
            for _ in 0..nbuf {
                let mut p = 0u64;
                d.check((d.alloc)(&mut p, floats * 2), "cuMemAlloc counts")?;
                d.check((d.memset)(p, 0, floats * 2, stream), "cuMemsetD8Async")?;
                cnts.push(p);
            }
            let words = ring_bytes as u64 / 2;
            if geo.seg == 0 {
                return Err(Error("the segment length is 0".into()));
            }
            let segs = words.div_ceil(geo.seg) + 1;
            let blocks = segs.div_ceil(TB as u64) + 1;
            let sizes = [segs * 16, blocks * 16, blocks * 16, segs * 16, blocks * 16, blocks * 16];
            let mut scratch = [0u64; 6];
            for (s, n) in scratch.iter_mut().zip(sizes) {
                d.check((d.alloc)(s, n as usize), "cuMemAlloc scratch")?;
            }
            let mut small = [0u64; 4];
            for (s, n) in small.iter_mut().zip([128usize, MAXW * 16, 64, 64]) {
                d.check((d.alloc)(s, n), "cuMemAlloc")?;
                d.check((d.memset)(*s, 0, n, stream), "cuMemsetD8Async")?;
            }
            let mut tl = [0u64; 9];
            for (s, n) in tl.iter_mut().zip([4u64, 4, 4, 16, 16, 4, 4, 16, 16]) {
                d.check((d.alloc)(s, (n * MAXT) as usize), "cuMemAlloc tiles")?;
                d.check((d.memset)(*s, 0, (n * MAXT) as usize, stream), "cuMemsetD8Async")?;
            }
            let tiles = Tiles { ticket: tl[0], f1: tl[1], f2: tl[2], a1: tl[3], i1: tl[4], af: tl[5], inf: tl[6], a2: tl[7], i2: tl[8], base: 0, seq: 0 };
            let mut host: Ptr = std::ptr::null_mut();
            d.check((d.alloc_host)(&mut host, 8 * (MAXW + 2) + 64), "cuMemAllocHost")?;
            let mut prof = Vec::new();
            if std::env::var("LIVE_GPU_PROF").is_ok_and(|v| v == "1") {
                for _ in 0..11 {
                    let mut e: Ptr = std::ptr::null_mut();
                    d.check((x.event_create)(&mut e, 0), "cuEventCreate")?;
                    prof.push(e);
                }
            }
            d.check((d.sync)(stream), "cuStreamSynchronize")?;
            Ok(LiveFill {
                ctx,
                k,
                stream,
                ev,
                ring_h: rh as *mut u8,
                ring_d,
                rbytes: ring_bytes as u64,
                copy,
                copied: 0,
                cnts,
                floats,
                carry: small[0],
                par: 0,
                scratch,
                cnt: small[1],
                info: small[2],
                stats: small[3],
                host: host as *mut u64,
                fl: vec![0; nbuf],
                geo,
                tiles,
                fused: 0,
                jobs: 0,
                words: 0,
                prio: (least, greatest),
                resets: 0,
                prof,
                kms: [0.0; 9],
                stem: None,
                sms,
            })
        }
    }

    pub fn enable_stem(&mut self, half_weights: &[u16], spec: StemSpec, max_accepted: u32) -> Result<(), Error> {
        let taps = 2 * self.geo.bins as usize * spec.kernel * spec.kernel;
        let (wq, scale) = stem_fixed(half_weights, spec.filters, taps)?;
        let d = driver()?;
        unsafe {
            d.check((d.set_current)(self.ctx), "cuCtxSetCurrent")?;
            let mut wd = 0u64;
            d.check((d.alloc)(&mut wd, wq.len() * 8), "cuMemAlloc stem weights")?;
            d.check((ext()?.htod)(wd, wq.as_ptr() as *const c_void, wq.len() * 8, self.stream), "cuMemcpyHtoDAsync stem weights")?;
            let n = spec.out_h * spec.out_w * spec.filters * 8;
            let mut acc = Vec::new();
            for _ in 0..self.cnts.len() {
                let mut p = 0u64;
                d.check((d.alloc)(&mut p, n), "cuMemAlloc stem sums")?;
                d.check((d.memset)(p, 0, n, self.stream), "cuMemsetD8Async")?;
                acc.push(p);
            }
            let (mut q, mut qn) = (0u64, 0u64);
            d.check((d.alloc)(&mut q, max_accepted as usize * 4), "cuMemAlloc stem queue")?;
            d.check((d.alloc)(&mut qn, 16), "cuMemAlloc stem queue length")?;
            d.check((d.memset)(qn, 0, 16, self.stream), "cuMemsetD8Async")?;
            d.check((d.sync)(self.stream), "cuStreamSynchronize")?;
            self.stem = Some(StemState { spec, wq: wd, acc, q, qn, qcap: max_accepted, scale, grid: (self.sms.max(1) as u32) * 16 });
        }
        Ok(())
    }

    pub fn stem_publish(&mut self, buf: usize, dst: u64) -> Result<(), Error> {
        let d = driver()?;
        let Some(s) = &self.stem else { return Err(Error("the stem is not enabled".into())) };
        let (acc, n, f, sc) = (s.acc[buf], (s.spec.out_h * s.spec.out_w * s.spec.filters) as i64, s.spec.filters as i32, s.scale);
        let zero = 0u64;
        unsafe {
            d.check((d.set_current)(self.ctx), "cuCtxSetCurrent")?;
            let grid = (n as u64).div_ceil(TB as u64 * 8).clamp(1, 4096) as u32;
            self.launch(9, grid, &mut [arg(&acc), arg(&dst), arg(&zero), arg(&n), arg(&f), arg(&sc)])?;
            self.wait(self.geo.spin >= 1)
        }
    }

    pub fn stem_accepted(&mut self) -> Result<u64, Error> {
        let (d, x) = (driver()?, ext()?);
        let Some(s) = &self.stem else { return Ok(0) };
        unsafe {
            d.check((d.set_current)(self.ctx), "cuCtxSetCurrent")?;
            d.check((d.dtoh)(self.host.add(MAXW) as Ptr, s.qn + 4 * (self.par ^ 1), 4, self.stream), "cuMemcpyDtoHAsync")?;
            d.check((x.event_record)(self.ev, self.stream), "cuEventRecord")?;
            d.check((x.event_sync)(self.ev), "cuEventSynchronize")?;
            Ok(u64::from(*(self.host.add(MAXW) as *const u32)))
        }
    }

    pub fn ring(&self) -> (*mut u8, usize) {
        (self.ring_h, self.rbytes as usize)
    }

    pub fn copies(&self) -> bool {
        self.copy
    }

    pub fn floats(&self) -> usize {
        self.floats
    }

    pub fn set_inputs(&mut self, fl: Vec<u64>) {
        self.fl = fl;
    }

    pub fn alloc_device(&self, bytes: usize) -> Result<u64, Error> {
        let d = driver()?;
        unsafe {
            d.check((d.set_current)(self.ctx), "cuCtxSetCurrent")?;
            let mut p = 0u64;
            d.check((d.alloc)(&mut p, bytes), "cuMemAlloc input")?;
            d.check((d.memset)(p, 0, bytes, self.stream), "cuMemsetD8Async")?;
            d.check((d.sync)(self.stream), "cuStreamSynchronize")?;
            Ok(p)
        }
    }

    pub fn zeroer(&self) -> Result<Zeroer, Error> {
        let (d, x) = (driver()?, ext()?);
        unsafe {
            d.check((d.set_current)(self.ctx), "cuCtxSetCurrent")?;
            let mut stream: Ptr = std::ptr::null_mut();
            d.check((x.stream_create)(&mut stream, 1, self.prio.0), "cuStreamCreateWithPriority")?;
            Ok(Zeroer { ctx: self.ctx, stream, cnts: self.cnts.clone(), floats: self.floats })
        }
    }

    unsafe fn wait(&self, spin: bool) -> Result<(), Error> {
        let (d, x) = (driver()?, ext()?);
        d.check((x.event_record)(self.ev, self.stream), "cuEventRecord")?;
        if !spin {
            return d.check((x.event_sync)(self.ev), "cuEventSynchronize");
        }
        loop {
            match (x.query)(self.ev) {
                600 => std::hint::spin_loop(),
                r => return d.check(r, "cuEventQuery"),
            }
        }
    }

    pub fn alloc_mapped(&self, bytes: usize) -> Result<*mut c_void, Error> {
        let (d, x) = (driver()?, ext()?);
        unsafe {
            d.check((d.set_current)(self.ctx), "cuCtxSetCurrent")?;
            let mut p: Ptr = std::ptr::null_mut();
            d.check((x.host_alloc)(&mut p, bytes, 3), "cuMemHostAlloc")?;
            std::ptr::write_bytes(p as *mut u8, 0, bytes);
            Ok(p)
        }
    }

    pub fn device_ptr(&self, host: *mut c_void) -> Result<u64, Error> {
        let (d, x) = (driver()?, ext()?);
        unsafe {
            d.check((d.set_current)(self.ctx), "cuCtxSetCurrent")?;
            let mut p = 0u64;
            d.check((x.host_dev)(&mut p, host, 0), "cuMemHostGetDevicePointer")?;
            Ok(p)
        }
    }

    unsafe fn launch(&self, f: usize, grid: u32, args: &mut [Ptr]) -> Result<(), Error> {
        let d = driver()?;
        d.check((d.launch)(self.k[f], grid.max(1), 1, 1, TB, 1, 1, 0, self.stream, args.as_mut_ptr(), std::ptr::null_mut()), "cuLaunchKernel")
    }

    unsafe fn mark(&self, i: usize) -> Result<(), Error> {
        match self.prof.get(i) {
            Some(&e) => driver()?.check((ext()?.event_record)(e, self.stream), "cuEventRecord"),
            None => Ok(()),
        }
    }

    unsafe fn tally(&mut self, from: usize, to: usize, slot: usize) -> Result<(), Error> {
        if self.prof.is_empty() {
            return Ok(());
        }
        let x = ext()?;
        for i in from..to {
            let mut ms = 0f32;
            driver()?.check((x.elapsed)(&mut ms, self.prof[i], self.prof[i + 1]), "cuEventElapsedTime")?;
            self.kms[slot + i - from] += f64::from(ms);
        }
        Ok(())
    }

    unsafe fn upload(&mut self, v: u64) -> Result<(), Error> {
        if !self.copy || v <= self.copied {
            self.copied = self.copied.max(v);
            return Ok(());
        }
        let (d, x) = (driver()?, ext()?);
        let mut at = self.copied * 2;
        let end = v * 2;
        while at < end {
            let pos = at & (self.rbytes - 1);
            let len = (end - at).min(self.rbytes - pos);
            d.check((x.htod)(self.ring_d + pos, self.ring_h.add(pos as usize) as *const c_void, len as usize, self.stream), "cuMemcpyHtoDAsync")?;
            at += len;
        }
        self.copied = v;
        Ok(())
    }

    pub fn run(&mut self, a: u64, b: u64, v: u64, emit: bool, wins: &[Win], reset: Option<(i64, i32)>, close: bool) -> Result<[u64; MAXW], Error> {
        if wins.len() > MAXW {
            return Err(Error(format!("{} windows in one job, at most {MAXW}", wins.len())));
        }
        if v < b || b < a || v - a > self.rbytes / 2 {
            return Err(Error(format!("job words {a}..{b} visible {v} do not fit the ring")));
        }
        let (d, x) = (driver()?, ext()?);
        unsafe {
            d.check((d.set_current)(self.ctx), "cuCtxSetCurrent")?;
            self.mark(0)?;
            self.upload(v)?;
            let n = b - a;
            if n == 0 {
                return Ok([0; MAXW]);
            }
            if let Some((loops, hv)) = reset {
                let slot = self.host.add(MAXW + 2);
                *(slot as *mut i64) = loops;
                let f = slot.add(1) as *mut i32;
                for (i, x) in [1, hv, -1, 0, 0, 0, 0, 0, 0, 0].into_iter().enumerate() {
                    *f.add(i) = x;
                }
                d.check((x.htod)(self.carry + 64 * self.par, slot as *const c_void, 48, self.stream), "cuMemcpyHtoDAsync carry")?;
                self.resets += 1;
            }
            let fuse = n <= self.geo.fuse_words && self.geo.fuse_seg > 0 && n.div_ceil(self.geo.fuse_seg).div_ceil(TB as u64) <= MAXT;
            let seg = if fuse { self.geo.fuse_seg } else { self.geo.seg };
            let nseg = n.div_ceil(seg);
            let nb = nseg.div_ceil(TB as u64) as u32;
            let slot = self.cnt + 8 * MAXW as u64 * self.par;
            let job = Job {
                w: self.ring_d,
                m: self.rbytes / 2 - 1,
                a,
                n: n as i32,
                nv: (v - a) as i32,
                nseg: nseg as i32,
                seg: seg as i32,
                emit: i32::from(emit),
                bins: self.geo.bins,
                h: self.geo.h,
                wd: self.geo.w,
                ds2: i32::from(self.geo.ds2),
                grp: i32::from(self.geo.group),
                bw: self.geo.bin_us,
                cin: self.carry + 64 * self.par,
                cout: self.carry + 64 * (self.par ^ 1),
                cnt: slot,
                cnt2: self.cnt + 8 * MAXW as u64 * (self.par ^ 1),
                info: self.info,
                stats: self.stats,
                q: self.stem.as_ref().map_or(0, |s| s.q),
                qn: self.stem.as_ref().map_or(0, |s| s.qn + 4 * self.par),
                qn2: self.stem.as_ref().map_or(0, |s| s.qn + 4 * (self.par ^ 1)),
                qcap: self.stem.as_ref().map_or(0, |s| s.qcap),
                qpad: 0,
            };
            let mut ws = Wins { lo: [0; MAXW], s: [0; MAXW], e: [0; MAXW], buf: [0; MAXW], fl: [0; MAXW], n: wins.len() as i32, pad: 0 };
            for (i, w) in wins.iter().enumerate() {
                ws.lo[i] = w.lo;
                ws.s[i] = w.s;
                ws.e[i] = w.e;
                ws.buf[i] = w.buf.map_or(0, |b| self.cnts[b]);
                ws.fl[i] = w.buf.map_or(0, |b| self.fl[b]);
            }
            let [s1, agg1, pre1, s2, agg2, pre2] = self.scratch;
            let nbi = nb as i32;
            if fuse {
                self.tiles.seq = if self.tiles.seq >= (1 << 30) - 1 { 1 } else { self.tiles.seq + 1 };
                let t = self.tiles;
                for i in 1..7 {
                    self.mark(i)?;
                }
                self.launch(7, nb, &mut [arg(&job), arg(&ws), arg(&t)])?;
                self.tiles.base = self.tiles.base.wrapping_add(nb.max(1));
                self.fused += 1;
            } else {
                self.mark(1)?;
                self.launch(0, 1, &mut [arg(&job)])?;
                self.mark(2)?;
                self.launch(1, nb, &mut [arg(&job), arg(&s1), arg(&agg1)])?;
                self.mark(3)?;
                self.launch(2, 1, &mut [arg(&agg1), arg(&pre1), arg(&nbi)])?;
                self.mark(4)?;
                self.launch(3, nb, &mut [arg(&job), arg(&s1), arg(&pre1), arg(&s2), arg(&agg2)])?;
                self.mark(5)?;
                self.launch(4, 1, &mut [arg(&agg2), arg(&pre2), arg(&nbi)])?;
                self.mark(6)?;
                self.launch(5, nb, &mut [arg(&job), arg(&ws), arg(&s1), arg(&pre1), arg(&s2), arg(&pre2)])?;
            }
            if let Some(s) = &self.stem {
                let mut sa = StemArgs { wq: s.wq, st: [0; MAXW], f: s.spec.filters as i32, oh: s.spec.out_h as i32, ow: s.spec.out_w as i32, k: s.spec.kernel as i32, s: s.spec.stride as i32, p: s.spec.pad as i32 };
                for (i, w) in wins.iter().enumerate() {
                    sa.st[i] = w.buf.map_or(0, |b| s.acc[b]);
                }
                let (q, qn, qcap) = (job.q, job.qn, job.qcap);
                d.check((d.launch)(self.k[8], s.grid, 1, 1, 256, 1, 1, 0, self.stream, [arg(&q), arg(&qn), arg(&qcap), arg(&sa)].as_mut_ptr(), std::ptr::null_mut()), "cuLaunchKernel k_stem")?;
            }
            self.mark(7)?;
            d.check((d.dtoh)(self.host as Ptr, slot, 8 * MAXW, self.stream), "cuMemcpyDtoHAsync")?;
            self.mark(8)?;
            self.wait(self.geo.spin >= 2 || (close && self.geo.spin >= 1))?;
            self.tally(0, 8, 0)?;
            self.par ^= 1;
            self.jobs += 1;
            self.words += n;
            let mut out = [0u64; MAXW];
            out.copy_from_slice(std::slice::from_raw_parts(self.host, MAXW));
            Ok(out)
        }
    }

    pub fn publish(&mut self, buf: usize, dst: u64) -> Result<(), Error> {
        let d = driver()?;
        unsafe {
            d.check((d.set_current)(self.ctx), "cuCtxSetCurrent")?;
            let src = self.cnts[buf];
            let n4 = (self.floats / 4) as i64;
            let grid = (n4 as u64).div_ceil(TB as u64 * 4).min(4096) as u32;
            self.mark(9)?;
            self.launch(6, grid, &mut [arg(&src), arg(&dst), arg(&n4)])?;
            self.mark(10)?;
            self.wait(self.geo.spin >= 1)?;
            self.tally(9, 10, 8)
        }
    }

    pub fn stats(&mut self) -> Result<(u64, u64), Error> {
        let (d, x) = (driver()?, ext()?);
        unsafe {
            d.check((d.set_current)(self.ctx), "cuCtxSetCurrent")?;
            d.check((d.dtoh)(self.host.add(MAXW) as Ptr, self.stats, 16, self.stream), "cuMemcpyDtoHAsync")?;
            d.check((x.event_record)(self.ev, self.stream), "cuEventRecord")?;
            d.check((x.event_sync)(self.ev), "cuEventSynchronize")?;
            Ok((*self.host.add(MAXW), *self.host.add(MAXW + 1)))
        }
    }
}

#[cfg(test)]
mod stem_tests {
    use super::stem_fixed;

    #[test]
    fn stem_fixed_is_exact_and_filter_last() {
        let vals = [0x3C00u16, 0xBC00, 0x0001, 0x7BFF, 0x8001, 0x3555];
        let (q, sc) = stem_fixed(&vals, 2, 3).unwrap();
        assert_eq!(sc, 24);
        let want = [1.0f64, -1.0, 2f64.powi(-24), 65504.0, -(2f64.powi(-24)), 0.333_251_953_125];
        for f in 0..2 {
            for t in 0..3 {
                assert_eq!(q[t * 2 + f] as f64 / 2f64.powi(24), want[f * 3 + t]);
            }
        }
        assert!(stem_fixed(&[0x7C00], 1, 1).is_err());
        assert!(stem_fixed(&vals, 2, 2).is_err());
    }
}
