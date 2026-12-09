use std::ffi::{c_char, c_int, c_uint, c_void, CString};
use std::fmt;
use std::path::PathBuf;
use std::sync::OnceLock;

use libloading::Library;
use serde::{Deserialize, Serialize};

pub const KERNEL: &str = include_str!("packet.cu");

#[derive(Debug, Clone)]
pub struct Error(pub String);

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

type Ptr = *mut c_void;
type R = c_int;

struct Cuda {
    _lib: Library,
    init: unsafe extern "C" fn(c_uint) -> R,
    device_get: unsafe extern "C" fn(*mut c_int, c_int) -> R,
    attribute: unsafe extern "C" fn(*mut c_int, c_int, c_int) -> R,
    retain: unsafe extern "C" fn(*mut Ptr, c_int) -> R,
    set_current: unsafe extern "C" fn(Ptr) -> R,
    load: unsafe extern "C" fn(*mut Ptr, *const c_void) -> R,
    function: unsafe extern "C" fn(*mut Ptr, Ptr, *const c_char) -> R,
    launch: unsafe extern "C" fn(Ptr, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, Ptr, *mut Ptr, *mut Ptr) -> R,
    alloc: unsafe extern "C" fn(*mut u64, usize) -> R,
    host_alloc: unsafe extern "C" fn(*mut Ptr, usize, c_uint) -> R,
    host_device: unsafe extern "C" fn(*mut u64, Ptr, c_uint) -> R,
    ctx_flags: unsafe extern "C" fn(c_int, c_uint) -> R,
    htod: unsafe extern "C" fn(u64, *const c_void, usize, Ptr) -> R,
    dtoh: unsafe extern "C" fn(Ptr, u64, usize, Ptr) -> R,
    memset32: unsafe extern "C" fn(u64, c_uint, usize, Ptr) -> R,
    stream_create: unsafe extern "C" fn(*mut Ptr, c_uint) -> R,
    sync: unsafe extern "C" fn(Ptr) -> R,
    error_string: unsafe extern "C" fn(R, *mut *const c_char) -> R,
}

unsafe impl Send for Cuda {}
unsafe impl Sync for Cuda {}

struct Nvrtc {
    _lib: Library,
    create: unsafe extern "C" fn(*mut Ptr, *const c_char, *const c_char, c_int, *const *const c_char, *const *const c_char) -> c_int,
    compile: unsafe extern "C" fn(Ptr, c_int, *const *const c_char) -> c_int,
    log_size: unsafe extern "C" fn(Ptr, *mut usize) -> c_int,
    log: unsafe extern "C" fn(Ptr, *mut c_char) -> c_int,
    cubin_size: unsafe extern "C" fn(Ptr, *mut usize) -> c_int,
    cubin: unsafe extern "C" fn(Ptr, *mut c_char) -> c_int,
    ptx_size: unsafe extern "C" fn(Ptr, *mut usize) -> c_int,
    ptx: unsafe extern "C" fn(Ptr, *mut c_char) -> c_int,
    narchs: unsafe extern "C" fn(*mut c_int) -> c_int,
    archs: unsafe extern "C" fn(*mut c_int) -> c_int,
    destroy: unsafe extern "C" fn(*mut Ptr) -> c_int,
}

unsafe impl Send for Nvrtc {}
unsafe impl Sync for Nvrtc {}

macro_rules! sym {
    ($lib:expr, $name:literal) => {
        *$lib.get($name).map_err(|e| Error(format!("{}: {e}", String::from_utf8_lossy(&$name[..$name.len() - 1]))))?
    };
}

fn open(names: &[PathBuf]) -> Result<Library, Error> {
    let mut last = String::new();
    for n in names {
        match unsafe { Library::new(n) } {
            Ok(l) => return Ok(l),
            Err(e) => last = format!("{}: {e}", n.display()),
        }
    }
    Err(Error(format!("none of {} libraries opened; last {last}", names.len())))
}

fn cuda() -> Result<&'static Cuda, Error> {
    static C: OnceLock<Result<Cuda, Error>> = OnceLock::new();
    C.get_or_init(|| unsafe {
        let lib = open(&["libcuda.so.1".into(), "libcuda.so".into()])?;
        let c = Cuda {
            init: sym!(lib, b"cuInit\0"),
            device_get: sym!(lib, b"cuDeviceGet\0"),
            attribute: sym!(lib, b"cuDeviceGetAttribute\0"),
            retain: sym!(lib, b"cuDevicePrimaryCtxRetain\0"),
            set_current: sym!(lib, b"cuCtxSetCurrent\0"),
            load: sym!(lib, b"cuModuleLoadData\0"),
            function: sym!(lib, b"cuModuleGetFunction\0"),
            launch: sym!(lib, b"cuLaunchKernel\0"),
            alloc: sym!(lib, b"cuMemAlloc_v2\0"),
            host_alloc: sym!(lib, b"cuMemHostAlloc\0"),
            host_device: sym!(lib, b"cuMemHostGetDevicePointer_v2\0"),
            ctx_flags: sym!(lib, b"cuDevicePrimaryCtxSetFlags_v2\0"),
            htod: sym!(lib, b"cuMemcpyHtoDAsync_v2\0"),
            dtoh: sym!(lib, b"cuMemcpyDtoHAsync_v2\0"),
            memset32: sym!(lib, b"cuMemsetD32Async\0"),
            stream_create: sym!(lib, b"cuStreamCreate\0"),
            sync: sym!(lib, b"cuStreamSynchronize\0"),
            error_string: sym!(lib, b"cuGetErrorString\0"),
            _lib: lib,
        };
        Ok(c)
    })
    .as_ref()
    .map_err(Clone::clone)
}

fn nvrtc_names() -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = std::env::var_os("OPENEVENT_NVRTC").map(PathBuf::from).into_iter().collect();
    for n in ["libnvrtc.so", "libnvrtc.so.13", "libnvrtc.so.12", "/usr/local/cuda/lib64/libnvrtc.so"] {
        v.push(n.into());
    }
    v
}

fn nvrtc() -> Result<&'static Nvrtc, Error> {
    static N: OnceLock<Result<Nvrtc, Error>> = OnceLock::new();
    N.get_or_init(|| unsafe {
        let lib = open(&nvrtc_names())?;
        let n = Nvrtc {
            create: sym!(lib, b"nvrtcCreateProgram\0"),
            compile: sym!(lib, b"nvrtcCompileProgram\0"),
            log_size: sym!(lib, b"nvrtcGetProgramLogSize\0"),
            log: sym!(lib, b"nvrtcGetProgramLog\0"),
            cubin_size: sym!(lib, b"nvrtcGetCUBINSize\0"),
            cubin: sym!(lib, b"nvrtcGetCUBIN\0"),
            ptx_size: sym!(lib, b"nvrtcGetPTXSize\0"),
            ptx: sym!(lib, b"nvrtcGetPTX\0"),
            narchs: sym!(lib, b"nvrtcGetNumSupportedArchs\0"),
            archs: sym!(lib, b"nvrtcGetSupportedArchs\0"),
            destroy: sym!(lib, b"nvrtcDestroyProgram\0"),
            _lib: lib,
        };
        Ok(n)
    })
    .as_ref()
    .map_err(Clone::clone)
}

fn ck(r: R, what: &str) -> Result<(), Error> {
    if r == 0 {
        return Ok(());
    }
    let mut s: *const c_char = std::ptr::null();
    let msg = match cuda() {
        Ok(c) if unsafe { (c.error_string)(r, &mut s) } == 0 && !s.is_null() => unsafe { std::ffi::CStr::from_ptr(s) }.to_string_lossy().into_owned(),
        _ => format!("code {r}"),
    };
    Err(Error(format!("{what}: {msg}")))
}

fn supported(n: &Nvrtc) -> Vec<i32> {
    unsafe {
        let mut k = 0;
        if (n.narchs)(&mut k) != 0 || k <= 0 {
            return Vec::new();
        }
        let mut v = vec![0; k as usize];
        if (n.archs)(v.as_mut_ptr()) != 0 {
            return Vec::new();
        }
        v
    }
}

fn compile(arch: (i32, i32)) -> Result<Vec<u8>, Error> {
    let n = nvrtc()?;
    let want = arch.0 * 10 + arch.1;
    let have = supported(n);
    let (target, cubin) = if have.contains(&want) { (format!("sm_{want}"), true) } else {
        let best = have.iter().copied().filter(|&a| a <= want).max().ok_or_else(|| Error(format!("NVRTC supports none of the architectures up to sm_{want}: {have:?}")))?;
        (format!("compute_{best}"), false)
    };
    let src = CString::new(KERNEL).unwrap();
    let name = CString::new("packet.cu").unwrap();
    let opts: Vec<CString> = [format!("--gpu-architecture={target}"), "-default-device".into(), "--std=c++17".into()].into_iter().map(|s| CString::new(s).unwrap()).collect();
    let optp: Vec<*const c_char> = opts.iter().map(|s| s.as_ptr()).collect();
    unsafe {
        let mut p: Ptr = std::ptr::null_mut();
        if (n.create)(&mut p, src.as_ptr(), name.as_ptr(), 0, std::ptr::null(), std::ptr::null()) != 0 {
            return Err(Error("nvrtcCreateProgram failed".into()));
        }
        let r = (n.compile)(p, optp.len() as c_int, optp.as_ptr());
        if r != 0 {
            let mut sz = 0usize;
            (n.log_size)(p, &mut sz);
            let mut log = vec![0u8; sz.max(1)];
            (n.log)(p, log.as_mut_ptr() as *mut c_char);
            (n.destroy)(&mut p);
            return Err(Error(format!("NVRTC compile for {target} failed: {}", String::from_utf8_lossy(&log))));
        }
        let mut sz = 0usize;
        let mut bin;
        if cubin {
            (n.cubin_size)(p, &mut sz);
            bin = vec![0u8; sz];
            (n.cubin)(p, bin.as_mut_ptr() as *mut c_char);
        } else {
            (n.ptx_size)(p, &mut sz);
            bin = vec![0u8; sz + 1];
            (n.ptx)(p, bin.as_mut_ptr() as *mut c_char);
        }
        (n.destroy)(&mut p);
        Ok(bin)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Geometry {
    pub width: u32,
    pub height: u32,
    pub bins: u32,
    pub window_us: i64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct PState {
    high: u64,
    low: u32,
    y: u32,
    bx: u32,
    pol: u32,
    valid: u32,
    pad: u32,
    tmax: i64,
    drop: u64,
    events: u64,
}

const SLOT: usize = 64;
const RING: u64 = 4;
const CTL: usize = 40;
const HOST: usize = 72;

pub struct PacketFill {
    ctx: Ptr,
    stream: Ptr,
    k: [Ptr; 3],
    geo: Geometry,
    plane: u64,
    hist: u64,
    state_h: *mut PState,
    host_d: u64,
    state_d: u64,
    start_d: u64,
    slots_d: u64,
    ctl_d: u64,
    par: u64,
    epoch: u32,
    valid: bool,
    raw_h: *mut u8,
    raw_d: u64,
    cap: usize,
    kopen: i64,
    stale: Vec<i64>,
    live_blocks: u32,
    live: bool,
    q_h: *mut PLive,
    q_d: u64,
    lstream: Ptr,
    cstream: Ptr,
}

#[repr(C)]
struct PLive {
    head: u32,
    stop: u32,
    n: i64,
    kopen: i64,
}

unsafe impl Send for PacketFill {}

fn arg<T>(v: &T) -> Ptr {
    v as *const T as Ptr
}

impl PacketFill {
    pub fn new(device: i32, geo: Geometry, max_packet_bytes: usize) -> Result<Self, Error> {
        if geo.bins == 0 || geo.window_us <= 0 || geo.width == 0 || geo.height == 0 {
            return Err(Error(format!("bad geometry {geo:?}")));
        }
        let c = cuda()?;
        unsafe {
            ck((c.init)(0), "cuInit")?;
            let mut dev = 0;
            ck((c.device_get)(&mut dev, device), "cuDeviceGet")?;
            let (mut ma, mut mi) = (0, 0);
            ck((c.attribute)(&mut ma, 75, dev), "compute capability")?;
            ck((c.attribute)(&mut mi, 76, dev), "compute capability")?;
            let _ = (c.ctx_flags)(dev, 1 | 8);
            let mut ctx: Ptr = std::ptr::null_mut();
            ck((c.retain)(&mut ctx, dev), "cuDevicePrimaryCtxRetain")?;
            ck((c.set_current)(ctx), "cuCtxSetCurrent")?;
            let bin = compile((ma, mi))?;
            let mut m: Ptr = std::ptr::null_mut();
            ck((c.load)(&mut m, bin.as_ptr() as *const c_void), "cuModuleLoadData")?;
            let mut k: [Ptr; 3] = [std::ptr::null_mut(); 3];
            for (i, name) in [c"k_pre", c"k_one", c"k_live"].iter().enumerate() {
                ck((c.function)(&mut k[i], m, name.as_ptr()), "kernel lookup")?;
            }
            let mut stream: Ptr = std::ptr::null_mut();
            ck((c.stream_create)(&mut stream, 1), "cuStreamCreate")?;
            let plane = 2 * u64::from(geo.bins) * u64::from(geo.height) * u64::from(geo.width);
            let dalloc = |bytes: usize, what: &str| -> Result<u64, Error> {
                let mut d = 0u64;
                ck((c.alloc)(&mut d, bytes), what)?;
                ck((c.memset32)(d, 0, bytes.div_ceil(4), stream), what)?;
                Ok(d)
            };
            let hist = dalloc((RING * plane * 4) as usize, "tensor")?;
            let state_d = dalloc(2 * std::mem::size_of::<PState>(), "state")?;
            let start_d = dalloc(8, "start")?;
            let slots_d = dalloc((max_packet_bytes / 2 / 1024 + 2) * SLOT, "slots")?;
            let ctl_d = dalloc(CTL, "control")?;
            let neg = -1i64;
            ck((c.htod)(ctl_d + 16, arg(&neg) as *const c_void, 8, stream), "control init")?;
            let mut sh: Ptr = std::ptr::null_mut();
            ck((c.host_alloc)(&mut sh, HOST, 2), "host state")?;
            std::ptr::write_bytes(sh as *mut u8, 0, HOST);
            let state_h = sh as *mut PState;
            (*state_h).tmax = -1;
            let mut host_d = 0u64;
            ck((c.host_device)(&mut host_d, sh, 0), "host state pointer")?;
            let mut rh: Ptr = std::ptr::null_mut();
            ck((c.host_alloc)(&mut rh, max_packet_bytes, 2), "packet host")?;
            let mut raw_d = 0u64;
            ck((c.host_device)(&mut raw_d, rh, 0), "packet pointer")?;
            let mut qh: Ptr = std::ptr::null_mut();
            ck((c.host_alloc)(&mut qh, std::mem::size_of::<PLive>(), 2), "live queue")?;
            std::ptr::write_bytes(qh as *mut u8, 0, std::mem::size_of::<PLive>());
            let mut q_d = 0u64;
            ck((c.host_device)(&mut q_d, qh, 0), "live queue pointer")?;
            let mut lstream: Ptr = std::ptr::null_mut();
            ck((c.stream_create)(&mut lstream, 1), "cuStreamCreate")?;
            let mut cstream: Ptr = std::ptr::null_mut();
            ck((c.stream_create)(&mut cstream, 1), "cuStreamCreate")?;
            ck((c.sync)(stream), "init sync")?;
            Ok(Self { live_blocks: 0, live: false, q_h: qh as *mut PLive, q_d, lstream, cstream, ctx, stream, k, geo, plane, hist, state_h, host_d, state_d, start_d, slots_d, ctl_d, par: 0, epoch: 0, valid: false, raw_h: rh as *mut u8, raw_d, cap: max_packet_bytes, kopen: -1, stale: Vec::new() })
        }
    }

    pub fn push(&mut self, evt3: &[u8]) -> Result<Vec<i64>, Error> {
        let n = evt3.len() & !1;
        if n > self.cap {
            return Err(Error(format!("packet of {n} bytes over the {} byte buffer", self.cap)));
        }
        let c = cuda()?;
        unsafe {
            ck((c.set_current)(self.ctx), "cuCtxSetCurrent")?;
            for k in std::mem::take(&mut self.stale) {
                let s = if ((k - self.kopen) & (RING as i64 - 1)) <= 1 { self.stream } else { ck((c.sync)(self.cstream), "window zero sync")?; self.cstream };
                ck((c.memset32)(self.slot(k), 0, self.plane as usize, s), "window zero")?;
            }
            std::ptr::copy_nonoverlapping(evt3.as_ptr(), self.raw_h, n);
            let words = (n / 2) as i64;
            if self.live {
                ck((c.sync)(self.stream), "window zero sync")?;
                let mut ep = self.epoch.wrapping_add(1).max(1);
                if u64::from(ep & 1) != self.par {
                    ep += 1;
                }
                self.epoch = ep;
                let q = self.q_h;
                std::ptr::write_volatile(&mut (*q).n, words);
                std::ptr::write_volatile(&mut (*q).kopen, self.kopen);
                std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
                std::ptr::write_volatile(&mut (*q).head, ep);
                std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
                let he = (self.state_h as *mut u8).add(56) as *const u32;
                let t0 = std::time::Instant::now();
                let mut spin = 0u32;
                while std::ptr::read_volatile(he) != ep {
                    std::hint::spin_loop();
                    spin = spin.wrapping_add(1);
                    if spin & 0xFFFF == 0 && t0.elapsed() > std::time::Duration::from_secs(2) {
                        return Err(Error(format!("live kernel gave no answer for epoch {ep} in 2 s")));
                    }
                }
                std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
                self.par ^= 1;
                return Ok(self.close_windows());
            }
            let (w, h, b) = (self.geo.width as i32, self.geo.height as i32, self.geo.bins as i32);
            let ps = std::mem::size_of::<PState>() as u64;
            let (sin, sout) = (self.state_d + self.par * ps, self.state_d + (self.par ^ 1) * ps);
            let nb = ((words as u64).div_ceil(1024)).max(1) as c_uint;
            if !self.valid {
                let mut a0 = [arg(&self.raw_d), arg(&words), arg(&sin), arg(&self.start_d)];
                ck((c.launch)(self.k[0], 1, 1, 1, 1, 1, 1, 0, self.stream, a0.as_mut_ptr(), std::ptr::null_mut()), "k_pre")?;
            }
            self.epoch = self.epoch.wrapping_add(1).max(1);
            let vol = 1i32;
            let mut a1 = [arg(&self.raw_d), arg(&words), arg(&self.start_d), arg(&self.slots_d), arg(&self.ctl_d), arg(&sin), arg(&sout), arg(&self.host_d), arg(&self.hist), arg(&w), arg(&h), arg(&b), arg(&self.geo.window_us), arg(&self.kopen), arg(&self.epoch), arg(&vol)];
            ck((c.launch)(self.k[1], nb, 1, 1, 256, 1, 1, 0, self.stream, a1.as_mut_ptr(), std::ptr::null_mut()), "k_one")?;
            ck((c.sync)(self.stream), "packet sync")?;
            self.par ^= 1;
            if !self.valid && self.state().valid != 0 {
                self.valid = true;
                ck((c.memset32)(self.start_d, 0, 2, self.stream), "start reset")?;
                ck((c.sync)(self.stream), "start sync")?;
            }
            if self.valid && self.live_blocks > 0 && !self.live {
                let q = self.q_h;
                std::ptr::write_volatile(&mut (*q).head, self.epoch);
                std::ptr::write_volatile(&mut (*q).stop, 0);
                std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
                let mut a2 = [arg(&self.raw_d), arg(&self.q_d), arg(&self.slots_d), arg(&self.ctl_d), arg(&self.state_d), arg(&self.host_d), arg(&self.hist), arg(&w), arg(&h), arg(&b), arg(&self.geo.window_us), arg(&self.epoch)];
                ck((c.launch)(self.k[2], self.live_blocks, 1, 1, 256, 1, 1, 0, self.lstream, a2.as_mut_ptr(), std::ptr::null_mut()), "k_live")?;
                self.live = true;
            }
        }
        Ok(self.close_windows())
    }

    pub fn set_live(&mut self, blocks: u32) {
        self.live_blocks = blocks;
    }

    pub fn is_live(&self) -> bool {
        self.live
    }

    pub fn stop(&mut self) -> Result<(), Error> {
        if !self.live {
            return Ok(());
        }
        let c = cuda()?;
        unsafe {
            std::ptr::write_volatile(&mut (*self.q_h).stop, 1);
            std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
            ck((c.set_current)(self.ctx), "cuCtxSetCurrent")?;
            ck((c.sync)(self.lstream), "live stop")?;
        }
        self.live = false;
        Ok(())
    }

    fn close_windows(&mut self) -> Vec<i64> {
        let tmax = self.state().tmax;
        let mut closed = Vec::new();
        if tmax >= 0 {
            let win = self.geo.window_us;
            if self.kopen < 0 {
                self.kopen = tmax / win;
                self.stale.push(self.kopen + 1);
            }
            while tmax / win > self.kopen {
                closed.push(self.kopen);
                self.stale.push(self.kopen - 1);
                self.kopen += 1;
            }
        }
        closed
    }

    fn slot(&self, k: i64) -> u64 {
        self.hist + (k & (RING as i64 - 1)) as u64 * self.plane * 4
    }

    fn state(&self) -> PState {
        unsafe { std::ptr::read_volatile(self.state_h) }
    }

    pub fn tensor(&self, window: i64) -> u64 {
        self.slot(window)
    }

    pub fn tensor_len(&self) -> usize {
        self.plane as usize
    }

    pub fn read(&self, window: i64, out: &mut [u32]) -> Result<(), Error> {
        if out.len() != self.plane as usize {
            return Err(Error(format!("read buffer holds {} values, the tensor {}", out.len(), self.plane)));
        }
        let c = cuda()?;
        unsafe {
            ck((c.set_current)(self.ctx), "cuCtxSetCurrent")?;
            ck((c.dtoh)(out.as_mut_ptr() as Ptr, self.slot(window), out.len() * 4, self.stream), "tensor read")?;
            ck((c.sync)(self.stream), "read sync")
        }
    }

    pub fn events(&self) -> u64 {
        self.state().events
    }

    pub fn dropped(&self) -> u64 {
        self.state().drop
    }

    pub fn open_window(&self) -> i64 {
        self.kopen
    }
}

#[derive(Serialize, Deserialize, Clone, Debug, Default, PartialEq)]
pub struct Time {
    pub sec: i32,
    pub nanosec: u32,
}

#[derive(Serialize, Deserialize, Clone, Debug, Default, PartialEq)]
pub struct Header {
    pub stamp: Time,
    pub frame_id: String,
}

#[derive(Serialize, Deserialize, Clone, Debug, Default, PartialEq)]
pub struct EventPacket {
    pub header: Header,
    pub height: u32,
    pub width: u32,
    pub seq: u64,
    pub time_base: u64,
    pub encoding: String,
    pub is_bigendian: bool,
    #[serde(with = "serde_bytes")]
    pub events: Vec<u8>,
}

impl Drop for PacketFill {
    fn drop(&mut self) {
        let _ = self.stop();
    }
}

impl ros2_client::Message for EventPacket {}

fn dbg_err<E: fmt::Debug>(what: &str, x: E) -> Error {
    Error(format!("{what}: {x:?}"))
}

pub struct Subscriber {
    _node: ros2_client::Node,
    sub: ros2_client::Subscription<EventPacket>,
}

impl Subscriber {
    pub fn new(domain: u16, topic: &str, depth: usize) -> Result<Self, Error> {
        use ros2_client::qos::{Durability, History, WhenFull};
        let ctx = ros2_client::Context::with_options(ros2_client::ContextOptions::new().domain_id(domain)).map_err(|x| dbg_err("context", x))?;
        let mut node = ctx.new_node(ros2_client::NodeName::new("/", "openevent_packets").map_err(|x| dbg_err("node name", x))?, ros2_client::NodeOptions::new()).map_err(|x| dbg_err("node", x))?;
        let qos = ros2_client::QosProfile::publisher_default().reliability_reliable(WhenFull::DEFAULT).durability(Durability::Volatile).history(History::KeepLast { depth });
        let name = ros2_client::Name::new("/", topic).map_err(|x| dbg_err("topic name", x))?;
        let t = node.create_topic(&name, ros2_client::MessageTypeName::new("event_camera_msgs", "EventPacket"), &qos).map_err(|x| dbg_err("topic", x))?;
        let sub = node.create_subscription::<EventPacket>(&t, None).map_err(|x| dbg_err("subscription", x))?;
        Ok(Self { _node: node, sub })
    }

    pub fn take(&self) -> Result<Option<EventPacket>, Error> {
        self.sub.take().map(|o| o.map(|(m, _)| m)).map_err(|x| Error(format!("take: {x:?}")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn w(code: u16, v: u16) -> [u8; 2] {
        ((code << 12) | (v & 0xFFF)).to_le_bytes()
    }

    fn stream(words: &[(u16, u16)]) -> Vec<u8> {
        words.iter().flat_map(|&(c, v)| w(c, v)).collect()
    }

    static GPU_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn gpu() -> Option<PacketFill> {
        PacketFill::new(0, Geometry { width: 64, height: 32, bins: 2, window_us: 1000 }, 1 << 16).ok()
    }

    #[test]
    fn push_fills_addr_and_vector_events_and_closes_windows() {
        let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(mut f) = gpu() else { return };
        assert_eq!(f.tensor_len(), 2 * 2 * 32 * 64);
        let a = stream(&[(8, 0), (6, 10), (0, 5), (2, 7 | 1 << 11), (3, 20), (4, 0b101), (5, 0b1)]);
        assert!(f.push(&a).unwrap().is_empty());
        assert_eq!(f.events(), 4);
        let b = stream(&[(6, 600), (0, 6), (2, 9), (6, 0xFFF), (8, 1), (6, 50), (2, 3)]);
        let closed = f.push(&b).unwrap();
        assert_eq!(closed, vec![0, 1, 2, 3]);
        assert_eq!(f.open_window(), 4);
        assert!(f.dropped() >= 1);
        let mut t = vec![0u32; f.tensor_len()];
        f.read(0, &mut t).unwrap();
        let at = |p: usize, bin: usize, y: usize, x: usize| t[((p * 2 + bin) * 32 + y) * 64 + x];
        assert_eq!(at(1, 0, 5, 7), 1);
        assert_eq!(at(0, 0, 5, 20), 1);
        assert_eq!(at(0, 0, 5, 22), 1);
        assert_eq!(at(0, 0, 5, 32), 1);
        assert_eq!(at(0, 1, 6, 9), 1);
        assert_eq!(t.iter().map(|&v| u64::from(v)).sum::<u64>(), 5);
        assert!(f.tensor(0) != f.tensor(1));
    }

    #[test]
    fn live_kernel_matches_launch_per_packet_and_stops() {
        let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (Some(mut a), Some(mut b)) = (gpu(), gpu()) else { return };
        b.set_live(2);
        let mut pk = vec![stream(&[(8, 0), (6, 10), (0, 5), (2, 7)])];
        for i in 1..40u16 {
            let mut v = vec![(6, (i * 97) & 0xFFF), (0, i % 32), (2, i % 64), (3, i % 40), (4, 0b1011)];
            if i % 13 == 0 {
                v.insert(0, (8, i / 13));
            }
            pk.push(stream(&v));
        }
        for p in &pk {
            assert_eq!(a.push(p).unwrap(), b.push(p).unwrap());
        }
        assert!(b.is_live());
        assert_eq!(a.events(), b.events());
        assert_eq!(a.dropped(), b.dropped());
        let k = a.open_window();
        let (mut ta, mut tb) = (vec![0u32; a.tensor_len()], vec![0u32; b.tensor_len()]);
        a.read(k, &mut ta).unwrap();
        b.read(k, &mut tb).unwrap();
        assert_eq!(ta, tb);
        b.stop().unwrap();
        assert!(!b.is_live());
    }

    #[test]
    fn push_refuses_oversized_packet() {
        let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(mut f) = gpu() else { return };
        assert!(f.push(&vec![0u8; 1 << 17]).is_err());
        let mut small = vec![0u32; 3];
        assert!(f.read(0, &mut small).is_err());
    }

    #[test]
    fn new_refuses_empty_geometry() {
        assert!(PacketFill::new(0, Geometry { width: 0, height: 1, bins: 1, window_us: 1 }, 16).is_err());
    }

    #[test]
    fn subscriber_opens_on_a_private_domain() {
        let s = Subscriber::new(201, "openevent_test", 10).unwrap();
        assert!(s.take().unwrap().is_none());
    }

    #[test]
    fn event_packet_round_trips_through_cdr() {
        let m = EventPacket { header: Header { stamp: Time { sec: 3, nanosec: 9 }, frame_id: "cam".into() }, height: 720, width: 1280, seq: 7, time_base: 0, encoding: "evt3".into(), is_bigendian: false, events: vec![1, 2, 3, 4, 5] };
        let b = cdr_encoding::to_vec::<_, byteorder::LittleEndian>(&m).unwrap();
        let (back, _) = cdr_encoding::from_bytes::<EventPacket, byteorder::LittleEndian>(&b).unwrap();
        assert_eq!(back, m);
    }
}
