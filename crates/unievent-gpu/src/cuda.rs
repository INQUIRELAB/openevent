use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use libloading::Library;

use crate::Error;

pub(crate) type Ptr = *mut c_void;
type R = c_int;

unsafe fn get<T: Copy>(lib: &Library, name: &[u8]) -> Result<T, Error> {
    lib.get::<T>(name)
        .map(|s| *s)
        .map_err(|e| Error(format!("symbol {}: {e}", String::from_utf8_lossy(&name[..name.len() - 1]))))
}

fn open(names: &[PathBuf]) -> Result<Library, Error> {
    let mut last = String::from("no candidates");
    for n in names {
        match unsafe { Library::new(n) } {
            Ok(l) => return Ok(l),
            Err(e) => last = format!("{}: {e}", n.display()),
        }
    }
    Err(Error(last))
}

pub(crate) struct Driver {
    _lib: Library,
    pub init: unsafe extern "C" fn(c_uint) -> R,
    pub device_get: unsafe extern "C" fn(*mut c_int, c_int) -> R,
    pub attribute: unsafe extern "C" fn(*mut c_int, c_int, c_int) -> R,
    pub retain: unsafe extern "C" fn(*mut Ptr, c_int) -> R,
    pub release: unsafe extern "C" fn(c_int) -> R,
    pub set_current: unsafe extern "C" fn(Ptr) -> R,
    pub load: unsafe extern "C" fn(*mut Ptr, *const c_void) -> R,
    #[allow(dead_code)]
    pub unload: unsafe extern "C" fn(Ptr) -> R,
    pub function: unsafe extern "C" fn(*mut Ptr, Ptr, *const c_char) -> R,
    pub launch: unsafe extern "C" fn(Ptr, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, Ptr, *mut Ptr, *mut Ptr) -> R,
    pub alloc: unsafe extern "C" fn(*mut u64, usize) -> R,
    pub free: unsafe extern "C" fn(u64) -> R,
    pub alloc_host: unsafe extern "C" fn(*mut Ptr, usize) -> R,
    pub host_alloc: unsafe extern "C" fn(*mut Ptr, usize, c_uint) -> R,
    pub free_host: unsafe extern "C" fn(Ptr) -> R,
    pub dtoh: unsafe extern "C" fn(Ptr, u64, usize, Ptr) -> R,
    pub dtod: unsafe extern "C" fn(u64, u64, usize, Ptr) -> R,
    pub memset: unsafe extern "C" fn(u64, u8, usize, Ptr) -> R,
    pub sync: unsafe extern "C" fn(Ptr) -> R,
    pub htod: unsafe extern "C" fn(u64, *const c_void, usize, Ptr) -> R,
    pub htod_sync: unsafe extern "C" fn(u64, *const c_void, usize) -> R,
    pub func_attr: unsafe extern "C" fn(Ptr, c_int, c_int) -> R,
    pub stream_create: unsafe extern "C" fn(*mut Ptr, c_uint) -> R,
    pub stream_destroy: unsafe extern "C" fn(Ptr) -> R,
    pub stream_wait_event: unsafe extern "C" fn(Ptr, Ptr, c_uint) -> R,
    pub event_create: unsafe extern "C" fn(*mut Ptr, c_uint) -> R,
    pub event_destroy: unsafe extern "C" fn(Ptr) -> R,
    pub event_record: unsafe extern "C" fn(Ptr, Ptr) -> R,
    pub event_sync: unsafe extern "C" fn(Ptr) -> R,
    name: unsafe extern "C" fn(R, *mut *const c_char) -> R,
}

unsafe impl Send for Driver {}
unsafe impl Sync for Driver {}

impl Driver {
    fn load() -> Result<Self, Error> {
        let names: &[&str] = if cfg!(windows) { &["nvcuda.dll"] } else { &["libcuda.so.1", "libcuda.so"] };
        let lib = open(&names.iter().map(PathBuf::from).collect::<Vec<_>>())?;
        unsafe {
            let d = Driver {
                init: get(&lib, b"cuInit\0")?,
                device_get: get(&lib, b"cuDeviceGet\0")?,
                attribute: get(&lib, b"cuDeviceGetAttribute\0")?,
                retain: get(&lib, b"cuDevicePrimaryCtxRetain\0")?,
                release: get(&lib, b"cuDevicePrimaryCtxRelease_v2\0")?,
                set_current: get(&lib, b"cuCtxSetCurrent\0")?,
                load: get(&lib, b"cuModuleLoadData\0")?,
                unload: get(&lib, b"cuModuleUnload\0")?,
                function: get(&lib, b"cuModuleGetFunction\0")?,
                launch: get(&lib, b"cuLaunchKernel\0")?,
                alloc: get(&lib, b"cuMemAlloc_v2\0")?,
                free: get(&lib, b"cuMemFree_v2\0")?,
                alloc_host: get(&lib, b"cuMemAllocHost_v2\0")?,
                host_alloc: get(&lib, b"cuMemHostAlloc\0")?,
                free_host: get(&lib, b"cuMemFreeHost\0")?,
                dtoh: get(&lib, b"cuMemcpyDtoHAsync_v2\0")?,
                dtod: get(&lib, b"cuMemcpyDtoDAsync_v2\0")?,
                memset: get(&lib, b"cuMemsetD8Async\0")?,
                sync: get(&lib, b"cuStreamSynchronize\0")?,
                htod: get(&lib, b"cuMemcpyHtoDAsync_v2\0")?,
                htod_sync: get(&lib, b"cuMemcpyHtoD_v2\0")?,
                func_attr: get(&lib, b"cuFuncSetAttribute\0")?,
                stream_create: get(&lib, b"cuStreamCreate\0")?,
                stream_destroy: get(&lib, b"cuStreamDestroy_v2\0")?,
                stream_wait_event: get(&lib, b"cuStreamWaitEvent\0")?,
                event_create: get(&lib, b"cuEventCreate\0")?,
                event_destroy: get(&lib, b"cuEventDestroy_v2\0")?,
                event_record: get(&lib, b"cuEventRecord\0")?,
                event_sync: get(&lib, b"cuEventSynchronize\0")?,
                name: get(&lib, b"cuGetErrorName\0")?,
                _lib: lib,
            };
            d.check((d.init)(0), "cuInit")?;
            Ok(d)
        }
    }

    pub fn check(&self, r: R, what: &str) -> Result<(), Error> {
        if r == 0 {
            return Ok(());
        }
        let mut s: *const c_char = std::ptr::null();
        let name = unsafe {
            if (self.name)(r, &mut s) == 0 && !s.is_null() { CStr::from_ptr(s).to_string_lossy().into_owned() } else { format!("error {r}") }
        };
        Err(Error(format!("{what}: {name}")))
    }
}

pub(crate) fn driver() -> Result<&'static Driver, Error> {
    static D: OnceLock<Result<Driver, Error>> = OnceLock::new();
    D.get_or_init(Driver::load).as_ref().map_err(Clone::clone)
}

struct Nvrtc {
    _lib: Library,
    create: unsafe extern "C" fn(*mut Ptr, *const c_char, *const c_char, c_int, *const *const c_char, *const *const c_char) -> R,
    compile: unsafe extern "C" fn(Ptr, c_int, *const *const c_char) -> R,
    log_size: unsafe extern "C" fn(Ptr, *mut usize) -> R,
    log: unsafe extern "C" fn(Ptr, *mut c_char) -> R,
    cubin_size: unsafe extern "C" fn(Ptr, *mut usize) -> R,
    cubin: unsafe extern "C" fn(Ptr, *mut c_char) -> R,
    ptx_size: unsafe extern "C" fn(Ptr, *mut usize) -> R,
    ptx: unsafe extern "C" fn(Ptr, *mut c_char) -> R,
    destroy: unsafe extern "C" fn(*mut Ptr) -> R,
}

unsafe impl Send for Nvrtc {}
unsafe impl Sync for Nvrtc {}

impl Nvrtc {
    fn load(extra: &[PathBuf]) -> Result<Self, Error> {
        let sys: &[&str] = if cfg!(windows) {
            &["nvrtc64_130_0.dll", "nvrtc64_120_0.dll"]
        } else {
            &["libnvrtc.so", "libnvrtc.so.13", "libnvrtc.so.12"]
        };
        let mut names = extra.to_vec();
        names.extend(sys.iter().map(PathBuf::from));
        let lib = open(&names)?;
        unsafe {
            Ok(Nvrtc {
                create: get(&lib, b"nvrtcCreateProgram\0")?,
                compile: get(&lib, b"nvrtcCompileProgram\0")?,
                log_size: get(&lib, b"nvrtcGetProgramLogSize\0")?,
                log: get(&lib, b"nvrtcGetProgramLog\0")?,
                cubin_size: get(&lib, b"nvrtcGetCUBINSize\0")?,
                cubin: get(&lib, b"nvrtcGetCUBIN\0")?,
                ptx_size: get(&lib, b"nvrtcGetPTXSize\0")?,
                ptx: get(&lib, b"nvrtcGetPTX\0")?,
                destroy: get(&lib, b"nvrtcDestroyProgram\0")?,
                _lib: lib,
            })
        }
    }

    unsafe fn build(&self, src: &str, arch: &str, cubin: bool) -> Result<Vec<u8>, Error> {
        let src = CString::new(src).map_err(|e| Error(e.to_string()))?;
        let mut prog: Ptr = std::ptr::null_mut();
        if (self.create)(&mut prog, src.as_ptr(), c"rvt.cu".as_ptr(), 0, std::ptr::null(), std::ptr::null()) != 0 {
            return Err(Error("nvrtcCreateProgram failed".into()));
        }
        let opts: Vec<CString> = [format!("--gpu-architecture={arch}"), "-std=c++17".into(), format!("-DTB={}", crate::TB)]
            .into_iter()
            .map(|s| CString::new(s).unwrap())
            .collect();
        let ptrs: Vec<*const c_char> = opts.iter().map(|s| s.as_ptr()).collect();
        let r = (self.compile)(prog, ptrs.len() as c_int, ptrs.as_ptr());
        let out = if r != 0 {
            let mut n = 0usize;
            (self.log_size)(prog, &mut n);
            let mut buf = vec![0u8; n.max(1)];
            (self.log)(prog, buf.as_mut_ptr() as *mut c_char);
            Err(Error(format!("nvrtc {arch}: {}", String::from_utf8_lossy(&buf).trim_end_matches('\0'))))
        } else {
            let (size, get) = if cubin { (self.cubin_size, self.cubin) } else { (self.ptx_size, self.ptx) };
            let mut n = 0usize;
            if size(prog, &mut n) != 0 {
                Err(Error("nvrtc image size".into()))
            } else {
                let mut buf = vec![0u8; n];
                if get(prog, buf.as_mut_ptr() as *mut c_char) != 0 { Err(Error("nvrtc image".into())) } else { Ok(buf) }
            }
        };
        (self.destroy)(&mut prog);
        out
    }
}

static USED_PTX: AtomicBool = AtomicBool::new(false);

pub fn used_ptx() -> bool {
    USED_PTX.load(Ordering::Relaxed)
}

fn fnv(src: &str) -> u64 {
    src.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3))
}

pub(crate) fn embedded(src: &str, ptx: &str) -> Option<Vec<u8>> {
    let want = format!("// src-fnv {:016x} ", fnv(src));
    if !ptx.starts_with(&want) {
        return None;
    }
    let mut v = ptx.as_bytes().to_vec();
    v.push(0);
    Some(v)
}

fn disk_path((major, minor, h): (i32, i32, u64)) -> Option<PathBuf> {
    if std::env::var_os("EVENT_VISION_SDK_KERNEL_CACHE").is_some_and(|v| v == "0") {
        return None;
    }
    let root = std::env::var_os("EVENT_VISION_SDK_KERNEL_CACHE")
        .or_else(|| std::env::var_os("EVS_GPU_CACHE_DIR"))
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("XDG_CACHE_HOME").map(|d| PathBuf::from(d).join("event-vision-sdk")))
        .or_else(|| std::env::var_os("HOME").or_else(|| std::env::var_os("LOCALAPPDATA")).map(|d| PathBuf::from(d).join(".cache").join("event-vision-sdk")))?;
    Some(root.join("kernels").join(format!("sm{major}{minor}_{h:016x}_{}.img", env!("CARGO_PKG_VERSION"))))
}

fn store(p: &std::path::Path, img: &[u8]) {
    let Some(dir) = p.parent() else { return };
    if std::fs::create_dir_all(dir).is_err() {
        return;
    }
    let tmp = p.with_extension(format!("tmp{}", std::process::id()));
    if std::fs::write(&tmp, img).is_ok() && std::fs::rename(&tmp, p).is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
}

pub(crate) fn image(cap: (i32, i32), nvrtc: &[PathBuf], src: &str, ptx: &str) -> Result<Arc<Vec<u8>>, Error> {
    static LIB: OnceLock<Nvrtc> = OnceLock::new();
    static IMAGES: Mutex<Option<HashMap<(i32, i32, u64), Arc<Vec<u8>>>>> = Mutex::new(None);
    let key = (cap.0, cap.1, fnv(src));
    let mut images = IMAGES.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(img) = images.get_or_insert_with(HashMap::new).get(&key) {
        return Ok(img.clone());
    }
    let (major, minor) = cap;
    let force_ptx = std::env::var_os("EVENT_VISION_SDK_PTX").is_some_and(|v| v == "1");
    let disk = if force_ptx { None } else { disk_path(key) };
    if let Some(img) = disk.as_ref().and_then(|p| std::fs::read(p).ok()).filter(|b| !b.is_empty()) {
        let img = Arc::new(img);
        images.get_or_insert_with(HashMap::new).insert(key, img.clone());
        return Ok(img);
    }
    let built = if force_ptx {
        Err(Error("embedded PTX requested".into()))
    } else {
        match LIB.get() {
            Some(nv) => Ok(nv),
            None => Nvrtc::load(nvrtc).map(|nv| LIB.get_or_init(|| nv)),
        }
        .and_then(|nv| unsafe {
            nv.build(src, &format!("sm_{major}{minor}"), true).or_else(|e| nv.build(src, &format!("compute_{major}{minor}"), false).map_err(|_| e))
        })
    };
    let img = match built {
        Ok(img) => {
            if let Some(p) = disk.as_ref() {
                store(p, &img);
            }
            img
        }
        Err(e) if major * 10 + minor >= 75 => {
            let img = embedded(src, ptx).ok_or_else(|| Error(format!("{e}; the embedded PTX does not match this kernel source")))?;
            USED_PTX.store(true, Ordering::Relaxed);
            img
        }
        Err(e) => return Err(e),
    };
    let img = Arc::new(img);
    images.get_or_insert_with(HashMap::new).insert(key, img.clone());
    Ok(img)
}

pub(crate) unsafe fn cached_module(dev: c_int, cap: (i32, i32), nvrtc: &[PathBuf], src: &str, ptx: &str) -> Result<Ptr, Error> {
    static MODS: Mutex<Option<HashMap<(c_int, u64), usize>>> = Mutex::new(None);
    let key = (dev, fnv(src));
    let mut mods = MODS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&m) = mods.get_or_insert_with(HashMap::new).get(&key) {
        return Ok(m as Ptr);
    }
    let d = driver()?;
    let img = image(cap, nvrtc, src, ptx)?;
    let mut keep_ctx: Ptr = std::ptr::null_mut();
    d.check((d.retain)(&mut keep_ctx, dev), "cuDevicePrimaryCtxRetain")?;
    d.check((d.set_current)(keep_ctx), "cuCtxSetCurrent")?;
    let mut module: Ptr = std::ptr::null_mut();
    d.check((d.load)(&mut module, img.as_ptr() as *const c_void), "cuModuleLoadData")?;
    mods.get_or_insert_with(HashMap::new).insert(key, module as usize);
    Ok(module)
}
