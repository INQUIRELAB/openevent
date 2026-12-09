use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::path::PathBuf;
use std::sync::OnceLock;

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
    pub unload: unsafe extern "C" fn(Ptr) -> R,
    pub function: unsafe extern "C" fn(*mut Ptr, Ptr, *const c_char) -> R,
    pub launch: unsafe extern "C" fn(Ptr, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, Ptr, *mut Ptr, *mut Ptr) -> R,
    pub alloc: unsafe extern "C" fn(*mut u64, usize) -> R,
    pub free: unsafe extern "C" fn(u64) -> R,
    pub htod: unsafe extern "C" fn(u64, *const c_void, usize) -> R,
    pub dtoh: unsafe extern "C" fn(*mut c_void, u64, usize) -> R,
    pub dtod: unsafe extern "C" fn(u64, u64, usize) -> R,
    pub memset: unsafe extern "C" fn(u64, u8, usize) -> R,
    pub sync: unsafe extern "C" fn() -> R,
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
                htod: get(&lib, b"cuMemcpyHtoD_v2\0")?,
                dtoh: get(&lib, b"cuMemcpyDtoH_v2\0")?,
                dtod: get(&lib, b"cuMemcpyDtoD_v2\0")?,
                memset: get(&lib, b"cuMemsetD8_v2\0")?,
                sync: get(&lib, b"cuCtxSynchronize\0")?,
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

type Create = unsafe extern "C" fn(*mut Ptr, *const c_char, *const c_char, c_int, *const *const c_char, *const *const c_char) -> R;
type Compile = unsafe extern "C" fn(Ptr, c_int, *const *const c_char) -> R;
type Size = unsafe extern "C" fn(Ptr, *mut usize) -> R;
type Fetch = unsafe extern "C" fn(Ptr, *mut c_char) -> R;
type Destroy = unsafe extern "C" fn(*mut Ptr) -> R;

pub(crate) fn compile(src: &str, cap: (i32, i32), extra: &[PathBuf]) -> Result<Vec<u8>, Error> {
    let sys: &[&str] = if cfg!(windows) { &["nvrtc64_130_0.dll", "nvrtc64_120_0.dll"] } else { &["libnvrtc.so", "libnvrtc.so.13", "libnvrtc.so.12"] };
    let mut names = extra.to_vec();
    names.extend(sys.iter().map(PathBuf::from));
    let lib = open(&names)?;
    unsafe {
        let create: Create = get(&lib, b"nvrtcCreateProgram\0")?;
        let compile: Compile = get(&lib, b"nvrtcCompileProgram\0")?;
        let log_size: Size = get(&lib, b"nvrtcGetProgramLogSize\0")?;
        let log: Fetch = get(&lib, b"nvrtcGetProgramLog\0")?;
        let cubin_size: Size = get(&lib, b"nvrtcGetCUBINSize\0")?;
        let cubin: Fetch = get(&lib, b"nvrtcGetCUBIN\0")?;
        let ptx_size: Size = get(&lib, b"nvrtcGetPTXSize\0")?;
        let ptx: Fetch = get(&lib, b"nvrtcGetPTX\0")?;
        let destroy: Destroy = get(&lib, b"nvrtcDestroyProgram\0")?;
        let build = |arch: String, bin: bool| -> Result<Vec<u8>, Error> {
            let csrc = CString::new(src).map_err(|e| Error(e.to_string()))?;
            let mut prog: Ptr = std::ptr::null_mut();
            if create(&mut prog, csrc.as_ptr(), c"sim.cu".as_ptr(), 0, std::ptr::null(), std::ptr::null()) != 0 {
                return Err(Error("nvrtcCreateProgram failed".into()));
            }
            let opts: Vec<CString> = [format!("--gpu-architecture={arch}"), "-std=c++17".into(), "--fmad=false".into()].into_iter().map(|s| CString::new(s).unwrap()).collect();
            let ptrs: Vec<*const c_char> = opts.iter().map(|s| s.as_ptr()).collect();
            let r = compile(prog, ptrs.len() as c_int, ptrs.as_ptr());
            let out = if r != 0 {
                let mut n = 0usize;
                log_size(prog, &mut n);
                let mut buf = vec![0u8; n.max(1)];
                log(prog, buf.as_mut_ptr() as *mut c_char);
                Err(Error(format!("nvrtc {arch}: {}", String::from_utf8_lossy(&buf).trim_end_matches('\0'))))
            } else {
                let (size, fetch) = if bin { (cubin_size, cubin) } else { (ptx_size, ptx) };
                let mut n = 0usize;
                if size(prog, &mut n) != 0 {
                    Err(Error("nvrtc image size".into()))
                } else {
                    let mut buf = vec![0u8; n];
                    if fetch(prog, buf.as_mut_ptr() as *mut c_char) != 0 { Err(Error("nvrtc image".into())) } else { Ok(buf) }
                }
            };
            destroy(&mut prog);
            out
        };
        let (a, b) = cap;
        build(format!("sm_{a}{b}"), true).or_else(|e| build(format!("compute_{a}{b}"), false).map_err(|_| e))
    }
}
