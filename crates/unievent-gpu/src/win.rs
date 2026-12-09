use std::ffi::{c_int, c_uint, c_void, CString};
use std::path::PathBuf;
use std::sync::OnceLock;

use libloading::Library;

use crate::cuda::{self, driver, Ptr};
use crate::host::DeviceBuffer;
use crate::Error;

const SRC: &str = include_str!("win.cu");
const TB: u32 = crate::TB;
const MAXT: u64 = 1 << 16;

type R = c_int;

struct WinExt {
    _lib: Library,
    htod: unsafe extern "C" fn(u64, *const c_void, usize, Ptr) -> R,
    stream_create: unsafe extern "C" fn(*mut Ptr, c_uint) -> R,
    stream_destroy: unsafe extern "C" fn(Ptr) -> R,
    host_alloc: unsafe extern "C" fn(*mut Ptr, usize, c_uint) -> R,
    free_host: unsafe extern "C" fn(Ptr) -> R,
}

unsafe impl Send for WinExt {}
unsafe impl Sync for WinExt {}

fn wext() -> Result<&'static WinExt, Error> {
    static E: OnceLock<Result<WinExt, Error>> = OnceLock::new();
    E.get_or_init(|| {
        let names: &[&str] = if cfg!(windows) { &["nvcuda.dll"] } else { &["libcuda.so.1", "libcuda.so"] };
        let mut last = String::from("no candidates");
        for n in names {
            match unsafe { Library::new(n) } {
                Ok(lib) => unsafe {
                    let g = |s: &[u8]| -> Result<*const c_void, Error> {
                        lib.get::<*const c_void>(s).map(|p| *p).map_err(|e| Error(format!("symbol {}: {e}", String::from_utf8_lossy(&s[..s.len() - 1]))))
                    };
                    return Ok(WinExt {
                        htod: std::mem::transmute(g(b"cuMemcpyHtoDAsync_v2\0")?),
                        stream_create: std::mem::transmute(g(b"cuStreamCreate\0")?),
                        stream_destroy: std::mem::transmute(g(b"cuStreamDestroy_v2\0")?),
                        host_alloc: std::mem::transmute(g(b"cuMemHostAlloc\0")?),
                        free_host: std::mem::transmute(g(b"cuMemFreeHost\0")?),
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
#[derive(Clone, Copy, Default, Debug)]
pub struct WinSeam {
    pub loops: i64,
    pub shift: i64,
    pub hv: i32,
    pub low: i32,
    pub row: i32,
    pub yv: i32,
    pub hasvb: i32,
    pub vbx: i32,
    pub vbpol: i32,
    pub started: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct WinJob {
    w: u64,
    n: i64,
    nseg: i64,
    t0: i64,
    t1: i64,
    seg: i32,
    h: i32,
    wd: i32,
    ho: i32,
    wo: i32,
    ds: i32,
    bins: i32,
    cutoff: i32,
    mode: i32,
    seam: WinSeam,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct WinDesc {
    pub word_off: i64,
    pub n_words: i64,
    pub t0: i64,
    pub t1: i64,
    pub seam: WinSeam,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct WinTiles {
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

struct StageSlot {
    stream: Ptr,
    host_ptr: *mut u8,
    host_cap: usize,
    dev_raw: u64,
    dev_raw_cap: usize,
    host_desc: *mut WinDesc,
    host_desc_cap: usize,
    dev_desc: u64,
    dev_desc_cap: usize,
    busy: bool,
}

impl StageSlot {
    fn new(stream: Ptr) -> Self {
        Self {
            stream,
            host_ptr: std::ptr::null_mut(),
            host_cap: 0,
            dev_raw: 0,
            dev_raw_cap: 0,
            host_desc: std::ptr::null_mut(),
            host_desc_cap: 0,
            dev_desc: 0,
            dev_desc_cap: 0,
            busy: false,
        }
    }
}

pub struct WinGpu {
    dev: c_int,
    ctx: Ptr,
    _module: Ptr,
    k_one: Ptr,
    k_multi: Ptr,
    slots: [StageSlot; 2],
    tiles: WinTiles,
    tl_ptrs: [u64; 9],
}

unsafe impl Send for WinGpu {}

fn arg<T>(v: &T) -> Ptr {
    v as *const T as Ptr
}

impl WinGpu {
    pub fn new(device: i32, nvrtc: &[PathBuf]) -> Result<Self, Error> {
        let d = driver()?;
        let x = wext()?;
        unsafe {
            let mut dev: c_int = 0;
            d.check((d.device_get)(&mut dev, device), "cuDeviceGet")?;
            let (mut major, mut minor) = (0, 0);
            d.check((d.attribute)(&mut major, 75, dev), "compute capability")?;
            d.check((d.attribute)(&mut minor, 76, dev), "compute capability")?;
            let img = cuda::image((major, minor), nvrtc, SRC, "")?;
            let mut ctx: Ptr = std::ptr::null_mut();
            d.check((d.retain)(&mut ctx, dev), "cuDevicePrimaryCtxRetain")?;
            d.check((d.set_current)(ctx), "cuCtxSetCurrent")?;
            let mut module: Ptr = std::ptr::null_mut();
            d.check((d.load)(&mut module, img.as_ptr() as *const c_void), "cuModuleLoadData")?;
            let mut k_one: Ptr = std::ptr::null_mut();
            let mut k_multi: Ptr = std::ptr::null_mut();
            let c1 = CString::new("k_win_one").unwrap();
            let c2 = CString::new("k_win_multi").unwrap();
            d.check((d.function)(&mut k_one, module, c1.as_ptr()), "k_win_one")?;
            d.check((d.function)(&mut k_multi, module, c2.as_ptr()), "k_win_multi")?;
            let mut s0: Ptr = std::ptr::null_mut();
            let mut s1: Ptr = std::ptr::null_mut();
            d.check((x.stream_create)(&mut s0, 1), "cuStreamCreate 0")?;
            d.check((x.stream_create)(&mut s1, 1), "cuStreamCreate 1")?;
            let mut tl = [0u64; 9];
            for (s, n) in tl.iter_mut().zip([4u64, 4, 4, 16, 16, 4, 4, 16, 16]) {
                d.check((d.alloc)(s, (n * MAXT) as usize), "cuMemAlloc tiles")?;
                d.check((d.memset)(*s, 0, (n * MAXT) as usize, s0), "cuMemsetD8Async")?;
            }
            d.check((d.sync)(s0), "cuStreamSynchronize")?;
            let tiles = WinTiles { ticket: tl[0], f1: tl[1], f2: tl[2], a1: tl[3], i1: tl[4], af: tl[5], inf: tl[6], a2: tl[7], i2: tl[8], base: 0, seq: 0 };
            Ok(WinGpu {
                dev,
                ctx,
                _module: module,
                k_one,
                k_multi,
                slots: [StageSlot::new(s0), StageSlot::new(s1)],
                tiles,
                tl_ptrs: tl,
            })
        }
    }

    pub fn sync_slot(&mut self, slot: usize) -> Result<(), Error> {
        let s = &mut self.slots[slot];
        if s.busy {
            let d = driver()?;
            unsafe {
                d.check((d.set_current)(self.ctx), "cuCtxSetCurrent")?;
                d.check((d.sync)(s.stream), "cuStreamSynchronize")?;
            }
            s.busy = false;
        }
        Ok(())
    }

    pub fn sync_all(&mut self) -> Result<(), Error> {
        self.sync_slot(0)?;
        self.sync_slot(1)
    }

    pub fn stage_slot_mut(&mut self, slot: usize, bytes: usize) -> Result<&mut [u8], Error> {
        self.sync_slot(slot)?;
        let need = bytes.max(4096);
        let s = &mut self.slots[slot];
        if need > s.host_cap {
            let d = driver()?;
            let x = wext()?;
            let cap = if need <= (64 << 20) { need.next_power_of_two().max(8 << 20) } else { need.next_multiple_of(8 << 20) };
            unsafe {
                d.check((d.set_current)(self.ctx), "cuCtxSetCurrent")?;
                if !s.host_ptr.is_null() {
                    (x.free_host)(s.host_ptr as Ptr);
                    s.host_ptr = std::ptr::null_mut();
                    s.host_cap = 0;
                }
                let mut p: Ptr = std::ptr::null_mut();
                d.check((x.host_alloc)(&mut p, cap, 0), "cuMemHostAlloc")?;
                s.host_ptr = p as *mut u8;
                s.host_cap = cap;
            }
        }
        unsafe { Ok(std::slice::from_raw_parts_mut(s.host_ptr, bytes)) }
    }

    pub fn stage_mut(&mut self, bytes: usize) -> Result<&mut [u8], Error> {
        self.stage_slot_mut(0, bytes)
    }

    fn ensure_raw_slot(&mut self, slot: usize, bytes: usize) -> Result<(), Error> {
        let need = bytes.max(4096);
        let s = &mut self.slots[slot];
        if need <= s.dev_raw_cap {
            return Ok(());
        }
        let d = driver()?;
        let cap = if need <= (64 << 20) { need.next_power_of_two().max(8 << 20) } else { need.next_multiple_of(8 << 20) };
        unsafe {
            d.check((d.set_current)(self.ctx), "cuCtxSetCurrent")?;
            if s.dev_raw != 0 {
                (d.free)(s.dev_raw);
                s.dev_raw = 0;
                s.dev_raw_cap = 0;
            }
            d.check((d.alloc)(&mut s.dev_raw, cap), "cuMemAlloc raw")?;
            s.dev_raw_cap = cap;
        }
        Ok(())
    }

    fn ensure_desc_slot(&mut self, slot: usize, count: usize) -> Result<(), Error> {
        let need = count * std::mem::size_of::<WinDesc>();
        let s = &mut self.slots[slot];
        let d = driver()?;
        let x = wext()?;
        if need > s.dev_desc_cap {
            let cap = need.next_power_of_two().max(4096);
            unsafe {
                d.check((d.set_current)(self.ctx), "cuCtxSetCurrent")?;
                if s.dev_desc != 0 {
                    (d.free)(s.dev_desc);
                    s.dev_desc = 0;
                    s.dev_desc_cap = 0;
                }
                d.check((d.alloc)(&mut s.dev_desc, cap), "cuMemAlloc desc")?;
                s.dev_desc_cap = cap;
            }
        }
        if count > s.host_desc_cap {
            let cap_cnt = count.next_power_of_two().max(128);
            let cap_bytes = cap_cnt * std::mem::size_of::<WinDesc>();
            unsafe {
                d.check((d.set_current)(self.ctx), "cuCtxSetCurrent")?;
                if !s.host_desc.is_null() {
                    (x.free_host)(s.host_desc as Ptr);
                    s.host_desc = std::ptr::null_mut();
                    s.host_desc_cap = 0;
                }
                let mut p: Ptr = std::ptr::null_mut();
                d.check((x.host_alloc)(&mut p, cap_bytes, 0), "cuMemHostAlloc desc")?;
                s.host_desc = p as *mut WinDesc;
                s.host_desc_cap = cap_cnt;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run_staged_one(
        &mut self,
        n_bytes: usize,
        seam: WinSeam,
        t0: i64,
        t1: i64,
        h: u32,
        w: u32,
        ds: u32,
        bins: u32,
        cutoff: u32,
        mode: u32,
    ) -> Result<DeviceBuffer, Error> {
        self.sync_all()?;
        let d = driver()?;
        let x = wext()?;
        let ho = (h / ds).max(1);
        let wo = (w / ds).max(1);
        let ch = if mode == 1 { bins as usize } else { 2 * bins as usize };
        let elem = if mode == 0 { 1usize } else { 4usize };
        let out_bytes = ch * ho as usize * wo as usize * elem;
        let alloc_bytes = (out_bytes + 3) & !3;
        let out = DeviceBuffer::new_exact(self.dev, out_bytes, alloc_bytes)?;
        unsafe {
            d.check((d.set_current)(self.ctx), "cuCtxSetCurrent")?;
            let stream = self.slots[0].stream;
            d.check((d.memset)(out.ptr(), 0, alloc_bytes, stream), "cuMemsetD8Async out")?;
            let n_words = (n_bytes / 2) as i64;
            if n_words > 0 && t1 > t0 {
                self.ensure_raw_slot(0, n_bytes)?;
                let dev_raw = self.slots[0].dev_raw;
                let host_ptr = self.slots[0].host_ptr;
                d.check((x.htod)(dev_raw, host_ptr as *const c_void, n_bytes, stream), "cuMemcpyHtoDAsync")?;
                let seg: i32 = if n_words > 2_000_000 { 512 } else if n_words > 200_000 { 256 } else { 128 };
                let nseg = (n_words + seg as i64 - 1) / seg as i64;
                let blocks = ((nseg as u64) + TB as u64 - 1) / TB as u64;
                if blocks > MAXT {
                    return Err(Error("window raw buffer exceeds tile capacity".into()));
                }
                self.tiles.seq = self.tiles.seq.wrapping_add(1);
                if self.tiles.seq == 0 {
                    d.check((d.memset)(self.tiles.f1, 0, (4 * MAXT) as usize, stream), "reset f1")?;
                    d.check((d.memset)(self.tiles.f2, 0, (4 * MAXT) as usize, stream), "reset f2")?;
                    self.tiles.seq = 1;
                }
                let job = WinJob {
                    w: dev_raw,
                    n: n_words,
                    nseg,
                    t0,
                    t1,
                    seg,
                    h: h as i32,
                    wd: w as i32,
                    ho: ho as i32,
                    wo: wo as i32,
                    ds: ds as i32,
                    bins: bins as i32,
                    cutoff: cutoff as i32,
                    mode: mode as i32,
                    seam,
                };
                let tiles = self.tiles;
                let base_cell: i64 = 0;
                let out_u8: u64 = if mode == 0 { out.ptr() } else { 0 };
                let out_f32: u64 = if mode != 0 { out.ptr() } else { 0 };
                let mut params = [arg(&job), arg(&tiles), arg(&base_cell), arg(&out_u8), arg(&out_f32)];
                d.check((d.launch)(self.k_one, blocks as u32, 1, 1, TB, 1, 1, 0, stream, params.as_mut_ptr(), std::ptr::null_mut()), "k_win_one")?;
                self.tiles.base = self.tiles.base.wrapping_add(blocks as u32);
            }
            d.check((d.sync)(stream), "cuStreamSynchronize")?;
        }
        Ok(out)
    }

    pub fn alloc_batch_out(
        &mut self,
        n_wins: usize,
        h: u32,
        w: u32,
        ds: u32,
        bins: u32,
        mode: u32,
    ) -> Result<DeviceBuffer, Error> {
        self.sync_all()?;
        let d = driver()?;
        let ho = (h / ds).max(1);
        let wo = (w / ds).max(1);
        let ch = if mode == 1 { bins as usize } else { 2 * bins as usize };
        let elem = if mode == 0 { 1usize } else { 4usize };
        let out_bytes = n_wins * ch * ho as usize * wo as usize * elem;
        let alloc_bytes = (out_bytes + 3) & !3;
        let out = DeviceBuffer::new_exact(self.dev, out_bytes, alloc_bytes)?;
        unsafe {
            d.check((d.set_current)(self.ctx), "cuCtxSetCurrent")?;
            let stream = self.slots[0].stream;
            if alloc_bytes > 0 {
                d.check((d.memset)(out.ptr(), 0, alloc_bytes, stream), "cuMemsetD8Async out")?;
            }
            d.check((d.sync)(stream), "cuStreamSynchronize")?;
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_staged_batch_slot(
        &mut self,
        slot: usize,
        out: &DeviceBuffer,
        base_wid: usize,
        n_bytes: usize,
        descs: &[WinDesc],
        h: u32,
        w: u32,
        ds: u32,
        bins: u32,
        cutoff: u32,
        mode: u32,
    ) -> Result<(), Error> {
        let n_wins = descs.len();
        if n_wins == 0 || n_bytes == 0 {
            return Ok(());
        }
        let d = driver()?;
        let x = wext()?;
        let ho = (h / ds).max(1);
        let wo = (w / ds).max(1);
        let ch = if mode == 1 { bins as usize } else { 2 * bins as usize };
        if n_wins < 4 {
            self.sync_slot(slot ^ 1)?;
        }
        unsafe {
            d.check((d.set_current)(self.ctx), "cuCtxSetCurrent")?;
            self.ensure_raw_slot(slot, n_bytes)?;
            let stream = self.slots[slot].stream;
            let dev_raw = self.slots[slot].dev_raw;
            let host_ptr = self.slots[slot].host_ptr;
            d.check((x.htod)(dev_raw, host_ptr as *const c_void, n_bytes, stream), "cuMemcpyHtoDAsync raw")?;
            if n_wins < 4 {
                let cell_stride = (ch * ho as usize * wo as usize) as i64;
                let out_u8: u64 = if mode == 0 { out.ptr() } else { 0 };
                let out_f32: u64 = if mode != 0 { out.ptr() } else { 0 };
                for (wid, desc) in descs.iter().enumerate() {
                    if desc.n_words <= 0 || desc.t1 <= desc.t0 {
                        continue;
                    }
                    let seg: i32 = if desc.n_words > 2_000_000 { 512 } else if desc.n_words > 200_000 { 256 } else { 128 };
                    let nseg = (desc.n_words + seg as i64 - 1) / seg as i64;
                    let blocks = ((nseg as u64) + TB as u64 - 1) / TB as u64;
                    self.tiles.seq = self.tiles.seq.wrapping_add(1);
                    if self.tiles.seq == 0 {
                        d.check((d.memset)(self.tiles.f1, 0, (4 * MAXT) as usize, stream), "reset f1")?;
                        d.check((d.memset)(self.tiles.f2, 0, (4 * MAXT) as usize, stream), "reset f2")?;
                        self.tiles.seq = 1;
                    }
                    let job = WinJob {
                        w: dev_raw + (desc.word_off as u64) * 2,
                        n: desc.n_words,
                        nseg,
                        t0: desc.t0,
                        t1: desc.t1,
                        seg,
                        h: h as i32,
                        wd: w as i32,
                        ho: ho as i32,
                        wo: wo as i32,
                        ds: ds as i32,
                        bins: bins as i32,
                        cutoff: cutoff as i32,
                        mode: mode as i32,
                        seam: desc.seam,
                    };
                    let tiles = self.tiles;
                    let base_cell = ((base_wid + wid) as i64) * cell_stride;
                    let mut params = [arg(&job), arg(&tiles), arg(&base_cell), arg(&out_u8), arg(&out_f32)];
                    d.check((d.launch)(self.k_one, blocks as u32, 1, 1, TB, 1, 1, 0, stream, params.as_mut_ptr(), std::ptr::null_mut()), "k_win_one")?;
                    self.tiles.base = self.tiles.base.wrapping_add(blocks as u32);
                }
            } else {
                self.ensure_desc_slot(slot, n_wins)?;
                let dev_desc = self.slots[slot].dev_desc;
                let host_desc = self.slots[slot].host_desc;
                std::ptr::copy_nonoverlapping(descs.as_ptr(), host_desc, n_wins);
                let dbytes = n_wins * std::mem::size_of::<WinDesc>();
                d.check((x.htod)(dev_desc, host_desc as *const c_void, dbytes, stream), "cuMemcpyHtoDAsync desc")?;
                let nw = n_wins as i32;
                let bw = base_wid as i64;
                let hi = h as i32;
                let wi = w as i32;
                let hoi = ho as i32;
                let woi = wo as i32;
                let dsi = ds as i32;
                let bi = bins as i32;
                let ci = cutoff as i32;
                let mi = mode as i32;
                let out_u8: u64 = if mode == 0 { out.ptr() } else { 0 };
                let out_f32: u64 = if mode != 0 { out.ptr() } else { 0 };
                let mut params = [
                    arg(&dev_desc),
                    arg(&nw),
                    arg(&bw),
                    arg(&dev_raw),
                    arg(&hi),
                    arg(&wi),
                    arg(&hoi),
                    arg(&woi),
                    arg(&dsi),
                    arg(&bi),
                    arg(&ci),
                    arg(&mi),
                    arg(&out_u8),
                    arg(&out_f32),
                ];
                d.check((d.launch)(self.k_multi, n_wins as u32, 1, 1, TB, 1, 1, 0, stream, params.as_mut_ptr(), std::ptr::null_mut()), "k_win_multi")?;
            }
            self.slots[slot].busy = true;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run_staged_batch_into(
        &mut self,
        out: &DeviceBuffer,
        base_wid: usize,
        n_bytes: usize,
        descs: &[WinDesc],
        h: u32,
        w: u32,
        ds: u32,
        bins: u32,
        cutoff: u32,
        mode: u32,
    ) -> Result<(), Error> {
        self.launch_staged_batch_slot(0, out, base_wid, n_bytes, descs, h, w, ds, bins, cutoff, mode)?;
        self.sync_slot(0)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run_staged_batch(
        &mut self,
        n_bytes: usize,
        descs: &[WinDesc],
        h: u32,
        w: u32,
        ds: u32,
        bins: u32,
        cutoff: u32,
        mode: u32,
    ) -> Result<DeviceBuffer, Error> {
        let out = self.alloc_batch_out(descs.len(), h, w, ds, bins, mode)?;
        self.run_staged_batch_into(&out, 0, n_bytes, descs, h, w, ds, bins, cutoff, mode)?;
        Ok(out)
    }
}

impl Drop for WinGpu {
    fn drop(&mut self) {
        if let (Ok(d), Ok(x)) = (driver(), wext()) {
            unsafe {
                let _ = (d.set_current)(self.ctx);
                for s in &mut self.slots {
                    if !s.stream.is_null() {
                        let _ = (d.sync)(s.stream);
                        let _ = (x.stream_destroy)(s.stream);
                    }
                    if !s.host_ptr.is_null() {
                        (x.free_host)(s.host_ptr as Ptr);
                    }
                    if !s.host_desc.is_null() {
                        (x.free_host)(s.host_desc as Ptr);
                    }
                    if s.dev_raw != 0 {
                        (d.free)(s.dev_raw);
                    }
                    if s.dev_desc != 0 {
                        (d.free)(s.dev_desc);
                    }
                }
                for p in self.tl_ptrs {
                    if p != 0 {
                        (d.free)(p);
                    }
                }
                let _ = (d.release)(self.dev);
            }
        }
    }
}
