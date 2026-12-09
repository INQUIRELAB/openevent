use crate::Error;

#[cfg(has_esim_fast)]
mod ffi {
    use std::ffi::c_void;
    extern "C" {
        pub fn esim_fast_create(device: i32, w: i32, h: i32, ct_pos: f32, ct_neg: f32, knee: f64) -> *mut c_void;
        pub fn esim_fast_destroy(ctx: *mut c_void);
        pub fn esim_fast_reset(ctx: *mut c_void);
        pub fn esim_fast_upload_frames(ctx: *mut c_void, frames: *const u8, ts: *const i64, t: i32, pinned_stage: i32) -> i32;
        pub fn esim_fast_reserve(ctx: *mut c_void, max_events: usize, t: i32, max_ts: i64) -> i32;
        pub fn esim_fast_run_device(ctx: *mut c_void, t: i32, max_ts: i64, reset_state: i32, copy_pinned_h2d: i32, copy_d2h_pinned: i32, out_count: *mut u64) -> i32;
        pub fn esim_fast_run_host_pageable(ctx: *mut c_void, frames: *const u8, ts: *const i64, t: i32, reset_state: i32, copy_d2h: i32, out_count: *mut u64) -> i32;
        pub fn esim_fast_run_tensor(ctx: *mut c_void, t: i32, t_begin: i64, bin_ns: i64, nbins: i32, reset_state: i32, copy_pinned_h2d: i32, out_sum: *mut u64) -> i32;
        pub fn esim_fast_download_events(ctx: *mut c_void, dst: *mut u64, max_count: u64) -> i32;
        pub fn esim_fast_download_tensor(ctx: *mut c_void, dst: *mut u32, elems: usize) -> i32;
    }
}

pub struct FastEsimGpu {
    #[cfg(has_esim_fast)]
    ctx: *mut std::ffi::c_void,
    width: u16,
    height: u16,
}

unsafe impl Send for FastEsimGpu {}

impl FastEsimGpu {
    pub fn new(device: i32, width: u16, height: u16, ct_pos: f32, ct_neg: f32, knee: f64) -> Result<Self, Error> {
        if width == 0 || height == 0 || width > 2048 || height > 2048 {
            return Err(Error(format!("geometry {width}x{height} out of range")));
        }
        #[cfg(has_esim_fast)]
        {
            let ctx = unsafe { ffi::esim_fast_create(device, width as i32, height as i32, ct_pos, ct_neg, knee) };
            if ctx.is_null() {
                return Err(Error("esim_fast_create failed".into()));
            }
            Ok(Self { ctx, width, height })
        }
        #[cfg(not(has_esim_fast))]
        {
            let _ = (device, ct_pos, ct_neg, knee);
            Err(Error("built without nvcc fast ESIM support".into()))
        }
    }

    pub fn geometry(&self) -> (u16, u16) {
        (self.width, self.height)
    }

    pub fn reset(&mut self) {
        #[cfg(has_esim_fast)]
        unsafe { ffi::esim_fast_reset(self.ctx) };
    }

    pub fn upload_frames(&mut self, frames: &[u8], ts_ns: &[i64], pinned_stage: bool) -> Result<(), Error> {
        let n = self.width as usize * self.height as usize;
        if frames.len() != ts_ns.len() * n {
            return Err(Error("frame buffer length mismatch".into()));
        }
        #[cfg(has_esim_fast)]
        {
            let rc = unsafe { ffi::esim_fast_upload_frames(self.ctx, frames.as_ptr(), ts_ns.as_ptr(), ts_ns.len() as i32, pinned_stage as i32) };
            if rc != 0 {
                return Err(Error("esim_fast_upload_frames failed".into()));
            }
            Ok(())
        }
        #[cfg(not(has_esim_fast))]
        {
            let _ = (frames, ts_ns, pinned_stage);
            Err(Error("built without nvcc fast ESIM support".into()))
        }
    }

    pub fn reserve(&mut self, max_events: usize, t: usize, max_ts: i64) -> Result<(), Error> {
        #[cfg(has_esim_fast)]
        {
            let rc = unsafe { ffi::esim_fast_reserve(self.ctx, max_events, t as i32, max_ts) };
            if rc != 0 {
                return Err(Error("esim_fast_reserve failed".into()));
            }
            Ok(())
        }
        #[cfg(not(has_esim_fast))]
        {
            let _ = (max_events, t, max_ts);
            Err(Error("built without nvcc fast ESIM support".into()))
        }
    }

    pub fn run_device(&mut self, t: usize, max_ts: i64, reset_state: bool, copy_pinned_h2d: bool, copy_d2h_pinned: bool) -> Result<u64, Error> {
        #[cfg(has_esim_fast)]
        {
            let mut count = 0u64;
            let rc = unsafe { ffi::esim_fast_run_device(self.ctx, t as i32, max_ts, reset_state as i32, copy_pinned_h2d as i32, copy_d2h_pinned as i32, &mut count) };
            if rc != 0 {
                return Err(Error("esim_fast_run_device failed".into()));
            }
            Ok(count)
        }
        #[cfg(not(has_esim_fast))]
        {
            let _ = (t, max_ts, reset_state, copy_pinned_h2d, copy_d2h_pinned);
            Err(Error("built without nvcc fast ESIM support".into()))
        }
    }

    pub fn run_host_pageable(&mut self, frames: &[u8], ts_ns: &[i64], reset_state: bool, copy_d2h: bool) -> Result<u64, Error> {
        let n = self.width as usize * self.height as usize;
        if frames.len() != ts_ns.len() * n {
            return Err(Error("frame buffer length mismatch".into()));
        }
        #[cfg(has_esim_fast)]
        {
            let mut count = 0u64;
            let rc = unsafe { ffi::esim_fast_run_host_pageable(self.ctx, frames.as_ptr(), ts_ns.as_ptr(), ts_ns.len() as i32, reset_state as i32, copy_d2h as i32, &mut count) };
            if rc != 0 {
                return Err(Error("esim_fast_run_host_pageable failed".into()));
            }
            Ok(count)
        }
        #[cfg(not(has_esim_fast))]
        {
            let _ = (frames, ts_ns, reset_state, copy_d2h);
            Err(Error("built without nvcc fast ESIM support".into()))
        }
    }

    pub fn run_tensor(&mut self, t: usize, t_begin: i64, bin_ns: i64, nbins: i32, reset_state: bool, copy_pinned_h2d: bool, read_sum: bool) -> Result<u64, Error> {
        #[cfg(has_esim_fast)]
        {
            let mut sum = 0u64;
            let ptr = if read_sum { &mut sum as *mut u64 } else { std::ptr::null_mut() };
            let rc = unsafe { ffi::esim_fast_run_tensor(self.ctx, t as i32, t_begin, bin_ns, nbins, reset_state as i32, copy_pinned_h2d as i32, ptr) };
            if rc != 0 {
                return Err(Error("esim_fast_run_tensor failed".into()));
            }
            Ok(sum)
        }
        #[cfg(not(has_esim_fast))]
        {
            let _ = (t, t_begin, bin_ns, nbins, reset_state, copy_pinned_h2d, read_sum);
            Err(Error("built without nvcc fast ESIM support".into()))
        }
    }

    pub fn download_packed(&self, count: u64) -> Result<Vec<u64>, Error> {
        #[cfg(has_esim_fast)]
        {
            let mut out = vec![0u64; count as usize];
            let rc = unsafe { ffi::esim_fast_download_events(self.ctx, out.as_mut_ptr(), count) };
            if rc != 0 {
                return Err(Error("esim_fast_download_events failed".into()));
            }
            Ok(out)
        }
        #[cfg(not(has_esim_fast))]
        {
            let _ = count;
            Err(Error("built without nvcc fast ESIM support".into()))
        }
    }

    pub fn download_tensor(&self, nbins: usize) -> Result<Vec<u32>, Error> {
        let elems = nbins * 2 * self.width as usize * self.height as usize;
        #[cfg(has_esim_fast)]
        {
            let mut out = vec![0u32; elems];
            let rc = unsafe { ffi::esim_fast_download_tensor(self.ctx, out.as_mut_ptr(), elems) };
            if rc != 0 {
                return Err(Error("esim_fast_download_tensor failed".into()));
            }
            Ok(out)
        }
        #[cfg(not(has_esim_fast))]
        {
            let _ = elems;
            Err(Error("built without nvcc fast ESIM support".into()))
        }
    }
}

#[cfg(has_esim_fast)]
impl Drop for FastEsimGpu {
    fn drop(&mut self) {
        if !self.ctx.is_null() {
            unsafe { ffi::esim_fast_destroy(self.ctx) };
        }
    }
}
