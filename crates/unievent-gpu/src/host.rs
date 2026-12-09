use std::ffi::{c_int, c_void};
use std::path::PathBuf;

use crate::cuda::{driver, Ptr};
use crate::{Error, Fallback, Format, Input, Plan, RvtGpu};

pub struct DeviceBuffer {
    ptr: u64,
    bytes: usize,
    dev: c_int,
    ctx: Ptr,
}

unsafe impl Send for DeviceBuffer {}
unsafe impl Sync for DeviceBuffer {}

impl DeviceBuffer {
    pub fn new_exact(dev: c_int, bytes: usize, alloc_bytes: usize) -> Result<Self, Error> {
        let d = driver()?;
        unsafe {
            let mut ctx: Ptr = std::ptr::null_mut();
            d.check((d.retain)(&mut ctx, dev), "cuDevicePrimaryCtxRetain")?;
            let mut ptr = 0u64;
            let r = d.check((d.set_current)(ctx), "cuCtxSetCurrent").and_then(|_| d.check((d.alloc)(&mut ptr, alloc_bytes.max(1)), "cuMemAlloc"));
            if let Err(e) = r {
                (d.release)(dev);
                return Err(e);
            }
            Ok(DeviceBuffer { ptr, bytes, dev, ctx })
        }
    }

    fn new(dev: c_int, bytes: usize) -> Result<Self, Error> {
        Self::new_exact(dev, bytes, bytes)
    }

    pub fn ptr(&self) -> u64 {
        self.ptr
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }

    pub fn to_host(&self, out: &mut [u8]) -> Result<(), Error> {
        if out.len() != self.bytes {
            return Err(Error(format!("host buffer holds {} bytes, the device buffer {}", out.len(), self.bytes)));
        }
        let d = driver()?;
        unsafe {
            d.check((d.set_current)(self.ctx), "cuCtxSetCurrent")?;
            d.check((d.dtoh)(out.as_mut_ptr() as Ptr, self.ptr, self.bytes, std::ptr::null_mut()), "cuMemcpyDtoHAsync")?;
            d.check((d.sync)(std::ptr::null_mut()), "cuStreamSynchronize")
        }
    }
}

impl Drop for DeviceBuffer {
    fn drop(&mut self) {
        if let Ok(d) = driver() {
            unsafe {
                (d.set_current)(self.ctx);
                (d.free)(self.ptr);
                (d.release)(self.dev);
            }
        }
    }
}

pub struct Geometry {
    pub sensor_height: u32,
    pub sensor_width: u32,
    pub height: u32,
    pub width: u32,
    pub downsample: u32,
}

pub struct Histogram {
    pub bins: u32,
    pub cutoff: u32,
    pub closed: bool,
    pub window_us: i64,
}

pub struct GpuRecording {
    rvt: RvtGpu,
    _input: DeviceBuffer,
    windows: u64,
    events: u64,
    cell: u64,
}

impl GpuRecording {
    pub fn open(device: i32, nvrtc: &[PathBuf], body: &[u8], format: Format, g: &Geometry, h: &Histogram) -> Result<Result<Self, Fallback>, Error> {
        let mut rvt = RvtGpu::new(device, nvrtc)?;
        let input = DeviceBuffer::new(rvt.dev, body.len())?;
        let d = driver()?;
        unsafe { d.check((d.htod_sync)(input.ptr, body.as_ptr() as *const c_void, body.len()), "cuMemcpyHtoD")? };
        let inp = Input {
            data: input.ptr,
            bytes: body.len() as u64,
            format,
            sensor_height: g.sensor_height,
            sensor_width: g.sensor_width,
            height: g.height,
            width: g.width,
            downsample: g.downsample,
            bins: h.bins,
            cutoff: h.cutoff,
            closed: h.closed,
            window_us: h.window_us,
        };
        match unsafe { rvt.plan(&inp, 0)? } {
            Plan::Fallback(f) => Ok(Err(f)),
            Plan::Windows { windows, events } => {
                let cell = rvt.window_bytes().unwrap_or(0);
                Ok(Ok(GpuRecording { rvt, _input: input, windows, events, cell }))
            }
        }
    }

    pub fn pause_hypothesis_holds(&self) -> bool {
        self.rvt.pause_hypothesis_holds()
    }

    pub fn windows(&self) -> u64 {
        self.windows
    }

    pub fn events(&self) -> u64 {
        self.events
    }

    pub fn window_bytes(&self) -> u64 {
        self.cell
    }

    pub fn fill(&mut self, first: u64, count: u64) -> Result<DeviceBuffer, Error> {
        let out = DeviceBuffer::new(self.rvt.dev, (count * self.cell) as usize)?;
        let d = driver()?;
        unsafe {
            self.rvt.fill(out.ptr, first, count, 0)?;
            d.check((d.sync)(std::ptr::null_mut()), "cuStreamSynchronize")?;
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn embedded_ptx_matches_sources() {
        assert!(crate::cuda::embedded(crate::SRC, include_str!("rvt.ptx")).is_some());
        assert!(crate::cuda::embedded(crate::live::SRC, include_str!("live.ptx")).is_some());
        assert!(crate::cuda::embedded("changed", include_str!("rvt.ptx")).is_none());
    }
}
