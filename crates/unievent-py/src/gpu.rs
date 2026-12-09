use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use numpy::PyArrayMethods;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use unievent_gpu::host::{self, DeviceBuffer};
use unievent_gpu::stream::{FileSpec, Step, StreamConfig, SuperItem};
use unievent_gpu::{Format, Input, Plan};

#[pyclass(module = "event_vision_sdk._native", name = "RvtGpu")]
pub struct RvtGpu(Mutex<unievent_gpu::RvtGpu>);

#[pyclass(module = "event_vision_sdk._native", name = "StreamGpu")]
pub struct StreamGpu(Mutex<unievent_gpu::stream::StreamGpu>);

fn err(e: unievent_gpu::Error) -> PyErr {
    PyRuntimeError::new_err(e.0)
}

#[pymethods]
impl RvtGpu {
    #[new]
    #[pyo3(signature = (device, nvrtc=Vec::new()))]
    fn new(py: Python<'_>, device: i32, nvrtc: Vec<String>) -> PyResult<Self> {
        let paths: Vec<PathBuf> = nvrtc.into_iter().map(PathBuf::from).collect();
        let core = py.detach(|| unievent_gpu::RvtGpu::new(device, &paths)).map_err(err)?;
        Ok(RvtGpu(Mutex::new(core)))
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (data, nbytes, kind, sensor_height, sensor_width, height, width, downsample, bins, cutoff, closed, window_us, stream, ends=None))]
    fn plan(
        &self,
        py: Python<'_>,
        data: u64,
        nbytes: u64,
        kind: &str,
        sensor_height: u32,
        sensor_width: u32,
        height: u32,
        width: u32,
        downsample: u32,
        bins: u32,
        cutoff: u32,
        closed: bool,
        window_us: i64,
        stream: u64,
        ends: Option<Vec<i64>>,
    ) -> PyResult<(Option<(u64, u64)>, Option<&'static str>)> {
        let format = match kind {
            "evt3" => Format::Evt3,
            "dat" => Format::Dat,
            _ => return Err(PyValueError::new_err(format!("kind {kind:?} is neither evt3 nor dat"))),
        };
        let input = Input { data, bytes: nbytes, format, sensor_height, sensor_width, height, width, downsample, bins, cutoff, closed, window_us };
        let got = py.detach(|| {
            let mut g = self.0.lock().unwrap_or_else(|e| e.into_inner());
            unsafe { g.plan_with_ends(&input, stream, ends.as_deref().unwrap_or_default()) }
        });
        Ok(match got.map_err(err)? {
            Plan::Windows { windows, events } => (Some((windows, events)), None),
            Plan::Fallback(f) => (None, Some(f.as_str())),
        })
    }

    fn fill(&self, py: Python<'_>, out: u64, first: u64, count: u64, stream: u64) -> PyResult<()> {
        py.detach(|| {
            let mut g = self.0.lock().unwrap_or_else(|e| e.into_inner());
            unsafe { g.fill(out, first, count, stream) }
        })
        .map_err(err)
    }

    #[allow(clippy::too_many_arguments)]
    fn lfill(&self, py: Python<'_>, out: u64, theta: u64, knots: u32, radius: f32, first: u64, count: u64, stream: u64) -> PyResult<()> {
        py.detach(|| {
            let mut g = self.0.lock().unwrap_or_else(|e| e.into_inner());
            unsafe { g.lfill(out, theta, knots, radius, first, count, stream) }
        })
        .map_err(err)
    }

    #[allow(clippy::too_many_arguments)]
    fn lgrad(&self, py: Python<'_>, grad: u64, gtheta: u64, knots: u32, radius: f32, first: u64, count: u64, stream: u64) -> PyResult<()> {
        py.detach(|| {
            let mut g = self.0.lock().unwrap_or_else(|e| e.into_inner());
            unsafe { g.lgrad(grad, gtheta, knots, radius, first, count, stream) }
        })
        .map_err(err)
    }

    #[allow(clippy::too_many_arguments)]
    fn lsplat(&self, py: Python<'_>, out: u64, nodes: u32, origin: f32, step: f32, first: u64, count: u64, stream: u64) -> PyResult<()> {
        py.detach(|| {
            let mut g = self.0.lock().unwrap_or_else(|e| e.into_inner());
            unsafe { g.lsplat(out, nodes, origin, step, first, count, stream) }
        })
        .map_err(err)
    }

    #[allow(clippy::too_many_arguments)]
    fn ldump(&self, py: Python<'_>, cnt: u64, cap: i64, cell: u64, u: u64, first: u64, count: u64, stream: u64) -> PyResult<()> {
        py.detach(|| {
            let mut g = self.0.lock().unwrap_or_else(|e| e.into_inner());
            unsafe { g.ldump(cnt, cap, cell, u, first, count, stream) }
        })
        .map_err(err)
    }

    fn set_fast(&self, on: bool) {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).set_fast(on);
    }

    fn kernel(&self) -> Option<&'static str> {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).kernel()
    }

    fn keep(&self) -> Option<usize> {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).keep()
    }

    fn flagged(&self) -> PyResult<u64> {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).flagged().map_err(err)
    }

    fn kept(&self) -> usize {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).kept()
    }

    fn fill_sel(&self, py: Python<'_>, out: u64, fidx: u64, widx: u64, count: u64, stream: u64) -> PyResult<()> {
        py.detach(|| {
            let mut g = self.0.lock().unwrap_or_else(|e| e.into_inner());
            unsafe { g.fill_sel(out, fidx, widx, count, stream) }
        })
        .map_err(err)
    }
}

#[pyclass(module = "event_vision_sdk._native", name = "DeviceArray", frozen)]
pub struct DeviceArray {
    buf: Arc<DeviceBuffer>,
    shape: Vec<i64>,
    device: i32,
    is_f32: bool,
}

impl DeviceArray {
    pub(crate) fn from_buf(buf: DeviceBuffer, shape: Vec<i64>, device: i32, is_f32: bool) -> Self {
        Self { buf: Arc::new(buf), shape, device, is_f32 }
    }

    fn context(&self) -> crate::dlpack::DlPackContext {
        crate::dlpack::DlPackContext::device(self.buf.clone(), self.buf.ptr() as usize, self.is_f32, (2, self.device), &self.shape)
    }
}

#[pymethods]
impl DeviceArray {
    #[getter]
    fn shape(&self) -> Vec<i64> {
        self.shape.clone()
    }

    #[getter]
    fn dtype(&self) -> &'static str {
        if self.is_f32 { "float32" } else { "uint8" }
    }

    fn __dlpack_device__(&self) -> (i32, i32) {
        (2, self.device)
    }

    #[pyo3(signature = (stream=None, *, max_version=None, dl_device=None, copy=None))]
    fn __dlpack__<'py>(&self, py: Python<'py>, stream: Option<Bound<'py, PyAny>>, max_version: Option<(u32, u32)>, dl_device: Option<(i32, i32)>, copy: Option<bool>) -> PyResult<Bound<'py, PyAny>> {
        let ctx = std::sync::Arc::new(self.context());
        crate::dlpack::request(py, &ctx, &std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)), stream.as_ref(), max_version, dl_device, copy)
    }

    /// The array as a `DLPackBuffer` on its CUDA device (v0.8 and v1.0 capsules, no copy).
    fn to_dlpack(&self) -> crate::dlpack::DLPackBuffer {
        crate::dlpack::DLPackBuffer::new(self.context())
    }

    fn numpy<'py>(&self, py: Python<'py>) -> PyResult<Py<PyAny>> {
        let mut host = vec![0u8; self.buf.bytes()];
        py.detach(|| self.buf.to_host(&mut host)).map_err(err)?;
        let dims: Vec<usize> = self.shape.iter().map(|&d| d as usize).collect();
        if self.is_f32 {
            let vals: Vec<f32> = host.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            Ok(numpy::PyArray1::from_vec(py, vals).reshape(dims)?.into_any().unbind())
        } else {
            Ok(numpy::PyArray1::from_vec(py, host).reshape(dims)?.into_any().unbind())
        }
    }
}

#[pyclass(module = "event_vision_sdk._native", name = "GpuRecording")]
pub struct GpuRecording {
    rec: Mutex<host::GpuRecording>,
    device: i32,
    shape: (i64, i64, i64),
}

#[pymethods]
impl GpuRecording {
    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (device, nvrtc, body, kind, sensor_height, sensor_width, height, width, downsample, bins, cutoff, closed, window_us))]
    fn open(
        py: Python<'_>,
        device: i32,
        nvrtc: Vec<String>,
        body: numpy::PyReadonlyArray1<'_, u8>,
        kind: &str,
        sensor_height: u32,
        sensor_width: u32,
        height: u32,
        width: u32,
        downsample: u32,
        bins: u32,
        cutoff: u32,
        closed: bool,
        window_us: i64,
    ) -> PyResult<(Option<Self>, Option<&'static str>)> {
        let format = match kind {
            "evt3" => Format::Evt3,
            "dat" => Format::Dat,
            _ => return Err(PyValueError::new_err(format!("kind {kind:?} is neither evt3 nor dat"))),
        };
        let paths: Vec<PathBuf> = nvrtc.into_iter().map(PathBuf::from).collect();
        let bytes = body.as_slice()?;
        let g = host::Geometry { sensor_height, sensor_width, height, width, downsample };
        let h = host::Histogram { bins, cutoff, closed, window_us };
        let got = py.detach(|| host::GpuRecording::open(device, &paths, bytes, format, &g, &h)).map_err(err)?;
        Ok(match got {
            Ok(rec) => (Some(GpuRecording { rec: Mutex::new(rec), device, shape: (2 * bins as i64, height as i64, width as i64) }), None),
            Err(f) => (None, Some(f.as_str())),
        })
    }

    #[getter]
    fn windows(&self) -> u64 {
        self.rec.lock().unwrap_or_else(|e| e.into_inner()).windows()
    }

    #[getter]
    fn events(&self) -> u64 {
        self.rec.lock().unwrap_or_else(|e| e.into_inner()).events()
    }

    #[getter]
    fn uses_ptx(&self) -> bool {
        unievent_gpu::used_ptx()
    }

    #[pyo3(signature = (first=0, count=None))]
    fn fill(&self, py: Python<'_>, first: u64, count: Option<u64>) -> PyResult<DeviceArray> {
        let total = self.windows();
        if first > total {
            return Err(PyValueError::new_err(format!("first window {first} is past the last ({total})")));
        }
        let count = count.unwrap_or(total - first);
        let buf = py.detach(|| self.rec.lock().unwrap_or_else(|e| e.into_inner()).fill(first, count)).map_err(err)?;
        let (c, h, w) = self.shape;
        Ok(DeviceArray { buf: Arc::new(buf), shape: vec![count as i64, c, h, w], device: self.device, is_f32: false })
    }
}

#[pymethods]
impl StreamGpu {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (device, nvrtc, sensor_height, sensor_width, height, width, downsample, bins, cutoff, closed, window_us, io_threads, files, ext_raw_base=0, ext_raw_stride=0, ext_raw_slots=0, ext_work=0, ext_work_cap=0, max_batch=64))]
    fn new(
        py: Python<'_>,
        device: i32,
        nvrtc: Vec<String>,
        sensor_height: u32,
        sensor_width: u32,
        height: u32,
        width: u32,
        downsample: u32,
        bins: u32,
        cutoff: u32,
        closed: bool,
        window_us: i64,
        io_threads: usize,
        files: Vec<(String, u64, u64, Vec<i64>)>,
        ext_raw_base: u64,
        ext_raw_stride: usize,
        ext_raw_slots: usize,
        ext_work: u64,
        ext_work_cap: usize,
        max_batch: u64,
    ) -> PyResult<Self> {
        let paths: Vec<PathBuf> = nvrtc.into_iter().map(PathBuf::from).collect();
        let specs: Vec<FileSpec> = files
            .into_iter()
            .map(|(path, data_offset, data_bytes, ends)| FileSpec { path, data_offset, data_bytes, ends })
            .collect();
        let cfg = StreamConfig {
            sensor_height,
            sensor_width,
            height,
            width,
            downsample,
            bins,
            cutoff,
            closed,
            window_us,
            io_threads,
            ext_raw_base,
            ext_raw_stride,
            ext_raw_slots,
            ext_work,
            ext_work_cap,
            max_batch,
        };
        let core = py.detach(|| unievent_gpu::stream::StreamGpu::new(device, &paths, cfg, specs)).map_err(err)?;
        Ok(StreamGpu(Mutex::new(core)))
    }

    fn next_step(&self, py: Python<'_>, max_batch: u64, stream: u64) -> PyResult<Option<(u8, usize, u64, u64, Option<&'static str>)>> {
        let got = py.detach(|| {
            let mut g = self.0.lock().unwrap_or_else(|e| e.into_inner());
            unsafe { g.next_step(max_batch, stream) }
        });
        Ok(match got.map_err(err)? {
            Step::Done => None,
            Step::Batch { file_idx, first_win, count } => Some((0, file_idx, first_win, count, None)),
            Step::Fallback { file_idx, reason } => Some((1, file_idx, 0, 0, Some(reason))),
        })
    }

    fn fill_current(&self, py: Python<'_>, out: u64, count: u64, stream: u64) -> PyResult<()> {
        py.detach(|| {
            let mut g = self.0.lock().unwrap_or_else(|e| e.into_inner());
            unsafe { g.fill_current(out, count, stream) }
        })
        .map_err(err)
    }

    fn events(&self) -> u64 {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).total_events
    }

    fn is_super(&self) -> bool {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).is_super()
    }

    fn fill_super(&self, py: Python<'_>, out: u64, max_batch: u64, stream: u64) -> PyResult<Option<Vec<(u8, usize, u64, u64, u64, Option<&'static str>)>>> {
        let got = py.detach(|| {
            let mut g = self.0.lock().unwrap_or_else(|e| e.into_inner());
            unsafe { g.fill_super(out, max_batch, stream) }
        });
        Ok(got.map_err(err)?.map(|items| {
            items
                .into_iter()
                .map(|it| match it {
                    SuperItem::Batch { file_idx, first_win, out_off, count } => (0, file_idx, first_win, out_off, count, None),
                    SuperItem::Fallback { file_idx, reason } => (1, file_idx, 0, 0, 0, Some(reason)),
                })
                .collect()
        }))
    }

    fn native_files(&self) -> u64 {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).native_files
    }
}
