use std::path::PathBuf;
use std::sync::Mutex;

use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use unievent_repr::flow::NormalFlow;

#[pyfunction]
pub fn kernel_source(name: &str) -> PyResult<&'static str> {
    match name {
        "evt3_decode" => Ok(unievent_gpu::EVT3_DECODE),
        "recon" => Ok(unievent_gpu::RECON_SRC),
        "baf" => Ok(unievent_gpu::BAF_SRC),
        "opc_base" => Ok(unievent_gpu::OPC_BASE),
        "opc_cpu" => Ok(unievent_gpu::OPC_CPU),
        o => Err(PyValueError::new_err(format!("no kernel source named {o:?}; known: evt3_decode, recon, baf, opc_base, opc_cpu"))),
    }
}

#[pyfunction]
#[pyo3(signature = (path, sensor_height, sensor_width, downsample=1, bins=10, cutoff=10, window_us=50_000, closed=false, threads=0))]
#[allow(clippy::too_many_arguments)]
pub fn rvt_cpu<'py>(py: Python<'py>, path: &str, sensor_height: u32, sensor_width: u32, downsample: u32, bins: u32, cutoff: u32, window_us: i64, closed: bool, threads: usize) -> PyResult<Bound<'py, PyAny>> {
    let mut p = unievent_rvt_cpu::Params::rvt(sensor_height, sensor_width, downsample, closed);
    (p.bins, p.cutoff, p.window_us) = (bins, cutoff, window_us);
    let threads = if threads == 0 { std::thread::available_parallelism().map_or(1, |n| n.get()) } else { threads };
    let (plan, out) = py
        .detach(|| {
            let (mut out, mut buf) = (Vec::new(), Vec::new());
            unievent_rvt_cpu::fill_path(path, &p, threads, &mut out, &mut buf).map(|plan| (plan, out))
        })
        .map_err(PyRuntimeError::new_err)?;
    match plan {
        unievent_rvt_cpu::Plan::Windows { windows, .. } => {
            let mut out = out;
            out.truncate(windows as usize * p.window_bytes());
            let a = PyArray1::from_vec(py, out);
            a.reshape([windows as usize, 2 * bins as usize, p.height as usize, p.width as usize]).map(|a| a.into_any())
        }
        unievent_rvt_cpu::Plan::Fallback(f) => Err(PyValueError::new_err(format!("{path}: the one-pass CPU fill does not apply: {}", f.as_str()))),
    }
}

#[pyclass(module = "event_vision_sdk._native", name = "NormalFlowCpu")]
pub struct NormalFlowCpu(NormalFlow);

#[pymethods]
impl NormalFlowCpu {
    #[new]
    #[pyo3(signature = (width, height, quantum_us=32))]
    fn new(width: usize, height: usize, quantum_us: u32) -> PyResult<Self> {
        if quantum_us == 0 || width == 0 || height == 0 {
            return Err(PyValueError::new_err("width, height and quantum_us must be positive"));
        }
        Ok(NormalFlowCpu(NormalFlow::new(width, height, quantum_us)))
    }

    #[getter]
    fn px_per_s(&self) -> f64 {
        1e6 / (unievent_repr::flow::FLOW_Q as f64 * self.0.quantum_us as f64)
    }

    #[pyo3(signature = (x, y, p, t, threads=1, slab=0))]
    #[allow(clippy::too_many_arguments)]
    fn __call__<'py>(&self, py: Python<'py>, x: PyReadonlyArray1<'py, u16>, y: PyReadonlyArray1<'py, u16>, p: PyReadonlyArray1<'py, u8>, t: PyReadonlyArray1<'py, u64>, threads: usize, slab: usize) -> PyResult<(Bound<'py, PyArray1<i32>>, Bound<'py, PyArray1<i32>>)> {
        let (x, y, p, t) = (x.as_slice()?, y.as_slice()?, p.as_slice()?, t.as_slice()?);
        let n = t.len();
        if x.len() != n || y.len() != n || p.len() != n {
            return Err(PyValueError::new_err("x, y, p and t must have the same length"));
        }
        if x.iter().any(|&v| v as usize >= self.0.width) || y.iter().any(|&v| v as usize >= self.0.height) {
            return Err(PyValueError::new_err("an event lies outside the geometry"));
        }
        let mut out = vec![(0i32, 0i32); n];
        let f = &self.0;
        py.detach(|| if threads <= 1 { f.run(x, y, p, t, &mut out) } else { f.run_parallel(x, y, p, t, &mut out, if slab == 0 { 1 << 16 } else { slab }, threads) });
        let (fx, fy): (Vec<i32>, Vec<i32>) = out.into_iter().unzip();
        Ok((PyArray1::from_vec(py, fx), PyArray1::from_vec(py, fy)))
    }
}

#[pyclass(module = "event_vision_sdk._native", name = "SimulatorGpu")]
pub struct SimulatorGpu(Mutex<unievent_sim_gpu::GpuSimulator>);

fn sim_params(kw: Option<&Bound<'_, PyDict>>) -> PyResult<unievent_backend_video::Params> {
    let mut p = unievent_backend_video::Params::default();
    let Some(kw) = kw else { return Ok(p) };
    for (k, v) in kw.iter() {
        let k: String = k.extract()?;
        match k.as_str() {
            "pos_thres" => p.pos_thres = v.extract()?,
            "neg_thres" => p.neg_thres = v.extract()?,
            "sigma_thres" => p.sigma_thres = v.extract()?,
            "cutoff_hz" => p.cutoff_hz = v.extract()?,
            "leak_rate_hz" => p.leak_rate_hz = v.extract()?,
            "leak_jitter" => p.leak_jitter = v.extract()?,
            "rate_cov_decades" => p.rate_cov_decades = v.extract()?,
            "shot_noise_rate_hz" => p.shot_noise_rate_hz = v.extract()?,
            "refractory_us" => p.refractory_us = v.extract()?,
            "v2e_slots" => p.v2e_slots = v.extract()?,
            "lin_log_dn" => p.lin_log_dn = v.extract()?,
            "interpolate" => p.interpolate = v.extract()?,
            "seed" => p.seed = v.extract()?,
            o => return Err(PyValueError::new_err(format!("unknown simulator parameter {o:?}"))),
        }
    }
    Ok(p)
}

#[pymethods]
impl SimulatorGpu {
    #[new]
    #[pyo3(signature = (width, height, device=0, nvrtc=Vec::new(), **params))]
    fn new(py: Python<'_>, width: u16, height: u16, device: i32, nvrtc: Vec<String>, params: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let p = sim_params(params)?;
        let paths: Vec<PathBuf> = nvrtc.into_iter().map(PathBuf::from).collect();
        let s = py.detach(|| unievent_sim_gpu::GpuSimulator::new(device, width, height, p, &paths)).map_err(|e| PyRuntimeError::new_err(e.0))?;
        Ok(SimulatorGpu(Mutex::new(s)))
    }

    #[allow(clippy::type_complexity)]
    fn push<'py>(&self, py: Python<'py>, ts: PyReadonlyArray1<'py, i64>, frames: PyReadonlyArrayDyn<'py, u8>) -> PyResult<(Bound<'py, PyArray1<u16>>, Bound<'py, PyArray1<u16>>, Bound<'py, PyArray1<i16>>, Bound<'py, PyArray1<i64>>)> {
        let ts = ts.as_slice()?.to_vec();
        if frames.ndim() < 2 || frames.shape()[0] != ts.len() && !(ts.len() == 1 && frames.ndim() == 2) {
            return Err(PyValueError::new_err("frames are uint8 [N, H, W] with one timestamp per frame"));
        }
        let fr = frames.as_slice()?.to_vec();
        let mut ev = Vec::new();
        py.detach(|| self.0.lock().unwrap_or_else(|e| e.into_inner()).push_batch(&ts, &fr, &mut ev)).map_err(|e| PyRuntimeError::new_err(e.0))?;
        let x = ev.iter().map(|e| e.x).collect();
        let y = ev.iter().map(|e| e.y).collect();
        let p = ev.iter().map(|e| e.p).collect();
        let t = ev.iter().map(|e| e.t).collect();
        Ok((PyArray1::from_vec(py, x), PyArray1::from_vec(py, y), PyArray1::from_vec(py, p), PyArray1::from_vec(py, t)))
    }
}
