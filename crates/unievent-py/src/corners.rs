use std::path::PathBuf;
use std::sync::Mutex;

use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1, PyUntypedArrayMethods};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use unievent_corners::{Efast, Harris, Tracker};
use unievent_gpu::corners::{CornersGpu as Core, Detector};
use unievent_gpu::Format;

type Col<'py> = PyReadonlyArray1<'py, i64>;

fn cols<'a>(x: &'a Col, y: &'a Col, p: &'a Col, t: &'a Col) -> PyResult<(&'a [i64], &'a [i64], &'a [i64], &'a [i64])> {
    let s = |a: &'a Col| a.as_slice().map_err(|_| PyValueError::new_err("columns must be contiguous int64 arrays"));
    Ok((s(x)?, s(y)?, s(p)?, s(t)?))
}

fn verr(e: unievent_corners::Error) -> PyErr {
    PyValueError::new_err(e.0)
}

#[pyclass(module = "event_vision_sdk._native", name = "EfastCpu")]
pub struct PyEfast(Mutex<Efast>);

#[pymethods]
impl PyEfast {
    #[new]
    fn new(width: usize, height: usize) -> Self {
        PyEfast(Mutex::new(Efast::new(width, height)))
    }

    fn __call__<'py>(&self, py: Python<'py>, x: Col<'py>, y: Col<'py>, p: Col<'py>, t: Col<'py>) -> PyResult<Bound<'py, PyArray1<bool>>> {
        let (xs, ys, ps, ts) = cols(&x, &y, &p, &t)?;
        let mut out = vec![false; ts.len()];
        py.detach(|| self.0.lock().unwrap_or_else(|e| e.into_inner()).run(xs, ys, ps, ts, &mut out)).map_err(verr)?;
        Ok(PyArray1::from_vec(py, out))
    }

    fn run_compact_u32<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray1<'py, u16>,
        y: PyReadonlyArray1<'py, u16>,
        p: PyReadonlyArray1<'py, u8>,
        t: PyReadonlyArray1<'py, u32>,
    ) -> PyResult<Bound<'py, PyArray1<bool>>> {
        let xs = x.as_slice().map_err(|_| PyValueError::new_err("x must be contiguous uint16"))?;
        let ys = y.as_slice().map_err(|_| PyValueError::new_err("y must be contiguous uint16"))?;
        let ps = p.as_slice().map_err(|_| PyValueError::new_err("p must be contiguous uint8"))?;
        let ts = t.as_slice().map_err(|_| PyValueError::new_err("t must be contiguous uint32"))?;
        let mut out = vec![0u8; ts.len()];
        py.detach(|| self.0.lock().unwrap_or_else(|e| e.into_inner()).run_compact_u32(xs, ys, ps, ts, &mut out)).map_err(verr)?;
        let b: Vec<bool> = out.into_iter().map(|v| v != 0).collect();
        Ok(PyArray1::from_vec(py, b))
    }

    fn run_compact_i64<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray1<'py, u16>,
        y: PyReadonlyArray1<'py, u16>,
        p: PyReadonlyArray1<'py, u8>,
        t: PyReadonlyArray1<'py, i64>,
    ) -> PyResult<Bound<'py, PyArray1<bool>>> {
        let xs = x.as_slice().map_err(|_| PyValueError::new_err("x must be contiguous uint16"))?;
        let ys = y.as_slice().map_err(|_| PyValueError::new_err("y must be contiguous uint16"))?;
        let ps = p.as_slice().map_err(|_| PyValueError::new_err("p must be contiguous uint8"))?;
        let ts = t.as_slice().map_err(|_| PyValueError::new_err("t must be contiguous int64"))?;
        let mut out = vec![0u8; ts.len()];
        py.detach(|| self.0.lock().unwrap_or_else(|e| e.into_inner()).run_compact_i64(xs, ys, ps, ts, &mut out)).map_err(verr)?;
        let b: Vec<bool> = out.into_iter().map(|v| v != 0).collect();
        Ok(PyArray1::from_vec(py, b))
    }
}

#[pyfunction]
pub fn efast_file(py: Python<'_>, source: String, width: usize, height: usize, out_path: String) -> PyResult<(usize, usize)> {
    let src = PathBuf::from(source);
    let dst = PathBuf::from(out_path);
    py.detach(|| unievent_corners::stream::efast_file_auto(&src, width, height, &dst)).map_err(verr)
}

#[pyfunction]
#[pyo3(signature = (width, height, x, y, p, t, threads=1, tiles=0))]
#[allow(clippy::too_many_arguments)]
pub fn efast_cpu_tiled<'py>(py: Python<'py>, width: usize, height: usize, x: Col<'py>, y: Col<'py>, p: Col<'py>, t: Col<'py>, threads: usize, tiles: usize) -> PyResult<Bound<'py, PyArray1<bool>>> {
    let (xs, ys, ps, ts) = cols(&x, &y, &p, &t)?;
    let mut out = vec![false; ts.len()];
    let tl = if tiles == 0 { 4 * threads.max(1) } else { tiles };
    py.detach(|| unievent_corners::efast_tiled(width, height, xs, ys, ps, ts, &mut out, threads, tl)).map_err(verr)?;
    Ok(PyArray1::from_vec(py, out))
}

#[pyclass(module = "event_vision_sdk._native", name = "HarrisCpu")]
pub struct PyHarris(Mutex<Harris>);

#[pymethods]
impl PyHarris {
    #[new]
    #[pyo3(signature = (width, height, threshold=0.0, scale=1e-3, time_offset=0))]
    fn new(width: usize, height: usize, threshold: f64, scale: f64, time_offset: i64) -> Self {
        PyHarris(Mutex::new(Harris::new(width, height, threshold, scale, time_offset)))
    }

    fn __call__<'py>(&self, py: Python<'py>, x: Col<'py>, y: Col<'py>, p: Col<'py>, t: Col<'py>) -> PyResult<Bound<'py, PyArray1<bool>>> {
        let (xs, ys, ps, ts) = cols(&x, &y, &p, &t)?;
        let mut out = vec![false; ts.len()];
        py.detach(|| self.0.lock().unwrap_or_else(|e| e.into_inner()).run(xs, ys, ps, ts, &mut out)).map_err(verr)?;
        Ok(PyArray1::from_vec(py, out))
    }
}

#[pyclass(module = "event_vision_sdk._native", name = "CornerTracker")]
pub struct PyTracker(Mutex<Tracker>);

#[pymethods]
impl PyTracker {
    #[new]
    #[pyo3(signature = (width, height, radius=4.0, max_gap=20_000))]
    fn new(width: usize, height: usize, radius: f64, max_gap: i64) -> Self {
        PyTracker(Mutex::new(Tracker::new(width, height, radius, max_gap)))
    }

    #[getter]
    fn tracks(&self) -> usize {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).tracks()
    }

    fn __call__<'py>(&self, py: Python<'py>, x: Col<'py>, y: Col<'py>, t: Col<'py>, corner: PyReadonlyArray1<'py, bool>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let (xs, ys, _, ts) = cols(&x, &y, &x, &t)?;
        let cs = corner.as_slice().map_err(|_| PyValueError::new_err("corner must be a contiguous bool array"))?;
        let mut out = vec![0i64; ts.len()];
        py.detach(|| self.0.lock().unwrap_or_else(|e| e.into_inner()).run(xs, ys, ts, cs, &mut out)).map_err(verr)?;
        Ok(PyArray1::from_vec(py, out))
    }
}

#[pyclass(module = "event_vision_sdk._native", name = "CornersGpu")]
pub struct PyCornersGpu(Mutex<Core>);

fn det(detector: &str, threshold: f64, scale: f64, time_offset: i64) -> PyResult<Detector> {
    match detector {
        "efast" => Ok(Detector::Efast),
        "harris" => Ok(Detector::Harris { threshold, scale, time_offset }),
        _ => Err(PyValueError::new_err(format!("detector {detector:?} is neither efast nor harris"))),
    }
}

fn fmt(kind: &str) -> PyResult<Format> {
    match kind {
        "evt3" => Ok(Format::Evt3),
        "dat" => Ok(Format::Dat),
        _ => Err(PyValueError::new_err(format!("kind {kind:?} is neither evt3 nor dat"))),
    }
}

fn rerr(e: unievent_gpu::Error) -> PyErr {
    PyRuntimeError::new_err(e.0)
}

#[pymethods]
impl PyCornersGpu {
    #[new]
    #[pyo3(signature = (device=0, nvrtc=Vec::new()))]
    fn new(py: Python<'_>, device: i32, nvrtc: Vec<String>) -> PyResult<Self> {
        let paths: Vec<PathBuf> = nvrtc.into_iter().map(PathBuf::from).collect();
        let core = py.detach(|| Core::new(device, &paths)).map_err(rerr)?;
        Ok(PyCornersGpu(Mutex::new(core)))
    }

    fn reset(&self) {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).reset();
    }

    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    #[pyo3(signature = (data, kind, width, height, detector="efast", threshold=0.0, scale=1e-3, time_offset=0))]
    fn detect<'py>(
        &self,
        py: Python<'py>,
        data: PyReadonlyArray1<'py, u8>,
        kind: &str,
        width: u32,
        height: u32,
        detector: &str,
        threshold: f64,
        scale: f64,
        time_offset: i64,
    ) -> PyResult<(Bound<'py, PyArray1<bool>>, Bound<'py, PyArray1<u16>>, Bound<'py, PyArray1<u16>>, Bound<'py, PyArray1<u8>>, Bound<'py, PyArray1<i64>>)> {
        let d = det(detector, threshold, scale, time_offset)?;
        let f = fmt(kind)?;
        let bytes = data.as_slice().map_err(|_| PyValueError::new_err("data must be a contiguous uint8 array"))?;
        let (fl, q, t) = py
            .detach(|| -> Result<(Vec<u8>, Vec<u8>, Vec<u8>), unievent_gpu::Error> {
                let mut g = self.0.lock().unwrap_or_else(|e| e.into_inner());
                let r = g.run_host(bytes, f, height, width, d)?;
                let n = r.events as usize;
                let (mut fl, mut q, mut t) = (vec![0u8; n], vec![0u8; n * 4], vec![0u8; n * 8]);
                g.download(r.flags, &mut fl)?;
                g.download(r.xyp, &mut q)?;
                g.download(r.times, &mut t)?;
                Ok((fl, q, t))
            })
            .map_err(rerr)?;
        let q: Vec<u32> = q.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        let x: Vec<u16> = q.iter().map(|v| (v & 0x3FFF) as u16).collect();
        let y: Vec<u16> = q.iter().map(|v| ((v >> 14) & 0x3FFF) as u16).collect();
        let p: Vec<u8> = q.iter().map(|v| (v >> 28) as u8).collect();
        let t: Vec<i64> = t.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect();
        let fl: Vec<bool> = fl.into_iter().map(|v| v != 0).collect();
        Ok((PyArray1::from_vec(py, fl), PyArray1::from_vec(py, x), PyArray1::from_vec(py, y), PyArray1::from_vec(py, p), PyArray1::from_vec(py, t)))
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (data, nbytes, kind, width, height, detector="efast", threshold=0.0, scale=1e-3, time_offset=0, stream=0))]
    fn detect_device(
        &self,
        py: Python<'_>,
        data: u64,
        nbytes: u64,
        kind: &str,
        width: u32,
        height: u32,
        detector: &str,
        threshold: f64,
        scale: f64,
        time_offset: i64,
        stream: u64,
    ) -> PyResult<(u64, u64, u64, u64, u64)> {
        let d = det(detector, threshold, scale, time_offset)?;
        let f = fmt(kind)?;
        let r = py
            .detach(|| {
                let mut g = self.0.lock().unwrap_or_else(|e| e.into_inner());
                unsafe { g.run(&unievent_gpu::corners::CornerInput { data, bytes: nbytes, format: f, height, width }, d, stream) }
            })
            .map_err(rerr)?;
        Ok((r.events, r.corners, r.flags, r.xyp, r.times))
    }
}
