use std::path::PathBuf;
use std::sync::Mutex;

use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use unievent_gpu::cmax::{default_levels, default_refine, Camera, Level, Model};
use unievent_gpu::Format;

#[pyclass(module = "event_vision_sdk._native", name = "CmaxGpu")]
pub struct CmaxGpu(Mutex<unievent_gpu::cmax::CmaxGpu>);

fn err(e: unievent_gpu::Error) -> PyErr {
    PyRuntimeError::new_err(e.0)
}

fn model(name: &str) -> PyResult<Model> {
    match name {
        "rotation" => Ok(Model::Rotation),
        "translation" => Ok(Model::Translation),
        o => Err(PyValueError::new_err(format!("model must be 'rotation' or 'translation', not {o:?}"))),
    }
}

#[pymethods]
impl CmaxGpu {
    #[new]
    #[pyo3(signature = (device=0, nvrtc=Vec::new()))]
    fn new(py: Python<'_>, device: i32, nvrtc: Vec<String>) -> PyResult<Self> {
        let paths: Vec<PathBuf> = nvrtc.into_iter().map(PathBuf::from).collect();
        let core = py.detach(|| unievent_gpu::cmax::CmaxGpu::new(device, &paths)).map_err(err)?;
        Ok(CmaxGpu(Mutex::new(core)))
    }

    #[pyo3(signature = (words, sensor_size, camera, window_us, kind="evt3"))]
    fn load(&self, py: Python<'_>, words: PyReadonlyArray1<'_, u8>, sensor_size: (u32, u32), camera: Vec<f32>, window_us: i64, kind: &str) -> PyResult<(u64, u64)> {
        let format = match kind {
            "evt3" => Format::Evt3,
            "dat" => Format::Dat,
            o => return Err(PyValueError::new_err(format!("kind {o:?} is neither evt3 nor dat"))),
        };
        if camera.len() != 4 && camera.len() != 9 {
            return Err(PyValueError::new_err("camera is fx, fy, cx, cy, optionally followed by k1, k2, p1, p2, k3"));
        }
        let mut cam = Camera::pinhole(camera[0], camera[1], camera[2], camera[3]);
        if camera.len() == 9 {
            (cam.k1, cam.k2, cam.p1, cam.p2, cam.k3) = (camera[4], camera[5], camera[6], camera[7], camera[8]);
        }
        let bytes = words.as_slice()?.to_vec();
        let (w, h) = sensor_size;
        py.detach(|| {
            let mut g = self.0.lock().unwrap_or_else(|e| e.into_inner());
            g.load_host(&bytes, format, h, w, cam, window_us)
        })
        .map_err(err)
    }

    #[pyo3(signature = (model="rotation", levels=None, refine=true, refine_radius=None, refine_levels=None))]
    fn solve<'py>(&self, py: Python<'py>, model: &str, levels: Option<Vec<(u32, f32, u32, u64, bool, f32)>>, refine: bool, refine_radius: Option<u32>, refine_levels: Option<Vec<(u32, f32, u32, u64, bool, f32)>>) -> PyResult<Bound<'py, PyDict>> {
        let m = self::model(model)?;
        let conv = |v: Vec<(u32, f32, u32, u64, bool, f32)>| -> Vec<Level> { v.into_iter().map(|(n, step, downsample, max_events, blur, gate)| Level { n, step, downsample, max_events, blur, gate }).collect() };
        let lv: Vec<Level> = levels.map_or_else(|| default_levels(m), conv);
        let mut rf = default_refine(m);
        if let Some(r) = refine_radius {
            rf.radius = r;
        }
        if let Some(v) = refine_levels {
            rf.levels = conv(v);
        }
        if !refine {
            rf.passes = 0;
        }
        let s = py
            .detach(|| {
                let mut g = self.0.lock().unwrap_or_else(|e| e.into_inner());
                g.solve_refined(m, &lv, &rf)
            })
            .map_err(err)?;
        let out = PyDict::new(py);
        let rows = s.score.len();
        out.set_item("params", PyArray1::from_vec(py, s.params).reshape([rows, s.dims])?)?;
        out.set_item("score", PyArray1::from_vec(py, s.score))?;
        out.set_item("events", PyArray1::from_vec(py, s.events))?;
        Ok(out)
    }
}
