use numpy::{PyArray1, PyReadonlyArray1, PyUntypedArrayMethods};
use pyo3::exceptions::{PyIOError, PyValueError};
use pyo3::prelude::*;
use std::sync::Mutex;
use unievent_store::oes2::{self, Level, Store2};
use unievent_store::oes5::{self, Level5, Store5};
use unievent_store::oes6::{self, Level6, Store6};
use unievent_store::{Error, Event, Store};

fn err(e: Error) -> PyErr {
    match e {
        Error::Io(e) => PyIOError::new_err(e.to_string()),
        e => PyValueError::new_err(e.to_string()),
    }
}

fn bytes_array<'py>(py: Python<'py>, ev: Vec<Event>) -> Bound<'py, PyArray1<u8>> {
    let mut ev = std::mem::ManuallyDrop::new(ev);
    let (ptr, len, cap) = (ev.as_mut_ptr() as *mut u8, ev.len() * 16, ev.capacity() * 16);
    let raw = unsafe { Vec::from_raw_parts(ptr, len, cap) };
    PyArray1::from_vec(py, raw)
}

fn bytes_of<'a>(a: &'a PyReadonlyArray1<'_, u8>) -> PyResult<&'a [u8]> {
    if !a.is_c_contiguous() {
        return Err(PyValueError::new_err("expected a contiguous uint8 array"));
    }
    Ok(a.as_slice()?)
}

fn events_of<'a>(a: &'a PyReadonlyArray1<'_, u8>) -> PyResult<&'a [Event]> {
    let b = bytes_of(a)?;
    if b.len() % 16 != 0 || (b.as_ptr() as usize) % 8 != 0 {
        return Err(PyValueError::new_err("events must be an aligned array of 16-byte event records"));
    }
    Ok(unsafe { std::slice::from_raw_parts(b.as_ptr() as *const Event, b.len() / 16) })
}

#[pyfunction]
fn store_encode<'py>(py: Python<'py>, events: PyReadonlyArray1<'py, u8>, width: u32, height: u32) -> PyResult<Bound<'py, PyArray1<u8>>> {
    let ev = events_of(&events)?;
    let out = py.detach(|| unievent_store::encode(ev, width, height)).map_err(err)?;
    Ok(PyArray1::from_vec(py, out))
}

#[pyfunction]
fn store_write(py: Python<'_>, path: &str, events: PyReadonlyArray1<'_, u8>, width: u32, height: u32) -> PyResult<u64> {
    let ev = events_of(&events)?;
    py.detach(|| {
        let b = unievent_store::encode(ev, width, height)?;
        std::fs::write(path, &b)?;
        Ok::<u64, Error>(b.len() as u64)
    })
    .map_err(err)
}

#[pyfunction]
fn store_decode<'py>(py: Python<'py>, data: PyReadonlyArray1<'py, u8>) -> PyResult<Bound<'py, PyArray1<u8>>> {
    let b = bytes_of(&data)?;
    let ev = py.detach(|| unievent_store::decode(b)).map_err(err)?;
    Ok(bytes_array(py, ev))
}

#[pyclass(name = "StoreReader")]
pub struct PyStore(Mutex<Store>);

#[pymethods]
impl PyStore {
    #[new]
    fn new(py: Python<'_>, path: &str) -> PyResult<Self> {
        let s = py.detach(|| Store::open(path)).map_err(err)?;
        Ok(PyStore(Mutex::new(s)))
    }

    fn read<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<u8>>> {
        let ev = py.detach(|| self.0.lock().unwrap().read_all()).map_err(err)?;
        Ok(bytes_array(py, ev))
    }

    fn window<'py>(&self, py: Python<'py>, t0: i64, t1: i64) -> PyResult<Bound<'py, PyArray1<u8>>> {
        let ev = py.detach(|| self.0.lock().unwrap().window(t0, t1)).map_err(err)?;
        Ok(bytes_array(py, ev))
    }

    fn blocks_for(&self, t0: i64, t1: i64) -> (usize, usize) {
        self.0.lock().unwrap().blocks_for(t0, t1)
    }

    fn directory<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u64>> {
        let g = self.0.lock().unwrap();
        let v: Vec<u64> = g.dir.iter().flat_map(|e| [e.offset, e.first, e.t_min as u64, e.t_max as u64]).collect();
        PyArray1::from_vec(py, v)
    }

    #[getter]
    fn events(&self) -> u64 {
        self.0.lock().unwrap().header.events
    }

    #[getter]
    fn blocks(&self) -> u64 {
        self.0.lock().unwrap().header.blocks
    }

    #[getter]
    fn width(&self) -> u32 {
        self.0.lock().unwrap().header.width
    }

    #[getter]
    fn height(&self) -> u32 {
        self.0.lock().unwrap().header.height
    }

    #[getter]
    fn t_min(&self) -> i64 {
        self.0.lock().unwrap().header.t_min
    }

    #[getter]
    fn t_max(&self) -> i64 {
        self.0.lock().unwrap().header.t_max
    }
}

fn level_of(level: &str) -> PyResult<Level> {
    match level {
        "fast" => Ok(Level::Fast),
        "max" => Ok(Level::Max),
        "ctx" => Ok(Level::Ctx),
        _ => Err(PyValueError::new_err("level must be 'fast' or 'max'")),
    }
}

#[pyfunction]
#[pyo3(signature = (events, width, height, level = "max"))]
fn store2_encode<'py>(py: Python<'py>, events: PyReadonlyArray1<'py, u8>, width: u32, height: u32, level: &str) -> PyResult<Bound<'py, PyArray1<u8>>> {
    let ev = events_of(&events)?;
    let lv = level_of(level)?;
    let out = py.detach(|| oes2::encode2(ev, width, height, lv));
    Ok(PyArray1::from_vec(py, out))
}

#[pyfunction]
#[pyo3(signature = (path, events, width, height, level = "max"))]
fn store2_write(py: Python<'_>, path: &str, events: PyReadonlyArray1<'_, u8>, width: u32, height: u32, level: &str) -> PyResult<u64> {
    let ev = events_of(&events)?;
    let lv = level_of(level)?;
    py.detach(|| {
        let b = oes2::encode2(ev, width, height, lv);
        std::fs::write(path, &b)?;
        Ok::<u64, Error>(b.len() as u64)
    })
    .map_err(err)
}

#[pyfunction]
fn store2_decode<'py>(py: Python<'py>, data: PyReadonlyArray1<'py, u8>) -> PyResult<Bound<'py, PyArray1<u8>>> {
    let b = bytes_of(&data)?;
    let ev = py.detach(|| oes2::decode2(b)).map_err(err)?;
    Ok(bytes_array(py, ev))
}

#[pyclass(name = "Store2Reader")]
pub struct PyStore2(Mutex<Store2>);

#[pymethods]
impl PyStore2 {
    #[new]
    fn new(py: Python<'_>, path: &str) -> PyResult<Self> {
        let s = py.detach(|| Store2::open(path)).map_err(err)?;
        Ok(PyStore2(Mutex::new(s)))
    }

    fn read<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<u8>>> {
        let ev = py.detach(|| self.0.lock().unwrap().read_all()).map_err(err)?;
        Ok(bytes_array(py, ev))
    }

    fn window<'py>(&self, py: Python<'py>, t0: i64, t1: i64) -> PyResult<Bound<'py, PyArray1<u8>>> {
        let ev = py.detach(|| self.0.lock().unwrap().window(t0, t1)).map_err(err)?;
        Ok(bytes_array(py, ev))
    }

    fn blocks_for(&self, t0: i64, t1: i64) -> (usize, usize) {
        self.0.lock().unwrap().blocks_for(t0, t1)
    }

    fn directory<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u64>> {
        let g = self.0.lock().unwrap();
        let v: Vec<u64> = g.offsets.iter().zip(g.t0.iter()).flat_map(|(&o, &t)| [o, t as u64]).collect();
        PyArray1::from_vec(py, v)
    }

    #[getter]
    fn events(&self) -> u64 {
        self.0.lock().unwrap().header.events
    }

    #[getter]
    fn blocks(&self) -> u64 {
        self.0.lock().unwrap().header.blocks
    }

    #[getter]
    fn width(&self) -> u32 {
        self.0.lock().unwrap().header.width
    }

    #[getter]
    fn height(&self) -> u32 {
        self.0.lock().unwrap().header.height
    }

    #[getter]
    fn monotonic(&self) -> bool {
        self.0.lock().unwrap().header.monotonic
    }
}

fn level5_of(level: &str) -> PyResult<Level5> {
    match level {
        "fast" => Ok(Level5::Fast),
        "max" => Ok(Level5::Max),
        _ => Err(PyValueError::new_err("level must be 'fast' or 'max'")),
    }
}

#[pyfunction]
#[pyo3(signature = (events, width, height, level = "fast"))]
fn store5_encode<'py>(py: Python<'py>, events: PyReadonlyArray1<'py, u8>, width: u32, height: u32, level: &str) -> PyResult<Bound<'py, PyArray1<u8>>> {
    let ev = events_of(&events)?;
    let lv = level5_of(level)?;
    let out = py.detach(|| oes5::encode5(ev, width, height, lv));
    Ok(PyArray1::from_vec(py, out))
}

#[pyfunction]
#[pyo3(signature = (path, events, width, height, level = "fast"))]
fn store5_write(py: Python<'_>, path: &str, events: PyReadonlyArray1<'_, u8>, width: u32, height: u32, level: &str) -> PyResult<u64> {
    let ev = events_of(&events)?;
    let lv = level5_of(level)?;
    py.detach(|| {
        let b = oes5::encode5(ev, width, height, lv);
        std::fs::write(path, &b)?;
        Ok::<u64, Error>(b.len() as u64)
    })
    .map_err(err)
}

#[pyfunction]
fn store5_decode<'py>(py: Python<'py>, data: PyReadonlyArray1<'py, u8>) -> PyResult<Bound<'py, PyArray1<u8>>> {
    let b = bytes_of(&data)?;
    let ev = py.detach(|| oes5::decode5(b)).map_err(err)?;
    Ok(bytes_array(py, ev))
}

#[pyclass(name = "Store5Reader")]
pub struct PyStore5(Mutex<Store5>);

#[pymethods]
impl PyStore5 {
    #[new]
    fn new(py: Python<'_>, path: &str) -> PyResult<Self> {
        let s = py.detach(|| Store5::open(path)).map_err(err)?;
        Ok(PyStore5(Mutex::new(s)))
    }

    fn read<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<u8>>> {
        let ev = py.detach(|| self.0.lock().unwrap().read_all()).map_err(err)?;
        Ok(bytes_array(py, ev))
    }

    fn window<'py>(&self, py: Python<'py>, t0: i64, t1: i64) -> PyResult<Bound<'py, PyArray1<u8>>> {
        let ev = py.detach(|| self.0.lock().unwrap().window(t0, t1)).map_err(err)?;
        Ok(bytes_array(py, ev))
    }

    fn blocks_for(&self, t0: i64, t1: i64) -> (usize, usize) {
        self.0.lock().unwrap().blocks_for(t0, t1)
    }

    fn directory<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u64>> {
        let g = self.0.lock().unwrap();
        let v: Vec<u64> = g.offsets.iter().zip(g.t0.iter()).flat_map(|(&o, &t)| [o, t as u64]).collect();
        PyArray1::from_vec(py, v)
    }

    #[getter]
    fn events(&self) -> u64 {
        self.0.lock().unwrap().header.events
    }

    #[getter]
    fn blocks(&self) -> u64 {
        self.0.lock().unwrap().header.blocks
    }

    #[getter]
    fn width(&self) -> u32 {
        self.0.lock().unwrap().header.width
    }

    #[getter]
    fn height(&self) -> u32 {
        self.0.lock().unwrap().header.height
    }

    #[getter]
    fn monotonic(&self) -> bool {
        self.0.lock().unwrap().header.monotonic
    }
}


fn level6_of(s: &str) -> PyResult<Level6> {
    match s {
        "fast" | "0" => Ok(Level6::Fast),
        "max" | "1" => Ok(Level6::Max),
        _ => Err(PyValueError::new_err(format!("unknown store6 level {s:?}; expected fast or max"))),
    }
}

#[pyfunction]
#[pyo3(signature = (events, width, height, level = "max"))]
fn store6_encode<'py>(py: Python<'py>, events: PyReadonlyArray1<'py, u8>, width: u32, height: u32, level: &str) -> PyResult<Bound<'py, PyArray1<u8>>> {
    let ev = events_of(&events)?;
    let lv = level6_of(level)?;
    let out = py.detach(|| oes6::encode6(ev, width, height, lv));
    Ok(PyArray1::from_vec(py, out))
}

#[pyfunction]
#[pyo3(signature = (path, events, width, height, level = "max"))]
fn store6_write(py: Python<'_>, path: &str, events: PyReadonlyArray1<'_, u8>, width: u32, height: u32, level: &str) -> PyResult<u64> {
    let ev = events_of(&events)?;
    let lv = level6_of(level)?;
    py.detach(|| {
        let b = oes6::encode6(ev, width, height, lv);
        std::fs::write(path, &b)?;
        Ok::<u64, Error>(b.len() as u64)
    })
    .map_err(err)
}

#[pyfunction]
fn store6_decode<'py>(py: Python<'py>, data: PyReadonlyArray1<'py, u8>) -> PyResult<Bound<'py, PyArray1<u8>>> {
    let b = bytes_of(&data)?;
    let ev = py.detach(|| oes6::decode6(b)).map_err(err)?;
    Ok(bytes_array(py, ev))
}

#[pyclass(name = "Store6Reader")]
pub struct PyStore6(Mutex<Store6>);

#[pymethods]
impl PyStore6 {
    #[new]
    fn new(py: Python<'_>, path: &str) -> PyResult<Self> {
        let s = py.detach(|| Store6::open(path)).map_err(err)?;
        Ok(PyStore6(Mutex::new(s)))
    }

    fn read<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<u8>>> {
        let ev = py.detach(|| self.0.lock().unwrap().read_all()).map_err(err)?;
        Ok(bytes_array(py, ev))
    }

    fn window<'py>(&self, py: Python<'py>, t0: i64, t1: i64) -> PyResult<Bound<'py, PyArray1<u8>>> {
        let ev = py.detach(|| self.0.lock().unwrap().window(t0, t1)).map_err(err)?;
        Ok(bytes_array(py, ev))
    }

    fn blocks_for(&self, t0: i64, t1: i64) -> (usize, usize) {
        self.0.lock().unwrap().blocks_for(t0, t1)
    }

    fn directory<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u64>> {
        let g = self.0.lock().unwrap();
        let v: Vec<u64> = g.offsets.iter().zip(g.t0.iter()).flat_map(|(&o, &t)| [o, t as u64]).collect();
        PyArray1::from_vec(py, v)
    }

    #[getter]
    fn events(&self) -> u64 {
        self.0.lock().unwrap().header.events
    }

    #[getter]
    fn blocks(&self) -> u64 {
        self.0.lock().unwrap().header.blocks
    }

    #[getter]
    fn width(&self) -> u32 {
        self.0.lock().unwrap().header.width
    }

    #[getter]
    fn height(&self) -> u32 {
        self.0.lock().unwrap().header.height
    }

    #[getter]
    fn monotonic(&self) -> bool {
        self.0.lock().unwrap().header.monotonic
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(store_encode, m)?)?;
    m.add_function(wrap_pyfunction!(store_write, m)?)?;
    m.add_function(wrap_pyfunction!(store_decode, m)?)?;
    m.add_class::<PyStore>()?;
    m.add_function(wrap_pyfunction!(store2_encode, m)?)?;
    m.add_function(wrap_pyfunction!(store2_write, m)?)?;
    m.add_function(wrap_pyfunction!(store2_decode, m)?)?;
    m.add_class::<PyStore2>()?;
    m.add_function(wrap_pyfunction!(store5_encode, m)?)?;
    m.add_function(wrap_pyfunction!(store5_write, m)?)?;
    m.add_function(wrap_pyfunction!(store5_decode, m)?)?;
    m.add_class::<PyStore5>()?;
    m.add_function(wrap_pyfunction!(store6_encode, m)?)?;
    m.add_function(wrap_pyfunction!(store6_write, m)?)?;
    m.add_function(wrap_pyfunction!(store6_decode, m)?)?;
    m.add_class::<PyStore6>()?;
    Ok(())
}
