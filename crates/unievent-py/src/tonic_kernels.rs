use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::exceptions::{PyIndexError, PyValueError};
use pyo3::prelude::*;

fn axis(v: i64, size: usize) -> Result<usize, String> {
    let s = size as i64;
    if v < -s || v >= s {
        return Err(format!("index {v} is out of bounds for axis with size {size}"));
    }
    Ok(if v < 0 { (v + s) as usize } else { v as usize })
}

fn grid(width: usize, height: usize) -> PyResult<usize> {
    width.checked_mul(height).filter(|&n| n <= 1 << 31).ok_or_else(|| PyValueError::new_err(format!("sensor {width}x{height} is too large")))
}

fn denoise(x: &[i64], y: &[i64], t: &[f64], stamp: &[f64], filter_time: f64, w: usize, h: usize) -> Result<Vec<bool>, String> {
    let mut mem = vec![filter_time; w * h];
    let (wi, hi) = (w as i64, h as i64);
    let mut keep = vec![false; x.len()];
    for i in 0..x.len() {
        let (xr, yr, ti) = (x[i], y[i], t[i]);
        let at = |a: i64, b: i64| -> Result<usize, String> { Ok(axis(a, w)? * h + axis(b, h)?) };
        mem[at(xr, yr)?] = stamp[i];
        keep[i] = (xr > 0 && mem[at(xr - 1, yr)?] > ti)
            || (xr < wi - 1 && mem[at(xr + 1, yr)?] > ti)
            || (yr > 0 && mem[at(xr, yr - 1)?] > ti)
            || (yr < hi - 1 && mem[at(xr, yr + 1)?] > ti);
    }
    Ok(keep)
}

fn refractory(x: &[i64], y: &[i64], t: &[f64], period: f64, w: usize, h: usize) -> Result<Vec<bool>, String> {
    let mut mem = vec![0.0 - period; w * h];
    let mut keep = vec![false; x.len()];
    for i in 0..x.len() {
        let k = axis(x[i], w)? * h + axis(y[i], h)?;
        keep[i] = t[i] - mem[k] > period;
        mem[k] = t[i];
    }
    Ok(keep)
}

/// Tonic 1.7 `denoise_numpy` in stream order: one boolean per event. `stamp` is `t + filter_time` in the caller's
/// dtype, cast to float64, exactly as Tonic stores it.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn _tonic_denoise_mask<'py>(py: Python<'py>, x: PyReadonlyArray1<'py, i64>, y: PyReadonlyArray1<'py, i64>, t: PyReadonlyArray1<'py, f64>, stamp: PyReadonlyArray1<'py, f64>, filter_time: f64, width: usize, height: usize) -> PyResult<Bound<'py, PyArray1<bool>>> {
    grid(width, height)?;
    let (x, y, t, s) = (x.as_slice()?, y.as_slice()?, t.as_slice()?, stamp.as_slice()?);
    if y.len() != x.len() || t.len() != x.len() || s.len() != x.len() {
        return Err(PyValueError::new_err("x, y, t and stamp differ in length"));
    }
    let keep = py.detach(|| denoise(x, y, t, s, filter_time, width, height)).map_err(PyIndexError::new_err)?;
    Ok(PyArray1::from_vec(py, keep))
}

/// Tonic 1.7 `refractory_period_numpy` in stream order: one boolean per event.
#[pyfunction]
pub fn _tonic_refractory_mask<'py>(py: Python<'py>, x: PyReadonlyArray1<'py, i64>, y: PyReadonlyArray1<'py, i64>, t: PyReadonlyArray1<'py, f64>, period: f64, width: usize, height: usize) -> PyResult<Bound<'py, PyArray1<bool>>> {
    grid(width, height)?;
    let (x, y, t) = (x.as_slice()?, y.as_slice()?, t.as_slice()?);
    if y.len() != x.len() || t.len() != x.len() {
        return Err(PyValueError::new_err("x, y and t differ in length"));
    }
    let keep = py.detach(|| refractory(x, y, t, period, width, height)).map_err(PyIndexError::new_err)?;
    Ok(PyArray1::from_vec(py, keep))
}

fn voxel(x: &[i64], y: &[i64], t: &[f64], pol: &[f64], t0: f64, span: f64, bins: i64, w: i64, h: i64) -> Result<Vec<f64>, String> {
    let plane = w * h;
    let size = (bins * plane) as usize;
    let mut grid = vec![0.0f64; size];
    let n = bins as f64;
    let at = |k: i64| -> Result<usize, String> { axis(k, size) };
    for side in 0..2 {
        for i in 0..x.len() {
            let ts = n * (t[i] - t0) / span;
            let ti = ts as i64;
            let dt = ts - ti as f64;
            let base = x[i] + y[i] * w;
            if side == 0 {
                if ti < bins {
                    grid[at(base + ti * plane)?] += pol[i] * (1.0 - dt);
                }
            } else if ti + 1 < bins {
                grid[at(base + (ti + 1) * plane)?] += pol[i] * dt;
            }
        }
    }
    Ok(grid)
}

/// Tonic 1.7 `to_voxel_grid_numpy`: the same float64 arithmetic and the same summation order as its two
/// `np.add.at` passes, flattened `(bins, 1, h, w)`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn _tonic_voxel_grid<'py>(py: Python<'py>, x: PyReadonlyArray1<'py, i64>, y: PyReadonlyArray1<'py, i64>, t: PyReadonlyArray1<'py, f64>, pol: PyReadonlyArray1<'py, f64>, t0: f64, span: f64, bins: i64, width: i64, height: i64) -> PyResult<Bound<'py, PyArray1<f64>>> {
    if bins <= 0 || width <= 0 || height <= 0 {
        return Err(PyValueError::new_err("bins, width and height must be positive"));
    }
    grid(width as usize, (height * bins) as usize)?;
    let (x, y, t, pol) = (x.as_slice()?, y.as_slice()?, t.as_slice()?, pol.as_slice()?);
    if y.len() != x.len() || t.len() != x.len() || pol.len() != x.len() {
        return Err(PyValueError::new_err("x, y, t and pol differ in length"));
    }
    let out = py.detach(|| voxel(x, y, t, pol, t0, span, bins, width, height)).map_err(PyIndexError::new_err)?;
    Ok(PyArray1::from_vec(py, out))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(_tonic_voxel_grid, m)?)?;
    m.add_function(wrap_pyfunction!(_tonic_denoise_mask, m)?)?;
    m.add_function(wrap_pyfunction!(_tonic_refractory_mask, m)?)?;
    Ok(())
}
