use numpy::{Element, PyArray1, PyArrayMethods, PyReadonlyArray1, PyUntypedArrayMethods};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyString};

const RESERVED: &[&str] = &["lengths", "mask", "offsets", "batch"];

fn column<'py, T: Element + Copy>(py: Python<'py>, name: &str, cols: &[Bound<'py, PyAny>], lengths: &[usize], packed: bool, pad: T) -> PyResult<Option<Bound<'py, PyAny>>> {
    let mut views = Vec::with_capacity(cols.len());
    for (i, c) in cols.iter().enumerate() {
        match c.extract::<PyReadonlyArray1<'py, T>>() {
            Ok(a) => views.push(a),
            Err(_) if i == 0 => return Ok(None),
            Err(_) => return Err(PyTypeError::new_err(format!("collate: column '{name}' of sample {i} has a different dtype from sample 0"))),
        }
    }
    let width = lengths.iter().copied().max().unwrap_or(0);
    let total: usize = lengths.iter().sum();
    let mut out = if packed { Vec::with_capacity(total) } else { vec![pad; width * cols.len()] };
    for (row, v) in views.iter().enumerate() {
        let a = v.as_array();
        if packed {
            out.extend(a.iter().copied());
        } else {
            for (j, x) in a.iter().enumerate() {
                out[row * width + j] = *x;
            }
        }
    }
    let arr = PyArray1::from_vec(py, out);
    Ok(Some(if packed { arr.into_any() } else { arr.reshape([cols.len(), width])?.into_any() }))
}

fn any_column<'py>(py: Python<'py>, name: &str, cols: &[Bound<'py, PyAny>], lengths: &[usize], packed: bool, pad: i64) -> PyResult<Bound<'py, PyAny>> {
    macro_rules! try_types {
        ($($t:ty),*) => {
            $(if let Some(a) = column::<$t>(py, name, cols, lengths, packed, pad as $t)? { return Ok(a); })*
        };
    }
    try_types!(u8, i8, u16, i16, u32, i32, u64, i64, f32, f64);
    if let Some(a) = column::<bool>(py, name, cols, lengths, packed, pad != 0)? {
        return Ok(a);
    }
    Err(PyTypeError::new_err(format!("collate: column '{name}' must be a 1-D numeric array")))
}

/// Collate samples of variable-length 1-D columns: padded to the longest with `lengths` and `mask`,
/// or with `packed=True` joined with `offsets`; `pad_value` fills the padding.
#[pyfunction]
#[pyo3(signature = (samples, *, packed=false, pad_value=0))]
pub fn collate_events<'py>(py: Python<'py>, samples: Vec<Bound<'py, PyDict>>, packed: bool, pad_value: i64) -> PyResult<Bound<'py, PyDict>> {
    let Some(first) = samples.first() else { return Err(PyValueError::new_err("collate: empty batch")) };
    let names: Vec<String> = first.keys().iter().map(|k| k.extract()).collect::<PyResult<_>>()?;
    if names.is_empty() {
        return Err(PyValueError::new_err("collate: a sample has no columns"));
    }
    if let Some(r) = names.iter().find(|n| RESERVED.contains(&n.as_str())) {
        return Err(PyValueError::new_err(format!("collate: column name '{r}' is reserved for the batch layout")));
    }
    let mut lengths = Vec::with_capacity(samples.len());
    let mut cols: Vec<Vec<Bound<'py, PyAny>>> = vec![Vec::with_capacity(samples.len()); names.len()];
    for (i, s) in samples.iter().enumerate() {
        if s.len() != names.len() {
            return Err(PyValueError::new_err(format!("collate: sample {i} has columns {:?}, sample 0 has {names:?}", s.keys())));
        }
        let mut len = None;
        for (j, n) in names.iter().enumerate() {
            let c = s.get_item(n)?.ok_or_else(|| PyValueError::new_err(format!("collate: sample {i} has no column '{n}'")))?;
            let shape = c.getattr("shape").and_then(|v| v.extract::<Vec<usize>>()).map_err(|_| PyTypeError::new_err(format!("collate: column '{n}' of sample {i} is not an array")))?;
            let [l] = shape[..] else { return Err(PyValueError::new_err(format!("collate: column '{n}' of sample {i} is not 1-D (shape {shape:?})"))) };
            if *len.get_or_insert(l) != l {
                return Err(PyValueError::new_err(format!("collate: columns of sample {i} differ in length")));
            }
            cols[j].push(c);
        }
        lengths.push(len.unwrap_or(0));
    }
    let out = PyDict::new(py);
    for (n, c) in names.iter().zip(&cols) {
        out.set_item(PyString::new(py, n), any_column(py, n, c, &lengths, packed, pad_value)?)?;
    }
    let lens: Vec<i64> = lengths.iter().map(|&l| l as i64).collect();
    if packed {
        let mut offsets = Vec::with_capacity(lens.len() + 1);
        offsets.push(0i64);
        let mut batch = Vec::with_capacity(lengths.iter().sum());
        for (i, &l) in lengths.iter().enumerate() {
            offsets.push(offsets[i] + l as i64);
            batch.extend(std::iter::repeat_n(i as i64, l));
        }
        out.set_item("offsets", PyArray1::from_vec(py, offsets))?;
        out.set_item("batch", PyArray1::from_vec(py, batch))?;
    } else {
        let width = lengths.iter().copied().max().unwrap_or(0);
        let mut mask = vec![false; width * lengths.len()];
        for (i, &l) in lengths.iter().enumerate() {
            mask[i * width..i * width + l].fill(true);
        }
        out.set_item("mask", PyArray1::from_vec(py, mask).reshape([lengths.len(), width])?)?;
    }
    out.set_item("lengths", PyArray1::from_vec(py, lens))?;
    Ok(out)
}
