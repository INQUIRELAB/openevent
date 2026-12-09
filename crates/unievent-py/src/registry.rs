use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::path::PathBuf;

/// Locate one split of a dataset under `root`; returns `(path, sha256, downloaded)` and downloads only with `download=True`.
#[pyfunction]
#[pyo3(signature = (dataset, split, root, *, download = false))]
pub fn fetch_dataset(py: Python<'_>, dataset: String, split: String, root: PathBuf, download: bool) -> PyResult<(PathBuf, String, bool)> {
    let f = py.detach(|| unievent_datasets::registry::fetch(&dataset, &split, &root, download)).map_err(PyValueError::new_err)?;
    Ok((f.path, f.sha256, f.downloaded))
}

/// The dataset names in the registry.
#[pyfunction]
#[pyo3(signature = (dataset, split, root, *, download = false, limit = None))]
pub fn fetch_dataset_all(py: Python<'_>, dataset: String, split: String, root: PathBuf, download: bool, limit: Option<usize>) -> PyResult<Vec<(PathBuf, String, bool)>> {
    let v = py
        .detach(|| -> Result<Vec<_>, String> {
            let parts = unievent_datasets::registry::parts(&dataset, &split)?;
            parts.into_iter().take(limit.unwrap_or(usize::MAX)).map(|r| unievent_datasets::registry::fetch_remote(r, &root, download)).collect()
        })
        .map_err(PyValueError::new_err)?;
    Ok(v.into_iter().map(|f| (f.path, f.sha256, f.downloaded)).collect())
}

#[pyfunction]
pub fn dataset_read_options(dataset: &str) -> (Option<(u16, u16)>, Option<&'static str>, Option<&'static str>, Option<&'static str>, Option<&'static str>) {
    unievent_datasets::registry::read_options(dataset)
}

#[pyfunction]
pub fn dataset_names() -> Vec<String> {
    unievent_datasets::registry::names()
}
