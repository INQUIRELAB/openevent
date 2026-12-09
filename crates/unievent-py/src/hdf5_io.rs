//! Preserve concrete HDF5 OS causes before protected worker format strings.
use std::fmt;
use std::ops::{Deref, DerefMut};
use std::path::Path;
use unievent_core::Sink;

#[derive(Debug)]
pub struct Error(String);
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { f.write_str(&self.0) }
}
impl std::error::Error for Error {}

pub struct Hdf5Reader {
    inner: unievent_hdf5::Hdf5Reader,
    path: String,
}

impl Hdf5Reader {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, Error> {
        let path = path.as_ref();
        let filename = path.to_string_lossy().into_owned();
        unievent_hdf5::Hdf5Reader::open(path).map(|inner| Self { inner, path: filename.clone() }).map_err(|error| Error(crate::io_message(error, filename)))
    }

    pub fn decode_all<S: Sink>(&mut self, sink: &mut S) -> Result<(), Error> {
        self.inner.decode_all(sink).map_err(|error| Error(crate::io_message(error, &self.path)))
    }
}

impl Deref for Hdf5Reader {
    type Target = unievent_hdf5::Hdf5Reader;
    fn deref(&self) -> &Self::Target { &self.inner }
}
impl DerefMut for Hdf5Reader {
    fn deref_mut(&mut self) -> &mut Self::Target { &mut self.inner }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pyo3::prelude::*;
    #[test]
    fn today_hdf5_error_survives_worker_context() {
        pyo3::Python::initialize();
        let missing = std::env::temp_dir().join(format!("event-vision-sdk-absent-{}.hdf5", std::process::id()));
        let path = missing.to_str().unwrap();
        let error = Hdf5Reader::open(path).err().expect("fixture must be absent");
        let error = crate::read_error(format!("{path}: {error}"));
        pyo3::Python::attach(|py| {
            let value = error.value(py);
            let errno = value.getattr("errno").unwrap().extract::<Option<i32>>().unwrap();
            let filename = value.getattr("filename").unwrap().extract::<Option<String>>().unwrap();
            assert_eq!(errno, Some(2), "HDF5_WORKER_MUST_KEEP_OS_ERROR");
            assert_eq!(filename.as_deref(), Some(path));
        });
    }
}
