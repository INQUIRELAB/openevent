//! Zero-copy DLPack export of event columns, representation tensors and device arrays, as v0.8 `DLManagedTensor`
//! or v1.0 `DLManagedTensorVersioned` capsules.

use crate::buf::{ChunkData, Cols, Piece};
use pyo3::exceptions::{PyBufferError, PyKeyError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};
use std::ffi::{c_void, CStr};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

const LEGACY: &CStr = c"dltensor";
const VERSIONED: &CStr = c"dltensor_versioned";
const READ_ONLY: u64 = 1;
const IS_COPIED: u64 = 2;
pub(crate) const CPU: (i32, i32) = (1, 0);

#[repr(C)]
#[derive(Clone, Copy)]
struct DlDevice {
    device_type: i32,
    device_id: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DlDataType {
    code: u8,
    bits: u8,
    lanes: u16,
}

#[repr(C)]
struct DlTensor {
    data: *mut c_void,
    device: DlDevice,
    ndim: i32,
    dtype: DlDataType,
    shape: *mut i64,
    strides: *mut i64,
    byte_offset: u64,
}

#[repr(C)]
struct DlManaged {
    tensor: DlTensor,
    ctx: *mut c_void,
    deleter: Option<unsafe extern "C" fn(*mut DlManaged)>,
}

#[repr(C)]
struct DlVersion {
    major: u32,
    minor: u32,
}

#[repr(C)]
struct DlManagedVersioned {
    version: DlVersion,
    ctx: *mut c_void,
    deleter: Option<unsafe extern "C" fn(*mut DlManagedVersioned)>,
    flags: u64,
    tensor: DlTensor,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Dt {
    F32,
    I64,
    U16,
    U8,
    I16,
}

impl Dt {
    fn dl(self) -> DlDataType {
        let (code, bits) = match self {
            Dt::F32 => (2, 32),
            Dt::I64 => (0, 64),
            Dt::U16 => (1, 16),
            Dt::U8 => (1, 8),
            Dt::I16 => (0, 16),
        };
        DlDataType { code, bits, lanes: 1 }
    }

    fn size(self) -> usize {
        match self {
            Dt::F32 => 4,
            Dt::I64 => 8,
            Dt::U16 | Dt::I16 => 2,
            Dt::U8 => 1,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Dt::F32 => "float32",
            Dt::I64 => "int64",
            Dt::U16 => "uint16",
            Dt::U8 => "uint8",
            Dt::I16 => "int16",
        }
    }
}

/// What keeps exported memory alive: a shared decode chunk, a vector moved out of Rust, or a device buffer.
#[allow(dead_code)]
pub(crate) enum Storage {
    SharedChunk(Arc<ChunkData>),
    OwnedF32(Vec<f32>),
    OwnedI64(Vec<i64>),
    OwnedU16(Vec<u16>),
    OwnedU8(Vec<u8>),
    OwnedI16(Vec<i16>),
    Device(Arc<dyn Send + Sync>),
}

pub(crate) trait Owned: Copy + Send + Sync + 'static {
    const DT: Dt;
    fn store(v: Vec<Self>) -> Storage;
}

macro_rules! owned {
    ($t:ty, $dt:ident, $var:ident) => {
        impl Owned for $t {
            const DT: Dt = Dt::$dt;
            fn store(v: Vec<Self>) -> Storage {
                Storage::$var(v)
            }
        }
    };
}
owned!(f32, F32, OwnedF32);
owned!(i64, I64, OwnedI64);
owned!(u16, U16, OwnedU16);
owned!(u8, U8, OwnedU8);
owned!(i16, I16, OwnedI16);

/// One exportable tensor: its storage, first element, dtype, device, shape and element strides.
pub(crate) struct DlPackContext {
    _storage: Storage,
    ptr: usize,
    dt: Dt,
    device: (i32, i32),
    shape: Vec<i64>,
    strides: Vec<i64>,
    read_only: bool,
    sealed: bool,
}

fn packed_strides(shape: &[i64]) -> Vec<i64> {
    let mut s = vec![1i64; shape.len()];
    for k in (0..shape.len().saturating_sub(1)).rev() {
        s[k] = s[k + 1] * shape[k + 1];
    }
    s
}

impl DlPackContext {
    /// Moves `v` into a writable C-ordered tensor of `shape`; no element is copied.
    pub(crate) fn owned<T: Owned>(v: Vec<T>, shape: &[usize]) -> PyResult<Self> {
        let shape: Vec<i64> = shape.iter().map(|&d| d as i64).collect();
        if shape.iter().product::<i64>() as usize != v.len() {
            return Err(PyValueError::new_err(format!("shape {shape:?} does not hold {} elements", v.len())));
        }
        let ptr = v.as_ptr() as usize;
        Ok(Self { _storage: T::store(v), ptr, dt: T::DT, device: CPU, strides: packed_strides(&shape), shape, read_only: false, sealed: true })
    }

    /// A read-only view of one column of `piece`, sealed at the page level where the platform allows.
    pub(crate) fn column(piece: &Piece, field: &str) -> PyResult<Self> {
        let data = piece.data.clone();
        let (a, n) = (piece.off, piece.len as i64);
        let (ptr, dt, stride, sealed) = match &data.cols {
            Cols::Soa { x, y, p, t } => match field {
                "x" => { let (p0, s) = seal_ptr(x); (p0 + 2 * a, Dt::U16, 1, s) }
                "y" => { let (p0, s) = seal_ptr(y); (p0 + 2 * a, Dt::U16, 1, s) }
                "p" => { let (p0, s) = seal_ptr(p); (p0 + a, Dt::U8, 1, s) }
                "t" => { let (p0, s) = seal_ptr(t); (p0 + 8 * a, Dt::I64, 1, s) }
                o => return Err(PyKeyError::new_err(format!("no column '{o}'; columns are x, y, p, t"))),
            },
            Cols::Aos(r) => {
                let (p0, s) = seal_ptr(r);
                let base = p0 + 16 * a;
                match field {
                    "x" => (base, Dt::U16, 8, s),
                    "y" => (base + 2, Dt::U16, 8, s),
                    "p" => (base + 4, Dt::I16, 8, s),
                    "t" => (base + 8, Dt::I64, 2, s),
                    o => return Err(PyKeyError::new_err(format!("no column '{o}'; columns are x, y, p, t"))),
                }
            }
        };
        Ok(Self { _storage: Storage::SharedChunk(data), ptr, dt, device: CPU, shape: vec![n], strides: vec![stride], read_only: true, sealed: sealed || n == 0 })
    }

    /// A device tensor kept alive by `keep`.
    pub(crate) fn device(keep: Arc<dyn Send + Sync>, ptr: usize, float32: bool, device: (i32, i32), shape: &[i64]) -> Self {
        let dt = if float32 { Dt::F32 } else { Dt::U8 };
        Self { _storage: Storage::Device(keep), ptr, dt, device, shape: shape.to_vec(), strides: packed_strides(shape), read_only: false, sealed: true }
    }

    fn elements(&self) -> usize {
        self.shape.iter().product::<i64>().max(0) as usize
    }

    fn offsets(&self) -> Vec<isize> {
        let mut out = Vec::with_capacity(self.elements());
        let mut idx = vec![0i64; self.shape.len()];
        for _ in 0..self.elements() {
            out.push(idx.iter().zip(&self.strides).map(|(i, s)| i * s).sum::<i64>() as isize);
            for k in (0..idx.len()).rev() {
                idx[k] += 1;
                if idx[k] < self.shape[k] {
                    break;
                }
                idx[k] = 0;
            }
        }
        out
    }

    fn gather<T: Owned>(&self) -> Vec<T> {
        let base = self.ptr as *const T;
        if self.strides == packed_strides(&self.shape) {
            return unsafe { std::slice::from_raw_parts(base, self.elements()) }.to_vec();
        }
        self.offsets().into_iter().map(|o| unsafe { *base.offset(o) }).collect()
    }

    /// A writable C-ordered copy on the CPU.
    pub(crate) fn copied(&self) -> PyResult<Self> {
        if self.device != CPU {
            return Err(PyBufferError::new_err("a device tensor is exported without a copy; copy=True is not supported"));
        }
        let shape: Vec<usize> = self.shape.iter().map(|&d| d as usize).collect();
        match self.dt {
            Dt::F32 => Self::owned(self.gather::<f32>(), &shape),
            Dt::I64 => Self::owned(self.gather::<i64>(), &shape),
            Dt::U16 => Self::owned(self.gather::<u16>(), &shape),
            Dt::U8 => Self::owned(self.gather::<u8>(), &shape),
            Dt::I16 => Self::owned(self.gather::<i16>(), &shape),
        }
    }

    fn as_i64(&self) -> Vec<i64> {
        match self.dt {
            Dt::F32 => self.gather::<f32>().into_iter().map(|v| v as i64).collect(),
            Dt::I64 => self.gather::<i64>(),
            Dt::U16 => self.gather::<u16>().into_iter().map(i64::from).collect(),
            Dt::U8 => self.gather::<u8>().into_iter().map(i64::from).collect(),
            Dt::I16 => self.gather::<i16>().into_iter().map(i64::from).collect(),
        }
    }
}

fn seal_ptr<T: 'static>(b: &crate::buf::Buf<T>) -> (usize, bool) {
    let sealed = b.seal_always();
    (b.shown().as_ptr() as usize, sealed)
}

struct Keep {
    _ctx: Arc<DlPackContext>,
    shape: Vec<i64>,
    strides: Vec<i64>,
}

unsafe extern "C" fn delete_legacy(p: *mut DlManaged) {
    let m = Box::from_raw(p);
    drop(Box::from_raw(m.ctx as *mut Keep));
}

unsafe extern "C" fn delete_versioned(p: *mut DlManagedVersioned) {
    let m = Box::from_raw(p);
    drop(Box::from_raw(m.ctx as *mut Keep));
}

unsafe fn watch(cap: *mut pyo3::ffi::PyObject, used: bool) {
    let c = pyo3::ffi::PyCapsule_GetContext(cap);
    if !c.is_null() {
        let flag = Box::from_raw(c as *mut Arc<AtomicBool>);
        if used {
            flag.store(true, Ordering::Release);
        }
    }
}

unsafe extern "C" fn drop_legacy(cap: *mut pyo3::ffi::PyObject) {
    let live = pyo3::ffi::PyCapsule_IsValid(cap, LEGACY.as_ptr()) == 1;
    watch(cap, !live);
    if live {
        let p = pyo3::ffi::PyCapsule_GetPointer(cap, LEGACY.as_ptr()) as *mut DlManaged;
        if let Some(d) = (*p).deleter {
            d(p);
        }
    }
}

unsafe extern "C" fn drop_versioned(cap: *mut pyo3::ffi::PyObject) {
    let live = pyo3::ffi::PyCapsule_IsValid(cap, VERSIONED.as_ptr()) == 1;
    watch(cap, !live);
    if live {
        let p = pyo3::ffi::PyCapsule_GetPointer(cap, VERSIONED.as_ptr()) as *mut DlManagedVersioned;
        if let Some(d) = (*p).deleter {
            d(p);
        }
    }
}

fn capsule<'py>(py: Python<'py>, ctx: &Arc<DlPackContext>, versioned: bool, flags: u64, consumed: &Arc<AtomicBool>) -> PyResult<Bound<'py, PyAny>> {
    let keep = Box::new(Keep { _ctx: ctx.clone(), shape: ctx.shape.clone(), strides: ctx.strides.clone() });
    let tensor = DlTensor {
        data: ctx.ptr as *mut c_void,
        device: DlDevice { device_type: ctx.device.0, device_id: ctx.device.1 },
        ndim: ctx.shape.len() as i32,
        dtype: ctx.dt.dl(),
        shape: keep.shape.as_ptr() as *mut i64,
        strides: keep.strides.as_ptr() as *mut i64,
        byte_offset: 0,
    };
    let keep = Box::into_raw(keep) as *mut c_void;
    unsafe {
        let (cap, free): (_, Box<dyn FnOnce()>) = if versioned {
            let m = Box::into_raw(Box::new(DlManagedVersioned { version: DlVersion { major: 1, minor: 0 }, ctx: keep, deleter: Some(delete_versioned), flags, tensor }));
            (pyo3::ffi::PyCapsule_New(m as *mut c_void, VERSIONED.as_ptr(), Some(drop_versioned)), Box::new(move || delete_versioned(m)))
        } else {
            let m = Box::into_raw(Box::new(DlManaged { tensor, ctx: keep, deleter: Some(delete_legacy) }));
            (pyo3::ffi::PyCapsule_New(m as *mut c_void, LEGACY.as_ptr(), Some(drop_legacy)), Box::new(move || delete_legacy(m)))
        };
        if cap.is_null() {
            free();
            return Err(PyErr::fetch(py));
        }
        let flag = Box::into_raw(Box::new(consumed.clone()));
        if pyo3::ffi::PyCapsule_SetContext(cap, flag as *mut c_void) != 0 {
            drop(Box::from_raw(flag));
        }
        Ok(Bound::from_owned_ptr(py, cap))
    }
}

/// The `__dlpack__` protocol over one tensor: `max_version >= (1, 0)` gives a versioned capsule carrying the
/// read-only flag, otherwise a v0.8 capsule; `copy=True` exports a writable copy, never a view.
pub(crate) fn request<'py>(py: Python<'py>, ctx: &Arc<DlPackContext>, consumed: &Arc<AtomicBool>, stream: Option<&Bound<'py, PyAny>>, max_version: Option<(u32, u32)>, dl_device: Option<(i32, i32)>, copy: Option<bool>) -> PyResult<Bound<'py, PyAny>> {
    if ctx.device == CPU && stream.is_some_and(|s| !s.is_none()) {
        return Err(PyBufferError::new_err("a CPU tensor takes stream=None"));
    }
    if dl_device.is_some_and(|d| d != ctx.device) {
        return Err(PyBufferError::new_err(format!("the tensor lives on device {:?}; it cannot be exported to {:?}", ctx.device, dl_device.unwrap())));
    }
    let versioned = max_version.is_some_and(|(major, _)| major >= 1);
    if copy == Some(true) {
        let c = Arc::new(ctx.copied()?);
        return capsule(py, &c, versioned, IS_COPIED, consumed);
    }
    if ctx.read_only && !ctx.sealed {
        if copy == Some(false) {
            return Err(PyBufferError::new_err("event column cannot be page-sealed read-only; pass copy=True or copy=None"));
        }
        let c = Arc::new(ctx.copied()?);
        return capsule(py, &c, versioned, IS_COPIED, consumed);
    }
    capsule(py, ctx, versioned, if ctx.read_only { READ_ONLY } else { 0 }, consumed)
}

/// A tensor shared with DLPack consumers (PyTorch, NumPy, CuPy, JAX) without a copy.
///
/// Event columns are read-only views of the decode buffers: a v1.0 consumer receives the read-only flag, and on
/// Linux the pages themselves are mapped read-only. Representation tensors are moved out of Rust and writable.
#[pyclass(frozen, module = "event_vision_sdk._native", name = "DLPackBuffer")]
pub struct DLPackBuffer {
    ctx: Arc<DlPackContext>,
    consumed: Arc<AtomicBool>,
    exported: AtomicBool,
}

impl DLPackBuffer {
    pub(crate) fn new(ctx: DlPackContext) -> Self {
        Self { ctx: Arc::new(ctx), consumed: Arc::new(AtomicBool::new(false)), exported: AtomicBool::new(false) }
    }

    fn export<'py>(&self, py: Python<'py>, stream: Option<&Bound<'py, PyAny>>, max_version: Option<(u32, u32)>, dl_device: Option<(i32, i32)>, copy: Option<bool>) -> PyResult<Bound<'py, PyAny>> {
        let exclusive = !self.ctx.read_only && copy != Some(true);
        if exclusive && self.exported.compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire).is_err() {
            return Err(PyBufferError::new_err("writable DLPackBuffer has already been exported; pass copy=True to export a copy"));
        }
        match request(py, &self.ctx, &self.consumed, stream, max_version, dl_device, copy) {
            Ok(cap) => Ok(cap),
            Err(e) => {
                if exclusive {
                    self.exported.store(false, Ordering::Release);
                }
                Err(e)
            }
        }
    }
}

#[pymethods]
impl DLPackBuffer {
    #[pyo3(signature = (stream=None, *, max_version=None, dl_device=None, copy=None))]
    fn __dlpack__<'py>(&self, py: Python<'py>, stream: Option<Bound<'py, PyAny>>, max_version: Option<(u32, u32)>, dl_device: Option<(i32, i32)>, copy: Option<bool>) -> PyResult<Bound<'py, PyAny>> {
        self.export(py, stream.as_ref(), max_version, dl_device, copy)
    }

    fn __dlpack_device__(&self) -> (i32, i32) {
        self.ctx.device
    }

    /// A v0.8 capsule, for consumers that take capsules (`torch.utils.dlpack.from_dlpack`).
    fn to_dlpack<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.export(py, None, None, None, None)
    }

    /// A NumPy array over the same memory (read-only for event columns).
    fn numpy<'py>(slf: &Bound<'py, Self>, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        adopt(py, "numpy", slf.as_any())
    }

    /// `numpy.from_dlpack(self)`: the same memory, no copy.
    fn to_numpy<'py>(slf: &Bound<'py, Self>, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        adopt(py, "numpy", slf.as_any())
    }

    /// `torch.from_dlpack(self)`: the same memory, no copy.
    fn to_torch<'py>(slf: &Bound<'py, Self>, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        adopt(py, "torch", slf.as_any())
    }

    /// `jax.dlpack.from_dlpack(self)` on the CPU backend.
    fn to_jax<'py>(slf: &Bound<'py, Self>, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        adopt(py, "jax", slf.as_any())
    }

    /// A CuPy array: `cupy.from_dlpack` for device memory, one host-to-device copy for host memory.
    fn to_cupy<'py>(slf: &Bound<'py, Self>, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        adopt(py, "cupy", slf.as_any())
    }

    #[getter]
    fn data_ptr(&self) -> usize {
        self.ctx.ptr
    }

    #[getter]
    fn shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, &self.ctx.shape)
    }

    #[getter]
    fn strides<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, &self.ctx.strides)
    }

    #[getter]
    fn dtype(&self) -> &'static str {
        self.ctx.dt.name()
    }

    #[getter]
    fn nbytes(&self) -> usize {
        self.ctx.elements() * self.ctx.dt.size()
    }

    #[getter]
    fn read_only(&self) -> bool {
        self.ctx.read_only
    }

    #[getter]
    fn device(&self) -> (i32, i32) {
        self.ctx.device
    }

    /// True once a consumer has taken a capsule of this buffer.
    #[getter]
    fn consumed(&self) -> bool {
        self.consumed.load(Ordering::Acquire)
    }

    fn __len__(&self) -> usize {
        self.ctx.shape.first().map_or(1, |&d| d as usize)
    }

    fn __repr__(&self) -> String {
        format!("DLPackBuffer(shape={:?}, dtype={}, device={:?}, read_only={})", self.ctx.shape, self.ctx.dt.name(), self.ctx.device, self.ctx.read_only)
    }
}

const FIELDS: [&str; 4] = ["x", "y", "p", "t"];

fn adopt<'py>(py: Python<'py>, framework: &str, obj: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    match framework {
        "numpy" => py.import("numpy")?.getattr("from_dlpack")?.call1((obj,)),
        "torch" => py.import("torch")?.getattr("from_dlpack")?.call1((obj,)),
        "jax" => py.import("jax.dlpack")?.getattr("from_dlpack")?.call1((obj,)),
        "cupy" => {
            let cupy = py.import("cupy")?;
            let (kind, _) = obj.call_method0("__dlpack_device__")?.extract::<(i32, i32)>()?;
            if kind == 1 {
                cupy.getattr("asarray")?.call1((adopt(py, "numpy", obj)?,))
            } else {
                cupy.getattr("from_dlpack")?.call1((obj,))
            }
        }
        _ => Err(PyValueError::new_err(format!("unknown framework {framework}"))),
    }
}

/// The four event columns as DLPack buffers, a read-only mapping `x`, `y`, `p`, `t`. Exported as a whole
/// (`torch.from_dlpack(events)`) it is one packed `[N, 4]` int64 tensor, built once.
#[pyclass(frozen, mapping, module = "event_vision_sdk._native", name = "DLPackEvents")]
pub struct DLPackEvents {
    cols: [Arc<DlPackContext>; 4],
    packed: OnceLock<Arc<DlPackContext>>,
    consumed: Arc<AtomicBool>,
}

impl DLPackEvents {
    pub(crate) fn new(piece: &Piece, copy: bool) -> PyResult<Self> {
        let col = |f: &str| -> PyResult<Arc<DlPackContext>> {
            let c = DlPackContext::column(piece, f)?;
            Ok(Arc::new(if copy { c.copied()? } else { c }))
        };
        Ok(Self { cols: [col("x")?, col("y")?, col("p")?, col("t")?], packed: OnceLock::new(), consumed: Arc::new(AtomicBool::new(false)) })
    }

    fn packed_ctx(&self) -> PyResult<Arc<DlPackContext>> {
        if let Some(p) = self.packed.get() {
            return Ok(p.clone());
        }
        let n = self.cols[0].elements();
        let cols: Vec<Vec<i64>> = self.cols.iter().map(|c| c.as_i64()).collect();
        let mut out = Vec::with_capacity(4 * n);
        for i in 0..n {
            out.extend(cols.iter().map(|c| c[i]));
        }
        let p = Arc::new(DlPackContext::owned(out, &[n, 4])?);
        Ok(self.packed.get_or_init(|| p).clone())
    }

    fn adopt_all<'py>(&self, py: Python<'py>, framework: &str, packed: bool) -> PyResult<Bound<'py, PyAny>> {
        if packed {
            let buf = Bound::new(py, DLPackBuffer { ctx: self.packed_ctx()?, consumed: Arc::new(AtomicBool::new(false)), exported: AtomicBool::new(false) })?;
            return adopt(py, framework, buf.as_any());
        }
        let out = PyDict::new(py);
        for f in FIELDS {
            let buf = Bound::new(py, self.get_col(f)?)?;
            out.set_item(f, adopt(py, framework, buf.as_any())?)?;
        }
        Ok(out.into_any())
    }

    fn get_col(&self, key: &str) -> PyResult<DLPackBuffer> {
        let k = FIELDS.iter().position(|f| *f == key).ok_or_else(|| PyKeyError::new_err(key.to_string()))?;
        Ok(DLPackBuffer { ctx: self.cols[k].clone(), consumed: Arc::new(AtomicBool::new(false)), exported: AtomicBool::new(false) })
    }
}

#[pymethods]
impl DLPackEvents {
    fn __getitem__(&self, key: &str) -> PyResult<DLPackBuffer> {
        self.get_col(key)
    }

    fn __len__(&self) -> usize {
        4
    }

    fn __contains__(&self, key: &Bound<'_, PyAny>) -> bool {
        key.extract::<String>().is_ok_and(|k| FIELDS.contains(&k.as_str()))
    }

    fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        PyList::new(py, FIELDS)?.into_any().try_iter().map(Bound::into_any)
    }

    fn keys<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        PyList::new(py, FIELDS)
    }

    fn values(&self) -> PyResult<Vec<DLPackBuffer>> {
        FIELDS.iter().map(|f| self.get_col(f)).collect()
    }

    fn items(&self) -> PyResult<Vec<(&'static str, DLPackBuffer)>> {
        FIELDS.iter().map(|f| Ok((*f, self.get_col(f)?))).collect()
    }

    #[pyo3(signature = (key, default=None))]
    fn get<'py>(&self, py: Python<'py>, key: &Bound<'py, PyAny>, default: Option<Bound<'py, PyAny>>) -> PyResult<Bound<'py, PyAny>> {
        match key.extract::<String>().ok().filter(|k| FIELDS.contains(&k.as_str())) {
            Some(k) => Ok(Bound::new(py, self.get_col(&k)?)?.into_any()),
            None => Ok(default.unwrap_or_else(|| py.None().into_bound(py))),
        }
    }

    #[getter]
    fn x(&self) -> PyResult<DLPackBuffer> {
        self.get_col("x")
    }

    #[getter]
    fn y(&self) -> PyResult<DLPackBuffer> {
        self.get_col("y")
    }

    #[getter]
    fn p(&self) -> PyResult<DLPackBuffer> {
        self.get_col("p")
    }

    #[getter]
    fn t(&self) -> PyResult<DLPackBuffer> {
        self.get_col("t")
    }

    /// Number of events.
    #[getter]
    fn n(&self) -> usize {
        self.cols[0].elements()
    }

    /// `{"x", "y", "p", "t"}` as NumPy arrays over the same memory; `packed=True` gives the `[N, 4]` int64 array.
    #[pyo3(signature = (packed=false))]
    fn to_numpy<'py>(&self, py: Python<'py>, packed: bool) -> PyResult<Bound<'py, PyAny>> {
        self.adopt_all(py, "numpy", packed)
    }

    /// `{"x", "y", "p", "t"}` as torch tensors over the same memory; `packed=True` gives the `[N, 4]` int64 tensor.
    #[pyo3(signature = (packed=false))]
    fn to_torch<'py>(&self, py: Python<'py>, packed: bool) -> PyResult<Bound<'py, PyAny>> {
        self.adopt_all(py, "torch", packed)
    }

    /// `{"x", "y", "p", "t"}` as JAX arrays through `jax.dlpack.from_dlpack`.
    #[pyo3(signature = (packed=false))]
    fn to_jax<'py>(&self, py: Python<'py>, packed: bool) -> PyResult<Bound<'py, PyAny>> {
        self.adopt_all(py, "jax", packed)
    }

    /// `{"x", "y", "p", "t"}` as CuPy arrays (one host-to-device copy, since the columns live in host memory).
    #[pyo3(signature = (packed=false))]
    fn to_cupy<'py>(&self, py: Python<'py>, packed: bool) -> PyResult<Bound<'py, PyAny>> {
        self.adopt_all(py, "cupy", packed)
    }

    /// The packed `[N, 4]` int64 tensor (`x`, `y`, `p`, `t` per row) as a writable buffer.
    fn packed(&self) -> PyResult<DLPackBuffer> {
        Ok(DLPackBuffer { ctx: self.packed_ctx()?, consumed: Arc::new(AtomicBool::new(false)), exported: AtomicBool::new(false) })
    }

    #[pyo3(signature = (stream=None, *, max_version=None, dl_device=None, copy=None))]
    fn __dlpack__<'py>(&self, py: Python<'py>, stream: Option<Bound<'py, PyAny>>, max_version: Option<(u32, u32)>, dl_device: Option<(i32, i32)>, copy: Option<bool>) -> PyResult<Bound<'py, PyAny>> {
        request(py, &self.packed_ctx()?, &self.consumed, stream.as_ref(), max_version, dl_device, copy)
    }

    fn __dlpack_device__(&self) -> (i32, i32) {
        CPU
    }

    #[getter]
    fn consumed(&self) -> bool {
        self.consumed.load(Ordering::Acquire)
    }

    fn __repr__(&self) -> String {
        format!("DLPackEvents(n={}, columns=x, y, p, t)", self.cols[0].elements())
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<DLPackBuffer>()?;
    m.add_class::<DLPackEvents>()?;
    Ok(())
}
