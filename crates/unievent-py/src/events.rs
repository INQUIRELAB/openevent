//! `Events` and the numpy views of decode chunks.

use crate::arrow;
use crate::buf::{i64_pool, rec_pool, u16_pool, u8_pool, Buf, ChunkData, Cols, Layout, Piece, Rec, Vecs};
use crate::ledger::PyLedger;
use numpy::ndarray::ArrayView1;
use numpy::{Element, PyArray1, PyArrayDescr, PyReadonlyArray1};
use pyo3::exceptions::{PyBufferError, PyIndexError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyCapsule, PyDict, PySlice, PyString, PyTuple};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};
use unievent_core::Geometry;
use unievent_evidence::LossLedger;
use unievent_stream::{BatchError, EventBatch, EventSlice};

// ---- the structured dtype ----

pub fn record_dtype(py: Python<'_>) -> PyResult<Bound<'_, PyArrayDescr>> {
    static DT: PyOnceLock<Py<PyArrayDescr>> = PyOnceLock::new();
    if let Some(d) = DT.get(py) {
        return Ok(d.bind(py).clone());
    }
    let d = PyDict::new(py);
    d.set_item("names", ["x", "y", "p", "t"])?;
    d.set_item("formats", ["<u2", "<u2", "<i2", "<i8"])?;
    d.set_item("offsets", [0, 2, 4, 8])?;
    d.set_item("itemsize", 16)?;
    let descr = PyArrayDescr::new(py, d)?;
    let _ = DT.set(py, descr.clone().unbind());
    Ok(descr)
}

// SAFETY: `Rec` is `repr(C)`, 16 bytes, no padding bytes, and the dtype built above has the same field offsets.
unsafe impl Element for Rec {
    const IS_COPY: bool = true;
    fn get_dtype(py: Python<'_>) -> Bound<'_, PyArrayDescr> {
        record_dtype(py).expect("numpy can build the EventCD dtype")
    }
    fn clone_ref(&self, _py: Python<'_>) -> Self {
        *self
    }
}

/// The Python object that keeps a chunk alive for as long as a numpy view of it exists.
#[pyclass(frozen, module = "event_vision_sdk._native", name = "_Owner")]
pub struct Owner {
    _data: Arc<ChunkData>,
}

#[pyclass(frozen, module = "event_vision_sdk._native", name = "_Mapped")]
pub struct Mapped {
    _map: crate::buf::Private,
}

fn read_only<T: Element>(arr: &Bound<'_, PyArray1<T>>) -> PyResult<()> {
    // SAFETY: this is a newly created view of binding-owned immutable memory, while the GIL is held.
    // NumPy's public array metadata API exposes the WRITEABLE bit; no Python attribute dispatch is needed.
    unsafe {
        use numpy::PyUntypedArrayMethods;
        (*numpy::npyffi::_PyArray_GET_ITEM_DATA(arr.as_array_ptr())).flags &= !numpy::npyffi::NPY_ARRAY_WRITEABLE;
    }
    Ok(())
}

fn borrowed<'py, T: Element>(py: Python<'py>, data: &Arc<ChunkData>, s: &[T]) -> PyResult<Bound<'py, PyArray1<T>>> {
    let owner = Bound::new(py, Owner { _data: data.clone() })?;
    let view = ArrayView1::from(s);
    // SAFETY: `s` points into a buffer its owner's Arc keeps alive and never reallocates.
    Ok(unsafe { PyArray1::borrow_from_array(&view, owner.into_any()) })
}

fn handed<'py, T: Element>(py: Python<'py>, data: &Arc<ChunkData>, view: numpy::ndarray::ArrayViewMut1<'_, T>) -> PyResult<Bound<'py, PyArray1<T>>> {
    let owner = Bound::new(py, Owner { _data: data.clone() })?;
    // SAFETY: the view points into a buffer its owner's Arc keeps alive and never reallocates.
    Ok(unsafe { PyArray1::borrow_from_array(&view, owner.into_any()) })
}

fn mapped<'py, T: Element>(py: Python<'py>, buf: &Buf<T>, a: usize, b: usize) -> PyResult<Option<Bound<'py, PyArray1<T>>>> {
    let Some((m, at)) = buf.private(a, b) else { return Ok(None) };
    let owner = Bound::new(py, Mapped { _map: m })?;
    let view = unsafe { numpy::ndarray::ArrayViewMut1::from_shape_ptr(b - a, at.cast_mut()) };
    Ok(Some(unsafe { PyArray1::borrow_from_array(&view, owner.into_any()) }))
}

#[pyclass(frozen, module = "event_vision_sdk._native", name = "_Copied")]
pub struct Copied {
    give: std::sync::Mutex<Option<Box<dyn FnOnce() + Send>>>,
}

impl Drop for Copied {
    fn drop(&mut self) {
        if let Some(f) = self.give.get_mut().unwrap_or_else(|e| e.into_inner()).take() {
            f();
        }
    }
}

const COPY_POOLED: usize = 1 << 20;

fn pool_for<T: 'static>() -> Option<&'static crate::buf::Pool<T>> {
    use std::any::TypeId;
    let t = TypeId::of::<T>();
    let p: *const () = if t == TypeId::of::<i64>() {
        (i64_pool() as *const crate::buf::Pool<i64>).cast()
    } else if t == TypeId::of::<u16>() {
        (u16_pool() as *const crate::buf::Pool<u16>).cast()
    } else if t == TypeId::of::<u8>() {
        (u8_pool() as *const crate::buf::Pool<u8>).cast()
    } else {
        return None;
    };
    Some(unsafe { &*p.cast::<crate::buf::Pool<T>>() })
}

pub(crate) fn copied_array<'py, T: Element + Copy + 'static>(py: Python<'py>, s: &[T]) -> PyResult<Bound<'py, PyArray1<T>>> {
    let Some(pool) = pool_for::<T>().filter(|_| s.len() >= COPY_POOLED) else { return Ok(PyArray1::from_vec(py, s.to_vec())) };
    let mut v = crate::buf::pooled_empty(pool, s.len());
    v.extend_from_slice(s);
    let mut v = std::mem::ManuallyDrop::new(v);
    let (ptr, len, cap) = (v.as_mut_ptr(), v.len(), v.capacity());
    let at = ptr as usize;
    let give: Box<dyn FnOnce() + Send> = Box::new(move || pool.give(unsafe { Vec::from_raw_parts(at as *mut T, len, cap) }));
    let owner = Bound::new(py, Copied { give: std::sync::Mutex::new(Some(give)) })?;
    let view = unsafe { numpy::ndarray::ArrayViewMut1::from_shape_ptr(len, ptr) };
    Ok(unsafe { PyArray1::borrow_from_array(&view, owner.into_any()) })
}

fn view_of<'py, T: Element + Copy + 'static>(py: Python<'py>, data: &Arc<ChunkData>, buf: &Buf<T>, a: usize, b: usize) -> PyResult<Bound<'py, PyArray1<T>>> {
    let arr = if buf.seal() {
        borrowed(py, data, &buf.shown()[a..b])?
    } else if let Some(arr) = mapped(py, buf, a, b)? {
        crate::seal::copied();
        arr
    } else {
        crate::seal::copied();
        copied_array(py, &buf.as_slice()[a..b])?
    };
    read_only(&arr)?;
    Ok(arr)
}

fn taken_error() -> PyErr {
    PyBufferError::new_err("these events were taken with take(); their storage belongs to the arrays take() returned")
}

fn shared_error(others: usize) -> PyErr {
    PyBufferError::new_err(format!("the event storage is shared with {others} other owner(s) (a NumPy view, a slice, an Arrow export or a stream); drop them or take() a copy()"))
}

/// The handover of `take()`: the storage is made writable, then `build` makes the writable views and says how many
/// owners they added. `taken` is set last, so a failure anywhere leaves the events readable, and the views are
/// refused when anything else took a share of the storage meanwhile.
fn hand_over<T>(taken: &AtomicBool, data: &Arc<ChunkData>, build: impl FnOnce() -> PyResult<(T, usize)>) -> PyResult<T> {
    let others = Arc::strong_count(data) - 1;
    if others > 0 {
        return Err(shared_error(others));
    }
    if !data.unseal() {
        return Err(PyBufferError::new_err("the kernel refused to make the sealed event storage writable; take() a copy()"));
    }
    let (out, owners) = build()?;
    if Arc::strong_count(data) != 1 + owners {
        return Err(shared_error(Arc::strong_count(data) - 1 - owners));
    }
    if taken.swap(true, Ordering::AcqRel) {
        return Err(taken_error());
    }
    Ok(out)
}

/// A read-only structured array of `EVENT_DTYPE` over a piece of an AoS chunk.
pub fn aos_view<'py>(py: Python<'py>, p: &Piece) -> PyResult<Bound<'py, PyArray1<Rec>>> {
    match &p.data.cols {
        Cols::Aos(b) => view_of(py, &p.data, b, p.off, p.off + p.len),
        Cols::Soa { .. } => Err(PyTypeError::new_err("internal: an AoS view of a column chunk")),
    }
}

// ---- layout conversions (one copy) ----

pub fn to_aos(p: &Piece) -> Piece {
    match &p.data.cols {
        Cols::Aos(_) => p.clone(),
        Cols::Soa { x, y, p: pol, t } => {
            let (x, y, pol, t) = (&x.as_slice()[p.off..p.off + p.len], &y.as_slice()[p.off..p.off + p.len], &pol.as_slice()[p.off..p.off + p.len], &t.as_slice()[p.off..p.off + p.len]);
            let mut v = rec_pool().take(p.len);
            v.extend((0..p.len).map(|i| Rec { x: x[i], y: y[i], p: pol[i] as i16, pad: 0, t: t[i] }));
            Piece::whole(Arc::new(Vecs::Aos(v).seal(p.data.mono, p.data.geometry)))
        }
    }
}

pub fn to_soa(p: &Piece) -> Piece {
    match &p.data.cols {
        Cols::Soa { .. } => p.clone(),
        Cols::Aos(b) => {
            let s = &b.as_slice()[p.off..p.off + p.len];
            let (mut x, mut y, mut pol, mut t) = (u16_pool().take(p.len), u16_pool().take(p.len), u8_pool().take(p.len), i64_pool().take(p.len));
            for r in s {
                x.push(r.x);
                y.push(r.y);
                pol.push(r.p as u8);
                t.push(r.t);
            }
            Piece::whole(Arc::new(Vecs::Soa { x, y, p: pol, t }.seal(p.data.mono, p.data.geometry)))
        }
    }
}

/// Columns of a SoA piece as slices.
pub struct SoaRef<'a> {
    pub x: &'a [u16],
    pub y: &'a [u16],
    pub p: &'a [u8],
    pub t: &'a [i64],
}

pub fn soa_ref(p: &Piece) -> SoaRef<'_> {
    match &p.data.cols {
        Cols::Soa { x, y, p: pol, t } => SoaRef {
            x: &x.as_slice()[p.off..p.off + p.len],
            y: &y.as_slice()[p.off..p.off + p.len],
            p: &pol.as_slice()[p.off..p.off + p.len],
            t: &t.as_slice()[p.off..p.off + p.len],
        },
        Cols::Aos(_) => unreachable!("callers convert with to_soa first"),
    }
}

pub fn event_slice<'a>(r: &'a SoaRef<'a>, geometry: (u16, u16)) -> EventSlice<'a> {
    EventSlice { x: r.x, y: r.y, t: r.t, p: r.p, geometry: Geometry::new(geometry.0, geometry.1) }
}

// Bound every detached batch so Python can service signals between batches.
const EVENT_CHUNK: usize = 65_536;

fn event_chunks(py: Python<'_>, len: usize, mut run: impl FnMut(usize, usize) -> PyResult<()> + Send) -> PyResult<()> {
    let pid = std::process::id();
    py.check_signals()?;
    crate::signals::same_process(pid)?;
    for a in (0..len).step_by(EVENT_CHUNK) {
        let b = (a + EVENT_CHUNK).min(len);
        let mut run = |a, b| {
            #[cfg(feature = "test-seams")]
            crate::test_control::checkpoint("events.chunk");
            let _w = crate::seal::writing();
            run(a, b)
        };
        py.detach(|| run(a, b))?;
        py.check_signals()?;
        crate::signals::same_process(pid)?;
    }
    Ok(())
}

fn copy_piece_py(py: Python<'_>, p: &Piece, layout: Layout) -> PyResult<Piece> {
    let mut v = py.detach(|| Vecs::new(layout, p.len));
    event_chunks(py, p.len, |a, b| {
        v.own()?;
        let (a, b) = (p.off + a, p.off + b);
        match (&p.data.cols, &mut v) {
            (Cols::Aos(src), Vecs::Soa { x, y, p: pol, t }) => {
                for r in &src.as_slice()[a..b] {
                    x.push(r.x);
                    y.push(r.y);
                    pol.push(r.p as u8);
                    t.push(r.t);
                }
            }
            (Cols::Soa { x, y, p: pol, t }, Vecs::Aos(dst)) => {
                let (x, y, pol, t) = (x.as_slice(), y.as_slice(), pol.as_slice(), t.as_slice());
                dst.extend((a..b).map(|i| Rec { x: x[i], y: y[i], p: pol[i] as i16, pad: 0, t: t[i] }));
            }
            _ => p.data.copy_range_to(a, b, &mut v),
        }
        Ok(())
    })?;
    Ok(Piece::whole(Arc::new(v.seal(p.data.mono, p.data.geometry))))
}

fn column_maxima_py(py: Python<'_>, x: &[i64], y: &[i64]) -> PyResult<(u16, u16)> {
    let (mut mx, mut my) = (0i64, 0i64);
    event_chunks(py, x.len().max(y.len()), |a, b| {
        mx = mx.max(x.get(a..b.min(x.len())).and_then(|v| v.iter().copied().max()).unwrap_or(0));
        my = my.max(y.get(a..b.min(y.len())).and_then(|v| v.iter().copied().max()).unwrap_or(0));
        Ok(())
    })?;
    Ok((mx.clamp(0, u16::MAX as i64 - 1) as u16, my.clamp(0, u16::MAX as i64 - 1) as u16))
}

fn events_from_wide_py(py: Python<'_>, x: &[i64], y: &[i64], p: &[i64], t: &[i64], geometry: (u16, u16)) -> PyResult<Events> {
    if x.len() != t.len() || y.len() != t.len() || p.len() != t.len() {
        return Err(PyValueError::new_err(BatchError::LengthMismatch { x: x.len(), y: y.len(), t: t.len(), p: p.len() }.to_string()));
    }
    let mut v = py.detach(|| Vecs::new(Layout::Soa, t.len()));
    let mut mono = true;
    event_chunks(py, t.len(), |a, b| {
        v.own()?;
        let batch = EventBatch::try_from_wide_columns(&x[a..b], &y[a..b], &t[a..b], &p[a..b], Geometry::new(geometry.0, geometry.1), false)
            .map_err(|e| {
                let e = match e {
                    BatchError::XOutOfRange { index, value } => BatchError::XOutOfRange { index: a + index, value },
                    BatchError::YOutOfRange { index, value } => BatchError::YOutOfRange { index: a + index, value },
                    BatchError::BadPolarity { index, value } => BatchError::BadPolarity { index: a + index, value },
                    other => other,
                };
                PyValueError::new_err(e.to_string())
            })?;
        let (bx, by, bt, bp) = batch.into_columns();
        if let Vecs::Soa { x, y, p, t: out_t } = &mut v {
            x.extend_from_slice(&bx);
            y.extend_from_slice(&by);
            p.extend_from_slice(&bp);
            out_t.extend_from_slice(&bt);
        }
        mono &= (a == 0 || t[a - 1] <= t[a]) && t[a..b].windows(2).all(|w| w[0] <= w[1]);
        Ok(())
    })?;
    Ok(Events::new(Piece::whole(Arc::new(v.seal(mono, geometry))), geometry, None))
}

// ---- Events ----

/// A run of events with its geometry and, when it came from a read, its loss ledger.
///
/// The columns `x`, `y`, `p`, `t` and the structured `records` are read-only numpy views of owned event storage
/// (no copy) in the layout the events were read in, when that storage can be sealed read-only (Linux); otherwise
/// each access returns a read-only copy. Asking for the other layout copies once and keeps the result.
/// `events[i:j]` is a view; `events.window(t0, t1)` is a view when the times never step back, otherwise a copy.
#[pyclass(frozen, module = "event_vision_sdk", name = "Events")]
pub struct Events {
    piece: Piece,
    pub geometry: (u16, u16),
    pub ledger: Option<LossLedger>,
    /// The `input_loss_ledger` chain of the file these events were read from: loss upstream of that file's own decode.
    pub upstream: Option<String>,
    /// Timestamps are nanoseconds (a dataset opened with `timestamp_unit="ns"`), not microseconds.
    pub ns: bool,
    other: OnceLock<Piece>,
    taken: AtomicBool,
}

impl Events {
    pub fn new(piece: Piece, geometry: (u16, u16), ledger: Option<LossLedger>) -> Events {
        Events { piece, geometry, ledger, upstream: None, ns: false, other: OnceLock::new(), taken: AtomicBool::new(false) }
    }

    pub fn with_upstream(mut self, upstream: Option<String>) -> Events {
        self.upstream = upstream;
        self
    }

    /// The chain a writer persists for these events: their upstream hops, then their own ledger.
    pub fn loss_chain(&self) -> PyResult<Option<String>> {
        crate::ledger::chain_json(self.upstream.as_deref(), self.ledger.as_ref())
    }

    pub fn live(&self) -> PyResult<&Piece> {
        if self.taken.load(Ordering::Acquire) {
            return Err(taken_error());
        }
        Ok(&self.piece)
    }

    pub fn in_ns(mut self, ns: bool) -> Events {
        self.ns = ns;
        self
    }

    /// Refuses nanosecond events where `what` reads timestamps as microseconds.
    pub fn microseconds(&self, what: &str) -> PyResult<()> {
        if self.ns {
            return Err(PyValueError::new_err(format!("{what} reads timestamps as microseconds, and these events carry nanoseconds (timestamp_unit='ns')")));
        }
        Ok(())
    }

    pub fn from_chunk(c: ChunkData, ledger: Option<LossLedger>) -> Events {
        let g = c.geometry;
        Events::new(Piece::whole(Arc::new(c)), g, ledger)
    }

    pub fn soa(&self) -> PyResult<Piece> {
        let piece = self.live()?;
        Ok(match piece.data.layout() {
            Layout::Soa => piece.clone(),
            Layout::Aos => self.other.get_or_init(|| to_soa(piece)).clone(),
        })
    }

    pub fn aos(&self) -> PyResult<Piece> {
        let piece = self.live()?;
        Ok(match piece.data.layout() {
            Layout::Aos => piece.clone(),
            Layout::Soa => self.other.get_or_init(|| to_aos(piece)).clone(),
        })
    }

    pub(crate) fn soa_py(&self, py: Python<'_>) -> PyResult<Piece> {
        self.layout_py(py, Layout::Soa)
    }

    pub(crate) fn aos_py(&self, py: Python<'_>) -> PyResult<Piece> {
        self.layout_py(py, Layout::Aos)
    }

    fn layout_py(&self, py: Python<'_>, layout: Layout) -> PyResult<Piece> {
        let own = self.live()?.clone();
        if own.data.layout() == layout {
            return Ok(own);
        }
        if let Some(piece) = self.other.get() {
            return Ok(piece.clone());
        }
        let piece = copy_piece_py(py, &own, layout)?;
        // Publish only complete conversions. Concurrent callers share whichever result was published first.
        let _ = self.other.set(piece);
        Ok(self.other.get().expect("the conversion was published").clone())
    }

    fn sub(&self, a: usize, b: usize) -> PyResult<Events> {
        let piece = self.live()?;
        Ok(Events::new(Piece { data: piece.data.clone(), off: piece.off + a, len: b - a }, self.geometry, self.ledger.clone()).in_ns(self.ns).with_upstream(self.upstream.clone()))
    }

    fn t_at(&self, i: usize) -> PyResult<i64> {
        let piece = self.live()?;
        Ok(piece.data.t_at(piece.off + i))
    }
}

fn ns_unit(unit: &str) -> PyResult<bool> {
    match unit {
        "us" => Ok(false),
        "ns" => Ok(true),
        o => Err(PyValueError::new_err(format!("time_unit must be 'us' or 'ns', not '{o}'"))),
    }
}

fn geometry_arg(g: Option<(u16, u16)>, max_x: u16, max_y: u16, any: bool) -> (u16, u16) {
    g.unwrap_or(if any { (max_x.saturating_add(1), max_y.saturating_add(1)) } else { (1, 1) })
}

fn as_i64_vec(py: Python<'_>, a: &Bound<'_, PyAny>, what: &str) -> PyResult<Vec<i64>> {
    let np = py.import("numpy")?;
    let arr = np.call_method1("asarray", (a,))?;
    let kind: String = arr.getattr("dtype")?.getattr("kind")?.extract()?;
    let empty = arr.getattr("size")?.extract::<usize>()? == 0;
    if !matches!(kind.as_str(), "i" | "u" | "b") && !empty {
        return Err(PyTypeError::new_err(format!("{what} must be an integer array, not dtype kind '{kind}'")));
    }
    if kind == "u" && !empty && arr.call_method0("max")?.extract::<u64>()? > i64::MAX as u64 {
        return Err(PyValueError::new_err(format!("{what} contains an unsigned value above i64::MAX")));
    }
    let v = arr.call_method1("astype", ("int64",))?;
    let v = v.call_method0("ravel")?;
    let ro: PyReadonlyArray1<i64> = v.extract()?;
    // astype(copy=True), followed by ravel, created private contiguous storage: no caller can mutate it
    // while detached. Keep its NumPy borrow and owner alive until all detached copies finish.
    let s = ro.as_slice()?;
    let mut out = py.detach(|| Vec::with_capacity(s.len()));
    event_chunks(py, s.len(), |a, b| {
        out.extend_from_slice(&s[a..b]);
        Ok(())
    })?;
    Ok(out)
}

/// Checked construction from columns: every value is range-checked before it is narrowed.
pub fn events_from_wide(x: &[i64], y: &[i64], p: &[i64], t: &[i64], geometry: (u16, u16)) -> PyResult<Events> {
    let b = EventBatch::try_from_wide_columns(x, y, t, p, Geometry::new(geometry.0, geometry.1), false).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let (bx, by, bt, bp) = b.into_columns();
    let v = Vecs::Soa { x: bx, y: by, p: bp, t: bt };
    let mono = t.windows(2).all(|w| w[0] <= w[1]);
    Ok(Events::new(Piece::whole(Arc::new(v.seal(mono, geometry))), geometry, None))
}

#[pymethods]
impl Events {
    /// Events from four equal-length integer arrays. Values are range-checked against `geometry` (default: the
    /// smallest sensor that holds them) before they are narrowed, so `x = 65541` raises instead of becoming 5.
    /// The result owns a copy. `time_unit="ns"` marks nanosecond timestamps.
    #[staticmethod]
    #[pyo3(signature = (x, y, p, t, geometry=None, time_unit="us"))]
    fn from_arrays(py: Python<'_>, x: &Bound<'_, PyAny>, y: &Bound<'_, PyAny>, p: &Bound<'_, PyAny>, t: &Bound<'_, PyAny>, geometry: Option<(u16, u16)>, time_unit: &str) -> PyResult<Events> {
        let ns = ns_unit(time_unit)?;
        let (xv, yv, pv, tv) = (as_i64_vec(py, x, "x")?, as_i64_vec(py, y, "y")?, as_i64_vec(py, p, "p")?, as_i64_vec(py, t, "t")?);
        if yv.len() != xv.len() || pv.len() != xv.len() || tv.len() != xv.len() {
            return Err(PyValueError::new_err(format!("columns differ in length: x={} y={} p={} t={}", xv.len(), yv.len(), pv.len(), tv.len())));
        }
        let (mx, my) = column_maxima_py(py, &xv, &yv)?;
        let g = geometry_arg(geometry, mx, my, !xv.is_empty());
        Ok(events_from_wide_py(py, &xv, &yv, &pv, &tv, g)?.in_ns(ns))
    }

    /// Events from a structured array with fields `x`, `y`, `p`, `t` (any integer dtypes). An array of exactly
    /// `EVENT_DTYPE` is copied with one memcpy. `time_unit="ns"` marks nanosecond timestamps.
    #[staticmethod]
    #[pyo3(signature = (records, geometry=None, time_unit="us"))]
    fn from_records(py: Python<'_>, records: &Bound<'_, PyAny>, geometry: Option<(u16, u16)>, time_unit: &str) -> PyResult<Events> {
        let ns = ns_unit(time_unit)?;
        if let Ok(ro) = records.extract::<PyReadonlyArray1<Rec>>() {
            if let Ok(s) = ro.as_slice() {
                let mut v = py.detach(|| rec_pool().take(s.len()));
                // External NumPy records can be mutable: copy them while holding the GIL, then validate
                // only our owned copy outside it. Signal handlers run between bounded copies.
                let pid = std::process::id();
                for part in s.chunks(EVENT_CHUNK) {
                    crate::buf::own(&mut v, rec_pool())?;
                    v.extend_from_slice(part);
                    py.check_signals()?;
                    crate::signals::same_process(pid)?;
                }
                let (mut mx, mut my, mut mono, mut ok) = (0u16, 0u16, true, true);
                event_chunks(py, v.len(), |a, b| {
                    mono &= (a == 0 || v[a - 1].t <= v[a].t) && v[a..b].windows(2).all(|w| w[0].t <= w[1].t);
                    for r in &v[a..b] {
                        ok &= r.p == 0 || r.p == 1;
                        mx = mx.max(r.x);
                        my = my.max(r.y);
                    }
                    Ok(())
                })?;
                if !ok {
                    return Err(PyValueError::new_err("polarity must be 0 or 1"));
                }
                let g = geometry_arg(geometry, mx, my, !v.is_empty());
                event_chunks(py, v.len(), |a, b| {
                    if let Some(r) = v[a..b].iter().position(|r| r.x >= g.0 || r.y >= g.1) {
                        return Err(PyValueError::new_err(format!("event {} lies outside the {}x{} sensor", a + r, g.0, g.1)));
                    }
                    Ok(())
                })?;
                return Ok(Events::new(Piece::whole(Arc::new(Vecs::Aos(v).seal(mono, g))), g, None).in_ns(ns));
            }
        }
        let get = |name: &str| -> PyResult<Vec<i64>> { as_i64_vec(py, &records.get_item(name)?, name) };
        let (xv, yv, pv, tv) = (get("x")?, get("y")?, get("p")?, get("t")?);
        let (mx, my) = column_maxima_py(py, &xv, &yv)?;
        Ok(events_from_wide_py(py, &xv, &yv, &pv, &tv, geometry_arg(geometry, mx, my, !xv.is_empty()))?.in_ns(ns))
    }

    /// Sensor size `(width, height)`.
    #[getter]
    fn geometry(&self) -> (u16, u16) {
        self.geometry
    }

    /// The loss ledger of the read these events came from, or `None`.
    #[getter]
    fn ledger(&self) -> Option<PyLedger> {
        self.ledger.clone().map(PyLedger::from_inner)
    }

    /// Loss recorded upstream of the file these events were read from, one `Ledger` per conversion hop, oldest
    /// first; `ledger` is this read's own decode. Empty when the file carries no `input_loss_ledger`.
    #[getter]
    fn input_loss_chain(&self) -> PyResult<Vec<PyLedger>> {
        crate::ledger::chain_ledgers(self.upstream.as_deref())
    }

    #[getter]
    fn own_loss_ledger(&self) -> PyResult<Option<PyLedger>> {
        Ok(crate::ledger::chain_ledgers(self.upstream.as_deref())?.pop())
    }

    /// The `input_loss_ledger` value a writer persists for these events, or `None` when there is nothing to carry.
    fn _loss_chain_json(&self) -> PyResult<Option<String>> {
        self.loss_chain()
    }

    /// `"us"`, or `"ns"` for events of a dataset opened with `timestamp_unit="ns"`. Filters, writers and time
    /// surfaces take microseconds and refuse `"ns"` events.
    #[getter]
    fn time_unit(&self) -> &'static str {
        if self.ns { "ns" } else { "us" }
    }

    /// `"aos"` (structured) or `"soa"` (columns): the layout the decoder wrote.
    #[getter]
    fn layout(&self) -> &'static str {
        self.piece.data.layout().name()
    }

    #[getter]
    fn x<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.column(py, "x")
    }
    #[getter]
    fn y<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.column(py, "y")
    }
    #[getter]
    fn p<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.column(py, "p")
    }
    #[getter]
    fn t<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.column(py, "t")
    }

    /// The events as a structured array of `EVENT_DTYPE` (read-only). Zero copy for events read with
    /// `layout="aos"` when the storage can be sealed read-only (Linux), otherwise a read-only copy; the first
    /// call on column events copies once.
    #[getter]
    fn records<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<Rec>>> {
        aos_view(py, &self.aos_py(py)?)
    }

    /// The four columns as a dict of read-only arrays.
    fn columns<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        for k in ["x", "y", "p", "t"] {
            d.set_item(k, self.column(py, k)?)?;
        }
        Ok(d)
    }

    /// First and last event time, or `None` when empty.
    #[getter]
    fn t0(&self) -> PyResult<Option<i64>> {
        (self.piece.len > 0).then(|| self.t_at(0)).transpose()
    }
    #[getter]
    fn t1(&self) -> PyResult<Option<i64>> {
        (self.piece.len > 0).then(|| self.t_at(self.piece.len - 1)).transpose()
    }

    fn __len__(&self) -> usize {
        self.piece.len
    }

    fn __repr__(&self) -> String {
        let shown = |t: PyResult<Option<i64>>| t.ok().flatten().map_or("-".into(), |t| t.to_string());
        let t = if self.taken.load(Ordering::Acquire) { "taken".to_string() } else { format!("[{}, {}]", shown(self.t0()), shown(self.t1())) };
        format!("Events(n={}, geometry={}x{}, layout={}, t={t})", self.piece.len, self.geometry.0, self.geometry.1, self.layout())
    }

    fn __getitem__<'py>(slf: &Bound<'py, Self>, key: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        let this = slf.get();
        let n = this.piece.len;
        if let Ok(name) = key.cast::<PyString>() {
            return this.column(py, &name.to_cow()?);
        }
        if let Ok(s) = key.cast::<PySlice>() {
            let ind = s.indices(n as isize)?;
            if ind.step != 1 {
                return Err(PyValueError::new_err("events[i:j] needs step 1"));
            }
            let (a, b) = (ind.start as usize, (ind.stop as usize).max(ind.start as usize));
            return Ok(Bound::new(py, this.sub(a, b.min(n))?)?.into_any());
        }
        if let Ok(i) = key.extract::<isize>() {
            let k = if i < 0 { i + n as isize } else { i };
            if k < 0 || k as usize >= n {
                return Err(PyIndexError::new_err("event index out of range"));
            }
            let rec = aos_view(py, &this.aos_py(py)?)?;
            return rec.as_any().get_item(k);
        }
        Err(PyTypeError::new_err("index with an int, a slice or a column name"))
    }

    #[pyo3(signature = (dtype=None, copy=None))]
    fn __array__<'py>(&self, py: Python<'py>, dtype: Option<&Bound<'py, PyAny>>, copy: Option<bool>) -> PyResult<Bound<'py, PyAny>> {
        let refuse = |why: &str| PyValueError::new_err(format!("np.asarray(events, copy=False): {why}, so only a copy is possible"));
        if copy == Some(false) && self.live()?.data.layout() != Layout::Aos && self.other.get().is_none() {
            return Err(refuse("the events are columns and no structured conversion is kept yet"));
        }
        let piece = self.aos_py(py)?;
        if copy == Some(false) && !piece.data.seal() {
            return Err(refuse("the event storage cannot be shared read-only here"));
        }
        let a = aos_view(py, &piece)?.into_any();
        let a = match dtype {
            Some(d) if !d.is_none() => {
                let kw = PyDict::new(py);
                kw.set_item("copy", copy != Some(false))?;
                let cast = a.call_method("astype", (d,), Some(&kw))?;
                if copy == Some(false) && !cast.is(&a) {
                    return Err(refuse("the requested dtype differs from EVENT_DTYPE"));
                }
                cast
            }
            _ => a,
        };
        if copy == Some(true) {
            return a.call_method0("copy");
        }
        Ok(a)
    }

    /// The events with `t0 <= t < t1`: a view found by binary search when the times never step back, otherwise a copy
    /// of every matching event in stream order.
    fn window(&self, py: Python<'_>, t0: i64, t1: i64) -> PyResult<Events> {
        let piece = self.live()?.clone();
        let (off, end) = (piece.off, piece.off + piece.len);
        if piece.data.mono {
            let a = piece.data.first_at_or_after(off, end, t0);
            let b = piece.data.first_at_or_after(a, end, t1);
            return self.sub(a - off, b - off);
        }
        let data = &piece.data;
        let mut v = py.detach(|| Vecs::new(data.layout(), 0));
        let (mut mono, mut last) = (true, i64::MIN);
        event_chunks(py, piece.len, |a, b| {
            v.own()?;
            let mut run = None;
            for i in off + a..=off + b {
                let inside = i < off + b && (t0..t1).contains(&data.t_at(i));
                match (inside, run) {
                    (true, None) => run = Some(i),
                    (false, Some(s)) => {
                        data.copy_range_to(s, i, &mut v);
                        run = None;
                    }
                    _ => {}
                }
                if inside {
                    let t = data.t_at(i);
                    mono &= last <= t;
                    last = t;
                }
            }
            Ok(())
        })?;
        Ok(Events::new(Piece::whole(Arc::new(v.seal(mono, data.geometry))), self.geometry, self.ledger.clone()).in_ns(self.ns).with_upstream(self.upstream.clone()))
    }

    /// An independent copy that owns its memory.
    fn copy(&self, py: Python<'_>) -> PyResult<Events> {
        let own = self.live()?.clone();
        let piece = copy_piece_py(py, &own, own.data.layout())?;
        Ok(Events::new(piece, self.geometry, self.ledger.clone()).in_ns(self.ns).with_upstream(self.upstream.clone()))
    }

    /// Hands the event storage over, without a copy, as writable NumPy arrays `{"x", "y", "p", "t"}` (strided
    /// field views for structured events) when nothing else shares it: no NumPy view, slice, Arrow export or stream.
    /// These events then refuse every read, so the storage is never shared and the read-only views stay honest.
    fn take<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let mut piece = self.live()?;
        let copy;
        if piece.data.frozen() {
            let others = Arc::strong_count(&piece.data) - 1;
            if others > 0 {
                return Err(shared_error(others));
            }
            copy = copy_piece_py(py, piece, piece.data.layout())?;
            piece = &copy;
        }
        let (a, b) = (piece.off, piece.off + piece.len);
        hand_over(&self.taken, &piece.data, || {
            let d = PyDict::new(py);
            // SAFETY: `hand_over` runs this only while the chunk has no other owner, and refuses the views unless that
            // still holds after they are built.
            let owners = match &piece.data.cols {
                Cols::Soa { x, y, p, t } => {
                    let mut owners = 0;
                    let mut put = |k: &str, v: Option<Bound<'py, PyAny>>, hand: &dyn Fn() -> PyResult<Bound<'py, PyAny>>| -> PyResult<()> {
                        let v = match v {
                            Some(v) => v,
                            None => {
                                owners += 1;
                                hand()?
                            }
                        };
                        d.set_item(k, v)
                    };
                    put("x", mapped(py, x, a, b)?.map(Bound::into_any), &|| Ok(handed(py, &piece.data, unsafe { x.handover(a, b) })?.into_any()))?;
                    put("y", mapped(py, y, a, b)?.map(Bound::into_any), &|| Ok(handed(py, &piece.data, unsafe { y.handover(a, b) })?.into_any()))?;
                    put("p", mapped(py, p, a, b)?.map(Bound::into_any), &|| Ok(handed(py, &piece.data, unsafe { p.handover(a, b) })?.into_any()))?;
                    put("t", mapped(py, t, a, b)?.map(Bound::into_any), &|| Ok(handed(py, &piece.data, unsafe { t.handover(a, b) })?.into_any()))?;
                    owners
                }
                Cols::Aos(r) => {
                    let records = handed(py, &piece.data, unsafe { r.handover(a, b) })?;
                    for k in ["x", "y", "p", "t"] {
                        d.set_item(k, records.as_any().get_item(k)?)?;
                    }
                    1
                }
            };
            Ok((d, owners))
        })
    }

    /// The Arrow schema of these events (Arrow PyCapsule interface).
    fn __arrow_c_schema__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyCapsule>> {
        arrow::schema_capsule(py, arrow::events_schema(self.ns, self.geometry))
    }

    /// The events as one Arrow struct array whose children are the event storage itself (Arrow PyCapsule
    /// interface). Column events export with no copy when the storage can be sealed read-only (Linux), otherwise
    /// as a copy; structured events export their columns, converted once.
    #[pyo3(signature = (requested_schema=None))]
    fn __arrow_c_array__<'py>(&self, py: Python<'py>, requested_schema: Option<Bound<'py, PyAny>>) -> PyResult<(Bound<'py, PyCapsule>, Bound<'py, PyCapsule>)> {
        let _ = requested_schema;
        let piece = self.soa_py(py)?;
        Ok((self.__arrow_c_schema__(py)?, arrow::array_capsule(py, arrow::export(&piece))?))
    }

    /// The events as an Arrow stream of one batch, exported like `__arrow_c_array__`.
    #[pyo3(signature = (requested_schema=None))]
    fn __arrow_c_stream__<'py>(&self, py: Python<'py>, requested_schema: Option<Bound<'py, PyAny>>) -> PyResult<Bound<'py, PyCapsule>> {
        let _ = requested_schema;
        let piece = self.soa_py(py)?;
        arrow::stream_capsule(py, arrow::stream(Box::new(arrow::One { piece: Some(piece), ns: self.ns, geometry: self.geometry })))
    }

    /// These events in column layout (a copy the first time when they are structured).
    fn as_soa(&self, py: Python<'_>) -> PyResult<Events> {
        Ok(Events::new(self.soa_py(py)?, self.geometry, self.ledger.clone()).in_ns(self.ns).with_upstream(self.upstream.clone()))
    }

    /// These events in structured layout (a copy the first time when they are columns).
    fn as_aos(&self, py: Python<'_>) -> PyResult<Events> {
        Ok(Events::new(self.aos_py(py)?, self.geometry, self.ledger.clone()).in_ns(self.ns).with_upstream(self.upstream.clone()))
    }

    /// The events as DLPack without a copy: one column (`field="t"`) as a `DLPackBuffer`, or all four as a
    /// `DLPackEvents` mapping that exports a packed `[N, 4]` int64 tensor. Column buffers are read-only views of the
    /// decode storage (strided for structured events); `copy=True` gives writable copies instead.
    #[pyo3(signature = (field=None, *, copy=false))]
    fn to_dlpack<'py>(&self, py: Python<'py>, field: Option<&str>, copy: bool) -> PyResult<Bound<'py, PyAny>> {
        let piece = self.live()?;
        match field {
            None => Ok(Bound::new(py, crate::dlpack::DLPackEvents::new(piece, copy)?)?.into_any()),
            Some(f) => {
                let c = crate::dlpack::DlPackContext::column(piece, f)?;
                let c = if copy { c.copied()? } else { c };
                Ok(Bound::new(py, crate::dlpack::DLPackBuffer::new(c))?.into_any())
            }
        }
    }

    /// `represent(self, "voxel_grid", output="dlpack", **params)`: the voxel grid moved into a `DLPackBuffer`.
    #[pyo3(signature = (**params))]
    fn voxel_dlpack<'py>(slf: &Bound<'py, Self>, py: Python<'py>, params: Option<&Bound<'py, PyDict>>) -> PyResult<Bound<'py, PyAny>> {
        crate::represent::represent(py, slf.as_any(), "voxel_grid", None, None, false, None, Some("dlpack"), params)
    }
}

impl Events {
    fn column<'py>(&self, py: Python<'py>, name: &str) -> PyResult<Bound<'py, PyAny>> {
        let p = self.live()?;
        let array = match &p.data.cols {
            Cols::Soa { x, y, p: pol, t } => {
                let (a, b) = (p.off, p.off + p.len);
                match name {
                    "x" => Ok(view_of(py, &p.data, x, a, b)?.into_any()),
                    "y" => Ok(view_of(py, &p.data, y, a, b)?.into_any()),
                    "p" => Ok(view_of(py, &p.data, pol, a, b)?.into_any()),
                    "t" => Ok(view_of(py, &p.data, t, a, b)?.into_any()),
                    o => Err(PyValueError::new_err(format!("no column '{o}'; columns are x, y, p, t"))),
                }
            }
            Cols::Aos(_) => {
                if !matches!(name, "x" | "y" | "p" | "t") {
                    return Err(PyValueError::new_err(format!("no column '{name}'; columns are x, y, p, t")));
                }
                aos_view(py, p)?.as_any().get_item(name)
            }
        }?;
        // The ndarray subclass preserves the read-only view and native owner chain,
        // and delegates ownership-safe DLPack capsules to NumPy's exporter.
        py.import("event_vision_sdk._columns")?.getattr("_column")?.call1((array,))
    }
}

/// An owned chunk from vectors a caller built (writers, tests).
pub fn soa_chunk(x: Vec<u16>, y: Vec<u16>, p: Vec<u8>, t: Vec<i64>, geometry: (u16, u16)) -> ChunkData {
    let mono = t.windows(2).all(|w| w[0] <= w[1]);
    ChunkData { cols: Cols::Soa { x: Buf::owned(x), y: Buf::owned(y), p: Buf::owned(p), t: Buf::owned(t) }, mono, geometry }
}

/// Pulls the geometry out of an optional `(w, h)` argument or an events-like object.
pub fn tuple2(o: &Bound<'_, PyAny>) -> PyResult<(u16, u16)> {
    let t = o.cast::<PyTuple>().map_err(|_| PyTypeError::new_err("geometry must be a (width, height) tuple"))?;
    if t.len() != 2 {
        return Err(PyValueError::new_err("geometry must be a (width, height) tuple"));
    }
    Ok((t.get_item(0)?.extract()?, t.get_item(1)?.extract()?))
}

/// Anything that holds events -> an `Events` (shared when it already is one; one copy otherwise).
pub fn to_events(py: Python<'_>, obj: &Bound<'_, PyAny>, geometry: Option<(u16, u16)>) -> PyResult<Py<Events>> {
    if let Ok(e) = obj.cast::<Events>() {
        return Ok(e.clone().unbind());
    }
    // a mapping or a 4-tuple of columns
    let cols: Option<Vec<Bound<'_, PyAny>>> = if let Ok(d) = obj.cast::<PyDict>() {
        let mut v = Vec::with_capacity(4);
        for k in ["x", "y", "p", "t"] {
            v.push(d.get_item(k)?.ok_or_else(|| PyValueError::new_err("a column mapping needs x, y, p and t"))?);
        }
        Some(v)
    } else if let Ok(t) = obj.cast::<PyTuple>() {
        if t.len() == 4 {
            Some((0..4).map(|i| t.get_item(i)).collect::<PyResult<Vec<_>>>()?)
        } else {
            None
        }
    } else {
        None
    };
    if let Some(got) = cols {
        let g = geometry.ok_or_else(|| PyValueError::new_err("geometry=(width, height) is needed with bare columns"))?;
        let (xv, yv, pv, tv) = (as_i64_vec(py, &got[0], "x")?, as_i64_vec(py, &got[1], "y")?, as_i64_vec(py, &got[2], "p")?, as_i64_vec(py, &got[3], "t")?);
        if yv.len() != xv.len() || pv.len() != xv.len() || tv.len() != xv.len() {
            return Err(PyValueError::new_err("columns differ in length"));
        }
        return Py::new(py, events_from_wide_py(py, &xv, &yv, &pv, &tv, g)?);
    }
    let dt = obj.getattr("dtype").ok().and_then(|d| d.getattr("names").ok()).filter(|n| !n.is_none());
    if dt.is_some() {
        return Py::new(py, Events::from_records(py, obj, geometry, "us")?);
    }
    Err(PyTypeError::new_err("expected event_vision_sdk.Events, a structured array with x, y, p, t, a dict of columns or an (x, y, p, t) tuple"))
}

#[cfg(test)]
mod take_tests {
    use super::*;

    #[test]
    fn today_take_hands_numpy_a_pointer_it_may_write_through() {
        let data = Arc::new(soa_chunk(vec![1, 2, 3], vec![1, 2, 3], vec![0, 1, 0], vec![10, 20, 30], (4, 4)));
        let Cols::Soa { t, .. } = &data.cols else { unreachable!() };
        // SAFETY: the test holds the chunk's only reference.
        let view = unsafe { t.handover(0, 3) };
        let numpy_data = view.as_ptr() as *mut i64;
        unsafe { numpy_data.write(-1) };
        assert_eq!(t.as_slice()[0], -1, "TAKE_MUST_HAND_OVER_WRITABLE_STORAGE");
    }

    #[test]
    fn today_take_failing_midway_keeps_the_events() {
        let data = Arc::new(soa_chunk(vec![1, 2, 3], vec![1, 2, 3], vec![0, 1, 0], vec![10, 20, 30], (4, 4)));
        let taken = AtomicBool::new(false);
        let failed = hand_over(&taken, &data, || Err::<((), usize), _>(PyBufferError::new_err("planted failure")));
        assert!(failed.is_err() && !taken.load(Ordering::Acquire), "TAKE_MUST_SET_TAKEN_LAST");
        let racer = hand_over(&taken, &data, || Ok((data.clone(), 0)));
        assert!(racer.is_err() && !taken.load(Ordering::Acquire), "TAKE_MUST_REFUSE_A_RACING_OWNER");
        let ok = hand_over(&taken, &data, || Ok(((), 0)));
        assert!(ok.is_ok() && taken.load(Ordering::Acquire), "a clean handover marks the events taken");
    }

    #[test]
    fn today_take_unseals_before_it_builds_writable_views() {
        let data = Arc::new(soa_chunk(vec![1, 2, 3], vec![1, 2, 3], vec![0, 1, 0], vec![10, 20, 30], (4, 4)));
        assert!(data.seal() || !cfg!(all(target_os = "linux", not(miri))));
        let Cols::Soa { t, .. } = &data.cols else { unreachable!() };
        let taken = AtomicBool::new(false);
        // SAFETY: the test holds the chunk's only reference.
        let first = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| hand_over(&taken, &data, || Ok((unsafe { t.handover(0, 3) }[0], 0)))));
        assert!(matches!(first, Ok(Ok(10))), "HANDOVER_NEEDS_UNSEALED_STORAGE");
    }
}
