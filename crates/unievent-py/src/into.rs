//! Whole reads into memory the caller owns (`Recording.read_into`, `read(out=)`) and representations built while a
//! recording decodes (`Recording.represent`), through the one opener.

use crate::buf::Rec;
use crate::ledger::PyLedger;
use crate::reader::{read_err, Kind, Recording};
use numpy::{PyArray1, PyArrayMethods};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::cell::RefCell;
use unievent_core::{put_cd, ClockEpoch, EventCD, Geometry, Sink, Timestamp};
use unievent_repr::{Repr, ReprScratch, ReprSink, Tensor, TimeWindow};

/// CD events into a caller's record buffer; events past its end are counted and not written, and rows past the last
/// event keep what they held.
struct OutSlice {
    p: *mut EventCD,
    cap: usize,
    n: usize,
    seen: u64,
    lent: usize,
    keep: bool,
}

// SAFETY: the pointer is a buffer the caller keeps borrowed, writable and unaliased, for the whole decode.
unsafe impl Send for OutSlice {}

impl Sink for OutSlice {
    #[inline(always)]
    fn cd_vector(&mut self, x0: u16, y: u16, p: u8, t: Timestamp, mut mask: u32) {
        while mask != 0 {
            self.cd(x0.wrapping_add(mask.trailing_zeros() as u16), y, p, t);
            mask &= mask - 1;
        }
    }
    #[inline(always)]
    fn cd(&mut self, x: u16, y: u16, p: u8, t: Timestamp) {
        if self.n < self.cap {
            // SAFETY: n < cap, inside the buffer.
            put_cd(unsafe { &mut *self.p.add(self.n) }, x, y, p, t);
            self.n += 1;
        }
        self.seen += 1;
    }
    fn cd_columns(&mut self, xs: &[u16], ys: &[u16], ps: &[u8], ts: &[Timestamp]) {
        unievent_core::sink::same_len(xs, ys, ps, ts);
        for i in 0..ts.len() {
            self.cd(xs[i], ys[i], ps[i], ts[i]);
        }
    }
    #[inline(always)]
    fn cd_slots(&mut self, k: usize) -> Option<&mut [EventCD]> {
        let room = (self.cap - self.n).min(k);
        if room == 0 {
            return None;
        }
        self.lent = room;
        // SAFETY: rows n..n + room lie inside the buffer, which only this sink writes during the decode.
        Some(unsafe { std::slice::from_raw_parts_mut(self.p.add(self.n), room) })
    }
    #[inline(always)]
    fn cd_commit(&mut self, k: usize) {
        assert!(k <= self.lent, "cd_commit({k}) past the {} slots lent", self.lent);
        self.lent = 0;
        self.n += k;
        self.seen += k as u64;
    }
    #[inline(always)]
    unsafe fn cd_commit_written(&mut self, k: usize, _ordered: bool) {
        self.cd_commit(k)
    }
    #[inline(always)]
    fn cd_slots_keep_tail(&self) -> bool {
        self.keep
    }
    #[inline(always)]
    fn slots_first(&self) -> bool {
        true
    }
    #[inline(always)]
    fn coalesces_flushes(&self) -> bool {
        true
    }
    fn trigger(&mut self, _: Timestamp, _: u8, _: bool) {}
    fn others(&mut self, _: Timestamp, _: u16, _: u32) {}
    fn clock_epoch(&mut self, _: ClockEpoch, _: Timestamp) {}
    fn flush(&mut self) {}
}

fn request(rec: &Recording, what: &str) -> PyResult<unievent_open::Request> {
    let format = match rec.open.kind {
        Kind::Raw => "raw",
        Kind::Dat => "dat",
        Kind::Aedat4 => "aedat4",
        Kind::Hdf5 => "hdf5",
        Kind::Mcap | Kind::Dataset => return Err(PyValueError::new_err(format!("{what} reads RAW, DAT, AEDAT4 and HDF5 recordings; use read() for {}", rec.info.format))),
    };
    Ok(unievent_open::Request { format: Some(format.into()), stream: rec.open.stream.clone(), ..Default::default() })
}

#[inline(never)]
fn aligned(arr: &Bound<'_, PyArray1<Rec>>) -> PyResult<()> {
    if arr.data() as usize % std::mem::align_of::<Rec>() != 0 {
        return Err(PyValueError::new_err("out must start on an 8-byte boundary, as numpy allocates arrays; a view at another byte offset is refused"));
    }
    Ok(())
}

/// Decodes the whole recording into `out` (a writable, contiguous `EVENT_DTYPE` array) and returns how many events the
/// recording holds. When that is more than `len(out)`, only the first `len(out)` were written and the ledger is not
/// kept: read again into a larger array.
pub fn read_into(py: Python<'_>, rec: &Recording, out: &Bound<'_, PyAny>) -> PyResult<u64> {
    read_rows(py, rec, out, true)
}

pub fn read_rows(py: Python<'_>, rec: &Recording, out: &Bound<'_, PyAny>, keep: bool) -> PyResult<u64> {
    let arr = out.cast::<PyArray1<Rec>>().map_err(|_| PyTypeError::new_err("out must be a 1-D numpy array of EVENT_DTYPE"))?;
    let req = request(rec, "read_into")?;
    aligned(arr)?;
    let mut rw = arr.try_readwrite().map_err(|e| PyValueError::new_err(format!("out must be writable and not borrowed elsewhere: {e}")))?;
    let slice = rw.as_slice_mut().map_err(|_| PyValueError::new_err("out must be C-contiguous"))?;
    let mut sink = OutSlice { p: slice.as_mut_ptr().cast::<EventCD>(), cap: slice.len(), n: 0, seen: 0, lent: 0, keep };
    let (path, tb) = (rec.open.path.clone(), rec.open.tb);
    let opened = py
        .detach(|| crate::signals::run(|| unievent_open::decode_all(&path, &req, tb, &mut sink).map_err(|e| crate::io_error::with_filename(e.to_string(), &path))))?
        .map_err(read_err)?;
    if sink.seen <= sink.cap as u64 {
        *rec.last.lock().unwrap_or_else(|e| e.into_inner()) = Some(opened.ledger);
    }
    Ok(sink.seen)
}

pub(crate) fn whole_aedat_aos(path: &str, stream: Option<&str>, tb: unievent_evt::TimeBase, g: (u16, u16), n: usize) -> Result<Option<(crate::buf::ChunkData, unievent_evidence::LossLedger)>, String> {
    let mut v: Vec<Rec> = Vec::new();
    if v.try_reserve_exact(n).is_err() {
        return Ok(None);
    }
    unievent_stream::advise_huge_pages(&[(v.as_ptr() as usize, v.capacity() * std::mem::size_of::<Rec>())]);
    let mut sink = OutSlice { p: v.as_mut_ptr().cast::<EventCD>(), cap: n, n: 0, seen: 0, lent: 0, keep: false };
    let req = unievent_open::Request { format: Some("aedat4".into()), stream: stream.map(str::to_string), ..Default::default() };
    let opened = unievent_open::decode_all(path, &req, tb, &mut sink).map_err(|e| crate::io_error::with_filename(e.to_string(), path))?;
    if sink.seen != n as u64 || sink.n != n {
        return Ok(None);
    }
    unsafe { v.set_len(n) };
    let mono = !opened.ledger.records().iter().any(|r| r.cause == unievent_evidence::Cause::TimestampRegression);
    Ok(Some((crate::buf::Vecs::Aos(v).seal(mono, g), opened.ledger)))
}

thread_local! {
    static SCRATCH: RefCell<ReprScratch> = RefCell::new(ReprScratch::default());
}

/// `[min t, max t]` of the CD events inside `w` x `h`: the span a voxel grid over all timestamps bins.
struct Span {
    w: u32,
    h: u32,
    lo: i64,
    hi: i64,
    stage: Vec<EventCD>,
    lent: usize,
}

impl Span {
    #[inline(always)]
    fn see(&mut self, x: u16, y: u16, t: Timestamp) {
        if (x as u32) < self.w && (y as u32) < self.h {
            self.lo = self.lo.min(t);
            self.hi = self.hi.max(t);
        }
    }
}

impl Sink for Span {
    #[inline(always)]
    fn cd_vector(&mut self, x0: u16, y: u16, _: u8, t: Timestamp, mut mask: u32) {
        while mask != 0 {
            self.see(x0.wrapping_add(mask.trailing_zeros() as u16), y, t);
            mask &= mask - 1;
        }
    }
    #[inline(always)]
    fn cd(&mut self, x: u16, y: u16, _: u8, t: Timestamp) {
        self.see(x, y, t);
    }
    fn cd_columns(&mut self, xs: &[u16], ys: &[u16], ps: &[u8], ts: &[Timestamp]) {
        unievent_core::sink::same_len(xs, ys, ps, ts);
        for i in 0..ts.len() {
            self.see(xs[i], ys[i], ts[i]);
        }
    }
    #[inline(always)]
    fn cd_slots(&mut self, k: usize) -> Option<&mut [EventCD]> {
        self.lent = k.min(self.stage.len());
        Some(&mut self.stage[..self.lent])
    }
    #[inline(always)]
    fn cd_commit(&mut self, k: usize) {
        assert!(k <= self.lent, "cd_commit({k}) past the {} slots lent", self.lent);
        self.lent = 0;
        for i in 0..k {
            let e = self.stage[i];
            self.see(e.x, e.y, e.t);
        }
    }
    #[inline(always)]
    unsafe fn cd_commit_written(&mut self, k: usize, _ordered: bool) {
        self.cd_commit(k)
    }
    fn trigger(&mut self, _: Timestamp, _: u8, _: bool) {}
    fn others(&mut self, _: Timestamp, _: u16, _: u32) {}
    fn clock_epoch(&mut self, _: ClockEpoch, _: Timestamp) {}
    fn flush(&mut self) {}
}

/// `represent(rec.read(layout="soa"), kind, **params)`, built while the recording decodes.
#[allow(clippy::too_many_arguments)]
pub fn represent<'py>(py: Python<'py>, rec: &Recording, kind: &str, ledger: Option<&Bound<'py, PyLedger>>, report: bool, preset: Option<&str>, params: Option<&Bound<'py, PyDict>>, dlpack: bool) -> PyResult<Bound<'py, PyAny>> {
    let (_, repr, sparse, _) = crate::represent::request(py, kind, preset, params)?;
    if sparse {
        return Err(PyTypeError::new_err("Recording.represent builds dense tensors; for sparse=True use represent(recording.read(layout='soa'), ...)"));
    }
    let req = request(rec, "Recording.represent")?;
    let g = Geometry::new(rec.open.geometry.0, rec.open.geometry.1);
    let (path, tb) = (rec.open.path.clone(), rec.open.tb);
    let repr: Repr = repr;
    let keeps = matches!(repr, Repr::Voxel(c) if !matches!(c.window, TimeWindow::Range { .. }));
    let again = matches!(rec.info.format.as_str(), "EVT2" | "EVT21" | "DAT");
    let (tensor, rep, opened) = py
        .detach(|| {
            crate::signals::run(|| {
                SCRATCH.with(|s| {
                    let fail = |e: &dyn std::fmt::Display| crate::io_error::with_filename(e.to_string(), &path);
                    let mut out = Tensor::default();
                    let scratch = &mut *s.borrow_mut();
                    if !keeps || !again {
                        let mut own = ReprScratch::default();
                        let scratch = if keeps { &mut own } else { scratch };
                        let (rep, opened) = unievent_open::represent_into(&path, &req, tb, &repr, Some(g), &mut out, scratch).map_err(|e| fail(&e))?;
                        return Ok::<_, String>((out, rep, opened));
                    }
                    let mut span = Span { w: g.width as u32, h: g.height as u32, lo: i64::MAX, hi: i64::MIN, stage: vec![EventCD::default(); 4096], lent: 0 };
                    unievent_open::decode_all(&path, &req, tb, &mut span).map_err(|e| fail(&e))?;
                    let span = if span.lo > span.hi { (0, 0) } else { (span.lo, span.hi) };
                    let mut sink = ReprSink::with_span(&repr, g, span, &mut out, scratch).map_err(|e| fail(&e))?;
                    let opened = unievent_open::decode_all(&path, &req, tb, &mut sink).map_err(|e| fail(&e))?;
                    let rep = sink.finish().map_err(|e| fail(&e))?;
                    Ok((out, rep, opened))
                })
            })
        })?
        .map_err(read_err)?;
    *rec.last.lock().unwrap_or_else(|e| e.into_inner()) = Some(opened.ledger);
    crate::represent::record(ledger, &rep);
    let arr = if dlpack { crate::represent::dlpack_array(py, tensor.data, &tensor.shape)? } else { PyArray1::from_vec(py, tensor.data).reshape(tensor.shape)?.into_any() };
    crate::represent::finish(py, arr, report, &rep)
}
