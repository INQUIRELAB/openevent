use crate::buf::{Piece, Vecs};
use crate::events::Events;
use crate::gpu::DeviceArray;
use crate::http_range::{parse_http_url, HttpRangeClient};
use numpy::ndarray::ArrayViewMut1;
use numpy::{PyArray1, PyArray4, PyArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::collections::{BTreeSet, HashMap};
use std::hash::{Hash, Hasher};
use std::mem::MaybeUninit;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use unievent_core::{ClockEpoch, Geometry, Sink, Timestamp};
use unievent_evt::evt3::{Evt3Decoder, Evt3Seam};
use unievent_evt::{Decoder, TimeBase};
use unievent_gpu::win::{WinDesc, WinGpu, WinSeam};
use unievent_raw::index::{index_path, Cut, Evt3Index};
#[cfg(unix)]
use unievent_raw::ueidx4::{
    build_ueidx4, build_ueidx5, ueidx4_path, ueidx5_path, UeIdx4Meta, UeIdx4Reader, WinCols,
    UEIDX4_DEFAULT_STEP, UEIDX5_DEFAULT_STEP,
};
use unievent_raw::RawReader;

const MAGIC: &[u8; 8] = b"UEWIDX01";
const RAW_CHUNK: usize = 32 << 10;
const RAW_STEP: u64 = 128 << 10;
const TOP_MAGIC1: &[u8; 8] = b"UEIDXTP1";
const TOP_MAGIC2: &[u8; 8] = b"UEIDXTP2";
const TOP_G: usize = 64;
const CUT_BYTES: usize = (3 + Evt3Seam::WORDS) * 8;
const AED_MAGIC2: &[u8; 8] = b"UEAWIX02";
const AED_PAR: usize = 1 << 16;
const GPU_STAGE_CHUNK: usize = 32 << 20;

#[cfg(unix)]
#[pyclass(frozen, module = "event_vision_sdk._native", name = "_WinColsOwner")]
struct WinColsOwner(#[allow(dead_code)] WinCols);

#[cfg(unix)]
fn win_cols_to_py<'py>(py: Python<'py>, mut cols: WinCols) -> PyResult<Bound<'py, pyo3::types::PyTuple>> {
    let n = cols.len();
    let (xp, yp, pp, tp) = (
        cols.x.as_mut_ptr(),
        cols.y.as_mut_ptr(),
        cols.p.as_mut_ptr(),
        cols.t.as_mut_ptr(),
    );
    let owner = Bound::new(py, WinColsOwner(cols))?.into_any();
    let ax = unsafe { PyArray1::borrow_from_array(&ArrayViewMut1::from_shape_ptr(n, xp), owner.clone()) };
    let ay = unsafe { PyArray1::borrow_from_array(&ArrayViewMut1::from_shape_ptr(n, yp), owner.clone()) };
    let ap = unsafe { PyArray1::borrow_from_array(&ArrayViewMut1::from_shape_ptr(n, pp), owner.clone()) };
    let at = unsafe { PyArray1::borrow_from_array(&ArrayViewMut1::from_shape_ptr(n, tp), owner) };
    pyo3::types::PyTuple::new(py, [ax.into_any(), ay.into_any(), ap.into_any(), at.into_any()])
}

#[cfg(unix)]
fn win_batch_to_py<'py>(py: Python<'py>, offsets: Vec<i64>, mut cols: WinCols) -> PyResult<Bound<'py, pyo3::types::PyTuple>> {
    let n = cols.len();
    let (xp, yp, pp, tp) = (
        cols.x.as_mut_ptr(),
        cols.y.as_mut_ptr(),
        cols.p.as_mut_ptr(),
        cols.t.as_mut_ptr(),
    );
    let owner = Bound::new(py, WinColsOwner(cols))?.into_any();
    let ax = unsafe { PyArray1::borrow_from_array(&ArrayViewMut1::from_shape_ptr(n, xp), owner.clone()) };
    let ay = unsafe { PyArray1::borrow_from_array(&ArrayViewMut1::from_shape_ptr(n, yp), owner.clone()) };
    let ap = unsafe { PyArray1::borrow_from_array(&ArrayViewMut1::from_shape_ptr(n, pp), owner.clone()) };
    let at = unsafe { PyArray1::borrow_from_array(&ArrayViewMut1::from_shape_ptr(n, tp), owner) };
    pyo3::types::PyTuple::new(
        py,
        [
            PyArray1::from_vec(py, offsets).into_any(),
            ax.into_any(),
            ay.into_any(),
            ap.into_any(),
            at.into_any(),
        ],
    )
}

#[cfg(unix)]
fn win_batch_views_to_py<'py>(
    py: Python<'py>,
    starts: Vec<i64>,
    ends: Vec<i64>,
    mut cols: WinCols,
) -> PyResult<Bound<'py, pyo3::types::PyTuple>> {
    let n = cols.len();
    let (xp, yp, pp, tp) = (
        cols.x.as_mut_ptr(),
        cols.y.as_mut_ptr(),
        cols.p.as_mut_ptr(),
        cols.t.as_mut_ptr(),
    );
    let owner = Bound::new(py, WinColsOwner(cols))?.into_any();
    let ax = unsafe { PyArray1::borrow_from_array(&ArrayViewMut1::from_shape_ptr(n, xp), owner.clone()) };
    let ay = unsafe { PyArray1::borrow_from_array(&ArrayViewMut1::from_shape_ptr(n, yp), owner.clone()) };
    let ap = unsafe { PyArray1::borrow_from_array(&ArrayViewMut1::from_shape_ptr(n, pp), owner.clone()) };
    let at = unsafe { PyArray1::borrow_from_array(&ArrayViewMut1::from_shape_ptr(n, tp), owner) };
    pyo3::types::PyTuple::new(
        py,
        [
            PyArray1::from_vec(py, starts).into_any(),
            PyArray1::from_vec(py, ends).into_any(),
            ax.into_any(),
            ay.into_any(),
            ap.into_any(),
            at.into_any(),
        ],
    )
}

enum Src {
    H5(Mutex<unievent_datasets::Hdf5Stream>),
    Raw(RawIx),
    Lazy(RawLazy),
    #[cfg(unix)]
    Fast4(UeIdx4Reader),
    Http(RawHttp),
    Aed(AedIx),
}

struct RawIx {
    path: String,
    tb: TimeBase,
    idx: Evt3Index,
    raw_file: Arc<std::fs::File>,
    header_bytes: u64,
    g: (u16, u16),
}

struct RawLazy {
    path: String,
    tb: TimeBase,
    ueidx: PathBuf,
    file: std::fs::File,
    raw_file: Arc<std::fs::File>,
    header_bytes: u64,
    g: (u16, u16),
    body: u64,
    rows: usize,
    top: Vec<i64>,
    base: Evt3Index,
}

struct RawHttp {
    tb: TimeBase,
    raw_path: String,
    idx_path: String,
    raw_client: Arc<HttpRangeClient>,
    idx_client: Arc<HttpRangeClient>,
    header_bytes: u64,
    g: (u16, u16),
    body: u64,
    rows: usize,
    top: Vec<i64>,
    base: Evt3Index,
}

fn top_file(f: &Path) -> PathBuf {
    let mut s = f.as_os_str().to_owned();
    s.push(".top");
    s.into()
}

fn le(b: &[u8]) -> u64 {
    u64::from_le_bytes(b.try_into().unwrap_or([0; 8]))
}

fn le32(b: &[u8]) -> u32 {
    u32::from_le_bytes(b.try_into().unwrap_or([0; 4]))
}

fn raw_header_info(path: &Path) -> Option<(u64, u64, u16, u16, String)> {
    use std::io::{Read, Seek, SeekFrom};
    let rd = RawReader::open_with(path, TimeBase::Absolute).ok()?;
    let hb = rd.header.header_bytes;
    let g = rd.spec.geometry?;
    let mut rf = std::fs::File::open(path).ok()?;
    let rlen = rf.metadata().ok()?.len();
    let mut raw_head = vec![0u8; hb as usize];
    rf.seek(SeekFrom::Start(0)).ok()?;
    rf.read_exact(&mut raw_head).ok()?;
    let sha = unievent_raw::header_sha256(&raw_head);
    Some((rlen, hb, g.width, g.height, sha))
}

fn write_atomic(path: &Path, bytes: &[u8]) {
    if let Some(dir) = path.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(format!(".{}.tmp", std::process::id()));
    let tmp = PathBuf::from(tmp);
    if std::fs::write(&tmp, bytes).is_ok() && std::fs::rename(&tmp, path).is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
}

pub(crate) fn save_top(f: &Path, idx: &Evt3Index) {
    let Ok(len) = std::fs::metadata(f).map(|m| m.len()) else { return };
    let mut out = TOP_MAGIC1.to_vec();
    for v in [TOP_G as u64, idx.cuts.len() as u64, len] {
        out.extend_from_slice(&v.to_le_bytes());
    }
    for c in idx.cuts.iter().step_by(TOP_G) {
        out.extend_from_slice(&c.t_before.to_le_bytes());
    }
    write_atomic(&top_file(f), &out);
}

fn save_top_v2(raw: &Path, f: &Path, idx: &Evt3Index) {
    let Ok(len) = std::fs::metadata(f).map(|m| m.len()) else { return };
    let Some((_, hb, w, h, _)) = raw_header_info(raw) else {
        save_top(f, idx);
        return;
    };
    let sha = idx.header_sha256.as_bytes();
    let body = (16 + sha.len() + 48) as u64;
    let flags = idx.absolute as u64 | (idx.monotone as u64) << 1 | (idx.span.is_some() as u64) << 2;
    let (lo, hi) = idx.span.unwrap_or((0, 0));
    let mut out = TOP_MAGIC2.to_vec();
    for v in [
        TOP_G as u64,
        idx.cuts.len() as u64,
        len,
        body,
        hb,
        idx.payload_bytes,
        flags,
        idx.events,
        lo as u64,
        hi as u64,
        w as u64,
        h as u64,
        sha.len() as u64,
    ] {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out.extend_from_slice(sha);
    for c in idx.cuts.iter().step_by(TOP_G) {
        out.extend_from_slice(&c.t_before.to_le_bytes());
    }
    write_atomic(&top_file(f), &out);
}

struct TopMeta {
    rows: usize,
    ueidx_len: u64,
    body: u64,
    header_bytes: u64,
    g: (u16, u16),
    top: Vec<i64>,
    base: Evt3Index,
}

fn parse_top_v2(tb: &[u8]) -> Option<TopMeta> {
    if tb.len() < 112 || &tb[..8] != TOP_MAGIC2 || le(&tb[8..16]) as usize != TOP_G {
        return None;
    }
    let rows = le(&tb[16..24]) as usize;
    let ueidx_len = le(&tb[24..32]);
    let body = le(&tb[32..40]);
    let header_bytes = le(&tb[40..48]);
    let payload_bytes = le(&tb[48..56]);
    let flags = le(&tb[56..64]);
    let events = le(&tb[64..72]);
    let lo = le(&tb[72..80]) as i64;
    let hi = le(&tb[80..88]) as i64;
    let w = le(&tb[88..96]) as u16;
    let h = le(&tb[96..104]) as u16;
    let sha_len = le(&tb[104..112]) as usize;
    if tb.len() < 112 + sha_len {
        return None;
    }
    let sha = std::str::from_utf8(&tb[112..112 + sha_len]).ok()?.to_string();
    let tail = &tb[112 + sha_len..];
    if tail.len() != rows.div_ceil(TOP_G) * 8 {
        return None;
    }
    let top: Vec<i64> = tail.chunks_exact(8).map(|c| le(c) as i64).collect();
    if body + (rows * CUT_BYTES) as u64 != ueidx_len {
        return None;
    }
    let span = (flags & 4 != 0).then_some((lo, hi));
    let base = Evt3Index {
        header_sha256: sha,
        payload_bytes,
        absolute: flags & 1 != 0,
        monotone: flags & 2 != 0,
        events,
        span,
        redone: 0,
        cuts: Vec::new(),
    };
    Some(TopMeta { rows, ueidx_len, body, header_bytes, g: (w, h), top, base })
}

fn decode_cuts(buf: &[u8]) -> Result<Vec<Cut>, String> {
    if buf.len() % CUT_BYTES != 0 {
        return Err("index slice size".into());
    }
    let mut cuts = Vec::with_capacity(buf.len() / CUT_BYTES);
    for c in buf.chunks_exact(CUT_BYTES) {
        let mut w = [0u64; 3 + Evt3Seam::WORDS];
        for (v, b) in w.iter_mut().zip(c.chunks_exact(8)) {
            *v = le(b);
        }
        let seam_words: &[u64; Evt3Seam::WORDS] = w[3..].try_into().map_err(|_| "index row size")?;
        let seam = Evt3Seam::from_words(seam_words).ok_or("damaged index row")?;
        cuts.push(Cut { offset: w[0], events: w[1], t_before: w[2] as i64, seam });
    }
    Ok(cuts)
}

#[cfg(unix)]
fn lazy_open(open: &crate::reader::Opening, f: &Path) -> Option<RawLazy> {
    use std::os::unix::fs::FileExt;
    let tb = std::fs::read(top_file(f)).ok()?;
    let file = std::fs::File::open(f).ok()?;
    let flen = file.metadata().ok()?.len();
    if tb.len() >= 112 && &tb[..8] == TOP_MAGIC2 {
        let meta = parse_top_v2(&tb)?;
        if flen != meta.ueidx_len || meta.base.absolute != (open.tb == TimeBase::Absolute) {
            return None;
        }
        let rf = std::fs::File::open(&open.path).ok()?;
        let rlen = rf.metadata().ok()?.len();
        if meta.base.payload_bytes != rlen.saturating_sub(meta.header_bytes) {
            return None;
        }
        let mut raw_head = vec![0u8; meta.header_bytes as usize];
        rf.read_exact_at(&mut raw_head, 0).ok()?;
        if meta.base.header_sha256 != unievent_raw::header_sha256(&raw_head) {
            return None;
        }
        return Some(RawLazy {
            path: open.path.clone(),
            tb: open.tb,
            ueidx: f.to_path_buf(),
            file,
            raw_file: Arc::new(rf),
            header_bytes: meta.header_bytes,
            g: open.geometry,
            body: meta.body,
            rows: meta.rows,
            top: meta.top,
            base: meta.base,
        });
    }
    if tb.len() < 32 || &tb[..8] != TOP_MAGIC1 || le(&tb[8..16]) as usize != TOP_G {
        return None;
    }
    let (rows, len) = (le(&tb[16..24]) as usize, le(&tb[24..32]));
    let top: Vec<i64> = tb[32..].chunks_exact(8).map(|c| le(c) as i64).collect();
    if top.len() != rows.div_ceil(TOP_G) || flen != len {
        return None;
    }
    let mut head = vec![0u8; 4096];
    let k = file.read_at(&mut head, 0).ok()?;
    head.truncate(k);
    if head.len() < 16 || &head[..8] != b"UEIDX3\0\x01" {
        return None;
    }
    let h0 = 16 + le(&head[8..16]) as usize;
    let h: Vec<u64> = head.get(h0..h0 + 48)?.chunks_exact(8).map(le).collect();
    let body = (h0 + 48) as u64;
    if h[5] as usize != rows || body + (rows * CUT_BYTES) as u64 != len {
        return None;
    }
    let sha = std::str::from_utf8(&head[16..h0]).ok()?.to_string();
    let mut rf = std::fs::File::open(&open.path).ok()?;
    let rlen = rf.metadata().ok()?.len();
    let hb = unievent_raw::RawHeader::read(&mut std::io::BufReader::new(&mut rf)).ok()?.header_bytes;
    let mut raw_head = vec![0u8; hb as usize];
    rf.read_exact_at(&mut raw_head, 0).ok()?;
    let absolute = h[1] & 1 != 0;
    if h[0] != rlen.saturating_sub(hb) || sha != unievent_raw::header_sha256(&raw_head) || absolute != (open.tb == TimeBase::Absolute) {
        return None;
    }
    let span = (h[1] & 4 != 0).then_some((h[3] as i64, h[4] as i64));
    let base = Evt3Index { header_sha256: sha, payload_bytes: h[0], absolute, monotone: h[1] & 2 != 0, events: h[2], span, redone: 0, cuts: Vec::new() };
    Some(RawLazy {
        path: open.path.clone(),
        tb: open.tb,
        ueidx: f.to_path_buf(),
        file,
        raw_file: Arc::new(rf),
        header_bytes: hb,
        g: open.geometry,
        body,
        rows,
        top,
        base,
    })
}

#[cfg(not(unix))]
fn lazy_open(_open: &crate::reader::Opening, _f: &Path) -> Option<RawLazy> {
    None
}

impl RawLazy {
    #[cfg(unix)]
    fn slice(&self, t0: i64, t1: i64) -> Result<Evt3Index, String> {
        use std::os::unix::fs::FileExt;
        if self.rows == 0 || t1 <= t0 {
            return Ok(self.base.clone());
        }
        let r0 = self.top.partition_point(|&v| v < t0).saturating_sub(1) * TOP_G;
        let r1 = (self.top.partition_point(|&v| v < t1) * TOP_G).min(self.rows - 1);
        let mut buf = vec![0u8; (r1 + 1 - r0) * CUT_BYTES];
        self.file.read_exact_at(&mut buf, self.body + (r0 * CUT_BYTES) as u64).map_err(|e| e.to_string())?;
        let cuts = decode_cuts(&buf)?;
        Ok(Evt3Index { cuts, ..self.base.clone() })
    }

    #[cfg(unix)]
    fn load_all(&self) -> Result<Evt3Index, String> {
        use std::os::unix::fs::FileExt;
        let mut buf = vec![0u8; self.rows * CUT_BYTES];
        self.file.read_exact_at(&mut buf, self.body).map_err(|e| e.to_string())?;
        let cuts = decode_cuts(&buf)?;
        Ok(Evt3Index { cuts, ..self.base.clone() })
    }

    #[cfg(not(unix))]
    fn slice(&self, _t0: i64, _t1: i64) -> Result<Evt3Index, String> {
        Err("lazy RAW index needs Unix".into())
    }

    #[cfg(not(unix))]
    fn load_all(&self) -> Result<Evt3Index, String> {
        Err("lazy RAW index needs Unix".into())
    }

    fn full_rows(&self) -> Vec<[i64; 4]> {
        Evt3Index::load_from(&self.path, &self.ueidx, self.tb).map(|i| raw_rows(&i)).unwrap_or_default()
    }
}

impl RawHttp {
    fn open(url: &str, index_url: Option<&str>, top_url: Option<&str>, tb: TimeBase) -> Result<Self, String> {
        let owned_idx = index_url.map(String::from).unwrap_or_else(|| format!("{url}.ueidx"));
        let owned_top = top_url.map(String::from).unwrap_or_else(|| format!("{owned_idx}.top"));
        let pr = parse_http_url(url)?;
        let pi = parse_http_url(&owned_idx)?;
        let pt = parse_http_url(&owned_top)?;
        let raw_client = Arc::new(HttpRangeClient::new(pr.host_port.clone(), pr.host_hdr.clone()));
        let idx_client = if pi.host_port == pr.host_port && pi.host_hdr == pr.host_hdr {
            raw_client.clone()
        } else {
            Arc::new(HttpRangeClient::new(pi.host_port.clone(), pi.host_hdr.clone()))
        };
        let top_client = if pt.host_port == idx_client.host_port() {
            idx_client.clone()
        } else {
            Arc::new(HttpRangeClient::new(pt.host_port.clone(), pt.host_hdr.clone()))
        };
        let top_bytes = top_client.get_index(&pt.path, None)?;
        let meta = parse_top_v2(&top_bytes).ok_or_else(|| "invalid UEIDXTP2 top index over HTTP".to_string())?;
        if meta.base.absolute != (tb == TimeBase::Absolute) {
            return Err("HTTP index time_base mismatch".into());
        }
        Ok(Self {
            tb,
            raw_path: pr.path,
            idx_path: pi.path,
            raw_client,
            idx_client,
            header_bytes: meta.header_bytes,
            g: meta.g,
            body: meta.body,
            rows: meta.rows,
            top: meta.top,
            base: meta.base,
        })
    }

    fn slice(&self, t0: i64, t1: i64) -> Result<Evt3Index, String> {
        if self.rows == 0 || t1 <= t0 {
            return Ok(self.base.clone());
        }
        let r0 = self.top.partition_point(|&v| v < t0).saturating_sub(1) * TOP_G;
        let r1 = (self.top.partition_point(|&v| v < t1) * TOP_G).min(self.rows - 1);
        let start = self.body + (r0 * CUT_BYTES) as u64;
        let len = ((r1 + 1 - r0) * CUT_BYTES) as u64;
        let buf = self.idx_client.get_index(&self.idx_path, Some((start, start + len - 1)))?;
        let cuts = decode_cuts(&buf)?;
        Ok(Evt3Index { cuts, ..self.base.clone() })
    }

    fn stats(&self) -> (u64, u64, u64) {
        let a = self.raw_client.stats();
        if Arc::ptr_eq(&self.raw_client, &self.idx_client) {
            a
        } else {
            let b = self.idx_client.stats();
            (a.0 + b.0, a.1 + b.1, a.2 + b.2)
        }
    }

    fn reset_stats(&self) {
        self.raw_client.reset_stats();
        if !Arc::ptr_eq(&self.raw_client, &self.idx_client) {
            self.idx_client.reset_stats();
        }
    }
}

#[derive(Clone, Copy)]
struct AedFence {
    lo: i64,
    hi: i64,
    p0: u32,
    p1: u32,
    count: u32,
}

struct AedIx {
    path: String,
    ix: Arc<unievent_aedat::Aedat4Index>,
    stream: unievent_aedat::StreamInfo,
    ev_pkts: Vec<usize>,
    fences: Vec<AedFence>,
    mono: bool,
    pool: Mutex<Vec<unievent_aedat::Aedat4Reader>>,
}

struct Span {
    n: u64,
    lo: i64,
    hi: i64,
    first: Option<i64>,
    last: i64,
    mono: bool,
}

impl Span {
    fn new() -> Self {
        Self { n: 0, lo: i64::MAX, hi: i64::MIN, first: None, last: i64::MIN, mono: true }
    }
    #[inline(always)]
    fn at(&mut self, t: i64, k: u64) {
        self.n += k;
        self.first.get_or_insert(t);
        self.mono &= t >= self.last;
        self.last = t;
        self.lo = self.lo.min(t);
        self.hi = self.hi.max(t);
    }
}

impl Sink for Span {
    fn cd_vector(&mut self, _x0: u16, _y: u16, _p: u8, t: Timestamp, mask: u32) {
        if mask != 0 {
            self.at(t, mask.count_ones() as u64);
        }
    }
    fn cd(&mut self, _x: u16, _y: u16, _p: u8, t: Timestamp) {
        self.at(t, 1);
    }
    fn cd_columns(&mut self, _xs: &[u16], _ys: &[u16], _ps: &[u8], ts: &[Timestamp]) {
        for &t in ts {
            self.at(t, 1);
        }
    }
    fn trigger(&mut self, _t: Timestamp, _id: u8, _value: bool) {}
    fn others(&mut self, _t: Timestamp, _subtype: u16, _payload: u32) {}
    fn clock_epoch(&mut self, _epoch: ClockEpoch, _t: Timestamp) {}
    fn flush(&mut self) {}
}

pub(crate) fn aedat_fences(rd: &mut unievent_aedat::Aedat4Reader, stream: &unievent_aedat::StreamInfo) -> Result<(Vec<[i64; 4]>, bool), String> {
    let mut rows = Vec::new();
    let (mut mono, mut prev) = (true, i64::MIN);
    rd.begin_traversal(stream);
    let mut ev_idx = 0i64;
    for k in 0..rd.packets.len() {
        if rd.packets[k].stream != stream.id {
            continue;
        }
        let cur = ev_idx;
        ev_idx += 1;
        let mut s = Span::new();
        rd.decode_packet(k, stream, &mut s).map_err(|e| e.to_string())?;
        let Some(first) = s.first else { continue };
        mono &= s.mono && first >= prev;
        prev = s.last;
        rows.push([s.lo, s.hi, cur, s.n as i64]);
    }
    Ok((rows, mono))
}

fn compact_aed_fences(raw: &[[i64; 4]], total_ev_pkts: usize, file_bytes: u64) -> (Vec<AedFence>, bool) {
    if raw.is_empty() {
        return (Vec::new(), false);
    }
    let t_base = raw.iter().map(|r| r[0]).min().unwrap_or(0);
    let wide = raw.iter().any(|r| {
        let d_lo = r[0].saturating_sub(t_base);
        let d_sp = r[1].saturating_sub(r[0]);
        d_lo < 0 || d_lo > u32::MAX as i64 || d_sp < 0 || d_sp > u32::MAX as i64 || r[3] > u32::MAX as i64
    });
    let row_bytes = if wide { 24usize } else { 16usize };
    let budget = ((file_bytes as usize) * 8 / 10_000).max(4096);
    let max_rows = budget.saturating_sub(56) / row_bytes;
    let group = if max_rows == 0 || raw.len() <= max_rows { 1 } else { raw.len().div_ceil(max_rows) };
    let mut out = Vec::with_capacity(raw.len().div_ceil(group));
    for chunk in raw.chunks(group) {
        let mut lo = i64::MAX;
        let mut hi = i64::MIN;
        let mut count = 0u64;
        for r in chunk {
            lo = lo.min(r[0]);
            hi = hi.max(r[1]);
            count += r[3] as u64;
        }
        let p0 = chunk[0][2] as u32;
        let p1 = (chunk[chunk.len() - 1][2] + 1) as u32;
        out.push(AedFence { lo, hi, p0, p1, count: count.min(u32::MAX as u64) as u32 });
    }
    let wide2 = out.iter().any(|f| {
        let d_lo = f.lo.saturating_sub(t_base);
        let d_sp = f.hi.saturating_sub(f.lo);
        d_lo < 0 || d_lo > u32::MAX as i64 || d_sp < 0 || d_sp > u32::MAX as i64
    });
    if let Some(last) = out.last_mut() {
        last.p1 = last.p1.min(total_ev_pkts as u32);
    }
    (out, wide || wide2)
}

fn aed_cache_file(open: &crate::reader::Opening) -> Option<(PathBuf, [u64; 3])> {
    let (canon, st) = stamp(&open.path)?;
    let mut h = std::collections::hash_map::DefaultHasher::new();
    (canon.as_os_str(), &open.stream, "aedat-fences-v2").hash(&mut h);
    Some((cache_dir()?.join(format!("{:016x}.aeidx", h.finish())), st))
}

fn aed_save(path: &PathBuf, st: [u64; 3], rows: &[AedFence], mono: bool, wide: bool) {
    let t_base = rows.iter().map(|r| r.lo).min().unwrap_or(0);
    let flags = (mono as u64) | ((wide as u64) << 1);
    let mut b = AED_MAGIC2.to_vec();
    for v in [st[0], st[1], st[2], t_base as u64, flags, rows.len() as u64] {
        b.extend_from_slice(&v.to_le_bytes());
    }
    if wide {
        for r in rows {
            b.extend_from_slice(&r.lo.to_le_bytes());
            b.extend_from_slice(&r.hi.to_le_bytes());
            b.extend_from_slice(&r.p0.to_le_bytes());
            b.extend_from_slice(&r.count.to_le_bytes());
        }
    } else {
        for r in rows {
            let d_lo = (r.lo - t_base) as u32;
            let d_sp = (r.hi - r.lo) as u32;
            b.extend_from_slice(&d_lo.to_le_bytes());
            b.extend_from_slice(&d_sp.to_le_bytes());
            b.extend_from_slice(&r.p0.to_le_bytes());
            b.extend_from_slice(&r.count.to_le_bytes());
        }
    }
    write_atomic(path, &b);
}

fn aed_load(path: &PathBuf, st: [u64; 3], total_ev_pkts: usize) -> Option<(Vec<AedFence>, bool)> {
    let b = std::fs::read(path).ok()?;
    if b.len() < 56 || &b[..8] != AED_MAGIC2 {
        return None;
    }
    if [le(&b[8..16]), le(&b[16..24]), le(&b[24..32])] != st {
        return None;
    }
    let t_base = le(&b[32..40]) as i64;
    let flags = le(&b[40..48]);
    let mono = flags & 1 != 0;
    let wide = flags & 2 != 0;
    let n = le(&b[48..56]) as usize;
    let row_bytes = if wide { 24 } else { 16 };
    let body = b.get(56..)?;
    if body.len() != n.checked_mul(row_bytes)? {
        return None;
    }
    let mut out = Vec::with_capacity(n);
    if wide {
        for c in body.chunks_exact(24) {
            let lo = le(&c[0..8]) as i64;
            let hi = le(&c[8..16]) as i64;
            let p0 = le32(&c[16..20]);
            let count = le32(&c[20..24]);
            out.push(AedFence { lo, hi, p0, p1: 0, count });
        }
    } else {
        for c in body.chunks_exact(16) {
            let lo = t_base + le32(&c[0..4]) as i64;
            let hi = lo + le32(&c[4..8]) as i64;
            let p0 = le32(&c[8..12]);
            let count = le32(&c[12..16]);
            out.push(AedFence { lo, hi, p0, p1: 0, count });
        }
    }
    for i in 0..out.len() {
        out[i].p1 = if i + 1 < out.len() { out[i + 1].p0 } else { total_ev_pkts as u32 };
    }
    Some((out, mono))
}

impl AedIx {
    fn open(open: &crate::reader::Opening, cache: bool) -> Result<(Self, bool), String> {
        let mut rd = match &open.aedat {
            Some(ix) => unievent_aedat::Aedat4Reader::reopen(&open.path, ix),
            None => unievent_aedat::Aedat4Reader::open(&open.path),
        }
        .map_err(|e| crate::io_message(e, &open.path))?;
        let ix = match &open.aedat {
            Some(ix) => ix.clone(),
            None => Arc::new(rd.index().ok_or("EventWindows: the AEDAT4 file has no stable identity to index")?),
        };
        let stream = rd.event_stream(open.stream.as_deref()).map_err(|e| format!("{}: {e}", open.path))?.clone();
        let ev_pkts: Vec<usize> = rd.packets.iter().enumerate().filter(|(_, p)| p.stream == stream.id).map(|(i, _)| i).collect();
        let file_bytes = std::fs::metadata(&open.path).map(|m| m.len()).unwrap_or(0);
        let file = if cache { aed_cache_file(open) } else { None };
        let (fences, mono, cached) = match file.as_ref().and_then(|(f, st)| aed_load(f, *st, ev_pkts.len())) {
            Some((r, m)) => (r, m, true),
            None => {
                let (raw, m) = aedat_fences(&mut rd, &stream)?;
                let (r, wide) = compact_aed_fences(&raw, ev_pkts.len(), file_bytes);
                if let Some((f, st)) = &file {
                    aed_save(f, *st, &r, m, wide);
                }
                (r, m, false)
            }
        };
        let pool = Mutex::new(vec![rd]);
        Ok((Self { path: open.path.clone(), ix, stream, ev_pkts, fences, mono, pool }, cached))
    }

    fn rows(&self) -> Vec<[i64; 4]> {
        let m = self.mono as i64;
        self.fences.iter().map(|r| [r.lo, r.lo, r.hi, m]).collect()
    }

    fn take(&self) -> Result<unievent_aedat::Aedat4Reader, String> {
        if let Some(r) = self.pool.lock().unwrap_or_else(|e| e.into_inner()).pop() {
            return Ok(r);
        }
        unievent_aedat::Aedat4Reader::reopen(&self.path, &self.ix).map_err(|e| crate::io_message(e, &self.path))
    }

    fn give(&self, r: unievent_aedat::Aedat4Reader) {
        self.pool.lock().unwrap_or_else(|e| e.into_inner()).push(r);
    }

    fn fill(&self, ks: &[AedFence], f: &mut Fill<'_>) -> Result<bool, String> {
        let mut rd = self.take()?;
        let mut ok = Ok(());
        'outer: for r in ks {
            for idx in r.p0 as usize..r.p1 as usize {
                let pkt = self.ev_pkts[idx];
                ok = rd.decode_packet(pkt, &self.stream, f).map_err(|e| e.to_string());
                if ok.is_err() {
                    break 'outer;
                }
            }
        }
        self.give(rd);
        ok?;
        Ok(f.k == f.t.len())
    }

    fn decode_fence(&self, f: &AedFence) -> Result<Cols4, String> {
        let total = f.count as usize;
        let (mut x, mut y, mut p, mut t) = (
            Vec::<u16>::with_capacity(total),
            Vec::<u16>::with_capacity(total),
            Vec::<u8>::with_capacity(total),
            Vec::<i64>::with_capacity(total),
        );
        let ok = {
            let mut fl = Fill {
                x: &mut x.spare_capacity_mut()[..total],
                y: &mut y.spare_capacity_mut()[..total],
                p: &mut p.spare_capacity_mut()[..total],
                t: &mut t.spare_capacity_mut()[..total],
                k: 0,
            };
            self.fill(std::slice::from_ref(f), &mut fl)?
        };
        if !ok {
            return Err("EventWindows: an AEDAT4 packet decoded to another event count than its index row".into());
        }
        unsafe {
            x.set_len(total);
            y.set_len(total);
            p.set_len(total);
            t.set_len(total);
        }
        Ok((x, y, p, t))
    }

    fn span(&self, t0: i64, t1: i64) -> Result<(Cols4, usize, usize), String> {
        let f = &self.fences;
        let none = || Ok(((Vec::new(), Vec::new(), Vec::new(), Vec::new()), 0, 0));
        if t1 <= t0 || f.is_empty() {
            return none();
        }
        if !self.mono {
            let mut w = Win { t0, t1, stop: false, done: false, x: vec![], y: vec![], p: vec![], t: vec![] };
            let mut rd = self.take()?;
            let mut ok = Ok(());
            'outer: for r in f.iter().filter(|r| r.hi >= t0 && r.lo < t1) {
                for idx in r.p0 as usize..r.p1 as usize {
                    ok = rd.decode_packet(self.ev_pkts[idx], &self.stream, &mut w).map_err(|e| e.to_string());
                    if ok.is_err() {
                        break 'outer;
                    }
                }
            }
            self.give(rd);
            ok?;
            let n = w.t.len();
            return Ok(((w.x, w.y, w.p, w.t), 0, n));
        }
        let (s, e) = (f.partition_point(|r| r.hi < t0), f.partition_point(|r| r.lo < t1));
        if e <= s {
            return none();
        }
        let sel = &f[s..e];
        let total: usize = sel.iter().map(|r| r.count as usize).sum();
        let (mut x, mut y, mut p, mut t) = (
            Vec::<u16>::with_capacity(total),
            Vec::<u16>::with_capacity(total),
            Vec::<u8>::with_capacity(total),
            Vec::<i64>::with_capacity(total),
        );
        let nt = if total >= AED_PAR { threads().min(sel.len()).max(1) } else { 1 };
        let per = total.div_ceil(nt).max(1);
        let mut groups: Vec<(&[AedFence], usize)> = Vec::with_capacity(nt);
        let (mut a, mut acc) = (0usize, 0usize);
        for (i, r) in sel.iter().enumerate() {
            acc += r.count as usize;
            if acc >= per || i + 1 == sel.len() {
                groups.push((&sel[a..=i], acc));
                a = i + 1;
                acc = 0;
            }
        }
        let ok = {
            let (mut xs, mut ys, mut ps, mut ts) = (
                &mut x.spare_capacity_mut()[..total],
                &mut y.spare_capacity_mut()[..total],
                &mut p.spare_capacity_mut()[..total],
                &mut t.spare_capacity_mut()[..total],
            );
            let mut jobs: Vec<(&[AedFence], Fill<'_>)> = Vec::with_capacity(groups.len());
            for &(g, n) in &groups {
                let (a, b) = std::mem::take(&mut xs).split_at_mut(n);
                xs = b;
                let (c2, d) = std::mem::take(&mut ys).split_at_mut(n);
                ys = d;
                let (gg, h) = std::mem::take(&mut ps).split_at_mut(n);
                ps = h;
                let (i, j) = std::mem::take(&mut ts).split_at_mut(n);
                ts = j;
                jobs.push((g, Fill { x: a, y: c2, p: gg, t: i, k: 0 }));
            }
            let mut results: Vec<Result<bool, String>> = (0..jobs.len()).map(|_| Ok(false)).collect();
            match (jobs.len() > 1 && !unievent_parallel::in_worker()).then(|| unievent_parallel::pool_for(jobs.len())).flatten() {
                Some(pool) => pool.scope(|sc| {
                    for ((g, mut fl), slot) in jobs.into_iter().zip(results.iter_mut()) {
                        sc.spawn(move |_| *slot = self.fill(g, &mut fl));
                    }
                }),
                None => {
                    for ((g, mut fl), slot) in jobs.into_iter().zip(results.iter_mut()) {
                        *slot = self.fill(g, &mut fl);
                    }
                }
            }
            let mut ok = true;
            for r in results {
                ok &= r?;
            }
            ok
        };
        if !ok {
            return Err("EventWindows: an AEDAT4 packet decoded to another event count than its index row".into());
        }
        unsafe {
            x.set_len(total);
            y.set_len(total);
            p.set_len(total);
            t.set_len(total);
        }
        let (lo, hi) = (t.partition_point(|&v| v < t0), t.partition_point(|&v| v < t1));
        Ok(((x, y, p, t), lo, hi))
    }

    fn batch_decode_fences(&self, t0s: &[i64], t1s: &[i64]) -> Result<(Vec<(usize, usize)>, HashMap<usize, Cols4>), String> {
        let mut ranges = Vec::with_capacity(t0s.len());
        let mut uniq = BTreeSet::new();
        for (&t0, &t1) in t0s.iter().zip(t1s.iter()) {
            if t1 <= t0 || self.fences.is_empty() {
                ranges.push((0, 0));
                continue;
            }
            let (s, e) = if self.mono {
                (self.fences.partition_point(|r| r.hi < t0), self.fences.partition_point(|r| r.lo < t1))
            } else {
                (0, self.fences.len())
            };
            ranges.push((s, e));
            if e > s {
                for k in s..e {
                    if self.mono || (self.fences[k].hi >= t0 && self.fences[k].lo < t1) {
                        uniq.insert(k);
                    }
                }
            }
        }
        let keys: Vec<usize> = uniq.into_iter().collect();
        let mut decoded: Vec<Result<Cols4, String>> = (0..keys.len()).map(|_| Ok((vec![], vec![], vec![], vec![]))).collect();
        let nt = threads().min(keys.len()).max(1);
        match (nt > 1 && !unievent_parallel::in_worker()).then(|| unievent_parallel::pool_for(nt)).flatten() {
            Some(pool) => pool.scope(|sc| {
                let chunk = keys.len().div_ceil(nt).max(1);
                for (kc, dc) in keys.chunks(chunk).zip(decoded.chunks_mut(chunk)) {
                    sc.spawn(move |_| {
                        for (&k, slot) in kc.iter().zip(dc.iter_mut()) {
                            *slot = self.decode_fence(&self.fences[k]);
                        }
                    });
                }
            }),
            None => {
                for (&k, slot) in keys.iter().zip(decoded.iter_mut()) {
                    *slot = self.decode_fence(&self.fences[k]);
                }
            }
        }
        let mut map = HashMap::with_capacity(keys.len());
        for (k, r) in keys.into_iter().zip(decoded) {
            map.insert(k, r?);
        }
        Ok((ranges, map))
    }
}

#[pyclass(module = "event_vision_sdk", name = "EventWindows")]
pub struct PyEventWindows {
    s: Src,
    ix: Mutex<Arc<Ix>>,
    unit: usize,
    n: usize,
    g: (u16, u16),
    cached: bool,
    file: Option<(PathBuf, [u64; 3])>,
}

fn cache_dir() -> Option<PathBuf> {
    let env = |k: &str| std::env::var_os(k).filter(|v| !v.is_empty()).map(PathBuf::from);
    env("EVENT_VISION_SDK_INDEX_DIR")
        .or_else(|| env("XDG_CACHE_HOME").map(|d| d.join("event_vision_sdk").join("index")))
        .or_else(|| env("HOME").map(|h| h.join(".cache").join("event_vision_sdk").join("index")))
}

fn stamp(path: &str) -> Option<(PathBuf, [u64; 3])> {
    let canon = std::fs::canonicalize(path).ok()?;
    let meta = std::fs::metadata(&canon).ok()?;
    let m = meta.modified().ok()?.duration_since(std::time::UNIX_EPOCH).ok()?;
    Some((canon, [meta.len(), m.as_secs(), m.subsec_nanos() as u64]))
}

fn cache_file(open: &crate::reader::Opening) -> Option<(PathBuf, [u64; 3])> {
    let (canon, st) = stamp(&open.path)?;
    let mut h = std::collections::hash_map::DefaultHasher::new();
    (canon.as_os_str(), &open.mode, &open.stream).hash(&mut h);
    Some((cache_dir()?.join(format!("{:016x}.idx", h.finish())), st))
}

fn raw_cache_file(open: &crate::reader::Opening) -> Option<PathBuf> {
    let (canon, _) = stamp(&open.path)?;
    let mut h = std::collections::hash_map::DefaultHasher::new();
    (canon.as_os_str(), open.tb == TimeBase::Absolute, raw_step()).hash(&mut h);
    Some(cache_dir()?.join(format!("{:016x}.ueidx", h.finish())))
}

fn header(st: [u64; 3], records: usize, unit: usize, rows: usize) -> Vec<u8> {
    let mut b = MAGIC.to_vec();
    for v in [st[0], st[1], st[2], records as u64, unit as u64, rows as u64] {
        b.extend_from_slice(&v.to_le_bytes());
    }
    b
}

fn load(path: &PathBuf, st: [u64; 3], records: usize, unit: usize) -> Option<Vec<[i64; 4]>> {
    let rows = records.div_ceil(unit);
    let head = header(st, records, unit, rows);
    let b = std::fs::read(path).ok()?;
    if b.len() != head.len() + rows * 32 || b[..head.len()] != head[..] {
        return None;
    }
    let v: Vec<i64> = b[head.len()..].chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect();
    Some(v.chunks_exact(4).map(|r| [r[0], r[1], r[2], r[3]]).collect())
}

fn save(path: &PathBuf, st: [u64; 3], records: usize, unit: usize, idx: &[[i64; 4]]) {
    let mut b = header(st, records, unit, idx.len());
    for v in idx.iter().flatten() {
        b.extend_from_slice(&v.to_le_bytes());
    }
    write_atomic(path, &b);
}

fn raw_index(open: &crate::reader::Opening, cache: bool) -> Result<(Evt3Index, bool), String> {
    let rawp = Path::new(&open.path);
    let sidecar = index_path(rawp);
    if let Some(i) = Evt3Index::load_from(rawp, &sidecar, open.tb) {
        if !top_file(&sidecar).exists() {
            save_top_v2(rawp, &sidecar, &i);
        }
        return Ok((i, true));
    }
    let file = if cache { raw_cache_file(open) } else { None };
    if let Some((f, i)) = file.as_ref().and_then(|f| Evt3Index::load_from(rawp, f, open.tb).map(|i| (f, i))) {
        if !top_file(f).exists() {
            save_top_v2(rawp, f, &i);
        }
        return Ok((i, true));
    }
    #[cfg(unix)]
    {
        let i = Evt3Index::build_with_step(rawp, open.tb, 0, raw_step()).map_err(|e| e.to_string())?;
        if let Some(f) = &file {
            if let Some(dir) = f.parent() {
                let _ = std::fs::create_dir_all(dir);
            }
            if i.save_to(f).is_ok() {
                save_top_v2(rawp, f, &i);
            }
        }
        Ok((i, false))
    }
    #[cfg(not(unix))]
    {
        let _ = file;
        Err("EventWindows builds a RAW decoder-state index on Unix only".into())
    }
}

fn raw_step() -> u64 {
    std::env::var("EVENT_VISION_SDK_RAW_INDEX_STEP")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .filter(|&n| n >= 4096 && n % 2 == 0)
        .unwrap_or(RAW_STEP)
}

fn raw_rows(idx: &Evt3Index) -> Vec<[i64; 4]> {
    let Some((lo, hi)) = idx.span else { return vec![] };
    let m = idx.monotone as i64;
    let mut edges = vec![lo];
    edges.extend(idx.cuts.iter().map(|c| c.t_before.max(lo)));
    edges.push(hi);
    edges.windows(2).map(|w| [w[0], w[0], w[1], m]).collect()
}

struct Win {
    t0: i64,
    t1: i64,
    stop: bool,
    done: bool,
    x: Vec<u16>,
    y: Vec<u16>,
    p: Vec<u8>,
    t: Vec<i64>,
}

impl Win {
    #[inline(always)]
    fn keep(&mut self, t: i64) -> bool {
        if t >= self.t1 {
            self.done |= self.stop;
            return false;
        }
        t >= self.t0
    }
}

impl Sink for Win {
    #[inline(always)]
    fn cd_vector(&mut self, x0: u16, y: u16, p: u8, t: Timestamp, mut mask: u32) {
        if !self.keep(t) {
            return;
        }
        while mask != 0 {
            self.x.push(x0.wrapping_add(mask.trailing_zeros() as u16));
            self.y.push(y);
            self.p.push(p);
            self.t.push(t);
            mask &= mask - 1;
        }
    }
    #[inline(always)]
    fn cd(&mut self, x: u16, y: u16, p: u8, t: Timestamp) {
        if self.keep(t) {
            self.x.push(x);
            self.y.push(y);
            self.p.push(p);
            self.t.push(t);
        }
    }
    fn cd_columns(&mut self, xs: &[u16], ys: &[u16], ps: &[u8], ts: &[Timestamp]) {
        for i in 0..ts.len() {
            self.cd(xs[i], ys[i], ps[i], ts[i]);
        }
    }
    fn trigger(&mut self, _t: Timestamp, _id: u8, _value: bool) {}
    fn others(&mut self, _t: Timestamp, _subtype: u16, _payload: u32) {}
    fn clock_epoch(&mut self, _epoch: ClockEpoch, _t: Timestamp) {}
    fn flush(&mut self) {}
}

type Cols4 = (Vec<u16>, Vec<u16>, Vec<u8>, Vec<i64>);
type CutRef<'a> = Option<&'a Cut>;

fn indexed_window_error(error: String) -> PyErr {
    if error.starts_with("invalid indexed window ") {
        return PyValueError::new_err(error);
    }
    crate::read_error(error)
}

fn seq_window(path: &str, tb: TimeBase, idx: &Evt3Index, t0: i64, t1: i64) -> Result<Cols4, String> {
    let mut w = Win { t0, t1, stop: idx.monotone, done: false, x: vec![], y: vec![], p: vec![], t: vec![] };
    if t1 > t0 && idx.span.is_some_and(|(lo, hi)| t0 <= hi && t1 > lo) {
        let mut rd = RawReader::open_with(path, tb).map_err(|e| e.to_string())?.with_chunk_size(RAW_CHUNK);
        if idx.monotone {
            if let Some(c) = idx.find(t0) {
                rd = rd.seek_to(c).map_err(|e| e.to_string())?;
            }
        }
        while !w.done && rd.next_chunk(&mut w).map_err(|e| e.to_string())? {}
    }
    Ok((w.x, w.y, w.p, w.t))
}

struct Fill<'a> {
    x: &'a mut [MaybeUninit<u16>],
    y: &'a mut [MaybeUninit<u16>],
    p: &'a mut [MaybeUninit<u8>],
    t: &'a mut [MaybeUninit<i64>],
    k: usize,
}

impl Fill<'_> {
    #[inline(always)]
    fn put(&mut self, x: u16, y: u16, p: u8, t: i64) {
        let k = self.k;
        if k < self.t.len() {
            self.x[k].write(x);
            self.y[k].write(y);
            self.p[k].write(p);
            self.t[k].write(t);
            self.k = k + 1;
        }
    }
}

impl Sink for Fill<'_> {
    #[inline(always)]
    fn cd_vector(&mut self, x0: u16, y: u16, p: u8, t: Timestamp, mut mask: u32) {
        while mask != 0 {
            self.put(x0.wrapping_add(mask.trailing_zeros() as u16), y, p, t);
            mask &= mask - 1;
        }
    }
    #[inline(always)]
    fn cd(&mut self, x: u16, y: u16, p: u8, t: Timestamp) {
        self.put(x, y, p, t);
    }
    fn cd_columns(&mut self, xs: &[u16], ys: &[u16], ps: &[u8], ts: &[Timestamp]) {
        for i in 0..ts.len() {
            self.put(xs[i], ys[i], ps[i], ts[i]);
        }
    }
    fn trigger(&mut self, _t: Timestamp, _id: u8, _value: bool) {}
    fn others(&mut self, _t: Timestamp, _subtype: u16, _payload: u32) {}
    fn clock_epoch(&mut self, _epoch: ClockEpoch, _t: Timestamp) {}
    fn flush(&mut self) {}
}

struct HistSinkU8<'a> {
    out: &'a mut [u8],
    t0: i64,
    t1: i64,
    span: i64,
    w: u16,
    h: u16,
    wo: usize,
    ho: usize,
    ds: usize,
    bins: usize,
    cutoff: u8,
    plane: usize,
}

impl HistSinkU8<'_> {
    #[inline(always)]
    fn put(&mut self, x: u16, y: u16, p: u8, t: i64) {
        if t < self.t0 || t >= self.t1 || x >= self.w || y >= self.h {
            return;
        }
        let ox = (x as usize) / self.ds;
        let oy = (y as usize) / self.ds;
        if ox >= self.wo || oy >= self.ho {
            return;
        }
        let bb = (((t - self.t0) * self.bins as i64) / self.span).min(self.bins as i64 - 1) as usize;
        let ch = if p > 0 { self.bins + bb } else { bb };
        let cell = ch * self.plane + oy * self.wo + ox;
        if self.out[cell] < self.cutoff {
            self.out[cell] += 1;
        }
    }
}

impl Sink for HistSinkU8<'_> {
    #[inline(always)]
    fn cd_vector(&mut self, x0: u16, y: u16, p: u8, t: Timestamp, mut mask: u32) {
        if t < self.t0 || t >= self.t1 || y >= self.h {
            return;
        }
        while mask != 0 {
            self.put(x0.wrapping_add(mask.trailing_zeros() as u16), y, p, t);
            mask &= mask - 1;
        }
    }
    #[inline(always)]
    fn cd(&mut self, x: u16, y: u16, p: u8, t: Timestamp) {
        self.put(x, y, p, t);
    }
    fn cd_columns(&mut self, xs: &[u16], ys: &[u16], ps: &[u8], ts: &[Timestamp]) {
        for i in 0..ts.len() {
            self.put(xs[i], ys[i], ps[i], ts[i]);
        }
    }
    fn trigger(&mut self, _t: Timestamp, _id: u8, _value: bool) {}
    fn others(&mut self, _t: Timestamp, _subtype: u16, _payload: u32) {}
    fn clock_epoch(&mut self, _epoch: ClockEpoch, _t: Timestamp) {}
    fn flush(&mut self) {}
}

struct TensorSinkF32<'a> {
    out: &'a mut [f32],
    t0: i64,
    t1: i64,
    span: i64,
    w: u16,
    h: u16,
    wo: usize,
    ho: usize,
    ds: usize,
    bins: usize,
    plane: usize,
    voxel: bool,
}

impl TensorSinkF32<'_> {
    #[inline(always)]
    fn put(&mut self, x: u16, y: u16, p: u8, t: i64) {
        if t < self.t0 || t >= self.t1 || x >= self.w || y >= self.h {
            return;
        }
        let ox = (x as usize) / self.ds;
        let oy = (y as usize) / self.ds;
        if ox >= self.wo || oy >= self.ho {
            return;
        }
        let pix = oy * self.wo + ox;
        if self.voxel {
            let pol = if p > 0 { 1.0f32 } else { -1.0f32 };
            let u = ((t - self.t0) as f64 * (self.bins - 1) as f64 / self.span as f64) as f32;
            let b0 = (u.floor() as isize).clamp(0, self.bins as isize - 1) as usize;
            let w1 = u - b0 as f32;
            let w0 = 1.0f32 - w1;
            if w0 != 0.0 {
                self.out[b0 * self.plane + pix] += pol * w0;
            }
            if b0 + 1 < self.bins && w1 != 0.0 {
                self.out[(b0 + 1) * self.plane + pix] += pol * w1;
            }
        } else {
            let bb = (((t - self.t0) * self.bins as i64) / self.span).min(self.bins as i64 - 1) as usize;
            let ch = if p > 0 { self.bins + bb } else { bb };
            self.out[ch * self.plane + pix] += 1.0;
        }
    }
}

impl Sink for TensorSinkF32<'_> {
    #[inline(always)]
    fn cd_vector(&mut self, x0: u16, y: u16, p: u8, t: Timestamp, mut mask: u32) {
        if t < self.t0 || t >= self.t1 || y >= self.h {
            return;
        }
        while mask != 0 {
            self.put(x0.wrapping_add(mask.trailing_zeros() as u16), y, p, t);
            mask &= mask - 1;
        }
    }
    #[inline(always)]
    fn cd(&mut self, x: u16, y: u16, p: u8, t: Timestamp) {
        self.put(x, y, p, t);
    }
    fn cd_columns(&mut self, xs: &[u16], ys: &[u16], ps: &[u8], ts: &[Timestamp]) {
        for i in 0..ts.len() {
            self.put(xs[i], ys[i], ps[i], ts[i]);
        }
    }
    fn trigger(&mut self, _t: Timestamp, _id: u8, _value: bool) {}
    fn others(&mut self, _t: Timestamp, _subtype: u16, _payload: u32) {}
    fn clock_epoch(&mut self, _epoch: ClockEpoch, _t: Timestamp) {}
    fn flush(&mut self) {}
}

fn threads() -> usize {
    let env = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<usize>().ok()).filter(|&n| n > 0);
    env("EVENT_VISION_SDK_THREADS")
        .or_else(|| env("RAYON_NUM_THREADS"))
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get()))
}

fn seq_span(path: &str, tb: TimeBase, idx: &Evt3Index, t0: i64, t1: i64) -> Result<(Cols4, usize, usize), String> {
    let c = seq_window(path, tb, idx, t0, t1)?;
    let n = c.3.len();
    Ok((c, 0, n))
}

fn decode_raw_buf(
    raw: &[u8],
    base_off: u64,
    g: (u16, u16),
    tb: TimeBase,
    idx: &Evt3Index,
    s: usize,
    e: usize,
    t0: i64,
    t1: i64,
) -> Result<Option<(Cols4, usize, usize)>, String> {
    let first = if s == 0 { 0 } else { idx.cuts[s - 1].events };
    let mut segs: Vec<(CutRef<'_>, usize, usize, usize, bool)> = Vec::with_capacity(e - s + 1);
    let mut at = first;
    for k in s..=e {
        let stop = if k < idx.cuts.len() { idx.cuts[k].events } else { idx.events };
        let seg_o0 = if k == 0 { 0 } else { idx.cuts[k - 1].offset };
        let seg_o1 = if k < idx.cuts.len() { idx.cuts[k].offset } else { idx.payload_bytes };
        let a = (seg_o0 - base_off) as usize;
        let b = (seg_o1 - base_off) as usize;
        let is_eof = k == idx.cuts.len();
        segs.push((k.checked_sub(1).map(|j| &idx.cuts[j]), (stop - at) as usize, a, b, is_eof));
        at = stop;
    }
    let total = (at - first) as usize;
    let (mut x, mut y, mut p, mut t) = (
        Vec::<u16>::with_capacity(total),
        Vec::<u16>::with_capacity(total),
        Vec::<u8>::with_capacity(total),
        Vec::<i64>::with_capacity(total),
    );
    let geo = Geometry::new(g.0, g.1);
    let nt = if total >= (1 << 15) { threads().min(segs.len()).max(1) } else { 1 };
    let pool = (nt > 1 && !unievent_parallel::in_worker()).then(|| unievent_parallel::pool_for(nt)).flatten();
    let ok = if pool.is_none() {
        let mut f = Fill {
            x: &mut x.spare_capacity_mut()[..total],
            y: &mut y.spare_capacity_mut()[..total],
            p: &mut p.spare_capacity_mut()[..total],
            t: &mut t.spare_capacity_mut()[..total],
            k: 0,
        };
        let base_dec = Evt3Decoder::new(geo).with_time_base(tb);
        let mut dec = match segs[0].0 {
            Some(c) => base_dec.resume(&c.seam),
            None => base_dec,
        };
        dec.decode(raw, &mut f);
        if e == idx.cuts.len() {
            dec.finish(&mut f);
        }
        f.k == total
    } else {
        let (mut xs, mut ys, mut ps, mut ts) = (
            &mut x.spare_capacity_mut()[..total],
            &mut y.spare_capacity_mut()[..total],
            &mut p.spare_capacity_mut()[..total],
            &mut t.spare_capacity_mut()[..total],
        );
        let mut jobs: Vec<(CutRef<'_>, &[u8], bool, Fill<'_>)> = Vec::with_capacity(segs.len());
        for &(c, n, a, b, is_eof) in &segs {
            let (xa, xb) = std::mem::take(&mut xs).split_at_mut(n);
            xs = xb;
            let (ya, yb) = std::mem::take(&mut ys).split_at_mut(n);
            ys = yb;
            let (pa, pb) = std::mem::take(&mut ps).split_at_mut(n);
            ps = pb;
            let (ta, tb2) = std::mem::take(&mut ts).split_at_mut(n);
            ts = tb2;
            jobs.push((c, &raw[a..b], is_eof, Fill { x: xa, y: ya, p: pa, t: ta, k: 0 }));
        }
        let mut results = vec![false; jobs.len()];
        pool.unwrap().scope(|sc| {
            for ((c, sl, is_eof, mut fl), slot) in jobs.into_iter().zip(results.iter_mut()) {
                sc.spawn(move |_| {
                    let base_dec = Evt3Decoder::new(geo).with_time_base(tb);
                    let mut dec = match c {
                        Some(cut) => base_dec.resume(&cut.seam),
                        None => base_dec,
                    };
                    dec.decode(sl, &mut fl);
                    if is_eof {
                        dec.finish(&mut fl);
                    }
                    *slot = fl.k == fl.t.len();
                });
            }
        });
        results.into_iter().all(|v| v)
    };
    if !ok {
        return Ok(None);
    }
    unsafe {
        x.set_len(total);
        y.set_len(total);
        p.set_len(total);
        t.set_len(total);
    }
    let (lo, hi) = (t.partition_point(|&v| v < t0), t.partition_point(|&v| v < t1));
    Ok(Some(((x, y, p, t), lo, hi)))
}

#[cfg(unix)]
fn raw_span_fd(
    raw_file: &std::fs::File,
    header_bytes: u64,
    path: &str,
    g: (u16, u16),
    tb: TimeBase,
    idx: &Evt3Index,
    t0: i64,
    t1: i64,
) -> Result<(Cols4, usize, usize), String> {
    use std::os::unix::fs::FileExt;
    if !idx.monotone {
        return seq_span(path, tb, idx, t0, t1);
    }
    if t1 <= t0 || !idx.span.is_some_and(|(lo, hi)| t0 <= hi && t1 > lo) {
        return Ok(((Vec::new(), Vec::new(), Vec::new(), Vec::new()), 0, 0));
    }
    let s = idx.cuts.partition_point(|c| c.t_before < t0);
    let e = idx.cuts.partition_point(|c| c.t_before < t1);
    let off0 = if s == 0 { 0 } else { idx.cuts[s - 1].offset };
    let off1 = if e < idx.cuts.len() { idx.cuts[e].offset } else { idx.payload_bytes };
    let mut raw = vec![0u8; (off1 - off0) as usize];
    raw_file.read_exact_at(&mut raw, header_bytes + off0).map_err(|err| err.to_string())?;
    match decode_raw_buf(&raw, off0, g, tb, idx, s, e, t0, t1)? {
        Some(res) => Ok(res),
        None => seq_span(path, tb, idx, t0, t1),
    }
}

#[cfg(not(unix))]
fn raw_span_fd(
    _raw_file: &std::fs::File,
    _header_bytes: u64,
    path: &str,
    _g: (u16, u16),
    tb: TimeBase,
    idx: &Evt3Index,
    t0: i64,
    t1: i64,
) -> Result<(Cols4, usize, usize), String> {
    seq_span(path, tb, idx, t0, t1)
}

fn raw_span_http(h: &RawHttp, t0: i64, t1: i64) -> Result<(Cols4, usize, usize), String> {
    if t1 <= t0 || !h.base.span.is_some_and(|(lo, hi)| t0 <= hi && t1 > lo) {
        return Ok(((Vec::new(), Vec::new(), Vec::new(), Vec::new()), 0, 0));
    }
    if !h.base.monotone {
        return Err("HTTP EventWindows requires a monotone EVT3 index".into());
    }
    let idx = h.slice(t0, t1)?;
    let s = idx.cuts.partition_point(|c| c.t_before < t0);
    let e = idx.cuts.partition_point(|c| c.t_before < t1);
    let off0 = if s == 0 { 0 } else { idx.cuts[s - 1].offset };
    let off1 = if e < idx.cuts.len() { idx.cuts[e].offset } else { idx.payload_bytes };
    let raw = h.raw_client.get_data(&h.raw_path, h.header_bytes + off0, (off1 - off0) as usize)?;
    decode_raw_buf(&raw, off0, h.g, h.tb, &idx, s, e, t0, t1)?.ok_or_else(|| "HTTP RAW window decode count mismatch".into())
}

fn cut_to_win_seam(cut: Option<&Cut>, tb: TimeBase) -> (WinSeam, [u8; 16], usize) {
    let mut carry = [0u8; 16];
    let Some(c) = cut else {
        return (
            WinSeam {
                loops: 0,
                shift: if tb == TimeBase::Absolute { 0 } else { -1 },
                hv: 0,
                low: 0,
                row: 0,
                yv: 0,
                hasvb: 0,
                vbx: 0,
                vbpol: 0,
                started: 0,
            },
            carry,
            0,
        );
    };
    let w = c.seam.to_words();
    let clen = ((w[5] >> 8) as usize).min(16);
    for (i, b) in carry.iter_mut().enumerate().take(clen) {
        *b = (w[8 + i / 8] >> (8 * (i % 8))) as u8;
    }
    let vb = (w[4] >> 32) as u32;
    let seam = WinSeam {
        loops: w[2] as i64,
        shift: if tb == TimeBase::Absolute { 0 } else { w[3] as i64 },
        hv: w[0] as i32,
        low: w[1] as i32,
        row: ((w[5] & 2 != 0) && (w[5] & 4 != 0)) as i32,
        yv: (w[4] & 0xFFFF_FFFF) as i32,
        hasvb: (w[5] & 1 != 0) as i32,
        vbx: (vb & 0x7FF) as i32,
        vbpol: ((vb >> 11) & 1) as i32,
        started: 1,
    };
    (seam, carry, clen)
}

fn parse_repr(repr: &str) -> Result<u32, String> {
    match repr {
        "stacked_histogram" => Ok(0),
        "voxel" => Ok(1),
        "stacked_histogram_f32" => Ok(2),
        _ => Err(format!("unknown repr '{repr}'; expected 'stacked_histogram', 'voxel', or 'stacked_histogram_f32'")),
    }
}

fn default_nvrtc_paths(nvrtc: Option<Vec<String>>) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Some(v) = nvrtc {
        for s in v {
            out.push(PathBuf::from(s));
        }
    }
    for cand in [
        "/usr/local/cuda/lib64/libnvrtc.so.12",
        "/usr/local/cuda-12.8/lib64/libnvrtc.so.12",
        "/usr/local/cuda-12.6/lib64/libnvrtc.so.12",
        "/usr/local/cuda/lib64/libnvrtc.so",
    ] {
        let p = PathBuf::from(cand);
        if p.exists() {
            out.push(p);
        }
    }
    out
}

fn get_win_gpu(device: i32, nvrtc: &[PathBuf]) -> Result<Arc<Mutex<WinGpu>>, String> {
    static POOL: OnceLock<Mutex<HashMap<i32, Arc<Mutex<WinGpu>>>>> = OnceLock::new();
    let map = POOL.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = map.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(g) = guard.get(&device) {
        return Ok(g.clone());
    }
    let gpu = WinGpu::new(device, nvrtc).map_err(|e| e.0)?;
    let arc = Arc::new(Mutex::new(gpu));
    guard.insert(device, arc.clone());
    Ok(arc)
}

struct Ix {
    rows: Vec<[i64; 4]>,
    mono: bool,
    exact: bool,
}

impl Ix {
    fn new(rows: Vec<[i64; 4]>) -> Arc<Self> {
        let mono = rows.iter().all(|r| r[3] != 0) && rows.windows(2).all(|w| w[1][1] >= w[0][2]);
        let exact = rows.iter().all(|r| r[3] != 2);
        Arc::new(Self { rows, mono, exact })
    }

    fn blocks(&self, t0: i64, t1: i64) -> (usize, usize) {
        let idx = &self.rows;
        if self.mono {
            (idx.partition_point(|r| r[2] < t0), idx.partition_point(|r| r[1] < t1))
        } else {
            let hit = |r: &[i64; 4]| r[2] >= t0 && r[1] < t1;
            match idx.iter().position(hit) {
                Some(a) => (a, idx.len() - idx.iter().rev().position(hit).unwrap()),
                None => (0, 0),
            }
        }
    }
}

struct PlanWin {
    off0: u64,
    off1: u64,
    t0: i64,
    t1: i64,
    seam: WinSeam,
    carry: [u8; 16],
    clen: usize,
    empty: bool,
}

fn plan_raw_win(idx: &Evt3Index, tb: TimeBase, t0: i64, t1: i64) -> PlanWin {
    if t1 <= t0 || !idx.span.is_some_and(|(lo, hi)| t0 <= hi && t1 > lo) {
        return PlanWin { off0: 0, off1: 0, t0, t1, seam: WinSeam::default(), carry: [0; 16], clen: 0, empty: true };
    }
    let s = idx.cuts.partition_point(|c| c.t_before < t0);
    let e = idx.cuts.partition_point(|c| c.t_before < t1);
    let off0 = if s == 0 { 0 } else { idx.cuts[s - 1].offset };
    let off1 = if e < idx.cuts.len() { idx.cuts[e].offset } else { idx.payload_bytes };
    let cut = s.checked_sub(1).map(|j| &idx.cuts[j]);
    let (seam, carry, clen) = cut_to_win_seam(cut, tb);
    PlanWin { off0, off1, t0, t1, seam, carry, clen, empty: off1 <= off0 && clen == 0 }
}

#[cfg(unix)]
fn fine_row_to_win_seam(row: unievent_evt::evt3_win::FineRow, meta: &UeIdx4Meta) -> WinSeam {
    let t_abs = row.t_state.wrapping_add(meta.shift) as u64;
    WinSeam {
        loops: (t_abs >> 24) as i64,
        shift: meta.shift,
        hv: ((t_abs >> 12) & 0xFFF) as i32,
        low: (t_abs & 0xFFF) as i32,
        row: (row.y() < meta.height) as i32,
        yv: row.y() as i32,
        hasvb: row.hvb() as i32,
        vbx: (row.vb() & 0x7FF) as i32,
        vbpol: ((row.vb() >> 11) & 1) as i32,
        started: row.started() as i32,
    }
}

#[cfg(unix)]
fn plan_fast4_win(r: &UeIdx4Reader, t0: i64, t1: i64) -> PlanWin {
    match r.plan_byte_range(t0, t1) {
        Some((off0, off1, row_s, _, _)) => PlanWin {
            off0,
            off1,
            t0,
            t1,
            seam: fine_row_to_win_seam(row_s, &r.meta),
            carry: [0; 16],
            clen: 0,
            empty: off1 <= off0,
        },
        None => PlanWin { off0: 0, off1: 0, t0, t1, seam: WinSeam::default(), carry: [0; 16], clen: 0, empty: true },
    }
}

impl PyEventWindows {
    fn ix(&self) -> Arc<Ix> {
        self.ix.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    fn h5(&self) -> &Mutex<unievent_datasets::Hdf5Stream> {
        match &self.s {
            Src::H5(s) => s,
            _ => unreachable!("HDF5 path on non-HDF5 source"),
        }
    }

    fn span(&self, t0: i64, t1: i64) -> Option<Result<(Cols4, usize, usize), String>> {
        match &self.s {
            Src::Raw(r) => Some(raw_span_fd(&r.raw_file, r.header_bytes, &r.path, r.g, r.tb, &r.idx, t0, t1)),
            Src::Lazy(l) => Some(l.slice(t0, t1).and_then(|i| raw_span_fd(&l.raw_file, l.header_bytes, &l.path, l.g, l.tb, &i, t0, t1))),
            #[cfg(unix)]
            Src::Fast4(r) => Some(r.read_window(t0, t1).map(|c| {
                let n = c.len();
                ((c.x.as_slice().to_vec(), c.y.as_slice().to_vec(), c.p.as_slice().to_vec(), c.t.as_slice().to_vec()), 0, n)
            })),
            Src::Http(h) => Some(raw_span_http(h, t0, t1)),
            Src::Aed(a) => Some(a.span(t0, t1)),
            Src::H5(_) => None,
        }
    }

    fn exact(&self) -> Result<Arc<Ix>, String> {
        let rows = self.h5().lock().unwrap_or_else(|e| e.into_inner()).time_index()?;
        if let Some((f, st)) = &self.file {
            save(f, *st, self.n, self.unit, &rows);
        }
        let ix = Ix::new(rows);
        *self.ix.lock().unwrap_or_else(|e| e.into_inner()) = ix.clone();
        Ok(ix)
    }

    fn read(&self, t0: i64, t1: i64) -> Result<Events, String> {
        if let Some(got) = self.span(t0, t1) {
            let ((x, y, p, t), lo, hi) = got?;
            let mono = t.windows(2).all(|w| w[0] <= w[1]);
            let data = Arc::new(Vecs::Soa { x, y, p, t }.seal(mono, self.g));
            return Ok(Events::new(Piece { data, off: lo, len: hi - lo }, self.g, None));
        }
        let ix = self.ix();
        match self.read_with(&ix, t0, t1)? {
            Some(events) => Ok(events),
            None => {
                let ix = self.exact()?;
                self.read_with(&ix, t0, t1)?.ok_or_else(|| "EventWindows: exact index did not verify".into())
            }
        }
    }

    fn read_with(&self, ix: &Ix, t0: i64, t1: i64) -> Result<Option<Events>, String> {
        let (k0, k1) = ix.blocks(t0, t1);
        let empty = || Events::new(Piece::whole(Arc::new(Vecs::Soa { x: vec![], y: vec![], p: vec![], t: vec![] }.seal(true, self.g))), self.g, None);
        if t1 <= t0 || k1 <= k0 {
            return Ok(Some(empty()));
        }
        let (a, b) = (k0 * self.unit, (k1 * self.unit).min(self.n));
        let got = {
            let mut s = self.h5().lock().unwrap_or_else(|e| e.into_inner());
            s.seek(a)?;
            s.next(b - a)?
        };
        let Some((mut x, mut y, mut p, mut t)) = got else { return Ok(Some(empty())) };
        if !ix.exact {
            let sorted = t.windows(2).all(|w| w[0] <= w[1]);
            let low = t.first().is_none_or(|&v| v >= ix.rows[k0][0]);
            let high = k1 >= ix.rows.len() || t.last().is_none_or(|&v| v <= ix.rows[k1][0]);
            if !(sorted && low && high) {
                return Ok(None);
            }
        }
        if ix.mono {
            let (lo, hi) = (t.partition_point(|&v| v < t0), t.partition_point(|&v| v < t1));
            let data = Arc::new(Vecs::Soa { x, y, p, t }.seal(true, self.g));
            return Ok(Some(Events::new(Piece { data, off: lo, len: hi - lo }, self.g, None)));
        }
        let mut k = 0;
        for i in 0..t.len() {
            if t[i] >= t0 && t[i] < t1 {
                (x[k], y[k], p[k], t[k]) = (x[i], y[i], p[i], t[i]);
                k += 1;
            }
        }
        x.truncate(k);
        y.truncate(k);
        p.truncate(k);
        t.truncate(k);
        let mono = t.windows(2).all(|w| w[0] <= w[1]);
        Ok(Some(Events::new(Piece::whole(Arc::new(Vecs::Soa { x, y, p, t }.seal(mono, self.g))), self.g, None)))
    }

    fn gpu_one_inner(
        &self,
        t0: i64,
        t1: i64,
        bins: u32,
        cutoff: u32,
        ds: u32,
        mode: u32,
        device: i32,
        nvrtc: &[PathBuf],
    ) -> Result<DeviceArray, String> {
        let (w, h) = (self.g.0 as u32, self.g.1 as u32);
        let ho = (h / ds).max(1) as i64;
        let wo = (w / ds).max(1) as i64;
        let ch = if mode == 1 { bins as i64 } else { (2 * bins) as i64 };
        let gpu_arc = get_win_gpu(device, nvrtc)?;
        let mut gpu = gpu_arc.lock().unwrap_or_else(|e| e.into_inner());
        let buf = match &self.s {
            Src::Raw(r) => {
                if !r.idx.monotone {
                    return Err("gpu_tensor requires a monotone EVT3 index".into());
                }
                let plan = plan_raw_win(&r.idx, r.tb, t0, t1);
                if plan.empty {
                    gpu.run_staged_one(0, WinSeam::default(), t0, t1, h, w, ds, bins, cutoff, mode).map_err(|e| e.0)?
                } else {
                    let raw_len = (plan.off1 - plan.off0) as usize;
                    let total = plan.clen + raw_len;
                    let stage = gpu.stage_mut(total).map_err(|e| e.0)?;
                    if plan.clen > 0 {
                        stage[..plan.clen].copy_from_slice(&plan.carry[..plan.clen]);
                    }
                    #[cfg(unix)]
                    {
                        use std::os::unix::fs::FileExt;
                        r.raw_file.read_exact_at(&mut stage[plan.clen..total], r.header_bytes + plan.off0).map_err(|e| e.to_string())?;
                    }
                    gpu.run_staged_one(total, plan.seam, t0, t1, h, w, ds, bins, cutoff, mode).map_err(|e| e.0)?
                }
            }
            Src::Lazy(l) => {
                if !l.base.monotone {
                    return Err("gpu_tensor requires a monotone EVT3 index".into());
                }
                let idx = l.slice(t0, t1)?;
                let plan = plan_raw_win(&idx, l.tb, t0, t1);
                if plan.empty {
                    gpu.run_staged_one(0, WinSeam::default(), t0, t1, h, w, ds, bins, cutoff, mode).map_err(|e| e.0)?
                } else {
                    let raw_len = (plan.off1 - plan.off0) as usize;
                    let total = plan.clen + raw_len;
                    let stage = gpu.stage_mut(total).map_err(|e| e.0)?;
                    if plan.clen > 0 {
                        stage[..plan.clen].copy_from_slice(&plan.carry[..plan.clen]);
                    }
                    #[cfg(unix)]
                    {
                        use std::os::unix::fs::FileExt;
                        l.raw_file.read_exact_at(&mut stage[plan.clen..total], l.header_bytes + plan.off0).map_err(|e| e.to_string())?;
                    }
                    gpu.run_staged_one(total, plan.seam, t0, t1, h, w, ds, bins, cutoff, mode).map_err(|e| e.0)?
                }
            }
            #[cfg(unix)]
            Src::Fast4(r) => {
                if !r.meta.monotone() {
                    return Err("gpu_tensor requires a monotone EVT3 index".into());
                }
                let plan = plan_fast4_win(r, t0, t1);
                if plan.empty {
                    gpu.run_staged_one(0, WinSeam::default(), t0, t1, h, w, ds, bins, cutoff, mode).map_err(|e| e.0)?
                } else {
                    use std::os::unix::fs::FileExt;
                    let raw_len = (plan.off1 - plan.off0) as usize;
                    let stage = gpu.stage_mut(raw_len).map_err(|e| e.0)?;
                    r.raw_file.read_exact_at(stage, r.meta.header_bytes + plan.off0).map_err(|e| e.to_string())?;
                    gpu.run_staged_one(raw_len, plan.seam, t0, t1, h, w, ds, bins, cutoff, mode).map_err(|e| e.0)?
                }
            }
            Src::Http(rh) => {
                if !rh.base.monotone {
                    return Err("gpu_tensor requires a monotone EVT3 index".into());
                }
                let idx = rh.slice(t0, t1)?;
                let plan = plan_raw_win(&idx, rh.tb, t0, t1);
                if plan.empty {
                    gpu.run_staged_one(0, WinSeam::default(), t0, t1, h, w, ds, bins, cutoff, mode).map_err(|e| e.0)?
                } else {
                    let raw_len = (plan.off1 - plan.off0) as usize;
                    let total = plan.clen + raw_len;
                    let stage = gpu.stage_mut(total).map_err(|e| e.0)?;
                    if plan.clen > 0 {
                        stage[..plan.clen].copy_from_slice(&plan.carry[..plan.clen]);
                    }
                    rh.raw_client.get_data_into(&rh.raw_path, rh.header_bytes + plan.off0, &mut stage[plan.clen..total])?;
                    gpu.run_staged_one(total, plan.seam, t0, t1, h, w, ds, bins, cutoff, mode).map_err(|e| e.0)?
                }
            }
            _ => return Err("gpu_tensor currently supports EVT3 RAW and HTTP sources".into()),
        };
        Ok(DeviceArray::from_buf(buf, vec![ch, ho, wo], device, mode != 0))
    }

    fn gpu_batch_inner(
        &self,
        t0s: &[i64],
        t1s: &[i64],
        bins: u32,
        cutoff: u32,
        ds: u32,
        mode: u32,
        device: i32,
        nvrtc: &[PathBuf],
    ) -> Result<DeviceArray, String> {
        let k = t0s.len();
        let (w, h) = (self.g.0 as u32, self.g.1 as u32);
        let ho = (h / ds).max(1) as i64;
        let wo = (w / ds).max(1) as i64;
        let ch = if mode == 1 { bins as i64 } else { (2 * bins) as i64 };
        let gpu_arc = get_win_gpu(device, nvrtc)?;
        let mut gpu = gpu_arc.lock().unwrap_or_else(|e| e.into_inner());
        let out = gpu.alloc_batch_out(k, h, w, ds, bins, mode).map_err(|e| e.0)?;
        if k == 0 {
            return Ok(DeviceArray::from_buf(out, vec![0, ch, ho, wo], device, mode != 0));
        }
        enum RawAccess<'a> {
            Local(&'a std::fs::File, u64),
            Http(&'a RawHttp),
        }
        let (plans, access): (Vec<PlanWin>, RawAccess<'_>) = match &self.s {
            Src::Raw(r) => {
                if !r.idx.monotone {
                    return Err("gpu tensors_batch requires a monotone EVT3 index".into());
                }
                let ps = t0s.iter().zip(t1s.iter()).map(|(&a, &b)| plan_raw_win(&r.idx, r.tb, a, b)).collect();
                (ps, RawAccess::Local(&r.raw_file, r.header_bytes))
            }
            Src::Lazy(l) => {
                if !l.base.monotone {
                    return Err("gpu tensors_batch requires a monotone EVT3 index".into());
                }
                let ps = if k >= 64 {
                    let full = l.load_all()?;
                    t0s.iter().zip(t1s.iter()).map(|(&a, &b)| plan_raw_win(&full, l.tb, a, b)).collect()
                } else {
                    let mut v = Vec::with_capacity(k);
                    for (&a, &b) in t0s.iter().zip(t1s.iter()) {
                        let idx = l.slice(a, b)?;
                        v.push(plan_raw_win(&idx, l.tb, a, b));
                    }
                    v
                };
                (ps, RawAccess::Local(&l.raw_file, l.header_bytes))
            }
            #[cfg(unix)]
            Src::Fast4(r) => {
                if !r.meta.monotone() {
                    return Err("gpu tensors_batch requires a monotone EVT3 index".into());
                }
                let ps = t0s.iter().zip(t1s.iter()).map(|(&a, &b)| plan_fast4_win(r, a, b)).collect();
                (ps, RawAccess::Local(&r.raw_file, r.meta.header_bytes))
            }
            Src::Http(rh) => {
                if !rh.base.monotone {
                    return Err("gpu tensors_batch requires a monotone EVT3 index".into());
                }
                let mut v = Vec::with_capacity(k);
                for (&a, &b) in t0s.iter().zip(t1s.iter()) {
                    let idx = rh.slice(a, b)?;
                    v.push(plan_raw_win(&idx, rh.tb, a, b));
                }
                (v, RawAccess::Http(rh))
            }
            _ => return Err("gpu tensors_batch currently supports EVT3 RAW and HTTP sources".into()),
        };

        let mut start_i = 0usize;
        let mut chunk_idx = 0usize;
        while start_i < k {
            let mut end_i = start_i;
            let mut est_bytes = 0usize;
            while end_i < k {
                let p = &plans[end_i];
                let need = if p.empty { 0 } else { p.clen + (p.off1 - p.off0) as usize };
                if end_i > start_i && est_bytes + need > GPU_STAGE_CHUNK {
                    break;
                }
                est_bytes += need;
                end_i += 1;
            }
            let sub = &plans[start_i..end_i];
            let sub_k = sub.len();
            let mut no_carry: Vec<(u64, u64, usize)> = Vec::new();
            let mut has_carry: Vec<usize> = Vec::new();
            for (li, p) in sub.iter().enumerate() {
                if p.empty {
                    continue;
                }
                if p.clen == 0 {
                    no_carry.push((p.off0, p.off1, li));
                } else {
                    has_carry.push(li);
                }
            }
            no_carry.sort_unstable_by_key(|x| x.0);
            struct Run {
                off0: u64,
                off1: u64,
                stage_off: usize,
            }
            let mut runs: Vec<Run> = Vec::new();
            let mut win_run: Vec<Option<(usize, u64)>> = vec![None; sub_k];
            for (a, b, li) in no_carry {
                if let Some(last) = runs.last_mut() {
                    if a <= last.off1 + 65536 {
                        if b > last.off1 {
                            last.off1 = b;
                        }
                        let ridx = runs.len() - 1;
                        win_run[li] = Some((ridx, a));
                        continue;
                    }
                }
                let ridx = runs.len();
                runs.push(Run { off0: a, off1: b, stage_off: 0 });
                win_run[li] = Some((ridx, a));
            }
            let mut stage_pos = 0usize;
            for r in &mut runs {
                r.stage_off = stage_pos;
                stage_pos += (r.off1 - r.off0) as usize;
                if stage_pos & 1 != 0 {
                    stage_pos += 1;
                }
            }
            let mut carry_slots: Vec<(usize, usize)> = Vec::with_capacity(has_carry.len());
            for li in has_carry {
                let p = &sub[li];
                let slot_off = stage_pos;
                carry_slots.push((li, slot_off));
                stage_pos += p.clen + (p.off1 - p.off0) as usize;
                if stage_pos & 1 != 0 {
                    stage_pos += 1;
                }
            }
            let mut descs = vec![WinDesc::default(); sub_k];
            for li in 0..sub_k {
                let p = &sub[li];
                if p.empty {
                    continue;
                }
                if let Some((ridx, a)) = win_run[li] {
                    let r = &runs[ridx];
                    let off = r.stage_off + (a - r.off0) as usize;
                    let len = (p.off1 - p.off0) as usize;
                    descs[li] = WinDesc { word_off: (off / 2) as i64, n_words: (len / 2) as i64, t0: p.t0, t1: p.t1, seam: p.seam };
                }
            }
            for &(li, slot_off) in &carry_slots {
                let p = &sub[li];
                let len = p.clen + (p.off1 - p.off0) as usize;
                descs[li] = WinDesc { word_off: (slot_off / 2) as i64, n_words: (len / 2) as i64, t0: p.t0, t1: p.t1, seam: p.seam };
            }
            if stage_pos > 0 {
                let slot = chunk_idx & 1;
                let stage = gpu.stage_slot_mut(slot, stage_pos).map_err(|e| e.0)?;
                match access {
                    RawAccess::Local(rf, hb) => {
                        #[cfg(unix)]
                        {
                            use std::os::unix::fs::FileExt;
                            let mut jobs: Vec<(u64, &mut [u8])> = Vec::with_capacity(runs.len() + carry_slots.len());
                            let mut cur = stage;
                            let mut cursor = 0usize;
                            for r in &runs {
                                let pad = r.stage_off - cursor;
                                let (_, rest) = std::mem::take(&mut cur).split_at_mut(pad);
                                let len = (r.off1 - r.off0) as usize;
                                let (dst, rest2) = rest.split_at_mut(len);
                                cur = rest2;
                                cursor = r.stage_off + len;
                                jobs.push((hb + r.off0, dst));
                            }
                            for &(li, slot_off) in &carry_slots {
                                let p = &sub[li];
                                let pad = slot_off - cursor;
                                let (_, rest) = std::mem::take(&mut cur).split_at_mut(pad);
                                let len = p.clen + (p.off1 - p.off0) as usize;
                                let (dst, rest2) = rest.split_at_mut(len);
                                cur = rest2;
                                cursor = slot_off + len;
                                dst[..p.clen].copy_from_slice(&p.carry[..p.clen]);
                                jobs.push((hb + p.off0, &mut dst[p.clen..]));
                            }
                            let nt = threads().min(jobs.len()).max(1);
                            let mut errs: Vec<Result<(), String>> = (0..nt).map(|_| Ok(())).collect();
                            match (nt > 1 && !unievent_parallel::in_worker()).then(|| unievent_parallel::pool_for(nt)).flatten() {
                                Some(pool) => pool.scope(|sc| {
                                    let chunk = jobs.len().div_ceil(nt).max(1);
                                    for (jchunk, slot_e) in jobs.chunks_mut(chunk).zip(errs.iter_mut()) {
                                        sc.spawn(move |_| {
                                            for (off, dst) in jchunk.iter_mut() {
                                                if let Err(e) = rf.read_exact_at(dst, *off) {
                                                    *slot_e = Err(e.to_string());
                                                    return;
                                                }
                                            }
                                        });
                                    }
                                }),
                                None => {
                                    for (off, dst) in jobs.iter_mut() {
                                        rf.read_exact_at(dst, *off).map_err(|e| e.to_string())?;
                                    }
                                }
                            }
                            for r in errs {
                                r?;
                            }
                        }
                    }
                    RawAccess::Http(rh) => {
                        for r in &runs {
                            let len = (r.off1 - r.off0) as usize;
                            rh.raw_client.get_data_into(&rh.raw_path, rh.header_bytes + r.off0, &mut stage[r.stage_off..r.stage_off + len])?;
                        }
                        for &(li, slot_off) in &carry_slots {
                            let p = &sub[li];
                            let rlen = (p.off1 - p.off0) as usize;
                            stage[slot_off..slot_off + p.clen].copy_from_slice(&p.carry[..p.clen]);
                            rh.raw_client.get_data_into(&rh.raw_path, rh.header_bytes + p.off0, &mut stage[slot_off + p.clen..slot_off + p.clen + rlen])?;
                        }
                    }
                }
                gpu.launch_staged_batch_slot(slot, &out, start_i, stage_pos, &descs, h, w, ds, bins, cutoff, mode).map_err(|e| e.0)?;
                chunk_idx += 1;
            }
            start_i = end_i;
        }
        gpu.sync_all().map_err(|e| e.0)?;
        Ok(DeviceArray::from_buf(out, vec![k as i64, ch, ho, wo], device, mode != 0))
    }

    fn h5_batch_read_blocks(&self, t0s: &[i64], t1s: &[i64]) -> Result<(Arc<Ix>, Vec<(usize, usize)>, HashMap<usize, Cols4>), String> {
        let mut ix = self.ix();
        if !ix.exact {
            ix = self.exact()?;
        }
        let mut ranges = Vec::with_capacity(t0s.len());
        let mut uniq = BTreeSet::new();
        for (&t0, &t1) in t0s.iter().zip(t1s.iter()) {
            if t1 <= t0 {
                ranges.push((0, 0));
                continue;
            }
            let (k0, k1) = ix.blocks(t0, t1);
            ranges.push((k0, k1));
            for k in k0..k1 {
                uniq.insert(k);
            }
        }
        let keys: Vec<usize> = uniq.into_iter().collect();
        let mut runs: Vec<(usize, usize)> = Vec::new();
        for k in keys {
            if let Some(last) = runs.last_mut() {
                if k == last.1 {
                    last.1 = k + 1;
                    continue;
                }
            }
            runs.push((k, k + 1));
        }
        let mut map: HashMap<usize, Cols4> = HashMap::new();
        let mut s = self.h5().lock().unwrap_or_else(|e| e.into_inner());
        for (a_blk, b_blk) in runs {
            let start = a_blk * self.unit;
            let end = (b_blk * self.unit).min(self.n);
            s.seek(start)?;
            let Some((x, y, p, t)) = s.next(end - start)? else { continue };
            let mut pos = 0usize;
            for blk in a_blk..b_blk {
                let blen = ((blk + 1) * self.unit).min(self.n) - blk * self.unit;
                let take = blen.min(t.len().saturating_sub(pos));
                map.insert(
                    blk,
                    (
                        x[pos..pos + take].to_vec(),
                        y[pos..pos + take].to_vec(),
                        p[pos..pos + take].to_vec(),
                        t[pos..pos + take].to_vec(),
                    ),
                );
                pos += take;
            }
        }
        Ok((ix, ranges, map))
    }

    fn raw_batch_decode_segs(
        raw_file: &std::fs::File,
        header_bytes: u64,
        g: (u16, u16),
        tb: TimeBase,
        idx: &Evt3Index,
        t0s: &[i64],
        t1s: &[i64],
    ) -> Result<(Vec<(usize, usize)>, HashMap<usize, Cols4>), String> {
        let mut ranges = Vec::with_capacity(t0s.len());
        let mut uniq = BTreeSet::new();
        for (&t0, &t1) in t0s.iter().zip(t1s.iter()) {
            if t1 <= t0 || !idx.span.is_some_and(|(lo, hi)| t0 <= hi && t1 > lo) {
                ranges.push((1, 0));
                continue;
            }
            let s = idx.cuts.partition_point(|c| c.t_before < t0);
            let e = idx.cuts.partition_point(|c| c.t_before < t1);
            ranges.push((s, e));
            for k in s..=e {
                uniq.insert(k);
            }
        }
        let keys: Vec<usize> = uniq.into_iter().collect();
        let geo = Geometry::new(g.0, g.1);
        let mut decoded: Vec<Result<Cols4, String>> = (0..keys.len()).map(|_| Ok((vec![], vec![], vec![], vec![]))).collect();
        let nt = threads().min(keys.len()).max(1);
        let decode_one = |k: usize| -> Result<Cols4, String> {
            let cut = k.checked_sub(1).map(|j| &idx.cuts[j]);
            let off0 = cut.map_or(0, |c| c.offset);
            let off1 = if k < idx.cuts.len() { idx.cuts[k].offset } else { idx.payload_bytes };
            let ev0 = cut.map_or(0, |c| c.events);
            let ev1 = if k < idx.cuts.len() { idx.cuts[k].events } else { idx.events };
            let total = (ev1 - ev0) as usize;
            let mut raw = vec![0u8; (off1 - off0) as usize];
            #[cfg(unix)]
            {
                use std::os::unix::fs::FileExt;
                raw_file.read_exact_at(&mut raw, header_bytes + off0).map_err(|e| e.to_string())?;
            }
            let (mut x, mut y, mut p, mut t) = (
                Vec::<u16>::with_capacity(total),
                Vec::<u16>::with_capacity(total),
                Vec::<u8>::with_capacity(total),
                Vec::<i64>::with_capacity(total),
            );
            let ok = {
                let mut f = Fill {
                    x: &mut x.spare_capacity_mut()[..total],
                    y: &mut y.spare_capacity_mut()[..total],
                    p: &mut p.spare_capacity_mut()[..total],
                    t: &mut t.spare_capacity_mut()[..total],
                    k: 0,
                };
                let base_dec = Evt3Decoder::new(geo).with_time_base(tb);
                let mut dec = match cut {
                    Some(c) => base_dec.resume(&c.seam),
                    None => base_dec,
                };
                dec.decode(&raw, &mut f);
                if k == idx.cuts.len() {
                    dec.finish(&mut f);
                }
                f.k == total
            };
            if !ok {
                return Err("segment decode count mismatch".into());
            }
            unsafe {
                x.set_len(total);
                y.set_len(total);
                p.set_len(total);
                t.set_len(total);
            }
            Ok((x, y, p, t))
        };
        match (nt > 1 && !unievent_parallel::in_worker()).then(|| unievent_parallel::pool_for(nt)).flatten() {
            Some(pool) => pool.scope(|sc| {
                let chunk = keys.len().div_ceil(nt).max(1);
                for (kc, dc) in keys.chunks(chunk).zip(decoded.chunks_mut(chunk)) {
                    sc.spawn(move |_| {
                        for (&k, slot) in kc.iter().zip(dc.iter_mut()) {
                            *slot = decode_one(k);
                        }
                    });
                }
            }),
            None => {
                for (&k, slot) in keys.iter().zip(decoded.iter_mut()) {
                    *slot = decode_one(k);
                }
            }
        }
        let mut map = HashMap::with_capacity(keys.len());
        for (k, r) in keys.into_iter().zip(decoded) {
            map.insert(k, r?);
        }
        Ok((ranges, map))
    }

    fn assemble_batch_from_map(
        t0s: &[i64],
        t1s: &[i64],
        ranges: &[(usize, usize)],
        inclusive: bool,
        mono: bool,
        map: &HashMap<usize, Cols4>,
    ) -> (Vec<i64>, Vec<u16>, Vec<u16>, Vec<u8>, Vec<i64>) {
        let k = t0s.len();
        let mut slices: Vec<Vec<(usize, usize, usize)>> = vec![Vec::new(); k];
        let mut counts = vec![0usize; k];
        for i in 0..k {
            let (t0, t1) = (t0s[i], t1s[i]);
            let (s, e) = ranges[i];
            if t1 <= t0 || (inclusive && s > e) || (!inclusive && e <= s) {
                continue;
            }
            let end_excl = if inclusive { e + 1 } else { e };
            let mut cnt = 0usize;
            for blk in s..end_excl {
                let Some(col) = map.get(&blk) else { continue };
                let ts = &col.3;
                if mono {
                    let lo = ts.partition_point(|&v| v < t0);
                    let hi = ts.partition_point(|&v| v < t1);
                    if hi > lo {
                        slices[i].push((blk, lo, hi));
                        cnt += hi - lo;
                    }
                } else {
                    for idx in 0..ts.len() {
                        if ts[idx] >= t0 && ts[idx] < t1 {
                            cnt += 1;
                        }
                    }
                }
            }
            counts[i] = cnt;
        }
        let mut offsets = Vec::with_capacity(k + 1);
        offsets.push(0i64);
        let mut total = 0usize;
        for &c in &counts {
            total += c;
            offsets.push(total as i64);
        }
        let (mut ox, mut oy, mut op, mut ot) = (vec![0u16; total], vec![0u16; total], vec![0u8; total], vec![0i64; total]);
        if total == 0 {
            return (offsets, ox, oy, op, ot);
        }
        if mono {
            let nt = if total >= (1 << 16) { threads().min(k).max(1) } else { 1 };
            let mut sx = ox.as_mut_slice();
            let mut sy = oy.as_mut_slice();
            let mut sp = op.as_mut_slice();
            let mut st = ot.as_mut_slice();
            let mut jobs = Vec::with_capacity(k);
            for i in 0..k {
                let c = counts[i];
                let (xa, xb) = std::mem::take(&mut sx).split_at_mut(c);
                sx = xb;
                let (ya, yb) = std::mem::take(&mut sy).split_at_mut(c);
                sy = yb;
                let (pa, pb) = std::mem::take(&mut sp).split_at_mut(c);
                sp = pb;
                let (ta, tb) = std::mem::take(&mut st).split_at_mut(c);
                st = tb;
                jobs.push((&slices[i], xa, ya, pa, ta));
            }
            match (nt > 1 && !unievent_parallel::in_worker()).then(|| unievent_parallel::pool_for(nt)).flatten() {
                Some(pool) => pool.scope(|sc| {
                    let chunk = jobs.len().div_ceil(nt).max(1);
                    for jc in jobs.chunks_mut(chunk) {
                        sc.spawn(move |_| {
                            for (sl, xa, ya, pa, ta) in jc.iter_mut() {
                                let mut pos = 0usize;
                                for &(blk, lo, hi) in sl.iter() {
                                    let col = &map[&blk];
                                    let len = hi - lo;
                                    xa[pos..pos + len].copy_from_slice(&col.0[lo..hi]);
                                    ya[pos..pos + len].copy_from_slice(&col.1[lo..hi]);
                                    pa[pos..pos + len].copy_from_slice(&col.2[lo..hi]);
                                    ta[pos..pos + len].copy_from_slice(&col.3[lo..hi]);
                                    pos += len;
                                }
                            }
                        });
                    }
                }),
                None => {
                    for (sl, xa, ya, pa, ta) in jobs.iter_mut() {
                        let mut pos = 0usize;
                        for &(blk, lo, hi) in sl.iter() {
                            let col = &map[&blk];
                            let len = hi - lo;
                            xa[pos..pos + len].copy_from_slice(&col.0[lo..hi]);
                            ya[pos..pos + len].copy_from_slice(&col.1[lo..hi]);
                            pa[pos..pos + len].copy_from_slice(&col.2[lo..hi]);
                            ta[pos..pos + len].copy_from_slice(&col.3[lo..hi]);
                            pos += len;
                        }
                    }
                }
            }
        } else {
            let mut pos = 0usize;
            for i in 0..k {
                let (t0, t1) = (t0s[i], t1s[i]);
                let (s, e) = ranges[i];
                if t1 <= t0 || (inclusive && s > e) || (!inclusive && e <= s) {
                    continue;
                }
                let end_excl = if inclusive { e + 1 } else { e };
                for blk in s..end_excl {
                    let Some(col) = map.get(&blk) else { continue };
                    for j in 0..col.3.len() {
                        let ts = col.3[j];
                        if ts >= t0 && ts < t1 {
                            ox[pos] = col.0[j];
                            oy[pos] = col.1[j];
                            op[pos] = col.2[j];
                            ot[pos] = ts;
                            pos += 1;
                        }
                    }
                }
            }
        }
        (offsets, ox, oy, op, ot)
    }

    fn arrays_batch_inner(&self, t0s: &[i64], t1s: &[i64]) -> Result<(Vec<i64>, Vec<u16>, Vec<u16>, Vec<u8>, Vec<i64>), String> {
        let k = t0s.len();
        if k == 0 {
            return Ok((vec![0], vec![], vec![], vec![], vec![]));
        }
        match &self.s {
            #[cfg(unix)]
            Src::Fast4(r) if r.meta.monotone() => {
                let mut wins: Vec<Result<WinCols, String>> = (0..k).map(|_| Ok(WinCols::empty())).collect();
                let nt = threads().min(k).max(1);
                match (nt > 1 && !unievent_parallel::in_worker()).then(|| unievent_parallel::pool_for(nt)).flatten() {
                    Some(pool) => pool.scope(|sc| {
                        let chunk = k.div_ceil(nt).max(1);
                        for (ti, wchunk) in wins.chunks_mut(chunk).enumerate() {
                            let i0 = ti * chunk;
                            sc.spawn(move |_| {
                                for (li, slot) in wchunk.iter_mut().enumerate() {
                                    *slot = r.read_window(t0s[i0 + li], t1s[i0 + li]);
                                }
                            });
                        }
                    }),
                    None => {
                        for i in 0..k {
                            wins[i] = r.read_window(t0s[i], t1s[i]);
                        }
                    }
                }
                let mut ok_wins = Vec::with_capacity(k);
                let mut offsets = Vec::with_capacity(k + 1);
                offsets.push(0i64);
                let mut total = 0usize;
                for w in wins {
                    let c = w?;
                    total += c.len();
                    offsets.push(total as i64);
                    ok_wins.push(c);
                }
                let (mut ox, mut oy, mut op, mut ot) = (
                    Vec::<u16>::with_capacity(total),
                    Vec::<u16>::with_capacity(total),
                    Vec::<u8>::with_capacity(total),
                    Vec::<i64>::with_capacity(total),
                );
                for c in ok_wins {
                    ox.extend_from_slice(c.x.as_slice());
                    oy.extend_from_slice(c.y.as_slice());
                    op.extend_from_slice(c.p.as_slice());
                    ot.extend_from_slice(c.t.as_slice());
                }
                Ok((offsets, ox, oy, op, ot))
            }
            Src::Raw(r) if r.idx.monotone => {
                let (ranges, map) = Self::raw_batch_decode_segs(&r.raw_file, r.header_bytes, r.g, r.tb, &r.idx, t0s, t1s)?;
                Ok(Self::assemble_batch_from_map(t0s, t1s, &ranges, true, true, &map))
            }
            Src::Lazy(l) if l.base.monotone => {
                let full = l.load_all()?;
                let (ranges, map) = Self::raw_batch_decode_segs(&l.raw_file, l.header_bytes, l.g, l.tb, &full, t0s, t1s)?;
                Ok(Self::assemble_batch_from_map(t0s, t1s, &ranges, true, true, &map))
            }
            Src::Aed(a) => {
                let (ranges, map) = a.batch_decode_fences(t0s, t1s)?;
                Ok(Self::assemble_batch_from_map(t0s, t1s, &ranges, false, a.mono, &map))
            }
            Src::H5(_) => {
                let (ix, ranges, map) = self.h5_batch_read_blocks(t0s, t1s)?;
                Ok(Self::assemble_batch_from_map(t0s, t1s, &ranges, false, ix.mono, &map))
            }
            _ => {
                let mut offsets = Vec::with_capacity(k + 1);
                offsets.push(0i64);
                let (mut ox, mut oy, mut op, mut ot) = (vec![], vec![], vec![], vec![]);
                for (&t0, &t1) in t0s.iter().zip(t1s.iter()) {
                    let ((x, y, p, t), lo, hi) = self.span(t0, t1).ok_or("missing span")??;
                    ox.extend_from_slice(&x[lo..hi]);
                    oy.extend_from_slice(&y[lo..hi]);
                    op.extend_from_slice(&p[lo..hi]);
                    ot.extend_from_slice(&t[lo..hi]);
                    offsets.push(ot.len() as i64);
                }
                Ok((offsets, ox, oy, op, ot))
            }
        }
    }

    fn cpu_tensors_batch_u8(&self, t0s: &[i64], t1s: &[i64], bins: usize, cutoff: u8, ds: usize) -> Result<Vec<u8>, String> {
        let k = t0s.len();
        let (w, h) = self.g;
        let ho = (h as usize / ds).max(1);
        let wo = (w as usize / ds).max(1);
        let plane = ho * wo;
        let stride = 2 * bins * plane;
        let mut out = vec![0u8; k * stride];
        if k == 0 {
            return Ok(out);
        }
        match &self.s {
            #[cfg(unix)]
            Src::Fast4(r) if r.meta.monotone() => {
                let nt = threads().min(k).max(1);
                let mut errs: Vec<Result<(), String>> = (0..nt).map(|_| Ok(())).collect();
                match (nt > 1 && !unievent_parallel::in_worker()).then(|| unievent_parallel::pool_for(nt)).flatten() {
                    Some(pool) => pool.scope(|sc| {
                        let chunk_w = k.div_ceil(nt).max(1);
                        for (ti, (slice, slot)) in out.chunks_mut(chunk_w * stride).zip(errs.iter_mut()).enumerate() {
                            let i0 = ti * chunk_w;
                            sc.spawn(move |_| {
                                for (li, dst) in slice.chunks_mut(stride).enumerate() {
                                    let idx = i0 + li;
                                    match r.read_window(t0s[idx], t1s[idx]) {
                                        Ok(c) => {
                                            let mut sink = HistSinkU8 {
                                                out: dst,
                                                t0: t0s[idx],
                                                t1: t1s[idx],
                                                span: (t1s[idx] - t0s[idx]).max(1),
                                                w,
                                                h,
                                                wo,
                                                ho,
                                                ds,
                                                bins,
                                                cutoff,
                                                plane,
                                            };
                                            sink.cd_columns(c.x.as_slice(), c.y.as_slice(), c.p.as_slice(), c.t.as_slice());
                                        }
                                        Err(e) => {
                                            *slot = Err(e);
                                            return;
                                        }
                                    }
                                }
                            });
                        }
                    }),
                    None => {
                        for (i, dst) in out.chunks_mut(stride).enumerate() {
                            let c = r.read_window(t0s[i], t1s[i])?;
                            let mut sink = HistSinkU8 {
                                out: dst,
                                t0: t0s[i],
                                t1: t1s[i],
                                span: (t1s[i] - t0s[i]).max(1),
                                w,
                                h,
                                wo,
                                ho,
                                ds,
                                bins,
                                cutoff,
                                plane,
                            };
                            sink.cd_columns(c.x.as_slice(), c.y.as_slice(), c.p.as_slice(), c.t.as_slice());
                        }
                    }
                }
                for e in errs {
                    e?;
                }
                Ok(out)
            }
            Src::Raw(r) if r.idx.monotone => {
                Self::raw_cpu_batch_u8(&r.raw_file, r.header_bytes, self.g, r.tb, &r.idx, t0s, t1s, bins, cutoff, ds, &mut out)?;
                Ok(out)
            }
            Src::Lazy(l) if l.base.monotone => {
                let full = l.load_all()?;
                Self::raw_cpu_batch_u8(&l.raw_file, l.header_bytes, self.g, l.tb, &full, t0s, t1s, bins, cutoff, ds, &mut out)?;
                Ok(out)
            }
            Src::Aed(a) => {
                let (ranges, map) = a.batch_decode_fences(t0s, t1s)?;
                Self::fill_u8_from_map(t0s, t1s, &ranges, false, a.mono, &map, self.g, bins, cutoff, ds, &mut out);
                Ok(out)
            }
            Src::H5(_) => {
                let (ix, ranges, map) = self.h5_batch_read_blocks(t0s, t1s)?;
                Self::fill_u8_from_map(t0s, t1s, &ranges, false, ix.mono, &map, self.g, bins, cutoff, ds, &mut out);
                Ok(out)
            }
            _ => {
                for i in 0..k {
                    let ((x, y, p, t), lo, hi) = self.span(t0s[i], t1s[i]).ok_or("missing span")??;
                    let mut sink = HistSinkU8 {
                        out: &mut out[i * stride..(i + 1) * stride],
                        t0: t0s[i],
                        t1: t1s[i],
                        span: (t1s[i] - t0s[i]).max(1),
                        w,
                        h,
                        wo,
                        ho,
                        ds,
                        bins,
                        cutoff,
                        plane,
                    };
                    sink.cd_columns(&x[lo..hi], &y[lo..hi], &p[lo..hi], &t[lo..hi]);
                }
                Ok(out)
            }
        }
    }

    fn cpu_tensors_batch_f32(&self, t0s: &[i64], t1s: &[i64], bins: usize, ds: usize, voxel: bool) -> Result<Vec<f32>, String> {
        let k = t0s.len();
        let (w, h) = self.g;
        let ho = (h as usize / ds).max(1);
        let wo = (w as usize / ds).max(1);
        let plane = ho * wo;
        let ch = if voxel { bins } else { 2 * bins };
        let stride = ch * plane;
        let mut out = vec![0.0f32; k * stride];
        if k == 0 {
            return Ok(out);
        }
        match &self.s {
            #[cfg(unix)]
            Src::Fast4(r) if r.meta.monotone() => {
                let nt = threads().min(k).max(1);
                let mut errs: Vec<Result<(), String>> = (0..nt).map(|_| Ok(())).collect();
                match (nt > 1 && !unievent_parallel::in_worker()).then(|| unievent_parallel::pool_for(nt)).flatten() {
                    Some(pool) => pool.scope(|sc| {
                        let chunk_w = k.div_ceil(nt).max(1);
                        for (ti, (slice, slot)) in out.chunks_mut(chunk_w * stride).zip(errs.iter_mut()).enumerate() {
                            let i0 = ti * chunk_w;
                            sc.spawn(move |_| {
                                for (li, dst) in slice.chunks_mut(stride).enumerate() {
                                    let idx = i0 + li;
                                    match r.read_window(t0s[idx], t1s[idx]) {
                                        Ok(c) => {
                                            let mut sink = TensorSinkF32 {
                                                out: dst,
                                                t0: t0s[idx],
                                                t1: t1s[idx],
                                                span: (t1s[idx] - t0s[idx]).max(1),
                                                w,
                                                h,
                                                wo,
                                                ho,
                                                ds,
                                                bins,
                                                plane,
                                                voxel,
                                            };
                                            sink.cd_columns(c.x.as_slice(), c.y.as_slice(), c.p.as_slice(), c.t.as_slice());
                                        }
                                        Err(e) => {
                                            *slot = Err(e);
                                            return;
                                        }
                                    }
                                }
                            });
                        }
                    }),
                    None => {
                        for (i, dst) in out.chunks_mut(stride).enumerate() {
                            let c = r.read_window(t0s[i], t1s[i])?;
                            let mut sink = TensorSinkF32 {
                                out: dst,
                                t0: t0s[i],
                                t1: t1s[i],
                                span: (t1s[i] - t0s[i]).max(1),
                                w,
                                h,
                                wo,
                                ho,
                                ds,
                                bins,
                                plane,
                                voxel,
                            };
                            sink.cd_columns(c.x.as_slice(), c.y.as_slice(), c.p.as_slice(), c.t.as_slice());
                        }
                    }
                }
                for e in errs {
                    e?;
                }
                Ok(out)
            }
            Src::Raw(r) if r.idx.monotone => {
                Self::raw_cpu_batch_f32(&r.raw_file, r.header_bytes, self.g, r.tb, &r.idx, t0s, t1s, bins, ds, voxel, &mut out)?;
                Ok(out)
            }
            Src::Lazy(l) if l.base.monotone => {
                let full = l.load_all()?;
                Self::raw_cpu_batch_f32(&l.raw_file, l.header_bytes, self.g, l.tb, &full, t0s, t1s, bins, ds, voxel, &mut out)?;
                Ok(out)
            }
            Src::Aed(a) => {
                let (ranges, map) = a.batch_decode_fences(t0s, t1s)?;
                Self::fill_f32_from_map(t0s, t1s, &ranges, false, a.mono, &map, self.g, bins, ds, voxel, &mut out);
                Ok(out)
            }
            Src::H5(_) => {
                let (ix, ranges, map) = self.h5_batch_read_blocks(t0s, t1s)?;
                Self::fill_f32_from_map(t0s, t1s, &ranges, false, ix.mono, &map, self.g, bins, ds, voxel, &mut out);
                Ok(out)
            }
            _ => {
                for i in 0..k {
                    let ((x, y, p, t), lo, hi) = self.span(t0s[i], t1s[i]).ok_or("missing span")??;
                    let mut sink = TensorSinkF32 {
                        out: &mut out[i * stride..(i + 1) * stride],
                        t0: t0s[i],
                        t1: t1s[i],
                        span: (t1s[i] - t0s[i]).max(1),
                        w,
                        h,
                        wo,
                        ho,
                        ds,
                        bins,
                        plane,
                        voxel,
                    };
                    sink.cd_columns(&x[lo..hi], &y[lo..hi], &p[lo..hi], &t[lo..hi]);
                }
                Ok(out)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn raw_cpu_batch_u8(
        raw_file: &std::fs::File,
        header_bytes: u64,
        g: (u16, u16),
        tb: TimeBase,
        idx: &Evt3Index,
        t0s: &[i64],
        t1s: &[i64],
        bins: usize,
        cutoff: u8,
        ds: usize,
        out: &mut [u8],
    ) -> Result<(), String> {
        let k = t0s.len();
        let (w, h) = g;
        let ho = (h as usize / ds).max(1);
        let wo = (w as usize / ds).max(1);
        let plane = ho * wo;
        let stride = 2 * bins * plane;
        let geo = Geometry::new(w, h);
        let nt = threads().min(k).max(1);
        let run_one = |i: usize, dst: &mut [u8], scratch: &mut Vec<u8>| -> Result<(), String> {
            let (t0, t1) = (t0s[i], t1s[i]);
            if t1 <= t0 || !idx.span.is_some_and(|(lo, hi)| t0 <= hi && t1 > lo) {
                return Ok(());
            }
            let s = idx.cuts.partition_point(|c| c.t_before < t0);
            let e = idx.cuts.partition_point(|c| c.t_before < t1);
            let off0 = if s == 0 { 0 } else { idx.cuts[s - 1].offset };
            let off1 = if e < idx.cuts.len() { idx.cuts[e].offset } else { idx.payload_bytes };
            let len = (off1 - off0) as usize;
            scratch.resize(len, 0);
            #[cfg(unix)]
            {
                use std::os::unix::fs::FileExt;
                raw_file.read_exact_at(&mut scratch[..len], header_bytes + off0).map_err(|err| err.to_string())?;
            }
            let base_dec = Evt3Decoder::new(geo).with_time_base(tb);
            let mut dec = match s.checked_sub(1).map(|j| &idx.cuts[j]) {
                Some(c) => base_dec.resume(&c.seam),
                None => base_dec,
            };
            let mut sink = HistSinkU8 { out: dst, t0, t1, span: (t1 - t0).max(1), w, h, wo, ho, ds, bins, cutoff, plane };
            dec.decode(&scratch[..len], &mut sink);
            if e == idx.cuts.len() {
                dec.finish(&mut sink);
            }
            Ok(())
        };
        let mut errs: Vec<Result<(), String>> = (0..nt).map(|_| Ok(())).collect();
        match (nt > 1 && !unievent_parallel::in_worker()).then(|| unievent_parallel::pool_for(nt)).flatten() {
            Some(pool) => pool.scope(|sc| {
                let chunk_w = k.div_ceil(nt).max(1);
                let chunk_b = chunk_w * stride;
                for (ti, (slice, slot)) in out.chunks_mut(chunk_b).zip(errs.iter_mut()).enumerate() {
                    let i0 = ti * chunk_w;
                    sc.spawn(move |_| {
                        let mut scratch = Vec::new();
                        for (li, dst) in slice.chunks_mut(stride).enumerate() {
                            if let Err(err) = run_one(i0 + li, dst, &mut scratch) {
                                *slot = Err(err);
                                return;
                            }
                        }
                    });
                }
            }),
            None => {
                let mut scratch = Vec::new();
                for (i, dst) in out.chunks_mut(stride).enumerate() {
                    run_one(i, dst, &mut scratch)?;
                }
            }
        }
        for e in errs {
            e?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn raw_cpu_batch_f32(
        raw_file: &std::fs::File,
        header_bytes: u64,
        g: (u16, u16),
        tb: TimeBase,
        idx: &Evt3Index,
        t0s: &[i64],
        t1s: &[i64],
        bins: usize,
        ds: usize,
        voxel: bool,
        out: &mut [f32],
    ) -> Result<(), String> {
        let k = t0s.len();
        let (w, h) = g;
        let ho = (h as usize / ds).max(1);
        let wo = (w as usize / ds).max(1);
        let plane = ho * wo;
        let ch = if voxel { bins } else { 2 * bins };
        let stride = ch * plane;
        let geo = Geometry::new(w, h);
        let nt = threads().min(k).max(1);
        let run_one = |i: usize, dst: &mut [f32], scratch: &mut Vec<u8>| -> Result<(), String> {
            let (t0, t1) = (t0s[i], t1s[i]);
            if t1 <= t0 || !idx.span.is_some_and(|(lo, hi)| t0 <= hi && t1 > lo) {
                return Ok(());
            }
            let s = idx.cuts.partition_point(|c| c.t_before < t0);
            let e = idx.cuts.partition_point(|c| c.t_before < t1);
            let off0 = if s == 0 { 0 } else { idx.cuts[s - 1].offset };
            let off1 = if e < idx.cuts.len() { idx.cuts[e].offset } else { idx.payload_bytes };
            let len = (off1 - off0) as usize;
            scratch.resize(len, 0);
            #[cfg(unix)]
            {
                use std::os::unix::fs::FileExt;
                raw_file.read_exact_at(&mut scratch[..len], header_bytes + off0).map_err(|err| err.to_string())?;
            }
            let base_dec = Evt3Decoder::new(geo).with_time_base(tb);
            let mut dec = match s.checked_sub(1).map(|j| &idx.cuts[j]) {
                Some(c) => base_dec.resume(&c.seam),
                None => base_dec,
            };
            let mut sink = TensorSinkF32 { out: dst, t0, t1, span: (t1 - t0).max(1), w, h, wo, ho, ds, bins, plane, voxel };
            dec.decode(&scratch[..len], &mut sink);
            if e == idx.cuts.len() {
                dec.finish(&mut sink);
            }
            Ok(())
        };
        let mut errs: Vec<Result<(), String>> = (0..nt).map(|_| Ok(())).collect();
        match (nt > 1 && !unievent_parallel::in_worker()).then(|| unievent_parallel::pool_for(nt)).flatten() {
            Some(pool) => pool.scope(|sc| {
                let chunk_w = k.div_ceil(nt).max(1);
                let chunk_b = chunk_w * stride;
                for (ti, (slice, slot)) in out.chunks_mut(chunk_b).zip(errs.iter_mut()).enumerate() {
                    let i0 = ti * chunk_w;
                    sc.spawn(move |_| {
                        let mut scratch = Vec::new();
                        for (li, dst) in slice.chunks_mut(stride).enumerate() {
                            if let Err(err) = run_one(i0 + li, dst, &mut scratch) {
                                *slot = Err(err);
                                return;
                            }
                        }
                    });
                }
            }),
            None => {
                let mut scratch = Vec::new();
                for (i, dst) in out.chunks_mut(stride).enumerate() {
                    run_one(i, dst, &mut scratch)?;
                }
            }
        }
        for e in errs {
            e?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn fill_u8_from_map(
        t0s: &[i64],
        t1s: &[i64],
        ranges: &[(usize, usize)],
        inclusive: bool,
        mono: bool,
        map: &HashMap<usize, Cols4>,
        g: (u16, u16),
        bins: usize,
        cutoff: u8,
        ds: usize,
        out: &mut [u8],
    ) {
        let k = t0s.len();
        let (w, h) = g;
        let ho = (h as usize / ds).max(1);
        let wo = (w as usize / ds).max(1);
        let plane = ho * wo;
        let stride = 2 * bins * plane;
        let nt = threads().min(k).max(1);
        let fill_one = |i: usize, dst: &mut [u8]| {
            let (t0, t1) = (t0s[i], t1s[i]);
            let (s, e) = ranges[i];
            if t1 <= t0 || (inclusive && s > e) || (!inclusive && e <= s) {
                return;
            }
            let end_excl = if inclusive { e + 1 } else { e };
            let mut sink = HistSinkU8 { out: dst, t0, t1, span: (t1 - t0).max(1), w, h, wo, ho, ds, bins, cutoff, plane };
            for blk in s..end_excl {
                let Some(col) = map.get(&blk) else { continue };
                if mono {
                    let lo = col.3.partition_point(|&v| v < t0);
                    let hi = col.3.partition_point(|&v| v < t1);
                    sink.cd_columns(&col.0[lo..hi], &col.1[lo..hi], &col.2[lo..hi], &col.3[lo..hi]);
                } else {
                    sink.cd_columns(&col.0, &col.1, &col.2, &col.3);
                }
            }
        };
        match (nt > 1 && !unievent_parallel::in_worker()).then(|| unievent_parallel::pool_for(nt)).flatten() {
            Some(pool) => pool.scope(|sc| {
                let chunk_w = k.div_ceil(nt).max(1);
                for (ti, slice) in out.chunks_mut(chunk_w * stride).enumerate() {
                    let i0 = ti * chunk_w;
                    sc.spawn(move |_| {
                        for (li, dst) in slice.chunks_mut(stride).enumerate() {
                            fill_one(i0 + li, dst);
                        }
                    });
                }
            }),
            None => {
                for (i, dst) in out.chunks_mut(stride).enumerate() {
                    fill_one(i, dst);
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn fill_f32_from_map(
        t0s: &[i64],
        t1s: &[i64],
        ranges: &[(usize, usize)],
        inclusive: bool,
        mono: bool,
        map: &HashMap<usize, Cols4>,
        g: (u16, u16),
        bins: usize,
        ds: usize,
        voxel: bool,
        out: &mut [f32],
    ) {
        let k = t0s.len();
        let (w, h) = g;
        let ho = (h as usize / ds).max(1);
        let wo = (w as usize / ds).max(1);
        let plane = ho * wo;
        let ch = if voxel { bins } else { 2 * bins };
        let stride = ch * plane;
        let nt = threads().min(k).max(1);
        let fill_one = |i: usize, dst: &mut [f32]| {
            let (t0, t1) = (t0s[i], t1s[i]);
            let (s, e) = ranges[i];
            if t1 <= t0 || (inclusive && s > e) || (!inclusive && e <= s) {
                return;
            }
            let end_excl = if inclusive { e + 1 } else { e };
            let mut sink = TensorSinkF32 { out: dst, t0, t1, span: (t1 - t0).max(1), w, h, wo, ho, ds, bins, plane, voxel };
            for blk in s..end_excl {
                let Some(col) = map.get(&blk) else { continue };
                if mono {
                    let lo = col.3.partition_point(|&v| v < t0);
                    let hi = col.3.partition_point(|&v| v < t1);
                    sink.cd_columns(&col.0[lo..hi], &col.1[lo..hi], &col.2[lo..hi], &col.3[lo..hi]);
                } else {
                    sink.cd_columns(&col.0, &col.1, &col.2, &col.3);
                }
            }
        };
        match (nt > 1 && !unievent_parallel::in_worker()).then(|| unievent_parallel::pool_for(nt)).flatten() {
            Some(pool) => pool.scope(|sc| {
                let chunk_w = k.div_ceil(nt).max(1);
                for (ti, slice) in out.chunks_mut(chunk_w * stride).enumerate() {
                    let i0 = ti * chunk_w;
                    sc.spawn(move |_| {
                        for (li, dst) in slice.chunks_mut(stride).enumerate() {
                            fill_one(i0 + li, dst);
                        }
                    });
                }
            }),
            None => {
                for (i, dst) in out.chunks_mut(stride).enumerate() {
                    fill_one(i, dst);
                }
            }
        }
    }
}

fn parse_tb(s: &str) -> Result<TimeBase, PyErr> {
    match s {
        "absolute" => Ok(TimeBase::Absolute),
        "first_time_high" => Ok(TimeBase::FirstTimeHigh),
        _ => Err(PyValueError::new_err(format!("unknown time_base '{s}'"))),
    }
}

#[pymethods]
impl PyEventWindows {
    #[new]
    #[pyo3(signature = (recording, *, cache=true, verify=false))]
    fn new(py: Python<'_>, recording: &Bound<'_, crate::reader::Recording>, cache: bool, verify: bool) -> PyResult<Self> {
        let open = recording.get().open.clone();
        if open.ns {
            return Err(PyValueError::new_err("EventWindows takes microsecond recordings"));
        }
        let g = open.geometry;
        if open.kind == crate::reader::Kind::Raw {
            if !open.assume.is_empty() {
                return Err(PyValueError::new_err("EventWindows reads RAW files whose header states their format"));
            }
            #[cfg(unix)]
            if let Some(r) = py.detach(|| {
                let rawp = Path::new(&open.path);
                UeIdx4Reader::open_auto(rawp, open.tb).ok()
            }) {
                let n = r.meta.total_events as usize;
                let g4 = (r.meta.width as u16, r.meta.height as u16);
                let unit = r.meta.step_bytes as usize;
                let rows = if r.meta.has_span() {
                    vec![[r.meta.t_first, r.meta.t_first, r.meta.t_last, r.meta.monotone() as i64]]
                } else {
                    vec![]
                };
                return Ok(Self { s: Src::Fast4(r), ix: Mutex::new(Ix::new(rows)), unit, n, g: g4, cached: true, file: None });
            }
            if let Some(l) = py.detach(|| {
                let sidecar = index_path(Path::new(&open.path));
                if let Some(l) = lazy_open(&open, &sidecar) {
                    return Some(l);
                }
                if cache {
                    raw_cache_file(&open).and_then(|f| lazy_open(&open, &f))
                } else {
                    None
                }
            }) {
                let n = l.base.events as usize;
                let rows = l.base.span.map(|(lo, hi)| vec![[lo, lo, hi, l.base.monotone as i64]]).unwrap_or_default();
                return Ok(Self { s: Src::Lazy(l), ix: Mutex::new(Ix::new(rows)), unit: raw_step() as usize, n, g, cached: true, file: None });
            }
            let (idx, cached, raw_file, header_bytes) = py
                .detach(|| -> Result<_, String> {
                    let (idx, cached) = raw_index(&open, cache)?;
                    let mut rf = std::fs::File::open(&open.path).map_err(|e| e.to_string())?;
                    let hb = unievent_raw::RawHeader::read(&mut std::io::BufReader::new(&mut rf)).map_err(|e| e.to_string())?.header_bytes;
                    Ok((idx, cached, Arc::new(rf), hb))
                })
                .map_err(crate::read_error)?;
            let rows = raw_rows(&idx);
            let n = idx.events as usize;
            let s = Src::Raw(RawIx { path: open.path.clone(), tb: open.tb, idx, raw_file, header_bytes, g });
            return Ok(Self { s, ix: Mutex::new(Ix::new(rows)), unit: raw_step() as usize, n, g, cached, file: None });
        }
        if open.kind == crate::reader::Kind::Aedat4 {
            let (a, cached) = py.detach(|| AedIx::open(&open, cache)).map_err(crate::read_error)?;
            let rows = a.rows();
            let n = a.fences.iter().map(|r| r.count as usize).sum();
            return Ok(Self { s: Src::Aed(a), ix: Mutex::new(Ix::new(rows)), unit: 0, n, g, cached, file: None });
        }
        let (s, rows, cached, file) = py
            .detach(|| -> Result<_, String> {
                let mut s = crate::hist::event_list(&open, "EventWindows")?;
                let (n, unit) = (s.records(), s.unit());
                let file = if cache { cache_file(&open) } else { None };
                if let Some(rows) = file.as_ref().and_then(|(f, st)| load(f, *st, n, unit)) {
                    if !verify || rows.iter().all(|r| r[3] != 2) {
                        return Ok((s, rows, true, file));
                    }
                }
                let rows = match if verify { None } else { s.prefix_index()? } {
                    Some(rows) => rows,
                    None => s.time_index()?,
                };
                if let Some((f, st)) = &file {
                    save(f, *st, n, unit, &rows);
                }
                Ok((s, rows, false, file))
            })
            .map_err(crate::read_error)?;
        let (n, unit) = (s.records(), s.unit());
        Ok(Self { s: Src::H5(Mutex::new(s)), ix: Mutex::new(Ix::new(rows)), unit, n, g, cached, file })
    }

    #[staticmethod]
    #[pyo3(signature = (path, *, index_path=None, time_base="absolute"))]
    fn open_fast(py: Python<'_>, path: &str, index_path: Option<&str>, time_base: &str) -> PyResult<Self> {
        let tb = parse_tb(time_base)?;
        #[cfg(unix)]
        {
            let rawp = PathBuf::from(path);
            let r = py
                .detach(|| match index_path {
                    Some(p) => UeIdx4Reader::open(&rawp, Path::new(p), tb),
                    None => UeIdx4Reader::open_auto(&rawp, tb),
                })
                .map_err(crate::read_error)?;
            let n = r.meta.total_events as usize;
            let g = (r.meta.width as u16, r.meta.height as u16);
            let unit = r.meta.step_bytes as usize;
            let rows = if r.meta.has_span() {
                vec![[r.meta.t_first, r.meta.t_first, r.meta.t_last, r.meta.monotone() as i64]]
            } else {
                vec![]
            };
            Ok(Self { s: Src::Fast4(r), ix: Mutex::new(Ix::new(rows)), unit, n, g, cached: true, file: None })
        }
        #[cfg(not(unix))]
        {
            let _ = (py, path, index_path, tb);
            Err(PyValueError::new_err("open_fast requires Unix"))
        }
    }

    #[staticmethod]
    #[pyo3(signature = (path, out_path=None, *, time_base="absolute", step=None, workers=0))]
    fn build_ueidx4(py: Python<'_>, path: &str, out_path: Option<&str>, time_base: &str, step: Option<u32>, workers: usize) -> PyResult<(String, u64, u64)> {
        let tb = parse_tb(time_base)?;
        #[cfg(unix)]
        {
            let rawp = PathBuf::from(path);
            let outp = out_path.map(PathBuf::from).unwrap_or_else(|| ueidx4_path(&rawp));
            let st = step.unwrap_or(UEIDX4_DEFAULT_STEP);
            let (sz, nrows) = py
                .detach(|| -> Result<(u64, u64), String> {
                    let meta = build_ueidx4(&rawp, &outp, tb, st, workers).map_err(|e| e.to_string())?;
                    let sz = std::fs::metadata(&outp).map(|m| m.len()).unwrap_or(0);
                    Ok((sz, meta.n_rows))
                })
                .map_err(crate::read_error)?;
            Ok((outp.to_string_lossy().into_owned(), sz, nrows))
        }
        #[cfg(not(unix))]
        {
            let _ = (py, path, out_path, tb, step, workers);
            Err(PyValueError::new_err("build_ueidx4 requires Unix"))
        }
    }

    #[staticmethod]
    #[pyo3(signature = (path, out_path=None, *, time_base="absolute", step=None, workers=0))]
    fn build_ueidx5(py: Python<'_>, path: &str, out_path: Option<&str>, time_base: &str, step: Option<u32>, workers: usize) -> PyResult<(String, u64, u64)> {
        let tb = parse_tb(time_base)?;
        #[cfg(unix)]
        {
            let rawp = PathBuf::from(path);
            let outp = out_path.map(PathBuf::from).unwrap_or_else(|| ueidx5_path(&rawp));
            let st = step.unwrap_or(UEIDX5_DEFAULT_STEP);
            let (sz, nrows) = py
                .detach(|| -> Result<(u64, u64), String> {
                    let meta = build_ueidx5(&rawp, &outp, tb, st, workers).map_err(|e| e.to_string())?;
                    let sz = std::fs::metadata(&outp).map(|m| m.len()).unwrap_or(0);
                    Ok((sz, meta.n_rows))
                })
                .map_err(crate::read_error)?;
            Ok((outp.to_string_lossy().into_owned(), sz, nrows))
        }
        #[cfg(not(unix))]
        {
            let _ = (py, path, out_path, tb, step, workers);
            Err(PyValueError::new_err("build_ueidx5 requires Unix"))
        }
    }

    #[staticmethod]
    #[pyo3(signature = (url, *, index_url=None, top_url=None, time_base="absolute"))]
    fn open_http(py: Python<'_>, url: &str, index_url: Option<&str>, top_url: Option<&str>, time_base: &str) -> PyResult<Self> {
        let tb = parse_tb(time_base)?;
        let rh = py.detach(|| RawHttp::open(url, index_url, top_url, tb)).map_err(crate::read_error)?;
        let n = rh.base.events as usize;
        let g = rh.g;
        let rows = rh.base.span.map(|(lo, hi)| vec![[lo, lo, hi, rh.base.monotone as i64]]).unwrap_or_default();
        Ok(Self { s: Src::Http(rh), ix: Mutex::new(Ix::new(rows)), unit: raw_step() as usize, n, g, cached: true, file: None })
    }

    #[staticmethod]
    #[pyo3(signature = (path, out_ueidx=None, *, time_base="absolute", step=None))]
    fn build_sidecar(py: Python<'_>, path: &str, out_ueidx: Option<&str>, time_base: &str, step: Option<u64>) -> PyResult<(String, String, u64, u64)> {
        let tb = parse_tb(time_base)?;
        let st = step.unwrap_or_else(raw_step);
        let rawp = PathBuf::from(path);
        let ueidx = out_ueidx.map(PathBuf::from).unwrap_or_else(|| index_path(&rawp));
        let top = top_file(&ueidx);
        let (usz, tsz) = py
            .detach(|| -> Result<(u64, u64), String> {
                #[cfg(unix)]
                {
                    let idx = Evt3Index::build_with_step(&rawp, tb, 0, st).map_err(|e| e.to_string())?;
                    if let Some(dir) = ueidx.parent() {
                        let _ = std::fs::create_dir_all(dir);
                    }
                    idx.save_to(&ueidx).map_err(|e| e.to_string())?;
                    save_top_v2(&rawp, &ueidx, &idx);
                    let u = std::fs::metadata(&ueidx).map(|m| m.len()).unwrap_or(0);
                    let t = std::fs::metadata(&top).map(|m| m.len()).unwrap_or(0);
                    Ok((u, t))
                }
                #[cfg(not(unix))]
                {
                    Err("build_sidecar requires Unix".into())
                }
            })
            .map_err(crate::read_error)?;
        Ok((ueidx.to_string_lossy().into_owned(), top.to_string_lossy().into_owned(), usz, tsz))
    }

    fn get(&self, py: Python<'_>, t0: i64, t1: i64) -> PyResult<Events> {
        py.detach(|| self.read(t0, t1)).map_err(indexed_window_error)
    }

    fn arrays<'py>(&self, py: Python<'py>, t0: i64, t1: i64) -> PyResult<Bound<'py, pyo3::types::PyTuple>> {
        #[cfg(unix)]
        if let Src::Fast4(r) = &self.s {
            let cols = py.detach(|| r.read_window(t0, t1)).map_err(indexed_window_error)?;
            return win_cols_to_py(py, cols);
        }
        if matches!(self.s, Src::H5(_)) {
            let e = Bound::new(py, py.detach(|| self.read(t0, t1)).map_err(crate::read_error)?)?;
            return pyo3::types::PyTuple::new(py, [e.getattr("x")?, e.getattr("y")?, e.getattr("p")?, e.getattr("t")?]);
        }
        let ((x, y, p, t), lo, hi) = py.detach(|| self.span(t0, t1).expect("RAW or AEDAT4 source")).map_err(crate::read_error)?;
        let sl = pyo3::types::PySlice::new(py, lo as isize, hi as isize, 1);
        let x = PyArray1::from_vec(py, x).into_any().get_item(&sl)?;
        let y = PyArray1::from_vec(py, y).into_any().get_item(&sl)?;
        let p = PyArray1::from_vec(py, p).into_any().get_item(&sl)?;
        let t = PyArray1::from_vec(py, t).into_any().get_item(&sl)?;
        pyo3::types::PyTuple::new(py, [x, y, p, t])
    }

    fn arrays_batch<'py>(&self, py: Python<'py>, t0s: Vec<i64>, t1s: Vec<i64>) -> PyResult<Bound<'py, pyo3::types::PyTuple>> {
        if t0s.len() != t1s.len() {
            return Err(PyValueError::new_err("t0s and t1s must have equal length"));
        }
        #[cfg(unix)]
        if let Src::Fast4(r) = &self.s {
            if r.meta.monotone() {
                let (offsets, cols) = py.detach(|| r.read_batch(&t0s, &t1s)).map_err(indexed_window_error)?;
                return win_batch_to_py(py, offsets, cols);
            }
        }
        let (offsets, x, y, p, t) = py.detach(|| self.arrays_batch_inner(&t0s, &t1s)).map_err(crate::read_error)?;
        pyo3::types::PyTuple::new(
            py,
            [
                PyArray1::from_vec(py, offsets).into_any(),
                PyArray1::from_vec(py, x).into_any(),
                PyArray1::from_vec(py, y).into_any(),
                PyArray1::from_vec(py, p).into_any(),
                PyArray1::from_vec(py, t).into_any(),
            ],
        )
    }

    fn arrays_batch_views<'py>(&self, py: Python<'py>, t0s: Vec<i64>, t1s: Vec<i64>) -> PyResult<Bound<'py, pyo3::types::PyTuple>> {
        if t0s.len() != t1s.len() {
            return Err(PyValueError::new_err("t0s and t1s must have equal length"));
        }
        #[cfg(unix)]
        if let Src::Fast4(r) = &self.s {
            if r.meta.monotone() {
                let (starts, ends, cols) = py.detach(|| r.read_batch_views(&t0s, &t1s)).map_err(indexed_window_error)?;
                return win_batch_views_to_py(py, starts, ends, cols);
            }
        }
        let (offsets, x, y, p, t) = py.detach(|| self.arrays_batch_inner(&t0s, &t1s)).map_err(crate::read_error)?;
        let k = t0s.len();
        let starts = offsets[..k].to_vec();
        let ends = offsets[1..=k].to_vec();
        pyo3::types::PyTuple::new(
            py,
            [
                PyArray1::from_vec(py, starts).into_any(),
                PyArray1::from_vec(py, ends).into_any(),
                PyArray1::from_vec(py, x).into_any(),
                PyArray1::from_vec(py, y).into_any(),
                PyArray1::from_vec(py, p).into_any(),
                PyArray1::from_vec(py, t).into_any(),
            ],
        )
    }

    #[pyo3(signature = (t0, t1, *, bins=10, cutoff=10, downsample=1, repr="stacked_histogram", device=0, nvrtc=None))]
    #[allow(clippy::too_many_arguments)]
    fn gpu_tensor(
        &self,
        py: Python<'_>,
        t0: i64,
        t1: i64,
        bins: u32,
        cutoff: u32,
        downsample: u32,
        repr: &str,
        device: i32,
        nvrtc: Option<Vec<String>>,
    ) -> PyResult<DeviceArray> {
        if bins == 0 || downsample == 0 {
            return Err(PyValueError::new_err("bins and downsample must be >= 1"));
        }
        let mode = parse_repr(repr).map_err(PyValueError::new_err)?;
        let paths = default_nvrtc_paths(nvrtc);
        py.detach(|| self.gpu_one_inner(t0, t1, bins, cutoff, downsample, mode, device, &paths))
            .map_err(crate::read_error)
    }

    #[pyo3(signature = (t0s, t1s, *, bins=10, cutoff=10, downsample=1, repr="stacked_histogram", device=None, nvrtc=None))]
    #[allow(clippy::too_many_arguments)]
    fn tensors_batch<'py>(
        &self,
        py: Python<'py>,
        t0s: Vec<i64>,
        t1s: Vec<i64>,
        bins: u32,
        cutoff: u32,
        downsample: u32,
        repr: &str,
        device: Option<i32>,
        nvrtc: Option<Vec<String>>,
    ) -> PyResult<Py<PyAny>> {
        if t0s.len() != t1s.len() {
            return Err(PyValueError::new_err("t0s and t1s must have equal length"));
        }
        if bins == 0 || downsample == 0 {
            return Err(PyValueError::new_err("bins and downsample must be >= 1"));
        }
        let mode = parse_repr(repr).map_err(PyValueError::new_err)?;
        if let Some(dev) = device {
            let paths = default_nvrtc_paths(nvrtc);
            let arr = py
                .detach(|| self.gpu_batch_inner(&t0s, &t1s, bins, cutoff, downsample, mode, dev, &paths))
                .map_err(crate::read_error)?;
            return Ok(Py::new(py, arr)?.into_any());
        }
        let k = t0s.len();
        let ho = (self.g.1 as usize / downsample as usize).max(1);
        let wo = (self.g.0 as usize / downsample as usize).max(1);
        let ch = if mode == 1 { bins as usize } else { 2 * bins as usize };
        if mode == 0 {
            let v = py
                .detach(|| self.cpu_tensors_batch_u8(&t0s, &t1s, bins as usize, cutoff.min(255) as u8, downsample as usize))
                .map_err(crate::read_error)?;
            let a = PyArray1::from_vec(py, v);
            let reshaped = a.reshape([k, ch, ho, wo])?;
            let _: &Bound<'py, PyArray4<u8>> = &reshaped;
            Ok(reshaped.into_any().unbind())
        } else {
            let v = py
                .detach(|| self.cpu_tensors_batch_f32(&t0s, &t1s, bins as usize, downsample as usize, mode == 1))
                .map_err(crate::read_error)?;
            let a = PyArray1::from_vec(py, v);
            let reshaped = a.reshape([k, ch, ho, wo])?;
            let _: &Bound<'py, PyArray4<f32>> = &reshaped;
            Ok(reshaped.into_any().unbind())
        }
    }

    #[getter]
    fn http_stats(&self) -> Option<(u64, u64, u64)> {
        match &self.s {
            Src::Http(rh) => Some(rh.stats()),
            _ => None,
        }
    }

    fn reset_http_stats(&self) {
        if let Src::Http(rh) = &self.s {
            rh.reset_stats();
        }
    }

    #[getter]
    fn geometry(&self) -> (u16, u16) {
        self.g
    }

    #[getter]
    fn t_first(&self) -> Option<i64> {
        self.ix().rows.first().map(|r| r[0])
    }

    #[getter]
    fn t_last(&self) -> Option<i64> {
        self.ix().rows.iter().map(|r| r[2]).max()
    }

    #[getter]
    fn records(&self) -> usize {
        self.n
    }

    #[getter]
    fn index_cached(&self) -> bool {
        self.cached
    }

    #[getter]
    fn index_exact(&self) -> bool {
        self.ix().exact
    }

    #[getter]
    fn index(&self) -> Vec<[i64; 4]> {
        if let Src::Lazy(l) = &self.s {
            return l.full_rows();
        }
        self.ix().rows.clone()
    }
}
