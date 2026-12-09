use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1, PyUntypedArrayMethods};
use pyo3::exceptions::{PyIOError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyTuple};
use std::cell::RefCell;
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom, Write};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use unievent_evt::evt3_tiles::{plan_jobs, pool, scan, scan_task_in, tile_activity_parallel, window_regions, NoMarks, Region, Task, TileGrid, TileState};
use unievent_evt::EvtFormat;
use unievent_raw::RawHeader;

const MAGIC: &[u8; 8] = b"OETILES1";
const CHUNK: usize = 64 << 20;

const BACK: usize = 2 << 10;
const AHEAD: usize = 8 << 10;
const MIN_TASK: usize = 8 << 10;
const THREAD_BYTES: usize = 32 << 10;
const PARALLEL_BYTES: usize = 128 << 10;

thread_local! {
    static BUF: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    static PLAN: RefCell<(Vec<Region>, Vec<Task>, Vec<usize>, Vec<u64>)> = const { RefCell::new((Vec::new(), Vec::new(), Vec::new(), Vec::new())) };
}

fn default_threads() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get()).min(24)
}

fn tile_grid(width: u32, height: u32, grid: usize) -> PyResult<Arc<TileGrid>> {
    static G: Mutex<Vec<Arc<TileGrid>>> = Mutex::new(Vec::new());
    let mut v = G.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(k) = v.iter().position(|g| g.width == width && g.height == height && g.grid == grid) {
        let g = v.remove(k);
        v.push(g.clone());
        return Ok(g);
    }
    let g = Arc::new(TileGrid::new(width, height, grid).ok_or_else(|| PyValueError::new_err(format!("tile grid needs 1 <= grid <= 64, 1 <= width <= 2048 and 1 <= height <= 4096; got grid {grid} for {width}x{height}")))?);
    if v.len() >= 8 {
        v.remove(0);
    }
    v.push(g.clone());
    Ok(g)
}

fn pread(file: &File, at: u64, buf: &mut [u8]) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        std::os::unix::fs::FileExt::read_exact_at(file, buf, at)
    }
    #[cfg(windows)]
    {
        let mut done = 0;
        while done < buf.len() {
            let n = std::os::windows::fs::FileExt::seek_read(file, &mut buf[done..], at + done as u64)?;
            if n == 0 {
                return Err(std::io::ErrorKind::UnexpectedEof.into());
            }
            done += n;
        }
        Ok(())
    }
}

fn result<'py>(py: Python<'py>, grid: usize, acc: Vec<u64>, words: u64) -> PyResult<Bound<'py, PyTuple>> {
    let g2 = grid * grid;
    let neg = acc[..g2].to_vec();
    let pos = acc[g2..2 * g2].to_vec();
    let counts: Vec<u64> = neg.iter().zip(&pos).map(|(a, b)| a + b).collect();
    let total: u64 = counts.iter().sum();
    let shape = [grid, grid];
    PyTuple::new(py, [
        PyArray1::from_vec(py, counts).reshape(shape)?.into_any(),
        PyArray1::from_vec(py, pos).reshape(shape)?.into_any(),
        PyArray1::from_vec(py, neg).reshape(shape)?.into_any(),
        total.into_pyobject(py)?.into_any(),
        words.into_pyobject(py)?.into_any(),
    ])
}

#[pyfunction]
#[pyo3(signature = (buf, width, height, grid=8, mid_stream=false, threads=None))]
pub fn evt3_tile_activity<'py>(py: Python<'py>, buf: &Bound<'py, PyAny>, width: u32, height: u32, grid: usize, mid_stream: bool, threads: Option<usize>) -> PyResult<Bound<'py, PyTuple>> {
    let g = tile_grid(width, height, grid)?;
    let threads = threads.unwrap_or_else(default_threads);
    let mut acc = vec![0u64; 2 * grid * grid];
    let run = |bytes: &[u8], acc: &mut Vec<u64>| {
        if threads > 1 && bytes.len() >= PARALLEL_BYTES {
            py.detach(|| tile_activity_parallel(&g, bytes, mid_stream, acc, threads))
        } else {
            let mut st = if mid_stream { TileState::mid_stream() } else { TileState::default() };
            scan::<false, _>(&g, bytes, &mut st, 0, 0, acc, &mut NoMarks)
        }
    };
    let words = if let Ok(b) = buf.cast::<PyBytes>() {
        run(b.as_bytes(), &mut acc)
    } else {
        let a: PyReadonlyArray1<'py, u8> = buf.extract().map_err(|_| PyValueError::new_err("buf must be bytes or a 1-D uint8 numpy array"))?;
        if !a.is_c_contiguous() {
            return Err(PyValueError::new_err("buf must be a contiguous uint8 array"));
        }
        run(a.as_slice()?, &mut acc)
    };
    result(py, grid, acc, words)
}

struct Index {
    header_bytes: u64,
    payload: u64,
    width: u32,
    height: u32,
    monotone: bool,
    marks: Vec<(u64, TileState)>,
}

type Stamp = (u64, i128, u64, i128);

struct Open {
    stamp: Stamp,
    fp: u64,
    file: Arc<File>,
    index: Arc<Index>,
}

fn cache() -> &'static Mutex<HashMap<String, Arc<Open>>> {
    static C: OnceLock<Mutex<HashMap<String, Arc<Open>>>> = OnceLock::new();
    C.get_or_init(|| Mutex::new(HashMap::new()))
}

fn stamp(meta: &std::fs::Metadata) -> Stamp {
    let mtime = meta.modified().ok().and_then(|m| m.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0, |d| d.as_nanos() as i128);
    #[cfg(unix)]
    let (ino, ctime) = {
        use std::os::unix::fs::MetadataExt;
        (meta.ino(), (meta.ctime() as i128) * 1_000_000_000 + meta.ctime_nsec() as i128)
    };
    #[cfg(not(unix))]
    let (ino, ctime) = (0u64, 0i128);
    (meta.len(), mtime, ino, ctime)
}

fn io(e: std::io::Error, path: &str) -> PyErr {
    PyIOError::new_err(format!("{path}: {e}"))
}

fn header(file: &File, path: &str) -> PyResult<(u64, u32, u32)> {
    let mut f = file;
    f.seek(SeekFrom::Start(0)).map_err(|e| io(e, path))?;
    let mut r = BufReader::new(f);
    let h = RawHeader::read(&mut r).map_err(|e| io(e, path))?;
    let spec = h.format_spec().map_err(|e| PyValueError::new_err(format!("{path}: {e}")))?;
    if spec.format != EvtFormat::Evt3 {
        return Err(PyValueError::new_err(format!("{path}: tile activity reads EVT 3.0 files; this file is {}", spec.format.header_name())));
    }
    let g = spec.geometry.ok_or_else(|| PyValueError::new_err(format!("{path}: the header does not give the sensor geometry")))?;
    Ok((h.header_bytes, g.width as u32, g.height as u32))
}

fn read_range(file: &File, path: &str, at: u64, len: usize, buf: &mut Vec<u8>) -> PyResult<()> {
    buf.resize(len, 0);
    let mut f = file;
    f.seek(SeekFrom::Start(at)).and_then(|_| f.read_exact(buf)).map_err(|e| io(e, path))
}

fn scan_payload<const TIMED: bool>(file: &File, path: &str, ix_head: (u64, u64), g: &TileGrid, t0: i64, t1: i64, acc: &mut [u64], marks: &mut Vec<(u64, TileState)>) -> PyResult<u64> {
    let (head, payload) = (ix_head.0, ix_head.1 & !1);
    let mut st = TileState::default();
    let (mut at, mut words) = (0u64, 0u64);
    let mut buf = Vec::new();
    while at < payload {
        let len = (payload - at).min(CHUNK as u64) as usize;
        read_range(file, path, head + at, len, &mut buf)?;
        let mut cut = len & !1;
        if at + (len as u64) < payload {
            let w = &buf[..cut];
            match (0..w.len() / 2).rev().find(|&i| w[2 * i + 1] >> 4 == 0x8) {
                Some(i) => cut = 2 * (i + 1),
                None => return Err(PyValueError::new_err(format!("{path}: no TIME_HIGH word in a {} MiB span; tile activity needs a clock word at least every {} MiB", CHUNK >> 20, CHUNK >> 20))),
            }
        }
        let base = at;
        words += scan::<TIMED, _>(g, &buf[..cut], &mut st, t0, t1, acc, &mut |off: usize, s: &TileState| marks.push((base + off as u64, *s)));
        at += cut as u64;
    }
    Ok(words)
}

fn fingerprint(file: &File, head: u64, payload: u64) -> std::io::Result<u64> {
    const SAMPLE: usize = 4096;
    let mut h: u64 = 0xcbf29ce484222325;
    let mut mix = |bytes: &[u8]| {
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    };
    mix(&head.to_le_bytes());
    mix(&payload.to_le_bytes());
    let mut buf = [0u8; SAMPLE];
    let offsets: [u64; 3] = if payload <= SAMPLE as u64 {
        [0, 0, 0]
    } else {
        [0, (payload - SAMPLE as u64) / 2, payload - SAMPLE as u64]
    };
    let count = if payload <= SAMPLE as u64 { 1 } else { 3 };
    for &off in &offsets[..count] {
        let take = (payload - off).min(SAMPLE as u64) as usize;
        if take > 0 {
            pread(file, head + off, &mut buf[..take])?;
            mix(&buf[..take]);
        }
    }
    Ok(h)
}

fn load(ix: &str, st: Stamp, head: u64, width: u32, height: u32, fp: u64) -> Option<Index> {
    let mut b = Vec::new();
    File::open(ix).ok()?.read_to_end(&mut b).ok()?;
    let u = |i: usize| b.get(8 * i..8 * i + 8).map(|s| u64::from_le_bytes(s.try_into().unwrap()));
    if b.get(..8)? != MAGIC
        || u(1)? != st.0
        || u(2)? != head
        || u(3)? != (width as u64 | (height as u64) << 32)
        || u(6)? != st.1 as u64
        || u(7)? != st.2
        || u(8)? != fp
    {
        return None;
    }
    let (n, monotone) = (u(4)? as usize, u(5)? != 0);
    if b.len() != 72 + 56 * n {
        return None;
    }
    let mut marks = Vec::with_capacity(n);
    for k in 0..n {
        let o = 9 + 7 * k;
        let w: [u64; 6] = core::array::from_fn(|j| u(o + 1 + j).unwrap());
        marks.push((u(o)?, TileState::from_words(&w)));
    }
    Some(Index { header_bytes: head, payload: st.0 - head, width, height, monotone, marks })
}

fn save(ix: &str, st: Stamp, fp: u64, x: &Index) -> std::io::Result<()> {
    let mut b = Vec::with_capacity(72 + 56 * x.marks.len());
    b.extend_from_slice(MAGIC);
    for v in [
        st.0,
        x.header_bytes,
        x.width as u64 | (x.height as u64) << 32,
        x.marks.len() as u64,
        x.monotone as u64,
        st.1 as u64,
        st.2,
        fp,
    ] {
        b.extend_from_slice(&v.to_le_bytes());
    }
    for (off, s) in &x.marks {
        b.extend_from_slice(&off.to_le_bytes());
        for v in s.to_words() {
            b.extend_from_slice(&v.to_le_bytes());
        }
    }
    let tmp = format!("{ix}.tmp{}", std::process::id());
    File::create(&tmp)?.write_all(&b)?;
    std::fs::rename(&tmp, ix)
}

fn opened(path: &str, index_path: Option<&str>) -> PyResult<Arc<Open>> {
    let meta = std::fs::metadata(path).map_err(|e| io(e, path))?;
    let cached = cache().lock().unwrap_or_else(|e| e.into_inner()).get(path).cloned();
    if let Some(o) = cached {
        if o.stamp == stamp(&meta) && fingerprint(&o.file, o.index.header_bytes, o.index.payload).ok() == Some(o.fp) {
            return Ok(o);
        }
    }
    let file = File::open(path).map_err(|e| io(e, path))?;
    let meta = file.metadata().map_err(|e| io(e, path))?;
    let st = stamp(&meta);
    let (head, width, height) = header(&file, path)?;
    let fp = fingerprint(&file, head, meta.len().saturating_sub(head)).map_err(|e| io(e, path))?;
    let loaded = index_path.and_then(|ix| load(ix, st, head, width, height, fp));
    let x = match loaded {
        Some(x) => x,
        None => {
            let g = TileGrid::new(width, height, 1).ok_or_else(|| PyValueError::new_err(format!("{path}: geometry {width}x{height} is beyond EVT 3.0 addresses")))?;
            let mut marks = Vec::new();
            let mut acc = vec![0u64; 2];
            scan_payload::<false>(&file, path, (head, meta.len() - head), &g, 0, 0, &mut acc, &mut marks)?;
            let monotone = marks.windows(2).all(|w| w[0].1.time() < w[1].1.time());
            let x = Index { header_bytes: head, payload: meta.len() - head, width, height, monotone, marks };
            if let Some(ix) = index_path {
                save(ix, st, fp, &x).map_err(|e| io(e, ix))?;
            }
            x
        }
    };
    let o = Arc::new(Open { stamp: st, fp, file: Arc::new(file), index: Arc::new(x) });
    let mut c = cache().lock().unwrap_or_else(|e| e.into_inner());
    if c.len() >= 64 {
        c.clear();
    }
    c.insert(path.to_string(), o.clone());
    Ok(o)
}

fn window_serial(file: &File, path: &str, x: &Index, regions: &[Region], g: &TileGrid, t0: i64, t1: i64, acc: &mut [u64]) -> PyResult<u64> {
    let (Some(first), Some(last)) = (regions.first(), regions.last()) else { return Ok(0) };
    let (from, to) = (first.at, last.at + last.len);
    BUF.with(|b| {
        let mut buf = b.borrow_mut();
        if buf.len() < to - from {
            buf.resize(to - from, 0);
        }
        pread(file, x.header_bytes + from as u64, &mut buf[..to - from]).map_err(|e| io(e, path))?;
        let mut words = 0;
        for r in regions {
            let task = Task { region: 0, lo: 0, hi: r.len };
            words += scan_task_in(g, &buf[r.at - from..r.at - from + r.len], 0, r, &task, t0, t1, acc).expect("a whole region decides every cut");
        }
        Ok(words)
    })
}

#[derive(Clone, Copy)]
struct Out(*mut u64);
unsafe impl Send for Out {}
unsafe impl Sync for Out {}

fn span(r: &Region, t: &Task, back: usize, ahead: usize) -> (usize, usize) {
    (r.at + (t.lo.saturating_sub(if r.timed { back } else { 0 }) & !1), r.at + (t.hi + ahead).min(r.len))
}

#[allow(clippy::too_many_arguments)]
fn scan_from(file: &File, x: &Index, from: usize, to: usize, g: &TileGrid, r: &Region, t: &Task, t0: i64, t1: i64, a: &mut [u64]) -> std::io::Result<Option<u64>> {
    let mut buf = vec![0u8; to - from];
    pread(file, x.header_bytes + from as u64, &mut buf)?;
    Ok(scan_task_in(g, &buf, from - r.at, r, t, t0, t1, a))
}

#[allow(clippy::too_many_arguments)]
fn window_parallel(file: &File, path: &str, x: &Index, regions: &[Region], tasks: &[Task], jobs: &[usize], res: &mut [u64], g: &TileGrid, t0: i64, t1: i64, acc: &mut [u64], threads: usize) -> PyResult<u64> {
    let g2 = acc.len();
    let n = jobs.len() - 1;
    let words = AtomicU64::new(0);
    let failed: Mutex<Option<std::io::Error>> = Mutex::new(None);
    let out = Out(res.as_mut_ptr());
    let job = |k: usize| {
        let o = out;
        let a = unsafe { std::slice::from_raw_parts_mut(o.0.add(k * g2), g2) };
        let mine = &tasks[jobs[k]..jobs[k + 1]];
        let mut run = || -> std::io::Result<u64> {
            BUF.with(|b| {
                let mut buf = b.borrow_mut();
                let (first, last) = (&mine[0], &mine[mine.len() - 1]);
                let from = span(&regions[first.region], first, BACK, AHEAD).0;
                let to = span(&regions[last.region], last, BACK, AHEAD).1;
                if buf.len() < to - from {
                    buf.resize(to - from, 0);
                }
                pread(file, x.header_bytes + from as u64, &mut buf[..to - from])?;
                let mut words = 0;
                for t in mine {
                    let r = &regions[t.region];
                    let (lo, hi) = (from.max(r.at), to.min(r.at + r.len));
                    if let Some(w) = scan_task_in(g, &buf[lo - from..hi - from], lo - r.at, r, t, t0, t1, a) {
                        words += w;
                        continue;
                    }
                    let mut reach = AHEAD;
                    loop {
                        reach *= 8;
                        let (lo, hi) = span(r, t, reach.max(BACK), reach);
                        if let Some(w) = scan_from(file, x, lo, hi, g, r, t, t0, t1, a)? {
                            words += w;
                            break;
                        }
                        if lo == r.at && hi == r.at + r.len {
                            unreachable!("a whole region decides every cut");
                        }
                    }
                }
                Ok(words)
            })
        };
        match run() {
            Ok(w) => {
                words.fetch_add(w, Ordering::Relaxed);
            }
            Err(e) => {
                failed.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert(e);
            }
        }
    };
    pool::run(n, threads, &job);
    if let Some(e) = failed.into_inner().unwrap_or_else(|e| e.into_inner()) {
        return Err(io(e, path));
    }
    for k in 0..n {
        for (a, v) in acc.iter_mut().zip(&res[k * g2..(k + 1) * g2]) {
            *a += v;
        }
    }
    Ok(words.into_inner())
}

#[pyfunction]
#[pyo3(signature = (path, start_us, end_us, index_path=None, grid=8, threads=None))]
pub fn evt3_window_tile_activity<'py>(py: Python<'py>, path: &str, start_us: i64, end_us: i64, index_path: Option<&str>, grid: usize, threads: Option<usize>) -> PyResult<Bound<'py, PyTuple>> {
    let o = py.detach(|| opened(path, index_path))?;
    let x = &*o.index;
    let g = tile_grid(x.width, x.height, grid)?;
    let threads = threads.unwrap_or_else(default_threads);
    let mut acc = vec![0u64; 2 * grid * grid];
    let words = py.detach(|| -> PyResult<u64> {
        if !x.monotone {
            return scan_payload::<true>(&o.file, path, (x.header_bytes, x.payload), &g, start_us, end_us, &mut acc, &mut Vec::new());
        }
        PLAN.with(|p| {
            let Ok(mut p) = p.try_borrow_mut() else {
                let mut regions = Vec::new();
                window_regions(&x.marks, x.payload, start_us, end_us, &mut regions);
                return window_serial(&o.file, path, x, &regions, &g, start_us, end_us, &mut acc);
            };
            let (regions, tasks, jobs, res) = &mut *p;
            window_regions(&x.marks, x.payload, start_us, end_us, regions);
            let total: usize = regions.iter().map(|r| r.len).sum();
            let threads = (total / THREAD_BYTES).clamp(1, threads.max(1));
            if threads <= 1 || total < PARALLEL_BYTES {
                return window_serial(&o.file, path, x, regions, &g, start_us, end_us, &mut acc);
            }
            plan_jobs(regions, threads, MIN_TASK, tasks, jobs);
            res.clear();
            res.resize((jobs.len() - 1) * acc.len(), 0);
            window_parallel(&o.file, path, x, regions, tasks, jobs, res, &g, start_us, end_us, &mut acc, threads)
        })
    })?;
    result(py, grid, acc, words)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(evt3_tile_activity, m)?)?;
    m.add_function(wrap_pyfunction!(evt3_window_tile_activity, m)?)?;
    Ok(())
}
