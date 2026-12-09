#![allow(non_camel_case_types, clippy::missing_safety_doc)]

use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::{c_char, c_void, CStr, CString};
use std::fs::File;
use std::io::{Cursor, Read, Seek};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use unievent_core::{ClockEpoch, Geometry, Sink, Timestamp};
use unievent_evidence::{LossLedger, LossRecord};
use unievent_evt::TimeBase;
use unievent_open::{Kind, OpenError, Request};
use unievent_raw::dat::DatReader;
use unievent_raw::{RawHeader, RawReader};
use unievent_aedat::{Aedat4Reader, StreamInfo};
use unievent_hdf5::{Hdf5Reader, Traversal};
use unievent_stream::{EventBatch, EventSlice, SoaSink};

#[path = "../../unievent-py/src/seal.rs"]
#[allow(dead_code, unused_imports)]
mod seal;

mod slab {
    pub fn owns(_: *const u8) -> Option<usize> {
        None
    }
    pub fn release(_: usize) {}
    pub fn grow(_: *mut u8, _: usize, _: usize, _: usize) -> Option<*mut u8> {
        None
    }
}

pub const UE_ABI_VERSION: u32 = 2;
pub const UE_OK: i32 = 0;
pub const UE_END: i32 = 1;
/// The call did its work and wrote its output, but the input declares that its capture cannot be proven complete
/// (ue_convert of a file whose ledger declares Capture/Unknown); ue_last_error names the witness.
pub const UE_PARTIAL: i32 = 2;
pub const UE_ERR_ARGUMENT: i32 = -1;
pub const UE_ERR_HANDLE: i32 = -2;
pub const UE_ERR_IO: i32 = -3;
pub const UE_ERR_FORMAT: i32 = -4;
pub const UE_ERR_LOSS: i32 = -5;
pub const UE_ERR_UNSUPPORTED: i32 = -6;
pub const UE_ERR_PANIC: i32 = -7;
pub const UE_ERR_BUSY: i32 = -8;
pub const UE_ERR_STATE: i32 = -9;
pub const UE_TIME_FIRST: i32 = 0;
pub const UE_TIME_ABSOLUTE: i32 = 1;
pub const UE_PROTECT_BEST_EFFORT: u32 = 0;
pub const UE_PROTECT_REQUIRED: u32 = 1;

const PROTECT_ROWS: usize = 1 << 20;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ue_reader {
    pub id: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ue_stream {
    pub id: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ue_events {
    pub id: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ue_ledger {
    pub id: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ue_columns {
    pub t: *const i64,
    pub x: *const u16,
    pub y: *const u16,
    pub p: *const u8,
    pub len: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ue_event {
    pub x: u16,
    pub y: u16,
    pub p: i16,
    pub pad: u16,
    pub t: i64,
}

const _: () = {
    use std::mem::{align_of, offset_of, size_of};
    use unievent_core::EventCD;
    assert!(size_of::<ue_event>() == size_of::<EventCD>() && align_of::<ue_event>() == align_of::<EventCD>());
    assert!(offset_of!(ue_event, x) == offset_of!(EventCD, x) && offset_of!(ue_event, y) == offset_of!(EventCD, y));
    assert!(offset_of!(ue_event, p) == offset_of!(EventCD, p) && offset_of!(ue_event, t) == offset_of!(EventCD, t));
};

pub type ue_records_fn = Option<unsafe extern "C" fn(events: *const ue_event, n: usize, ctx: *mut c_void) -> i32>;

/// Options of ue_open and ue_open_memory. Set size to sizeof(ue_open_options) and zero what you do not set. The library
/// reads only the first size bytes; every field past them takes its default (format and stream NULL, UE_TIME_FIRST,
/// chunk_bytes 0, UE_PROTECT_BEST_EFFORT). size must be at least sizeof(size_t) and at most this library's
/// sizeof(ue_open_options), or the call returns UE_ERR_ARGUMENT. New fields are added only at the end, so a caller
/// built against an older header of the same UE_ABI_VERSION keeps working; any other change to this struct raises
/// UE_ABI_VERSION and the SONAME.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ue_open_options {
    pub size: usize,
    pub format: *const c_char,
    pub stream: *const c_char,
    pub time_base: i32,
    pub chunk_bytes: u32,
    pub protect: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ue_reader_info {
    pub kind: *const c_char,
    pub format: *const c_char,
    pub width: u16,
    pub height: u16,
    pub has_geometry: u8,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct ue_ledger_summary {
    pub records: u64,
    pub anomalies: u64,
    pub events_lost_lo: u64,
    pub events_lost_hi: u64,
    pub events_lost_bounded: u8,
    pub clean: u8,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ue_loss_record {
    pub stage: [c_char; 32],
    pub cause: [c_char; 32],
    pub frames: u64,
    pub packets: u64,
    pub words: u64,
    pub bytes: u64,
    pub events_lo: u64,
    pub events_hi: u64,
    pub events_bounded: u8,
    pub has_offset: u8,
    pub first_offset: u64,
}

struct Fail(i32, String);

impl From<OpenError> for Fail {
    fn from(e: OpenError) -> Self {
        match e {
            OpenError::Io(e) => Fail(UE_ERR_IO, e.to_string()),
            OpenError::Message(m) => Fail(UE_ERR_FORMAT, m),
        }
    }
}

impl From<std::io::Error> for Fail {
    fn from(e: std::io::Error) -> Self { Fail(UE_ERR_IO, e.to_string()) }
}

fn format_error(e: impl std::fmt::Display) -> Fail { Fail(UE_ERR_FORMAT, e.to_string()) }
fn argument(m: impl Into<String>) -> Fail { Fail(UE_ERR_ARGUMENT, m.into()) }

thread_local! {
    static LAST: RefCell<CString> = RefCell::new(CString::default());
}

const NO_MESSAGE: &CStr = c"the error message is unavailable while this thread exits";

fn remember(code: i32, message: &str) -> i32 {
    let c = CString::new(message.replace('\0', " ")).unwrap_or_default();
    let _ = LAST.try_with(|l| {
        if let Ok(mut b) = l.try_borrow_mut() {
            *b = c;
        }
    });
    code
}

fn discard(p: Box<dyn std::any::Any + Send>) {
    if let Err(p) = catch_unwind(AssertUnwindSafe(move || drop(p))) {
        std::mem::forget(p);
    }
}

fn guard(f: impl FnOnce() -> Result<i32, Fail>) -> i32 {
    let r = catch_unwind(AssertUnwindSafe(f));
    let code = catch_unwind(AssertUnwindSafe(move || match r {
        Ok(Ok(code)) => code,
        Ok(Err(Fail(code, m))) => remember(code, &m),
        Err(p) => {
            let m = p.downcast_ref::<&str>().map(|s| s.to_string()).or_else(|| p.downcast_ref::<String>().cloned()).unwrap_or_default();
            discard(p);
            remember(UE_ERR_PANIC, &format!("internal panic caught at the C boundary: {m}"))
        }
    }));
    code.unwrap_or_else(|p| {
        discard(p);
        UE_ERR_PANIC
    })
}

enum Obj {
    Reader(Reader),
    Stream(Box<Stream>),
    Events(Events),
    Ledger(Ledger),
    Closed,
}

impl Obj {
    fn name(&self) -> &'static str {
        match self {
            Obj::Reader(_) => "ue_reader",
            Obj::Stream(_) => "ue_stream",
            Obj::Events(_) => "ue_events",
            Obj::Ledger(_) => "ue_ledger",
            Obj::Closed => "closed",
        }
    }
}

type Slot = Arc<Mutex<Obj>>;

fn table() -> &'static Mutex<HashMap<u64, Slot>> {
    static T: OnceLock<Mutex<HashMap<u64, Slot>>> = OnceLock::new();
    T.get_or_init(Default::default)
}

static NEXT: AtomicU64 = AtomicU64::new(1);

fn insert(o: Obj) -> u64 {
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    table().lock().unwrap_or_else(|e| e.into_inner()).insert(id, Arc::new(Mutex::new(o)));
    id
}

fn slot(id: u64) -> Result<Slot, Fail> {
    table().lock().unwrap_or_else(|e| e.into_inner()).get(&id).cloned().ok_or_else(|| Fail(UE_ERR_HANDLE, format!("handle {id} is closed or was never opened")))
}

fn closed(id: u64) -> Fail { Fail(UE_ERR_HANDLE, format!("handle {id} is closed or was never opened")) }

fn close(id: u64, want: &'static str) -> Result<i32, Fail> {
    let mut t = table().lock().unwrap_or_else(|e| e.into_inner());
    let s = t.get(&id).ok_or_else(|| closed(id))?.clone();
    let mut g = s.lock().unwrap_or_else(|e| e.into_inner());
    if matches!(*g, Obj::Closed) {
        return Err(closed(id));
    }
    if g.name() != want {
        return Err(Fail(UE_ERR_HANDLE, format!("handle {id} is a {}, not a {want}", g.name())));
    }
    if let Obj::Reader(r) = &*g {
        if r.active.load(Ordering::Acquire) > 0 {
            return Err(Fail(UE_ERR_BUSY, format!("handle {id}: ue_stream_records is still running on this reader")));
        }
    }
    match &mut *g {
        Obj::Stream(st) => st.store.unseal()?,
        Obj::Events(e) => e.store.unseal()?,
        _ => {}
    }
    let old = std::mem::replace(&mut *g, Obj::Closed);
    drop(g);
    drop(s);
    let s = t.remove(&id);
    drop(t);
    drop(s);
    drop(old);
    Ok(UE_OK)
}

thread_local! {
    static PAUSE: std::cell::Cell<Option<fn()>> = const { std::cell::Cell::new(None) };
}

#[doc(hidden)]
pub fn pause_after_lookup_for_tests(f: Option<fn()>) { PAUSE.with(|p| p.set(f)) }

fn with<T>(id: u64, want: &'static str, f: impl FnOnce(&mut Obj) -> Result<T, Fail>) -> Result<T, Fail> {
    let s = slot(id)?;
    if let Some(pause) = PAUSE.try_with(|p| p.get()).ok().flatten() {
        pause();
    }
    let mut g = s.lock().unwrap_or_else(|e| e.into_inner());
    if matches!(*g, Obj::Closed) {
        return Err(closed(id));
    }
    if g.name() != want {
        return Err(Fail(UE_ERR_HANDLE, format!("handle {id} is a {}, not a {want}", g.name())));
    }
    f(&mut g)
}

unsafe fn text<'a>(p: *const c_char, what: &str) -> Result<&'a str, Fail> {
    if p.is_null() {
        return Err(argument(format!("{what} is NULL")));
    }
    CStr::from_ptr(p).to_str().map_err(|_| argument(format!("{what} is not UTF-8")))
}

unsafe fn optional<'a>(p: *const c_char, what: &str) -> Result<Option<&'a str>, Fail> {
    if p.is_null() { Ok(None) } else { text(p, what).map(Some) }
}

unsafe fn out<'a, T>(p: *mut T, what: &str) -> Result<&'a mut T, Fail> {
    p.as_mut().ok_or_else(|| argument(format!("{what} is NULL")))
}

#[derive(Clone, Copy)]
struct Mem(*const u8, usize);
unsafe impl Send for Mem {}

impl Mem {
    fn bytes(&self) -> &'static [u8] {
        if self.1 == 0 { &[] } else { unsafe { std::slice::from_raw_parts(self.0, self.1) } }
    }
    fn cursor(&self) -> Cursor<&'static [u8]> { Cursor::new(self.bytes()) }
}

#[derive(Clone, Copy)]
enum Input {
    Path,
    Memory(Mem),
}

struct Reader {
    path: String,
    input: Input,
    req: Request,
    tb: TimeBase,
    chunk_bytes: usize,
    kind: Kind,
    kind_c: &'static CStr,
    format: CString,
    geometry: Option<(u16, u16)>,
    protect: bool,
    active: Arc<AtomicUsize>,
    opened: Option<Source>,
}

impl Clone for Reader {
    fn clone(&self) -> Self {
        Reader { path: self.path.clone(), input: self.input, req: self.req.clone(), tb: self.tb, chunk_bytes: self.chunk_bytes, kind: self.kind, kind_c: self.kind_c, format: self.format.clone(), geometry: self.geometry, protect: self.protect, active: self.active.clone(), opened: None }
    }
}

struct Active(Arc<AtomicUsize>);

impl Active {
    fn enter(n: &Arc<AtomicUsize>) -> Active {
        let a = Active(n.clone());
        n.fetch_add(1, Ordering::AcqRel);
        a
    }
}

impl Drop for Active {
    fn drop(&mut self) { self.0.fetch_sub(1, Ordering::AcqRel); }
}

fn kind_c(k: Kind) -> &'static CStr {
    match k {
        Kind::Raw => c"raw",
        Kind::Dat => c"dat",
        Kind::Aedat4 => c"aedat4",
        Kind::Hdf5 => c"hdf5",
        Kind::Mcap => c"mcap",
        Kind::Dataset => c"dataset",
        Kind::Registered => c"registered",
    }
}

fn sniff_memory(b: &[u8]) -> Result<Kind, Fail> {
    if b.starts_with(unievent_aedat::AEDAT4_MAGIC) {
        return Ok(Kind::Aedat4);
    }
    if b.starts_with(b"\x89HDF\r\n\x1a\n") {
        return Ok(Kind::Hdf5);
    }
    let mut r = b;
    let header = RawHeader::read(&mut r).map_err(format_error)?;
    if header.get("format").is_some() || header.get("evt").is_some() || header.get("system_ID").is_some() {
        return Ok(Kind::Raw);
    }
    if header.get("Version").is_some() || matches!(r, [0x00 | 0x0C | 0x0E, 8, ..]) {
        return Ok(Kind::Dat);
    }
    Err(Fail(UE_ERR_UNSUPPORTED, "memory input holds no RAW, DAT, AEDAT4 or HDF5 content; open other formats by path".into()))
}

unsafe fn field<T: Copy>(o: *const ue_open_options, offset: usize, size: usize, default: T) -> T {
    if offset + std::mem::size_of::<T>() <= size { o.cast::<u8>().wrapping_add(offset).cast::<T>().read() } else { default }
}

unsafe fn options(o: *const ue_open_options) -> Result<(Request, TimeBase, usize, bool), Fail> {
    use std::mem::{offset_of, size_of};
    let mut req = Request::default();
    if o.is_null() {
        return Ok((req, TimeBase::FirstTimeHigh, 1 << 18, false));
    }
    let size = o.cast::<usize>().read();
    if size < size_of::<usize>() || size > size_of::<ue_open_options>() {
        return Err(argument(format!("options.size is {size}; set it to sizeof(ue_open_options), at most {} for ABI {UE_ABI_VERSION}", size_of::<ue_open_options>())));
    }
    let o = ue_open_options {
        size,
        format: field(o, offset_of!(ue_open_options, format), size, std::ptr::null()),
        stream: field(o, offset_of!(ue_open_options, stream), size, std::ptr::null()),
        time_base: field(o, offset_of!(ue_open_options, time_base), size, UE_TIME_FIRST),
        chunk_bytes: field(o, offset_of!(ue_open_options, chunk_bytes), size, 0),
        protect: field(o, offset_of!(ue_open_options, protect), size, UE_PROTECT_BEST_EFFORT),
    };
    req.format = optional(o.format, "options.format")?.map(str::to_string);
    req.stream = optional(o.stream, "options.stream")?.map(str::to_string);
    let tb = match o.time_base {
        UE_TIME_FIRST => TimeBase::FirstTimeHigh,
        UE_TIME_ABSOLUTE => TimeBase::Absolute,
        v => return Err(argument(format!("options.time_base must be UE_TIME_FIRST or UE_TIME_ABSOLUTE, not {v}"))),
    };
    let chunk = match o.chunk_bytes {
        0 => 1 << 18,
        n if n < 64 => return Err(argument("options.chunk_bytes must be 0 (default) or at least 64")),
        n => n as usize,
    };
    let protect = match o.protect {
        UE_PROTECT_BEST_EFFORT => false,
        UE_PROTECT_REQUIRED => true,
        v => return Err(argument(format!("options.protect must be UE_PROTECT_BEST_EFFORT or UE_PROTECT_REQUIRED, not {v}"))),
    };
    Ok((req, tb, chunk, protect))
}

fn describe(r: &mut Reader) -> Result<(), Fail> {
    let geo = |g: Geometry| (g.width, g.height);
    let (format, geometry): (String, Option<(u16, u16)>) = match (r.kind, r.input) {
        (Kind::Raw | Kind::Dat, _) => {
            let s = source_of(r)?.ok_or_else(|| format_error("no chunked decoder"))?;
            let d = match &s {
                Source::RawFile(rd) => (rd.spec.format.header_name().into(), rd.spec.geometry.map(geo)),
                Source::RawMem(rd) => (rd.spec.format.header_name().into(), rd.spec.geometry.map(geo)),
                Source::DatFile(rd) => ("DAT".into(), rd.geometry.map(geo)),
                Source::DatMem(rd) => ("DAT".into(), rd.geometry.map(geo)),
                _ => return Err(format_error("no chunked RAW or DAT decoder")),
            };
            r.opened = Some(s);
            d
        }
        (Kind::Aedat4, Input::Path) => ("AEDAT4".into(), unievent_aedat::Aedat4Reader::open(&r.path).map_err(format_error)?.event_stream(r.req.stream.as_deref()).map_err(format_error)?.size.map(geo)),
        (Kind::Aedat4, Input::Memory(m)) => ("AEDAT4".into(), unievent_aedat::Aedat4Reader::new(m.cursor()).map_err(format_error)?.event_stream(r.req.stream.as_deref()).map_err(format_error)?.size.map(geo)),
        (Kind::Hdf5, Input::Path) => ("HDF5".into(), unievent_hdf5::Hdf5Reader::open(&r.path).map_err(format_error)?.geometry.map(geo)),
        (Kind::Hdf5, Input::Memory(m)) => ("HDF5".into(), unievent_hdf5::Hdf5Reader::new(m.cursor()).map_err(format_error)?.geometry.map(geo)),
        (k, _) => (k.name().to_ascii_uppercase(), None),
    };
    r.format = CString::new(format).unwrap_or_default();
    r.geometry = geometry;
    Ok(())
}

struct Store {
    batch: EventBatch,
    required: bool,
    sealed: Vec<(usize, usize, usize)>,
}

impl Store {
    fn new(batch: EventBatch, required: bool) -> Self { Store { batch, required, sealed: Vec::new() } }

    fn seal(&mut self) -> Result<(), Fail> {
        let n = self.batch.len();
        if n == 0 {
            return Ok(());
        }
        let rows = if self.required { n.max(PROTECT_ROWS) } else { n };
        if self.required {
            self.batch.reserve(rows - n);
        }
        let b = &self.batch;
        let cols = [(b.t().as_ptr() as usize, rows * 8, 8), (b.x().as_ptr() as usize, rows * 2, 2), (b.y().as_ptr() as usize, rows * 2, 2), (b.p().as_ptr() as usize, rows, 1)];
        for c in cols {
            if self.sealed.contains(&c) {
                continue;
            }
            if !refuse(&SEALS_LEFT) && seal::protect(c.0 as *const u8, c.1, c.1, c.2, false) {
                self.sealed.push(c);
            } else if self.required {
                return Err(Fail(UE_ERR_UNSUPPORTED, "page protection was required and the platform refused it for event storage".into()));
            }
        }
        Ok(())
    }

    fn unseal(&mut self) -> Result<(), Fail> {
        while let Some(&c) = self.sealed.last() {
            if refuse(&UNSEALS_LEFT) || !seal::protect(c.0 as *const u8, c.1, c.1, c.2, true) {
                return Err(Fail(UE_ERR_IO, "the kernel refused to make sealed event storage writable again".into()));
            }
            self.sealed.pop();
        }
        Ok(())
    }

    fn view(&self, a: usize, b: usize) -> ue_columns {
        let s = &self.batch;
        ue_columns { t: s.t()[a..b].as_ptr(), x: s.x()[a..b].as_ptr(), y: s.y()[a..b].as_ptr(), p: s.p()[a..b].as_ptr(), len: b - a }
    }
}

thread_local! {
    static SEALS_LEFT: std::cell::Cell<usize> = const { std::cell::Cell::new(usize::MAX) };
    static UNSEALS_LEFT: std::cell::Cell<usize> = const { std::cell::Cell::new(usize::MAX) };
}

fn refuse(left: &'static std::thread::LocalKey<std::cell::Cell<usize>>) -> bool {
    left.try_with(|n| {
        let v = n.get();
        n.set(v.saturating_sub((v != usize::MAX) as usize));
        v == 0
    })
    .unwrap_or(false)
}

#[doc(hidden)]
pub fn refuse_unseal_for_tests(refuse: bool) { UNSEALS_LEFT.with(|n| n.set(if refuse { 0 } else { usize::MAX })) }

#[doc(hidden)]
pub fn fail_growth_above_for_tests(bytes: usize) { seal::fail_growth_above(bytes) }

#[doc(hidden)]
pub fn refuse_seal_after_for_tests(n: usize) { SEALS_LEFT.with(|s| s.set(n)) }

static QUARANTINE: Mutex<Vec<Store>> = Mutex::new(Vec::new());

#[doc(hidden)]
pub fn quarantined_for_tests() -> usize { QUARANTINE.lock().unwrap_or_else(|e| e.into_inner()).len() }

impl Drop for Store {
    fn drop(&mut self) {
        if self.unseal().is_err() {
            let kept = Store { batch: std::mem::replace(&mut self.batch, EventBatch::new(Geometry::MAX_EVT)), required: self.required, sealed: std::mem::take(&mut self.sealed) };
            QUARANTINE.lock().unwrap_or_else(|e| e.into_inner()).push(kept);
        }
    }
}

fn drain_quarantine() -> usize {
    let freed: Vec<Store> = {
        let mut q = QUARANTINE.lock().unwrap_or_else(|e| e.into_inner());
        let (freed, kept): (Vec<(bool, Store)>, Vec<(bool, Store)>) = std::mem::take(&mut *q).into_iter().map(|mut s| (s.unseal().is_ok(), s)).partition(|(ok, _)| *ok);
        *q = kept.into_iter().map(|(_, s)| s).collect();
        freed.into_iter().map(|(_, s)| s).collect()
    };
    freed.len()
}

fn whole(r: &Reader, tb: TimeBase) -> Result<(EventBatch, LossLedger, Option<(u16, u16)>), Fail> {
    let mut batch = EventBatch::new(Geometry::MAX_EVT);
    match r.input {
        Input::Path => {
            let opened = unievent_open::read_into(&r.path, &r.req, tb, &mut batch)?;
            Ok((batch, opened.ledger, opened.geometry))
        }
        Input::Memory(m) => {
            let ledger = {
                let mut sink = SoaSink::new(&mut batch);
                match r.kind {
                    Kind::Raw => { let mut rd = RawReader::new(m.cursor(), tb).map_err(format_error)?; rd.decode_all(&mut sink).map_err(format_error)?; rd.ledger() }
                    Kind::Dat => { let mut rd = DatReader::new(m.cursor()).map_err(format_error)?; rd.decode_all(&mut sink).map_err(format_error)?; rd.ledger() }
                    Kind::Aedat4 => { let mut rd = unievent_aedat::Aedat4Reader::new(m.cursor()).map_err(format_error)?; rd.decode_all(r.req.stream.as_deref(), &mut sink).map_err(format_error)?; rd.ledger() }
                    Kind::Hdf5 => { let mut rd = unievent_hdf5::Hdf5Reader::new(m.cursor()).map_err(format_error)?; rd.decode_all(&mut sink).map_err(format_error)?; rd.ledger() }
                    k => return Err(Fail(UE_ERR_UNSUPPORTED, format!("a {} recording opens from memory only by path", k.name()))),
                }
            };
            batch.geometry = r.geometry.map_or(unievent_open::default_geometry(r.kind), |(w, h)| Geometry::new(w, h));
            Ok((batch, ledger, r.geometry))
        }
    }
}

enum Source {
    RawFile(RawReader<File>),
    RawMem(RawReader<Cursor<&'static [u8]>>),
    DatFile(DatReader<File>),
    DatMem(DatReader<Cursor<&'static [u8]>>),
    Hdf5File(Box<Hdf5Reader>, Traversal),
    Hdf5Mem(Box<Hdf5Reader<Cursor<&'static [u8]>>>, Traversal),
    AedatFile(Box<Aedat4Reader<File>>, StreamInfo, usize),
    AedatMem(Box<Aedat4Reader<Cursor<&'static [u8]>>>, StreamInfo, usize),
}

struct Discard;

impl Sink for Discard {
    fn cd_vector(&mut self, _: u16, _: u16, _: u8, _: Timestamp, _: u32) {}
    fn cd(&mut self, _: u16, _: u16, _: u8, _: Timestamp) {}
    fn cd_columns(&mut self, _: &[u16], _: &[u16], _: &[u8], _: &[Timestamp]) {}
    fn trigger(&mut self, _: Timestamp, _: u8, _: bool) {}
    fn others(&mut self, _: Timestamp, _: u16, _: u32) {}
    fn clock_epoch(&mut self, _: ClockEpoch, _: Timestamp) {}
    fn flush(&mut self) {}
}

fn hdf5_next<R: Read + Seek>(rd: &mut Hdf5Reader<R>, tr: &mut Traversal) -> Option<ue_columns> {
    loop {
        let (x, y, p, t) = rd.next_columns(tr, &mut Discard)?;
        if !t.is_empty() {
            return Some(ue_columns { t: t.as_ptr(), x: x.as_ptr(), y: y.as_ptr(), p: p.as_ptr(), len: t.len() });
        }
    }
}

fn aedat_begin<R: Read + Seek>(mut rd: Aedat4Reader<R>, name: Option<&str>) -> Result<(Box<Aedat4Reader<R>>, StreamInfo), Fail> {
    let s = rd.event_stream(name).map_err(format_error)?.clone();
    rd.begin_traversal(&s);
    Ok((Box::new(rd), s))
}

fn aedat_next<R: Read + Seek, S: Sink>(rd: &mut Aedat4Reader<R>, s: &StreamInfo, k: &mut usize, sink: &mut S) -> Result<bool, Fail> {
    if *k >= rd.packets.len() {
        return Ok(false);
    }
    rd.decode_packet(*k, s, sink).map_err(format_error)?;
    *k += 1;
    Ok(true)
}

fn hdf5_records<R: Read + Seek, S: Sink>(mut rd: Hdf5Reader<R>, sink: &mut S, stopped: &std::cell::Cell<bool>) -> LossLedger {
    let mut tr = rd.traversal();
    while !stopped.get() {
        let Some((x, y, p, t)) = rd.next_columns(&mut tr, sink) else { break };
        sink.cd_columns(x, y, p, t);
        sink.flush();
    }
    rd.ledger()
}

fn aedat_records<R: Read + Seek, S: Sink>(rd: Aedat4Reader<R>, name: Option<&str>, sink: &mut S, stopped: &std::cell::Cell<bool>) -> Result<LossLedger, Fail> {
    let (mut rd, s) = aedat_begin(rd, name)?;
    let mut k = 0;
    while !stopped.get() && aedat_next(&mut rd, &s, &mut k, sink)? {}
    Ok(rd.ledger())
}

fn source_of(r: &Reader) -> Result<Option<Source>, Fail> {
    Ok(Some(match (r.kind, r.input) {
        (Kind::Raw, Input::Path) => Source::RawFile(RawReader::open_with(&r.path, r.tb).map_err(format_error)?.with_chunk_size(r.chunk_bytes)),
        (Kind::Raw, Input::Memory(m)) => Source::RawMem(RawReader::new(m.cursor(), r.tb).map_err(format_error)?.with_chunk_size(r.chunk_bytes)),
        (Kind::Dat, Input::Path) => Source::DatFile(DatReader::open(&r.path).map_err(format_error)?.with_chunk_size(r.chunk_bytes)),
        (Kind::Dat, Input::Memory(m)) => Source::DatMem(DatReader::new(m.cursor()).map_err(format_error)?.with_chunk_size(r.chunk_bytes)),
        (Kind::Hdf5, Input::Path) => {
            let mut rd = Box::new(Hdf5Reader::open(&r.path).map_err(format_error)?);
            let tr = rd.traversal();
            Source::Hdf5File(rd, tr)
        }
        (Kind::Hdf5, Input::Memory(m)) => {
            let mut rd = Box::new(Hdf5Reader::new(m.cursor()).map_err(format_error)?);
            let tr = rd.traversal();
            Source::Hdf5Mem(rd, tr)
        }
        (Kind::Aedat4, Input::Path) => {
            let (rd, s) = aedat_begin(Aedat4Reader::open(&r.path).map_err(format_error)?, r.req.stream.as_deref())?;
            Source::AedatFile(rd, s, 0)
        }
        (Kind::Aedat4, Input::Memory(m)) => {
            let (rd, s) = aedat_begin(Aedat4Reader::new(m.cursor()).map_err(format_error)?, r.req.stream.as_deref())?;
            Source::AedatMem(rd, s, 0)
        }
        _ => return Ok(None),
    }))
}

fn raw_rows(format: unievent_evt::EvtFormat, bytes: usize) -> usize {
    match format {
        unievent_evt::EvtFormat::Evt2 => bytes / 4,
        unievent_evt::EvtFormat::Evt21 => bytes * 4,
        unievent_evt::EvtFormat::Evt3 => bytes * 6,
    }
}

fn chunk_rows(source: &Source, bytes: usize) -> usize {
    4096 + match source {
        Source::RawFile(rd) => raw_rows(rd.spec.format, bytes),
        Source::RawMem(rd) => raw_rows(rd.spec.format, bytes),
        Source::DatFile(_) | Source::DatMem(_) => bytes / 8,
        Source::AedatFile(rd, s, _) => rd.packet_bound(s).unwrap_or(1 << 16),
        Source::AedatMem(rd, s, _) => rd.packet_bound(s).unwrap_or(1 << 16),
        Source::Hdf5File(..) | Source::Hdf5Mem(..) => return 0,
    }
}

const SPARE_BYTES: usize = 64 << 20;

#[doc(hidden)]
pub fn spare_bytes_for_tests() -> usize { SPARE.lock().unwrap_or_else(|e| e.into_inner()).iter().map(|(_, b)| b.capacity_bytes()).sum() }

#[doc(hidden)]
pub fn spare_rows_for_tests() -> Vec<usize> { SPARE.lock().unwrap_or_else(|e| e.into_inner()).iter().map(|(n, _)| *n).collect() }

static SPARE: Mutex<Vec<(usize, EventBatch)>> = Mutex::new(Vec::new());

fn spare_columns(rows: usize, g: Geometry) -> (usize, EventBatch) {
    if rows == 0 {
        return (0, EventBatch::new(g));
    }
    let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
    match spare.iter().position(|(n, _)| *n >= rows) {
        Some(i) => {
            let (n, mut b) = spare.remove(i);
            b.reset(g);
            (n, b)
        }
        None => {
            drop(spare);
            (rows, EventBatch::with_capacity(g, rows))
        }
    }
}

struct Stream {
    source: Source,
    store: Store,
    rows: usize,
    done: bool,
    failed: bool,
    pending: bool,
}

impl Drop for Stream {
    fn drop(&mut self) {
        if self.store.unseal().is_ok() {
            let b = std::mem::replace(&mut self.store.batch, EventBatch::new(Geometry::MAX_EVT));
            if self.rows == 0 || b.capacity_bytes() > SPARE_BYTES {
                return;
            }
            let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
            let mut held: usize = spare.iter().map(|(_, b)| b.capacity_bytes()).sum::<usize>() + b.capacity_bytes();
            let mut k = 0;
            while held > SPARE_BYTES {
                held -= spare[k].1.capacity_bytes();
                k += 1;
            }
            let freed: Vec<_> = spare.drain(..k).collect();
            spare.push((self.rows, b));
            drop(spare);
            drop(freed);
        }
    }
}

impl Stream {
    fn open(r: &mut Reader) -> Result<Stream, Fail> {
        let source = match r.opened.take() {
            Some(s) => s,
            None => source_of(r)?.ok_or_else(|| Fail(UE_ERR_UNSUPPORTED, format!("a {} recording has no chunked decoder behind ue_stream_next; read it with ue_read or ue_stream_records", r.kind.name())))?,
        };
        let g = r.geometry.map_or(unievent_open::default_geometry(r.kind), |(w, h)| Geometry::new(w, h));
        if r.protect && matches!(source, Source::Hdf5File(..) | Source::Hdf5Mem(..)) {
            return Err(Fail(UE_ERR_UNSUPPORTED, "HDF5 views are lent from the decoder's chunk storage, which is never page-protected; open without UE_PROTECT_REQUIRED".into()));
        }
        let rows = chunk_rows(&source, r.chunk_bytes);
        let (rows, batch) = spare_columns(if r.protect && rows > 0 { rows.max(PROTECT_ROWS) } else { rows }, g);
        Ok(Stream { source, store: Store::new(batch, r.protect), rows, done: false, failed: false, pending: false })
    }

    fn usable(&self) -> Result<(), Fail> {
        if self.failed {
            return Err(Fail(UE_ERR_STATE, "an earlier call on this stream failed inside the decoder (UE_ERR_PANIC) and left it part-way through a chunk; close it".into()));
        }
        Ok(())
    }

    fn next(&mut self) -> Result<Option<ue_columns>, Fail> {
        self.usable()?;
        self.failed = true;
        let view = self.advance();
        self.failed = false;
        view
    }

    fn advance(&mut self) -> Result<Option<ue_columns>, Fail> {
        if self.pending {
            self.store.seal()?;
            self.pending = false;
            return Ok(Some(self.store.view(0, self.store.batch.len())));
        }
        if self.done {
            return Ok(None);
        }
        let scratch = match &mut self.source {
            Source::Hdf5File(rd, tr) => Some(hdf5_next(rd, tr)),
            Source::Hdf5Mem(rd, tr) => Some(hdf5_next(rd, tr)),
            _ => None,
        };
        if let Some(view) = scratch {
            self.done = view.is_none();
            return Ok(view);
        }
        self.store.unseal()?;
        self.store.batch.clear();
        loop {
            let mut sink = SoaSink::new(&mut self.store.batch);
            let more = match &mut self.source {
                Source::RawFile(rd) => rd.next_chunk(&mut sink).map_err(format_error)?,
                Source::RawMem(rd) => rd.next_chunk(&mut sink).map_err(format_error)?,
                Source::DatFile(rd) => rd.next_chunk(&mut sink).map_err(format_error)?,
                Source::DatMem(rd) => rd.next_chunk(&mut sink).map_err(format_error)?,
                Source::AedatFile(rd, s, k) => aedat_next(rd, s, k, &mut sink)?,
                Source::AedatMem(rd, s, k) => aedat_next(rd, s, k, &mut sink)?,
                Source::Hdf5File(..) | Source::Hdf5Mem(..) => false,
            };
            drop(sink);
            if !more {
                self.done = true;
                break;
            }
            if self.store.batch.len() != 0 {
                break;
            }
            self.store.batch.clear();
        }
        let n = self.store.batch.len();
        if n == 0 {
            return Ok(None);
        }
        self.pending = true;
        self.store.seal()?;
        self.pending = false;
        Ok(Some(self.store.view(0, n)))
    }

    fn current_ledger(&self) -> LossLedger {
        match &self.source {
            Source::RawFile(rd) => rd.ledger(),
            Source::RawMem(rd) => rd.ledger(),
            Source::DatFile(rd) => rd.ledger(),
            Source::DatMem(rd) => rd.ledger(),
            Source::Hdf5File(rd, _) => rd.ledger(),
            Source::Hdf5Mem(rd, _) => rd.ledger(),
            Source::AedatFile(rd, ..) => rd.ledger(),
            Source::AedatMem(rd, ..) => rd.ledger(),
        }
    }
}

struct Events {
    store: Store,
    ledger: LossLedger,
}

struct Ledger {
    ledger: LossLedger,
    json: CString,
    records: Vec<LossRecord>,
}

fn ledger_handle(l: LossLedger) -> u64 {
    let json = CString::new(l.to_json()).unwrap_or_default();
    let records = l.records();
    insert(Obj::Ledger(Ledger { ledger: l, json, records }))
}

fn name_field(s: String) -> [c_char; 32] {
    let mut f = [0 as c_char; 32];
    for (d, b) in f.iter_mut().zip(s.bytes().take(31)) {
        *d = b as c_char;
    }
    f
}

/// The ABI number of this library, also the number in its SONAME (libevent_vision_sdk.so.<ABI>); any thread. A caller built against another UE_ABI_VERSION must not use it.
#[no_mangle]
pub extern "C" fn ue_abi_version() -> u32 { UE_ABI_VERSION }

/// The number of handles of every kind still open; 0 once a program has closed or freed all it opened; any thread.
#[no_mangle]
pub extern "C" fn ue_handles_open() -> usize {
    table().lock().unwrap_or_else(|e| e.into_inner()).len()
}

/// Frees the column storage that closed streams keep for the next stream to reuse (at most 64 MiB of column capacity in all, the oldest freed first when a closed stream's columns would pass it; the columns of open streams are not counted), and retries freeing storage whose page protection the kernel refused to lift when its stream or events were dropped; returns the number of buffers freed; any thread.
#[no_mangle]
pub extern "C" fn ue_trim() -> usize {
    catch_unwind(|| {
        let spare = std::mem::take(&mut *SPARE.lock().unwrap_or_else(|e| e.into_inner()));
        spare.len() + drain_quarantine()
    })
    .unwrap_or(0)
}

/// The library version as a static NUL-terminated string; any thread.
#[no_mangle]
pub extern "C" fn ue_version() -> *const c_char {
    const V: &str = concat!(env!("CARGO_PKG_VERSION"), "\0");
    V.as_ptr().cast()
}

/// The message of the last failing call on the calling thread (empty if none); valid until that thread's next failing call or its exit.
#[no_mangle]
pub extern "C" fn ue_last_error() -> *const c_char {
    LAST.try_with(|l| l.try_borrow().map_or(NO_MESSAGE.as_ptr(), |m| m.as_ptr())).unwrap_or(NO_MESSAGE.as_ptr())
}

/// A static name for a status code, such as UE_OK or UE_ERR_HANDLE; any thread.
#[no_mangle]
pub extern "C" fn ue_status_name(status: i32) -> *const c_char {
    let s: &CStr = match status {
        UE_OK => c"UE_OK",
        UE_END => c"UE_END",
        UE_PARTIAL => c"UE_PARTIAL",
        UE_ERR_ARGUMENT => c"UE_ERR_ARGUMENT",
        UE_ERR_HANDLE => c"UE_ERR_HANDLE",
        UE_ERR_IO => c"UE_ERR_IO",
        UE_ERR_FORMAT => c"UE_ERR_FORMAT",
        UE_ERR_LOSS => c"UE_ERR_LOSS",
        UE_ERR_UNSUPPORTED => c"UE_ERR_UNSUPPORTED",
        UE_ERR_PANIC => c"UE_ERR_PANIC",
        UE_ERR_BUSY => c"UE_ERR_BUSY",
        UE_ERR_STATE => c"UE_ERR_STATE",
        _ => c"UE_UNKNOWN_STATUS",
    };
    s.as_ptr()
}

/// Detects a file's reader without decoding; *kind gets a static name (raw, dat, aedat4, hdf5, mcap, dataset, registered); any thread.
#[no_mangle]
pub unsafe extern "C" fn ue_probe(path: *const c_char, kind: *mut *const c_char) -> i32 {
    guard(|| {
        let path = text(path, "path")?;
        let kind = out(kind, "kind")?;
        *kind = kind_c(unievent_open::detect(path, None)?).as_ptr();
        Ok(UE_OK)
    })
}

/// Opens a recording by path (options may be NULL) and reads its header only; any thread.
#[no_mangle]
pub unsafe extern "C" fn ue_open(path: *const c_char, opts: *const ue_open_options, reader: *mut ue_reader) -> i32 {
    guard(|| {
        let path = text(path, "path")?.to_string();
        let reader = out(reader, "reader")?;
        let (req, tb, chunk_bytes, protect) = options(opts)?;
        let kind = unievent_open::detect(&path, req.format.as_deref())?;
        let mut r = Reader { path, input: Input::Path, req, tb, chunk_bytes, kind, kind_c: kind_c(kind), format: CString::default(), geometry: None, protect, active: Arc::default(), opened: None };
        describe(&mut r)?;
        reader.id = insert(Obj::Reader(r));
        Ok(UE_OK)
    })
}

/// Opens RAW, DAT, AEDAT4 or HDF5 bytes the caller keeps alive and unchanged until every handle made from this reader is closed and every call on it has returned; any thread.
#[no_mangle]
pub unsafe extern "C" fn ue_open_memory(data: *const u8, len: usize, opts: *const ue_open_options, reader: *mut ue_reader) -> i32 {
    guard(|| {
        if data.is_null() && len > 0 {
            return Err(argument("data is NULL"));
        }
        let reader = out(reader, "reader")?;
        let (req, tb, chunk_bytes, protect) = options(opts)?;
        let mem = Mem(data, len);
        let kind = match req.format.as_deref().map(str::to_ascii_lowercase).as_deref() {
            None => sniff_memory(mem.bytes())?,
            Some("raw" | "evt" | "evt2" | "evt21" | "evt3") => Kind::Raw,
            Some("dat") => Kind::Dat,
            Some("aedat4" | "aedat") => Kind::Aedat4,
            Some("hdf5" | "h5" | "ecf") => Kind::Hdf5,
            Some(f) => return Err(Fail(UE_ERR_UNSUPPORTED, format!("format '{f}' opens only by path"))),
        };
        let mut r = Reader { path: "<memory>".into(), input: Input::Memory(mem), req, tb, chunk_bytes, kind, kind_c: kind_c(kind), format: CString::default(), geometry: None, protect, active: Arc::default(), opened: None };
        describe(&mut r)?;
        reader.id = insert(Obj::Reader(r));
        Ok(UE_OK)
    })
}

/// Fills *info with the reader's kind, format and declared geometry; strings live until ue_reader_close; any thread.
#[no_mangle]
pub unsafe extern "C" fn ue_reader_get_info(reader: ue_reader, info: *mut ue_reader_info) -> i32 {
    guard(|| {
        let info = out(info, "info")?;
        with(reader.id, "ue_reader", |o| {
            let Obj::Reader(r) = o else { unreachable!() };
            let (w, h) = r.geometry.unwrap_or((0, 0));
            *info = ue_reader_info { kind: r.kind_c.as_ptr(), format: r.format.as_ptr(), width: w, height: h, has_geometry: r.geometry.is_some() as u8 };
            Ok(UE_OK)
        })
    })
}

/// Closes a reader; streams and events made from it stay valid. UE_ERR_BUSY while ue_stream_records runs on it (its callback included); a closed or unknown handle returns UE_ERR_HANDLE; any thread.
#[no_mangle]
pub extern "C" fn ue_reader_close(reader: ue_reader) -> i32 {
    guard(|| close(reader.id, "ue_reader"))
}

/// Starts a pass over the recording's events in decoder chunks (RAW and DAT input chunks, AEDAT4 packets, HDF5 chunks). AEDAT4 columns are reserved from the packet table, which is not a bound: a packet holding more events than its table count, or a compressed packet holding more events than stored bytes, grows them. UE_ERR_UNSUPPORTED for MCAP, dataset and registered formats, which have no chunked decoder; any thread, and several streams of one reader may run at once.
#[no_mangle]
pub unsafe extern "C" fn ue_stream_open(reader: ue_reader, stream: *mut ue_stream) -> i32 {
    guard(|| {
        let stream = out(stream, "stream")?;
        let s = with(reader.id, "ue_reader", |o| {
            let Obj::Reader(r) = o else { unreachable!() };
            Stream::open(r)
        })?;
        stream.id = insert(Obj::Stream(Box::new(s)));
        Ok(UE_OK)
    })
}

/// Fills *view with read-only column pointers into the stream's own storage or its decoder's (no copy), valid until the next call on this stream or its close; UE_END at the end; calls on one stream are serialized. After a call returned UE_ERR_PANIC the stream is failed: ue_stream_next and ue_stream_ledger return UE_ERR_STATE, and ue_stream_close still closes it. Read-only is the caller's obligation. Page protection (a write faults) is best effort: by default only columns of 1 MiB or more on Linux are protected, and a refusal is ignored. With UE_PROTECT_REQUIRED every RAW, DAT and AEDAT4 view is protected, and a chunk the kernel refuses to protect returns UE_ERR_UNSUPPORTED and stays pending: the next call retries and returns that chunk. HDF5 views point into the decoder's own chunk storage, which is never protected (ue_stream_open refuses UE_PROTECT_REQUIRED for HDF5).
#[no_mangle]
pub unsafe extern "C" fn ue_stream_next(stream: ue_stream, view: *mut ue_columns) -> i32 {
    guard(|| {
        let view = out(view, "view")?;
        with(stream.id, "ue_stream", |o| {
            let Obj::Stream(s) = o else { unreachable!() };
            match s.next()? {
                Some(c) => {
                    *view = c;
                    Ok(UE_OK)
                }
                None => {
                    *view = ue_columns { t: std::ptr::null(), x: std::ptr::null(), y: std::ptr::null(), p: std::ptr::null(), len: 0 };
                    Ok(UE_END)
                }
            }
        })
    })
}

/// Snapshots the stream's loss ledger (what was read so far; final after UE_END) into a new ue_ledger; any thread.
#[no_mangle]
pub unsafe extern "C" fn ue_stream_ledger(stream: ue_stream, ledger: *mut ue_ledger) -> i32 {
    guard(|| {
        let ledger = out(ledger, "ledger")?;
        let l = with(stream.id, "ue_stream", |o| {
            let Obj::Stream(s) = o else { unreachable!() };
            s.usable()?;
            Ok(s.current_ledger())
        })?;
        ledger.id = ledger_handle(l);
        Ok(UE_OK)
    })
}

/// Closes a stream and frees its storage; views from it become invalid. UE_ERR_IO, with the stream still open, when the kernel refuses to make its storage writable again; a closed or unknown handle returns UE_ERR_HANDLE; any thread.
#[no_mangle]
pub extern "C" fn ue_stream_close(stream: ue_stream) -> i32 {
    guard(|| close(stream.id, "ue_stream"))
}

fn records(r: &Reader, f: unsafe extern "C" fn(*const ue_event, usize, *mut c_void) -> i32, ctx: *mut c_void) -> Result<(LossLedger, bool), Fail> {
    let stopped = std::cell::Cell::new(false);
    let mut sink = unievent_core::AosBatch::new(|ev: &[unievent_core::EventCD]| {
        if !stopped.get() && unsafe { f(ev.as_ptr().cast(), ev.len(), ctx) } != 0 {
            stopped.set(true);
        }
    });
    let ledger = match (r.kind, r.input) {
        (Kind::Raw, Input::Path) => {
            let mut rd = RawReader::open_with(&r.path, r.tb).map_err(format_error)?.with_chunk_size(r.chunk_bytes);
            while !stopped.get() && rd.next_chunk(&mut sink).map_err(format_error)? {}
            rd.ledger()
        }
        (Kind::Raw, Input::Memory(m)) => {
            let mut rd = RawReader::new(m.cursor(), r.tb).map_err(format_error)?.with_chunk_size(r.chunk_bytes);
            while !stopped.get() && rd.next_chunk(&mut sink).map_err(format_error)? {}
            rd.ledger()
        }
        (Kind::Dat, Input::Path) => {
            let mut rd = DatReader::open(&r.path).map_err(format_error)?.with_chunk_size(r.chunk_bytes);
            while !stopped.get() && rd.next_chunk(&mut sink).map_err(format_error)? {}
            rd.ledger()
        }
        (Kind::Dat, Input::Memory(m)) => {
            let mut rd = DatReader::new(m.cursor()).map_err(format_error)?.with_chunk_size(r.chunk_bytes);
            while !stopped.get() && rd.next_chunk(&mut sink).map_err(format_error)? {}
            rd.ledger()
        }
        (Kind::Aedat4, Input::Path) => aedat_records(Aedat4Reader::open(&r.path).map_err(format_error)?, r.req.stream.as_deref(), &mut sink, &stopped)?,
        (Kind::Aedat4, Input::Memory(m)) => aedat_records(Aedat4Reader::new(m.cursor()).map_err(format_error)?, r.req.stream.as_deref(), &mut sink, &stopped)?,
        (Kind::Hdf5, Input::Path) => hdf5_records(Hdf5Reader::open(&r.path).map_err(format_error)?, &mut sink, &stopped),
        (Kind::Hdf5, Input::Memory(m)) => hdf5_records(Hdf5Reader::new(m.cursor()).map_err(format_error)?, &mut sink, &stopped),
        (k, Input::Path) => {
            let ledger = unievent_open::decode_all(&r.path, &r.req, r.tb, &mut sink)?.ledger;
            if stopped.get() {
                return Err(Fail(UE_ERR_UNSUPPORTED, format!("a {} recording cannot stop a ue_stream_records pass early: f was not called again, but the decoder read to the end", k.name())));
            }
            ledger
        }
        (k, _) => return Err(Fail(UE_ERR_UNSUPPORTED, format!("a {} recording opens from memory only by path", k.name()))),
    };
    sink.flush();
    Ok((ledger, stopped.get()))
}

/// One pass calling f with each batch of decoded events (OpenEB EventCD records, valid during the call); UE_OK after the last event; UE_END when f returned nonzero to stop, which stops the decoder after its current chunk for RAW, DAT, AEDAT4 and HDF5 ECF input. MCAP, dataset and registered inputs cannot stop early: after f returns nonzero it is not called again, the decoder reads to the end, and the call returns UE_ERR_UNSUPPORTED with no ledger; *ledger may be NULL; any thread. f must return normally: a C++ exception, longjmp or thread exit out of f is undefined behaviour.
#[no_mangle]
pub unsafe extern "C" fn ue_stream_records(reader: ue_reader, f: ue_records_fn, ctx: *mut c_void, ledger: *mut ue_ledger) -> i32 {
    guard(|| {
        let f = f.ok_or_else(|| argument("f is NULL"))?;
        let (r, _active) = with(reader.id, "ue_reader", |o| {
            let Obj::Reader(r) = o else { unreachable!() };
            let active = Active::enter(&r.active);
            Ok((r.clone(), active))
        })?;
        let (l, stopped) = records(&r, f, ctx)?;
        if let Some(out) = ledger.as_mut() {
            out.id = ledger_handle(l);
        }
        Ok(if stopped { UE_END } else { UE_OK })
    })
}

/// Decodes the whole recording into new storage owned by *events, read-only by obligation and write-protected as for ue_stream_next (UE_ERR_UNSUPPORTED when UE_PROTECT_REQUIRED cannot be met); any thread.
#[no_mangle]
pub unsafe extern "C" fn ue_read(reader: ue_reader, events: *mut ue_events) -> i32 {
    guard(|| {
        let events = out(events, "events")?;
        let (batch, ledger, protect) = with(reader.id, "ue_reader", |o| {
            let Obj::Reader(r) = o else { unreachable!() };
            whole(r, r.tb).map(|(b, l, _)| (b, l, r.protect))
        })?;
        let mut store = Store::new(batch, protect);
        store.seal()?;
        events.id = insert(Obj::Events(Events { store, ledger }));
        Ok(UE_OK)
    })
}

/// Fills *view with read-only column pointers into the events' storage (no copy), valid until ue_events_free; any thread.
#[no_mangle]
pub unsafe extern "C" fn ue_events_columns(events: ue_events, view: *mut ue_columns) -> i32 {
    guard(|| {
        let view = out(view, "view")?;
        with(events.id, "ue_events", |o| {
            let Obj::Events(e) = o else { unreachable!() };
            *view = e.store.view(0, e.store.batch.len());
            Ok(UE_OK)
        })
    })
}

/// The geometry of the events: the file's, or the largest its format can address when it declares none; any thread.
#[no_mangle]
pub unsafe extern "C" fn ue_events_geometry(events: ue_events, width: *mut u16, height: *mut u16) -> i32 {
    guard(|| {
        let (width, height) = (out(width, "width")?, out(height, "height")?);
        with(events.id, "ue_events", |o| {
            let Obj::Events(e) = o else { unreachable!() };
            (*width, *height) = (e.store.batch.geometry.width, e.store.batch.geometry.height);
            Ok(UE_OK)
        })
    })
}

/// Snapshots the whole read's loss ledger into a new ue_ledger; any thread.
#[no_mangle]
pub unsafe extern "C" fn ue_events_ledger(events: ue_events, ledger: *mut ue_ledger) -> i32 {
    guard(|| {
        let ledger = out(ledger, "ledger")?;
        let l = with(events.id, "ue_events", |o| {
            let Obj::Events(e) = o else { unreachable!() };
            Ok(e.ledger.clone())
        })?;
        ledger.id = ledger_handle(l);
        Ok(UE_OK)
    })
}

/// Frees events and their storage; views of them become invalid. UE_ERR_IO, with the events still held, when the kernel refuses to make their storage writable again; a freed or unknown handle returns UE_ERR_HANDLE; any thread.
#[no_mangle]
pub extern "C" fn ue_events_free(events: ue_events) -> i32 {
    guard(|| close(events.id, "ue_events"))
}

/// Fills *summary with the ledger's record and anomaly counts, events lost (lo, and hi when bounded) and whether it is clean; any thread.
#[no_mangle]
pub unsafe extern "C" fn ue_ledger_get_summary(ledger: ue_ledger, summary: *mut ue_ledger_summary) -> i32 {
    guard(|| {
        let summary = out(summary, "summary")?;
        with(ledger.id, "ue_ledger", |o| {
            let Obj::Ledger(l) = o else { unreachable!() };
            let lost = l.ledger.events_lost();
            *summary = ue_ledger_summary {
                records: l.records.len() as u64,
                anomalies: l.ledger.anomalies().len() as u64,
                events_lost_lo: lost.lo(),
                events_lost_hi: lost.hi().unwrap_or(0),
                events_lost_bounded: lost.hi().is_some() as u8,
                clean: l.ledger.is_clean() as u8,
            };
            Ok(UE_OK)
        })
    })
}

/// Sets *json to the ledger as JSON (the Rust and Python ledger's to_json text), valid until ue_ledger_free; *len may be NULL; any thread.
#[no_mangle]
pub unsafe extern "C" fn ue_ledger_json(ledger: ue_ledger, json: *mut *const c_char, len: *mut usize) -> i32 {
    guard(|| {
        let json = out(json, "json")?;
        with(ledger.id, "ue_ledger", |o| {
            let Obj::Ledger(l) = o else { unreachable!() };
            *json = l.json.as_ptr();
            if let Some(len) = len.as_mut() {
                *len = l.json.as_bytes().len();
            }
            Ok(UE_OK)
        })
    })
}

/// Fills *record with loss record `index` (0 .. summary.records - 1); UE_ERR_ARGUMENT past the end; any thread.
#[no_mangle]
pub unsafe extern "C" fn ue_ledger_record(ledger: ue_ledger, index: usize, record: *mut ue_loss_record) -> i32 {
    guard(|| {
        let record = out(record, "record")?;
        with(ledger.id, "ue_ledger", |o| {
            let Obj::Ledger(l) = o else { unreachable!() };
            let r = l.records.get(index).ok_or_else(|| argument(format!("record {index} of {}", l.records.len())))?;
            *record = ue_loss_record {
                stage: name_field(format!("{:?}", r.stage)),
                cause: name_field(format!("{:?}", r.cause)),
                frames: r.frames,
                packets: r.packets,
                words: r.words,
                bytes: r.bytes,
                events_lo: r.events.lo(),
                events_hi: r.events.hi().unwrap_or(0),
                events_bounded: r.events.hi().is_some() as u8,
                has_offset: r.first_offset.is_some() as u8,
                first_offset: r.first_offset.unwrap_or(0),
            };
            Ok(UE_OK)
        })
    })
}

/// Frees a ledger snapshot. A freed or unknown handle returns UE_ERR_HANDLE; any thread.
#[no_mangle]
pub extern "C" fn ue_ledger_free(ledger: ue_ledger) -> i32 {
    guard(|| close(ledger.id, "ue_ledger"))
}

/// Writes the names of every registered writer, comma-separated and NUL-terminated, into buf; *needed gets the size; UE_ERR_ARGUMENT when cap is short; any thread.
#[no_mangle]
pub unsafe extern "C" fn ue_writers(buf: *mut c_char, cap: usize, needed: *mut usize) -> i32 {
    guard(|| {
        let names = unievent_open::registry::writers().into_iter().map(|e| e.format.name).collect::<Vec<_>>().join(",");
        if let Some(n) = needed.as_mut() {
            *n = names.len() + 1;
        }
        if buf.is_null() || cap < names.len() + 1 {
            return Err(argument(format!("buf holds {cap} bytes; the writer list needs {}", names.len() + 1)));
        }
        std::ptr::copy_nonoverlapping(names.as_ptr(), buf.cast::<u8>(), names.len());
        *buf.add(names.len()) = 0;
        Ok(UE_OK)
    })
}

static PART: AtomicU64 = AtomicU64::new(0);

struct Part(Option<String>);

impl Drop for Part {
    fn drop(&mut self) {
        if let Some(p) = self.0.take() {
            let _ = std::fs::remove_file(p);
        }
    }
}

fn place(path: &str, f: impl FnOnce(&str) -> Result<u64, Fail>) -> Result<u64, Fail> {
    let mut part = Part(None);
    for _ in 0..64 {
        let tmp = format!("{path}.ue-part-{}-{}", std::process::id(), PART.fetch_add(1, Ordering::Relaxed));
        match std::fs::OpenOptions::new().write(true).create_new(true).open(&tmp) {
            Ok(_) => {
                part.0 = Some(tmp);
                break;
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e.into()),
        }
    }
    let Some(tmp) = part.0.clone() else { return Err(Fail(UE_ERR_IO, format!("no free part file name beside {path}"))) };
    let n = f(&tmp)?;
    std::fs::rename(&tmp, path)?;
    part.0 = None;
    Ok(n)
}

/// Writes events to path with a registered writer named by format, or picked by path's extension when format is NULL; input_loss_ledger (JSON, may be NULL) is kept in the file's header; any thread.
#[no_mangle]
pub unsafe extern "C" fn ue_write(events: *const ue_columns, width: u16, height: u16, path: *const c_char, format: *const c_char, input_loss_ledger: *const c_char, bytes_written: *mut u64) -> i32 {
    guard(|| {
        let c = events.as_ref().ok_or_else(|| argument("events is NULL"))?;
        let path = text(path, "path")?;
        let format = optional(format, "format")?;
        let loss = optional(input_loss_ledger, "input_loss_ledger")?;
        if c.len > 0 && (c.t.is_null() || c.x.is_null() || c.y.is_null() || c.p.is_null()) {
            return Err(argument("a column pointer is NULL"));
        }
        let (t, x, y, p) = if c.len == 0 {
            (&[][..], &[][..], &[][..], &[][..])
        } else {
            (std::slice::from_raw_parts(c.t, c.len), std::slice::from_raw_parts(c.x, c.len), std::slice::from_raw_parts(c.y, c.len), std::slice::from_raw_parts(c.p, c.len))
        };
        let w = if width == 0 { x.iter().max().map_or(1, |&v| v.saturating_add(1)) } else { width };
        let h = if height == 0 { y.iter().max().map_or(1, |&v| v.saturating_add(1)) } else { height };
        let writer = unievent_open::registry::writer_for_option(format, path, "the format argument")?;
        if loss.is_some() && !writer.writer.carries_header() {
            return Err(Fail(UE_ERR_LOSS, format!("a {} file has no room for input_loss_ledger", writer.format.name)));
        }
        let header: Vec<(String, String)> = loss.map(|l| ("input_loss_ledger".to_string(), l.to_string())).into_iter().collect();
        let slice = EventSlice { x, y, t, p, geometry: Geometry::new(w, h) };
        let n = place(path, |tmp| Ok(writer.writer.write(tmp, &slice, &header)?))?;
        if let Some(b) = bytes_written.as_mut() {
            *b = n;
        }
        Ok(UE_OK)
    })
}

#[derive(Default)]
struct Convert {
    cols: unievent_open::Columns,
    dropped: u64,
}

impl Sink for Convert {
    fn cd_vector(&mut self, x0: u16, y: u16, p: u8, t: Timestamp, m: u32) { self.cols.cd_vector(x0, y, p, t, m) }
    fn cd(&mut self, x: u16, y: u16, p: u8, t: Timestamp) { self.cols.cd(x, y, p, t) }
    fn cd_columns(&mut self, x: &[u16], y: &[u16], p: &[u8], t: &[Timestamp]) { self.cols.cd_columns(x, y, p, t) }
    fn reserve_events(&mut self, n: usize) { self.cols.reserve_events(n) }
    fn trigger(&mut self, _: Timestamp, _: u8, _: bool) { self.dropped += 1 }
    fn others(&mut self, _: Timestamp, _: u16, _: u32) { self.dropped += 1 }
    fn clock_epoch(&mut self, _: ClockEpoch, _: Timestamp) {}
    fn flush(&mut self) {}
}

/// Converts any readable file to any registered writer (format NULL: by output extension), as `event_vision_sdk convert` does; a lossy input needs allow_loss; the output keeps the input's input_loss_ledger chain with the input's ledger as its last entry; *ledger (may be NULL) gets the input's ledger; any thread. An input whose ledger declares Capture/Unknown is converted without allow_loss and returns UE_PARTIAL, not an error, with the witness in ue_last_error.
#[no_mangle]
pub unsafe extern "C" fn ue_convert(input: *const c_char, output: *const c_char, format: *const c_char, allow_loss: i32, ledger: *mut ue_ledger) -> i32 {
    guard(|| {
        let (input, output, format) = (text(input, "input")?, text(output, "output")?, optional(format, "format")?);
        let writer = unievent_open::registry::writer_for_option(format, output, "the format argument")?;
        let mut sink = Convert::default();
        let mut opened = unievent_open::decode_all(input, &Request::default(), TimeBase::Absolute, &mut sink)?;
        if opened.time_unit != "us" {
            return Err(Fail(UE_ERR_UNSUPPORTED, format!("{} files are written from microseconds; this recording holds nanoseconds", writer.format.name)));
        }
        if sink.dropped > 0 {
            if allow_loss == 0 {
                return Err(Fail(UE_ERR_LOSS, format!("the input holds {} trigger and other non-CD records that a {} file cannot hold; pass allow_loss to convert without them", sink.dropped, writer.format.name)));
            }
            opened.ledger.record(unievent_evidence::Stage::Io, unievent_evidence::Cause::UnsupportedEventClass, 0, 0, unievent_core::count::Count::exact(unievent_core::Unit::Events, sink.dropped), None);
        }
        let mut header = vec![("converted_from".to_string(), input.to_string())];
        if unievent_open::loss_chain::damaged(&opened.ledger) && allow_loss == 0 {
            return Err(Fail(UE_ERR_LOSS, format!("the input's loss ledger records lost or damaged data ({}); pass allow_loss to convert it, with that ledger kept as input_loss_ledger", opened.ledger.to_json())));
        }
        if let Some(chain) = unievent_open::loss_chain::extend(unievent_open::loss_chain::find(&opened.header), Some(&opened.ledger)).map_err(format_error)? {
            if !writer.writer.carries_header() {
                return Err(Fail(UE_ERR_LOSS, format!("the input's loss ledger records lost, damaged or unproven data and a {} file has no room to keep it", writer.format.name)));
            }
            header.push((unievent_open::loss_chain::KEY.into(), chain));
        }
        let uncertain = unievent_open::loss_chain::declares_uncertain(&opened.ledger).then(|| format!("the input declares that its capture cannot be proven complete (witness: Capture/Unknown); the output was written and keeps that witness as the last entry of input_loss_ledger; ledger={}", opened.ledger.to_json()));
        let c = &sink.cols;
        let (w, h) = opened.geometry.unwrap_or_else(|| (c.x.iter().max().map_or(1, |&v| v.saturating_add(1)), c.y.iter().max().map_or(1, |&v| v.saturating_add(1))));
        let slice = EventSlice { x: &c.x, y: &c.y, t: &c.t, p: &c.p, geometry: Geometry::new(w, h) };
        place(output, |tmp| Ok(writer.writer.write(tmp, &slice, &header)?))?;
        if let Some(l) = ledger.as_mut() {
            l.id = ledger_handle(opened.ledger);
        }
        Ok(uncertain.map_or(UE_OK, |witness| remember(UE_PARTIAL, &witness)))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ledger_renders_a_dropped_csv_column() {
        let dir = std::env::temp_dir().join(format!("ue_c_drop_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("dnd21_like.txt");
        std::fs::write(&path, "timestamp x y polarity label\n1000 0 0 1 1\n1004 345 259 0 0\n1004 12 200 1 1\n1010 100 5 0 0\n1015 300 100 1 0\n").unwrap();
        let req = Request { geometry: Some((346, 260)), drop_columns: Some(vec!["label".into()]), ..Request::default() };
        let mut sink = Convert::default();
        let opened = unievent_open::decode_all(path.to_str().unwrap(), &req, TimeBase::Absolute, &mut sink).unwrap();
        let handle = ue_ledger { id: ledger_handle(opened.ledger) };
        let mut summary = ue_ledger_summary::default();
        assert_eq!(unsafe { ue_ledger_get_summary(handle, &mut summary) }, UE_OK);
        let mut causes = Vec::new();
        for i in 0..summary.records as usize {
            let mut r = std::mem::MaybeUninit::<ue_loss_record>::uninit();
            assert_eq!(unsafe { ue_ledger_record(handle, i, r.as_mut_ptr()) }, UE_OK);
            let r = unsafe { r.assume_init() };
            let text = |f: &[c_char; 32]| unsafe { CStr::from_ptr(f.as_ptr()) }.to_str().unwrap().to_string();
            causes.push((text(&r.stage), text(&r.cause), r.words, r.bytes, r.events_lo, r.events_hi, r.events_bounded));
        }
        assert!(causes.contains(&("Decode".into(), "DroppedColumn".into(), 5, 5, 0, 0, 1)), "C_RENDERS_DROPPED_COLUMN: {causes:?}");
        let mut json: *const c_char = std::ptr::null();
        assert_eq!(unsafe { ue_ledger_json(handle, &mut json, std::ptr::null_mut()) }, UE_OK);
        let json = unsafe { CStr::from_ptr(json) }.to_str().unwrap().to_string();
        assert!(json.contains("\"cause\":\"DroppedColumn\"") && json.contains("\"anomalies\":[{\"stage\":\"Decode\",\"name\":\"time_unit_assumed_us\",\"count\":5}]"), "{json}");
        println!("C summary: records={} anomalies={} clean={}\nC records: {causes:?}\nC json: {json}", summary.records, summary.anomalies, summary.clean);
        assert_eq!(ue_ledger_free(handle), UE_OK);
        std::fs::remove_dir_all(dir).unwrap();
    }
}
