use crate::{Kind, OpenError, Opened, Request};
use std::sync::{Arc, OnceLock, RwLock};
use unievent_core::{Geometry, Sink};
use unievent_evt::TimeBase;
pub use unievent_stream::EventSlice;

#[derive(Clone, Debug, Default)]
pub struct Format {
    pub name: String,
    pub aliases: Vec<String>,
    pub extensions: Vec<String>,
    pub magic: Vec<Vec<u8>>,
    pub description: String,
}

impl Format {
    pub fn new(name: &str) -> Self { Format { name: name.to_ascii_lowercase(), ..Format::default() } }
    pub fn aliases(mut self, a: &[&str]) -> Self { self.aliases = a.iter().map(|s| s.to_ascii_lowercase()).collect(); self }
    pub fn extensions(mut self, e: &[&str]) -> Self { self.extensions = e.iter().map(|s| s.trim_start_matches('.').to_ascii_lowercase()).collect(); self }
    pub fn magic(mut self, m: &[&[u8]]) -> Self { self.magic = m.iter().map(|b| b.to_vec()).collect(); self }
    pub fn describe(mut self, d: &str) -> Self { self.description = d.into(); self }
    pub fn answers_to(&self, name: &str) -> bool {
        let n = name.to_ascii_lowercase();
        self.name == n || self.aliases.contains(&n)
    }
    pub fn matches_magic(&self, head: &[u8]) -> bool { self.magic.iter().any(|m| !m.is_empty() && head.starts_with(m)) }
    pub fn matches_extension(&self, path: &str) -> bool {
        let p = path.to_ascii_lowercase();
        self.extensions.iter().any(|e| p.ends_with(&format!(".{e}")))
    }
}

pub trait FormatReader: Send + Sync {
    fn decode(&self, path: &str, req: &Request, time_base: TimeBase, sink: &mut dyn Sink) -> Result<Opened, OpenError>;
    fn runs_command(&self) -> bool { false }
}

pub trait EventStreamWriter: Send {
    fn push(&mut self, events: &EventSlice<'_>) -> Result<(), OpenError>;
    fn finish(self: Box<Self>) -> Result<u64, OpenError>;
}

pub trait FormatWriter: Send + Sync {
    fn write(&self, path: &str, events: &EventSlice<'_>, header: &[(String, String)]) -> Result<u64, OpenError>;
    fn carries_header(&self) -> bool { true }
    fn stream(&self, _path: &str, _geometry: Geometry, _header: &[(String, String)]) -> Result<Option<Box<dyn EventStreamWriter>>, OpenError> { Ok(None) }
}

#[derive(Clone)]
pub struct ReaderEntry {
    pub format: Format,
    pub kind: Kind,
    pub reader: Option<Arc<dyn FormatReader>>,
}

#[derive(Clone)]
pub struct WriterEntry {
    pub format: Format,
    pub writer: Arc<dyn FormatWriter>,
}

#[derive(Default)]
struct Registry {
    readers: Vec<ReaderEntry>,
    writers: Vec<WriterEntry>,
    builtin: (usize, usize),
}

fn registry() -> &'static RwLock<Registry> {
    static R: OnceLock<RwLock<Registry>> = OnceLock::new();
    R.get_or_init(|| {
        let mut r = Registry::default();
        crate::builtin::register(&mut |e| r.readers.push(e), &mut |e| r.writers.push(e));
        r.builtin = (r.readers.len(), r.writers.len());
        crate::external::load(&mut r.readers, &mut r.writers);
        RwLock::new(r)
    })
}

fn taken(name: &str, entries: impl Iterator<Item = Format>) -> Option<String> {
    entries.into_iter().find(|f| f.answers_to(name)).map(|f| f.name)
}

pub(crate) fn builtin_claim(f: &Format, readers: &[ReaderEntry], writers: &[WriterEntry]) -> Option<String> {
    let builtin = || readers.iter().map(|e| &e.format).chain(writers.iter().map(|e| &e.format));
    for m in f.magic.iter().filter(|m| !m.is_empty()) {
        if matches!(m[0], b'%' | b'#') || matches!(m.as_slice(), [0x00 | 0x0C | 0x0E] | [0x00 | 0x0C | 0x0E, 8, ..]) {
            return Some(format!("magic {m:?} can open a RAW, DAT, AEDAT or text header"));
        }
        if let Some(b) = builtin().find(|b| b.magic.iter().any(|bm| !bm.is_empty() && (bm.starts_with(m) || m.starts_with(bm)))) {
            return Some(format!("magic {m:?} overlaps the built-in {} magic", b.name));
        }
    }
    f.extensions.iter().find_map(|x| builtin().find(|b| b.extensions.contains(x)).map(|b| format!("extension .{x} belongs to the built-in {}", b.name)))
}

fn claim_check(f: &Format, r: &Registry) -> Result<(), OpenError> {
    match builtin_claim(f, &r.readers[..r.builtin.0], &r.writers[..r.builtin.1]) {
        Some(why) => Err(format!("format '{}' cannot be registered: {why}; built-in detection always wins", f.name).into()),
        None => Ok(()),
    }
}

pub fn register_reader(format: Format, reader: Arc<dyn FormatReader>) -> Result<(), OpenError> {
    if format.name.is_empty() { return Err("a format needs a name".into()); }
    let mut r = registry().write().unwrap_or_else(|e| e.into_inner());
    for n in std::iter::once(&format.name).chain(&format.aliases) {
        if taken(n, r.readers.iter().map(|e| e.format.clone())).is_some() {
            return Err(format!("format name '{n}' is already registered").into());
        }
    }
    claim_check(&format, &r)?;
    r.readers.push(ReaderEntry { format, kind: Kind::Registered, reader: Some(reader) });
    Ok(())
}

pub fn register_writer(format: Format, writer: Arc<dyn FormatWriter>) -> Result<(), OpenError> {
    if format.name.is_empty() { return Err("a format needs a name".into()); }
    let mut r = registry().write().unwrap_or_else(|e| e.into_inner());
    for n in std::iter::once(&format.name).chain(&format.aliases) {
        if taken(n, r.writers.iter().map(|e| e.format.clone())).is_some() {
            return Err(format!("writer name '{n}' is already registered").into());
        }
    }
    claim_check(&format, &r)?;
    r.writers.push(WriterEntry { format, writer });
    Ok(())
}

fn with<R>(f: impl FnOnce(&Registry) -> R) -> R { f(&registry().read().unwrap_or_else(|e| e.into_inner())) }

pub fn readers() -> Vec<ReaderEntry> { with(|r| r.readers.clone()) }
pub fn writers() -> Vec<WriterEntry> { with(|r| r.writers.clone()) }

pub(crate) fn registered() -> Vec<ReaderEntry> { with(|r| r.readers.iter().filter(|e| e.kind == Kind::Registered).cloned().collect()) }

pub fn registered_reader(name: &str) -> Option<ReaderEntry> {
    with(|r| r.readers.iter().find(|e| e.kind == Kind::Registered && e.format.answers_to(name)).cloned())
}

pub(crate) fn builtin_kind(name: &str) -> Option<Kind> {
    with(|r| r.readers.iter().find(|e| e.kind != Kind::Registered && e.format.answers_to(name)).map(|e| e.kind))
}

pub fn writer_for(name: Option<&str>, path: &str) -> Result<WriterEntry, OpenError> { writer_for_option(name, path, "--to") }

pub fn writer_for_option(name: Option<&str>, path: &str, option: &str) -> Result<WriterEntry, OpenError> {
    let all = writers();
    let names = || all.iter().map(|e| e.format.name.clone()).collect::<Vec<_>>().join(", ");
    match name {
        Some(n) => all.iter().find(|e| e.format.answers_to(n)).cloned().ok_or_else(|| format!("no writer named '{n}'; writers: {}", names()).into()),
        None => {
            let hits: Vec<&WriterEntry> = all.iter().filter(|e| e.format.matches_extension(path)).collect();
            match hits.as_slice() {
                [one] => Ok((*one).clone()),
                [] if path.to_ascii_lowercase().ends_with(".raw") => Err(format!("the output name {path} is a .raw file, which EVT2, EVT21 and EVT3 all use; name one with {option} (evt2, evt21, evt3)").into()),
                [] => Err(format!("the output name {path} carries no writer's extension; name one with {option} ({})", names()).into()),
                many => Err(format!("the output name {path} fits several writers ({}); name one with {option}", many.iter().map(|e| e.format.name.as_str()).collect::<Vec<_>>().join(", ")).into()),
            }
        }
    }
}

fn by_magic(builtin: bool, head: &[u8]) -> Option<ReaderEntry> {
    with(|r| {
        let s = if builtin { &r.readers[..r.builtin.0] } else { &r.readers[r.builtin.0..] };
        s.iter().find(|e| e.kind == Kind::Registered && e.format.matches_magic(head)).cloned()
    })
}

pub(crate) fn magic_len() -> usize {
    with(|r| r.readers.iter().flat_map(|e| e.format.magic.iter().map(Vec::len)).max().unwrap_or(0).max(16))
}

pub(crate) fn head(path: &str) -> Result<Vec<u8>, OpenError> {
    let mut head = Vec::new();
    std::io::Read::read_to_end(&mut std::io::Read::take(std::fs::File::open(path)?, magic_len() as u64), &mut head)?;
    Ok(head)
}

pub(crate) fn builtin_by_magic(head: &[u8]) -> Option<ReaderEntry> { by_magic(true, head) }
pub(crate) fn plugin_by_magic(head: &[u8]) -> Option<ReaderEntry> { by_magic(false, head) }
pub(crate) fn by_extension(path: &str) -> Option<ReaderEntry> {
    with(|r| r.readers.iter().find(|e| e.kind == Kind::Registered && e.format.matches_extension(path)).cloned())
}

pub(crate) fn resolve(path: &str, format: Option<&str>) -> Result<ReaderEntry, OpenError> {
    let found = match format {
        Some(f) => registered_reader(f),
        None => {
            if let Some(e) = crate::sources::generated(path) { return Ok(e); }
            let head = head(path)?;
            builtin_by_magic(&head).or_else(|| plugin_by_magic(&head)).or_else(|| by_extension(&crate::name_of(path)))
        }
    };
    found.ok_or_else(|| format!("{path} matches no registered reader").into())
}

pub(crate) struct DynSink<'a, S: Sink + ?Sized>(pub &'a mut S);

impl<S: Sink + ?Sized> Sink for DynSink<'_, S> {
    fn cd_vector(&mut self, x0: u16, y: u16, p: u8, t: i64, mask: u32) { self.0.cd_vector(x0, y, p, t, mask) }
    fn cd(&mut self, x: u16, y: u16, p: u8, t: i64) { self.0.cd(x, y, p, t) }
    fn cd_columns(&mut self, xs: &[u16], ys: &[u16], ps: &[u8], ts: &[i64]) { self.0.cd_columns(xs, ys, ps, ts) }
    fn reserve_events(&mut self, n: usize) { self.0.reserve_events(n) }
    fn trigger(&mut self, t: i64, id: u8, value: bool) { self.0.trigger(t, id, value) }
    fn others(&mut self, t: i64, subtype: u16, payload: u32) { self.0.others(t, subtype, payload) }
    fn clock_epoch(&mut self, epoch: unievent_core::ClockEpoch, t: i64) { self.0.clock_epoch(epoch, t) }
    fn flush(&mut self) { self.0.flush() }
}

#[allow(clippy::too_many_arguments)]
pub fn deliver(path: &str, format: &str, geometry: (u16, u16), header: Vec<(String, String)>, x: &[i64], y: &[i64], p: &[i64], t: &[i64], sink: &mut dyn Sink) -> Result<Opened, OpenError> {
    if [y.len(), p.len(), t.len()].iter().any(|&n| n != x.len()) {
        return Err("event columns x, y, p and t must have one length".into());
    }
    let mut cols = crate::common::Columns::with_capacity(t.len());
    for i in 0..t.len() {
        cols.push(i, x[i], y[i], p[i], t[i], geometry)?;
    }
    cols.deliver(path, format, geometry, header, sink)
}
