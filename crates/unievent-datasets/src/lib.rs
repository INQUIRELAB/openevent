//! Dataset event lists through one checked opener. Coordinates are stored coordinates, never flipped, except AEDAT2 DVS128,
//! which follows jAER and libcaer unless `convention="raw"` asks for the stored bits.
//! Timestamps are integer microseconds; ROS readers keep integer nanoseconds on request (`timestamp_unit`).
//! Conversions that would discard precision are refused.
//! See `docs/src/guides/dataset-files.md` for the supported subset of each container.
use std::path::Path;
use unievent_core::{Geometry, Sink};
use unievent_evidence::{AcquisitionId, Cause, LossLedger, Stage};
use unievent_core::count::{Count, Unit};
use unievent_stream::EventBatch;

mod aedat;
mod atis;
mod es;
mod parquet_ev;
mod numpy;
mod hdf5;
mod hdf5_plain;
mod h5cols;
pub use h5cols::{set_column_provider,ColumnProvider};
mod ros;
pub use ros::ros2_event_array;
mod sqlite;
pub mod registry;

pub type Result<T> = std::result::Result<T, String>;

pub fn hdf5_lock() -> std::sync::MutexGuard<'static, ()> { hdf5::lock() }

pub const LIBRARY_PATH_TRUST: &str = "on Windows, a library named by absolute path loads its dependencies from its own directory first, so that directory is trusted as much as the library";

/// # Safety
/// The library's initialisers run on load, as for [`libloading::Library::new`].
pub unsafe fn load_library(name: impl AsRef<std::ffi::OsStr>) -> std::result::Result<libloading::Library, libloading::Error> {
    #[cfg(windows)]
    if Path::new(name.as_ref()).is_absolute() {
        use libloading::os::windows::{Library, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR};
        return unsafe { Library::load_with_flags(name, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS) }.map(Into::into);
    }
    unsafe { libloading::Library::new(name) }
}

/// No address encoding is guessed for AEDAT2: its header must identify a chip, or the caller must.
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct Options {
    pub format: Option<String>,
    pub geometry: Option<(u16, u16)>,
    /// AEDAT2: `dvs128` or `davis`.
    pub chip: Option<String>,
    pub convention: Option<String>,
    /// Plain NumPy Nx4 arrays: permutation of `xytp`.
    pub columns: Option<String>,
    /// NPZ array name, HDF5 event group/dataset, or ROS topic. Multiple candidates require this.
    pub stream: Option<String>,
    /// NumPy timestamp unit: `us` (default), `ns`, or `s`; `ms` for float columns whose value times 1000 is an integer to within 1e-6.
    pub time_unit: Option<String>,
    /// Recording timestamp unit: `us` (default) or `ns`. Only ROS readers and MVSEC HDF5 accept `ns`; it keeps every stored value.
    pub timestamp_unit: Option<String>,
    pub max_events: Option<u64>,
    pub drop_columns: Option<Vec<String>>,
    /// Refuse a file holding an event outside the geometry; by default such events are dropped and counted on the ledger.
    #[serde(default)]
    pub strict_geometry: bool,
}

#[derive(Clone, Debug)]
pub struct Recording {
    pub events: EventBatch,
    pub ledger: LossLedger,
    pub format: String,
    pub header: Vec<(String, String)>,
    pub file_size: u64,
    /// `us` or `ns`; also the `dataset.time_unit` header and the clock epoch rate.
    pub time_unit: &'static str,
    /// Events whose time is earlier than the event before them.
    pub time_regressions: u64,
}

/// Opens a dataset file. Headerless `.bin` is never sniffed: pass `format="atis"` and geometry,
/// or `format="nmnist"` / `"ncaltech101"` to opt into that dataset's geometry convention.
/// Invalid encodings and partial records return an error, never a shorter successful recording.
pub fn open(path: impl AsRef<Path>, options: Options) -> Result<Recording> { read(path.as_ref(), options, true) }

/// Format, geometry and header without decoding events where the container allows it (HDF5, AEDAT2).
/// The flag says whether `events` holds the complete decode, so a caller need not decode again.
pub fn probe(path: impl AsRef<Path>, options: Options) -> Result<(Recording, bool)> {
    let p=path.as_ref();
    if let Some(s)=aedat2_stream(p,options.clone())? {
        let mut header=s.b.header.clone();
        header.push(("dataset.time_unit".into(),"us".into()));
        let g=s.b.geometry.ok_or("missing geometry")?;
        return Ok((Recording {events:EventBatch::new(g),ledger:s.b.ledger.clone(),format:s.b.format.clone(),header,file_size:s.size,time_unit:"us",time_regressions:0},false));
    }
    let mut head=[0u8;8];
    let n=std::io::Read::read(&mut std::fs::File::open(p).map_err(|e|format!("{}: {e}",p.display()))?,&mut head).map_err(|e|e.to_string())?;
    let hdf5=match options.format.as_deref() {Some(f)=>f.eq_ignore_ascii_case("hdf5")||f.eq_ignore_ascii_case("h5"),None=>head[..n].starts_with(HDF5_MAGIC)};
    Ok((read(p, options, !hdf5)?, !hdf5))
}
const HDF5_MAGIC:&[u8]=&[0x89,0x48,0x44,0x46,0x0d,0x0a,0x1a,0x0a];

pub struct Aedat2Stream { file:std::io::BufReader<std::fs::File>, b:Builder, d:aedat::Aedat2, left:u64, size:u64, buf:Vec<u8> }

pub fn aedat2_stream(path: impl AsRef<Path>, options: Options) -> Result<Option<Aedat2Stream>> {
    use std::io::{Read,Seek};
    let p=path.as_ref();
    if options.drop_columns.is_some() || options.format.as_deref().is_some_and(|f|!matches!(f.to_ascii_lowercase().as_str(),"aedat2"|"aedat20")) {return Ok(None);}
    let mut file=std::fs::File::open(p).map_err(|e|format!("{}: {e}",p.display()))?;
    let meta=file.metadata().map_err(|e|e.to_string())?;
    let mut head=Vec::new();
    file.by_ref().take((1<<20)+(1<<16)+8).read_to_end(&mut head).map_err(|e|e.to_string())?;
    if !head.starts_with(b"#!AER-DAT2.0") {return Ok(None);}
    let mut b=Builder::new(&options,AcquisitionId::for_file(p,&meta)).map_err(|e|format!("{}: {e}",p.display()))?;
    if b.ns {return Err(format!("{}: timestamp_unit='ns' applies only to ROS readers and MVSEC HDF5, not \"aedat2\"",p.display()));}
    let (at,d)=aedat::Aedat2::head(&head,meta.len(),&options,&mut b).map_err(|e|format!("{}: {e}",p.display()))?;
    file.seek(std::io::SeekFrom::Start(at as u64)).map_err(|e|e.to_string())?;
    let left=(meta.len()-at as u64)/8*8;
    Ok(Some(Aedat2Stream {file:std::io::BufReader::with_capacity(1<<20,file),b,d,left,size:meta.len(),buf:Vec::new()}))
}

impl Aedat2Stream {
    pub fn geometry(&self) -> Option<Geometry> { self.b.geometry }
    pub fn file_size(&self) -> u64 { self.size }
    pub fn records_left(&self) -> u64 { self.left/8 }
    pub fn ledger(&self) -> LossLedger { self.b.ledger.clone() }
    /// Up to `n` more events as columns `(x, y, p, t)`, or `None` at the end of the records.
    pub fn next(&mut self, n: usize) -> Result<Option<(Vec<u16>,Vec<u16>,Vec<u8>,Vec<i64>)>> {
        use std::io::Read;
        if self.left==0 {return Ok(None);}
        let k=(n.max(1) as u64*8).min(self.left) as usize;
        self.buf.resize(k,0);
        self.file.read_exact(&mut self.buf).map_err(|e|e.to_string())?;
        self.left-=k as u64;
        self.d.records(&self.buf,&mut self.b)?;
        let b=&mut self.b;
        Ok(Some((std::mem::take(&mut b.x),std::mem::take(&mut b.y),std::mem::take(&mut b.p),std::mem::take(&mut b.t))))
    }
    /// The read's ledger and header once every record was handed out; `events` is empty.
    pub fn finish(mut self) -> Result<Recording> {
        self.d.end(&mut self.b);
        self.b.finish(self.size)
    }
}

pub struct Hdf5Stream { b:Builder, s:hdf5::EventListStream, size:u64 }

pub fn hdf5_stream(path: impl AsRef<Path>, options: Options) -> Result<Option<Hdf5Stream>> {
    let p=path.as_ref();
    if options.drop_columns.is_some() || options.format.as_deref().is_some_and(|f|!matches!(f.to_ascii_lowercase().as_str(),"hdf5"|"h5")) {return Ok(None);}
    let mut file=std::fs::File::open(p).map_err(|e|format!("{}: {e}",p.display()))?;
    let meta=file.metadata().map_err(|e|e.to_string())?;
    let mut head=[0u8;8];
    let n=std::io::Read::read(&mut file,&mut head).map_err(|e|e.to_string())?;
    if !head[..n].starts_with(HDF5_MAGIC) {return Ok(None);}
    let mut b=Builder::new(&options,AcquisitionId::for_file(p,&meta)).map_err(|e|format!("{}: {e}",p.display()))?;
    let mut slot=None;
    hdf5::read_stream(p,&options,&mut b,&mut slot).map_err(|e|format!("{}: {e}",p.display()))?;
    Ok(slot.map(|s|Hdf5Stream{b,s,size:meta.len()}))
}

impl Hdf5Stream {
    pub fn geometry(&self) -> Option<Geometry> { self.b.geometry }
    pub fn file_size(&self) -> u64 { self.size }
    pub fn records_left(&self) -> u64 { self.s.left() as u64 }
    pub fn ledger(&self) -> LossLedger { self.b.ledger.clone() }
    pub fn next(&mut self, n: usize) -> Result<Option<(Vec<u16>,Vec<u16>,Vec<u8>,Vec<i64>)>> { self.s.next(n) }
    pub fn span(&self, n: usize) -> usize { self.s.span(n) }
    pub fn next_into(&mut self, n: usize, spare: &mut unievent_core::CdSpare<'_>) -> Result<Option<usize>> { self.s.next_into(n, spare) }
    pub fn unit(&self) -> usize { self.s.unit() }
    pub fn records(&self) -> usize { self.s.len() }
    pub fn seek(&mut self, record: usize) -> Result<()> { self.s.seek(record) }
    pub fn time_index(&mut self) -> Result<Vec<[i64;4]>> { self.s.time_index() }
    pub fn prefix_index(&mut self) -> Result<Option<Vec<[i64;4]>>> { self.s.prefix_index() }
    pub fn locate(&mut self, ends: &[i64], dt: i64) -> Result<Option<Vec<(usize,usize,Option<i64>)>>> { self.s.locate(ends,dt) }
    pub fn finish(mut self) -> Result<Recording> {
        if let Some(n)=self.s.polarity_note() {self.b.note(n.into());}
        self.b.records=self.s.len() as u64-self.s.dropped();
        self.b.out_of_frame+=self.s.dropped();
        self.b.regressions+=self.s.regressions();
        self.b.last=self.s.last();
        self.b.finish(self.size)
    }
}

fn read(p: &Path, options: Options, events: bool) -> Result<Recording> {
    use std::io::Read;
    if options.drop_columns.is_some() {return Err("drop_columns names columns of a CSV/text file; dataset readers take none".into());}
    let mut file=std::fs::File::open(p).map_err(|e|format!("{}: {e}",p.display()))?;
    let meta=file.metadata().map_err(|e|e.to_string())?;
    let mut bytes=Vec::new();
    file.by_ref().take(16).read_to_end(&mut bytes).map_err(|e|e.to_string())?;
    if !bytes.starts_with(b"\x89HDF\r\n\x1a\n") && !bytes.starts_with(b"SQLite format 3\0") {file.read_to_end(&mut bytes).map_err(|e|e.to_string())?;}
    let acq = AcquisitionId::for_file(p, &meta);
    let mut r=decode(p, &bytes, &options, acq, events).map_err(|e| format!("{}: {e}", p.display()))?;
    r.file_size=meta.len();Ok(r)
}

fn decode(path: &Path, bytes: &[u8], o: &Options, acq: AcquisitionId, events: bool) -> Result<Recording> {
    let detected = if bytes.starts_with(b"#!AER-DAT2.0") { "aedat2" }
        else if bytes.starts_with(b"#!AER-DAT3.1") { "aedat3" }
        else if bytes.starts_with(b"\x93NUMPY") { "npy" }
        else if bytes.starts_with(b"PK\x03\x04") { "npz" }
        else if bytes.starts_with(b"\x89HDF\r\n\x1a\n") { "hdf5" }
        else if bytes.starts_with(b"#ROSBAG V2.0\n") { "rosbag" }
        else if bytes.starts_with(b"\x89MCAP0\r\n") { "ros2" }
        else if bytes.starts_with(b"SQLite format 3\0") { "db3" }
        else if bytes.starts_with(b"Event Stream") { "es" }
        else if bytes.starts_with(b"PAR1") { "parquet" }
        else { "unknown" };
    let fmt = o.format.as_deref().unwrap_or(detected).to_ascii_lowercase();
    let mut b = Builder::new(o, acq)?;
    if b.ns && !matches!(fmt.as_str(), "rosbag" | "ros2" | "mcap" | "db3" | "hdf5" | "h5") {
        return Err(format!("timestamp_unit='ns' applies only to ROS readers and MVSEC HDF5, not {fmt:?}"));
    }
    if o.convention.is_some() && !matches!(fmt.as_str(), "aedat2" | "aedat20") {
        return Err(format!("convention applies only to AEDAT2 files, not {fmt:?}"));
    }
    match fmt.as_str() {
        "aedat2" | "aedat20" => aedat::read2(bytes, o, &mut b)?,
        "aedat3" | "aedat31" => aedat::read3(bytes, o, &mut b)?,
        "atis" | "nmnist" | "ncaltech101" | "ncars" => atis::read(bytes, &fmt, o, &mut b)?,
        "npy" => numpy::read(bytes, o, &mut b)?,
        "npz" => numpy::npz(bytes, o, &mut b)?,
        "hdf5" | "h5" => hdf5::read(path, o, &mut b, events)?,
        "rosbag" => ros::bag(bytes,o,&mut b)?,
        "ros2" | "mcap" => ros::mcap(bytes,o,&mut b)?,
        "db3" => sqlite::read(path,o,&mut b)?,
        "es" | "eventstream" => es::read(bytes,o,&mut b)?,
        "parquet" | "pq" => parquet_ev::read(path,o,&mut b)?,
        _ => return Err(format!("unknown dataset format {fmt:?}; headerless ATIS needs format='atis' and geometry")),
    }
    b.finish(bytes.len() as u64)
}

pub(crate) struct Builder {
    x: Vec<u16>, y: Vec<u16>, p: Vec<u8>, t: Vec<i64>,
    geometry: Option<Geometry>,
    ledger: LossLedger,
    header: Vec<(String, String)>,
    format: String,
    last: Option<i64>,
    records: u64,
    controls: u64,
    regressions: u64,
    pub(crate) ns: bool,
    max_events: u64,
    pub(crate) strict: bool,
    pub(crate) out_of_frame: u64,
}

impl Builder {
    fn new(o: &Options, acq: AcquisitionId) -> Result<Self> {
        if o.geometry.is_some_and(|(w,h)| w==0 || h==0) { return Err("geometry must be nonzero".into()); }
        let ns = match o.timestamp_unit.as_deref() {
            None | Some("us") => false,
            Some("ns") => true,
            Some(u) => return Err(format!("unsupported timestamp_unit {u:?}; choose us or ns")),
        };
        Ok(Self { x:Vec::new(), y:Vec::new(), p:Vec::new(), t:Vec::new(),
            geometry: o.geometry.map(|(w,h)| Geometry::new(w,h)), ledger:LossLedger::for_acquisition(acq),
            header:Vec::new(), format:String::new(), last:None, records:0, controls:0, regressions:0, ns, max_events: o.max_events.unwrap_or(u64::MAX), strict: o.strict_geometry, out_of_frame: 0 })
    }
    fn geometry(&mut self, g: (u16,u16), origin: &str) -> Result<()> {
        if g.0 == 0 || g.1 == 0 { return Err("zero geometry".into()); }
        let g = Geometry::new(g.0,g.1);
        if let Some(existing) = self.geometry {
            if existing != g { return Err(format!("caller geometry {existing:?} disagrees with {origin}: {g:?}")); }
        }
        self.geometry=Some(g);
        self.note(format!("geometry:{}x{}:{origin}",g.width,g.height));
        Ok(())
    }
    fn require_geometry(&mut self) -> Result<()> {
        let g = self.geometry.ok_or("file does not declare geometry; pass geometry=(width,height)")?;
        self.note(format!("geometry:{}x{}:caller",g.width,g.height));
        Ok(())
    }
    fn note(&mut self, n: String) { self.ledger.anomaly(Stage::Decode,n.clone(),1); self.header.push(("dataset.note".into(),n)); }
    pub(crate) fn room(&self, n:u64) -> Result<()> {
        if self.records.saturating_add(n) > self.max_events {
            return Err(format!("the file holds more than {} events, the most the caller accepts",self.max_events));
        }
        Ok(())
    }
    fn event(&mut self, x:i64,y:i64,p:i64,t:i64) -> Result<()> {
        self.room(1)?;
        let g=self.geometry.ok_or("missing geometry")?;
        if !(0..g.width as i64).contains(&x) || !(0..g.height as i64).contains(&y) {
            if self.strict { return Err(format!("record {}: coordinate ({x},{y}) outside {}x{}",self.records,g.width,g.height)); }
            self.out_of_frame+=1;
            return Ok(());
        }
        if p != 0 && p != 1 { return Err(format!("record {}: polarity {p} is not binary",self.records)); }
        self.regressions += u64::from(self.last.is_some_and(|last| t < last));
        self.last=Some(t);
        self.x.push(x as u16); self.y.push(y as u16); self.p.push(p as u8); self.t.push(t);
        self.records+=1;
        Ok(())
    }
    /// Takes columns a reader has already range-checked, with the `regressions` inside them counted.
    fn adopt(&mut self, x:Vec<u16>, y:Vec<u16>, p:Vec<u8>, t:Vec<i64>, regressions:u64) -> Result<()> {
        if self.records != 0 || [y.len(),p.len(),t.len()].iter().any(|&n|n!=x.len()) { return Err("bulk event columns must be equal and first".into()); }
        self.room(t.len() as u64)?;
        self.regressions += regressions;
        self.last = t.last().copied();
        self.records = t.len() as u64;
        (self.x,self.y,self.p,self.t)=(x,y,p,t);
        Ok(())
    }
    fn finish(mut self, size:u64) -> Result<Recording> {
        let g=self.geometry.ok_or("missing geometry")?;
        self.ledger.anomaly(Stage::Decode,"dataset_records",self.records+self.controls);
        self.ledger.anomaly(Stage::Decode,"dataset_cd_events",self.records);
        self.ledger.anomaly(Stage::Decode,"dataset_control_records",self.controls);
        self.ledger.anomaly(Stage::Decode,"time_regressions",self.regressions);
        if self.out_of_frame != 0 {
            self.note(format!("out_of_geometry:{}:dropped:{}x{}",self.out_of_frame,g.width,g.height));
            self.ledger.record_disjoint(Stage::Decode,Cause::OutOfGeometry,0,0,Count::exact(Unit::Events,self.out_of_frame),None);
        }
        if self.regressions != 0 {
            self.ledger.record(Stage::Decode,Cause::TimestampRegression,0,0,Count::exact(Unit::Events,0),None);
        }
        // A complete list proves the stored extent, never that capture itself had no losses.
        self.ledger.record(Stage::Io,Cause::Unknown,0,0,Count::at_least(Unit::Events,0),None);
        let time_unit=if self.ns {"ns"} else {"us"};
        self.header.push(("dataset.time_unit".into(),time_unit.into()));
        let first=self.t.first().copied();
        let mut events=EventBatch::from_columns(self.x,self.y,self.t,self.p,g).map_err(|e|e.to_string())?;
        if let Some(t)=first {
            let tick_hz=if self.ns {1_000_000_000} else {1_000_000};
            events.open_epoch(unievent_core::ClockEpoch {id:unievent_core::ClockEpochId(1),tick_hz,opening:unievent_core::Opening::Start},t);
        }
        Ok(Recording {events,ledger:self.ledger,format:self.format,header:self.header,file_size:size,time_unit,time_regressions:self.regressions})
    }
}

/// Stream a completed recording through the same Sink columns as the other file readers.
impl Recording {
    pub fn decode_all<S: Sink>(&self, sink:&mut S) {
        sink.reserve_events(self.events.len());
        if let (Some(epoch),Some(&t))=(self.events.epoch_at(0),self.events.t().first()) {sink.clock_epoch(epoch,t);}
        sink.cd_columns(self.events.x(),self.events.y(),self.events.p(),self.events.t());
        sink.flush();
    }
    pub fn read_all(&self) -> (EventBatch, LossLedger) { (self.events.clone(),self.ledger.clone()) }
}

pub(crate) fn take<'a>(b:&mut &'a [u8], n:usize) -> Result<&'a [u8]> {
    if n > b.len() { return Err(format!("truncated record: need {n} bytes, {} remain",b.len())); }
    let (a,rest)=b.split_at(n); *b=rest; Ok(a)
}
pub(crate) fn le32(b:&[u8]) -> u32 { u32::from_le_bytes(b[..4].try_into().unwrap()) }
pub(crate) fn micros(value:i64, unit:&str) -> Result<i64> {
    match unit {
        "us" => Ok(value),
        "ns" if value % 1000 == 0 => Ok(value/1000),
        "s" => value.checked_mul(1_000_000).ok_or_else(||"timestamp overflow".into()),
        "ns" => Err("sub-microsecond timestamp cannot be represented losslessly".into()),
        _ => Err(format!("unsupported time_unit {unit:?}; choose us, ns or s")),
    }
}

#[cfg(test)]
mod tests;
