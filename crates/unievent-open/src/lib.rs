use std::io::{BufReader, Read, Seek, SeekFrom};
use unievent_core::{Geometry, Sink};
use unievent_evidence::LossLedger;
use unievent_evt::TimeBase;
use unievent_repr::{Repr, ReprReport, ReprScratch, ReprSink, Tensor};
use unievent_stream::{EventBatch, SoaSink};

pub mod archive;
pub mod cert;
mod aedat4w;
mod arrow;
mod builtin;
mod common;
mod csv;
pub mod external;
pub mod loss_chain;
mod fb;
mod hdf5w;
mod legacyw;
mod rosw;
mod npyw;
pub mod registry;
pub mod sources;
mod trust;
mod convert;

pub use aedat4w::header_of as aedat4_header;
pub use convert::{dataset_open, dataset_probe, recording, registered, Columns};
pub use registry::{register_reader, register_writer, EventSlice, EventStreamWriter, Format, FormatReader, FormatWriter};

pub fn hdf5_openeb_writer() -> std::sync::Arc<dyn FormatWriter> { std::sync::Arc::new(hdf5w::Openeb) }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Raw,
    Dat,
    Aedat4,
    Hdf5,
    Mcap,
    Dataset,
    Registered,
}

impl Kind {
    pub fn name(self) -> &'static str {
        match self {
            Kind::Raw => "raw",
            Kind::Dat => "dat",
            Kind::Aedat4 => "aedat4",
            Kind::Hdf5 => "hdf5",
            Kind::Mcap => "mcap",
            Kind::Dataset => "dataset",
            Kind::Registered => "registered",
        }
    }

    pub fn has_streams(self) -> bool {
        matches!(self, Kind::Aedat4 | Kind::Mcap | Kind::Dataset | Kind::Registered)
    }

    pub fn takes_dataset_options(self) -> bool {
        matches!(self, Kind::Dataset | Kind::Registered)
    }
}

pub const DATASET_FORMATS: &[&str] = &["aedat2", "aedat20", "aedat3", "aedat31", "atis", "nmnist", "ncaltech101", "ncars", "npy", "npz", "rosbag", "ros2", "db3", "es", "eventstream", "parquet", "pq"];

pub fn known_format(format: &str) -> bool {
    parse_format(format).is_some() || registry::registered_reader(format).is_some()
}

#[derive(Debug)]
pub enum OpenError {
    Io(std::io::Error),
    Message(String),
}

impl std::fmt::Display for OpenError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            OpenError::Io(e) => e.fmt(f),
            OpenError::Message(m) => m.fmt(f),
        }
    }
}

impl std::error::Error for OpenError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            OpenError::Io(e) => Some(e),
            OpenError::Message(_) => None,
        }
    }
}

impl From<std::io::Error> for OpenError {
    fn from(e: std::io::Error) -> Self { OpenError::Io(e) }
}

impl From<String> for OpenError {
    fn from(m: String) -> Self { OpenError::Message(m) }
}

impl From<&str> for OpenError {
    fn from(m: &str) -> Self { OpenError::Message(m.into()) }
}

impl From<std::num::ParseIntError> for OpenError {
    fn from(e: std::num::ParseIntError) -> Self { message(e) }
}

impl From<serde_json::Error> for OpenError {
    fn from(e: serde_json::Error) -> Self { message(e) }
}

fn message(e: impl std::fmt::Display) -> OpenError { OpenError::Message(e.to_string()) }

pub fn parse_format(format: &str) -> Option<Kind> {
    registry::builtin_kind(format)
}

pub fn detect(path: &str, format: Option<&str>) -> Result<Kind, OpenError> {
    if format.is_none() && sources::generated(path).is_some() {
        return Ok(Kind::Registered);
    }
    sources::refuse_live(path)?;
    if let Some(f) = format {
        if parse_format(f).is_none() && registry::registered_reader(f).is_some() {
            return Ok(Kind::Registered);
        }
        let kind = parse_format(f).ok_or_else(|| {
            let others: Vec<String> = registry::registered().into_iter().map(|e| e.format.name).collect();
            format!("format must be raw, dat, aedat4, hdf5, mcap or one of {}, not '{f}'", DATASET_FORMATS.iter().map(|s| s.to_string()).chain(others).collect::<Vec<_>>().join(", "))
        })?;
        if matches!(f.to_ascii_lowercase().as_str(), "aedat" | "h5" | "hdf5" | "mcap") && dataset_content(path)? {
            return Ok(Kind::Dataset);
        }
        if kind != Kind::Dataset {
            refuse_other_content(path, f, kind)?;
        }
        return Ok(kind);
    }
    if dataset_content(path)? {
        return Ok(Kind::Dataset);
    }
    let name = name_of(path);
    let dat_name = name.to_ascii_lowercase().ends_with(".dat");
    match sniff(path) {
        Ok(Some(kind)) => Ok(kind),
        Ok(None) | Err(_) if registry::by_extension(&name).is_some() => Ok(Kind::Registered),
        Ok(None) if dat_name => Ok(Kind::Dat),
        Ok(None) => Ok(Kind::Raw),
        Err(_) if dat_name => Ok(Kind::Dat),
        Err(e) => Err(e),
    }
}

pub(crate) fn name_of(path: &str) -> String {
    #[cfg(unix)]
    if path.starts_with("/proc/self/fd/") || path.starts_with("/dev/fd/") {
        if let Some(target) = std::fs::read_link(path).ok().and_then(|t| t.to_str().map(str::to_string)) {
            return target;
        }
    }
    path.to_string()
}

fn sniff(path: &str) -> Result<Option<Kind>, OpenError> {
    let head = registry::head(path)?;
    if head.starts_with(unievent_aedat::AEDAT4_MAGIC) {
        return Ok(Some(Kind::Aedat4));
    }
    if head.starts_with(HDF5_MAGIC) {
        return Ok(Some(Kind::Hdf5));
    }
    if head.starts_with(MCAP_MAGIC) {
        return Ok(Some(Kind::Mcap));
    }
    if registry::builtin_by_magic(&head).is_some() {
        return Ok(Some(Kind::Registered));
    }
    let mut r = BufReader::new(std::fs::File::open(path)?);
    let header = unievent_raw::RawHeader::read(&mut r)?;
    if header.get("format").is_some() || header.get("evt").is_some() || header.get("system_ID").is_some() {
        return Ok(Some(Kind::Raw));
    }
    let mut record = [0u8; 2];
    let dat_record = r.read_exact(&mut record).is_ok() && matches!(record, [0x00 | 0x0C | 0x0E, 8]);
    if header.get("Version").is_some() || dat_record {
        return Ok(Some(Kind::Dat));
    }
    if registry::plugin_by_magic(&head).is_some() {
        return Ok(Some(Kind::Registered));
    }
    Ok(None)
}

fn refuse_other_content(path: &str, format: &str, kind: Kind) -> Result<(), OpenError> {
    let Ok(Some(found)) = sniff(path) else { return Ok(()) };
    if found != kind {
        return Err(format!("format '{format}' names the {} reader, but the file is {}", kind.name(), found.name()).into());
    }
    let named = format.to_ascii_lowercase();
    if kind == Kind::Raw && matches!(named.as_str(), "evt2" | "evt21" | "evt3") {
        let header = unievent_raw::RawHeader::read(&mut BufReader::new(std::fs::File::open(path)?))?;
        if let Ok(spec) = header.format_spec() {
            if !spec.format.header_name().eq_ignore_ascii_case(&named) {
                return Err(format!("format '{format}' was named, but the file's header declares {}", spec.format.header_name()).into());
            }
        }
    }
    Ok(())
}

pub(crate) const HDF5_MAGIC: &[u8; 8] = b"\x89HDF\r\n\x1a\n";
pub(crate) const MCAP_MAGIC: &[u8; 8] = b"\x89MCAP0\r\n";

fn dataset_content(path: &str) -> Result<bool, OpenError> {
    let mut file = std::fs::File::open(path)?;
    let mut head = Vec::with_capacity(16);
    file.by_ref().take(16).read_to_end(&mut head)?;
    let h = head.as_slice();
    if h.starts_with(b"#!AER-DAT2.0") || h.starts_with(b"#!AER-DAT3.1") || h.starts_with(b"\x93NUMPY") || h.starts_with(b"PK\x03\x04") || h.starts_with(b"Event Stream") || h.starts_with(b"PAR1") {
        return Ok(true);
    }
    if h.starts_with(HDF5_MAGIC) {
        return Ok(match unievent_hdf5::Hdf5Reader::open(path) {
            Ok(_) => false,
            Err(unievent_hdf5::h5::H5Error::Unsupported(s)) if s.starts_with("CD/events") => false,
            Err(unievent_hdf5::h5::H5Error::NotHdf5) => false,
            Err(unievent_hdf5::h5::H5Error::Corrupt(s)) if s.starts_with("truncated") => false,
            Err(_) => true,
        });
    }
    if h.starts_with(b"#ROSBAG V2.0\n") || h.starts_with(b"SQLite format 3\0") {
        return Ok(true);
    }
    if h.starts_with(MCAP_MAGIC) {
        file.seek(SeekFrom::Start(8))?;
        let mut header = [0u8; 9];
        file.read_exact(&mut header).map_err(|e| match e.kind() {
            std::io::ErrorKind::UnexpectedEof => message("MCAP file ends inside its first record: it holds the magic but no Header record"),
            _ => OpenError::Io(e),
        })?;
        if header[0] != 1 {
            return Err(message("MCAP first record must be Header"));
        }
        let n = u64::from_le_bytes(header[1..].try_into().unwrap());
        if !(4..=1_048_576).contains(&n) {
            return Err(message("invalid MCAP Header length"));
        }
        let mut body = vec![0u8; n as usize];
        file.read_exact(&mut body).map_err(|e| match e.kind() {
            std::io::ErrorKind::UnexpectedEof => message("MCAP file ends inside its Header record"),
            _ => OpenError::Io(e),
        })?;
        let len = u32::from_le_bytes(body[..4].try_into().unwrap()) as usize;
        let profile = body.get(4..4 + len).ok_or_else(|| message("truncated MCAP profile"))?;
        return Ok(profile != b"event-vision-sdk");
    }
    Ok(false)
}

#[derive(Clone, Debug, Default)]
pub struct Request {
    pub format: Option<String>,
    pub stream: Option<String>,
    pub geometry: Option<(u16, u16)>,
    pub columns: Option<String>,
    pub chip: Option<String>,
    pub convention: Option<String>,
    pub time_unit: Option<String>,
    pub timestamp_unit: Option<String>,
    pub memory_budget: Option<u64>,
    pub max_events: Option<u64>,
    pub refuse_commands: bool,
    pub drop_columns: Option<Vec<String>>,
    pub strict_geometry: bool,
}

impl Request {
    pub fn dataset_only(&self) -> bool {
        self.geometry.is_some() || self.columns.is_some() || self.chip.is_some() || self.convention.is_some() || self.time_unit.is_some() || self.timestamp_unit.is_some()
    }

    /// Options `kind` does not take: a RAW file takes a geometry its header lacks ([`unievent_raw::Assume`]).
    pub fn refused_by(&self, kind: Kind) -> bool {
        match kind {
            Kind::Raw => self.columns.is_some() || self.chip.is_some() || self.convention.is_some() || self.time_unit.is_some() || self.timestamp_unit.is_some(),
            k => !k.takes_dataset_options() && self.dataset_only(),
        }
    }

    /// The encoding and geometry this request states for a RAW file.
    pub fn raw_assume(&self) -> unievent_raw::Assume {
        unievent_raw::Assume::named(self.format.as_deref(), self.geometry)
    }

    pub fn dataset_options(&self) -> unievent_datasets::Options {
        unievent_datasets::Options {
            format: self.format.as_deref().map(str::to_ascii_lowercase).filter(|s| !matches!(s.as_str(), "aedat" | "h5" | "hdf5")),
            geometry: self.geometry,
            columns: self.columns.clone(),
            chip: self.chip.clone(),
            convention: self.convention.clone(),
            stream: self.stream.clone(),
            time_unit: self.time_unit.clone(),
            timestamp_unit: self.timestamp_unit.clone(),
            max_events: self.max_events,
            drop_columns: self.drop_columns.clone(),
            strict_geometry: self.strict_geometry,
        }
    }
}

pub struct Opened {
    pub kind: Kind,
    pub format: String,
    pub geometry: Option<(u16, u16)>,
    pub header: Vec<(String, String)>,
    pub ledger: LossLedger,
    pub time_unit: &'static str,
    pub archive: Option<archive::Summary>,
}

pub fn decode_all<S: Sink>(path: &str, req: &Request, time_base: TimeBase, sink: &mut S) -> Result<Opened, OpenError> {
    if let Some(names) = req.drop_columns.as_deref().filter(|n| n.iter().any(|n| n.trim().is_empty())) {
        return Err(format!("drop_columns {names:?} holds an empty column name; name each column to drop").into());
    }
    let kind = detect(path, req.format.as_deref())?;
    if req.refused_by(kind) {
        return Err(message("geometry, columns, chip, convention, time_unit and timestamp_unit apply to dataset readers (geometry also to a RAW file whose header lacks it)"));
    }
    if req.stream.is_some() && !kind.has_streams() {
        return Err(format!("stream selects a stream of an AEDAT4, MCAP or dataset file; a {} file holds one", kind.name()).into());
    }
    if req.drop_columns.is_some() && kind != Kind::Registered {
        return Err(format!("drop_columns names columns of a CSV/text file; a {} file has none to drop", kind.name()).into());
    }
    let geo = |g: unievent_core::Geometry| (g.width, g.height);
    let mut opened = Opened { kind, format: String::new(), geometry: None, header: Vec::new(), ledger: LossLedger::default(), time_unit: "us", archive: None };
    match kind {
        Kind::Raw => {
            let assume = req.raw_assume();
            let mut rd = unievent_raw::RawReader::open_assuming(path, time_base, &assume).map_err(message)?;
            rd.decode_all(sink).map_err(message)?;
            opened.format = rd.spec.format.header_name().into();
            opened.geometry = rd.spec.geometry.map(geo);
            opened.header = rd.header.fields.clone();
            opened.header.extend(rd.header.caller_fields(&assume));
            opened.ledger = rd.ledger();
        }
        Kind::Dat => {
            let mut rd = unievent_raw::dat::DatReader::open(path).map_err(message)?;
            rd.decode_all(sink).map_err(message)?;
            opened.format = "DAT".into();
            opened.geometry = rd.geometry.map(geo);
            opened.header = rd.header.fields.clone();
            opened.ledger = rd.ledger();
        }
        Kind::Aedat4 => {
            let mut rd = unievent_aedat::Aedat4Reader::open(path).map_err(message)?;
            opened.geometry = rd.event_stream(req.stream.as_deref()).map_err(message)?.size.map(geo);
            rd.decode_all(req.stream.as_deref(), sink).map_err(message)?;
            opened.format = "AEDAT4".into();
            opened.header = aedat4w::header_of(&rd.info_xml);
            opened.ledger = rd.ledger();
        }
        Kind::Hdf5 => {
            let mut rd = unievent_hdf5::Hdf5Reader::open(path).map_err(message)?;
            rd.decode_all(sink).map_err(message)?;
            opened.format = "HDF5".into();
            opened.geometry = rd.geometry.map(geo);
            opened.header = rd.attrs.clone();
            opened.ledger = rd.ledger();
        }
        Kind::Mcap => {
            let summary = archive::decode(path, req.stream.as_deref(), time_base, req.memory_budget.unwrap_or(archive::MEMORY_BUDGET), sink)?;
            opened.format = "MCAP".into();
            opened.ledger = summary.ledger.clone();
            opened.archive = Some(summary);
        }
        Kind::Dataset => {
            let rd = unievent_datasets::open(path, req.dataset_options())?;
            rd.decode_all(sink);
            opened.format = rd.format.clone();
            opened.geometry = Some(geo(rd.events.geometry));
            opened.header = rd.header.clone();
            opened.ledger = rd.ledger.clone();
            opened.time_unit = rd.time_unit;
        }
        Kind::Registered => {
            let entry = registry::resolve(path, req.format.as_deref())?;
            let reader = entry.reader.ok_or_else(|| format!("format '{}' has no reader", entry.format.name))?;
            if req.refuse_commands && reader.runs_command() {
                return Err(format!("format '{}' is read by an outside command, which is never run for this file", entry.format.name).into());
            }
            if req.drop_columns.is_some() && entry.format.name != "csv" {
                return Err(format!("drop_columns names columns of a CSV/text file; the '{}' reader takes none", entry.format.name).into());
            }
            opened = reader.decode(path, req, time_base, &mut registry::DynSink(sink))?;
            opened.kind = Kind::Registered;
        }
    }
    Ok(opened)
}

/// The geometry a whole read reports when the file declares none: the largest each format can address.
pub fn default_geometry(kind: Kind) -> Geometry {
    match kind {
        Kind::Raw => Geometry::MAX_EVT,
        Kind::Dat => Geometry::new(1 << 14, 1 << 14),
        _ => Geometry::new(1 << 15, 1 << 15),
    }
}

/// The geometry the file declares in its header, read without decoding events (`None`: it declares none, or only its
/// events tell, as for MCAP and the dataset formats).
pub fn declared_geometry(path: &str, req: &Request, time_base: TimeBase) -> Result<(Kind, Option<Geometry>), OpenError> {
    let kind = detect(path, req.format.as_deref())?;
    let g = match kind {
        Kind::Raw => unievent_raw::RawReader::open_assuming(path, time_base, &req.raw_assume()).map_err(message)?.spec.geometry,
        Kind::Dat => unievent_raw::dat::DatReader::open(path).map_err(message)?.geometry,
        Kind::Aedat4 => unievent_aedat::Aedat4Reader::open(path).map_err(message)?.event_stream(req.stream.as_deref()).map_err(message)?.size,
        Kind::Hdf5 => unievent_hdf5::Hdf5Reader::open(path).map_err(message)?.geometry,
        Kind::Mcap | Kind::Dataset | Kind::Registered => None,
    };
    Ok((kind, g))
}

/// [`decode_all`] into the caller's batch: it is reset ([`EventBatch::reset`]) and keeps its capacity, so a batch
/// reused across files maps no fresh memory once it is large enough. Its geometry becomes the file's, or
/// [`default_geometry`] when the file declares none.
pub fn read_into(path: &str, req: &Request, time_base: TimeBase, out: &mut EventBatch) -> Result<Opened, OpenError> {
    out.reset(Geometry::MAX_EVT);
    let opened = decode_all(path, req, time_base, &mut SoaSink::new(out))?;
    out.geometry = opened.geometry.map_or(default_geometry(opened.kind), |(w, h)| Geometry::new(w, h));
    Ok(opened)
}

/// `repr` of the file's events, built while they decode ([`ReprSink`]): the tensor and report equal
/// [`unievent_repr::represent_into`] over [`read_into`]'s batch. `geometry` overrides the file's; a file that declares
/// none takes [`default_geometry`], except MCAP and dataset files, which need it given.
pub fn represent_into(path: &str, req: &Request, time_base: TimeBase, repr: &Repr, geometry: Option<Geometry>, out: &mut Tensor, scratch: &mut ReprScratch) -> Result<(ReprReport, Opened), OpenError> {
    let g = match geometry {
        Some(g) => g,
        None => match declared_geometry(path, req, time_base)? {
            (_, Some(g)) => g,
            (k @ (Kind::Raw | Kind::Dat | Kind::Aedat4 | Kind::Hdf5), None) => default_geometry(k),
            (k, None) => return Err(format!("a {} file declares its geometry only through its events: give the geometry", k.name()).into()),
        },
    };
    let mut sink = ReprSink::new(repr, g, out, scratch).map_err(message)?;
    let opened = decode_all(path, req, time_base, &mut sink)?;
    let report = sink.finish().map_err(message)?;
    Ok((report, opened))
}

#[cfg(test)]
mod tests;
