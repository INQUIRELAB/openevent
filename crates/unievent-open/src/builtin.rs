use crate::registry::{EventSlice, EventStreamWriter, Format, FormatWriter, ReaderEntry, WriterEntry};
use std::fs::File;
use std::io::{BufWriter, Write};
use crate::{Kind, OpenError};
use std::sync::Arc;
use unievent_evt::EvtFormat;
use unievent_raw::{FormatSpec, RawError};

fn family(format: Format, kind: Kind) -> ReaderEntry { ReaderEntry { format, kind, reader: None } }

pub(crate) fn register(reader: &mut dyn FnMut(ReaderEntry), writer: &mut dyn FnMut(WriterEntry)) {
    reader(family(Format::new("raw").aliases(&["evt", "evt2", "evt21", "evt3"]).extensions(&["raw"]).describe("Prophesee RAW, EVT 2.0 / 2.1 / 3.0"), Kind::Raw));
    reader(family(Format::new("dat").extensions(&["dat"]).describe("Prophesee legacy .dat"), Kind::Dat));
    reader(family(Format::new("aedat4").aliases(&["aedat"]).extensions(&["aedat4"]).magic(&[unievent_aedat::AEDAT4_MAGIC]).describe("iniVation AEDAT 4"), Kind::Aedat4));
    reader(family(Format::new("hdf5").aliases(&["h5", "ecf"]).extensions(&["hdf5", "h5"]).magic(&[crate::HDF5_MAGIC]).describe("Prophesee HDF5 / ECF"), Kind::Hdf5));
    reader(family(Format::new("mcap").aliases(&["archive"]).extensions(&["mcap"]).magic(&[crate::MCAP_MAGIC]).describe("event-vision-sdk MCAP archive"), Kind::Mcap));
    for (name, aliases, ext, magic, what) in [
        ("aedat2", &["aedat20"][..], &["aedat"][..], &b"#!AER-DAT2.0"[..], "jAER AEDAT 2.0"),
        ("aedat3", &["aedat31"], &["aedat"], b"#!AER-DAT3.1", "jAER AEDAT 3.1"),
        ("atis", &[], &["bin"], b"", "headerless ATIS .bin (needs format and geometry)"),
        ("nmnist", &[], &["bin"], b"", "N-MNIST .bin"),
        ("ncaltech101", &[], &["bin"], b"", "N-Caltech101 .bin"),
        ("ncars", &[], &["bin"], b"", "N-CARS .bin"),
        ("npy", &[], &["npy"], b"\x93NUMPY", "NumPy .npy event array"),
        ("npz", &[], &["npz"], b"PK\x03\x04", "NumPy .npz archive"),
        ("rosbag", &[], &["bag"], b"#ROSBAG V2.0\n", "ROS1 bag, dvs_msgs/EventArray"),
        ("ros2", &[], &["mcap"], b"\x89MCAP0\r\n", "ROS2 MCAP, dvs_msgs/msg/EventArray"),
        ("db3", &[], &["db3"], b"SQLite format 3\0", "ROS2 SQLite db3"),
        ("es", &["eventstream"], &["es"], b"Event Stream", "Event Stream .es, DVS and ATIS"),
        ("parquet", &["pq"], &["parquet", "pq"], b"PAR1", "Parquet x, y, t, p columns, flat or lists per row"),
    ] {
        reader(family(Format::new(name).aliases(aliases).extensions(ext).magic(&[magic]).describe(what), Kind::Dataset));
    }
    reader(crate::csv::entry());
    reader(crate::arrow::entry());

    for (name, f) in [("evt2", EvtFormat::Evt2), ("evt21", EvtFormat::Evt21), ("evt3", EvtFormat::Evt3)] {
        writer(WriterEntry { format: Format::new(name).describe("Prophesee RAW"), writer: Arc::new(Raw(f)) });
    }
    writer(WriterEntry { format: Format::new("dat").extensions(&["dat"]).describe("Prophesee legacy .dat, Version 2 CD"), writer: Arc::new(Dat) });
    writer(WriterEntry { format: Format::new("aedat2").describe("jAER AEDAT 2.0, DAVIS addresses"), writer: Arc::new(crate::legacyw::Aedat2) });
    writer(WriterEntry { format: Format::new("aedat3").aliases(&["aedat31"]).describe("jAER AEDAT 3.1, polarity packets"), writer: Arc::new(crate::legacyw::Aedat3) });
    writer(WriterEntry { format: Format::new("atis").aliases(&["nmnist", "ncaltech101"]).extensions(&["bin"]).describe("ATIS 40-bit records (N-MNIST, N-Caltech101 layout)"), writer: Arc::new(crate::legacyw::Atis) });
    writer(WriterEntry { format: Format::new("rosbag").aliases(&["ros1"]).extensions(&["bag"]).describe("ROS1 bag v2, dvs_msgs/EventArray on /dvs/events, with index"), writer: Arc::new(crate::rosw::Bag(u32::MAX as u64)) });
    writer(WriterEntry { format: Format::new("ros2").aliases(&["ros2mcap"]).describe("ROS2 MCAP, dvs_msgs/msg/EventArray in CDR on /dvs/events"), writer: Arc::new(crate::rosw::Mcap) });
    writer(WriterEntry { format: Format::new("aedat4").aliases(&["aedat"]).extensions(&["aedat4"]).describe("iniVation AEDAT 4, uncompressed, with a data table"), writer: Arc::new(crate::aedat4w::Writer) });
    writer(WriterEntry { format: Format::new("hdf5").aliases(&["h5"]).extensions(&["h5", "hdf5"]).describe("HDF5 events/x,y,t,p with width and height"), writer: Arc::new(crate::hdf5w::Writer) });
    writer(WriterEntry { format: Format::new("npy").extensions(&["npy"]).describe("NumPy structured x,y,t,p array"), writer: Arc::new(crate::npyw::Npy) });
    writer(WriterEntry { format: Format::new("npz").extensions(&["npz"]).describe("NumPy archive: events, geometry, event_vision_sdk_header"), writer: Arc::new(crate::npyw::Npz) });
    writer(WriterEntry { format: Format::new("csv").aliases(&["text", "txt"]).extensions(&["csv", "txt"]).describe("text t,x,y,p with # header lines"), writer: Arc::new(crate::csv::Writer) });
    writer(WriterEntry { format: Format::new("arrow").aliases(&["ipc", "feather"]).extensions(&["arrow", "feather", "ipc"]).describe("Arrow IPC file, uncompressed"), writer: Arc::new(crate::arrow::Writer) });
}

fn raw_err(e: RawError) -> OpenError {
    match e {
        RawError::Encode(x) => format!("the events cannot be encoded: {x:?}").into(),
        RawError::Io(e) => OpenError::Io(e),
        o => o.to_string().into(),
    }
}

struct Raw(EvtFormat);
impl FormatWriter for Raw {
    fn write(&self, path: &str, events: &EventSlice<'_>, header: &[(String, String)]) -> Result<u64, OpenError> {
        let spec = FormatSpec { format: self.0, geometry: Some(events.geometry), word_order: Default::default() };
        let extra: Vec<(&str, &str)> = header.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
        unievent_raw::write_raw(path, &spec, events, &extra).map_err(raw_err)
    }

    fn stream(&self, _: &str, _: unievent_core::Geometry, _: &[(String, String)]) -> Result<Option<Box<dyn EventStreamWriter>>, OpenError> {
        Err("a RAW (EVT) file cannot be written from a stream yet: the EVT encoders emit their time-base words per call, so batches would not join into one valid file; write ue.read(source) instead".into())
    }
}

fn dat_date(header: &[(String, String)]) -> Result<String, OpenError> {
    if header.iter().any(|(k, v)| k.contains(['\n', '\r']) || v.contains(['\n', '\r'])) {
        return Err("a DAT header line cannot hold a line break".into());
    }
    let mut date = "1970-01-01 00:00:00".to_string();
    let mut rest = String::new();
    for (k, v) in header {
        if k == "Date" { date = v.clone(); } else { rest.push_str(&format!("\n% {k} {v}")); }
    }
    Ok(format!("{date}{rest}"))
}

struct Dat;
impl FormatWriter for Dat {
    fn write(&self, path: &str, events: &EventSlice<'_>, header: &[(String, String)]) -> Result<u64, OpenError> {
        unievent_raw::dat::write_dat(path, events, &dat_date(header)?).map_err(raw_err)
    }

    fn stream(&self, path: &str, geometry: unievent_core::Geometry, header: &[(String, String)]) -> Result<Option<Box<dyn EventStreamWriter>>, OpenError> {
        let date = dat_date(header)?;
        let mut w = BufWriter::with_capacity(1 << 20, File::create(path)?);
        write!(w, "% Data file containing CD events.\n% Version 2\n% Date {date}\n% Height {}\n% Width {}\n", geometry.height, geometry.width)?;
        w.write_all(&[0x0C, 8])?;
        Ok(Some(Box::new(DatStream { w, n: 0, buf: Vec::new() })))
    }
}

struct DatStream {
    w: BufWriter<File>,
    n: u64,
    buf: Vec<u8>,
}

impl EventStreamWriter for DatStream {
    fn push(&mut self, ev: &EventSlice<'_>) -> Result<(), OpenError> {
        self.buf.clear();
        for i in 0..ev.len() {
            if ev.x[i] > 0x3FFF || ev.y[i] > 0x3FFF || ev.p[i] > 1 || !(0..1i64 << 32).contains(&ev.t[i]) {
                return Err(raw_err(RawError::Encode(unievent_evt::encode::EncodeError::Unrepresentable { index: self.n as usize + i })));
            }
            let word = (ev.t[i] as u64 & 0xFFFF_FFFF) | (ev.x[i] as u64 & 0x3FFF) << 32 | (ev.y[i] as u64 & 0x3FFF) << 46 | (ev.p[i] as u64 & 0xF) << 60;
            self.buf.extend_from_slice(&word.to_le_bytes());
        }
        self.w.write_all(&self.buf)?;
        self.n += ev.len() as u64;
        Ok(())
    }

    fn finish(self: Box<Self>) -> Result<u64, OpenError> {
        let DatStream { w, n, .. } = *self;
        w.into_inner().map_err(|e| e.into_error())?.sync_all()?;
        Ok(n * 8)
    }
}
