//! The plain event-list layout (`events/x,y,t,p`, `width`, `height`, `event_vision_sdk/header`) read without libhdf5, through
//! the pure-Rust reader of `unievent-hdf5`, for a machine with no libhdf5: the layout event-vision-sdk's own HDF5 writer makes.
//! Values are checked as the libhdf5 path checks them ([`crate::hdf5::adopt_columns`]).
use crate::h5cols::{self, Check, Source};
use crate::numpy::Scalar;
use crate::{Builder, Options, Result};
use std::path::Path;
use unievent_hdf5::h5::{File, Plain};

const MAX: u64 = 1 << 34;

fn scalar(d: &Plain) -> Result<Scalar> {
    Scalar::parse(&format!("{}{}{}", if d.big_endian { '>' } else { '<' }, if d.signed { 'i' } else { 'u' }, d.size))
}

fn value(d: &Plain) -> Result<i64> {
    if d.len.is_some_and(|n| n != 1) {
        return Err("HDF5 width/height must be scalars".into());
    }
    scalar(d)?.integer(&d.bytes, "us")
}

pub(crate) fn read(path: &Path, o: &Options, b: &mut Builder, events: bool) -> Result<()> {
    let e = |e: unievent_hdf5::h5::H5Error| e.to_string();
    let mut f = File::open(std::fs::File::open(path).map_err(|e| e.to_string())?).map_err(e)?;
    let names = f.visit(10000).map_err(e)?;
    if !["x", "y", "t", "p"].iter().all(|k| names.contains(&format!("events/{k}"))) || names.iter().any(|n| n == "t_offset") {
        return Err(format!("only the plain events/x,y,t,p layout is read without libhdf5; found {names:?}"));
    }
    if o.stream.as_deref().is_some_and(|s| s.trim_start_matches('/') != "events") {
        return Err(format!("HDF5 stream {:?} absent; event candidates [\"events\"]; found {names:?}", o.stream));
    }
    let at = |k: &str| if names.contains(&format!("events/{k}")) { format!("events/{k}") } else { k.to_string() };
    if names.contains(&at("width")) && names.contains(&at("height")) {
        let w = value(&f.plain(&at("width"), MAX).map_err(e)?)?;
        let h = value(&f.plain(&at("height"), MAX).map_err(e)?)?;
        b.geometry((u16::try_from(w).map_err(|_| "invalid HDF5 width")?, u16::try_from(h).map_err(|_| "invalid HDF5 height")?), "HDF5 width/height")?;
    } else {
        b.require_geometry()?;
    }
    b.format = "HDF5/event-list".into();
    b.note(format!("hdf5.stream:events;time_offset_us:0;found:{names:?}"));
    if names.iter().any(|n| n == "event_vision_sdk/header") {
        let d = f.plain("event_vision_sdk/header", MAX).map_err(e)?;
        if d.size != 1 {
            return Err("HDF5 event_vision_sdk/header must be bytes".into());
        }
        let pairs: Vec<(String, String)> = serde_json::from_slice(&d.bytes).map_err(|e| format!("HDF5 event_vision_sdk/header: {e}"))?;
        b.header.extend(pairs);
    }
    if b.ns {
        return Err("timestamp_unit='ns' applies only to ROS readers and MVSEC HDF5".into());
    }
    if !events {
        return Ok(());
    }
    let mut cols = Vec::new();
    for k in ["x", "y", "p", "t"] {
        let d = f.plain(&format!("events/{k}"), MAX).map_err(e)?;
        let n = d.len.ok_or("HDF5 event columns must be one-dimensional and equal length")?;
        cols.push((usize::try_from(n).map_err(|_| "HDF5 shape overflow")?, scalar(&d)?, d.bytes));
    }
    if cols.iter().any(|c| c.0 != cols[0].0) {
        return Err("HDF5 event columns must be one-dimensional and equal length".into());
    }
    b.room(cols[0].0 as u64)?;
    let g = b.geometry.ok_or("missing geometry")?;
    let mut it = cols.into_iter();
    let mut next = || it.next().unwrap();
    let (n, s, raw) = next();
    let x = h5cols::decode::<u16>(&Source::Memory(raw), &s, n, Check::Below(g.width)).map_err(|e| format!("events/x: {e}"))?;
    let (n, s, raw) = next();
    let y = h5cols::decode::<u16>(&Source::Memory(raw), &s, n, Check::Below(g.height)).map_err(|e| format!("events/y: {e}"))?;
    let (n, s, raw) = next();
    let p = h5cols::decode::<u8>(&Source::Memory(raw), &s, n, Check::Polarity).map_err(|e| format!("events/p: {e}"))?;
    let (n, s, raw) = next();
    let t = h5cols::decode::<i64>(&Source::Memory(raw), &s, n, Check::Time(0)).map_err(|e| format!("events/t: {e}"))?;
    crate::hdf5::adopt_columns(b, g, x, y, p, t, true)
}
