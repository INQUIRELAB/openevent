use crate::registry::{EventSlice, FormatWriter};
use crate::OpenError;
use std::io::Write;

fn npy_header(descr: &str, shape: &str) -> Vec<u8> {
    let mut h = format!("{{'descr': {descr}, 'fortran_order': False, 'shape': {shape}, }}");
    while (10 + h.len() + 1) % 64 != 0 { h.push(' '); }
    h.push('\n');
    let mut out = b"\x93NUMPY\x01\x00".to_vec();
    out.extend_from_slice(&(h.len() as u16).to_le_bytes());
    out.extend_from_slice(h.as_bytes());
    out
}

fn events_npy(ev: &EventSlice<'_>, w: &mut impl Write) -> Result<u64, OpenError> {
    w.write_all(&npy_header("[('x', '<u2'), ('y', '<u2'), ('t', '<i8'), ('p', '|u1')]", &format!("({},)", ev.len())))?;
    let mut row = [0u8; 13];
    for i in 0..ev.len() {
        row[0..2].copy_from_slice(&ev.x[i].to_le_bytes());
        row[2..4].copy_from_slice(&ev.y[i].to_le_bytes());
        row[4..12].copy_from_slice(&ev.t[i].to_le_bytes());
        row[12] = ev.p[i];
        w.write_all(&row)?;
    }
    Ok(13 * ev.len() as u64)
}

pub(crate) struct Npy;

impl FormatWriter for Npy {
    fn write(&self, path: &str, ev: &EventSlice<'_>, _: &[(String, String)]) -> Result<u64, OpenError> {
        let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
        let n = events_npy(ev, &mut f)?;
        f.into_inner().map_err(|e| e.into_error())?.sync_all()?;
        Ok(n)
    }
    fn carries_header(&self) -> bool { false }
}

pub(crate) struct Npz;

impl FormatWriter for Npz {
    fn write(&self, path: &str, ev: &EventSlice<'_>, header: &[(String, String)]) -> Result<u64, OpenError> {
        let zerr = |e: zip::result::ZipError| OpenError::from(format!("NPZ: {e}"));
        let mut z = zip::ZipWriter::new(std::fs::File::create(path)?);
        let opt = zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored).large_file(13 * ev.len() as u64 > u32::MAX as u64 / 2);
        z.start_file("events.npy", opt).map_err(zerr)?;
        let mut w = std::io::BufWriter::new(&mut z);
        let n = events_npy(ev, &mut w)?;
        w.flush()?;
        drop(w);
        z.start_file("geometry.npy", opt).map_err(zerr)?;
        z.write_all(&npy_header("'<u2'", "(2,)"))?;
        z.write_all(&ev.geometry.width.to_le_bytes())?;
        z.write_all(&ev.geometry.height.to_le_bytes())?;
        let json = serde_json::to_vec(&header.iter().map(|(k, v)| [k.as_str(), v.as_str()]).collect::<Vec<_>>())?;
        z.start_file("event_vision_sdk_header.npy", opt).map_err(zerr)?;
        z.write_all(&npy_header("'|u1'", &format!("({},)", json.len())))?;
        z.write_all(&json)?;
        z.finish().map_err(zerr)?.sync_all()?;
        Ok(n)
    }
}
