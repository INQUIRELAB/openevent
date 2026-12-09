//! Helpers shared by the fuzz targets. Every target reads a few control bytes first, then the bytes under test.

use unievent_core::Geometry;
use unievent_stream::{EventBatch, SoaSink};

/// Splits `N` control bytes off the front. `None` when the input is shorter.
pub fn ctl<const N: usize>(data: &[u8]) -> Option<([u8; N], &[u8])> {
    data.split_first_chunk::<N>().map(|(c, rest)| (*c, rest))
}

/// A geometry chosen by a control byte: none, the byte pair `(w, h)`, or one of two real sensors.
pub fn geometry(code: u8, w: u16, h: u16) -> Option<Geometry> {
    match code & 3 {
        0 => None,
        1 => Some(Geometry::new(w, h)),
        2 => Some(Geometry::new(320, 320)),
        _ => Some(Geometry::new(1280, 720)),
    }
}

/// A chunk size from two control bytes: 1 to 4096 bytes, or the whole input when `whole` is set.
pub fn chunk_size(lo: u8, hi: u8, whole: bool) -> usize {
    if whole {
        usize::MAX
    } else {
        (u16::from_le_bytes([lo, hi]) as usize % 4096) + 1
    }
}

/// Reads a whole file image through `read_all`-style readers into an `EventBatch`.
pub fn soa(geometry: Geometry) -> EventBatch {
    EventBatch::new(geometry)
}

pub fn sink(batch: &mut EventBatch) -> SoaSink<'_> {
    SoaSink::new(batch)
}

/// A scratch file in /dev/shm named by process and tag, removed on drop.
pub struct Scratch(pub std::path::PathBuf);

impl Scratch {
    pub fn new(tag: &str, bytes: &[u8]) -> std::io::Result<Self> {
        let dir = if std::path::Path::new("/dev/shm").is_dir() { std::path::PathBuf::from("/dev/shm") } else { std::env::temp_dir() };
        let path = dir.join(format!("event_vision_sdk_fuzz_{}_{}", std::process::id(), tag));
        std::fs::write(&path, bytes)?;
        Ok(Scratch(path))
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// A ledger's JSON, records and anomalies, with the process-local acquisition number (`process:7/...`) replaced, so two readers of the same bytes compare.
pub fn norm(json: &str) -> String {
    // the `overlaps` list names incidents, whose number depends on how the stream was cut; the records and anomalies do not
    let json = json.split("\"overlaps\"").next().unwrap_or(json);
    let mut out = String::with_capacity(json.len());
    let mut rest = json;
    while let Some(i) = rest.find("process:") {
        out.push_str(&rest[..i + 8]);
        rest = &rest[i + 8..];
        let digits = rest.bytes().take_while(u8::is_ascii_digit).count();
        out.push('N');
        rest = &rest[digits..];
    }
    out.push_str(rest);
    out
}
