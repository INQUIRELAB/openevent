//! Buffered file writes with bounded signal checkpoints.
use crate::interruptible_encode::{encode_evt2, encode_evt21, encode_evt3, EncodeError};
use std::io::{self, BufWriter, Write};
use unievent_evt::{EvtFormat, WordOrder};
use unievent_raw::{FormatSpec, RawError, RawHeader};
use unievent_stream::EventSlice;

pub fn write_raw(path: &str, spec: &FormatSpec, events: &EventSlice<'_>, extra: &[(&str, &str)]) -> Result<u64, RawError> {
    let payload = match spec.format {
        EvtFormat::Evt2 => encode_evt2(events),
        EvtFormat::Evt21 => encode_evt21(events, spec.word_order),
        EvtFormat::Evt3 => encode_evt3(events),
    }.map_err(RawError::Encode)?;
    let geometry = spec.geometry.unwrap_or(events.geometry);
    let mut header = RawHeader::default();
    header.fields.extend(extra.iter().map(|(k, v)| (k.to_string(), v.to_string())));
    header.fields.push(("evt".into(), spec.format.legacy_evt().into()));
    header.fields.push(("format".into(), FormatSpec { geometry: Some(geometry), ..spec.clone() }.to_header_value()));
    header.fields.push(("geometry".into(), format!("{}x{}", geometry.width, geometry.height)));
    if spec.format == EvtFormat::Evt21 {
        header.fields.push(("endianness".into(), if spec.word_order == WordOrder::Legacy { "legacy" } else { "little" }.into()));
    }
    let (output, file) = crate::atomic::AtomicOutput::new(path)?;
    let mut writer = BufWriter::new(file);
    header.write(&mut writer)?;
    let lead = unievent_evt::encode::time_origin(spec.format, spec.word_order, events);
    writer.write_all(lead)?;
    for bytes in payload.chunks(65_536) {
        crate::signals::checkpoint();
        writer.write_all(bytes)?;
    }
    writer.flush()?;
    let file = writer.into_inner().map_err(|error| error.into_error())?;
    output.commit(file)?;
    Ok((lead.len() + payload.len()) as u64)
}

pub fn write_dat(path: &str, events: &EventSlice<'_>, date: &str) -> Result<u64, RawError> {
    for i in 0..events.len() {
        if i & 4095 == 0 { crate::signals::checkpoint(); }
        if events.x[i] > 0x3FFF || events.y[i] > 0x3FFF || events.p[i] > 1 || !(0..1i64 << 32).contains(&events.t[i]) {
            return Err(RawError::Encode(EncodeError::Unrepresentable { index: i }));
        }
    }
    let (output, file) = crate::atomic::AtomicOutput::new(path)?;
    let mut writer = BufWriter::new(file);
    write!(writer, "% Data file containing CD events.\n% Version 2\n% Date {date}\n% Height {}\n% Width {}\n", events.geometry.height, events.geometry.width)?;
    writer.write_all(&[0x0C, 8])?;
    let mut buffer = Vec::new();
    buffer.try_reserve_exact(65_536).map_err(|error| RawError::Io(io::Error::new(io::ErrorKind::OutOfMemory, error)))?;
    for start in (0..events.len()).step_by(8192) {
        crate::signals::checkpoint();
        buffer.clear();
        for i in start..(start + 8192).min(events.len()) {
            let word = (events.t[i] as u64 & 0xFFFF_FFFF) | (events.x[i] as u64 & 0x3FFF) << 32 | (events.y[i] as u64 & 0x3FFF) << 46 | (events.p[i] as u64 & 0xF) << 60;
            buffer.extend_from_slice(&word.to_le_bytes());
        }
        writer.write_all(&buffer)?;
    }
    writer.flush()?;
    let file = writer.into_inner().map_err(|error| error.into_error())?;
    output.commit(file)?;
    Ok(events.len() as u64 * 8)
}

#[cfg(test)]
mod tests {
    use super::*;
    use unievent_core::Geometry;
    #[test]
    fn today_interruptible_writers_match_native_files() {
        let directory = std::env::temp_dir().join(format!("event-vision-sdk-writer-parity-{}", std::process::id()));
        std::fs::create_dir_all(&directory).unwrap();
        let events = EventSlice { x: &[1, 2, 3, 4], y: &[2, 2, 2, 3], p: &[0, 0, 0, 1], t: &[63, 64, 64, 4097], geometry: Geometry::new(8, 8) };
        let native = directory.join("native");
        let polling = directory.join("polling");
        let date = "2026-10-22 00:00:00";
        for format in [EvtFormat::Evt2, EvtFormat::Evt21, EvtFormat::Evt3] {
            for word_order in [WordOrder::Native, WordOrder::Legacy] {
                let spec = FormatSpec { format, geometry: Some(events.geometry), word_order };
                let native_bytes = unievent_raw::write_raw(&native, &spec, &events, &[("sensor_name", "test")]).unwrap();
                let polling_bytes = write_raw(polling.to_str().unwrap(), &spec, &events, &[("sensor_name", "test")]).unwrap();
                assert!(native_bytes == polling_bytes && std::fs::read(&native).unwrap() == std::fs::read(&polling).unwrap(), "INTERRUPTIBLE_RAW_MUST_MATCH_NATIVE_FILE");
            }
        }
        let native_bytes = unievent_raw::dat::write_dat(&native, &events, date).unwrap();
        let polling_bytes = write_dat(polling.to_str().unwrap(), &events, date).unwrap();
        assert!(native_bytes == polling_bytes && std::fs::read(&native).unwrap() == std::fs::read(&polling).unwrap(), "INTERRUPTIBLE_DAT_MUST_MATCH_NATIVE_FILE");
        std::fs::remove_dir_all(directory).unwrap();
    }
}
