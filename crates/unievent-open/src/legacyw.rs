use crate::common::no_breaks;
use crate::registry::{EventSlice, FormatWriter};
use crate::OpenError;
use std::io::Write;

fn finish(w: std::io::BufWriter<std::fs::File>) -> Result<(), OpenError> {
    w.into_inner().map_err(|e| e.into_error())?.sync_all()?;
    Ok(())
}

fn first_bad(ev: &EventSlice<'_>, ok: impl Fn(usize) -> bool) -> Option<usize> { (0..ev.len()).find(|&i| !ok(i)) }

pub(crate) struct Aedat2;

impl FormatWriter for Aedat2 {
    fn write(&self, path: &str, ev: &EventSlice<'_>, header: &[(String, String)]) -> Result<u64, OpenError> {
        no_breaks(header, "AEDAT2")?;
        if let Some(i) = first_bad(ev, |i| ev.x[i] < 1024 && ev.y[i] < 512 && (0..1 << 31).contains(&ev.t[i])) {
            return Err(format!("event {i}: AEDAT2 DAVIS addresses hold x below 1024, y below 512 and times from 0 to 2^31 us; ({}, {}, t {}) does not fit", ev.x[i], ev.y[i], ev.t[i]).into());
        }
        let mut w = std::io::BufWriter::new(std::fs::File::create(path)?);
        w.write_all(b"#!AER-DAT2.0\r\n# This is a raw AE data file - do not edit\r\n# AEChip: DAVIS event-vision-sdk\r\n")?;
        writeln!(w, "# event_vision_sdk.geometry: {}x{}\r", ev.geometry.width, ev.geometry.height)?;
        for (k, v) in header { writeln!(w, "# {k}: {v}\r")?; }
        w.write_all(b"#End Of ASCII Header\r\n")?;
        for i in 0..ev.len() {
            let a = (ev.x[i] as u32) << 12 | (ev.y[i] as u32) << 22 | (ev.p[i] as u32) << 11;
            w.write_all(&a.to_be_bytes())?;
            w.write_all(&(ev.t[i] as i32).to_be_bytes())?;
        }
        finish(w)?;
        Ok(8 * ev.len() as u64)
    }
}

const PACKET: usize = 8192;

pub(crate) struct Aedat3;

impl FormatWriter for Aedat3 {
    fn write(&self, path: &str, ev: &EventSlice<'_>, header: &[(String, String)]) -> Result<u64, OpenError> {
        no_breaks(header, "AEDAT3.1")?;
        if let Some(i) = first_bad(ev, |i| ev.x[i] < 1 << 15 && ev.y[i] < 1 << 15 && ev.t[i] >= 0) {
            return Err(format!("event {i}: AEDAT3.1 polarity events hold 15-bit coordinates and non-negative times").into());
        }
        let mut w = std::io::BufWriter::new(std::fs::File::create(path)?);
        w.write_all(b"#!AER-DAT3.1\r\n#Format: RAW\r\n#Source 1: DAVIS event-vision-sdk\r\n")?;
        writeln!(w, "#event_vision_sdk.geometry: {}x{}\r", ev.geometry.width, ev.geometry.height)?;
        for (k, v) in header { writeln!(w, "#{k}: {v}\r")?; }
        w.write_all(b"#!END-HEADER\r\n")?;
        let mut i = 0;
        while i < ev.len() {
            let over = ev.t[i] >> 31;
            let mut end = i;
            while end < ev.len() && end - i < PACKET && ev.t[end] >> 31 == over { end += 1; }
            if over > i32::MAX as i64 { return Err("AEDAT3.1 timestamp overflow counter exceeds 31 bits".into()); }
            let n = (end - i) as u32;
            w.write_all(&1u16.to_le_bytes())?;
            w.write_all(&1u16.to_le_bytes())?;
            for v in [8u32, 4, over as u32, n, n, n] { w.write_all(&v.to_le_bytes())?; }
            for k in i..end {
                let a = 1 | (ev.p[k] as u32) << 1 | (ev.y[k] as u32) << 2 | (ev.x[k] as u32) << 17;
                w.write_all(&a.to_le_bytes())?;
                w.write_all(&((ev.t[k] & 0x7fff_ffff) as u32).to_le_bytes())?;
            }
            i = end;
        }
        finish(w)?;
        Ok(8 * ev.len() as u64)
    }
}

const MAX_MARKERS: i64 = 1 << 20;

pub(crate) struct Atis;

impl FormatWriter for Atis {
    fn write(&self, path: &str, ev: &EventSlice<'_>, _: &[(String, String)]) -> Result<u64, OpenError> {
        if let Some(i) = first_bad(ev, |i| ev.x[i] < 256 && ev.y[i] < 240 && ev.t[i] >= 0) {
            return Err(format!("event {i}: ATIS 40-bit records hold x below 256 and y below 240 (y 240 marks a time overflow), times from 0; ({}, {}, t {}) does not fit", ev.x[i], ev.y[i], ev.t[i]).into());
        }
        let last = ev.t.iter().copied().max().unwrap_or(0);
        if last >= 1 << 23 && (last - (1 << 23)) >> 13 >= MAX_MARKERS {
            return Err(format!("time {last} us needs more than {MAX_MARKERS} ATIS overflow markers; the format is for short recordings").into());
        }
        let mut w = std::io::BufWriter::new(std::fs::File::create(path)?);
        let mut wrap = 0i64;
        let mut bytes = 0u64;
        for i in 0..ev.len() {
            if ev.t[i] < wrap {
                return Err(format!("event {i}: time {} runs back past an ATIS overflow marker at {wrap}; the format cannot hold it", ev.t[i]).into());
            }
            while ev.t[i] - wrap >= 1 << 23 {
                w.write_all(&[0, 240, 0, 0, 0])?;
                wrap += 1 << 13;
                bytes += 5;
            }
            let low = (ev.t[i] - wrap) as u32;
            w.write_all(&[ev.x[i] as u8, ev.y[i] as u8, (ev.p[i] << 7) | (low >> 16) as u8, (low >> 8) as u8, low as u8])?;
            bytes += 5;
        }
        finish(w)?;
        Ok(bytes)
    }
    fn carries_header(&self) -> bool { false }
}
