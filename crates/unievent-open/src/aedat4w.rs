use crate::fb::{finish, F, N};
use crate::registry::{EventSlice, FormatWriter};
use crate::OpenError;
use std::io::Write;

const PACKET: usize = 8192;

fn escape(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;")
}

fn unescape(s: &str) -> String {
    s.replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", "\"").replace("&apos;", "'").replace("&amp;", "&")
}

fn info_xml(w: u16, h: u16, header: &[(String, String)]) -> String {
    let mut x = format!(concat!(
        "<dv version=\"2.0\">\n",
        "    <node name=\"outInfo\" path=\"/outInfo/\">\n",
        "        <node name=\"0\" path=\"/outInfo/0/\">\n",
        "            <attr key=\"compression\" type=\"string\">NONE</attr>\n",
        "            <attr key=\"originalModuleName\" type=\"string\">event-vision-sdk</attr>\n",
        "            <attr key=\"originalOutputName\" type=\"string\">events</attr>\n",
        "            <attr key=\"typeDescription\" type=\"string\">Array of events (polarity ON/OFF).</attr>\n",
        "            <attr key=\"typeIdentifier\" type=\"string\">EVTS</attr>\n",
        "            <node name=\"info\" path=\"/outInfo/0/info/\">\n",
        "                <attr key=\"sizeX\" type=\"int\">{}</attr>\n",
        "                <attr key=\"sizeY\" type=\"int\">{}</attr>\n",
        "                <attr key=\"source\" type=\"string\">event-vision-sdk</attr>\n",
        "            </node>\n"), w, h);
    if !header.is_empty() {
        x.push_str("            <node name=\"event-vision-sdk\" path=\"/outInfo/0/event_vision_sdk/\">\n");
        for (k, v) in header {
            x.push_str(&format!("                <attr key=\"{}\" type=\"string\">{}</attr>\n", escape(k), escape(v)));
        }
        x.push_str("            </node>\n");
    }
    x.push_str("        </node>\n    </node>\n</dv>\n");
    x
}

pub fn header_of(xml: &str) -> Vec<(String, String)> {
    let Some(start) = xml.find("<node name=\"event-vision-sdk\"") else { return Vec::new() };
    let body = &xml[start..];
    let body = &body[..body.find("</node>").unwrap_or(body.len())];
    let mut out = Vec::new();
    let mut rest = body;
    while let Some(i) = rest.find("<attr key=\"") {
        rest = &rest[i + 11..];
        let Some(k_end) = rest.find('"') else { break };
        let key = unescape(&rest[..k_end]);
        let Some(v_start) = rest.find('>') else { break };
        let Some(v_end) = rest.find("</attr>") else { break };
        out.push((key, unescape(&rest[v_start + 1..v_end])));
        rest = &rest[v_end..];
    }
    out
}

fn io_header(xml: &str, table_at: i64) -> Vec<u8> {
    finish(N::Table(vec![F::I32(0), F::I64(table_at), F::Off(N::Str(xml.as_bytes().to_vec()))]), Some(b"IOHE"), true)
}

pub(crate) struct Writer;

impl FormatWriter for Writer {
    fn write(&self, path: &str, ev: &EventSlice<'_>, header: &[(String, String)]) -> Result<u64, OpenError> {
        if let Some(i) = (0..ev.len()).find(|&i| ev.x[i] > i16::MAX as u16 || ev.y[i] > i16::MAX as u16) {
            return Err(format!("event {i}: AEDAT4 coordinates are 16-bit signed; ({},{}) does not fit", ev.x[i], ev.y[i]).into());
        }
        if let Some(i) = (1..ev.len()).find(|&i| ev.t[i] < ev.t[i - 1]) {
            return Err(format!("event {i}: time {} runs back from {}; AEDAT4 readers seek by each packet's time range, so the file would read differently outside event-vision-sdk", ev.t[i], ev.t[i - 1]).into());
        }
        let (w, h) = (ev.geometry.width, ev.geometry.height);
        if w > i16::MAX as u16 || h > i16::MAX as u16 { return Err("AEDAT4 sizeX and sizeY are 16-bit signed".into()); }
        let xml = info_xml(w, h, header);
        let head_len = 14 + io_header(&xml, 0).len() as i64;
        let mut packets = Vec::new();
        let mut table = Vec::new();
        let mut at = head_len;
        for start in (0..ev.len()).step_by(PACKET) {
            let end = (start + PACKET).min(ev.len());
            let mut elems = Vec::with_capacity(16 * (end - start));
            for i in start..end {
                elems.extend_from_slice(&ev.t[i].to_le_bytes());
                elems.extend_from_slice(&(ev.x[i] as i16).to_le_bytes());
                elems.extend_from_slice(&(ev.y[i] as i16).to_le_bytes());
                elems.extend_from_slice(&[ev.p[i], 0, 0, 0]);
            }
            let body = finish(N::Table(vec![F::Off(N::Structs(elems, 16, 8))]), Some(b"EVTS"), true);
            let mut info = Vec::with_capacity(8);
            info.extend_from_slice(&0i32.to_le_bytes());
            info.extend_from_slice(&(body.len() as i32).to_le_bytes());
            table.push(N::Table(vec![F::I64(at + 8), F::Struct(info, 4), F::I64((end - start) as i64), F::I64(ev.t[start]), F::I64(ev.t[end - 1])]));
            at += 8 + body.len() as i64;
            packets.push(body);
        }
        let table = finish(N::Table(vec![F::Off(N::Offs(table))]), Some(b"FTAB"), true);
        let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
        f.write_all(unievent_aedat::AEDAT4_MAGIC)?;
        f.write_all(&io_header(&xml, at))?;
        let mut bytes = 0u64;
        for body in &packets {
            f.write_all(&0i32.to_le_bytes())?;
            f.write_all(&(body.len() as i32).to_le_bytes())?;
            f.write_all(body)?;
            bytes += 8 + body.len() as u64;
        }
        f.write_all(&table)?;
        f.into_inner().map_err(|e| e.into_error())?.sync_all()?;
        Ok(bytes)
    }
}
