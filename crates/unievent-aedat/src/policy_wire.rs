// Hand-built real IOHE/EVTS/FTAB fixture; derived from the existing fault-support builder.
fn encoded(bytes: &[u8], compression: i32) -> Vec<u8> {
    match compression {
        0 => bytes.to_vec(),
        1 => { use std::io::Write; let mut out=lz4_flex::frame::FrameEncoder::new(Vec::new());out.write_all(bytes).unwrap();out.finish().unwrap() },
        3 => zstd::stream::encode_all(bytes,1).unwrap(), _ => panic!("fixture compression")
    }
}
fn put(b: &mut [u8], at: usize, bytes: &[u8]) { b[at..at + bytes.len()].copy_from_slice(bytes); }
fn packet(times: &[i64], stream: i32) -> Vec<u8> {
    let mut b = vec![0; 40 + 16 * times.len()];
    let size = (b.len() - 4) as u32;
    put(&mut b, 0, &size.to_le_bytes()); put(&mut b, 4, &16u32.to_le_bytes()); put(&mut b, 8, b"EVTS");
    for (at, v) in [(12, 6u16), (14, 8), (16, 4)] { put(&mut b, at, &v.to_le_bytes()); }
    put(&mut b, 20, &8i32.to_le_bytes()); put(&mut b, 24, &12u32.to_le_bytes());
    put(&mut b, 36, &(times.len() as u32).to_le_bytes());
    for (i, t) in times.iter().enumerate() {
        put(&mut b, 40 + 16 * i, &t.to_le_bytes());
        put(&mut b, 48 + 16 * i, &((i % 7) as i16).to_le_bytes());
        put(&mut b, 50 + 16 * i, &((i % 11) as i16).to_le_bytes());
        b[52 + 16 * i] = (i % 2) as u8;
    }
    let mut out = stream.to_le_bytes().to_vec(); out.extend_from_slice(&(b.len() as i32).to_le_bytes()); out.extend(b); out
}

pub fn file(packets: &[(i32, Vec<i64>)], reset_capable: bool, compression: i32) -> Vec<u8> {
    let mut xml = String::from("<dv><node name=\"outInfo\">");
    for (id, name, kind) in [(0, "events0", "EVTS"), (1, "events1", "EVTS"), (2, "triggers", "TRIG")] {
        if id == 1 && !packets.iter().any(|p| p.0 == 1) || id == 2 && !reset_capable { continue; }
        xml.push_str(&format!("<node name=\"{id}\"><attr key=\"typeIdentifier\">{kind}</attr><attr key=\"originalOutputName\">{name}</attr></node>"));
    }
    xml.push_str("</node></dv>");
    let mut h = vec![0; 52 + xml.len() + 1]; let size = (h.len() - 4) as u32;
    put(&mut h, 0, &size.to_le_bytes()); put(&mut h, 4, &20u32.to_le_bytes()); put(&mut h, 8, b"IOHE");
    for (at, v) in [(12, 10u16), (14, 24), (16, 4), (18, 8), (20, 16)] { put(&mut h, at, &v.to_le_bytes()); }
    put(&mut h, 24, &12i32.to_le_bytes()); put(&mut h, 40, &8u32.to_le_bytes());
    put(&mut h, 48, &(xml.len() as u32).to_le_bytes()); put(&mut h, 52, xml.as_bytes());
    put(&mut h, 28, &compression.to_le_bytes());
    let mut out = b"#!AER-DAT4.0\r\n".to_vec(); out.extend(h);
    let mut entries = Vec::new();
    for (stream, times) in packets {
        let raw = packet(times, *stream); let b = encoded(&raw[8..], compression); let mut p = stream.to_le_bytes().to_vec(); p.extend_from_slice(&(b.len() as i32).to_le_bytes()); p.extend(b); entries.push((out.len() as i64 + 8, *stream, (p.len() - 8) as i32, times)); out.extend(p);
    }
    let table_at = out.len() as i64;
    put(&mut out, 14 + 32, &table_at.to_le_bytes());
    let mut f = vec![0; 40 + entries.len() * 4];
    put(&mut f, 4, &16u32.to_le_bytes()); put(&mut f, 8, b"FTAB");
    for (at, v) in [(12, 6u16), (14, 8), (16, 4)] { put(&mut f, at, &v.to_le_bytes()); }
    put(&mut f, 20, &8i32.to_le_bytes()); put(&mut f, 24, &12u32.to_le_bytes()); put(&mut f, 36, &(entries.len() as u32).to_le_bytes());
    for (i, (offset, stream, size, times)) in entries.iter().enumerate() {
        let vt = f.len(); f.extend_from_slice(&[0; 14]); while f.len() % 8 != 0 { f.push(0); }
        let t = f.len(); f.extend_from_slice(&[0; 48]);
        for (at, v) in [(0, 14u16), (2, 48), (4, 8), (6, 16), (8, 24), (10, 32), (12, 40)] { put(&mut f, vt + at, &v.to_le_bytes()); }
        put(&mut f, t, &((t - vt) as i32).to_le_bytes()); put(&mut f, t + 8, &offset.to_le_bytes());
        put(&mut f, t + 16, &stream.to_le_bytes()); put(&mut f, t + 20, &size.to_le_bytes());
        put(&mut f, t + 24, &(times.len() as i64).to_le_bytes());
        put(&mut f, t + 32, &times.first().copied().unwrap_or(0).to_le_bytes()); put(&mut f, t + 40, &times.last().copied().unwrap_or(0).to_le_bytes());
        let e = 40 + 4 * i; put(&mut f, e, &((t - e) as u32).to_le_bytes());
    }
    let size = (f.len() - 4) as u32; put(&mut f, 0, &size.to_le_bytes()); out.extend(encoded(&f, compression)); out
}
