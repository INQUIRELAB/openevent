use crate::common::{geometry, parse_geometry, Columns, GEOMETRY_KEY};
use crate::fb::{finish, F, N, T};
use crate::registry::{EventSlice, Format, FormatReader, FormatWriter, ReaderEntry};
use crate::{Kind, OpenError, Opened, Request};
use std::io::Write;
use std::sync::Arc;
use unievent_core::Sink;
use unievent_evt::TimeBase;

const MAGIC: &[u8] = b"ARROW1";
const BATCH: usize = 1 << 20;
const V5: i16 = 4;

pub(crate) fn entry() -> ReaderEntry {
    ReaderEntry {
        format: Format::new("arrow").aliases(&["ipc", "feather"]).extensions(&["arrow", "feather", "ipc"]).magic(&[MAGIC]).describe("Arrow IPC file: integer columns t, x, y, p, uncompressed"),
        kind: Kind::Registered,
        reader: Some(Arc::new(Reader)),
    }
}

fn kv(k: &str, v: &str) -> N { N::Table(vec![F::Off(N::Str(k.as_bytes().to_vec())), F::Off(N::Str(v.as_bytes().to_vec()))]) }

fn field(name: &str, bits: i32, signed: bool) -> N {
    N::Table(vec![
        F::Off(N::Str(name.as_bytes().to_vec())),
        F::U8(0),
        F::U8(2),
        F::Off(N::Table(vec![F::I32(bits), F::U8(signed as u8)])),
        F::None,
        F::Off(N::Offs(Vec::new())),
    ])
}

const COLUMNS: [(&str, i32, bool); 4] = [("t", 64, true), ("x", 16, false), ("y", 16, false), ("p", 8, false)];

fn schema(header: &[(String, String)]) -> N {
    N::Table(vec![
        F::I16(0),
        F::Off(N::Offs(COLUMNS.iter().map(|&(n, b, s)| field(n, b, s)).collect())),
        F::Off(N::Offs(header.iter().map(|(k, v)| kv(k, v)).collect())),
    ])
}

fn message(header_type: u8, header: N, body: i64) -> Vec<u8> {
    let fb = finish(N::Table(vec![F::I16(V5), F::U8(header_type), F::Off(header), F::I64(body)]), None, false);
    let mut out = Vec::with_capacity(8 + fb.len());
    out.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
    out.extend_from_slice(&(fb.len() as i32).to_le_bytes());
    out.extend_from_slice(&fb);
    out
}

fn pair(a: i64, b: i64) -> Vec<u8> { [a.to_le_bytes(), b.to_le_bytes()].concat() }

pub(crate) struct Writer;

impl FormatWriter for Writer {
    fn write(&self, path: &str, ev: &EventSlice<'_>, header: &[(String, String)]) -> Result<u64, OpenError> {
        let mut meta: Vec<(String, String)> = vec![(GEOMETRY_KEY.into(), format!("{}x{}", ev.geometry.width, ev.geometry.height))];
        meta.extend(header.iter().filter(|(k, _)| k != GEOMETRY_KEY).cloned());
        let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
        let mut at = 8u64;
        f.write_all(b"ARROW1\0\0")?;
        let s = message(1, schema(&meta), 0);
        f.write_all(&s)?;
        at += s.len() as u64;
        let mut blocks = Vec::new();
        let mut bytes = 0u64;
        let starts: Vec<usize> = if ev.len() == 0 { vec![0] } else { (0..ev.len()).step_by(BATCH).collect() };
        for start in starts {
            let end = (start + BATCH).min(ev.len());
            let n = (end - start) as i64;
            let cols: [Vec<u8>; 4] = [
                ev.t[start..end].iter().flat_map(|v| v.to_le_bytes()).collect(),
                ev.x[start..end].iter().flat_map(|v| v.to_le_bytes()).collect(),
                ev.y[start..end].iter().flat_map(|v| v.to_le_bytes()).collect(),
                ev.p[start..end].to_vec(),
            ];
            let (mut nodes, mut buffers, mut body) = (Vec::new(), Vec::new(), Vec::new());
            for c in &cols {
                nodes.extend(pair(n, 0));
                buffers.extend(pair(body.len() as i64, 0));
                buffers.extend(pair(body.len() as i64, c.len() as i64));
                body.extend_from_slice(c);
                while body.len() % 8 != 0 { body.push(0); }
            }
            let batch = N::Table(vec![F::I64(n), F::Off(N::Structs(nodes, 16, 8)), F::Off(N::Structs(buffers, 16, 8))]);
            let m = message(3, batch, body.len() as i64);
            blocks.extend_from_slice(&(at as i64).to_le_bytes());
            blocks.extend_from_slice(&(m.len() as i32).to_le_bytes());
            blocks.extend_from_slice(&[0; 4]);
            blocks.extend_from_slice(&(body.len() as i64).to_le_bytes());
            f.write_all(&m)?;
            f.write_all(&body)?;
            at += (m.len() + body.len()) as u64;
            bytes += body.len() as u64;
        }
        f.write_all(&0xFFFF_FFFFu32.to_le_bytes())?;
        f.write_all(&0i32.to_le_bytes())?;
        let footer = finish(N::Table(vec![F::I16(V5), F::Off(schema(&meta)), F::Off(N::Structs(Vec::new(), 24, 8)), F::Off(N::Structs(blocks, 24, 8))]), None, false);
        f.write_all(&footer)?;
        f.write_all(&(footer.len() as i32).to_le_bytes())?;
        f.write_all(MAGIC)?;
        f.into_inner().map_err(|e| e.into_error())?.sync_all()?;
        Ok(bytes)
    }
}

fn i64_at(b: &[u8], at: usize) -> Result<i64, String> {
    b.get(at..at + 8).map(|s| i64::from_le_bytes(s.try_into().unwrap())).ok_or_else(|| "Arrow structure out of range".into())
}

fn col_name(n: &str) -> Option<char> {
    match n.to_ascii_lowercase().as_str() {
        "t" | "ts" | "time" | "timestamp" => Some('t'),
        "x" => Some('x'),
        "y" => Some('y'),
        "p" | "pol" | "polarity" => Some('p'),
        _ => None,
    }
}

fn parse(bytes: &[u8]) -> Result<(Vec<(String, String)>, [Vec<i64>; 4]), String> {
    if bytes.len() < 22 || !bytes.starts_with(MAGIC) || !bytes.ends_with(MAGIC) {
        return Err("not an Arrow IPC file: ARROW1 must open and close it (the stream format is not read)".into());
    }
    let flen = i32::from_le_bytes(bytes[bytes.len() - 10..bytes.len() - 6].try_into().unwrap());
    let fstart = usize::try_from(flen).ok().and_then(|l| (bytes.len() - 10).checked_sub(l)).filter(|&s| s >= 8).ok_or("Arrow footer length out of range")?;
    let footer = T::root(&bytes[fstart..bytes.len() - 10])?;
    let schema = footer.table(1)?.ok_or("Arrow footer has no schema")?;
    if schema.i16(0, 0)? != 0 { return Err("big-endian Arrow files are not read".into()); }
    let mut order = Vec::new();
    for f in schema.tables(1)? {
        let name = f.string(0)?.unwrap_or("");
        let c = col_name(name).ok_or_else(|| format!("Arrow column {name:?} is not t, x, y or p; refusing to discard it"))?;
        if f.u8(2, 0)? != 2 { return Err(format!("Arrow column {name:?} is not an integer column")); }
        let ty = f.table(3)?.ok_or("Arrow Int type missing")?;
        let (bits, signed) = (ty.i32(0, 0)?, ty.u8(1, 0)? != 0);
        if !matches!(bits, 8 | 16 | 32 | 64) { return Err(format!("Arrow column {name:?} has bit width {bits}")); }
        if f.table(4)?.is_some() { return Err(format!("Arrow column {name:?} is dictionary encoded")); }
        order.push((c, bits as usize / 8, signed));
    }
    let mut seen: Vec<char> = order.iter().map(|o| o.0).collect();
    seen.sort_unstable();
    if seen != ['p', 't', 'x', 'y'] { return Err("an Arrow event file needs columns t, x, y and p once each".into()); }
    let mut header = Vec::new();
    for m in schema.tables(2)? {
        header.push((m.string(0)?.unwrap_or("").to_string(), m.string(1)?.unwrap_or("").to_string()));
    }
    if footer.vector(2)?.is_some_and(|(_, n)| n > 0) { return Err("Arrow dictionaries are not read".into()); }
    let mut cols: [Vec<i64>; 4] = Default::default();
    let Some((blocks, n)) = footer.vector(3)? else { return Ok((header, cols)) };
    for k in 0..n {
        let b = blocks + 24 * k;
        let fb = &bytes[fstart..];
        let (off, mlen, blen) = (i64_at(fb, b)?, i32::from_le_bytes(fb.get(b + 8..b + 12).ok_or("Arrow block out of range")?.try_into().unwrap()), i64_at(fb, b + 16)?);
        let off = usize::try_from(off).map_err(|_| "Arrow block offset negative")?;
        let mlen = usize::try_from(mlen).map_err(|_| "Arrow block metadata length negative")?;
        let blen = usize::try_from(blen).map_err(|_| "Arrow block body length negative")?;
        let meta = off.checked_add(mlen).and_then(|end| bytes.get(off..end)).ok_or("Arrow block out of range")?;
        let fbuf = if meta.starts_with(&[0xFF; 4]) { meta.get(8..) } else { meta.get(4..) }.ok_or("Arrow block metadata shorter than its prefix")?;
        let msg = T::root(fbuf)?;
        if msg.u8(1, 0)? != 3 { return Err("Arrow block is not a record batch".into()); }
        let rb = msg.table(2)?.ok_or("Arrow record batch missing")?;
        if rb.table(3)?.is_some() { return Err("compressed Arrow record batches are not read; write the file uncompressed".into()); }
        let rows = usize::try_from(rb.i64(0, 0)?).map_err(|_| "negative Arrow row count")?;
        let body = (off + mlen).checked_add(blen).and_then(|end| bytes.get(off + mlen..end)).ok_or("Arrow body out of range")?;
        let (nodes, nn) = rb.vector(1)?.ok_or("Arrow record batch has no field nodes")?;
        let (bufs, nb) = rb.vector(2)?.ok_or("Arrow record batch has no buffers")?;
        if nn != order.len() || nb != 2 * order.len() { return Err("Arrow record batch does not match its schema".into()); }
        for (i, &(c, width, signed)) in order.iter().enumerate() {
            let (len, nulls) = (i64_at(fbuf, nodes + 16 * i)?, i64_at(fbuf, nodes + 16 * i + 8)?);
            if len as usize != rows { return Err("Arrow column length differs from its batch".into()); }
            if nulls != 0 { return Err(format!("Arrow column {c} holds {nulls} nulls; an event has every field")); }
            let (bo, bl) = (usize::try_from(i64_at(fbuf, bufs + 32 * i + 16)?), usize::try_from(i64_at(fbuf, bufs + 32 * i + 24)?));
            let data = bo.ok().zip(bl.ok()).and_then(|(bo, bl)| body.get(bo..bo.checked_add(bl)?)).ok_or("Arrow buffer out of range")?;
            if rows.checked_mul(width).is_none_or(|need| data.len() < need) { return Err("Arrow buffer shorter than its column".into()); }
            let slot = ['t', 'x', 'y', 'p'].iter().position(|&o| o == c).unwrap();
            cols[slot].extend(data[..rows * width].chunks_exact(width).map(|v| {
                let mut a = [0u8; 8];
                a[..width].copy_from_slice(v);
                let u = u64::from_le_bytes(a);
                if signed { let s = 64 - 8 * width as u32; ((u << s) as i64) >> s } else { u as i64 }
            }));
        }
    }
    Ok((header, cols))
}

pub(crate) struct Reader;

impl FormatReader for Reader {
    fn decode(&self, path: &str, req: &Request, _: TimeBase, sink: &mut dyn Sink) -> Result<Opened, OpenError> {
        if req.stream.is_some() || req.columns.is_some() || req.chip.is_some() || req.convention.is_some() || req.time_unit.is_some() || req.timestamp_unit.as_deref().is_some_and(|u| u != "us") {
            return Err("an Arrow event file holds microsecond columns named t, x, y, p; stream, columns, chip, convention and time units do not apply".into());
        }
        let bytes = std::fs::read(path)?;
        let (header, [t, x, y, p]) = parse(&bytes).map_err(|e| OpenError::from(format!("Arrow: {e}")))?;
        let stored = header.iter().find(|(k, _)| k == GEOMETRY_KEY).map(|(_, v)| parse_geometry(v).ok_or_else(|| format!("Arrow {GEOMETRY_KEY} needs WIDTHxHEIGHT, got {v:?}"))).transpose()?;
        let g = geometry(stored, req.geometry, "Arrow")?;
        let mut cols = Columns::with_capacity(t.len());
        for i in 0..t.len() {
            cols.push(i, x[i], y[i], p[i], t[i], g)?;
        }
        cols.deliver(path, "Arrow IPC", g, header, sink)
    }
}
