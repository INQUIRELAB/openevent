use crate::common::{exact_ticks, geometry, ledger_for, no_breaks, parse_geometry, Columns, GEOMETRY_KEY};
use unievent_evidence::Stage;
use crate::registry::{EventSlice, Format, FormatReader, FormatWriter, ReaderEntry};
use crate::{Kind, OpenError, Opened, Request};
use std::io::Write;
use std::sync::Arc;
use unievent_core::Sink;
use unievent_evt::TimeBase;

const TIME_UNIT_KEY: &str = "event_vision_sdk.time_unit";
const CENTURY_US: i128 = 3_155_760_000_000_000;

pub(crate) fn entry() -> ReaderEntry {
    ReaderEntry {
        format: Format::new("csv").aliases(&["text", "txt"]).extensions(&["csv", "txt"]).describe("text events: t,x,y,p (header row names the order; headerless rows are t x y p)"),
        kind: Kind::Registered,
        reader: Some(Arc::new(Reader)),
    }
}

fn column(name: &str) -> Option<char> {
    match name.trim().to_ascii_lowercase().as_str() {
        "t" | "ts" | "time" | "timestamp" => Some('t'),
        "x" => Some('x'),
        "y" => Some('y'),
        "p" | "pol" | "polarity" => Some('p'),
        _ => None,
    }
}

fn fields(line: &str) -> Vec<&str> {
    if line.contains(',') { line.split(',').map(str::trim).collect() } else { line.split_whitespace().collect() }
}

pub(crate) struct Reader;

impl FormatReader for Reader {
    fn decode(&self, path: &str, req: &Request, _: TimeBase, sink: &mut dyn Sink) -> Result<Opened, OpenError> {
        if req.stream.is_some() || req.columns.is_some() || req.chip.is_some() || req.convention.is_some() || req.timestamp_unit.as_deref().is_some_and(|u| u != "us" && u != "ns") {
            return Err("a CSV file holds one event list; stream, columns, chip and convention do not apply (a header row names the columns), and timestamp_unit is us or ns".into());
        }
        let nanos = req.timestamp_unit.as_deref() == Some("ns");
        let text = std::fs::read_to_string(path).map_err(|e| match e.kind() {
            std::io::ErrorKind::InvalidData => OpenError::from("CSV file is not UTF-8 text"),
            _ => OpenError::Io(e),
        })?;
        let mut stated = None;
        // Without drop_columns, a header column that is not t, x, y or p is read past and declared; drop_columns names
        // exactly the columns to drop, so drop_columns=[] refuses any other.
        let named = req.drop_columns.is_some();
        let drop = req.drop_columns.as_deref().unwrap_or(&[]);
        let mut dropped: Vec<(usize, String)> = Vec::new();
        let mut header = Vec::new();
        let mut order: Option<Vec<Option<char>>> = None;
        let mut stored = None;
        let mut rows: Vec<(usize, &str)> = Vec::new();
        for (n, line) in text.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() { continue; }
            if let Some(c) = line.strip_prefix('#') {
                if let Some((k, v)) = c.split_once(':') {
                    let (k, v) = (k.trim(), v.trim());
                    if k == GEOMETRY_KEY {
                        stored = Some(parse_geometry(v).ok_or_else(|| format!("line {}: {GEOMETRY_KEY} needs WIDTHxHEIGHT, got {v:?}", n + 1))?);
                    }
                    if k == TIME_UNIT_KEY {
                        stated = Some(v.to_string());
                    }
                    header.push((k.to_string(), v.to_string()));
                }
                continue;
            }
            if order.is_none() && rows.is_empty() && line.bytes().any(|b| b.is_ascii_alphabetic()) {
                let names = fields(line);
                if !drop.is_empty() {
                    if let Some((i, n)) = names.iter().enumerate().find(|&(i, n)| column(n).is_none() && names[..i].contains(n)) {
                        return Err(format!("CSV header {line:?} names the column {n:?} twice (again at column {i}); drop_columns cannot tell the copies apart").into());
                    }
                }
                for d in drop {
                    let d = d.trim();
                    if column(d).is_some() { return Err(format!("drop_columns names {d:?}, an event column; t, x, y and p are never dropped").into()); }
                    if !names.contains(&d) { return Err(format!("drop_columns names {d:?}, which the CSV header {line:?} does not hold").into()); }
                }
                let cols: Vec<Option<char>> = names.iter().map(|n| match column(n) {
                    Some(c) => Ok(Some(c)),
                    None if !named || drop.iter().any(|d| d.trim() == *n) => Ok(None),
                    None => Err(format!("CSV column {n:?} is not t, x, y or p; refusing to discard it")),
                }).collect::<Result<_, _>>()?;
                let mut sorted: Vec<char> = cols.iter().flatten().copied().collect();
                sorted.sort_unstable();
                if sorted != ['p', 't', 'x', 'y'] { return Err(format!("CSV header {line:?} must name t, x, y and p once each").into()); }
                dropped = names.iter().enumerate().filter(|&(i, _)| cols[i].is_none()).map(|(i, n)| (i, n.to_string())).collect();
                if !named && !dropped.is_empty() {
                    header.push(("csv.ignored_columns".into(), dropped.iter().map(|(_, n)| n.as_str()).collect::<Vec<_>>().join(" ")));
                }
                order = Some(cols);
                continue;
            }
            rows.push((n + 1, line));
        }
        let order = match order {
            Some(o) => o,
            None if !drop.is_empty() => return Err("drop_columns names columns, and this CSV file has no header row naming them".into()),
            None => { header.push(("csv.columns".into(), "t x y p (headerless)".into())); vec![Some('t'), Some('x'), Some('y'), Some('p')] }
        };
        let g = geometry(stored, req.geometry, "CSV")?;
        let assumed = req.time_unit.is_none() && stated.is_none();
        let unit = req.time_unit.as_deref().or(stated.as_deref()).unwrap_or("us");
        let at = |c: char| order.iter().position(|&o| o == Some(c)).unwrap();
        let (it, ix, iy, ip) = (at('t'), at('x'), at('y'), at('p'));
        let mut cols = Columns::with_capacity(rows.len());
        let mut discarded = vec![0u64; dropped.len()];
        let (mut lo, mut hi) = (i64::MAX, i64::MIN);
        for (row, (line_no, line)) in rows.iter().enumerate() {
            let f = fields(line);
            if f.len() != order.len() { return Err(format!("line {line_no}: {} fields, expected {}", f.len(), order.len()).into()); }
            for (b, (i, _)) in discarded.iter_mut().zip(&dropped) { *b += f[*i].len() as u64; }
            let int = |i: usize, what: &str| f[i].parse::<i64>().map_err(|_| OpenError::from(format!("line {line_no}: {what} {:?} is not an integer", f[i])));
            let t = exact_ticks(f[it], unit, nanos).map_err(|e| format!("line {line_no}: {e}"))?;
            (lo, hi) = (lo.min(t), hi.max(t));
            cols.push(row, int(ix, "x")?, int(iy, "y")?, int(ip, "p")?, t, g).map_err(|e| format!("line {line_no}: {e}"))?;
        }
        if assumed && rows.len() > 1 {
            let span = (hi as i128 - lo as i128) / if nanos { 1000 } else { 1 };
            if span > CENTURY_US {
                return Err(format!("CSV timestamps read in the assumed time unit us span over a century ({span} us over {} rows); the time unit us is implausible for this file: pass time_unit (us, ns, ms or s)", rows.len()).into());
            }
        }
        let mut ledger = ledger_for(path)?;
        for ((i, name), bytes) in dropped.iter().zip(discarded) {
            ledger.drop_column(Stage::Decode, name.as_str(), *i as u64, rows.len() as u64, bytes);
        }
        if assumed {
            ledger.anomaly(Stage::Decode, "time_unit_assumed_us", rows.len() as u64);
        }
        header.retain(|(k, _)| k != TIME_UNIT_KEY);
        let mut opened = cols.deliver_with(ledger, true, "CSV", g, header, sink)?;
        if nanos { opened.time_unit = "ns"; }
        Ok(opened)
    }
}

pub(crate) struct Writer;

impl FormatWriter for Writer {
    fn write(&self, path: &str, ev: &EventSlice<'_>, header: &[(String, String)]) -> Result<u64, OpenError> {
        no_breaks(header, "CSV")?;
        let mut w = std::io::BufWriter::new(std::fs::File::create(path)?);
        writeln!(w, "# {GEOMETRY_KEY}: {}x{}", ev.geometry.width, ev.geometry.height)?;
        writeln!(w, "# {TIME_UNIT_KEY}: us")?;
        for (k, v) in header.iter().filter(|(k, _)| k != GEOMETRY_KEY && k != TIME_UNIT_KEY) {
            if k.contains(':') { return Err(format!("CSV header key {k:?} cannot hold ':'").into()); }
            writeln!(w, "# {k}: {v}")?;
        }
        writeln!(w, "t,x,y,p")?;
        let mut line = String::new();
        let mut bytes = 0u64;
        for i in 0..ev.len() {
            line.clear();
            use std::fmt::Write as _;
            let _ = writeln!(line, "{},{},{},{}", ev.t[i], ev.x[i], ev.y[i], ev.p[i]);
            bytes += line.len() as u64;
            w.write_all(line.as_bytes())?;
        }
        w.into_inner().map_err(|e| e.into_error())?.sync_all()?;
        Ok(bytes)
    }
}
