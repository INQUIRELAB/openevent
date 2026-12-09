use crate::player::{Cursor, RawCursor, BIN_US};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use unievent_core::Sink;
use unievent_open::{Kind, Request};

pub const MAX_LIST_EVENTS: usize = 1 << 26;

static STARTUP: OnceLock<(PathBuf, Request)> = OnceLock::new();

pub fn set_startup(path: PathBuf, request: Request) {
    let _ = STARTUP.set((path, request));
}

fn request_for(path: &Path) -> Request {
    match STARTUP.get() {
        Some((p, r)) if p == path || std::fs::canonicalize(path).is_ok_and(|c| &c == p) => r.clone(),
        _ => Request { refuse_commands: true, ..Request::default() },
    }
}

pub enum FileCursor {
    Raw(RawCursor),
    List(ListCursor),
}

impl FileCursor {
    pub fn open(path: &Path) -> Result<FileCursor, String> {
        let request = request_for(path);
        let p = path.to_str().ok_or("The file name is not valid text.")?;
        let kind = unievent_open::detect(p, request.format.as_deref()).map_err(|e| format!("This file cannot be read: {e}"))?;
        if kind == Kind::Raw && !request.dataset_only() && request.stream.is_none() {
            return RawCursor::open(path).map(FileCursor::Raw);
        }
        ListCursor::open(p, &request).map(FileCursor::List)
    }
    pub fn events(&self) -> u64 {
        match self { FileCursor::Raw(c) => c.events, FileCursor::List(c) => c.t.len() as u64 }
    }
    pub fn holes(&self) -> u64 {
        match self { FileCursor::Raw(c) => c.holes, FileCursor::List(_) => 0 }
    }
    pub fn rate(&self) -> &[u32] {
        match self { FileCursor::Raw(c) => &c.tape, FileCursor::List(c) => &c.tape }
    }
    pub fn on_rate(&self) -> &[u32] {
        match self { FileCursor::Raw(c) => &c.on_tape, FileCursor::List(c) => &c.on_tape }
    }
    pub fn ledger(&self) -> &crate::state::Ledger {
        match self { FileCursor::Raw(c) => &c.ledger, FileCursor::List(c) => &c.ledger }
    }
    pub fn format(&self) -> &str {
        match self { FileCursor::Raw(_) => "raw", FileCursor::List(c) => &c.format }
    }
    fn inner(&self) -> &dyn Cursor {
        match self { FileCursor::Raw(c) => c, FileCursor::List(c) => c }
    }
    fn inner_mut(&mut self) -> &mut dyn Cursor {
        match self { FileCursor::Raw(c) => c, FileCursor::List(c) => c }
    }
}

impl Cursor for FileCursor {
    fn span(&self) -> (i64, i64) { self.inner().span() }
    fn seek(&mut self, t: i64) { self.inner_mut().seek(t) }
    fn feed(&mut self, upto: i64, f: &mut dyn FnMut(u16, u16, u8, i64)) -> bool { self.inner_mut().feed(upto, f) }
    fn bytes(&self) -> u64 { self.inner().bytes() }
    fn geometry(&self) -> (usize, usize) { self.inner().geometry() }
    fn tape(&self) -> Option<(i64, &[u32])> { self.inner().tape() }
}

pub struct ListCursor {
    x: Vec<u16>,
    y: Vec<u16>,
    p: Vec<u8>,
    t: Vec<i64>,
    index: Vec<(usize, i64)>,
    tape: Vec<u32>,
    on_tape: Vec<u32>,
    t0: i64,
    t1: i64,
    geo: (usize, usize),
    file_bytes: u64,
    pos: usize,
    format: String,
    ledger: crate::state::Ledger,
}

const LIST_CHUNK: usize = 1 << 16;

fn limited(request: &Request) -> Request {
    Request { max_events: Some(MAX_LIST_EVENTS as u64), ..request.clone() }
}

#[derive(Default)]
struct Columns {
    x: Vec<u16>,
    y: Vec<u16>,
    p: Vec<u8>,
    t: Vec<i64>,
    over: bool,
}

impl Columns {
    fn room(&mut self, n: usize) -> bool {
        self.over |= self.t.len() + n > MAX_LIST_EVENTS;
        !self.over
    }
}

impl Sink for Columns {
    fn cd(&mut self, x: u16, y: u16, p: u8, t: i64) {
        if self.room(1) {
            self.x.push(x);
            self.y.push(y);
            self.p.push(p);
            self.t.push(t);
        }
    }
    fn cd_vector(&mut self, x0: u16, y: u16, p: u8, t: i64, mut mask: u32) {
        while mask != 0 {
            self.cd(x0 + mask.trailing_zeros() as u16, y, p, t);
            mask &= mask - 1;
        }
    }
    fn cd_columns(&mut self, x: &[u16], y: &[u16], p: &[u8], t: &[i64]) {
        if self.room(t.len()) {
            self.x.extend_from_slice(x);
            self.y.extend_from_slice(y);
            self.p.extend_from_slice(p);
            self.t.extend_from_slice(t);
        }
    }
    fn trigger(&mut self, _: i64, _: u8, _: bool) {}
    fn others(&mut self, _: i64, _: u16, _: u32) {}
    fn clock_epoch(&mut self, _: unievent_core::ClockEpoch, _: i64) {}
    fn flush(&mut self) {}
}

impl ListCursor {
    pub fn open(path: &str, request: &Request) -> Result<ListCursor, String> {
        let mut cols = Columns::default();
        let opened = unievent_open::decode_all(path, &limited(request), unievent_evt::TimeBase::Absolute, &mut cols).map_err(|e| format!("This file cannot be read: {e}"))?;
        if cols.over {
            return Err(format!("This file holds more than {MAX_LIST_EVENTS} events, more than Studio plays from memory."));
        }
        if opened.time_unit != "us" {
            return Err("Studio plays microsecond times; this file was opened with nanosecond times.".into());
        }
        if cols.t.is_empty() {
            return Err("This file holds no events.".into());
        }
        let (t0, t1) = cols.t.iter().fold((i64::MAX, i64::MIN), |(a, b), &t| (a.min(t), b.max(t)));
        let (mut tape, mut on_tape) = (Vec::<u32>::new(), Vec::<u32>::new());
        for (&t, &p) in cols.t.iter().zip(&cols.p) {
            let b = ((t - t0) / BIN_US).max(0) as usize;
            if b < 1 << 22 {
                if tape.len() <= b {
                    tape.resize(b + 1, 0);
                    on_tape.resize(b + 1, 0);
                }
                tape[b] += 1;
                on_tape[b] += p as u32;
            }
        }
        let index = (0..cols.t.len()).step_by(LIST_CHUNK).map(|i| (i, cols.t[i])).collect();
        let (gw, gh) = opened.geometry.unwrap_or_else(|| {
            let w = cols.x.iter().max().map_or(1, |&v| v as u32 + 1);
            let h = cols.y.iter().max().map_or(1, |&v| v as u32 + 1);
            (w.min(u16::MAX as u32) as u16, h.min(u16::MAX as u32) as u16)
        });
        let sdk = &opened.ledger;
        let lost = sdk.events_lost();
        let ledger = crate::state::Ledger {
            sdk: Some(serde_json::from_str(&sdk.to_json()).map_err(|e| format!("The SDK loss ledger cannot be read: {e}"))?),
            events_lost: lost.lo(),
            events_lost_hi: lost.hi(),
            sdk_clean: sdk.is_clean_except_declared(),
            sdk_end_declared: !sdk.is_clean() && sdk.is_declared(),
            ..Default::default()
        };
        Ok(ListCursor {
            x: cols.x, y: cols.y, p: cols.p, t: cols.t, index, tape, on_tape, t0, t1,
            geo: (gw.max(1) as usize, gh.max(1) as usize),
            file_bytes: std::fs::metadata(path).map_or(0, |m| m.len()),
            pos: 0, format: opened.format.to_ascii_lowercase(), ledger,
        })
    }
}

impl Cursor for ListCursor {
    fn span(&self) -> (i64, i64) {
        (self.t0, self.t1)
    }
    fn seek(&mut self, t: i64) {
        let k = self.index.partition_point(|&(_, ft)| ft < t).saturating_sub(1);
        self.pos = self.index.get(k).map_or(0, |e| e.0);
    }
    fn feed(&mut self, upto: i64, f: &mut dyn FnMut(u16, u16, u8, i64)) -> bool {
        while self.pos < self.t.len() {
            let t = self.t[self.pos];
            if t > upto {
                return true;
            }
            f(self.x[self.pos], self.y[self.pos], self.p[self.pos], t);
            self.pos += 1;
        }
        false
    }
    fn bytes(&self) -> u64 {
        (self.file_bytes as u128 * self.pos as u128 / self.t.len().max(1) as u128) as u64
    }
    fn tape(&self) -> Option<(i64, &[u32])> {
        Some((self.t0, &self.tape))
    }
    fn geometry(&self) -> (usize, usize) {
        self.geo
    }
}

pub fn probe(path: &Path) -> Result<serde_json::Value, String> {
    use sha2::Digest;
    let mut c = FileCursor::open(path)?;
    let (mut n, mut sha) = (0u64, sha2::Sha256::new());
    c.feed(i64::MAX, &mut |x, y, p, t| {
        let mut b = [0u8; 16];
        b[0..2].copy_from_slice(&x.to_le_bytes());
        b[2..4].copy_from_slice(&y.to_le_bytes());
        b[4..6].copy_from_slice(&(p as i16).to_le_bytes());
        b[8..16].copy_from_slice(&t.to_le_bytes());
        sha.update(b);
        n += 1;
    });
    let (w, h) = c.geometry();
    Ok(serde_json::json!({ "path": path.display().to_string(), "format": c.format(), "events": n, "indexed_events": c.events(),
        "sha256": format!("{:x}", sha.finalize()), "geometry": [w, h], "ledger": c.ledger().json(false) }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn today_a_library_file_never_runs_a_plugin_command() {
        assert!(request_for(Path::new("/nowhere/upload.toy")).refuse_commands, "STUDIO_LIBRARY_FILES_REFUSE_PLUGIN_COMMANDS");
    }

    #[test]
    fn today_file_mode_plays_a_dataset_file_as_its_reader_decodes_it() {
        let dir = crate::test_root().join(format!("studio-filecur-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("events.aedat");
        let mut bytes = b"#!AER-DAT2.0\r\n# AEChip: DVS128\r\n".to_vec();
        for (address, t) in [((2u32 << 8) | (1 << 1) | 1, 10u32), ((3 << 8) | (5 << 1), 12), ((2 << 8) | (2 << 1) | 1, 30)] {
            bytes.extend_from_slice(&address.to_be_bytes());
            bytes.extend_from_slice(&t.to_be_bytes());
        }
        std::fs::write(&path, bytes).unwrap();
        let rd = unievent_datasets::open(&path, unievent_datasets::Options::default()).unwrap();
        let want: Vec<(u16, u16, u8, i64)> = (0..rd.events.len()).map(|i| (rd.events.x()[i], rd.events.y()[i], rd.events.p()[i], rd.events.t()[i])).collect();
        let mut c = FileCursor::open(&path).unwrap();
        let mut got = Vec::new();
        c.feed(i64::MAX, &mut |x, y, p, t| got.push((x, y, p, t)));
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!((c.events(), c.format()), (3, "aedat2"));
        assert_eq!(got, want, "STUDIO_FILE_MODE_MUST_PLAY_WHAT_THE_READER_DECODES");
    }

    #[test]
    fn today_file_mode_hands_its_event_limit_to_the_reader() {
        let r = limited(&Request { stream: Some("2".into()), ..Request::default() });
        assert_eq!((r.max_events, r.stream.as_deref()), (Some(MAX_LIST_EVENTS as u64), Some("2")), "STUDIO_MUST_LIMIT_EVENTS_BEFORE_LOADING");
    }
}
