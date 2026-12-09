use crate::{read_into, OpenError, Request};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::io::Read;
use unievent_core::Geometry;
use unievent_evidence::{LedgerState, LossLedger};
use unievent_evt::TimeBase;
use unievent_stream::{EventBatch, EventSlice};

pub const SCHEMA: &str = "event_vision_sdk.seal";
pub const VERSION: u64 = 3;
pub const WINDOW_US: u64 = 50_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Window {
    pub count: u64,
    pub hash: [u8; 16],
}

impl Window {
    pub fn empty() -> Window {
        Window { count: 0, hash: Sha256::new().finalize()[..16].try_into().unwrap() }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Declared {
    pub format: String,
    pub geometry: Option<(u16, u16)>,
    pub time_unit: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Seal {
    pub file_size: u64,
    pub sha256: String,
    pub declared: Declared,
    pub first_origin: i64,
    pub window_us: u64,
    pub t0: i64,
    pub windows: Vec<Window>,
    pub first: Vec<[u8; 16]>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    Exact,
    Changed,
    Unsealed,
    Kept,
    Suspect,
    Unknown,
}

impl Verdict {
    pub fn as_str(self) -> &'static str {
        match self {
            Verdict::Exact => "exact",
            Verdict::Changed => "changed",
            Verdict::Unsealed => "unsealed",
            Verdict::Kept => "kept",
            Verdict::Suspect => "suspect",
            Verdict::Unknown => "unknown",
        }
    }

    pub fn accepted(self) -> bool {
        matches!(self, Verdict::Exact | Verdict::Kept)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WindowVerdict {
    pub index: i64,
    pub start_us: i64,
    pub end_us: i64,
    pub verdict: Verdict,
    pub count: u64,
    pub sealed: Option<u64>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Certificate {
    pub mode: &'static str,
    pub window_us: u64,
    pub t0: i64,
    pub file_identical: Option<bool>,
    pub state: Option<&'static str>,
    pub time_base: &'static str,
    pub metadata_changed: Vec<String>,
    pub verdicts: Vec<WindowVerdict>,
}

pub const SEAL_BASES: &[&str] = &["absolute", "first"];

pub fn base_name(base: TimeBase) -> &'static str {
    match base {
        TimeBase::Absolute => "absolute",
        TimeBase::FirstTimeHigh => "first",
    }
}

fn width(window_us: u64) -> Result<i64, OpenError> {
    match i64::try_from(window_us) {
        Ok(w) if w > 0 => Ok(w),
        _ => Err(format!("window_us must be a positive whole number of microseconds, got {window_us}").into()),
    }
}

pub fn origin(ev: &EventSlice<'_>, window_us: u64) -> Result<Option<i64>, OpenError> {
    let w = width(window_us)?;
    Ok(ev.t.iter().min().map(|&m| m.div_euclid(w) * w))
}

pub fn digest(ev: &EventSlice<'_>, times: &[i64], t0: i64, window_us: u64) -> Result<BTreeMap<i64, Window>, OpenError> {
    let w = width(window_us)?;
    let mut open: BTreeMap<i64, (u64, Sha256)> = BTreeMap::new();
    let mut cur: Option<(i64, u64, Sha256)> = None;
    let mut buf: Vec<u8> = Vec::with_capacity(1 << 16);
    for i in 0..ev.t.len() {
        let k = (ev.t[i] - t0).div_euclid(w);
        if cur.as_ref().map(|c| c.0) != Some(k) {
            if let Some((ck, n, mut h)) = cur.take() {
                h.update(&buf);
                buf.clear();
                open.insert(ck, (n, h));
            }
            let (n, h) = open.remove(&k).unwrap_or_else(|| (0, Sha256::new()));
            cur = Some((k, n, h));
        }
        let c = cur.as_mut().unwrap();
        c.1 += 1;
        buf.extend_from_slice(&ev.x[i].to_le_bytes());
        buf.extend_from_slice(&ev.y[i].to_le_bytes());
        buf.push(ev.p[i]);
        buf.extend_from_slice(&times[i].to_le_bytes());
        if buf.len() >= 1 << 16 {
            c.2.update(&buf);
            buf.clear();
        }
    }
    if let Some((ck, n, mut h)) = cur {
        h.update(&buf);
        open.insert(ck, (n, h));
    }
    Ok(open.into_iter().map(|(k, (count, h))| (k, Window { count, hash: h.finalize()[..16].try_into().unwrap() })).collect())
}

pub fn file_identity(path: &str) -> Result<(u64, String), OpenError> {
    let mut f = std::fs::File::open(path)?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    let mut size = 0u64;
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        size += n as u64;
        h.update(&buf[..n]);
    }
    Ok((size, hex(&h.finalize())))
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|v| format!("{v:02x}")).collect()
}

fn unhex16(s: &str) -> Option<[u8; 16]> {
    if s.len() != 32 {
        return None;
    }
    let mut out = [0u8; 16];
    for (i, o) in out.iter_mut().enumerate() {
        *o = u8::from_str_radix(s.get(2 * i..2 * i + 2)?, 16).ok()?;
    }
    Some(out)
}

fn first_origin(ev: &EventSlice<'_>, first: &[i64]) -> Option<i64> {
    (first.len() == ev.t.len()).then(|| ev.t.first().zip(first.first()).map(|(a, f)| a - f)).flatten()
}

fn geometry_text(g: Option<(u16, u16)>) -> String {
    g.map_or_else(|| "none".to_string(), |(w, h)| format!("{w}x{h}"))
}

pub fn seal_events(ev: &EventSlice<'_>, first: &[i64], window_us: u64, identity: (u64, String), declared: Declared) -> Result<Seal, OpenError> {
    let t0 = origin(ev, window_us)?.ok_or_else(|| OpenError::from("the file holds no events, so it has no windows to seal".to_string()))?;
    let first_origin = first_origin(ev, first).ok_or_else(|| OpenError::from(format!("the default time base read {} events and the absolute read {}, so the file cannot be sealed for both", first.len(), ev.t.len())))?;
    let got = digest(ev, ev.t, t0, window_us)?;
    let alt = digest(ev, first, t0, window_us)?;
    let last = *got.keys().next_back().unwrap();
    let windows = (0..=last).map(|k| got.get(&k).copied().unwrap_or_else(Window::empty)).collect();
    let first = (0..=last).map(|k| alt.get(&k).copied().unwrap_or_else(Window::empty).hash).collect();
    Ok(Seal { file_size: identity.0, sha256: identity.1, declared, first_origin, window_us, t0, windows, first })
}

fn verdict(k: i64, t0: i64, w: i64, verdict: Verdict, count: u64, sealed: Option<u64>) -> WindowVerdict {
    WindowVerdict { index: k, start_us: t0 + k * w, end_us: t0 + (k + 1) * w, verdict, count, sealed }
}

pub fn metadata_changes(seal: &Seal, declared: &Declared, ev: &EventSlice<'_>, first: Option<&[i64]>) -> Vec<String> {
    let (s, d) = (&seal.declared, declared);
    let mut out = Vec::new();
    if s.format != d.format {
        out.push(format!("format {} -> {}", s.format, d.format));
    }
    if s.geometry != d.geometry {
        out.push(format!("geometry {} -> {}", geometry_text(s.geometry), geometry_text(d.geometry)));
    }
    if s.time_unit != d.time_unit {
        out.push(format!("time_unit {} -> {}", s.time_unit, d.time_unit));
    }
    if let Some(first) = first {
        if first.len() != ev.t.len() {
            out.push(format!("the default time base read {} events and the absolute read {}", first.len(), ev.t.len()));
        } else if let Some(o) = first_origin(ev, first).filter(|&o| o != seal.first_origin) {
            out.push(format!("first time base origin {} -> {o}", seal.first_origin));
        }
    }
    out
}

pub fn certify_seal(ev: &EventSlice<'_>, first: Option<&[i64]>, seal: &Seal, identity: Option<&(u64, String)>, declared: &Declared) -> Result<Certificate, OpenError> {
    let w = width(seal.window_us)?;
    let metadata_changed = metadata_changes(seal, declared, ev, first);
    let (times, time_base) = match first {
        Some(f) if f.len() == ev.t.len() => (f, "first"),
        Some(_) => (ev.t, "first"),
        None => (ev.t, "absolute"),
    };
    let got = digest(ev, times, seal.t0, seal.window_us)?;
    let mut verdicts: Vec<WindowVerdict> = got.range(..0).map(|(&k, g)| verdict(k, seal.t0, w, Verdict::Unsealed, g.count, None)).collect();
    for (k, sealed) in seal.windows.iter().enumerate() {
        let want = Window { count: sealed.count, hash: if time_base == "first" { seal.first[k] } else { sealed.hash } };
        let want = &want;
        let k = k as i64;
        let g = got.get(&k).copied().unwrap_or_else(Window::empty);
        let v = if g == *want && metadata_changed.is_empty() { Verdict::Exact } else { Verdict::Changed };
        verdicts.push(verdict(k, seal.t0, w, v, g.count, Some(want.count)));
    }
    let n = seal.windows.len() as i64;
    verdicts.extend(got.range(n..).map(|(&k, g)| verdict(k, seal.t0, w, Verdict::Unsealed, g.count, None)));
    let file_identical = identity.map(|(size, sha)| *size == seal.file_size && *sha == seal.sha256);
    Ok(Certificate { mode: "seal", window_us: seal.window_us, t0: seal.t0, file_identical, state: None, time_base, metadata_changed, verdicts })
}

pub fn flagged(ledger: &LossLedger) -> bool {
    !matches!(ledger.state(), LedgerState::Clean | LedgerState::CleanExceptDeclared | LedgerState::Unproven)
}

pub fn certify_ledger(ev: &EventSlice<'_>, ledger: Option<&LossLedger>, window_us: u64) -> Result<Certificate, OpenError> {
    let w = width(window_us)?;
    let state = ledger.map(|l| l.state().as_str());
    let Some(t0) = origin(ev, window_us)? else {
        return Ok(Certificate { mode: "ledger", window_us, t0: 0, file_identical: None, state, time_base: "absolute", metadata_changed: Vec::new(), verdicts: Vec::new() });
    };
    let got = digest(ev, ev.t, t0, window_us)?;
    let last = *got.keys().next_back().unwrap();
    let win = |i: usize| (ev.t[i] - t0).div_euclid(w);
    let flag = ledger.is_some_and(flagged);
    let mut all = false;
    let mut suspect: BTreeSet<i64> = BTreeSet::new();
    if flag {
        let sites = ledger.map(|l| l.sites()).unwrap_or(&[]);
        all = sites.is_empty();
        let n = ev.t.len();
        for s in sites {
            let Some((lo, hi)) = s.events else {
                all = true;
                break;
            };
            let lo = (lo.min(n as u64 - 1)) as usize;
            let hi = (hi.max(lo as u64).min(n as u64 - 1)) as usize;
            suspect.extend((lo..=hi).map(win));
            let (mut a, mut b) = (win(lo.saturating_sub(1)), win((hi + 1).min(n - 1)));
            if a > b {
                std::mem::swap(&mut a, &mut b);
            }
            suspect.extend(a - 1..=b + 1);
        }
    }
    let verdicts = (0..=last)
        .map(|k| {
            let count = got.get(&k).map_or(0, |g| g.count);
            let v = if flag && (all || suspect.contains(&k)) { Verdict::Suspect } else { Verdict::Kept };
            verdict(k, t0, w, v, count, None)
        })
        .collect();
    Ok(Certificate { mode: "ledger", window_us, t0, file_identical: None, state, time_base: "absolute", metadata_changed: Vec::new(), verdicts })
}

impl Seal {
    pub fn to_json(&self) -> Value {
        json!({
            "schema": SCHEMA,
            "version": VERSION,
            "file": {"size": self.file_size, "sha256": self.sha256},
            "format": self.declared.format,
            "geometry": self.declared.geometry.map(|(w, h)| vec![w, h]),
            "time_unit": self.declared.time_unit,
            "time_bases": SEAL_BASES,
            "first_time_origin": self.first_origin,
            "window_us": self.window_us,
            "t0": self.t0,
            "windows": self.windows.iter().zip(&self.first).map(|(w, f)| json!([w.count, hex(&w.hash), hex(f)])).collect::<Vec<_>>(),
        })
    }

    pub fn from_json(text: &str) -> Result<Seal, OpenError> {
        let bad = |what: &str| OpenError::from(format!("not a event-vision-sdk seal: {what}"));
        let v: Value = serde_json::from_str(text).map_err(|e| bad(&e.to_string()))?;
        if v["schema"] != SCHEMA {
            return Err(bad("schema is not \"event_vision_sdk.seal\""));
        }
        if v["version"] != VERSION {
            return Err(format!("seal version {} is not supported; this build reads version {VERSION}", v["version"]).into());
        }
        let geometry = match &v["geometry"] {
            Value::Null => None,
            g => Some((g[0].as_u64().and_then(|n| u16::try_from(n).ok()).ok_or_else(|| bad("geometry"))?, g[1].as_u64().and_then(|n| u16::try_from(n).ok()).ok_or_else(|| bad("geometry"))?)),
        };
        let rows = v["windows"].as_array().ok_or_else(|| bad("windows"))?.iter().map(|e| Some((Window { count: e[0].as_u64()?, hash: unhex16(e[1].as_str()?)? }, unhex16(e[2].as_str()?)?))).collect::<Option<Vec<_>>>().ok_or_else(|| bad("a window is not [count, 32 hex digits, 32 hex digits]"))?;
        let (windows, first) = rows.into_iter().unzip();
        Ok(Seal {
            file_size: v["file"]["size"].as_u64().ok_or_else(|| bad("file.size"))?,
            sha256: v["file"]["sha256"].as_str().ok_or_else(|| bad("file.sha256"))?.to_string(),
            declared: Declared { format: v["format"].as_str().ok_or_else(|| bad("format"))?.to_string(), geometry, time_unit: v["time_unit"].as_str().ok_or_else(|| bad("time_unit"))?.to_string() },
            first_origin: v["first_time_origin"].as_i64().ok_or_else(|| bad("first_time_origin"))?,
            window_us: v["window_us"].as_u64().filter(|&w| w > 0).ok_or_else(|| bad("window_us"))?,
            t0: v["t0"].as_i64().ok_or_else(|| bad("t0"))?,
            windows,
            first,
        })
    }
}

impl Certificate {
    pub fn to_json(&self) -> Value {
        json!({
            "mode": self.mode,
            "window_us": self.window_us,
            "t0": self.t0,
            "file_identical": self.file_identical,
            "state": self.state,
            "time_base": self.time_base,
            "metadata_changed": self.metadata_changed,
            "verdicts": self.verdicts.iter().map(|v| json!({"window": v.index, "start_us": v.start_us, "end_us": v.end_us, "verdict": v.verdict.as_str(), "count": v.count, "sealed_count": v.sealed})).collect::<Vec<_>>(),
        })
    }
}

pub fn seal_path(path: &str) -> String {
    format!("{path}.ueseal")
}

fn read_base(path: &str, tb: TimeBase) -> Result<(EventBatch, crate::Opened), OpenError> {
    let mut batch = EventBatch::new(Geometry::MAX_EVT);
    let opened = read_into(path, &Request::default(), tb, &mut batch)?;
    Ok((batch, opened))
}

fn read_abs(path: &str) -> Result<(EventBatch, crate::Opened), OpenError> {
    read_base(path, TimeBase::Absolute)
}

fn read_first(path: &str) -> Result<Vec<i64>, OpenError> {
    Ok(read_base(path, TimeBase::FirstTimeHigh)?.0.as_slice().t.to_vec())
}

fn declared(opened: &crate::Opened) -> Declared {
    Declared { format: opened.kind.name().to_string(), geometry: opened.geometry, time_unit: opened.time_unit.to_string() }
}

pub fn seal_file(path: &str, window_us: u64) -> Result<Seal, OpenError> {
    let identity = file_identity(path)?;
    let (batch, opened) = read_abs(path)?;
    seal_events(&batch.as_slice(), &read_first(path)?, window_us, identity, declared(&opened))
}

pub fn certify_file(path: &str, seal: Option<&Seal>, window_us: u64, base: TimeBase) -> Result<Certificate, OpenError> {
    let (batch, opened) = read_abs(path)?;
    let first = if base == TimeBase::FirstTimeHigh && seal.is_some() { Some(read_first(path)?) } else { None };
    match seal {
        Some(s) => certify_seal(&batch.as_slice(), first.as_deref(), s, Some(&file_identity(path)?), &declared(&opened)),
        None => certify_ledger(&batch.as_slice(), Some(&opened.ledger), window_us),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Fixture {
        dir: std::path::PathBuf,
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            std::fs::remove_dir_all(&self.dir).ok();
        }
    }

    fn events() -> (Vec<u16>, Vec<u16>, Vec<u8>, Vec<i64>) {
        let n = 50;
        let t: Vec<i64> = (0..n).map(|i| 7_000 + i * 97).collect();
        let x = (0..n).map(|i| (i * 7 % 64) as u16).collect();
        let y = (0..n).map(|i| (i * 5 % 48) as u16).collect();
        let p = (0..n).map(|i| (i % 2) as u8).collect();
        (x, y, p, t)
    }

    fn write(f: &Fixture, name: &str, e: &(Vec<u16>, Vec<u16>, Vec<u8>, Vec<i64>)) -> String {
        write_as(f, name, e, "evt3", (64, 48))
    }

    fn write_as(f: &Fixture, name: &str, e: &(Vec<u16>, Vec<u16>, Vec<u8>, Vec<i64>), format: &str, g: (u16, u16)) -> String {
        let path = f.dir.join(name).to_str().unwrap().to_string();
        let ev = EventSlice { x: &e.0, y: &e.1, t: &e.3, p: &e.2, geometry: Geometry::new(g.0, g.1) };
        crate::registry::writer_for(Some(format), &path).unwrap().writer.write(&path, &ev, &[]).unwrap();
        path
    }

    fn flip_first_time_high(path: &str, out: &str) {
        let b = std::fs::read(path).unwrap();
        let mut at = 0;
        while b[at] == b'%' {
            at += b[at..].iter().position(|&c| c == b'\n').unwrap() + 1;
        }
        let w = u32::from_le_bytes(b[at..at + 4].try_into().unwrap());
        assert_eq!(w >> 28, 0x8);
        let mut o = b.clone();
        o[at..at + 4].copy_from_slice(&(w ^ 1).to_le_bytes());
        std::fs::write(out, o).unwrap();
    }

    #[test]
    fn a_declared_geometry_edit_changes_every_window() {
        let f = fixture();
        let e = events();
        let seal = seal_file(&write(&f, "a.raw", &e), 1_000).unwrap();
        let c = certify_file(&write_as(&f, "b.raw", &e, "evt3", (128, 96)), Some(&seal), 1_000, TimeBase::FirstTimeHigh).unwrap();
        assert_eq!(verdicts(&c), ["changed"; 5], "SEAL_GEOMETRY_EDIT");
        assert_eq!(c.metadata_changed, ["geometry 64x48 -> 128x96"]);
    }

    #[test]
    fn a_first_time_high_flip_changes_every_window_for_the_default_base() {
        let f = fixture();
        let e = events();
        let a = write_as(&f, "a.raw", &e, "evt2", (64, 48));
        let seal = seal_file(&a, 1_000).unwrap();
        let b = f.dir.join("b.raw").to_str().unwrap().to_string();
        flip_first_time_high(&a, &b);
        let abs = |p: &str| read_abs(p).unwrap().0.as_slice().t.to_vec();
        assert_eq!(abs(&a), abs(&b), "ABSOLUTE_TIMES_UNCHANGED");
        let c = certify_file(&b, Some(&seal), 1_000, TimeBase::FirstTimeHigh).unwrap();
        assert_eq!(verdicts(&c), ["changed"; 5], "SEAL_DEFAULT_BASE_SHIFT");
        assert_eq!(c.time_base, "first");
        let c = certify_file(&b, Some(&seal), 1_000, TimeBase::Absolute).unwrap();
        assert_eq!(verdicts(&c), ["exact"; 5], "SEAL_ABSOLUTE_BASE_UNCHANGED");
        assert_eq!(c.time_base, "absolute");
    }

    fn fixture() -> Fixture {
        static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let k = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("event-vision-sdk-cert-{}-{k}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        Fixture { dir }
    }

    fn verdicts(c: &Certificate) -> Vec<&'static str> {
        c.verdicts.iter().map(|v| v.verdict.as_str()).collect()
    }

    #[test]
    fn an_intact_file_certifies_every_sealed_window_exact() {
        let f = fixture();
        let path = write(&f, "a.raw", &events());
        let seal = seal_file(&path, 1_000).unwrap();
        assert_eq!((seal.t0, seal.windows.len()), (7_000, 5));
        assert_eq!(seal.windows.iter().map(|w| w.count).sum::<u64>(), 50);
        let c = certify_file(&path, Some(&seal), 1_000, TimeBase::FirstTimeHigh).unwrap();
        assert_eq!(verdicts(&c), ["exact"; 5], "SEAL_INTACT_ALL_EXACT");
        assert_eq!(c.file_identical, Some(true));
    }

    #[test]
    fn one_moved_event_changes_only_its_window() {
        let f = fixture();
        let mut e = events();
        let seal = seal_file(&write(&f, "a.raw", &e), 1_000).unwrap();
        let i = 23;
        e.0[i] = (e.0[i] + 1) % 64;
        let c = certify_file(&write(&f, "b.raw", &e), Some(&seal), 1_000, TimeBase::FirstTimeHigh).unwrap();
        let k = ((e.3[i] - 7_000) / 1_000) as usize;
        let mut want = ["exact"; 5];
        want[k] = "changed";
        assert_eq!(verdicts(&c), want, "SEAL_ONE_EVENT_ONE_WINDOW");
        assert_eq!(c.file_identical, Some(false));
    }

    #[test]
    fn a_leading_cut_changes_the_windows_before_it() {
        let f = fixture();
        let e = events();
        let seal = seal_file(&write(&f, "a.raw", &e), 1_000).unwrap();
        let from = e.3.iter().position(|&t| t >= 9_000).unwrap();
        let cut = (e.0[from..].to_vec(), e.1[from..].to_vec(), e.2[from..].to_vec(), e.3[from..].to_vec());
        let c = certify_file(&write(&f, "b.raw", &cut), Some(&seal), 1_000, TimeBase::FirstTimeHigh).unwrap();
        assert_eq!(verdicts(&c), ["changed", "changed", "exact", "exact", "exact"], "SEAL_LEADING_CUT");
        assert_eq!(c.verdicts[0].count, 0);
        let l = certify_file(&write(&f, "c.raw", &cut), None, 1_000, TimeBase::FirstTimeHigh).unwrap();
        assert_eq!(l.verdicts.first().map(|v| v.start_us), Some(9_000), "LEDGER_COVERAGE_STARTS_AT_THE_FIRST_EVENT");
    }

    #[test]
    fn events_outside_the_seal_are_unsealed() {
        let f = fixture();
        let mut e = events();
        let seal = seal_file(&write(&f, "a.raw", &e), 1_000).unwrap();
        e.0.push(1);
        e.1.push(1);
        e.2.push(1);
        e.3.push(13_500);
        let c = certify_file(&write(&f, "b.raw", &e), Some(&seal), 1_000, TimeBase::FirstTimeHigh).unwrap();
        assert_eq!(verdicts(&c), ["exact", "exact", "exact", "exact", "exact", "unsealed"]);
        assert_eq!((c.verdicts[5].start_us, c.verdicts[5].count), (13_000, 1));
    }

    #[test]
    fn a_seal_survives_its_json() {
        let f = fixture();
        let seal = seal_file(&write(&f, "a.raw", &events()), 1_000).unwrap();
        assert_eq!(Seal::from_json(&seal.to_json().to_string()).unwrap(), seal);
        assert!(Seal::from_json("{\"schema\":\"other\"}").is_err());
    }

    #[test]
    fn an_unflagged_file_without_a_seal_keeps_the_windows_it_covers() {
        let f = fixture();
        let c = certify_file(&write(&f, "a.raw", &events()), None, 1_000, TimeBase::FirstTimeHigh).unwrap();
        assert_eq!(verdicts(&c), ["kept"; 5]);
        assert_eq!(c.state, Some("unproven"));
    }
}
