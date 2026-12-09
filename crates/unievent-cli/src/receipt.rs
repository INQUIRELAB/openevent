use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::time::Instant;
use unievent_core::Sink;
use unievent_evidence::{Declaration, IncidentId, LossLedger};
use unievent_evt::TimeBase;
use unievent_open::Request;

static ACTIVE: AtomicBool = AtomicBool::new(false);

pub(crate) fn wanted(args: &[String]) -> (bool, Vec<String>) {
    let on = args.iter().any(|a| a == "--receipt");
    (on, args.iter().filter(|a| *a != "--receipt").cloned().collect())
}

pub(crate) fn activate() { ACTIVE.store(true, Ordering::SeqCst); }

pub(crate) fn active() -> bool { ACTIVE.load(Ordering::SeqCst) }

/// Fault injection for the receipt tests: `EVENT_VISION_SDK_RECEIPT_FAULT=<point>` panics there, after evidence was kept.
fn fault(point: &str) {
    if std::env::var("EVENT_VISION_SDK_RECEIPT_FAULT").is_ok_and(|v| v == point) { panic!("injected fault at {point}"); }
}

fn interval(lo: u64, hi: Option<u64>) -> Value {
    json!({"lo": lo, "hi": hi, "certainty": if hi == Some(lo) { "exact" } else if hi.is_none() { "unknown" } else { "between" }})
}

fn id(i: IncidentId) -> Value { json!([i.acq.get(), i.branch.0, i.n]) }

fn declaration(d: &Declaration) -> Value {
    match d {
        Declaration::StoppingBytes { max_bytes } => json!({"kind": "stopping_bytes", "max_bytes": max_bytes}),
        Declaration::StartupBoundary => json!({"kind": "startup_boundary"}),
        Declaration::RawEof { payload_bytes } => json!({"kind": "raw_eof", "payload_bytes": payload_bytes}),
        Declaration::DroppedColumn { name, index, rows, bytes } =>
            json!({"kind": "dropped_column", "name": name.as_ref(), "index": index, "rows": rows, "bytes": bytes}),
        Declaration::SenderScope => json!({"kind": "sender_scope"}),
        Declaration::SensorFilter { pixels } => json!({"kind": "sensor_filter", "pixels": pixels}),
    }
}

pub(crate) fn ledger_section(l: &LossLedger) -> Value {
    let declared: Vec<IncidentId> = l.declaration_records().iter().map(|(i, _)| *i).collect();
    let declarations: Vec<Value> = l.declaration_records().iter().map(|(i, d)| { let mut v = declaration(d); v["incident"] = id(*i); v }).collect();
    let mut records = Vec::new();
    for incident in l.incidents() {
        for w in &incident.witnesses {
            let r = &w.record;
            records.push(json!({"stage": format!("{:?}", r.stage), "cause": format!("{:?}", r.cause), "events": interval(r.events.lo(), r.events.hi()),
                "bytes": r.bytes, "words": r.words, "frames": r.frames, "packets": r.packets, "first_offset": r.first_offset,
                "incident": id(incident.id), "declared": declared.contains(&incident.id)}));
        }
    }
    let damage: Vec<Value> = records.iter().filter(|r| r["declared"] == false && !(r["stage"] == "Io" && r["cause"] == "Unknown")).cloned().collect();
    let anomalies: Vec<Value> = l.anomalies().into_iter().map(|(s, n, c)| json!({"stage": format!("{s:?}"), "name": n, "count": c})).collect();
    let lost = l.events_lost();
    let state = if l.is_clean() { "clean" } else if l.is_clean_except_declared() { "clean_except_declared" } else if lost.lo() > 0 { "lossy" } else { "unproven" };
    let causes: Vec<String> = (if damage.is_empty() { &records } else { &damage }).iter()
        .filter(|r| r["declared"] == false).map(|r| r["cause"].as_str().unwrap_or("").to_string()).collect();
    let why = match state {
        "clean" => "Clean: the reader accounts for every event; nothing was lost.".to_string(),
        "clean_except_declared" => format!("Clean except declared: nothing was lost beyond what the source declares ({}).",
            declarations.iter().map(|d| d["kind"].as_str().unwrap_or("")).collect::<Vec<_>>().join(", ")),
        "lossy" => format!("Lossy: at least {} events lost ({}).", lost.lo(), causes.join(", ")),
        _ if causes.is_empty() => "Unproven: no event is known lost, and nothing in the source proves that none was.".to_string(),
        _ => format!("Unproven: no event is known lost, but completeness is not proven ({}).", causes.join(", ")),
    };
    json!({"state": state, "events_lost": interval(lost.lo(), lost.hi()), "declarations": declarations, "records": records,
        "damage": damage, "anomalies": anomalies, "why": why})
}

fn sdk() -> Value {
    json!({"version": env!("CARGO_PKG_VERSION"), "platform": std::env::consts::OS, "machine": std::env::consts::ARCH, "surface": "cli"})
}

fn print(v: &Value) {
    use std::io::Write;
    let _ = writeln!(std::io::stdout().lock(), "{v}");
}

const REQUESTED_CAUSES: [&str; 3] = ["OutsideTimeWindow", "IntentionalFilter", "DroppedColumn"];

fn coverage(section: &Value, requested: u64) -> Value {
    let n = |r: &Value, k: &str| r[k].as_u64().unwrap_or(0);
    let omissions: Vec<Value> = section["records"].as_array().map_or(Vec::new(), |rs| rs.iter().filter(|r| n(&r["events"], "lo") + n(r, "bytes") + n(r, "packets") + n(r, "frames") > 0).map(|r| {
        let asked = r["declared"] == true || REQUESTED_CAUSES.contains(&r["cause"].as_str().unwrap_or(""));
        let what: Vec<String> = [("events", n(&r["events"], "lo")), ("bytes", n(r, "bytes")), ("packets", n(r, "packets")), ("frames", n(r, "frames"))]
            .iter().filter(|(_, v)| *v > 0).map(|(k, v)| format!("{v} {k}")).collect();
        json!({"stage": r["stage"], "cause": r["cause"], "events": r["events"], "bytes": n(r, "bytes"), "packets": n(r, "packets"), "frames": n(r, "frames"),
            "windows": null, "requested": asked, "why": format!("{} not delivered: {}", what.join(", "), if asked { "a boundary the source declares or the caller asked for" } else { r["cause"].as_str().unwrap_or("") })})
    }).collect());
    let missing: Vec<&Value> = omissions.iter().filter(|o| o["requested"] == false).collect();
    let undecoded: u64 = missing.iter().map(|o| n(o, "bytes")).sum();
    let lo: u64 = missing.iter().map(|o| n(&o["events"], "lo")).sum();
    let hi: Option<u64> = missing.iter().map(|o| o["events"]["hi"].as_u64()).sum();
    let complete = missing.is_empty();
    let why = if complete { "everything requested was delivered".to_string() } else { missing.iter().map(|o| o["why"].as_str().unwrap_or("").to_string()).collect::<Vec<_>>().join("; ") };
    json!({"unit": "bytes", "requested": requested, "delivered": requested.saturating_sub(undecoded), "undecoded": undecoded, "windows": null,
        "events_omitted": interval(lo, hi), "omissions": omissions, "complete": complete, "why": why})
}

static EVIDENCE: Mutex<Option<Map<String, Value>>> = Mutex::new(None);

fn keep(key: &str, value: Value) {
    if let Some(e) = EVIDENCE.lock().unwrap().as_mut() { e.insert(key.to_string(), value); }
}

pub(crate) fn phase(name: &str, t0: Instant) {
    if let Some(e) = EVIDENCE.lock().unwrap().as_mut() {
        if let Some(p) = e.entry("phases").or_insert_with(|| json!({})).as_object_mut() { p.insert(name.to_string(), json!(t0.elapsed().as_secs_f64())); }
    }
}

fn no_ledger() -> Value {
    json!({"state": "none", "events_lost": null, "declarations": [], "records": [], "damage": [], "anomalies": [],
        "why": "This command failed before it read events, so it carries no ledger."})
}

#[derive(Debug)]
struct Panicked(String);

impl std::fmt::Display for Panicked {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { write!(f, "the command panicked: {}", self.0) }
}

impl std::error::Error for Panicked {}

fn error_kind(e: &(dyn std::error::Error + 'static), usage: bool) -> &'static str {
    let message = e.to_string();
    if e.downcast_ref::<Panicked>().is_some() { "internal" }
    else if usage { "bad_argument" } else if message.contains("--allow-loss") { "loss_refused" }
    else if message.contains("No such file") || message.contains("os error 2") { "not_found" }
    else if message.contains("cannot be encoded") { "unrepresentable" }
    else if message.contains("does not re-read") { "write_failed" } else { "damaged" }
}

pub(crate) fn wrap(tool: &'static str, args: &[String], body: impl FnOnce() -> super::R) -> super::R {
    let t0 = Instant::now();
    *EVIDENCE.lock().unwrap() = Some(Map::new());
    activate();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(body)).unwrap_or_else(|p| {
        let what = p.downcast_ref::<&str>().map(|s| s.to_string()).or_else(|| p.downcast_ref::<String>().cloned()).unwrap_or_else(|| "a panic with no message".into());
        Err(Box::new(Panicked(what)))
    });
    let ev = EVIDENCE.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
    let get = |k: &str, d: Value| ev.get(k).cloned().unwrap_or(d);
    let timings = json!({"total_s": t0.elapsed().as_secs_f64(), "phases": get("phases", json!({}))});
    let base = |status: &str, ok: bool, coverage: Value, outputs: Value, explain: String, error: Value| json!({"schema": "event_vision_sdk.receipt", "version": 2,
        "tool": tool, "ok": ok, "status": status, "coverage": coverage, "inputs": {"argv": args}, "inferred": get("inferred", json!({})),
        "outputs": outputs, "ledger": get("ledger", no_ledger()), "timings": timings, "explain": explain, "error": error, "sdk": sdk()});
    let delivered = ev.get("outputs").filter(|_| result.is_ok() || ev.contains_key("declared_uncertain"));
    let receipt = match (&result, delivered) {
        (_, Some(outputs)) => {
            let coverage = get("coverage", Value::Null);
            let complete = coverage["complete"] == true;
            let explain = get("explain", json!("")).as_str().unwrap_or("").to_string();
            let explain = if complete { explain } else { format!("PARTIAL: {}. {explain}", coverage["why"].as_str().unwrap_or("")) };
            base(if complete { "ok" } else { "partial" }, complete, coverage, outputs.clone(), explain, Value::Null)
        }
        (Ok(()), None) => base("error", false, Value::Null, json!({}), format!("{tool} failed (internal): the command finished without a result"),
            json!({"type": "internal", "message": "the command finished without a result", "hint": null, "next": null})),
        (Err(e), _) => {
            let kind = error_kind(e.as_ref(), e.downcast_ref::<super::UsageError>().is_some());
            let message = e.to_string();
            let hint = if kind == "internal" { json!("a bug in this command; the receipt keeps the ledger and evidence gathered before it") } else { Value::Null };
            base("error", false, Value::Null, get("evidence", json!({})), format!("{tool} failed ({kind}): {message}"),
                json!({"type": kind, "message": message, "hint": hint, "next": null}))
        }
    };
    print(&receipt);
    result
}

#[derive(Default)]
struct Scan { n: u64, on: u64, first: Option<i64>, last: Option<i64>, max: (u16, u16), hash: Sha256 }

impl Sink for Scan {
    fn cd(&mut self, x: u16, y: u16, p: u8, t: i64) {
        self.n += 1;
        self.on += (p > 0) as u64;
        self.first.get_or_insert(t);
        self.last = Some(t);
        self.max = (self.max.0.max(x), self.max.1.max(y));
        self.hash.update(t.to_le_bytes());
        self.hash.update(x.to_le_bytes());
        self.hash.update(y.to_le_bytes());
        self.hash.update([(p > 0) as u8]);
    }
    fn cd_vector(&mut self, x0: u16, y: u16, p: u8, t: i64, mut m: u32) {
        while m != 0 {
            self.cd(x0 + m.trailing_zeros() as u16, y, p, t);
            m &= m - 1;
        }
    }
    fn trigger(&mut self, _: i64, _: u8, _: bool) {}
    fn others(&mut self, _: i64, _: u16, _: u32) {}
    fn clock_epoch(&mut self, _: unievent_core::ClockEpoch, _: i64) {}
    fn flush(&mut self) {}
}

fn scan(path: &str, req: &Request, tb: TimeBase) -> Result<(Scan, unievent_open::Opened), Box<dyn std::error::Error>> {
    let mut s = Scan::default();
    let opened = unievent_open::decode_all(path, req, tb, &mut s)?;
    Ok((s, opened))
}

const SENSOR_GEOMETRIES: [(u32, u32); 6] = [(128, 128), (240, 180), (304, 240), (346, 260), (640, 480), (1280, 720)];
const GEOMETRY_KEYS: [&str; 8] = ["geometry", "width", "height", "sizex", "sizey", "sensor_width", "sensor_height", "resolution"];
const SELF_DESCRIBING: [&str; 4] = ["AEDAT4", "HDF5", "MCAP", "NPZ"];

fn inferred(value: Value, source: &str, basis: &str, why: String, candidates: Value, settled: bool) -> Value {
    json!({"value": value, "source": source, "basis": basis, "why": why, "candidates": candidates, "settled": settled})
}

fn format_inferred(path: &str, req: &Request, format: &str) -> Value {
    use std::io::Read;
    if let Some(f) = &req.format {
        return inferred(json!(format), "caller", "caller", format!("the caller passed --format {f}"), json!([]), true);
    }
    let mut head = Vec::new();
    if let Ok(f) = std::fs::File::open(path) { let _ = f.take(64).read_to_end(&mut head); }
    let readers = unievent_open::registry::readers();
    if let Some(f) = readers.iter().find(|r| r.format.magic.iter().any(|m| !m.is_empty() && head.starts_with(m))) {
        return inferred(json!(format), "header", "signature", format!("the file starts with the {} signature", f.format.name), json!([]), true);
    }
    let ext = std::path::Path::new(path).extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
    if head.starts_with(b"%") {
        return inferred(json!(format), "header", "raw_header", format!("the file starts with a Prophesee '%' text header (extension .{ext})"), json!([]), true);
    }
    let mut names: Vec<Value> = readers.iter().filter(|r| r.format.extensions.contains(&ext)).map(|r| json!({"format": r.format.name})).collect();
    if names.is_empty() { names.push(json!({"format": format})); }
    inferred(json!(format), "inferred", "extension", format!("no signature matched; the extension .{ext} names the reader"), json!(names), true)
}

fn geometry(s: &Scan, opened: &unievent_open::Opened, req: &Request) -> (Value, Value) {
    match opened.geometry {
        Some((w, h)) if req.geometry.is_some() => (json!([w, h]), inferred(json!([w, h]), "caller", "caller", format!("the caller passed --geometry {w}x{h}"), json!([]), true)),
        Some((w, h)) => {
            let stored = opened.header.iter().find(|(k, v)| GEOMETRY_KEYS.contains(&k.to_lowercase().rsplit('.').next().unwrap_or("")) || v.to_lowercase().contains("width="))
                .map(|(k, _)| format!("header field '{k}'")).or_else(|| SELF_DESCRIBING.contains(&opened.format.as_str()).then(|| format!("the {} container", opened.format)));
            match stored {
                Some(w_) => (json!([w, h]), inferred(json!([w, h]), "header", "header", format!("{w_} gives {w}x{h}"), json!([]), true)),
                None => (json!([w, h]), inferred(json!([w, h]), "default", "format_rule", format!("the file stores no geometry; the {} reader's fixed geometry is {w}x{h}", opened.format), json!([]), true)),
            }
        }
        None => {
            let (w, h) = (s.max.0 as u32 + 1, s.max.1 as u32 + 1);
            let fits: Vec<Value> = SENSOR_GEOMETRIES.iter().filter(|(a, b)| *a >= w && *b >= h).map(|(a, b)| json!({"geometry": [a, b]})).collect();
            let candidates = if fits.is_empty() { vec![json!({"geometry": [w, h]})] } else { fits };
            (Value::Null, inferred(Value::Null, "inferred", "statistics", format!("cannot be settled from this file: it declares no geometry, and the occupied extent {w}x{h} is not a sensor size"),
                json!(candidates), false))
        }
    }
}

pub(crate) fn info(path: &str, req: &Request) -> super::R {
    let t0 = Instant::now();
    let (s, opened) = scan(path, req, TimeBase::FirstTimeHigh)?;
    phase("scan", t0);
    let (g, gi) = geometry(&s, &opened, req);
    let lost = opened.ledger.events_lost();
    let section = ledger_section(&opened.ledger);
    let bytes = std::fs::metadata(path)?.len();
    keep("ledger", section.clone());
    keep("coverage", coverage(&section, bytes));
    fault("info");
    let duration = s.first.zip(s.last).map(|(a, b)| b - a);
    let header: Map<String, Value> = opened.header.iter().map(|(k, v)| (k.clone(), json!(v))).collect();
    let extent = (s.n > 0).then(|| json!([s.max.0 as u32 + 1, s.max.1 as u32 + 1]));
    keep("inferred", json!({"format": format_inferred(path, req, &opened.format), "geometry": gi}));
    let secs = duration.map_or(String::new(), |d| format!(" over {:.3} s", d as f64 / if opened.time_unit == "us" { 1e6 } else { 1e9 }));
    let shape = if g.is_null() { format!("geometry not stored (events occupy {}x{})", s.max.0 as u32 + 1, s.max.1 as u32 + 1) } else { format!("{}x{}", g[0], g[1]) };
    keep("explain", json!(format!("{} file, {shape}, {} events{secs}. {}", opened.format, s.n, section["why"].as_str().unwrap_or(""))));
    keep("outputs", json!({"path": path, "format": opened.format, "geometry": g, "occupied_extent": extent, "time_unit": opened.time_unit, "t_first": s.first, "t_last": s.last,
        "duration": duration, "events": s.n, "events_on": s.on, "event_count_bound": interval(s.n + lost.lo(), lost.hi().map(|h| s.n + h)),
        "file_bytes": bytes, "header": header}));
    Ok(())
}

fn input_evidence(input: &str, req: &Request) -> Option<(Scan, unievent_open::Opened, Value)> {
    let (a, src) = scan(input, req, TimeBase::Absolute).ok()?;
    let section = ledger_section(&src.ledger);
    keep("ledger", section.clone());
    keep("inferred", json!({"format": format_inferred(input, req, &src.format)}));
    keep("evidence", json!({"input": {"path": input, "format": src.format, "events": a.n, "state": section["state"]}}));
    Some((a, src, section))
}

pub(crate) fn convert(input: &str, out: &str, to: Option<&str>, req: &Request, done: super::R) -> super::R {
    let witness = match done {
        Err(e) if e.downcast_ref::<super::DeclaredUncertain>().is_some() => Some(e),
        Err(e) => {
            input_evidence(input, req);
            return Err(e);
        }
        Ok(()) => None,
    };
    let t0 = Instant::now();
    let (a, src, input_section) = match input_evidence(input, req) {
        Some(v) => v,
        None => { scan(input, req, TimeBase::Absolute)?; return Err("the input could not be read back for the proof".into()); }
    };
    fault("convert");
    let (b, back) = scan(out, &Request::default(), TimeBase::Absolute)?;
    phase("verify", t0);
    let (sa, sb) = (format!("{:x}", a.hash.finalize()), format!("{:x}", b.hash.finalize()));
    let equal = a.n == b.n && sa == sb;
    let output_section = ledger_section(&back.ledger);
    let lossless = equal && input_section["state"] != "lossy" && output_section["state"] != "lossy";
    let format = to.map(str::to_string).unwrap_or_else(|| back.format.clone());
    let outputs = json!({"out": out, "format": format, "bytes": std::fs::metadata(out)?.len(), "time_shift": 0,
        "proof": {"events_in": a.n, "events_out": b.n, "sha256_in": sa, "sha256_out": sb, "equal": equal, "time_base": "absolute"},
        "output_ledger": output_section, "lossless": lossless});
    let mut cover = coverage(&input_section, std::fs::metadata(input)?.len());
    if let Some(w) = &witness {
        if let Some(o) = cover["omissions"].as_array_mut() {
            o.push(json!({"stage": "Capture", "cause": "Unknown", "events": interval(0, None), "bytes": 0, "packets": 0, "frames": 0, "windows": null, "requested": false,
                "why": format!("the input's capture is not proven complete: {w}")}));
        }
        let why = cover["why"].as_str().filter(|_| cover["complete"] == false).map(|p| format!("{p}; ")).unwrap_or_default();
        cover["why"] = json!(format!("{why}the input declares Capture/Unknown: its capture cannot be proven complete, and the output keeps that witness"));
        cover["complete"] = json!(false);
    }
    keep("coverage", cover);
    keep("explain", json!(format!("Converted {} events {} -> {format} ({out}). {} Input: {} Output: {}", a.n, src.format,
        if equal { "Proof: the output re-reads with equal count and sha256 over t, x, y, p.".to_string() } else { format!("NOT EQUAL: {} events back.", b.n) },
        input_section["why"].as_str().unwrap_or(""), output_section["why"].as_str().unwrap_or(""))));
    if !equal {
        keep("evidence", outputs);
        return Err("the converted file does not re-read as the input's events".into());
    }
    keep("outputs", outputs);
    match witness {
        Some(e) => {
            keep("declared_uncertain", json!(true));
            Err(e)
        }
        None => Ok(()),
    }
}
