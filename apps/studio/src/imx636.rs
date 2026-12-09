//! The IMX636's sensor settings over USB (backend-imx636 `control`): each change is written, read back, and kept in
//! the ledger as a declared sensor setting with the sensor time and packet it took effect after. Settings that drop
//! events on the sensor (the hot-pixel mask, STC, anti-flicker, the rate controller, a region) are flagged so wherever
//! they appear. One command at a time: the write, the read-back, what the camera holds and its declarations.

use crate::engine::{lock, now_utc};
use crate::state::Shared;
use serde_json::{json, Value};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::Arc;
use std::time::{Duration, Instant};
use unievent_backend_imx636::control::{erc_effective_kev_s, Afk, Controls, Readback, Roi, Setting, Settings, Stc, ADJUSTABLE, BATCH_MS, ERC_PERIOD_US, FACTORY_BATCH_MS, WATERMARK_TRANSFERS};

pub const LEDGER_KEEP: usize = 256;
pub const HOW: &str = "Set the IMX636 with the sensor.set command: bias offsets, STC, anti-flicker, rate limit, region of interest, batching. The settings page does not show them yet.";

#[cfg(not(test))]
const BOUNDARY_MAX: Duration = Duration::from_secs(2);
#[cfg(test)]
const BOUNDARY_MAX: Duration = Duration::from_millis(400);

/// What the camera holds: `mask_pixels` is the start's hot-pixel mask, which drops those pixels' events on the sensor.
pub fn settings_json(s: &Settings, mask_pixels: usize) -> Value {
    let biases: serde_json::Map<String, Value> = ADJUSTABLE.iter().zip(s.offsets).map(|(b, o)| (b.0.to_string(), json!(o))).collect();
    json!({
        "bias_offsets": biases,
        "stc": s.stc.mode(), "stc_ms": s.stc.ms(),
        "afk": s.afk.map(|a| json!({ "low_hz": a.low_hz, "high_hz": a.high_hz, "duty_pct": a.duty_pct, "start": a.start, "stop": a.stop, "band_stop": a.band_stop })),
        "erc_kev_s": s.erc, "erc_reference_period_us": s.erc.map(|_| ERC_PERIOD_US),
        "roi": s.roi.map(|r| json!({ "x": r.x, "y": r.y, "width": r.width, "height": r.height })),
        "batch_ms": s.batch_ms,
        "mask_pixels": mask_pixels,
        "drops_events": dropping(s, mask_pixels),
        "unknown": s.unknown_keys(),
    })
}

/// The settings that drop events on the sensor now (or may: a setting whose state is not known), the mask included.
pub fn dropping(s: &Settings, mask_pixels: usize) -> Vec<String> {
    let mut d = s.dropping();
    if mask_pixels > 0 {
        d.insert(0, "mask".into());
    }
    d
}

fn value_json(s: &Setting) -> Value {
    match *s {
        Setting::Bias(_, o) => json!(o),
        Setting::Stc(v) => json!({ "mode": v.mode(), "ms": v.ms() }),
        Setting::Afk(v) => json!(v.map(|a| json!({ "low_hz": a.low_hz, "high_hz": a.high_hz, "duty_pct": a.duty_pct, "start": a.start, "stop": a.stop, "band_stop": a.band_stop }))),
        Setting::Erc(v) => json!(v),
        Setting::Roi(v) => json!(v.map(|r| json!({ "x": r.x, "y": r.y, "width": r.width, "height": r.height }))),
        Setting::Batch(v) => json!(v),
    }
}

fn table() -> Value {
    let dev = unievent_profile::imx636();
    let rows: Vec<Value> = dev.settings.iter().map(|s| {
        let kind = match s.kind {
            unievent_profile::Kind::Int { min, max, unit } => json!({ "int": [min, max], "unit": unit }),
            unievent_profile::Kind::Choice(c) => json!({ "choice": c }),
            unievent_profile::Kind::Bool => json!("bool"),
            _ => json!("other"),
        };
        let default = match &s.default {
            unievent_profile::Value::Int(i) => json!(i),
            unievent_profile::Value::Bool(b) => json!(b),
            unievent_profile::Value::Text(t) => json!(t),
            unievent_profile::Value::Mask { name, .. } => json!(name),
        };
        json!({ "key": s.key, "kind": kind, "default": default, "drops_events": unievent_profile::IMX636_DROPS_EVENTS.contains(&s.key), "source": s.source })
    }).collect();
    let presets: Vec<Value> = dev.presets.iter().map(|p| json!({ "name": p.name, "source": p.source })).collect();
    json!({ "settings": rows, "presets": presets, "factory_batch_ms": FACTORY_BATCH_MS })
}

/// The sensor answer's IMX636 block: the table, what the camera holds now, and the newest ledger entries.
pub fn refresh_answer(sh: &Shared) {
    let now = *lock(&sh.imx636_want);
    let mask = lock(&sh.noise).imx636_held.len();
    let changes: Vec<Value> = lock(&sh.ledger).sensor_settings.iter().rev().take(32).cloned().collect();
    let mut s = lock(&sh.sensor);
    s.status = "supported".into();
    s.message = Some(HOW.into());
    s.subdev = None;
    s.controls = Vec::new();
    s.stc = now.stc.mode().into();
    s.stc_ms = now.stc.ms().unwrap_or(s.stc_ms);
    s.imx636 = Some(json!({ "table": table(), "settings": settings_json(&now, mask), "connected": lock(&sh.imx636_ctl).is_some(), "ledger": changes }));
}

fn int(v: &Value, k: &str) -> Result<Option<i64>, String> {
    match v.get(k) {
        None | Some(Value::Null) => Ok(None),
        Some(x) => x.as_f64().filter(|f| f.is_finite() && f.fract() == 0.0).map(|f| Some(f as i64)).ok_or(format!("{k} must be a whole number")),
    }
}

fn u(v: &Value, k: &str, d: u32) -> Result<u32, String> {
    int(v, k)?.map_or(Ok(d), |x| u32::try_from(x).map_err(|_| format!("{k} must not be negative")))
}

fn preset(name: &str) -> Result<Vec<Setting>, String> {
    let dev = unievent_profile::imx636();
    let p = dev.presets.iter().find(|p| p.name == name).ok_or(format!("preset must be one of {:?}", dev.presets.iter().map(|p| p.name).collect::<Vec<_>>()))?;
    let mut want = Settings::factory();
    let mut stc = ("off".to_string(), 10u32);
    for (k, v) in &p.values {
        match (k.strip_prefix("sensor.bias_"), v) {
            (Some(n), unievent_profile::Value::Int(o)) => want.with(&Setting::bias(n, *o as i16).map_err(|e| e.to_string())?),
            _ => match (*k, v) {
                ("sensor.stc", unievent_profile::Value::Text(m)) => stc.0 = m.clone(),
                ("sensor.stc_ms", unievent_profile::Value::Int(m)) => stc.1 = *m as u32,
                ("transport.batch_ms", unievent_profile::Value::Text(m)) => want.batch_ms = m.parse().map_err(|_| format!("preset {name}: batch {m}"))?,
                _ => return Err(format!("preset {name}: {k} is not handled")),
            },
        }
    }
    want.stc = Stc::parse(&stc.0, stc.1).ok_or(format!("preset {name}: stc {}", stc.0))?;
    Ok(want.all())
}

/// The settings a `sensor.set` asks, in the order they are written, checked before anything is written.
pub fn parse(cur: &Settings, a: &Value) -> Result<Vec<Setting>, String> {
    let mut out = Vec::new();
    if let Some(p) = a.get("preset").and_then(Value::as_str) {
        out.extend(preset(p)?);
    }
    for key in ["bias", "controls"] {
        if let Some(m) = a.get(key).and_then(Value::as_object) {
            for (k, v) in m {
                let o = v.as_f64().filter(|f| f.is_finite() && f.fract() == 0.0).ok_or(format!("{k} must be a whole-number offset"))?;
                out.push(Setting::bias(k.strip_prefix("bias_").unwrap_or(k), o as i16).map_err(|e| e.to_string())?);
            }
        }
    }
    if a.get("stc").is_some() || a.get("stc_ms").is_some() {
        let mode = a.get("stc").and_then(Value::as_str).unwrap_or(cur.stc.mode());
        let ms = u(a, "stc_ms", cur.stc.ms().unwrap_or(10))?;
        out.push(Setting::Stc(Stc::parse(mode, ms).ok_or(format!("stc must be one of {:?}", Stc::MODES))?));
    }
    if let Some(v) = a.get("afk") {
        let base = cur.afk.unwrap_or_default();
        let on = v.get("on").map_or(Ok(cur.afk.is_some()), |b| b.as_bool().ok_or("afk.on must be true or false"))?;
        let band_stop = v.get("band_stop").map_or(Ok(base.band_stop), |b| b.as_bool().ok_or("afk.band_stop must be true or false"))?;
        let a = Afk { low_hz: u(v, "low_hz", base.low_hz)?, high_hz: u(v, "high_hz", base.high_hz)?, duty_pct: u(v, "duty_pct", base.duty_pct)?, start: u(v, "start", base.start)?, stop: u(v, "stop", base.stop)?, band_stop };
        out.push(Setting::Afk(on.then_some(a)));
    }
    if let Some(v) = a.get("erc") {
        let on = v.get("on").map_or(Ok(true), |b| b.as_bool().ok_or("erc.on must be true or false"))?;
        out.push(Setting::Erc(if on { Some(u(v, "kev_s", cur.erc.unwrap_or(20_000))?) } else { None }));
    }
    if let Some(v) = a.get("roi") {
        let r = if v.is_null() || v.get("on") == Some(&Value::Bool(false)) {
            None
        } else {
            let p = |k: &str| u(v, k, u32::MAX).and_then(|x| u16::try_from(x).map_err(|_| format!("roi.{k} is required (pixels)")));
            Some(Roi { x: p("x")?, y: p("y")?, width: p("width")?, height: p("height")? })
        };
        out.push(Setting::Roi(r));
    }
    if a.get("batch_ms").is_some() {
        let ms = u(a, "batch_ms", 0)?;
        if !BATCH_MS.contains(&ms) {
            return Err("batch_ms must be 1, 2 or 4".into());
        }
        out.push(Setting::Batch(ms));
    }
    for s in &out {
        s.check().map_err(|e| e.to_string())?;
    }
    if out.is_empty() {
        return Err("Nothing to set: give preset, bias, stc, afk, erc, roi or batch_ms.".into());
    }
    Ok(out)
}

fn readback_json(r: &[Readback]) -> Value {
    json!(r.iter().map(|r| json!({ "register": format!("{:#06x}", r.address), "wrote": format!("{:#010x}", r.wrote), "read": format!("{:#010x}", r.read), "bits": format!("{:#010x}", r.mask) })).collect::<Vec<_>>())
}

/// How a declared change ended: held (read back), failed (with the read-backs taken before it stopped: the camera may
/// hold part of it, so the setting is unknown), or still being written.
pub enum Outcome<'a> {
    Writing,
    Held(&'a [Readback]),
    Failed(String, &'a [Readback]),
}

/// Adds one declared sensor setting to the ledger: when it took effect (wall clock, the newest sensor time and packet
/// before it), what was asked, whether the camera holds it, and whether it drops events on the sensor.
pub fn declare(sh: &Shared, what: &str, s: Option<&Setting>, r: Outcome<'_>) -> Value {
    let cam = lock(&sh.noise).cam;
    let mut e = json!({
        "utc": now_utc(), "event": what, "camera_start": cam,
        "sensor_us": sh.newest_sensor_us.load(Relaxed), "after_packet_seq": sh.last_seq.load(Relaxed),
    });
    if let Some(s) = s {
        e["setting"] = json!(s.key());
        e["value"] = value_json(s);
        e["drops_events"] = json!(s.drops_events());
    }
    match r {
        Outcome::Writing => e["state"] = json!("writing"),
        Outcome::Held(rb) => {
            e["ok"] = json!(true);
            e["read_back"] = readback_json(rb);
            if let (Some(Setting::Erc(Some(_))), Some(k)) = (s, erc_effective_kev_s(rb)) {
                e["effective_kev_s"] = json!(k);
                e["reference_period_us"] = json!(ERC_PERIOD_US);
            }
        }
        Outcome::Failed(m, rb) => {
            e["ok"] = json!(false);
            e["message"] = json!(m);
            e["read_back"] = readback_json(rb);
            e["state"] = json!("unknown");
        }
    }
    let mut l = lock(&sh.ledger);
    if l.sensor_settings.len() >= LEDGER_KEEP {
        l.sensor_settings.pop_front();
        l.sensor_settings_dropped += 1;
    }
    l.sensor_settings.push_back(e.clone());
    e
}

/// A camera start holds what its start wrote: the ledger names what every event of this start is made under. Called
/// once the start's generation, its packet counter and the noise state's camera number exist (live.rs `once_sourced`).
pub fn started(sh: &Arc<Shared>, ctl: Controls) {
    let _one = lock(&sh.imx636_cmd);
    let now = ctl.settings();
    *lock(&sh.imx636_ctl) = Some(ctl);
    held(sh, &now);
    let mut e = declare(sh, "camera_start", None, Outcome::Held(&[]));
    e["settings"] = settings_json(&now, lock(&sh.noise).imx636_held.len());
    if let Some(last) = lock(&sh.ledger).sensor_settings.back_mut() {
        *last = e;
    }
    refresh_answer(sh);
    sh.sensor_note();
}

/// The camera stopped: no command reaches it until the next start.
pub fn stopped(sh: &Shared) {
    let _one = lock(&sh.imx636_cmd);
    *lock(&sh.imx636_ctl) = None;
    refresh_answer(sh);
}

fn held(sh: &Shared, now: &Settings) {
    let mask = lock(&sh.noise).imx636_held.len();
    *lock(&sh.imx636_want) = *now;
    lock(&sh.ledger).sensor_dropping = dropping(now, mask);
    lock(&sh.noise).imx636_settings = settings_json(now, mask);
}

/// Recordings label the packets from the next one on as written under neither the old nor the new value of `s`.
fn writing(sh: &Shared, before: &Settings, s: &Setting) {
    let mut v = settings_json(before, lock(&sh.noise).imx636_held.len());
    v["state"] = json!("writing");
    v["writing"] = json!({ "setting": s.key(), "value": value_json(s), "drops_events": s.drops_events() });
    lock(&sh.noise).imx636_settings = v;
    sh.sensor_note();
}

struct Boundary {
    after: u64,
    bytes: Option<u64>,
    seq: Option<u64>,
    /// The packets the ledger lane of the camera start that wrote the change has seen; never another start's.
    cursor: Arc<AtomicU64>,
}

impl Boundary {
    fn new(sh: &Shared, ctl: &Controls) -> Boundary {
        let cursor = lock(&sh.imx636_cursor).clone().unwrap_or_default();
        Boundary { after: ctl.mark().transfers() + WATERMARK_TRANSFERS, bytes: None, seq: None, cursor }
    }

    fn step(&mut self, ctl: &Controls) -> Option<u64> {
        let m = ctl.mark();
        if self.bytes.is_none() && m.transfers() >= self.after {
            self.bytes = Some(m.received());
        }
        if let (Some(b), None) = (self.bytes, self.seq) {
            self.seq = m.passed(b);
        }
        self.seq.filter(|&s| self.cursor.load(Relaxed) >= s)
    }
}

/// The ledger cursor of a new camera start: a fresh counter its own ledger lane advances, no other start's.
pub fn ledger_cursor(sh: &Shared) -> Arc<AtomicU64> {
    let c = Arc::new(AtomicU64::new(0));
    *lock(&sh.imx636_cursor) = Some(c.clone());
    c
}

/// Whether `ctl` is still the camera start `cam` that wrote the change; read under the command mutex, which a stop
/// and a start take.
fn current(sh: &Shared, ctl: &Controls, cam: u64) -> bool {
    ctl.live() && lock(&sh.noise).cam == cam && lock(&sh.imx636_ctl).as_ref().is_some_and(|c| std::ptr::eq(c.mark(), ctl.mark()))
}

fn past_boundary(ctl: &Controls, b: &mut Boundary) -> Option<u64> {
    let start = Instant::now();
    while start.elapsed() < BOUNDARY_MAX {
        if let Some(seq) = b.step(ctl) {
            return Some(seq);
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    None
}

static CHANGE_ID: AtomicU64 = AtomicU64::new(1);

fn entry(sh: &Shared, id: u64, f: impl FnOnce(&mut Value)) {
    if let Some(e) = lock(&sh.ledger).sensor_settings.iter_mut().rev().find(|e| e["change_id"] == id) {
        f(e);
    }
}

fn reconcile(sh: Arc<Shared>, ctl: Controls, mut b: Boundary, id: u64, cam: u64) {
    let owner = sh.clone();
    let stopped = move |sh: &Shared| entry(sh, id, |e| e["boundary"] = json!("pending: the camera stopped before the packets captured before the write were all decoded"));
    let spawned = std::thread::Builder::new().name("imx636-pending".into()).spawn(move || loop {
        if !ctl.live() || lock(&sh.noise).cam != cam {
            stopped(&sh);
            return;
        }
        if b.step(&ctl).is_some() {
            let _one = lock(&sh.imx636_cmd);
            let Some(seq) = b.step(&ctl).filter(|_| current(&sh, &ctl, cam)) else {
                stopped(&sh);
                return;
            };
            #[cfg(test)]
            tests::reconcile_holds();
            let at = sh.mono_us();
            entry(&sh, id, |e| {
                if let Some(m) = e.as_object_mut() {
                    m.remove("state");
                }
                e["confirmed_after_packet_seq"] = json!(seq);
                e["confirmed_mono_us"] = json!(at);
                e["boundary"] = json!("confirmed after the timeout, once every packet captured before the write was decoded");
            });
            if lock(&sh.noise).imx636_settings["pending_change"] == id {
                held(&sh, &ctl.settings());
                sh.sensor_note();
            }
            refresh_answer(&sh);
            return;
        }
        std::thread::sleep(Duration::from_millis(5));
    });
    if spawned.is_err() {
        entry(&owner, id, |e| e["boundary"] = json!("pending: the thread that confirms it later did not start"));
    }
}

fn pending(sh: &Shared, now: &Settings, s: &Setting, id: u64) {
    let mask = lock(&sh.noise).imx636_held.len();
    *lock(&sh.imx636_want) = *now;
    lock(&sh.ledger).sensor_dropping = dropping(now, mask);
    let mut n = lock(&sh.noise);
    n.imx636_settings["state"] = json!("pending");
    n.imx636_settings["pending"] = json!(format!("{} was written and read back, but the packets captured before the write were not all decoded within {} ms", s.key(), BOUNDARY_MAX.as_millis()));
    n.imx636_settings["pending_change"] = json!(id);
}

/// One setting through the camera: the pending interval declared before the write, the write and its read-back, then
/// what the camera holds and the confirmed declaration after the packets that may predate it. Err on a failure.
fn one(sh: &Arc<Shared>, ctl: &Controls, what: &str, s: &Setting) -> Result<Value, String> {
    let before = ctl.settings();
    declare(sh, what, Some(s), Outcome::Writing);
    writing(sh, &before, s);
    let (a, r) = (sh.mono_us(), ctl.apply(s));
    let b = sh.mono_us();
    let (id, cam) = (CHANGE_ID.fetch_add(1, Relaxed), lock(&sh.noise).cam);
    let mut boundary = Boundary::new(sh, ctl);
    let placed = if r.is_ok() { past_boundary(ctl, &mut boundary) } else { None };
    match (&r, placed) {
        (Ok(_), None) => pending(sh, &ctl.settings(), s, id),
        _ => held(sh, &ctl.settings()),
    }
    sh.sensor_note();
    match r {
        Ok(rb) => {
            let mut e = declare(sh, what, Some(s), Outcome::Held(&rb));
            e["write_mono_us"] = json!([a, b]);
            e["change_id"] = json!(id);
            match placed {
                Some(seq) => e["confirmed_after_packet_seq"] = json!(seq),
                None => {
                    e["state"] = json!("pending");
                    e["timed_out_mono_us"] = json!(sh.mono_us());
                    e["boundary"] = json!(format!("pending: the packets captured before the write were not all decoded within {} ms", BOUNDARY_MAX.as_millis()));
                }
            }
            if let Some(last) = lock(&sh.ledger).sensor_settings.back_mut() {
                *last = e.clone();
            }
            if placed.is_none() {
                reconcile(sh.clone(), ctl.clone(), boundary, id, cam);
            }
            Ok(e)
        }
        Err(f) => {
            let m = format!("{}: {f}", s.key());
            declare(sh, what, Some(s), Outcome::Failed(m.clone(), &f.read_back));
            Err(m)
        }
    }
}

fn run(sh: &Arc<Shared>, what: &str, todo: impl FnOnce(&Settings) -> Result<Vec<Setting>, String>, fail: &str) -> Result<Value, String> {
    let _one = lock(&sh.imx636_cmd);
    let ctl = lock(&sh.imx636_ctl).clone().filter(Controls::live).ok_or("The IMX636 is not streaming, so its settings cannot be written now.")?;
    let todo = todo(&ctl.settings())?;
    let mut done = Vec::new();
    let mut failed = None;
    for s in &todo {
        match one(sh, &ctl, what, s) {
            Ok(e) => done.push(e),
            Err(m) => {
                failed = Some(m);
                break;
            }
        }
    }
    let now = ctl.settings();
    refresh_answer(sh);
    match failed {
        Some(m) => Err(format!("{fail} {m}. The camera may hold part of it, so it is marked unknown until a reset or the next camera start writes it again.")),
        None => Ok(json!({ "applied": done, "settings": settings_json(&now, lock(&sh.noise).imx636_held.len()) })),
    }
}

/// Writes each setting in order; the first that fails or does not read back stops the rest and is reported.
pub fn set(sh: &Arc<Shared>, a: &Value) -> Result<Value, String> {
    run(sh, "set", |cur| parse(cur, a), "The camera did not take the setting")
}

/// Every setting written again at its factory value (`Settings::factory()`, batching at the firmware's 4 ms) and read
/// back, whatever Studio believes the camera holds.
pub fn reset(sh: &Arc<Shared>) -> Result<Value, String> {
    run(sh, "reset", |_| Ok(Settings::factory().all()), "The camera did not take the factory setting")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc::{channel, Receiver, Sender};

    static HOLD: std::sync::Mutex<Option<(Sender<()>, Receiver<()>)>> = std::sync::Mutex::new(None);

    pub(super) fn reconcile_holds() {
        let hold = lock(&HOLD).take();
        if let Some((reached, go)) = hold {
            let _ = reached.send(());
            let _ = go.recv();
        }
    }

    #[test]
    fn a_stop_and_restart_while_a_reconcile_holds_the_identity_waits_until_it_has_confirmed() {
        use unievent_backend_imx636::fake::FakeLink;
        let dir = crate::test_root().join(format!("studio-imx636-race-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let sh = Shared::new(dir.clone(), true);
        let open = || unievent_backend_imx636::Imx636::open(FakeLink::new(vec![0; 512], 256).hold(0), unievent_backend_imx636::Options::default()).unwrap();
        let (first, next) = (open(), open());
        let ctl = first.controls();
        started(&sh, ctl.clone());
        let id = 4_242u64;
        lock(&sh.ledger).sensor_settings.push_back(json!({ "change_id": id, "state": "pending" }));
        lock(&sh.noise).imx636_settings["pending_change"] = json!(id);
        ledger_cursor(&sh).store(5, Relaxed);
        let mut b = Boundary::new(&sh, &ctl);
        (b.bytes, b.seq) = (Some(0), Some(5));
        let (reached_tx, reached) = channel();
        let (go, go_rx) = channel();
        *lock(&HOLD) = Some((reached_tx, go_rx));
        let cam = lock(&sh.noise).cam;
        reconcile(sh.clone(), ctl.clone(), b, id, cam);
        reached.recv_timeout(Duration::from_secs(5)).expect("the reconcile reached its write with the identity checked");
        let (owner, ctl_next) = (sh.clone(), next.controls());
        let restart = std::thread::spawn(move || {
            stopped(&owner);
            let at = owner.mono_us();
            lock(&owner.noise).cam += 1;
            started(&owner, ctl_next);
            at
        });
        std::thread::sleep(Duration::from_millis(200));
        go.send(()).unwrap();
        let stopped_at = restart.join().unwrap();
        let until = Instant::now() + Duration::from_secs(5);
        let confirmed = loop {
            let c = lock(&sh.ledger).sensor_settings.iter().find(|e| e["change_id"] == id).and_then(|e| e["confirmed_mono_us"].as_u64());
            if c.is_some() || Instant::now() > until {
                break c;
            }
            std::thread::sleep(Duration::from_millis(5));
        };
        let confirmed = confirmed.expect("the change was current when its identity was checked, so it is confirmed");
        assert!(confirmed < stopped_at, "IMX636_RECONCILE_MUST_HOLD_THE_COMMAND_MUTEX: the change was confirmed at {confirmed} us, after the camera stopped at {stopped_at} us and the next start began");
        drop(sh);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_change_pending_across_a_stop_and_restart_is_confirmed_only_by_its_own_camera_start() {
        use unievent_backend_imx636::fake::FakeLink;
        let dir = crate::test_root().join(format!("studio-imx636-restart-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let sh = Shared::new(dir.clone(), true);
        let a = ledger_cursor(&sh);
        a.store(3, Relaxed);
        sh.last_seq.store(3, Relaxed);
        let backend = unievent_backend_imx636::Imx636::open(FakeLink::new(vec![0; 512], 256).hold(0), unievent_backend_imx636::Options::default()).unwrap();
        let ctl = backend.controls();
        let mut b = Boundary::new(&sh, &ctl);
        (b.bytes, b.seq) = (Some(0), Some(5));
        assert_eq!(b.step(&ctl), None, "the start that wrote the change has decoded only to packet 3");
        stopped(&sh);
        sh.last_seq.store(0, Relaxed);
        let next = ledger_cursor(&sh);
        next.store(50, Relaxed);
        sh.last_seq.store(50, Relaxed);
        assert_eq!(b.step(&ctl), None, "IMX636_RECONCILE_MUST_USE_ITS_OWN_START: the next camera start's ledger at packet 50 confirms a change written before packet 5 of the earlier start");
        next.store(0, Relaxed);
        a.store(5, Relaxed);
        assert_eq!(b.step(&ctl), Some(5), "its own start's ledger past the write confirms it");
        let cam = lock(&sh.noise).cam;
        assert!(!current(&sh, &ctl, cam), "after the stop the earlier start is no longer current");
        drop(sh);
        let _ = std::fs::remove_dir_all(dir);
    }
}
