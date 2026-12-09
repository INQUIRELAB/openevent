//! Sensor settings that are real: the SDK's STC/trail filter facility (through the session's control handle), the
//! GenX320 driver's own V4L2 controls (biases, ERC), read from and written to the sensor sub-device with the
//! extended-control ioctls, the hot-pixel mask through the driver's `pxl_set` control, and the anti-flicker filter
//! over I2C. The sensor is powered down between streams, so everything is applied again at each camera start, in a
//! fixed order: biases and ERC, STC, the mask, anti-flicker ([`start_sequence`]). One thread does all of it
//! ([`owner`]): commands ask it and wait a bounded time for its answer ([`admit`]), and a camera start asks it
//! without waiting. STC and anti-flicker both read-modify-write the sensor's SRAM power registers, so anti-flicker
//! waits while an STC transaction is not confirmed ([`TxLog::outstanding`]).

use crate::engine::{lock, now_utc};
use crate::noise::{self, Afk, Mask};
use crate::state::Shared;
use serde::Serialize;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::time::{Duration, Instant};

#[derive(Clone, Debug, Serialize)]
pub struct Ctrl {
    /// The driver's name, lower case with underscores (`bias_fo`).
    pub name: String,
    pub id: u32,
    /// int, bool or int64.
    pub kind: &'static str,
    pub min: i64,
    pub max: i64,
    pub step: i64,
    pub default: i64,
    pub value: Option<i64>,
}

#[derive(Clone, Debug, Serialize)]
pub struct SensorState {
    pub stc: String,
    pub stc_ms: u32,
    /// idle, pending, applied, failed, unsupported.
    pub status: String,
    pub message: Option<String>,
    pub stc_held: Option<(String, u32)>,
    pub effective: Option<String>,
    /// The sensor sub-device holding the driver controls, when one was found.
    pub subdev: Option<String>,
    pub controls: Vec<Ctrl>,
    /// Values the user set (by name), applied at every camera start.
    pub wanted: BTreeMap<String, i64>,
    /// Sensor owner threads given up on since Studio started (a thread stuck in a call that never returns stays
    /// stuck until the process ends). Never reset, never saved.
    pub owners_retired: u64,
    /// The IMX636's settings table, what it holds and the newest ledger entries (studio imx636.rs).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub imx636: Option<Value>,
    pub cam: u64,
}

impl SensorState {
    pub fn new(persist: Option<&Value>) -> SensorState {
        let p = persist.cloned().unwrap_or(json!({}));
        let wanted = p.get("controls").and_then(Value::as_object).map(|m| m.iter().filter_map(|(k, v)| Some((k.clone(), v.as_i64()?))).collect()).unwrap_or_default();
        SensorState {
            stc: p.get("stc").and_then(Value::as_str).filter(|s| unievent_backend_genx320::tx::MODES.contains(s)).unwrap_or("off").to_string(),
            stc_ms: p.get("stc_ms").and_then(Value::as_u64).map_or(10, |m| m.clamp(1, 100) as u32),
            status: "idle".into(),
            message: None,
            stc_held: None,
            effective: None,
            subdev: None,
            controls: Vec::new(),
            wanted,
            owners_retired: 0,
            imx636: None,
            cam: 0,
        }
    }

    pub fn persist(&self) -> Value {
        json!({ "stc": self.stc, "stc_ms": self.stc_ms, "controls": self.wanted })
    }

    fn forget(&mut self) {
        self.stc_held = None;
        for c in &mut self.controls {
            c.value = None;
        }
    }
}

pub fn camera_changed(sh: &Shared, cam: u64, streaming: bool) {
    lock(&sh.noise).camera(cam, streaming);
    let mut s = lock(&sh.sensor);
    s.cam = cam;
    s.forget();
    s.status = "idle".into();
    s.message = None;
}

// --------------------------------------------------------------------------------------------- STC transactions

/// The STC transactions of one camera start. The backend runs one transaction at a time (it answers Busy otherwise)
/// and ends each accepted request with one Config record carrying the bytes asked, which the ledger lane delivers.
/// A record answers the oldest unanswered request that asked the same bytes; a record that matches none answers
/// nothing, so it never releases the fence of the request still running. When the ledger lane declares
/// a gap ([`TxLog::gap`]), a record may be lost: every unanswered request becomes unknown, and its fence holds for
/// [`TX_SETTLE`] (the longest a transaction takes) before the STC setting is written again. Only unanswered requests
/// and the newest [`TX_KEEP`] answers are kept.
#[derive(Debug, Default)]
pub struct TxLog {
    cam: u64,
    /// Request number of `reqs[0]`.
    base: usize,
    reqs: std::collections::VecDeque<Req>,
    /// Records that matched no unanswered request.
    pub unmatched: u64,
    /// Until when unknown requests still fence the registers.
    settle_until: Option<Instant>,
    /// A request became unknown: the STC setting is written again once nothing fences (at most twice per start).
    resync: bool,
    resyncs: u32,
    #[cfg(test)]
    test_now: Option<Instant>,
}

#[derive(Debug)]
struct Req {
    bytes: Vec<u8>,
    answer: Option<Result<(), String>>,
    at: Instant,
}

/// How long an STC transaction can take (Busy retries, then its Config record): after a gap, unknown requests fence
/// the registers this long.
pub const TX_SETTLE: Duration = Duration::from_secs(6);
/// Answered requests kept per camera start (the newest).
pub const TX_KEEP: usize = 16;
const TX_UNKNOWN: &str = "the sensor's confirmation was lost (the ledger lane had a gap), so it is not known whether the change holds";
const TX_SILENT: &str = "the sensor did not confirm the change, so it is not known whether it holds";

impl TxLog {
    fn now(&self) -> Instant {
        #[cfg(test)]
        if let Some(now) = self.test_now { return now; }
        Instant::now()
    }

    /// A new camera start: nothing asked or answered in it yet.
    pub fn camera(&mut self, cam: u64) {
        *self = TxLog { cam, #[cfg(test)] test_now: Some(Instant::now() - Duration::from_secs(60)), ..TxLog::default() };
    }

    /// The backend accepted a request asking `requested` in camera start `cam`: the request's number.
    pub fn accepted(&mut self, cam: u64, requested: &[u8]) -> Option<usize> {
        if cam != self.cam {
            return None;
        }
        self.reqs.push_back(Req { bytes: requested.to_vec(), answer: None, at: self.now() });
        Some(self.base + self.reqs.len() - 1)
    }

    /// A Config record of camera start `cam` came (`outcome` in lower case).
    pub fn record(&mut self, cam: u64, requested: &[u8], outcome: &str) {
        if cam != self.cam {
            return;
        }
        match self.reqs.iter_mut().find(|r| r.answer.is_none() && r.bytes == requested) {
            Some(r) => r.answer = Some(if outcome == "committed" { Ok(()) } else { Err(format!("the sensor reported {outcome}")) }),
            None => self.unmatched += 1,
        }
        self.retire();
    }

    /// The ledger lane declared a gap in camera start `cam`: a record may be lost. Unanswered requests become
    /// unknown; returns whether there were any (the STC setting is then written again once they settle).
    pub fn gap(&mut self, cam: u64) -> bool {
        if cam != self.cam {
            return false;
        }
        let mut any = false;
        for r in self.reqs.iter_mut().filter(|r| r.answer.is_none()) {
            r.answer = Some(Err(TX_UNKNOWN.into()));
            any = true;
        }
        if any {
            self.settle_until = Some(self.now() + TX_SETTLE);
            self.resync = true;
        }
        self.retire();
        any
    }

    /// A request still unanswered after [`TX_SETTLE`] has ended in the backend one way or the other: it becomes
    /// unknown and stops fencing.
    fn expire(&mut self) {
        let now = self.now();
        for r in self.reqs.iter_mut().filter(|r| r.answer.is_none() && now.duration_since(r.at) >= TX_SETTLE) {
            r.answer = Some(Err(TX_SILENT.into()));
            self.resync = true;
        }
    }

    fn retire(&mut self) {
        while self.reqs.len() > TX_KEEP && self.reqs.front().is_some_and(|r| r.answer.is_some()) {
            self.reqs.pop_front();
            self.base += 1;
        }
    }

    /// Request `k`'s answer: `None` while its record has not come.
    pub fn outcome(&self, cam: u64, k: usize) -> Option<Result<(), String>> {
        if cam != self.cam {
            return Some(Err("the camera restarted before the sensor confirmed it".into()));
        }
        match k.checked_sub(self.base).and_then(|i| self.reqs.get(i)) {
            Some(r) => r.answer.clone(),
            None => Some(Err("this change is no longer tracked".into())),
        }
    }

    /// Whether the backend may still be writing the sensor's registers in camera start `cam`: a request without its
    /// record, or unknown requests still settling. Then neither another STC change nor anti-flicker may touch them.
    pub fn outstanding(&mut self, cam: u64) -> bool {
        self.expire();
        cam == self.cam && (self.reqs.iter().any(|r| r.answer.is_none()) || self.settle_until.is_some_and(|t| self.now() < t))
    }

    /// After a request became unknown, once nothing fences: true once, so the owner writes the STC setting again.
    pub fn settled(&mut self, cam: u64) -> bool {
        if cam == self.cam && self.resync && !self.outstanding(cam) {
            self.resync = false;
            self.settle_until = None;
            self.resyncs += 1;
            return self.resyncs <= 2;
        }
        false
    }

    #[cfg(test)]
    fn kept(&self) -> usize {
        self.reqs.len()
    }
}

/// Runs the SDK's STC/trail filter facility (`sensor.stc_ms`, then `sensor.stc`) in camera start `cam`: each
/// request is retried while the backend is Busy (3 s), then waits for its own Config record (3 s). A request whose
/// record has not come fences every later one, and anti-flicker, until it comes or the camera starts again.
fn stc_tx(sh: &Arc<Shared>, cam: u64, mode: &str, ms: u32) -> Result<(), String> {
    use unievent_backend::ConfigError;
    let r = (|| {
        let ctl = lock(&sh.control).clone().ok_or("The live camera is not running, so sensor settings cannot be applied.")?;
        if lock(&sh.tx_log).outstanding(cam) {
            return Err("An earlier STC change is not confirmed by the sensor yet; this one is applied at the next camera start.".to_string());
        }
        {
            let mut s = lock(&sh.sensor);
            s.status = "pending".into();
            s.stc_held = None;
        }
        let send = |facility: &str, value: &[u8]| -> Result<(), String> {
            let until = Instant::now() + Duration::from_secs(3);
            loop {
                match ctl.configure(facility, value) {
                    Ok(()) => break,
                    Err(ConfigError::Busy) if Instant::now() < until => std::thread::sleep(Duration::from_millis(30)),
                    Err(e) => return Err(format!("{facility}: {e:?}")),
                }
            }
            let k = lock(&sh.tx_log).accepted(cam, value).ok_or(format!("{facility}: the camera restarted"))?;
            let until = Instant::now() + Duration::from_secs(3);
            loop {
                if let Some(r) = lock(&sh.tx_log).outcome(cam, k) {
                    return r.map_err(|e| format!("{facility}: {e}"));
                }
                if Instant::now() >= until {
                    return Err(format!("{facility}: the sensor did not confirm the change within 3 s"));
                }
                std::thread::sleep(Duration::from_millis(10));
            }
        };
        send(unievent_backend_genx320::tx::STC_MS, &ms.to_le_bytes())?;
        send(unievent_backend_genx320::tx::STC, mode.as_bytes())
    })();
    let mut s = lock(&sh.sensor);
    if s.cam != cam || s.status == "not_responding" {
        return r;
    }
    match &r {
        Ok(()) => {
            s.status = "applied".into();
            s.message = None;
            s.stc_held = Some((mode.to_string(), ms));
        }
        Err(e) => {
            s.status = "failed".into();
            s.message = Some(e.clone());
            s.stc_held = None;
        }
    }
    r
}

// ----------------------------------------------------------------------------------------------- the device

/// One sensor as the owner sees it: the camera, or a recording fake in the tests.
pub trait SensorDev {
    /// Reads the driver controls and their values again.
    fn refresh(&mut self) -> Result<(), String> {
        Ok(())
    }
    /// Biases and ERC: the values the user set.
    fn controls(&mut self) -> Result<(), String>;
    /// The STC/trail filter as set; `at_start` skips it when it is off (the sensor starts with it off).
    fn stc(&mut self, at_start: bool) -> Result<(), String>;
    /// One write of the driver's pixel grid (`pxl_set`).
    fn pxl_set(&mut self, rows: &[[u32; 10]]) -> Result<(), String>;
    /// The grid the driver holds now (read back with `VIDIOC_G_EXT_CTRLS`).
    fn pxl_get(&mut self) -> Result<Vec<[u32; 10]>, String>;
    /// Anti-flicker on or off; returns the pipeline register read back.
    fn afk(&mut self, a: &Afk) -> Result<u32, String>;
    /// Whether an STC transaction is not confirmed (anti-flicker must not run).
    fn fenced(&self) -> bool {
        false
    }
}

/// The mask on the sensor. The driver (`genx320_roi_pixel.c`) keeps a cached grid and rewrites only rows that differ
/// from it, and the cache can disagree with the sensor: its load-time fill covers 10 bytes of each 40-byte row, and a
/// sensor powered down between streams comes back with every pixel on while the cache keeps the old mask (another
/// program's, or an earlier Studio's). So `full` (a camera start, or no confirmed write in this start) writes every
/// pixel on first: each row whose cache holds any muted pixel is rewritten on, every other row already is on in the
/// sensor (its power-up state); then the grid, which rewrites exactly the rows it mutes. A fully muted row is
/// rewritten too, which an all-off first write would skip, and the sensor is never muted whole in between, so a
/// recording loses nothing to the write. Without `full` one write of the grid: the cache matches the sensor, and the
/// driver rewrites exactly the rows that change. The write counts only when the driver then holds exactly the grid
/// asked: the cache is read back and compared.
pub fn write_mask(d: &mut dyn SensorDev, m: Option<&Mask>, full: bool) -> Result<(), String> {
    if full && m.is_some() {
        d.pxl_set(&noise::rows(None))?;
    }
    let want = noise::rows(m);
    d.pxl_set(&want)?;
    let got = d.pxl_get()?;
    if got == want {
        return Ok(());
    }
    let off = |g: &[[u32; 10]]| g.iter().map(|r| r.iter().map(|w| w.count_zeros() as u64).sum::<u64>()).sum::<u64>();
    Err(format!("the driver holds {} muted pixels after the write, not the {} asked", noise::group(off(&got)), noise::group(off(&want))))
}

/// The answer anti-flicker gets while an STC transaction is not confirmed.
pub const AFK_WAITS: &str = "Anti-flicker waits until the sensor confirms the STC change.";

/// What a start sequence did.
pub struct Started {
    pub controls: Result<(), String>,
    pub stc: Result<(), String>,
    /// The settings revision and the mask written (`None`: every pixel on), the result and how long it took.
    pub mask: (u64, Option<Arc<Mask>>, Result<(), String>, Duration),
    pub afk: (Afk, Result<u32, String>),
}

/// After every stream start, in this order: biases and ERC, STC, the hot-pixel mask (the driver's own replay at
/// power-up restores only part of it), anti-flicker. Each step reads the settings when it runs; a step that fails does
/// not stop the next, except that anti-flicker waits ([`AFK_WAITS`]) while STC is not confirmed.
pub fn start_sequence(d: &mut dyn SensorDev, mask: &dyn Fn() -> (u64, Option<Arc<Mask>>), afk: &dyn Fn() -> Afk) -> Started {
    let controls = d.controls();
    let stc = d.stc(true);
    let (rev, m) = mask();
    let t = Instant::now();
    let r = write_mask(d, m.as_deref(), true);
    let mask = (rev, m, r, t.elapsed());
    let a = afk();
    let ar = if d.fenced() { Err(AFK_WAITS.to_string()) } else { d.afk(&a) };
    Started { controls, stc, mask, afk: (a, ar) }
}

/// The live camera as a [`SensorDev`], in camera start `cam`.
struct Camera {
    sh: Arc<Shared>,
    cam: u64,
}

impl SensorDev for Camera {
    fn refresh(&mut self) -> Result<(), String> {
        refresh(&self.sh, self.cam)
    }
    fn controls(&mut self) -> Result<(), String> {
        refresh(&self.sh, self.cam)?;
        let wanted = lock(&self.sh.sensor).wanted.clone();
        write_controls(&self.sh, self.cam, &wanted)
    }
    fn stc(&mut self, at_start: bool) -> Result<(), String> {
        let (stc, ms) = {
            let s = lock(&self.sh.sensor);
            (s.stc.clone(), s.stc_ms)
        };
        if at_start && stc == "off" {
            let mut s = lock(&self.sh.sensor);
            if s.cam != self.cam || s.status == "not_responding" {
                return Err(STALE.into());
            }
            s.stc_held = Some((stc, ms));
            return Ok(());
        }
        stc_tx(&self.sh, self.cam, &stc, ms)
    }
    fn pxl_set(&mut self, rows: &[[u32; 10]]) -> Result<(), String> {
        v4l2::pxl_set(&subdev(&self.sh)?, rows)
    }
    fn pxl_get(&mut self) -> Result<Vec<[u32; 10]>, String> {
        v4l2::pxl_get(&subdev(&self.sh)?)
    }
    fn afk(&mut self, a: &Afk) -> Result<u32, String> {
        afk_i2c(a)
    }
    fn fenced(&self) -> bool {
        lock(&self.sh.tx_log).outstanding(self.cam)
    }
}

fn subdev(sh: &Shared) -> Result<String, String> {
    lock(&sh.sensor).subdev.clone().or_else(v4l2::find_subdev).ok_or_else(|| "No GenX320 sub-device was found, so the mask cannot reach the sensor.".to_string())
}

/// Records a mask write of settings revision `rev` in camera start `cam`: a confirmed write is what the sensor holds;
/// the confirmed unmask of Learn noise starts its counting after the newest packet. A write for an earlier camera
/// start is ignored.
fn record_mask(sh: &Shared, cam: u64, rev: u64, m: Option<&Arc<Mask>>, r: &Result<(), String>, took: Duration) {
    let mut again = false;
    {
        let mut n = lock(&sh.noise);
        if n.cam != cam || !n.streaming {
            return;
        }
        n.writes += 1;
        let base = json!({ "rev": rev, "cam": cam, "utc": now_utc() });
        n.sensor = match r {
            Ok(()) => {
                n.held = Some(noise::Held { rev, cam, mask: m.cloned(), utc: now_utc() });
                let mut v = base;
                v["state"] = json!(if m.is_some() { "applied" } else { "cleared" });
                v["pixels"] = json!(m.map_or(0, |m| m.xy.len()));
                v["file"] = json!(m.map(|m| m.file.clone()));
                v["hash"] = json!(m.map(|m| m.hash.clone()));
                v["seconds"] = json!(took.as_secs_f64());
                v["read_back"] = json!(true);
                v
            }
            Err(e) => {
                n.held = None;
                let mut v = base;
                v["state"] = json!("failed");
                v["message"] = json!(format!("The mask did not reach the sensor: {e}"));
                v
            }
        };
        let current = rev == n.rev;
        let seq = sh.last_seq.load(Relaxed);
        let clearing = n.learn.as_ref().is_some_and(|l| l.phase == "clearing");
        match r {
            Ok(()) if clearing && current && m.is_none() => {
                if let Some(l) = n.learn.as_mut() {
                    l.phase = "counting";
                    l.boundary = Some((cam, seq));
                }
            }
            Err(e) if clearing && current => {
                n.learn = None;
                n.rev += 1;
                again = true;
                n.result = Some(json!({ "ok": false, "message": format!("Learn noise could not switch the sensor mask off: {e}. Nothing changed.") }));
            }
            _ => {}
        }
    }
    sh.noise_changed();
    sh.sensor_note();
    if again {
        request(sh);
    }
}

/// The pipeline register value each anti-flicker state leaves (`afk_i2c`): on is enable alone, off is enable and
/// bypass, the state `afk_disable` leaves.
pub fn afk_pipe(on: bool) -> u32 {
    if on {
        0b001
    } else {
        0b101
    }
}

/// Records an anti-flicker write of `a` in camera start `cam`; the pipeline read back must be exactly the state asked,
/// else it failed. The parameters written stay with the result, so a recording names what the sensor confirmed,
/// never what is asked now. A result of an earlier camera start (the write outlived a restart) is dropped, as
/// `record_mask` drops one.
fn record_afk(sh: &Shared, cam: u64, a: &Afk, r: Result<u32, String>) -> Result<(), String> {
    let (state, out) = match r {
        Ok(pipe) if pipe == afk_pipe(a.on) => (json!({ "state": if a.on { "on" } else { "off" }, "pipe": pipe, "params": a, "utc": now_utc() }), Ok(())),
        Ok(pipe) => {
            let e = format!("The sensor reads back pipeline {pipe:#05b}, not the {:#05b} anti-flicker {} leaves.", afk_pipe(a.on), if a.on { "on" } else { "off" });
            (json!({ "state": "failed", "pipe": pipe, "params": a, "message": e, "utc": now_utc() }), Err(e))
        }
        Err(e) => (json!({ "state": if e == AFK_WAITS { "waiting" } else { "failed" }, "params": a, "message": e, "utc": now_utc() }), Err(e)),
    };
    {
        let mut n = lock(&sh.noise);
        if n.cam != cam || !n.streaming {
            return Err(STALE.into());
        }
        n.afk_state = state;
    }
    sh.sensor_note();
    out
}

/// The answer of a sensor operation that outlived its camera start.
const STALE: &str = "The camera restarted while the sensor was being written; the new start writes it again.";

// -------------------------------------------------------------------------------------------- the sensor owner

/// The work the sensor owner does, in the order it takes it when several are asked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Job {
    Start,
    Refresh,
    Controls,
    Stc,
    Mask,
    Afk,
}
const JOBS: [Job; 6] = [Job::Start, Job::Refresh, Job::Controls, Job::Stc, Job::Mask, Job::Afk];

/// The answer a command gets at once when the sensor cannot take more work now.
pub const SENSOR_BUSY: &str = "The sensor is busy. Try again in a moment.";

/// How the owner and its callers wait (shorter in the tests).
#[derive(Clone, Copy, Debug)]
pub struct Timing {
    /// Commands waiting for an answer at most; one more is busy at once.
    pub max_waiting: usize,
    /// An operation running this long has wedged the sensor: commands are busy at once until it returns.
    pub wedged: Duration,
    /// How long a command waits for its answer.
    pub answer: Duration,
    /// A failed mask write is tried again after this long, [`RETRIES`] times per target.
    pub retry_every: Duration,
}

pub const TIMING: Timing = Timing { max_waiting: 8, wedged: Duration::from_secs(10), answer: Duration::from_secs(6), retry_every: Duration::from_secs(5) };
pub const RETRIES: u32 = 3;

#[derive(Default)]
struct Q {
    asked: [u64; 6],
    served: [u64; 6],
    result: [Option<Result<(), String>>; 6],
    /// The operation running, since when, and the owner generation running it.
    running: Option<(Job, Instant, u64)>,
    waiting: usize,
    /// The owner generation: one more each time the supervisor gives up on a wedged owner.
    epoch: u64,
}

/// The sensor owner's queue: one request count per kind of work, so requests coalesce (the owner writes the newest settings
/// once for however many asked while it worked), and the answer of the newest operation of each kind.
pub struct Queue {
    q: Mutex<Q>,
    cv: Condvar,
    timing: Mutex<Timing>,
    #[cfg(test)]
    test_now: Mutex<Option<Instant>>,
    #[cfg(test)]
    completed_epochs: Mutex<Vec<u64>>,
    #[cfg(test)]
    supervised_epochs: Mutex<Vec<u64>>,
}

impl Default for Queue {
    fn default() -> Self {
        Queue::new(TIMING)
    }
}

/// The answer every waiting command gets when the supervisor gives up on a wedged operation.
pub const NOT_RESPONDING: &str = "The sensor is not responding. Studio is restarting the camera.";

impl Queue {
    fn now(&self) -> Instant {
        #[cfg(test)]
        if let Some(now) = *lock(&self.test_now) { return now; }
        Instant::now()
    }

    #[cfg(test)]
    fn advance(&self, by: Duration) {
        let q = lock(&self.q);
        let mut now = lock(&self.test_now);
        *now = Some(now.unwrap() + by);
        drop(now);
        drop(q);
        self.cv.notify_all();
    }

    pub fn new(timing: Timing) -> Queue {
        Queue { q: Mutex::new(Q::default()), cv: Condvar::new(), timing: Mutex::new(timing), #[cfg(test)] test_now: Mutex::new(None), #[cfg(test)] completed_epochs: Mutex::new(Vec::new()), #[cfg(test)] supervised_epochs: Mutex::new(Vec::new()) }
    }

    pub fn timing(&self) -> Timing {
        *lock(&self.timing)
    }

    #[cfg(test)]
    pub fn set_timing(&self, t: Timing) {
        *lock(&self.timing) = t;
    }

    /// The owner generation now.
    pub fn epoch(&self) -> u64 {
        lock(&self.q).epoch
    }

    /// Asks for `job`: its ticket, answered by the first operation of that kind that begins after this.
    pub fn ask(&self, job: Job) -> u64 {
        let t = {
            let mut q = lock(&self.q);
            q.asked[job as usize] += 1;
            q.asked[job as usize]
        };
        self.cv.notify_all();
        t
    }

    /// Wakes the owner to look again (a Config record came).
    pub fn poke(&self) {
        self.cv.notify_all();
    }

    fn enter(&self) -> Result<(), String> {
        let t = self.timing();
        let mut q = lock(&self.q);
        if q.waiting >= t.max_waiting || q.running.is_some_and(|(_, at, _)| self.now().saturating_duration_since(at) >= t.wedged) {
            return Err(SENSOR_BUSY.into());
        }
        q.waiting += 1;
        Ok(())
    }

    fn leave(&self) {
        let mut q = lock(&self.q);
        q.waiting = q.waiting.saturating_sub(1);
    }

    /// Waits until every ticket is answered, at most `answer` in all: the first error, else Ok.
    fn wait(&self, tickets: &[(Job, u64)]) -> Result<(), String> {
        let until = self.now() + self.timing().answer;
        let mut q = lock(&self.q);
        loop {
            if tickets.iter().all(|&(j, t)| q.served[j as usize] >= t) {
                return tickets.iter().try_for_each(|&(j, _)| q.result[j as usize].clone().unwrap_or(Ok(())));
            }
            let now = self.now();
            if now >= until {
                return Err("The sensor has not answered yet. Studio goes on applying the change.".into());
            }
            #[cfg(test)]
            if lock(&self.test_now).is_some() {
                q = self.cv.wait(q).unwrap_or_else(PoisonError::into_inner);
                continue;
            }
            q = self.cv.wait_timeout(q, until - now).unwrap_or_else(PoisonError::into_inner).0;
        }
    }

    /// The owner of generation `epoch` takes the next asked work, waiting until `until` at most: the work and the
    /// request counts it serves. An owner the supervisor gave up on takes nothing.
    fn take(&self, until: Instant, epoch: u64) -> Option<(Job, [u64; 6])> {
        let mut q = lock(&self.q);
        loop {
            if q.epoch != epoch {
                return None;
            }
            if let Some(&j) = JOBS.iter().find(|&&j| q.asked[j as usize] > q.served[j as usize]) {
                q.running = Some((j, self.now(), epoch));
                return Some((j, q.asked));
            }
            let now = self.now();
            if now >= until {
                return None;
            }
            #[cfg(test)]
            if lock(&self.test_now).is_some() {
                q = self.cv.wait(q).unwrap_or_else(PoisonError::into_inner);
                continue;
            }
            q = self.cv.wait_timeout(q, until - now).unwrap_or_else(PoisonError::into_inner).0;
        }
    }

    /// The owner of generation `epoch` finished: each listed kind is answered up to its count. The answers of an
    /// owner the supervisor gave up on count for nothing.
    fn done(&self, epoch: u64, answers: &[(Job, u64, Result<(), String>)]) {
        {
            let mut q = lock(&self.q);
            #[cfg(test)]
            lock(&self.completed_epochs).push(epoch);
            if q.epoch != epoch {
                return;
            }
            for (j, n, r) in answers {
                let i = *j as usize;
                q.served[i] = q.served[i].max(*n);
                q.result[i] = Some(r.clone());
            }
            q.running = None;
        }
        self.cv.notify_all();
    }

    /// The supervisor's check: an operation running past `wedged` makes the owner a lost cause. Its generation ends
    /// (its late answers count for nothing), every waiting command is answered [`NOT_RESPONDING`], and the work it
    /// was doing is returned. The camera restart that follows asks everything again.
    fn give_up(&self) -> Option<Job> {
        let wedged = self.timing().wedged;
        let job = {
            let mut q = lock(&self.q);
            let (job, at, _) = q.running?;
            if self.now().saturating_duration_since(at) < wedged {
                return None;
            }
            q.epoch += 1;
            q.running = None;
            for i in 0..JOBS.len() {
                q.served[i] = q.asked[i];
                q.result[i] = Some(Err(NOT_RESPONDING.into()));
            }
            job
        };
        self.cv.notify_all();
        Some(job)
    }
}

/// A command's place among the ones waiting for the owner (see [`admit`]); it leaves when dropped.
pub struct Admitted(Arc<Shared>);

impl Drop for Admitted {
    fn drop(&mut self) {
        self.0.sensor_q.leave();
    }
}

impl Admitted {
    pub fn ask(&self, job: Job) -> (Job, u64) {
        (job, self.0.sensor_q.ask(job))
    }
    /// Blocking: waits for the answers (at most `Timing::answer`).
    pub fn wait(&self, tickets: &[(Job, u64)]) -> Result<(), String> {
        self.0.sensor_q.wait(tickets)
    }
}

/// Admits a command that waits for the owner: busy at once ([`SENSOR_BUSY`]) while `max_waiting` commands wait or
/// an operation has run past `wedged`, so no sensor work queues without a bound behind a stalled device.
pub fn admit(sh: &Arc<Shared>) -> Result<Admitted, String> {
    if matches!(lock(&sh.source).kind.as_str(), "replay" | "video") {
        return Err("Sensor controls are unavailable for an opted-in replay source.".into());
    }
    sh.sensor_q.enter()?;
    Ok(Admitted(sh.clone()))
}

/// Checks that a user's change of what the sensor should hold (mute, Learn noise, Undo, Forget) can be taken: busy
/// at once, like every sensor command, while the owner is stalled or full. Call before changing the settings, then
/// [`want_mask`].
pub fn can_take(sh: &Arc<Shared>) -> Result<Admitted, String> {
    admit(sh)
}

/// The owner brings the mask to the settings in force now; the admitted command does not wait for it.
pub fn want_mask(adm: Admitted) {
    adm.ask(Job::Mask);
}

/// Asks the owner to bring the mask to the settings in force now, without waiting. Requests coalesce.
pub fn request(sh: &Shared) {
    sh.sensor_q.ask(Job::Mask);
}

/// A camera start: the owner runs the start sequence for it, without the camera thread waiting.
pub fn camera_started(sh: &Shared) {
    sh.sensor_q.ask(Job::Start);
}

/// The timed retry of a failed mask write, kept per target (settings revision, camera start): a new target starts
/// with a fresh count, a confirmed write ends it, and at most [`RETRIES`] retries follow one target's first failure.
#[derive(Debug, Default)]
pub struct Retry {
    key: Option<(u64, u64)>,
    failures: u32,
    pub at: Option<Instant>,
}

impl Retry {
    /// A write of target `key` ended at `now`.
    pub fn after(&mut self, key: (u64, u64), ok: bool, now: Instant, every: Duration) {
        if ok {
            *self = Retry::default();
            return;
        }
        if self.key != Some(key) {
            *self = Retry { key: Some(key), ..Retry::default() };
        }
        self.failures += 1;
        self.at = (self.failures <= RETRIES).then_some(now + every);
    }

    /// A schedule for another target than `key` is obsolete (a new revision or camera start asks its own write): it
    /// is dropped, so a past deadline never keeps the owner waking.
    fn follow(&mut self, key: (u64, u64)) {
        if self.key.is_some_and(|k| k != key) {
            *self = Retry::default();
        }
    }

    /// Whether a retry of target `key` is due at `now`; taking it clears the schedule until the next result.
    pub fn take_due(&mut self, key: (u64, u64), now: Instant) -> bool {
        self.follow(key);
        let due = self.at.is_some_and(|a| now >= a);
        if due {
            self.at = None;
        }
        due
    }

    /// How long the owner may wait for work, target `key` now: until its retry is due, at most 1 s.
    pub fn idle(&mut self, key: (u64, u64), now: Instant) -> Duration {
        self.follow(key);
        self.at.map_or(Duration::from_secs(1), |a| a.saturating_duration_since(now)).min(Duration::from_secs(1))
    }
}

/// The sensor owner's own state between rounds.
#[derive(Default)]
pub struct Owner {
    pub retry: Retry,
    /// Anti-flicker waited for the STC fence: it is asked again once the fence clears.
    afk_waits: bool,
    /// Rounds run (the tests read it to see that an owner with nothing to do sleeps).
    pub rounds: u64,
}

/// Makes the device for camera start `cam`.
pub type MakeDev = Arc<dyn Fn(u64) -> Box<dyn SensorDev> + Send + Sync>;

/// Why [`run_owner`] returned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OwnerEnd {
    /// Studio is stopping.
    Stopped,
    /// The supervisor gave up on four owners within five minutes, or could not start an owner thread: the sensor can
    /// no longer be served by this process.
    Exhausted,
}

/// Starts a thread for [`run_owner_with`]; a test passes one that fails.
pub type Spawner = Arc<dyn Fn(Box<dyn FnOnce() + Send>) -> std::io::Result<()> + Send + Sync>;

/// The sensor owner and its supervisor. One thread does all sensor I/O; the supervisor (the calling
/// thread) looks at it four times per `wedged`. An operation that runs past `wedged` (an ioctl or I2C transfer that
/// never returns) makes the supervisor give up on that thread: its generation ends, every waiting command and the page
/// say [`NOT_RESPONDING`] (no mask, anti-flicker state or Learn noise is claimed any more), the live thread restarts
/// the camera (closing the device and opening it again), and a new owner thread takes over; that camera start asks
/// the whole start sequence again. The stuck thread's late results are dropped by generation and camera start. After
/// three restarts within five minutes the fourth give-up ends the supervisor ([`OwnerEnd::Exhausted`]): Studio then
/// exits nonzero ([`after_owner`]) and the service manager starts it again, since a stuck thread cannot be stopped
/// and every one stays until the process ends. Each given-up owner is counted in `SensorState::owners_retired`.
pub fn run_owner(sh: Arc<Shared>, mk: MakeDev, stop: Arc<std::sync::atomic::AtomicBool>) -> OwnerEnd {
    run_owner_with(sh, mk, stop, Arc::new(|f| std::thread::Builder::new().name("sensor".into()).spawn(f).map(|_| ())))
}

pub fn run_owner_with(sh: Arc<Shared>, mk: MakeDev, stop: Arc<std::sync::atomic::AtomicBool>, spawn_thread: Spawner) -> OwnerEnd {
    let spawn = |epoch: u64| -> std::io::Result<()> {
        let (sh, mk, stop) = (sh.clone(), mk.clone(), stop.clone());
        spawn_thread(Box::new(move || {
            let mut o = Owner::default();
            let mut dev = |cam: u64| mk(cam);
            while !stop.load(Relaxed) && sh.sensor_q.epoch() == epoch {
                o.step(&sh, &mut dev, epoch);
            }
        }))
    };
    let cannot_start = |e: std::io::Error| {
        sh.event("error", "sensor_thread", &format!("Studio could not start the sensor thread ({e})."), json!({}));
        OwnerEnd::Exhausted
    };
    if let Err(e) = spawn(sh.sensor_q.epoch()) {
        return cannot_start(e);
    }
    let mut lost: std::collections::VecDeque<Instant> = std::collections::VecDeque::new();
    while !stop.load(Relaxed) {
        std::thread::sleep((sh.sensor_q.timing().wedged / 4).min(Duration::from_millis(250)));
        if let Some(job) = sh.sensor_q.give_up() {
            not_responding(&sh, job);
            let retired = {
                let mut s = lock(&sh.sensor);
                s.owners_retired += 1;
                s.owners_retired
            };
            sh.journal(&format!("sensor owner {retired} given up on while it ran {job:?}; its thread stays blocked until Studio restarts"));
            lost.push_back(sh.sensor_q.now());
            while lost.front().is_some_and(|t| sh.sensor_q.now().saturating_duration_since(*t) > Duration::from_secs(300)) {
                lost.pop_front();
            }
            if lost.len() > 3 {
                return OwnerEnd::Exhausted;
            }
            if let Err(e) = spawn(sh.sensor_q.epoch()) {
                return cannot_start(e);
            }
            #[cfg(test)]
            lock(&sh.sensor_q.supervised_epochs).push(sh.sensor_q.epoch());
        }
    }
    OwnerEnd::Stopped
}

/// What follows the end of the supervisor: past the restart limit Studio asks to exit nonzero, so systemd starts it
/// again with a clean sensor thread.
pub fn after_owner(sh: &Shared, end: OwnerEnd) {
    if end == OwnerEnd::Exhausted {
        sh.fatal("The sensor stopped answering four times in five minutes, or its thread could not start");
    }
}

/// The owner on the live camera.
pub fn owner(sh: Arc<Shared>) {
    let s2 = sh.clone();
    let end = run_owner(sh.clone(), Arc::new(move |cam| Box::new(Camera { sh: s2.clone(), cam })), Arc::new(std::sync::atomic::AtomicBool::new(false)));
    after_owner(&sh, end);
}

/// What the page and the clips say once the owner is given up on: nothing the sensor holds is claimed, Learn noise
/// stops, and the camera restarts.
pub fn not_responding(sh: &Shared, job: Job) {
    {
        let mut n = lock(&sh.noise);
        n.held = None;
        n.sensor = json!({ "state": "not_responding", "rev": n.rev, "cam": n.cam, "job": format!("{job:?}"), "message": NOT_RESPONDING, "utc": now_utc() });
        n.afk_state = json!({ "state": "not_responding", "message": NOT_RESPONDING, "utc": now_utc() });
        if n.learn.take().is_some() {
            n.want_changed();
            n.result = Some(json!({ "ok": false, "message": "Learn noise stopped: the sensor stopped responding. Nothing changed; try again." }));
        }
    }
    {
        let mut s = lock(&sh.sensor);
        s.forget();
        s.status = "not_responding".into();
        s.message = Some(NOT_RESPONDING.into());
    }
    sh.noise_changed();
    sh.sensor_note();
    sh.restart_camera.store(true, Relaxed);
}

fn target(sh: &Shared) -> (u64, u64) {
    let n = lock(&sh.noise);
    (n.rev, n.cam)
}

fn streaming(sh: &Shared, cam: u64) -> bool {
    let n = lock(&sh.noise);
    n.streaming && n.cam == cam
}

impl Owner {
    /// One round of owner generation `epoch`: the next asked work (waiting at most until a retry is due, or 1 s),
    /// then a due mask retry is asked, then anti-flicker that waited for the STC fence once it clears, then STC and
    /// anti-flicker again once a transaction whose confirmation was lost has settled.
    pub fn step(&mut self, sh: &Arc<Shared>, dev: &mut dyn FnMut(u64) -> Box<dyn SensorDev>, epoch: u64) {
        self.rounds += 1;
        let q = &sh.sensor_q;
        let now = q.now();
        let idle = self.retry.idle(target(sh), now);
        if let Some((job, n)) = q.take(now + idle, epoch) {
            let cam = lock(&sh.noise).cam;
            let mut d = dev(cam);
            let answers = self.run(sh, &mut *d, cam, job, &n);
            q.done(epoch, &answers);
        }
        if self.retry.take_due(target(sh), sh.sensor_q.now()) {
            q.ask(Job::Mask);
        }
        let cam = lock(&sh.noise).cam;
        let (fenced, resync) = {
            let mut t = lock(&sh.tx_log);
            (t.outstanding(cam), t.settled(cam))
        };
        if self.afk_waits && !fenced {
            self.afk_waits = false;
            q.ask(Job::Afk);
        }
        if resync && streaming(sh, cam) {
            q.ask(Job::Stc);
            q.ask(Job::Afk);
        }
    }

    fn run(&mut self, sh: &Arc<Shared>, d: &mut dyn SensorDev, cam: u64, job: Job, n: &[u64; 6]) -> Vec<(Job, u64, Result<(), String>)> {
        let at = |j: Job| n[j as usize];
        let every = sh.sensor_q.timing().retry_every;
        match job {
            Job::Start => {
                if !sh.live || !streaming(sh, cam) {
                    return vec![(Job::Start, at(Job::Start), Err("The camera is not streaming.".into()))];
                }
                let s = start_sequence(d, &|| {
                    let n = lock(&sh.noise);
                    (n.rev, n.sensor_wants())
                }, &|| lock(&sh.noise).afk);
                if let Err(e) = s.controls.clone().and(s.stc.clone()) {
                    lock(&sh.sensor).message = Some(e);
                }
                record_mask(sh, cam, s.mask.0, s.mask.1.as_ref(), &s.mask.2, s.mask.3);
                self.retry.after((s.mask.0, cam), s.mask.2.is_ok(), sh.sensor_q.now(), every);
                self.afk_waits = s.afk.1.as_ref().err().is_some_and(|e| e == AFK_WAITS);
                let afk = record_afk(sh, cam, &s.afk.0, s.afk.1);
                vec![
                    (Job::Start, at(Job::Start), Ok(())),
                    (Job::Controls, at(Job::Controls), s.controls),
                    (Job::Stc, at(Job::Stc), s.stc),
                    (Job::Mask, at(Job::Mask), s.mask.2),
                    (Job::Afk, at(Job::Afk), afk),
                ]
            }
            Job::Refresh => vec![(job, at(job), d.refresh())],
            Job::Controls => vec![(job, at(job), d.controls())],
            Job::Stc => vec![(job, at(job), d.stc(false))],
            Job::Mask => {
                let key = target(sh);
                let r = write_now(sh, d);
                self.retry.after(key, r.is_ok(), sh.sensor_q.now(), every);
                vec![(job, at(job), r.map(|_| ()))]
            }
            Job::Afk => vec![(job, at(job), self.afk(sh, d, cam))],
        }
    }

    /// Writes the anti-flicker settings; without a streaming camera they are written at the next start, and while an
    /// STC transaction is not confirmed they wait for it.
    fn afk(&mut self, sh: &Arc<Shared>, d: &mut dyn SensorDev, cam: u64) -> Result<(), String> {
        if !streaming(sh, cam) {
            lock(&sh.noise).afk_state = json!({ "state": "waiting", "message": "Anti-flicker reaches the sensor when the camera starts." });
            return Ok(());
        }
        let a = lock(&sh.noise).afk;
        if d.fenced() {
            self.afk_waits = true;
            return record_afk(sh, cam, &a, Err(AFK_WAITS.into()));
        }
        // the write begins: nothing earlier holds until it is read back
        lock(&sh.noise).afk_state = json!({ "state": "writing", "params": a, "utc": now_utc() });
        sh.sensor_note();
        record_afk(sh, cam, &a, d.afk(&a))
    }
}

/// Writes the mask the settings call for, when it is not already confirmed in this camera start. Returns whether it
/// wrote.
fn write_now(sh: &Arc<Shared>, d: &mut dyn SensorDev) -> Result<bool, String> {
    if !sh.live {
        return Ok(false);
    }
    let (cam, rev, want, full) = {
        let mut n = lock(&sh.noise);
        if !n.streaming {
            return Ok(false);
        }
        if n.held.as_ref().is_some_and(|h| h.rev == n.rev && h.cam == n.cam) {
            return Ok(false);
        }
        let full = !n.held.as_ref().is_some_and(|h| h.cam == n.cam);
        let want = n.sensor_wants();
        n.held = None;
        let mut v = json!({ "state": "writing", "rev": n.rev, "cam": n.cam, "pixels": want.as_ref().map_or(0, |m| m.xy.len()) });
        if let Some(prev) = n.sensor.get("message") {
            v["previous"] = prev.clone();
        }
        n.sensor = v;
        (n.cam, n.rev, want, full)
    };
    sh.noise_changed();
    // the write begins (the full write passes through every pixel on): from the next packet nothing earlier holds
    sh.sensor_note();
    let t = Instant::now();
    let r = write_mask(d, want.as_deref(), full);
    record_mask(sh, cam, rev, want.as_ref(), &r, t.elapsed());
    r.map(|_| true)
}

/// Anti-flicker over I2C (bus 10, address 0x3c): `genx_hw.py` `afk_enable` and `afk_disable`, register for register.
#[cfg(target_os = "linux")]
fn afk_i2c(a: &Afk) -> Result<u32, String> {
    use unievent_backend_genx320::v4l2::{I2c, I2C_BUS};
    let r = I2c::open(I2C_BUS).map_err(|e| format!("I2C: {e}"))?;
    let rd = |reg: u16| r.read(reg).map_err(|e| format!("I2C read {reg:#06x}: {e}"));
    let wr = |reg: u16, v: u32| r.write(reg, v).map_err(|e| format!("I2C write {reg:#06x}: {e}"));
    const PIPE: u16 = 0xC000;
    wr(PIPE, afk_pipe(false))?; // enable | bypass: the state afk_disable leaves
    if a.on {
        let v = rd(0x00B8)?;
        wr(0x00B8, v | 1)?; // sram_initn.afk_initn
        let v = rd(0x00BC)?;
        wr(0x00BC, v & !0x7FFF)?; // sram_pd0: afk_alr_pd, afk_str0_pd, afk_str1_pd = 0
        let mut done = false;
        for _ in 0..3 {
            if rd(0xC0C4)? >> 2 & 1 == 1 {
                done = true;
                break;
            }
        }
        if !done {
            return Err("The anti-flicker memory did not initialise.".into());
        }
        let (inval, period, param) = a.regs();
        wr(0xC0C0, inval)?;
        wr(0xC00C, period)?;
        let p = rd(0xC008)? & !0x7F;
        wr(0xC008, p | param)?;
        wr(PIPE, afk_pipe(true))?;
    }
    rd(PIPE)
}

#[cfg(not(target_os = "linux"))]
fn afk_i2c(_a: &Afk) -> Result<u32, String> {
    Err("Anti-flicker needs Linux.".into())
}

/// Checks named values against the driver's ranges and keeps them as the values the user set (saved, and written
/// by the owner now and at every camera start). Nothing is written here.
pub fn want_controls(sh: &Arc<Shared>, vals: &BTreeMap<String, i64>) -> Result<(), String> {
    let p = {
        let mut s = lock(&sh.sensor);
        if s.subdev.is_none() {
            return Err("No sensor controls were found on this camera.".into());
        }
        for (k, &v) in vals {
            let c = s.controls.iter().find(|c| c.name == *k).ok_or(format!("The sensor has no control named {k}."))?;
            if v < c.min || v > c.max {
                return Err(format!("{k} must be between {} and {}.", c.min, c.max));
            }
        }
        for (k, &v) in vals {
            s.wanted.insert(k.clone(), v);
        }
        s.persist()
    };
    sh.save(|ps| ps.sensor = Some(p));
    Ok(())
}

/// Writes every value the user set, then reads the controls back.
fn write_controls(sh: &Arc<Shared>, cam: u64, wanted: &BTreeMap<String, i64>) -> Result<(), String> {
    if wanted.is_empty() {
        return Ok(());
    }
    let (dev, ctrls) = {
        let s = lock(&sh.sensor);
        (s.subdev.clone().ok_or("No sensor controls were found on this camera.")?, s.controls.clone())
    };
    let mut err = None;
    for (k, &v) in wanted {
        match ctrls.iter().find(|c| c.name == *k) {
            Some(c) => {
                if let Err(e) = v4l2::set(&dev, c.id, c.kind, v) {
                    err.get_or_insert(format!("{}: {e}", c.name));
                }
            }
            None => {
                err.get_or_insert(format!("The sensor has no control named {k}."));
            }
        }
    }
    refresh(sh, cam)?;
    err.map_or(Ok(()), Err)
}

/// Reads every driver control and its current value.
pub fn refresh(sh: &Arc<Shared>, cam: u64) -> Result<(), String> {
    let dev = v4l2::find_subdev().ok_or("No GenX320 sub-device was found (the driver controls are not available).")?;
    let ctrls = v4l2::query(&dev)?;
    let mut s = lock(&sh.sensor);
    if s.cam != cam || s.status == "not_responding" {
        return Err(STALE.into());
    }
    s.subdev = Some(dev);
    s.controls = ctrls;
    Ok(())
}

#[cfg(target_os = "linux")]
mod v4l2 {
    use super::Ctrl;
    use std::os::fd::AsRawFd;

    const VIDIOC_QUERY_EXT_CTRL: u64 = 0xC0E8_5667;
    const VIDIOC_G_EXT_CTRLS: u64 = 0xC020_5647;
    const VIDIOC_S_EXT_CTRLS: u64 = 0xC020_5648;
    const NEXT_CTRL: u32 = 0x8000_0000;

    #[repr(C)]
    struct QueryExt {
        id: u32,
        typ: u32,
        name: [u8; 32],
        minimum: i64,
        maximum: i64,
        step: u64,
        default_value: i64,
        flags: u32,
        elem_size: u32,
        elems: u32,
        nr_of_dims: u32,
        dims: [u32; 4],
        reserved: [u32; 32],
    }

    #[repr(C, packed)]
    struct ExtCtrl {
        id: u32,
        size: u32,
        reserved2: u32,
        value64: i64,
    }

    #[repr(C)]
    struct ExtCtrls {
        which: u32,
        count: u32,
        error_idx: u32,
        request_fd: i32,
        reserved: u32,
        controls: *mut ExtCtrl,
    }

    const _: () = assert!(std::mem::size_of::<QueryExt>() == 232);
    const _: () = assert!(std::mem::size_of::<ExtCtrl>() == 20);
    const _: () = assert!(std::mem::size_of::<ExtCtrls>() == 32);

    pub fn find_subdev() -> Option<String> {
        (0..16).find_map(|n| {
            let name = std::fs::read_to_string(format!("/sys/class/video4linux/v4l-subdev{n}/name")).ok()?;
            name.to_lowercase().contains("genx320").then(|| format!("/dev/v4l-subdev{n}"))
        })
    }

    fn open(dev: &str) -> Result<std::fs::File, String> {
        std::fs::OpenOptions::new().read(true).write(true).open(dev).map_err(|e| format!("{dev}: {e}"))
    }

    fn norm(name: &[u8]) -> String {
        let end = name.iter().position(|&c| c == 0).unwrap_or(name.len());
        let s: String = String::from_utf8_lossy(&name[..end]).to_lowercase().chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '_' }).collect();
        s.split('_').filter(|p| !p.is_empty()).collect::<Vec<_>>().join("_")
    }

    pub fn query(dev: &str) -> Result<Vec<Ctrl>, String> {
        let f = open(dev)?;
        let mut out = Vec::new();
        let mut id = 0u32;
        loop {
            let mut q: QueryExt = unsafe { std::mem::zeroed() };
            q.id = id | NEXT_CTRL;
            if unsafe { libc::ioctl(f.as_raw_fd(), VIDIOC_QUERY_EXT_CTRL as _, &mut q as *mut QueryExt) } != 0 {
                break;
            }
            id = q.id;
            // integer, boolean and 64-bit integer controls that are enabled and writable
            let kind = match q.typ {
                1 => "int",
                2 => "bool",
                5 => "int64",
                _ => continue,
            };
            if q.flags & (0x0001 | 0x0004) != 0 {
                continue;
            }
            let mut c = Ctrl { name: norm(&q.name), id: q.id, kind, min: q.minimum, max: q.maximum, step: q.step as i64, default: q.default_value, value: None };
            c.value = get_fd(&f, c.id, kind).ok();
            out.push(c);
        }
        Ok(out)
    }

    fn get_fd(f: &std::fs::File, id: u32, kind: &str) -> Result<i64, String> {
        let mut c = ExtCtrl { id, size: 0, reserved2: 0, value64: 0 };
        let mut cs = ExtCtrls { which: 0, count: 1, error_idx: 0, request_fd: 0, reserved: 0, controls: &mut c };
        if unsafe { libc::ioctl(f.as_raw_fd(), VIDIOC_G_EXT_CTRLS as _, &mut cs as *mut ExtCtrls) } != 0 {
            return Err(std::io::Error::last_os_error().to_string());
        }
        let v = c.value64;
        Ok(if kind == "int64" { v } else { v as i32 as i64 })
    }

    pub fn set(dev: &str, id: u32, kind: &str, v: i64) -> Result<(), String> {
        let f = open(dev)?;
        let raw = if kind == "int64" { v } else { (v as i32) as u32 as i64 };
        let mut c = ExtCtrl { id, size: 0, reserved2: 0, value64: raw };
        let mut cs = ExtCtrls { which: 0, count: 1, error_idx: 0, request_fd: 0, reserved: 0, controls: &mut c };
        if unsafe { libc::ioctl(f.as_raw_fd(), VIDIOC_S_EXT_CTRLS as _, &mut cs as *mut ExtCtrls) } != 0 {
            return Err(std::io::Error::last_os_error().to_string());
        }
        Ok(())
    }

    /// The driver's per-pixel enable grid (`drivers/api.h` `struct grid`: u32 width, u32 height, then 320 rows of
    /// `{ bool dirty; u32 vectors[10]; }`), the compound control `genx_hw.py` writes.
    const CID_PXL_SET: u32 = 0x0098_4908;
    pub const GRID_BYTES: usize = 8 + 320 * 44;

    pub fn grid_blob(rows: &[[u32; 10]]) -> Vec<u8> {
        let mut b = Vec::with_capacity(GRID_BYTES);
        b.extend_from_slice(&320u32.to_le_bytes());
        b.extend_from_slice(&320u32.to_le_bytes());
        for r in rows {
            b.extend_from_slice(&[0, 0, 0, 0]); // dirty = false, then 3 bytes of padding
            for w in r {
                b.extend_from_slice(&w.to_le_bytes());
            }
        }
        b
    }

    pub fn pxl_set(dev: &str, rows: &[[u32; 10]]) -> Result<(), String> {
        if rows.len() != 320 {
            return Err("The mask grid needs 320 rows.".into());
        }
        let f = open(dev)?;
        let mut q: QueryExt = unsafe { std::mem::zeroed() };
        q.id = CID_PXL_SET;
        if unsafe { libc::ioctl(f.as_raw_fd(), VIDIOC_QUERY_EXT_CTRL as _, &mut q as *mut QueryExt) } != 0 {
            return Err(format!("The driver has no pixel mask control ({}).", std::io::Error::last_os_error()));
        }
        if q.elem_size as usize != GRID_BYTES {
            return Err(format!("The driver's pixel mask control is {} bytes, not the {GRID_BYTES} this Studio writes.", q.elem_size));
        }
        let mut blob = grid_blob(rows);
        let mut c = ExtCtrl { id: CID_PXL_SET, size: GRID_BYTES as u32, reserved2: 0, value64: blob.as_mut_ptr() as i64 };
        let mut cs = ExtCtrls { which: 0, count: 1, error_idx: 0, request_fd: 0, reserved: 0, controls: &mut c };
        // SAFETY: the control points at `blob`, GRID_BYTES long and alive until the ioctl returns
        if unsafe { libc::ioctl(f.as_raw_fd(), VIDIOC_S_EXT_CTRLS as _, &mut cs as *mut ExtCtrls) } != 0 {
            return Err(format!("The pixel mask write failed: {}", std::io::Error::last_os_error()));
        }
        Ok(())
    }

    /// The grid the driver holds (the control's current value, read with `VIDIOC_G_EXT_CTRLS`), row by row.
    pub fn pxl_get(dev: &str) -> Result<Vec<[u32; 10]>, String> {
        let f = open(dev)?;
        let mut blob = vec![0u8; GRID_BYTES];
        let mut c = ExtCtrl { id: CID_PXL_SET, size: GRID_BYTES as u32, reserved2: 0, value64: blob.as_mut_ptr() as i64 };
        let mut cs = ExtCtrls { which: 0, count: 1, error_idx: 0, request_fd: 0, reserved: 0, controls: &mut c };
        // SAFETY: the control points at `blob`, GRID_BYTES long and alive until the ioctl returns
        if unsafe { libc::ioctl(f.as_raw_fd(), VIDIOC_G_EXT_CTRLS as _, &mut cs as *mut ExtCtrls) } != 0 {
            return Err(format!("The pixel mask read-back failed: {}", std::io::Error::last_os_error()));
        }
        parse_grid(&blob)
    }

    /// The rows of a `struct grid` blob ([`grid_blob`] backwards).
    pub fn parse_grid(b: &[u8]) -> Result<Vec<[u32; 10]>, String> {
        if b.len() != GRID_BYTES || b[..8] != [64, 1, 0, 0, 64, 1, 0, 0] {
            return Err("The driver's pixel mask is not a 320 x 320 grid.".into());
        }
        Ok((0..320)
            .map(|y| {
                let o = 8 + y * 44 + 4;
                let mut r = [0u32; 10];
                for (k, w) in r.iter_mut().enumerate() {
                    *w = u32::from_le_bytes([b[o + 4 * k], b[o + 4 * k + 1], b[o + 4 * k + 2], b[o + 4 * k + 3]]);
                }
                r
            })
            .collect())
    }
}

#[cfg(not(target_os = "linux"))]
mod v4l2 {
    use super::Ctrl;
    pub fn find_subdev() -> Option<String> {
        None
    }
    pub fn query(_dev: &str) -> Result<Vec<Ctrl>, String> {
        Err("Sensor controls need Linux.".into())
    }
    pub fn set(_dev: &str, _id: u32, _kind: &str, _v: i64) -> Result<(), String> {
        Err("Sensor controls need Linux.".into())
    }
    pub fn pxl_set(_dev: &str, _rows: &[[u32; 10]]) -> Result<(), String> {
        Err("The sensor mask needs Linux.".into())
    }
    pub fn pxl_get(_dev: &str) -> Result<Vec<[u32; 10]>, String> {
        Err("The sensor mask needs Linux.".into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering::SeqCst};

    #[test]
    fn replay_refuses_sensor_work_before_it_enters_the_owner_queue() {
        let dir = crate::test_root().join(format!("studio-sensor-{}-replay-admission", std::process::id()));
        let sh = Shared::new(dir.clone(), true);
        sh.set_source(|s| s.kind = "replay".into());
        assert!(admit(&sh).err().is_some_and(|e| e.contains("replay source")));
        assert!(can_take(&sh).is_err());
        sh.set_source(|s| s.kind = "live".into());
        assert!(admit(&sh).is_ok(), "replay was refused before taking any owner queue credit");
        let _ = std::fs::remove_dir_all(dir);
    }

    /// Records every call; `fail` names a step that errs (`pxl_set` the first `fail_n` times, every time when 0).
    #[derive(Default)]
    struct Fake {
        calls: Vec<String>,
        grids: Vec<Vec<[u32; 10]>>,
        fail: &'static str,
        fail_n: u32,
        failed: u32,
        /// The driver keeps one more muted pixel than written (a write the driver does not hold).
        corrupt: bool,
        fenced: bool,
        /// The pipeline the anti-flicker write reads back, instead of the state asked.
        pipe: Option<u32>,
    }

    impl SensorDev for Fake {
        fn controls(&mut self) -> Result<(), String> {
            self.calls.push("controls".into());
            if self.fail == "controls" {
                Err("x".into())
            } else {
                Ok(())
            }
        }
        fn stc(&mut self, _at_start: bool) -> Result<(), String> {
            self.calls.push("stc".into());
            Ok(())
        }
        fn pxl_set(&mut self, rows: &[[u32; 10]]) -> Result<(), String> {
            let off: u32 = rows.iter().map(|r| r.iter().map(|w| w.count_zeros()).sum::<u32>()).sum();
            self.calls.push(format!("pxl_set({off} off)"));
            if self.fail == "pxl_set" && (self.fail_n == 0 || self.failed < self.fail_n) {
                self.failed += 1;
                return Err("x".into());
            }
            self.grids.push(rows.to_vec());
            Ok(())
        }
        fn pxl_get(&mut self) -> Result<Vec<[u32; 10]>, String> {
            let mut g = self.grids.last().cloned().unwrap_or_else(|| noise::rows(None));
            if self.corrupt {
                g[200][9] &= !1;
            }
            Ok(g)
        }
        fn afk(&mut self, a: &Afk) -> Result<u32, String> {
            self.calls.push(format!("afk({})", a.on));
            Ok(self.pipe.unwrap_or(afk_pipe(a.on)))
        }
        fn fenced(&self) -> bool {
            self.fenced
        }
    }

    /// One fake shared by every operation of an owner under test, and a gate that holds `afk` until it opens.
    #[derive(Clone, Default)]
    struct Shared2 {
        fake: Arc<Mutex<Fake>>,
        gate: Arc<(Mutex<bool>, Condvar)>,
        gated: Arc<AtomicBool>,
    }

    struct Dev(Shared2);

    impl SensorDev for Dev {
        fn controls(&mut self) -> Result<(), String> {
            lock(&self.0.fake).controls()
        }
        fn stc(&mut self, at_start: bool) -> Result<(), String> {
            lock(&self.0.fake).stc(at_start)
        }
        fn pxl_set(&mut self, rows: &[[u32; 10]]) -> Result<(), String> {
            lock(&self.0.fake).pxl_set(rows)
        }
        fn pxl_get(&mut self) -> Result<Vec<[u32; 10]>, String> {
            lock(&self.0.fake).pxl_get()
        }
        fn afk(&mut self, a: &Afk) -> Result<u32, String> {
            if self.0.gated.load(SeqCst) {
                let (m, cv) = &*self.0.gate;
                let mut open = lock(m);
                while !*open {
                    open = cv.wait(open).unwrap_or_else(PoisonError::into_inner);
                }
            }
            lock(&self.0.fake).afk(a)
        }
        fn fenced(&self) -> bool {
            lock(&self.0.fake).fenced
        }
    }

    fn mask(n: u16) -> Arc<Mask> {
        Arc::new(Mask::new((0..n).map(|i| (i, i)).collect(), "m.npy".into(), Value::Null))
    }

    const QUICK: Timing = Timing { max_waiting: 8, wedged: Duration::from_millis(150), answer: Duration::from_secs(5), retry_every: Duration::from_millis(30) };

    /// A live Studio in camera start 1 with `m` saved and muted, and an owner thread on `dev` until the guard drops.
    struct Rig {
        sh: Arc<Shared>,
        dev: Shared2,
        stop: Arc<AtomicBool>,
        t: Option<std::thread::JoinHandle<OwnerEnd>>,
        dir: std::path::PathBuf,
    }

    impl Rig {
        fn new(name: &str, m: Option<Arc<Mask>>, fake: Fake) -> Rig {
            let dir = crate::test_root().join(format!("studio-sensor-{}-{name}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            let sh = Shared::new(dir.clone(), true);
            sh.sensor_q.set_timing(QUICK);
            *lock(&sh.sensor_q.test_now) = Some(Instant::now() - Duration::from_secs(60));
            {
                let mut n = lock(&sh.noise);
                n.mask = m;
                n.camera(1, true);
            }
            lock(&sh.tx_log).camera(1);
            let dev = Shared2 { fake: Arc::new(Mutex::new(fake)), ..Shared2::default() };
            let stop = Arc::new(AtomicBool::new(false));
            let (sh2, dev2, stop2) = (sh.clone(), dev.clone(), stop.clone());
            let t = std::thread::spawn(move || run_owner(sh2, Arc::new(move |_cam| Box::new(Dev(dev2.clone())) as Box<dyn SensorDev>), stop2));
            Rig { sh, dev, stop, t: Some(t), dir }
        }

        fn until(&self, what: &str, f: impl Fn(&Shared) -> bool) {
            let end = Instant::now() + Duration::from_secs(60);
            while !f(&self.sh) {
                assert!(Instant::now() < end, "waited 60 s for: {what}");
                std::thread::yield_now();
            }
        }

        fn calls(&self) -> Vec<String> {
            lock(&self.dev.fake).calls.clone()
        }
    }

    impl Drop for Rig {
        fn drop(&mut self) {
            self.stop.store(true, SeqCst);
            self.sh.sensor_q.advance(Duration::from_secs(100));
            let (m, cv) = &*self.dev.gate;
            *lock(m) = true;
            cv.notify_all();
            self.sh.sensor_q.poke();
            if let Some(t) = self.t.take() {
                let _ = t.join();
            }
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    #[test]
    fn every_start_writes_controls_stc_mask_then_afk() {
        let m = mask(3);
        let mut d = Fake::default();
        for _ in 0..2 {
            let s = start_sequence(&mut d, &|| (7, Some(m.clone())), &|| Afk { on: true, ..Afk::default() });
            assert!(s.controls.is_ok() && s.stc.is_ok() && s.mask.2.is_ok());
            assert_eq!(s.mask.0, 7);
            assert_eq!(s.afk.1, Ok(0b001));
        }
        let one = ["controls", "stc", "pxl_set(0 off)", "pxl_set(3 off)", "afk(true)"];
        assert_eq!(d.calls, [one, one].concat(), "the whole sequence again after every start");
        assert_eq!(d.grids[1], noise::rows(Some(&m)));
    }

    #[test]
    fn a_failed_step_does_not_skip_the_mask() {
        let mut d = Fake { fail: "controls", ..Fake::default() };
        let s = start_sequence(&mut d, &|| (1, Some(mask(2))), &Afk::default);
        assert!(s.controls.is_err());
        assert_eq!(d.calls, ["controls", "stc", "pxl_set(0 off)", "pxl_set(2 off)", "afk(false)"]);
    }

    /// While an STC transaction is not confirmed, the start sequence leaves anti-flicker alone (both
    /// read-modify-write the SRAM power registers).
    #[test]
    fn an_unconfirmed_stc_holds_anti_flicker_at_the_start() {
        let mut d = Fake { fenced: true, ..Fake::default() };
        let s = start_sequence(&mut d, &|| (1, None), &|| Afk { on: true, ..Afk::default() });
        assert_eq!(s.afk.1, Err(AFK_WAITS.to_string()));
        assert!(!d.calls.iter().any(|c| c.starts_with("afk")), "{:?}", d.calls);
    }

    #[test]
    fn mask_writes_all_on_first_and_stops_on_error() {
        let mut d = Fake::default();
        write_mask(&mut d, None, true).unwrap();
        assert_eq!(d.calls, ["pxl_set(0 off)"], "no mask: one write, every pixel on");
        let mut d = Fake::default();
        write_mask(&mut d, Some(&mask(4)), false).unwrap();
        assert_eq!(d.calls, ["pxl_set(4 off)"], "a trusted cache: one write of the grid");
        let mut d = Fake { fail: "pxl_set", ..Fake::default() };
        assert!(write_mask(&mut d, Some(&mask(4)), true).is_err());
        assert_eq!(d.calls.len(), 1, "a failed all-on write is not followed by the grid");
    }

    /// A write counts only when the driver then holds exactly the grid asked.
    #[test]
    fn a_write_the_driver_does_not_hold_is_not_confirmed() {
        let mut d = Fake { corrupt: true, ..Fake::default() };
        let e = write_mask(&mut d, Some(&mask(4)), true).unwrap_err();
        assert!(e.contains("holds 5 muted pixels") && e.contains("not the 4 asked"), "{e}");
    }

    /// The stock driver (`genx320_small/drivers/genx320/genx320_roi_pixel.c`, the module the Pi loads) and the sensor:
    /// a cached grid whose load-time fill sets only the first 10 bytes of each row, `set_array` rewriting a whole row
    /// whenever one of its words differs from the cache, and sensor latches that come back all on after a power-down.
    struct Driver {
        cache: Vec<[u32; 10]>,
        hw: Vec<[u32; 10]>,
        rows_written: usize,
    }

    impl Driver {
        fn loaded() -> Driver {
            Driver { cache: vec![[u32::MAX, u32::MAX, 0xFFFF, 0, 0, 0, 0, 0, 0, 0]; noise::H], hw: vec![[u32::MAX; 10]; noise::H], rows_written: 0 }
        }
        fn power_cycle(&mut self) {
            self.hw = vec![[u32::MAX; 10]; noise::H];
        }
    }

    impl SensorDev for Driver {
        fn controls(&mut self) -> Result<(), String> {
            Ok(())
        }
        fn stc(&mut self, _at_start: bool) -> Result<(), String> {
            Ok(())
        }
        fn pxl_set(&mut self, rows: &[[u32; 10]]) -> Result<(), String> {
            for (y, r) in rows.iter().enumerate() {
                if self.cache[y] != *r {
                    self.cache[y] = *r;
                    self.hw[y] = *r;
                    self.rows_written += 1;
                }
            }
            Ok(())
        }
        fn pxl_get(&mut self) -> Result<Vec<[u32; 10]>, String> {
            Ok(self.cache.clone())
        }
        fn afk(&mut self, _a: &Afk) -> Result<u32, String> {
            Ok(0b101)
        }
    }

    #[test]
    fn the_sensor_holds_the_mask_after_load_power_down_and_changes_including_a_fully_muted_row() {
        // a mask with a fully muted row (y = 9) and scattered pixels
        let mut xy: Vec<(u16, u16)> = (0..320).map(|x| (x, 9)).collect();
        xy.extend([(3, 0), (200, 100), (319, 319)]);
        let m = Mask::new(xy, "m.npy".into(), Value::Null);
        let want = noise::rows(Some(&m));
        let mut d = Driver::loaded();
        write_mask(&mut d, Some(&m), true).unwrap();
        assert_eq!(d.hw, want, "after the driver loads");
        d.power_cycle();
        write_mask(&mut d, Some(&m), true).unwrap();
        assert_eq!(d.hw, want, "after a power-down with the old mask still cached");
        // the old order (every pixel off first) leaves the fully muted row on after a power-down
        let mut old = Driver::loaded();
        old.pxl_set(&vec![[0u32; 10]; noise::H]).unwrap();
        old.pxl_set(&want).unwrap();
        old.power_cycle();
        old.pxl_set(&vec![[0u32; 10]; noise::H]).unwrap();
        old.pxl_set(&want).unwrap();
        assert_ne!(old.hw[9], want[9], "all-off first misses a fully muted row");
        // a change in the same camera start: one write, only the rows that change
        let m2 = Mask::new(vec![(3, 0), (5, 5)], "m2.npy".into(), Value::Null);
        d.rows_written = 0;
        write_mask(&mut d, Some(&m2), false).unwrap();
        assert_eq!(d.hw, noise::rows(Some(&m2)));
        assert_eq!(d.rows_written, 4, "rows 5, 9, 100 and 319 change; row 0 keeps (3, 0)");
        // every pixel on, then back
        write_mask(&mut d, None, false).unwrap();
        assert_eq!(d.hw, vec![[u32::MAX; 10]; noise::H]);
        write_mask(&mut d, Some(&m), false).unwrap();
        assert_eq!(d.hw, want);
    }

    /// The driver cache kept a mask with 59 more pixels than the saved one (an
    /// earlier Studio's Learn noise). At the next start the sensor and the cache hold exactly the saved mask.
    #[test]
    fn a_start_replaces_a_larger_mask_left_in_the_driver_by_an_earlier_run() {
        let saved = Mask::new((0..1_332u32).map(|k| ((k * 37 % 320) as u16, (k * 11 % 320) as u16)).collect(), "s.npy".into(), Value::Null);
        let mut more = saved.xy.clone();
        more.extend((0..59u16).map(|k| (k * 5 + 1, 300)));
        let earlier = Mask::new(more, "e.npy".into(), Value::Null);
        assert!(earlier.xy.len() > saved.xy.len());
        let mut d = Driver::loaded();
        write_mask(&mut d, Some(&earlier), true).unwrap();
        d.power_cycle();
        write_mask(&mut d, Some(&saved), true).unwrap();
        assert_eq!(d.cache, noise::rows(Some(&saved)));
        assert_eq!(d.hw, noise::rows(Some(&saved)), "the 59 extra pixels are on again");
    }

    /// Answers match their own transaction, a late answer fences, a camera restart answers nothing.
    #[test]
    fn stc_answers_match_their_own_transaction_by_order_and_bytes() {
        let mut t = TxLog::default();
        t.camera(3);
        let k0 = t.accepted(3, &10u32.to_le_bytes()).unwrap();
        assert_eq!(t.outcome(3, k0), None);
        assert!(t.outstanding(3), "no record yet: the registers may still be written");
        // the first request's record comes late; a later request is answered by its own record only
        t.record(3, &10u32.to_le_bytes(), "committed");
        assert!(!t.outstanding(3));
        let k1 = t.accepted(3, b"trail").unwrap();
        assert_eq!(t.outcome(3, k1), None, "the earlier record never answers a later request");
        t.record(3, b"trail", "failed");
        assert_eq!(t.outcome(3, k0), Some(Ok(())));
        assert_eq!(t.outcome(3, k1), Some(Err("the sensor reported failed".into())));
        // another camera start's records count for nothing here, and a restart ends every wait
        let k2 = t.accepted(3, b"stc").unwrap();
        t.record(2, b"stc", "committed");
        assert_eq!(t.outcome(3, k2), None);
        assert!(t.outcome(4, k2).unwrap().is_err());
        t.camera(4);
        assert!(!t.outstanding(4) && t.accepted(3, b"x").is_none());
    }

    /// A record with other bytes answers nothing, so the fence of the request still running holds (the
    /// old length count released it); a gap the ledger lane declares makes the request unknown, the fence holds while
    /// it may still be running, then STC is written again; a request never answered stops fencing after the bound.
    #[test]
    fn a_mismatched_record_keeps_the_fence_and_a_ledger_gap_settles_before_stc_again() {
        let mut t = TxLog::default();
        t.camera(1);
        let k = t.accepted(1, b"stc").unwrap();
        t.record(1, b"trail", "committed");
        assert!(t.outstanding(1), "a record with other bytes must not release the fence");
        assert_eq!((t.outcome(1, k), t.unmatched), (None, 1));
        t.record(1, b"stc", "committed");
        assert_eq!((t.outcome(1, k), t.outstanding(1)), (Some(Ok(())), false));
        // a gap: unknown, fenced while it settles, then written again once
        let k2 = t.accepted(1, b"stc").unwrap();
        assert!(t.gap(1));
        assert!(t.outcome(1, k2).unwrap().unwrap_err().contains("not known"));
        assert!(t.outstanding(1) && !t.settled(1), "the transaction may still be running");
        t.settle_until = Some(t.now());
        assert!(!t.outstanding(1));
        assert!(t.settled(1) && !t.settled(1), "STC is written again once");
        // a request no record ever answers stops fencing after TX_SETTLE
        let k3 = t.accepted(1, b"stc").unwrap();
        t.reqs.back_mut().unwrap().at = t.now() - TX_SETTLE;
        assert!(!t.outstanding(1));
        assert!(t.outcome(1, k3).unwrap().is_err());
    }

    /// A camera start keeps its unanswered requests and the newest answers only.
    #[test]
    fn the_stc_history_of_a_long_camera_start_stays_bounded() {
        let mut t = TxLog::default();
        t.camera(1);
        let mut last = 0;
        for i in 0..1000u32 {
            last = t.accepted(1, &i.to_le_bytes()).unwrap();
            t.record(1, &i.to_le_bytes(), "committed");
        }
        assert!(t.kept() <= TX_KEEP, "{} kept", t.kept());
        assert_eq!(t.outcome(1, last), Some(Ok(())), "the newest answer is still there");
        assert!(t.outcome(1, 0).unwrap().is_err(), "a retired request is no longer tracked");
    }

    #[test]
    fn retries_follow_their_target_and_stop_after_three() {
        let (now, every) = (Instant::now(), Duration::from_secs(5));
        let mut r = Retry::default();
        r.after((1, 1), false, now, every);
        assert!(!r.take_due((1, 1), now) && r.take_due((1, 1), now + every), "a failure schedules a retry");
        for _ in 0..RETRIES {
            r.after((1, 1), false, now, every);
        }
        assert!(r.at.is_none(), "three retries after the first failure, then none");
        // a new target (a new revision or camera start) starts a fresh count
        r.after((2, 1), false, now, every);
        assert!(r.take_due((2, 1), now + every));
        assert!(!r.take_due((1, 1), now + every), "a retry is for its own target only");
        r.after((2, 1), true, now, every);
        assert!(r.at.is_none() && r.key.is_none(), "a confirmed write ends it");
    }

    /// A mask write that fails at the camera start is tried again by the owner, and a new target after the
    /// retries ran out gets its own retries.
    #[test]
    fn a_failed_start_mask_is_retried_and_a_new_target_gets_fresh_retries() {
        let rig = Rig::new("retry", Some(mask(3)), Fake { fail: "pxl_set", fail_n: 2, ..Fake::default() });
        camera_started(&rig.sh);
        for count in 1..=2 {
            rig.until("the failed mask answered", |sh| lock(&sh.sensor_q.completed_epochs).len() >= count);
            rig.sh.sensor_q.advance(QUICK.retry_every);
        }
        rig.until("the mask applied", |sh| lock(&sh.noise).mask_state() == "applied");
        let writes = rig.calls().iter().filter(|c| c.starts_with("pxl_set")).count();
        assert_eq!(writes, 4, "two failed all-on writes, then all on and the grid: {:?}", rig.calls());
        // now every write fails: three retries, then the owner stops
        {
            let mut f = lock(&rig.dev.fake);
            (f.fail_n, f.calls) = (0, Vec::new());
        }
        lock(&rig.sh.noise).want_changed();
        let before = lock(&rig.sh.sensor_q.completed_epochs).len();
        request(&rig.sh);
        for count in 1..=1 + RETRIES as usize {
            rig.until("a failed retry completed", |sh| lock(&sh.sensor_q.completed_epochs).len() >= before + count);
            rig.sh.sensor_q.advance(QUICK.retry_every);
        }
        assert_eq!(rig.calls().len(), 1 + RETRIES as usize, "{:?}", rig.calls());
        assert_eq!(lock(&rig.sh.noise).mask_state(), "failed");
        // a new target: a fresh set of retries, and it holds once the device works again
        lock(&rig.dev.fake).fail = "";
        lock(&rig.sh.noise).want_changed();
        request(&rig.sh);
        rig.until("the new target applied", |sh| lock(&sh.noise).mask_state() == "applied");
    }

    /// Commands wait for the owner within a bound: the ninth waiter is busy at once while the device is slow;
    /// once it answers, the waiting command gets its answer and new commands are admitted.
    #[test]
    fn sensor_commands_are_bounded_while_the_device_is_slow() {
        let rig = Rig::new("bound", None, Fake::default());
        rig.sh.sensor_q.set_timing(Timing { wedged: Duration::from_secs(3), ..QUICK });
        rig.dev.gated.store(true, SeqCst);
        let first = admit(&rig.sh).unwrap();
        let t = first.ask(Job::Afk);
        rig.until("the owner inside anti-flicker", |_| lock(&rig.sh.sensor_q.q).running.is_some());
        let mut held = vec![first];
        for _ in 1..QUICK.max_waiting {
            held.push(admit(&rig.sh).unwrap());
        }
        assert_eq!(admit(&rig.sh).err().as_deref(), Some(SENSOR_BUSY), "a ninth waiter is refused at once");
        let (m, cv) = &*rig.dev.gate;
        *lock(m) = true;
        cv.notify_all();
        assert_eq!(held[0].wait(&[t]), Ok(()));
        drop(held);
        assert!(admit(&rig.sh).is_ok());
        assert_eq!(rig.calls(), ["afk(false)"]);
    }

    /// An operation that never returns makes the supervisor give up on the owner: the waiting
    /// command and the page say the sensor is not responding (no mask is claimed), the camera is restarted and a new
    /// owner runs its start sequence; the stuck call's late result is dropped. The old owner had no supervisor: the
    /// command timed out and every later sensor command was busy until the call returned.
    #[test]
    fn a_wedged_sensor_operation_restarts_the_camera_and_a_new_owner_takes_over() {
        let rig = Rig::new("wedge", Some(mask(2)), Fake::default());
        camera_started(&rig.sh);
        rig.until("the start applied", |sh| lock(&sh.noise).mask_state() == "applied");
        rig.dev.gated.store(true, SeqCst);
        lock(&rig.sh.noise).afk = Afk { on: true, ..Afk::default() };
        let adm = admit(&rig.sh).unwrap();
        let t = adm.ask(Job::Afk);
        rig.until("the owner entered the gated operation", |sh| matches!(lock(&sh.sensor_q.q).running, Some((Job::Afk, _, _))));
        rig.sh.sensor_q.advance(QUICK.wedged);
        assert_eq!(adm.wait(&[t]), Err(NOT_RESPONDING.to_string()), "the waiting command is answered, not left to time out");
        drop(adm);
        // the restart is asked last, after the page state is written
        rig.until("the camera restart asked", |sh| sh.restart_camera.load(SeqCst));
        assert_eq!(lock(&rig.sh.noise).sensor["state"], "not_responding", "the page is told");
        assert!(lock(&rig.sh.noise).held.is_none(), "no mask is claimed");
        // the live thread starts the camera again; the new owner runs the start sequence (the device answers now)
        rig.dev.gated.store(false, SeqCst);
        lock(&rig.sh.noise).camera(2, true);
        lock(&rig.sh.tx_log).camera(2);
        camera_started(&rig.sh);
        rig.until("the new start applied", |sh| lock(&sh.noise).mask_state() == "applied" && lock(&sh.noise).afk_state["state"] == "on");
        let state = lock(&rig.sh.noise).afk_state.clone();
        // the stuck call returns now, with its result for camera start 1: dropped
        let (m, cv) = &*rig.dev.gate;
        *lock(m) = true;
        cv.notify_all();
        rig.until("the retired owner returned", |sh| lock(&sh.sensor_q.completed_epochs).iter().filter(|&&epoch| epoch == 0).count() >= 2);
        assert_eq!(lock(&rig.sh.noise).afk_state, state, "the late result of the stuck call is dropped");
        assert!(admit(&rig.sh).is_ok(), "commands are admitted again");
    }

    /// M1: the fourth give-up within five minutes ends the supervisor instead of leaving Studio running with a dead
    /// sensor (the service manager can only restart a process that exits). Every given-up owner is counted, and the
    /// count is in the state the page and the API read.
    #[test]
    fn the_fourth_give_up_in_five_minutes_ends_the_supervisor_and_every_retired_owner_is_counted() {
        let mut rig = Rig::new("exhaust", Some(mask(2)), Fake::default());
        camera_started(&rig.sh);
        rig.until("the start applied", |sh| lock(&sh.noise).mask_state() == "applied");
        rig.dev.gated.store(true, SeqCst);
        for k in 1..=4u64 {
            lock(&rig.sh.noise).afk = Afk { on: true, ..Afk::default() };
            let adm = admit(&rig.sh).unwrap();
            let t = adm.ask(Job::Afk);
            rig.until("the owner entered the gated operation", |sh| matches!(lock(&sh.sensor_q.q).running, Some((Job::Afk, _, _))));
            rig.sh.sensor_q.advance(QUICK.wedged);
            assert_eq!(adm.wait(&[t]), Err(NOT_RESPONDING.to_string()), "give-up {k}");
            drop(adm);
            rig.until("the retired owner is counted", |sh| lock(&sh.sensor).owners_retired == k);
            if k < 4 {
                assert!(!rig.t.as_ref().unwrap().is_finished(), "the supervisor ended after {k} give-ups");
            }
        }
        // A mutant that starts a fifth owner must end cleanly and fail the semantic verdict.
        while !rig.t.as_ref().unwrap().is_finished() && !lock(&rig.sh.sensor_q.supervised_epochs).contains(&4) {
            std::thread::yield_now();
        }
        rig.stop.store(true, SeqCst);
        assert_eq!(rig.t.take().unwrap().join().unwrap(), OwnerEnd::Exhausted,
            "FOURTH_GIVE_UP_MUST_EXHAUST_SUPERVISOR");
        assert_eq!(serde_json::to_value(&*lock(&rig.sh.sensor)).unwrap()["owners_retired"], 4, "the count is in the state");
        assert!(lock(&rig.sh.fatal).is_none());
        after_owner(&rig.sh, OwnerEnd::Exhausted);
        assert!(lock(&rig.sh.fatal).is_some(), "FOURTH_GIVE_UP_MUST_ASK_STUDIO_TO_EXIT");
    }

    #[test]
    fn a_stopped_supervisor_does_not_ask_studio_to_exit() {
        let dir = crate::test_root().join(format!("studio-sensor-{}-stopped", std::process::id()));
        let sh = Shared::new(dir.clone(), true);
        after_owner(&sh, OwnerEnd::Stopped);
        assert!(lock(&sh.fatal).is_none());
        let _ = std::fs::remove_dir_all(dir);
    }

    /// A sensor thread that cannot be started was ignored, leaving commands to time out with no owner at all.
    #[test]
    fn a_sensor_thread_that_cannot_start_is_reported_and_ends_the_supervisor() {
        let dir = crate::test_root().join(format!("studio-sensor-{}-nospawn", std::process::id()));
        let sh = Shared::new(dir.clone(), true);
        let events = sh.events.subscribe();
        let sh2 = sh.clone();
        let stop = Arc::new(AtomicBool::new(false));
        let stop2 = stop.clone();
        let fail: Spawner = Arc::new(move |_| {
            stop.store(true, SeqCst);
            Err(std::io::Error::other("out of threads"))
        });
        let t = std::thread::spawn(move || run_owner_with(sh2, Arc::new(|_cam| unreachable!("no owner runs")), stop2, fail));
        assert_eq!(t.join().unwrap(), OwnerEnd::Exhausted, "SPAWN_FAILURE_MUST_EXHAUST_SUPERVISOR");
        let mut events = events;
        let e = events.try_recv().expect("an event names the failure");
        assert!(e.contains("sensor_thread") && e.contains("out of threads"), "{e}");
        let _ = std::fs::remove_dir_all(dir);
    }

    /// A retry scheduled for a target that is no longer the one in force (a new revision or camera start)
    /// is dropped, so its past deadline does not make the sensor owner's wait zero (a busy loop).
    #[test]
    fn an_obsolete_retry_never_makes_the_owner_spin() {
        let now = Instant::now();
        let mut r = Retry::default();
        r.after((1, 1), false, now - Duration::from_secs(10), Duration::from_millis(30));
        assert_eq!(r.idle((1, 1), now), Duration::ZERO, "due for its own target");
        assert_eq!(r.idle((2, 1), now), Duration::from_secs(1), "a target that moved on waits normally");
        assert!(r.at.is_none() && !r.take_due((1, 1), now));
    }

    /// A write in progress is a state of its own in the history (nothing earlier holds once it begins), and
    /// anti-flicker's recorded parameters are the ones read back, never the ones asked since.
    #[test]
    fn the_history_notes_each_write_as_it_begins_and_keeps_the_written_parameters() {
        let rig = Rig::new("history", Some(mask(2)), Fake::default());
        camera_started(&rig.sh);
        rig.until("the start applied", |sh| lock(&sh.noise).mask_state() == "applied");
        let a = Afk { on: true, ..Afk::default() };
        lock(&rig.sh.noise).afk = a;
        let adm = admit(&rig.sh).unwrap();
        let t = adm.ask(Job::Afk);
        assert_eq!(adm.wait(&[t]), Ok(()));
        // the page now asks for B; until B reads back the clip metadata names A
        let b = Afk { on: true, low_hz: 100, ..Afk::default() };
        lock(&rig.sh.noise).afk = b;
        let meta = lock(&rig.sh.noise).clip_meta();
        assert_eq!(meta["afk"], json!(a), "{meta}");
        assert_eq!(meta["afk_state"], "on");
        let states: Vec<(String, String)> = lock(&rig.sh.sensor_log).iter().map(|n| (n.state["mask_state"].as_str().unwrap_or("").to_string(), n.state["afk_state"].as_str().unwrap_or("").to_string())).collect();
        let w = states.iter().position(|s| s.1 == "writing" && s.0 == "applied").expect("a note while anti-flicker is written");
        assert!(states[w + 1..].iter().any(|s| s.1 == "on"), "{states:?}");
        // a mask write: its note says writing before the applied one
        lock(&rig.sh.noise).want_changed();
        request(&rig.sh);
        rig.until("the mask applied again", |sh| lock(&sh.sensor_log).iter().skip(states.len()).last().is_some_and(|n| n.state["mask_state"] == "applied"));
        let tail: Vec<String> = lock(&rig.sh.sensor_log).iter().skip(states.len()).map(|n| n.state["mask_state"].as_str().unwrap_or("").to_string()).collect();
        assert_eq!(tail, ["writing", "applied"]);
    }

    /// The notes a held packet needs stay past the soft bound; past the hard bound the clip reports unknown.
    #[test]
    fn the_history_a_clip_needs_is_kept() {
        let note = |cam, seq| crate::state::SensorNote { cam, seq, utc: String::new(), state: json!({ "n": seq }), mask: None };
        let mut l: std::collections::VecDeque<_> = (0..crate::state::NOTES_SOFT as u64 + 100).map(|s| note(1, s * 10)).collect();
        crate::state::prune_notes(&mut l, &[(1, 55)]);
        assert_eq!(l.front().unwrap().seq, 50, "the state at packet 55 is the note from 50 on");
        crate::state::prune_notes(&mut l, &[]);
        assert_eq!(l.len(), crate::state::NOTES_SOFT);
        let dir = crate::test_root().join(format!("studio-sensor-{}-span", std::process::id()));
        let sh = Shared::new(dir.clone(), true);
        lock(&sh.sensor_log).extend([note(1, 500), note(1, 600)]);
        assert_eq!(sh.sensor_span(1, 400, 700).0["history"], "unavailable", "no note before the clip: not known");
        assert_eq!(sh.sensor_span(1, 550, 700).0["n"], 500);
        let _ = std::fs::remove_dir_all(dir);
    }

    /// Each anti-flicker state needs its own pipeline value; anything else failed.
    #[test]
    fn anti_flicker_needs_the_exact_pipeline_of_the_state_asked() {
        let dir = crate::test_root().join(format!("studio-sensor-{}-afk", std::process::id()));
        let sh = Shared::new(dir.clone(), true);
        lock(&sh.noise).camera(1, true);
        let (off, on) = (Afk::default(), Afk { on: true, ..Afk::default() });
        assert!(record_afk(&sh, 1, &off, Ok(0b101)).is_ok());
        assert_eq!(lock(&sh.noise).afk_state["params"], json!(off));
        for pipe in [0, 0b001, 0b111] {
            assert!(record_afk(&sh, 1, &off, Ok(pipe)).is_err(), "off with pipeline {pipe:#05b}");
            assert_eq!(lock(&sh.noise).afk_state["state"], "failed");
        }
        assert!(record_afk(&sh, 1, &on, Ok(0b001)).is_ok());
        assert!(record_afk(&sh, 1, &on, Ok(0b101)).is_err());
        // A result that outlived its camera start is dropped, whatever it says
        lock(&sh.noise).camera(2, true);
        let before = lock(&sh.noise).afk_state.clone();
        assert_eq!(record_afk(&sh, 1, &on, Ok(0b001)), Err(STALE.to_string()));
        assert_eq!(lock(&sh.noise).afk_state, before, "the new start's state stays");
        let _ = std::fs::remove_dir_all(dir);
    }

    /// The picture's noise choice never changes what the sensor holds; "Mute stuck pixels" and Learn noise do.
    #[test]
    fn only_mute_and_learn_decide_what_the_sensor_holds() {
        let (mut n, _) = noise::Noise::load(std::path::Path::new("/nonexistent"), Some(&json!({ "mode": "clean" })), false);
        n.mask = Some(mask(5));
        let rev = n.rev;
        for m in [noise::Mode::Clean, noise::Mode::Max, noise::Mode::All, noise::Mode::Clean] {
            n.mode = m;
            assert_eq!(n.sensor_wants().map(|m| m.xy.len()), Some(5), "{m:?}");
        }
        assert_eq!(n.rev, rev);
        n.mode = noise::Mode::All;
        assert!(n.view_mask().is_none(), "Show everything draws every event");
        n.mode = noise::Mode::Clean;
        n.mute = false;
        assert!(n.sensor_wants().is_none(), "Mute stuck pixels off: every pixel sends");
        assert_eq!(n.view_mask().map(|m| m.xy.len()), Some(5), "Clean still hides them in the picture");
        n.mute = true;
        n.new_learn();
        assert!(n.sensor_wants().is_none(), "Learn noise counts with the mask off");
        assert_eq!(n.view_mask().map(|m| m.xy.len()), Some(5), "the view keeps hiding the muted pixels meanwhile");
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn grid_blob_is_the_driver_struct() {
        let m = mask(1);
        let b = v4l2::grid_blob(&noise::rows(Some(&m)));
        assert_eq!(b.len(), v4l2::GRID_BYTES);
        assert_eq!(b.len(), 14_088, "struct grid of drivers/api.h");
        assert_eq!(&b[..8], &[64, 1, 0, 0, 64, 1, 0, 0]);
        assert_eq!(&b[8..12], &[0, 0, 0, 0], "row 0: dirty false and padding");
        assert_eq!(u32::from_le_bytes(b[12..16].try_into().unwrap()), !1, "pixel (0, 0) off");
        assert_eq!(u32::from_le_bytes(b[56..60].try_into().unwrap()), u32::MAX, "row 1 starts 44 bytes later, all on");
        assert_eq!(v4l2::parse_grid(&b).unwrap(), noise::rows(Some(&m)), "the read-back parses the same struct");
    }
}
