use crate::device::{Device, Link};
use crate::protocol::{self, BIASES};
use std::collections::VecDeque;
use std::io;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

pub const ADJUSTABLE: [(&str, i16, i16); 6] = [("fo", -35, 55), ("hpf", 0, 120), ("diff_on", -85, 140), ("diff", -25, 23), ("diff_off", -35, 190), ("refr", -20, 235)];

pub const STC_TABLE: [(u32, u32, u32); 100] = [
    (12, 15, 90), (10, 3, 90), (11, 5, 95), (9, 1, 102), (13, 15, 90), (11, 3, 114), (11, 3, 90), (12, 5, 109), (13, 9, 122), (13, 9, 90),
    (10, 1, 102), (14, 15, 109), (13, 7, 117), (14, 13, 127), (12, 3, 138), (12, 3, 90), (12, 3, 90), (14, 11, 99), (13, 5, 109), (13, 5, 109),
    (14, 9, 122), (14, 9, 122), (11, 1, 209), (11, 1, 138), (11, 1, 138), (15, 15, 147), (15, 15, 147), (14, 7, 158), (14, 7, 158), (15, 13, 170),
    (15, 13, 170), (13, 3, 185), (13, 3, 185), (13, 3, 185), (13, 3, 90), (13, 3, 90), (15, 11, 202), (15, 11, 99), (15, 11, 99), (15, 11, 99),
    (14, 5, 109), (14, 5, 109), (14, 5, 109), (14, 5, 109), (15, 9, 248), (15, 9, 122), (15, 9, 122), (15, 9, 122), (15, 9, 122), (12, 1, 280),
    (12, 1, 280), (12, 1, 138), (12, 1, 138), (12, 1, 138), (12, 1, 138), (16, 15, 147), (16, 15, 147), (16, 15, 147), (15, 7, 158), (15, 7, 158),
    (15, 7, 158), (15, 7, 158), (15, 7, 158), (16, 13, 171), (16, 13, 171), (16, 13, 171), (16, 13, 171), (16, 13, 171), (14, 3, 185), (14, 3, 185),
    (14, 3, 185), (14, 3, 185), (14, 3, 185), (16, 11, 409), (16, 11, 202), (16, 11, 202), (16, 11, 202), (16, 11, 202), (16, 11, 202), (16, 11, 202),
    (15, 5, 451), (15, 5, 223), (15, 5, 223), (15, 5, 223), (15, 5, 223), (15, 5, 223), (15, 5, 223), (15, 5, 223), (16, 9, 501), (16, 9, 501),
    (16, 9, 501), (16, 9, 248), (16, 9, 248), (16, 9, 248), (16, 9, 248), (16, 9, 248), (16, 9, 248), (16, 9, 248), (13, 1, 564), (13, 1, 564),
];

pub const WATERMARK_TRANSFERS: u64 = crate::IN_FLIGHT_TRANSFERS as u64 + 2;

#[derive(Debug, Default)]
struct Frontier {
    open: VecDeque<(u64, bool)>,
    at: u64,
    seq: u64,
}

impl Frontier {
    fn settle(&mut self) {
        while let Some(&(end, true)) = self.open.front() {
            self.at = end;
            self.open.pop_front();
        }
    }
}

#[derive(Debug, Default)]
pub struct CaptureMark {
    transfers: AtomicU64,
    received: AtomicU64,
    done: Mutex<Frontier>,
}

impl CaptureMark {
    pub fn transfers(&self) -> u64 {
        self.transfers.load(Ordering::SeqCst)
    }

    pub fn received(&self) -> u64 {
        self.received.load(Ordering::SeqCst)
    }

    pub fn passed(&self, bytes: u64) -> Option<u64> {
        let f = self.done.lock().unwrap_or_else(PoisonError::into_inner);
        (f.at >= bytes).then_some(f.seq)
    }

    pub(crate) fn arrived(&self, bytes: u64) {
        let mut f = self.done.lock().unwrap_or_else(PoisonError::into_inner);
        let end = self.received.fetch_add(bytes, Ordering::SeqCst) + bytes;
        f.open.push_back((end, false));
        self.transfers.fetch_add(1, Ordering::SeqCst);
    }

    pub(crate) fn dropped(&self) {
        let mut f = self.done.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(last) = f.open.back_mut() {
            last.1 = true;
        }
        f.settle();
    }

    pub(crate) fn published(&self, seq: u64) {
        let mut f = self.done.lock().unwrap_or_else(PoisonError::into_inner);
        f.settle();
        if let Some((end, _)) = f.open.pop_front() {
            (f.at, f.seq) = (end, seq);
        }
        f.settle();
    }
}

pub const BATCH: u32 = 0xB028;
pub const BATCH_MS: [u32; 3] = [1, 2, 4];
pub const FACTORY_BATCH_MS: u32 = 4;
/// The "Low latency" batching a user can pick (`preset: low_latency` or `batch_ms: 1`); the camera starts at factory.
pub const LOW_LATENCY_BATCH_MS: u32 = 1;
pub const ERC_MAX_KEV_S: u32 = 100_000;
/// The rate controller counts events per reference period (register 0x6008, reset value 128 us); every enable writes
/// and reads back 200 us, as OpenEB 9003b54 gen41_erc.cpp does, so a rate holds in steps of 1000 / 200 = 5 kev/s.
pub const ERC_PERIOD: u32 = 0x6008;
pub const ERC_PERIOD_US: u32 = 200;
pub const ERC_TARGET: u32 = 0x600C;
pub const ERC_STEP_KEV_S: u32 = 1000 / ERC_PERIOD_US;
const ERC_FACTORY_COUNT: u32 = 0xFA0;
const ROI_CTRL: u32 = 0x0004;
/// Bit 28 of a bias word reads back 0 on the camera (measured 2026-10-27: 0x11A1_0046 written, 0x01A1_0046 read).
const BIAS_READ: u32 = !(1 << 28);
/// Bits 24-31 of the last row word read back as 0 (measured: 0xFFFF_0000 written, 0x00FF_0000 read).
const ROI_LAST_ROW_READ: u32 = 0x00FF_FFFF;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stc {
    Off,
    Cut(u32),
    Keep(u32),
    Trail(u32),
}

impl Stc {
    pub const MODES: [&'static str; 4] = ["off", "stc_cut_trail", "stc_keep_trail", "trail"];

    pub fn parse(mode: &str, ms: u32) -> Option<Stc> {
        match mode {
            "off" => Some(Stc::Off),
            "stc_cut_trail" => Some(Stc::Cut(ms)),
            "stc_keep_trail" => Some(Stc::Keep(ms)),
            "trail" => Some(Stc::Trail(ms)),
            _ => None,
        }
    }

    pub fn mode(&self) -> &'static str {
        match self {
            Stc::Off => "off",
            Stc::Cut(_) => "stc_cut_trail",
            Stc::Keep(_) => "stc_keep_trail",
            Stc::Trail(_) => "trail",
        }
    }

    pub fn ms(&self) -> Option<u32> {
        match *self {
            Stc::Off => None,
            Stc::Cut(m) | Stc::Keep(m) | Stc::Trail(m) => Some(m),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Afk {
    pub low_hz: u32,
    pub high_hz: u32,
    pub duty_pct: u32,
    pub start: u32,
    pub stop: u32,
    pub band_stop: bool,
}

impl Default for Afk {
    fn default() -> Self {
        Afk { low_hz: 50, high_hz: 520, duty_pct: 50, start: 6, stop: 4, band_stop: true }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Roi {
    pub x: u16,
    pub y: u16,
    pub width: u16,
    pub height: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Setting {
    Bias(&'static str, i16),
    Stc(Stc),
    Afk(Option<Afk>),
    Erc(Option<u32>),
    Roi(Option<Roi>),
    Batch(u32),
}

fn invalid(m: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, m)
}

impl Setting {
    pub fn bias(name: &str, offset: i16) -> io::Result<Setting> {
        let &(n, lo, hi) = ADJUSTABLE.iter().find(|b| b.0 == name).ok_or_else(|| invalid(format!("{name} is not an adjustable IMX636 bias (fo, hpf, diff_on, diff, diff_off, refr)")))?;
        if !(lo..=hi).contains(&offset) {
            return Err(invalid(format!("bias {n} offset {offset} is outside {lo}..={hi}")));
        }
        Ok(Setting::Bias(n, offset))
    }

    pub fn check(&self) -> io::Result<()> {
        match *self {
            Setting::Bias(n, o) => Setting::bias(n, o).map(|_| ()),
            Setting::Stc(s) => match s.ms() {
                Some(ms) if !(1..=100).contains(&ms) => Err(invalid(format!("stc_ms {ms} is outside 1..=100"))),
                _ => Ok(()),
            },
            Setting::Afk(Some(a)) => {
                if !(50..=520).contains(&a.low_hz) || !(50..=520).contains(&a.high_hz) || a.low_hz > a.high_hz {
                    return Err(invalid(format!("anti-flicker band {}..{} Hz must lie in 50..=520 Hz with low <= high", a.low_hz, a.high_hz)));
                }
                if !(1..=100).contains(&a.duty_pct) || a.start > 7 || a.stop > 7 {
                    return Err(invalid("anti-flicker duty 1..=100 %, start and stop 0..=7".into()));
                }
                Ok(())
            }
            Setting::Erc(Some(k)) if k > ERC_MAX_KEV_S => Err(invalid(format!("erc_kev_s {k} is above {ERC_MAX_KEV_S}"))),
            Setting::Erc(Some(k)) if k % ERC_STEP_KEV_S != 0 => Err(invalid(format!(
                "erc_kev_s {k} cannot be held: the rate controller counts events per {ERC_PERIOD_US} us, so rates go in steps of {ERC_STEP_KEV_S} kev/s ({} or {})",
                k / ERC_STEP_KEV_S * ERC_STEP_KEV_S,
                (k / ERC_STEP_KEV_S + 1) * ERC_STEP_KEV_S
            ))),
            Setting::Roi(Some(r)) => {
                if r.width == 0 || r.height == 0 || u32::from(r.x) + u32::from(r.width) > u32::from(protocol::WIDTH) || u32::from(r.y) + u32::from(r.height) > u32::from(protocol::HEIGHT) {
                    return Err(invalid(format!("ROI {}x{} at ({}, {}) does not fit 1280x720", r.width, r.height, r.x, r.y)));
                }
                Ok(())
            }
            Setting::Batch(ms) if !BATCH_MS.contains(&ms) => Err(invalid(format!("batch_ms {ms} must be 1, 2 or 4"))),
            _ => Ok(()),
        }
    }

    pub fn drops_events(&self) -> bool {
        matches!(self, Setting::Stc(Stc::Cut(_) | Stc::Keep(_) | Stc::Trail(_)) | Setting::Afk(Some(_)) | Setting::Erc(Some(_)) | Setting::Roi(Some(_)))
    }

    pub fn can_drop(&self) -> bool {
        matches!(self, Setting::Stc(_) | Setting::Afk(_) | Setting::Erc(_) | Setting::Roi(_))
    }

    pub fn key(&self) -> String {
        match self {
            Setting::Bias(n, _) => format!("bias_{n}"),
            Setting::Stc(_) => "stc".into(),
            Setting::Afk(_) => "afk".into(),
            Setting::Erc(_) => "erc".into(),
            Setting::Roi(_) => "roi".into(),
            Setting::Batch(_) => "batch_ms".into(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Settings {
    pub offsets: [i16; 6],
    pub stc: Stc,
    pub afk: Option<Afk>,
    pub erc: Option<u32>,
    pub roi: Option<Roi>,
    pub batch_ms: u32,
    /// One bit per slot of [`Settings::all`]: a write or read-back failed there, so what the camera holds is not known.
    /// The slot keeps its last confirmed value, which the next start writes again.
    pub unknown: u16,
}

impl Settings {
    pub fn factory() -> Settings {
        Settings { offsets: [0; 6], stc: Stc::Off, afk: None, erc: None, roi: None, batch_ms: FACTORY_BATCH_MS, unknown: 0 }
    }

    fn slot(s: &Setting) -> usize {
        match *s {
            Setting::Bias(n, _) => ADJUSTABLE.iter().position(|b| b.0 == n).unwrap_or(0),
            Setting::Stc(_) => 6,
            Setting::Afk(_) => 7,
            Setting::Erc(_) => 8,
            Setting::Roi(_) => 9,
            Setting::Batch(_) => 10,
        }
    }

    pub fn mark_unknown(&mut self, s: &Setting) {
        self.unknown |= 1 << Settings::slot(s);
    }

    pub fn is_unknown(&self, s: &Setting) -> bool {
        self.unknown & 1 << Settings::slot(s) != 0
    }

    pub fn unknown_keys(&self) -> Vec<String> {
        self.all().iter().filter(|s| self.is_unknown(s)).map(Setting::key).collect()
    }

    pub fn with(&mut self, s: &Setting) {
        self.unknown &= !(1 << Settings::slot(s));
        match *s {
            Setting::Bias(n, o) => {
                if let Some(i) = ADJUSTABLE.iter().position(|b| b.0 == n) {
                    self.offsets[i] = o;
                }
            }
            Setting::Stc(v) => self.stc = v,
            Setting::Afk(v) => self.afk = v,
            Setting::Erc(v) => self.erc = v,
            Setting::Roi(v) => self.roi = v,
            Setting::Batch(v) => self.batch_ms = v,
        }
    }

    pub fn all(&self) -> Vec<Setting> {
        let mut v: Vec<Setting> = ADJUSTABLE.iter().zip(self.offsets).map(|(b, o)| Setting::Bias(b.0, o)).collect();
        v.extend([Setting::Stc(self.stc), Setting::Afk(self.afk), Setting::Erc(self.erc), Setting::Roi(self.roi), Setting::Batch(self.batch_ms)]);
        v
    }

    /// The settings that differ from `base`, and every one whose state is not known.
    pub fn changed_from(&self, base: &Settings) -> Vec<Setting> {
        let b = base.all();
        self.all().into_iter().zip(b).filter(|(s, b)| s != b || self.is_unknown(s)).map(|(s, _)| s).collect()
    }

    /// The settings that drop events on the sensor now, and the ones that might because their state is not known.
    pub fn dropping(&self) -> Vec<String> {
        self.all().iter().filter(|s| s.drops_events() || (self.is_unknown(s) && s.can_drop())).map(Setting::key).collect()
    }
}

impl Default for Settings {
    fn default() -> Self {
        Settings::factory()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Readback {
    pub address: u32,
    pub wrote: u32,
    pub read: u32,
    pub mask: u32,
}

struct Writer<'d, L: Link> {
    d: &'d mut Device<L>,
    log: Vec<Readback>,
}

impl<L: Link> Writer<'_, L> {
    fn raw(&mut self, a: u32, v: u32) -> io::Result<()> {
        self.d.run(&[protocol::Step::Write(a, v)])
    }

    fn put(&mut self, a: u32, v: u32, mask: u32) -> io::Result<()> {
        let v = if mask == u32::MAX { v } else { (self.d.read(a)? & !mask) | (v & mask) };
        self.put_checked(a, v, mask)
    }

    fn put_checked(&mut self, a: u32, v: u32, mask: u32) -> io::Result<()> {
        self.raw(a, v)?;
        let read = self.d.read(a)?;
        self.log.push(Readback { address: a, wrote: v, read, mask });
        if read & mask != v & mask {
            return Err(io::Error::new(io::ErrorKind::InvalidData, format!("register {a:#06x} reads back {read:#010x} after writing {v:#010x} (bits {mask:#010x})")));
        }
        Ok(())
    }

    fn set_bits(&mut self, a: u32, bits: u32) -> io::Result<()> {
        let old = self.d.read(a)?;
        self.raw(a, old | bits)
    }

    fn init_done(&mut self, a: u32, what: &str) -> io::Result<()> {
        for _ in 0..3 {
            if self.d.read(a)? & 4 != 0 {
                return Ok(());
            }
        }
        Err(io::Error::new(io::ErrorKind::TimedOut, format!("{what}: the init flag (register {a:#06x} bit 2) did not come")))
    }
}

/// A setting that failed: why, and the read-backs taken before it stopped (the camera may hold part of it).
#[derive(Debug)]
pub struct Failure {
    pub error: io::Error,
    pub read_back: Vec<Readback>,
}

impl std::fmt::Display for Failure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.error.fmt(f)
    }
}

impl From<Failure> for io::Error {
    fn from(f: Failure) -> io::Error {
        f.error
    }
}

impl From<io::Error> for Failure {
    fn from(error: io::Error) -> Failure {
        Failure { error, read_back: Vec::new() }
    }
}

pub fn apply<L: Link>(d: &mut Device<L>, s: &Setting) -> Result<Vec<Readback>, Failure> {
    s.check()?;
    let mut w = Writer { d, log: Vec::new() };
    match write(&mut w, s) {
        Ok(()) => Ok(w.log),
        Err(error) => Err(Failure { error, read_back: w.log }),
    }
}

/// The rate a held controller keeps, from its read-back period and target count.
pub fn erc_effective_kev_s(r: &[Readback]) -> Option<u32> {
    let period = r.iter().rev().find(|r| r.address == ERC_PERIOD)?.read & 0x3FF;
    let count = r.iter().rev().find(|r| r.address == ERC_TARGET)?.read & 0x3F_FFFF;
    (period > 0).then(|| (u64::from(count) * 1000 / u64::from(period)) as u32)
}

fn write<L: Link>(w: &mut Writer<'_, L>, s: &Setting) -> io::Result<()> {
    match *s {
        Setting::Bias(n, o) => {
            let i = BIASES.iter().position(|b| b.0 == n).expect("adjustable biases are in BIASES");
            let v = protocol::biased(w.d.firmware[i], o);
            w.put_checked(BIASES[i].1, protocol::bias_word(v), BIAS_READ)?;
            w.d.biases[i] = v;
        }
        Setting::Stc(stc) => {
            w.put(0xD000, 0b101, u32::MAX)?;
            if let Some(ms) = stc.ms() {
                let (presc, mult, timeout) = STC_TABLE[ms as usize - 1];
                w.set_bits(0xD0C4, 4)?;
                w.set_bits(0xD0C4, 1)?;
                let th = ms * 1000;
                match stc {
                    Stc::Trail(_) => {
                        w.put(0xD004, 0, 1)?;
                        w.put(0xD008, 1 | th << 1, 1 | 0x7FFFF << 1)?;
                    }
                    _ => {
                        let keep = u32::from(matches!(stc, Stc::Keep(_)));
                        w.put(0xD004, 1 | th << 1 | keep << 24, 1 | 0x7FFFF << 1 | 1 << 24)?;
                        w.put(0xD008, 0, 1)?;
                    }
                }
                w.put(0xD00C, presc | mult << 5 | 1 << 16, 0x1F | 0xF << 5 | 1 << 16)?;
                w.put(0xD0C0, timeout << 12, 0xFFF << 12)?;
                w.init_done(0xD0C4, "STC")?;
                w.put(0xD000, 0b001, u32::MAX)?;
            }
        }
        Setting::Afk(afk) => {
            w.put(0xC000, 0b101, u32::MAX)?;
            if let Some(a) = afk {
                w.init_done(0xC0C4, "anti-flicker")?;
                w.put(0xC0C0, 1630, 0xFFF)?;
                let minp = ((1_000_000 / a.high_hz) >> 7) & 0xFF;
                let maxp = ((1_000_000 / a.low_hz) >> 7) & 0xFF;
                let inv = ((16 * (100 - a.duty_pct) + 50) / 100).min(15);
                w.put(0xC008, minp | maxp << 8 | inv << 16, 0xF_FFFF)?;
                w.put(0xC004, a.stop | a.start << 3 | u32::from(!a.band_stop) << 6, 0x7F)?;
                w.put(0xC000, 0b001, u32::MAX)?;
            }
        }
        Setting::Erc(erc) => match erc {
            Some(kev_s) => {
                w.put(ERC_PERIOD, ERC_PERIOD_US, 0x3FF)?;
                w.put(ERC_TARGET, kev_s * ERC_PERIOD_US / 1000, 0x3F_FFFF)?;
                w.put(0x6028, 0b011, 0b111)?;
                w.put(0x6050, 1, 1)?;
            }
            None => {
                w.put(0x6050, 0, 1)?;
                w.put(0x6028, 0b010, 0b111)?;
                w.put(ERC_TARGET, ERC_FACTORY_COUNT, 0x3F_FFFF)?;
            }
        },
        Setting::Roi(roi) => {
            let (cols, rows) = roi_words(roi);
            for (i, v) in cols.iter().enumerate() {
                w.put(0x2000 + 4 * i as u32, *v, u32::MAX)?;
            }
            for (i, v) in rows.iter().enumerate() {
                w.put_checked(0x4000 + 4 * i as u32, *v, if i == rows.len() - 1 { ROI_LAST_ROW_READ } else { u32::MAX })?;
            }
            let ctrl = w.d.read(ROI_CTRL)?;
            w.raw(ROI_CTRL, ctrl | 1 << 1 | 1 << 6 | 1 << 5)?;
            let read = w.d.read(ROI_CTRL)?;
            let mask = 1 << 1 | 1 << 6;
            w.log.push(Readback { address: ROI_CTRL, wrote: ctrl | mask | 1 << 5, read, mask });
            if read & mask != mask {
                return Err(io::Error::new(io::ErrorKind::InvalidData, format!("register {ROI_CTRL:#06x} reads back {read:#010x}: the ROI is not enabled")));
            }
        }
        Setting::Batch(ms) => w.put(BATCH, (ms * 1000 / 16) << 4, 0xFFF0)?,
    }
    Ok(())
}

pub fn roi_words(roi: Option<Roi>) -> ([u32; 40], [u32; 23]) {
    let Some(r) = roi else {
        let mut rows = [0u32; 23];
        rows[22] = 0x00FF_0000;
        return ([0; 40], rows);
    };
    let mut cols = [u32::MAX; 40];
    for x in r.x..r.x + r.width {
        cols[x as usize / 32] &= !(1 << (x % 32));
    }
    let mut rows = [u32::MAX; 23];
    for y in r.y..r.y + r.height {
        rows[y as usize / 32] &= !(1 << (y % 32));
    }
    rows[22] |= 0xFFFF_0000;
    (cols, rows)
}

#[derive(Clone)]
pub struct Controls {
    run: Arc<dyn Fn(&Setting, &Mutex<Settings>, &AtomicBool) -> Result<Vec<Readback>, Failure> + Send + Sync>,
    settings: Arc<Mutex<Settings>>,
    live: Arc<AtomicBool>,
    mark: Arc<CaptureMark>,
}

impl Controls {
    /// Each command holds the device from the liveness check through the write, the read-back and the settings update,
    /// so commands and camera starts never interleave and the settings follow the order the camera was written in.
    pub fn new<L: Link + 'static>(device: Arc<Mutex<Device<L>>>, settings: Arc<Mutex<Settings>>, live: Arc<AtomicBool>, mark: Arc<CaptureMark>) -> Controls {
        let run = move |s: &Setting, settings: &Mutex<Settings>, live: &AtomicBool| {
            let mut d = device.lock().unwrap_or_else(PoisonError::into_inner);
            if !live.load(Ordering::SeqCst) {
                return Err(io::Error::new(io::ErrorKind::NotConnected, "the IMX636 is not streaming").into());
            }
            let r = apply(&mut d, s);
            let mut held = settings.lock().unwrap_or_else(PoisonError::into_inner);
            match &r {
                Ok(_) => held.with(s),
                Err(_) => held.mark_unknown(s),
            }
            r
        };
        Controls { run: Arc::new(run), settings, live, mark }
    }

    /// Writes and reads back `s`. A refused value writes nothing; a write or read-back that fails leaves `s` unknown.
    pub fn apply(&self, s: &Setting) -> Result<Vec<Readback>, Failure> {
        s.check()?;
        (self.run)(s, &self.settings, &self.live)
    }

    pub fn live(&self) -> bool {
        self.live.load(Ordering::SeqCst)
    }

    pub fn mark(&self) -> &CaptureMark {
        &self.mark
    }

    pub fn settings(&self) -> Settings {
        *self.settings.lock().unwrap_or_else(PoisonError::into_inner)
    }
}
