pub mod capture;
pub mod esim;
pub mod frames;
pub mod model;

pub use model::{lin_log, Params, Simulator, Stats};

use std::collections::VecDeque;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use unievent_backend::{Backend, Control, NoControl, Poll, Tap};
use unievent_contract::{
    Acquisition, BackendContract, Boundary, ClockContract, ClockReason, Coverage, Extensions, Identity, Integrity, Observation,
    Packet, Preservation, Progress, Record, Resources, StreamTail as Tail,
};
use unievent_core::{BootId, ClockEpochId, ConfigEpochId, ConfigRef, EventCD, Geometry, StreamId};
use unievent_evt::encode::encode_evt21;
use unievent_evt::WordOrder;
use unievent_stream::EventBatch;

pub const TICK_HZ: u32 = 1_000_000;
pub const PREFIX: &str = "video:";
const HEADER: usize = 80;
const OFFSET_EXT: usize = 16;
const CRC: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Preset {
    pub name: &'static str,
    pub width: u16,
    pub height: u16,
    pub pos_thres: f64,
    pub neg_thres: f64,
}

pub const PRESETS: &[Preset] = &[
    Preset { name: "davis346", width: 346, height: 260, pos_thres: 0.134, neg_thres: 0.203 },
    Preset { name: "gen4", width: 1280, height: 720, pos_thres: 0.25, neg_thres: 0.25 },
    Preset { name: "imx636", width: 1280, height: 720, pos_thres: 0.25, neg_thres: 0.25 },
    Preset { name: "genx320", width: 320, height: 320, pos_thres: 0.25, neg_thres: 0.25 },
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Freewheel,
    SensorTime,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Options {
    pub params: Params,
    pub fps: Option<f64>,
    pub size: Option<(u16, u16)>,
    pub preset: Option<&'static str>,
    pub mode: Mode,
    pub stream: StreamId,
    pub max_packet: u32,
}

impl Default for Options {
    fn default() -> Self {
        Options { params: Params::default(), fps: None, size: None, preset: None, mode: Mode::Freewheel, stream: StreamId(0x5649_4445), max_packet: 1 << 16 }
    }
}

pub const KEYS: &[&str] = &[
    "preset", "noise", "pos_thres", "neg_thres", "sigma_thres", "cutoff_hz", "leak_rate_hz", "leak_jitter", "rate_cov_decades", "shot_noise_rate_hz",
    "refractory_us", "refractory", "lin_log_dn", "interpolate", "seed", "threads", "fps", "width", "height", "pace",
];

impl Options {
    pub fn set(&mut self, key: &str, value: &str) -> Result<(), String> {
        let num = |v: &str| v.parse::<f64>().ok().filter(|f| f.is_finite() && *f >= 0.0).ok_or_else(|| format!("{key}={v}: the value must be a finite nonnegative number"));
        let int = |v: &str| v.parse::<u64>().map_err(|_| format!("{key}={v}: the value must be a nonnegative integer"));
        let p = &mut self.params;
        match key {
            "preset" => {
                let pr = PRESETS.iter().find(|p| p.name == value).ok_or_else(|| format!("preset={value}: the preset must be one of {}", PRESETS.iter().map(|p| p.name).collect::<Vec<_>>().join(", ")))?;
                self.preset = Some(pr.name);
                self.size = Some((pr.width, pr.height));
                (p.pos_thres, p.neg_thres) = (pr.pos_thres, pr.neg_thres);
            }
            "noise" => match value {
                "clean" => {
                    let keep = (p.pos_thres, p.neg_thres, p.interpolate, p.seed, p.threads, p.lin_log_dn);
                    *p = Params::clean();
                    (p.pos_thres, p.neg_thres, p.interpolate, p.seed, p.threads, p.lin_log_dn) = keep;
                }
                "default" => {}
                v => return Err(format!("noise={v}: the value must be clean or default")),
            },
            "pos_thres" => p.pos_thres = num(value)?,
            "neg_thres" => p.neg_thres = num(value)?,
            "sigma_thres" => p.sigma_thres = num(value)?,
            "cutoff_hz" => p.cutoff_hz = num(value)?,
            "leak_rate_hz" => p.leak_rate_hz = num(value)?,
            "leak_jitter" => p.leak_jitter = num(value)?,
            "rate_cov_decades" => p.rate_cov_decades = num(value)?,
            "refractory" => {
                p.v2e_slots = match value {
                    "esim" => false,
                    "v2e" => true,
                    v => return Err(format!("refractory={v}: the value must be esim or v2e")),
                }
            }
            "shot_noise_rate_hz" => p.shot_noise_rate_hz = num(value)?,
            "refractory_us" => p.refractory_us = int(value)?,
            "lin_log_dn" => p.lin_log_dn = num(value)?,
            "interpolate" => p.interpolate = u32::try_from(int(value)?).map_err(|_| format!("{key}={value}: the value exceeds {}", u32::MAX))?,
            "seed" => p.seed = int(value)?,
            "threads" => p.threads = usize::try_from(int(value)?).map_err(|_| format!("{key}={value}: the value exceeds {}", usize::MAX))?,
            "fps" => {
                let f = num(value)?;
                if f == 0.0 {
                    return Err(format!("{key}={value}: the frame rate must be positive"));
                }
                self.fps = Some(f);
            }
            "width" | "height" => {
                let v = u16::try_from(int(value)?).ok().filter(|v| (1..=2048).contains(v)).ok_or_else(|| format!("{key}={value}: the size must be 1 to 2048 pixels"))?;
                let (w, h) = self.size.unwrap_or((v, v));
                self.size = Some(if key == "width" { (v, h) } else { (w, v) });
            }
            "pace" => {
                self.mode = match value {
                    "free" => Mode::Freewheel,
                    "sensor" => Mode::SensorTime,
                    v => return Err(format!("pace={v}: the value must be free or sensor")),
                }
            }
            k => return Err(format!("unknown simulator parameter {k:?}; known: {}", KEYS.join(", "))),
        }
        Ok(())
    }

    pub fn parse(list: &str) -> Result<Self, String> {
        let mut o = Options::default();
        o.apply(list)?;
        Ok(o)
    }

    pub fn apply(&mut self, list: &str) -> Result<(), String> {
        let mut pairs: Vec<(&str, &str)> = Vec::new();
        for kv in list.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            let (k, v) = kv.split_once('=').ok_or_else(|| format!("{kv:?}: simulator parameters are written as key=value"))?;
            pairs.push((k.trim(), v.trim()));
        }
        pairs.sort_by_key(|(k, _)| match *k { "preset" => 0, "noise" => 1, _ => 2 });
        for (k, v) in pairs {
            self.set(k, v)?;
        }
        self.params.check()
    }

    pub fn describe(&self) -> String {
        let p = &self.params;
        format!(
            "pos_thres={} neg_thres={} sigma_thres={} cutoff_hz={} leak_rate_hz={} leak_jitter={} rate_cov_decades={} shot_noise_rate_hz={} refractory_us={} refractory={} lin_log_dn={} interpolate={} seed={}{}{}",
            p.pos_thres, p.neg_thres, p.sigma_thres, p.cutoff_hz, p.leak_rate_hz, p.leak_jitter, p.rate_cov_decades, p.shot_noise_rate_hz, p.refractory_us, if p.v2e_slots { "v2e" } else { "esim" }, p.lin_log_dn, p.interpolate, p.seed,
            self.preset.map(|n| format!(" preset={n}")).unwrap_or_default(),
            self.size.map(|(w, h)| format!(" size={w}x{h}")).unwrap_or_default(),
        )
    }
}

pub fn parse_source(spec: &str) -> Result<(PathBuf, Options), String> {
    let rest = spec.strip_prefix(PREFIX).unwrap_or(spec);
    let (path, list) = match rest.rsplit_once('?') {
        Some((p, l)) if l.contains('=') => (p, l),
        _ => (rest, ""),
    };
    if path.is_empty() {
        return Err(format!("{spec:?}: the source must be video:<file or image folder>[?key=value,...]"));
    }
    Ok((PathBuf::from(path), Options::parse(list)?))
}

pub fn strip(spec: &str) -> Option<&str> {
    spec.strip_prefix(PREFIX)
}

pub fn is_video_input(path: &str) -> bool {
    if strip(path).is_some() {
        return true;
    }
    let p = Path::new(path);
    if p.is_dir() {
        return true;
    }
    let ext = p.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    matches!(ext.as_str(), "mp4" | "avi" | "mov" | "mkv" | "webm" | "m4v" | "mpg" | "mpeg" | "gif" | "wmv")
}

enum Phase {
    Clock,
    Data,
    End,
    Done,
    Failed,
}

pub struct Video {
    path: PathBuf,
    o: Options,
    frames: Box<dyn Frames>,
    first: Option<frames::Frame>,
    sim: Simulator,
    decl: BackendContract<'static>,
    digest: u64,
    boot: BootId,
    seq: u64,
    phase: Phase,
    opening: ClockReason,
    queue: VecDeque<(Vec<u8>, (u64, u64), bool)>,
    current: Vec<u8>,
    ext: [u8; 16],
    offset: u64,
    progress: Option<u64>,
    mark: Option<u64>,
    stopping: bool,
    anchor: Option<(Instant, u64)>,
    tap: Tap,
    events: u64,
    scratch: Vec<EventCD>,
    high: Option<u64>,
    decoded: Arc<Mutex<frames::Decoded>>,
    short: bool,
}

pub fn continuous_time_high(words: &[u8], last: &mut Option<u64>) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() + 64);
    for w in words.chunks_exact(8) {
        let v = u64::from_le_bytes(w.try_into().expect("8-byte word"));
        if v >> 60 == 8 {
            let high = (v >> 32) & 0x0fff_ffff;
            let next = last.map_or(0, |h| h + 1);
            for h in next..high {
                out.extend_from_slice(&((8u64 << 60) | (h << 32)).to_le_bytes());
            }
            *last = Some(last.map_or(high, |h| h.max(high)));
        }
        out.extend_from_slice(w);
    }
    out
}

use frames::Frames;

impl Video {
    pub fn open(path: impl AsRef<Path>, o: Options) -> io::Result<Self> {
        let path = path.as_ref().to_path_buf();
        let invalid = |e: String| io::Error::new(io::ErrorKind::InvalidInput, e);
        o.params.check().map_err(invalid)?;
        if o.max_packet < 256 {
            return Err(invalid("max_packet is at least 256 bytes".into()));
        }
        let mut frames = frames::open(&path, o.fps, o.size)?;
        let first = frames.next_frame()?.ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, format!("{}: no frames", path.display())))?;
        if first.t < 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, format!("{}: frame times must start at 0 s or later", path.display())));
        }
        let sim = Simulator::new(first.width, first.height, o.params).map_err(invalid)?;
        let decl = BackendContract {
            identity: Identity { stream: o.stream, boot: BootId(1), sensor: "video simulator (ESIM/v2e pixel model)", serial: None, versions: &[] },
            acquisition: Acquisition { boundary: Boundary::SensorWords, format: "EVT21", preservation: Preservation::ByteExact, aux: &[] },
            observation: Observation { counters: &[], blind_spots: &["light between two input frames is interpolated, not observed"] },
            clock: ClockContract { tick_hz: TICK_HZ, epochs: &["first input frame"], lateness: Some(0), host_stamps: None },
            configuration: &[],
            resources: Resources { max_rate: None, scratch: &[], bus: "file", memory: "one input frame, its events, and their EVT 2.1 words", max_packet: o.max_packet },
            integrity: Integrity { raw: Coverage::Packet, decoded: Coverage::Packet },
        };
        Ok(Video {
            path,
            o,
            frames,
            first: Some(first),
            sim,
            decl,
            digest: decl.digest(),
            boot: BootId(1),
            seq: 0,
            phase: Phase::Clock,
            opening: ClockReason::Declared,
            queue: VecDeque::new(),
            current: Vec::new(),
            ext: [0; 16],
            offset: 0,
            progress: None,
            mark: None,
            stopping: false,
            anchor: None,
            tap: Tap::default(),
            events: 0,
            scratch: Vec::new(),
            high: None,
            decoded: Arc::new(Mutex::new(frames::Decoded::default())),
            short: false,
        })
    }

    pub fn decoded(&self) -> Arc<Mutex<frames::Decoded>> {
        Arc::clone(&self.decoded)
    }

    fn settle(&self) -> frames::Decoded {
        let d = self.frames.decoded();
        *self.decoded.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = d.clone();
        d
    }

    pub fn tapped(mut self, tap: Tap) -> Self {
        self.tap = tap;
        self
    }

    pub fn geometry(&self) -> Geometry {
        let (w, h) = self.sim.geometry();
        Geometry::new(w, h)
    }

    pub fn stats(&self) -> Stats {
        self.sim.stats()
    }

    pub fn events(&self) -> u64 {
        self.events
    }

    pub fn options(&self) -> &Options {
        &self.o
    }

    pub fn source(&self) -> String {
        self.frames.describe()
    }

    pub fn raw_header(&self) -> String {
        let g = self.geometry();
        format!(
            "% format EVT21;height={};width={}\n% sensor_name simulated from {}\n% recorder event-vision-sdk {}\n% simulator {}\n% end\n",
            g.height,
            g.width,
            self.path.display().to_string().replace('\n', " "),
            env!("CARGO_PKG_VERSION"),
            self.o.describe()
        )
    }

    fn fill(&mut self) -> io::Result<bool> {
        loop {
            let frame = match self.first.take() {
                Some(f) => f,
                None => match self.frames.next_frame()? {
                    Some(f) => f,
                    None => {
                        self.short = self.settle().short();
                        return Ok(false);
                    }
                },
            };
            self.tap.read(1)?;
            let (w, h) = self.sim.geometry();
            if (frame.width, frame.height) != (w, h) {
                return Err(io::Error::new(io::ErrorKind::InvalidData, format!("frame at {} us is {}x{}, the stream is {w}x{h}", frame.t, frame.width, frame.height)));
            }
            self.scratch.clear();
            self.sim.push(frame.t, &frame.gray, &mut self.scratch).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            if self.scratch.is_empty() {
                continue;
            }
            let ev = &self.scratch;
            let bad = |e: String| io::Error::new(io::ErrorKind::InvalidData, e);
            let batch = EventBatch::from_columns(
                ev.iter().map(|e| e.x).collect(),
                ev.iter().map(|e| e.y).collect(),
                ev.iter().map(|e| e.t).collect(),
                ev.iter().map(|e| e.p as u8).collect(),
                Geometry::new(w, h),
            )
            .map_err(|e| bad(format!("{e:?}")))?;
            let encoded = encode_evt21(&batch.as_slice(), WordOrder::Native).map_err(|e| bad(format!("{e:?}")))?;
            let from = self.high.map_or(0, |h| h + 1);
            let words = continuous_time_high(&encoded, &mut self.high);
            self.events += ev.len() as u64;
            let span = ((from << 6).min(ev[0].t as u64), ev[ev.len() - 1].t as u64);
            let room = (self.o.max_packet as usize - HEADER - OFFSET_EXT - CRC) & !7;
            let parts: Vec<&[u8]> = words.chunks(room).collect();
            let last = parts.len() - 1;
            for (i, part) in parts.into_iter().enumerate() {
                self.queue.push_back((part.to_vec(), span, i == last));
            }
            return Ok(true);
        }
    }

    fn packet<'p>(&self, record: Record<'p>, ticks: Option<(u64, u64)>, extensions: Extensions<'p>) -> Packet<'p> {
        Packet {
            stream: self.o.stream,
            boot: self.boot,
            contract: self.digest,
            seq: self.seq,
            clock_epoch: ClockEpochId(1),
            tick_hz: TICK_HZ,
            ticks,
            config: ConfigRef::Transition(ConfigEpochId(0)),
            coverage: Coverage::Packet,
            evidence: (&[][..]).into(),
            extensions,
            record,
        }
    }

    fn fail(&mut self, e: io::Error) -> io::Error {
        self.phase = Phase::Failed;
        self.queue.clear();
        e
    }
}

impl Backend<'static> for Video {
    fn contract(&self) -> BackendContract<'static> {
        self.decl
    }

    fn poll(&mut self, deadline: Instant) -> io::Result<Poll<'_>> {
        if self.stopping && matches!(self.phase, Phase::Data) && self.mark.is_none() {
            self.phase = Phase::End;
        }
        match self.phase {
            Phase::Done => return Ok(Poll::Ended),
            Phase::Failed => return Err(io::Error::new(io::ErrorKind::BrokenPipe, "the video source failed; restart it")),
            Phase::Clock => {
                self.phase = Phase::Data;
                self.seq += 1;
                return Ok(Poll::Packet(self.packet(Record::Clock { wrap_bits: 64, reason: self.opening }, None, Extensions::NONE)));
            }
            Phase::End => {
                self.phase = Phase::Done;
                self.seq += 1;
                let tail = if self.stopping || self.short { Tail::Uncertain(unievent_core::count::Count::at_least(unievent_core::Unit::Events, 0)) } else { Tail::Complete };
                return Ok(Poll::Packet(self.packet(Record::End { last_committed_seq: self.seq - 1, tail }, None, Extensions::NONE)));
            }
            Phase::Data => {}
        }
        if let Some(tick) = self.mark.take() {
            self.seq += 1;
            return Ok(Poll::Packet(self.packet(Record::Progress(Progress::Watermark { tick, lateness: 0 }), None, Extensions::NONE)));
        }
        if self.queue.is_empty() {
            match self.fill() {
                Ok(true) => {}
                Ok(false) => {
                    self.phase = Phase::End;
                    return self.poll(deadline);
                }
                Err(e) => {
                    self.settle();
                    return Err(self.fail(e));
                }
            }
        }
        let (lo, hi) = self.queue.front().map(|q| q.1).expect("filled");
        if self.o.mode == Mode::SensorTime {
            let (at, first) = *self.anchor.get_or_insert_with(|| (Instant::now(), lo));
            let due = at + Duration::from_micros(lo.saturating_sub(first));
            if due > deadline {
                std::thread::sleep(deadline.saturating_duration_since(Instant::now()));
                return Ok(Poll::Pending);
            }
            std::thread::sleep(due.saturating_duration_since(Instant::now()));
        }
        let (bytes, span, last) = self.queue.pop_front().expect("filled");
        self.current = bytes;
        self.ext = Extensions::source_offset(self.offset);
        self.offset += self.current.len() as u64;
        self.progress = Some(self.progress.map_or(hi, |p| p.max(hi)));
        if last {
            self.mark = self.progress;
        }
        self.seq += 1;
        let ext = Extensions::wire(&self.ext).expect("one source offset is well formed");
        Ok(Poll::Packet(self.packet(Record::RawPacket(&self.current), Some(span), ext)))
    }

    fn control(&self) -> Arc<dyn Control> {
        Arc::new(NoControl)
    }

    fn stop(&mut self) {
        self.stopping = true;
    }

    fn finished(&self) -> bool {
        matches!(self.phase, Phase::Done) && !self.stopping
    }

    fn restart(&mut self) -> io::Result<()> {
        let boot = BootId(self.boot.0.wrapping_add(1));
        let (tap, decoded) = (self.tap.clone(), Arc::clone(&self.decoded));
        *self = Video::open(&self.path, self.o.clone())?.tapped(tap);
        self.decoded = decoded;
        self.boot = boot;
        self.decl.identity.boot = boot;
        self.opening = ClockReason::Restart;
        Ok(())
    }
}

pub struct Converted {
    pub events: u64,
    pub bytes: u64,
    pub geometry: Geometry,
    pub stats: Stats,
    pub decoded: frames::Decoded,
}

pub fn simulate_to(path: impl AsRef<Path>, o: Options, out: &mut impl io::Write) -> io::Result<Converted> {
    let mut v = Video::open(path, Options { mode: Mode::Freewheel, ..o })?;
    out.write_all(v.raw_header().as_bytes())?;
    let mut bytes = 0u64;
    loop {
        match v.poll(Instant::now())? {
            Poll::Packet(p) => {
                if let Record::RawPacket(b) = p.record {
                    out.write_all(b)?;
                    bytes += b.len() as u64;
                }
            }
            Poll::Ended => break,
            Poll::Pending => {}
        }
    }
    let decoded = v.frames.decoded();
    Ok(Converted { events: v.events(), bytes, geometry: v.geometry(), stats: v.stats(), decoded })
}
