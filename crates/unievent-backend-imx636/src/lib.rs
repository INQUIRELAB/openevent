pub mod capture;
pub mod control;
pub mod device;
pub mod fake;
pub mod protocol;
#[cfg(feature = "usb")]
pub mod usb;

pub use device::{Device, Link, Stream};

pub const IN_FLIGHT_TRANSFERS: usize = 20;

use protocol::TRANSFER_BYTES;
use std::io;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{channel, sync_channel, Receiver, RecvTimeoutError, Sender, SyncSender, TryRecvError, TrySendError};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};
use unievent_backend::{framed, Backend, Control, NoControl, Poll, Tap};
use unievent_contract::{
    cause, Acquisition, BackendContract, Boundary, ClockContract, ClockReason, Counter, Coverage, Evidence, Extensions, Identity,
    Integrity, Observation, Packet, Preservation, Record, Resources, StreamTail as Tail,
};
use unievent_core::count::Count;
use unievent_core::{BootId, ClockEpochId, ConfigEpochId, ConfigRef, Geometry, StreamId, Unit};

pub const SENSOR: &str = "IMX636";
pub const GEOMETRY: Geometry = Geometry { width: protocol::WIDTH, height: protocol::HEIGHT };
pub const TICK_HZ: u32 = 1_000_000;
pub const WRAP_BITS: u8 = 24;

pub const OVERRUN_BYTES: u16 = 1;
pub const TIME_BASE_BREAKS: u16 = 2;
pub const STALE_BYTES: u16 = 3;
pub const LOST_BYTES: u16 = 4;
pub const TEARDOWN_ERRORS: u16 = 5;
pub const OVERRUN_EVENTS: u16 = 6;
pub const IO_OVERRUN_BYTES: u16 = 7;
pub const IO_OVERRUN_EVENTS: u16 = 8;
pub const STALE: u16 = cause::LOCAL;
pub const TEARDOWN: u16 = cause::LOCAL + 1;

pub const COUNTERS: [Counter<'static>; 8] = [
    Counter {
        id: OVERRUN_BYTES,
        cause: cause::QUEUE_OVERFLOW,
        name: "bytes of bulk transfers the host received and dropped because the backend's transfer queue was full: lost, counted exactly",
        unit: Unit::Bytes,
        bits: 64,
        saturates: false,
    },
    Counter {
        id: TIME_BASE_BREAKS,
        cause: cause::DISCONTINUITY,
        name: "runs of dropped transfers before a published one: a subscriber starts a fresh EVT3 decoder before the bytes of the packet whose reading rises",
        unit: Unit::Frames,
        bits: 64,
        saturates: false,
    },
    Counter {
        id: STALE_BYTES,
        cause: STALE,
        name: "bytes drained from the data endpoint before streaming started (a previous run's residue), never published",
        unit: Unit::Bytes,
        bits: 64,
        saturates: false,
    },
    Counter {
        id: LOST_BYTES,
        cause: cause::WITHHELD,
        name: "bytes the host received and could not publish (the counting hook refused them, or the consumer was gone): possibly lost",
        unit: Unit::Bytes,
        bits: 64,
        saturates: false,
    },
    Counter {
        id: TEARDOWN_ERRORS,
        cause: TEARDOWN,
        name: "steps of the stop, bias restore and destroy sequences that failed or did not finish in time: the camera may still be streaming",
        unit: Unit::Frames,
        bits: 64,
        saturates: false,
    },
    Counter {
        id: OVERRUN_EVENTS,
        cause: cause::QUEUE_OVERFLOW,
        name: "CD events in the dropped transfers, counted word by word before the drop (ADDR_X one, VECT_12 and VECT_8 their set bits, words before the stream's first TIME_HIGH none): exact",
        unit: Unit::Events,
        bits: 64,
        saturates: false,
    },
    Counter {
        id: IO_OVERRUN_BYTES,
        cause: cause::QUEUE_OVERFLOW,
        name: "of the dropped bytes, those that found the queue full while its consumer was inside a write of the recording: the storage held the queue full",
        unit: Unit::Bytes,
        bits: 64,
        saturates: false,
    },
    Counter {
        id: IO_OVERRUN_EVENTS,
        cause: cause::QUEUE_OVERFLOW,
        name: "CD events in the dropped bytes the storage held back, counted as OVERRUN_EVENTS: exact",
        unit: Unit::Events,
        bits: 64,
        saturates: false,
    },
];

pub fn evt3_cd_events(bytes: &[u8], synced: &mut bool) -> u64 {
    let mut n = 0u64;
    for w in bytes.chunks_exact(2) {
        let w = u16::from_le_bytes([w[0], w[1]]);
        match w >> 12 {
            0x8 => *synced = true,
            _ if !*synced => {}
            0x2 => n += 1,
            0x4 => n += u64::from((w & 0x0FFF).count_ones()),
            0x5 => n += u64::from((w & 0x00FF).count_ones()),
            _ => {}
        }
    }
    n
}

pub const BLIND_SPOTS: [&str; 3] = [
    "events the camera drops inside itself when the host does not drain the bulk endpoint in time: the camera reports no counter, so such a loss shows only as a hole in sensor time",
    "events before the first bulk transfer after start, and EVT3 words before the first TIME_HIGH, which no decoder can place: the first boundary is not vouched for (a declared startup gap)",
    "events the sensor's event-rate controller or readout drops: the rate controller is configured off and no drop counter is read",
];

const HEADER: usize = 80;
const OFFSET_EXT: usize = 16;
const CRC: usize = 4;
const ENTRY: usize = 16;
pub const MAX_PACKET: u32 = 1 << 16;
pub const ROOM: usize = (MAX_PACKET as usize - HEADER - OFFSET_EXT - CRC - ENTRY * COUNTERS.len()) & !1;
const POLL: Duration = Duration::from_millis(20);
pub const DRAIN_QUIET: Duration = Duration::from_millis(100);
pub const COLLECT: Duration = Duration::from_secs(1);
pub const TEARDOWN_LIMIT: Duration = Duration::from_secs(5);

#[derive(Clone, Debug)]
pub struct Options {
    pub stream: StreamId,
    pub boot: BootId,
    pub queue: usize,
    pub bias_offsets: [i16; 13],
    pub external_trigger: bool,
    pub drain: Duration,
    /// Pixels the sensor switches off (its 64 digital-mask slots), as event (x, y).
    pub mask: Vec<(u16, u16)>,
    pub settings: control::Settings,
    pub tee: usize,
    pub usb_stall: Option<(Duration, Duration)>,
    pub inject_reserved_every: u64,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            stream: StreamId(1),
            boot: BootId(1),
            queue: 256,
            bias_offsets: [0; 13],
            external_trigger: true,
            drain: Duration::from_secs(2),
            mask: Vec::new(),
            settings: control::Settings::factory(),
            tee: 0,
            usb_stall: None,
            inject_reserved_every: 0,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Drops {
    pub bytes: u64,
    pub events: u64,
    pub io_bytes: u64,
    pub io_events: u64,
}

enum Item {
    Data { bytes: Vec<u8>, overrun_bytes: u64, breaks: u64, drops: Drops },
    Finished { quiet: bool, unresolved: usize },
    Lost(io::Error, usize),
}

pub struct TeeData {
    pub bytes: Vec<u8>,
    pub overrun_bytes: u64,
    pub drops: Drops,
}

pub struct TeeQueue {
    rx: Receiver<TeeData>,
    shared: Arc<Shared>,
    stale: u64,
}

impl TeeQueue {
    pub fn recv(&self) -> Option<TeeData> {
        self.rx.recv().ok()
    }

    pub fn overrun_bytes(&self) -> u64 {
        self.shared.tee_overrun_bytes.load(Ordering::SeqCst)
    }

    pub fn lost_bytes(&self) -> u64 {
        self.shared.lost_bytes.load(Ordering::SeqCst)
    }

    pub fn stale_bytes(&self) -> u64 {
        self.stale
    }

    pub fn ended(&self) -> Option<Result<bool, String>> {
        self.shared.tee_end.lock().unwrap_or_else(PoisonError::into_inner).clone()
    }

    pub fn drops(&self) -> Drops {
        self.shared.tee_drops()
    }

    pub fn writing(&self) -> Arc<AtomicBool> {
        self.shared.tee_writing.clone()
    }
}

struct Tx {
    main: SyncSender<Item>,
    tee: Option<SyncSender<TeeData>>,
    dropping: bool,
    synced: bool,
    stall: Option<(Instant, Duration)>,
    inject_every: u64,
    sent: u64,
}

#[derive(Default)]
struct Shared {
    received: AtomicU64,
    queued: AtomicU64,
    overrun_bytes: AtomicU64,
    lost_bytes: AtomicU64,
    breaks: AtomicU64,
    drain: AtomicBool,
    cancel: AtomicBool,
    quit: AtomicBool,
    tap: Mutex<Tap>,
    mark: Arc<control::CaptureMark>,
    tee_overrun_bytes: AtomicU64,
    tee_end: Mutex<Option<Result<bool, String>>>,
    overrun_events: AtomicU64,
    io_bytes: AtomicU64,
    io_events: AtomicU64,
    tee_overrun_events: AtomicU64,
    tee_io_bytes: AtomicU64,
    tee_io_events: AtomicU64,
    main_writing: Arc<AtomicBool>,
    tee_writing: Arc<AtomicBool>,
    injected: AtomicU64,
    pool: Mutex<Vec<Vec<u8>>>,
}

impl Shared {
    fn recycle(&self, mut b: Vec<u8>) {
        if b.capacity() >= TRANSFER_BYTES {
            b.clear();
            let mut p = self.pool.lock().unwrap_or_else(PoisonError::into_inner);
            if p.len() < 64 {
                p.push(b);
            }
        }
    }

    fn drops(&self) -> Drops {
        let l = |a: &AtomicU64| a.load(Ordering::SeqCst);
        Drops { bytes: l(&self.overrun_bytes), events: l(&self.overrun_events), io_bytes: l(&self.io_bytes), io_events: l(&self.io_events) }
    }

    fn tee_drops(&self) -> Drops {
        let l = |a: &AtomicU64| a.load(Ordering::SeqCst);
        Drops { bytes: l(&self.tee_overrun_bytes), events: l(&self.tee_overrun_events), io_bytes: l(&self.tee_io_bytes), io_events: l(&self.tee_io_events) }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Accounting {
    pub received: u64,
    pub published: u64,
    pub overrun: u64,
    pub lost: u64,
    pub outstanding: u64,
}

impl Accounting {
    pub fn declared(&self) -> u64 {
        self.overrun + self.lost
    }

    pub fn closed(&self) -> bool {
        self.received == self.published + self.declared() + self.outstanding
    }
}

struct Run {
    rx: Option<Receiver<Item>>,
    shared: Arc<Shared>,
    thread: Option<JoinHandle<()>>,
    stale: u64,
}

impl Run {
    fn end(&mut self) {
        self.shared.quit.store(true, Ordering::SeqCst);
        self.rx = None;
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

fn admit(tx: &mut Tx, sh: &Shared, mut buf: Vec<u8>) -> Result<(), Option<io::Error>> {
    let n = buf.len() as u64;
    sh.received.fetch_add(n, Ordering::SeqCst);
    sh.mark.arrived(n);
    if let Err(e) = sh.tap.lock().unwrap_or_else(PoisonError::into_inner).read(n) {
        sh.mark.dropped();
        sh.lost_bytes.fetch_add(n, Ordering::SeqCst);
        return Err(Some(e));
    }
    let synced = tx.synced;
    if !synced {
        evt3_cd_events(&buf, &mut tx.synced);
    }
    let mut counted = None;
    let mut events = |b: &[u8]| *counted.get_or_insert_with(|| evt3_cd_events(b, &mut { synced }));
    if let Some(tee) = &tx.tee {
        let copy = TeeData { bytes: buf.clone(), overrun_bytes: sh.tee_overrun_bytes.load(Ordering::SeqCst), drops: sh.tee_drops() };
        if let Err(TrySendError::Full(_)) = tee.try_send(copy) {
            let e = events(&buf);
            sh.tee_overrun_events.fetch_add(e, Ordering::SeqCst);
            if sh.tee_writing.load(Ordering::SeqCst) {
                sh.tee_io_bytes.fetch_add(n, Ordering::SeqCst);
                sh.tee_io_events.fetch_add(e, Ordering::SeqCst);
            }
            sh.tee_overrun_bytes.fetch_add(n, Ordering::SeqCst);
        }
    }
    tx.sent += 1;
    if tx.inject_every > 0 && tx.sent % tx.inject_every == 0 && buf.len() >= 2 {
        let at = buf.len() / 2 & !1;
        buf[at..at + 2].copy_from_slice(&0x9000u16.to_le_bytes());
        sh.injected.fetch_add(1, Ordering::SeqCst);
    }
    sh.queued.fetch_add(n, Ordering::SeqCst);
    let item = Item::Data { overrun_bytes: sh.overrun_bytes.load(Ordering::SeqCst), breaks: sh.breaks.load(Ordering::SeqCst), drops: sh.drops(), bytes: buf };
    match tx.main.try_send(item) {
        Ok(()) => tx.dropping = false,
        Err(TrySendError::Full(item)) => {
            if let Item::Data { bytes, .. } = &item {
                let e = events(bytes);
                sh.overrun_events.fetch_add(e, Ordering::SeqCst);
                if sh.main_writing.load(Ordering::SeqCst) {
                    sh.io_bytes.fetch_add(n, Ordering::SeqCst);
                    sh.io_events.fetch_add(e, Ordering::SeqCst);
                }
            }
            sh.queued.fetch_sub(n, Ordering::SeqCst);
            sh.mark.dropped();
            sh.overrun_bytes.fetch_add(n, Ordering::SeqCst);
            if !tx.dropping {
                sh.breaks.fetch_add(1, Ordering::SeqCst);
                tx.dropping = true;
            }
        }
        Err(TrySendError::Disconnected(_)) => {
            sh.queued.fetch_sub(n, Ordering::SeqCst);
            sh.mark.dropped();
            sh.lost_bytes.fetch_add(n, Ordering::SeqCst);
            return Err(None);
        }
    }
    Ok(())
}

fn reader(mut s: Box<dyn Stream>, mut tx: Tx, sh: Arc<Shared>) {
    let mut quiet_since: Option<Instant> = None;
    let mut quiet = false;
    let mut failed = None;
    while !sh.quit.load(Ordering::SeqCst) && !sh.cancel.load(Ordering::SeqCst) {
        if let Some((_, len)) = tx.stall.filter(|&(at, _)| Instant::now() >= at) {
            tx.stall = None;
            std::thread::sleep(len);
        }
        let mut buf = sh.pool.lock().unwrap_or_else(PoisonError::into_inner).pop().unwrap_or_else(|| Vec::with_capacity(TRANSFER_BYTES));
        let got = s.next(&mut buf, POLL);
        let had = !buf.is_empty();
        if had {
            quiet_since = None;
            match admit(&mut tx, &sh, buf) {
                Ok(()) => {}
                Err(None) => return,
                Err(Some(e)) => {
                    failed = Some(e);
                    break;
                }
            }
        } else {
            sh.recycle(buf);
        }
        match got {
            Ok(true) => {}
            Ok(false) if had => {}
            Ok(false) => {
                if sh.drain.load(Ordering::SeqCst) && quiet_since.get_or_insert_with(Instant::now).elapsed() >= DRAIN_QUIET {
                    quiet = true;
                    break;
                }
            }
            Err(e) => {
                failed = Some(e);
                break;
            }
        }
    }
    if sh.quit.load(Ordering::SeqCst) {
        return;
    }
    s.cancel();
    let until = Instant::now() + COLLECT;
    while s.in_flight() > 0 && Instant::now() < until {
        let mut buf = Vec::new();
        let got = s.next(&mut buf, POLL);
        if !buf.is_empty() {
            match admit(&mut tx, &sh, buf) {
                Ok(()) => {}
                Err(None) => return,
                Err(Some(e)) => {
                    failed.get_or_insert(e);
                    break;
                }
            }
        }
        if let Err(e) = got {
            failed.get_or_insert(e);
        }
    }
    let unresolved = s.in_flight();
    *sh.tee_end.lock().unwrap_or_else(PoisonError::into_inner) = Some(match &failed {
        Some(e) => Err(e.to_string()),
        None => Ok(quiet && unresolved == 0),
    });
    tx.tee = None;
    let _ = tx.main.send(match failed {
        Some(e) => Item::Lost(e, unresolved),
        None => Item::Finished { quiet: quiet && unresolved == 0, unresolved },
    });
}

enum Teardown {
    Cut(Result<(), String>),
    Halted(Vec<String>),
}

fn teardown<L: Link>(device: Arc<Mutex<Device<L>>>, sh: Arc<Shared>, drained: Receiver<()>, out: Sender<Teardown>, limit: Duration) {
    let cut = device.lock().unwrap_or_else(PoisonError::into_inner).cutoff().map_err(|e| format!("cutoff: {e}"));
    if cut.is_ok() {
        sh.drain.store(true, Ordering::SeqCst);
    }
    let _ = out.send(Teardown::Cut(cut));
    let _ = drained.recv_timeout(limit);
    let failed = device.lock().unwrap_or_else(PoisonError::into_inner).halt();
    let _ = out.send(Teardown::Halted(failed));
}

struct Stopping {
    drained: Option<Sender<()>>,
    events: Receiver<Teardown>,
    drain_until: Instant,
    cancelled: bool,
    halt_until: Option<Instant>,
    halted: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    Clock,
    Raw,
    Halting(Tail),
    End(Tail),
    Done,
}

pub struct Imx636<L: Link + 'static> {
    device: Arc<Mutex<Device<L>>>,
    o: Options,
    decl: BackendContract<'static>,
    digest: u64,
    run: Option<Run>,
    phase: Phase,
    seq: u64,
    offset: u64,
    high: Option<u64>,
    parked: Option<Result<Item, RecvTimeoutError>>,
    epoch: u64,
    clock_pending: Option<ClockReason>,
    opening: ClockReason,
    stopping: bool,
    stop: Option<Stopping>,
    cut: Option<bool>,
    published_overrun: u64,
    published_breaks: u64,
    lost: Option<String>,
    gone: bool,
    teardown_errors: Vec<String>,
    halted: bool,
    tap: Tap,
    published: u64,
    serial: Option<String>,
    biases: [u8; 13],
    data: Vec<u8>,
    at: usize,
    tags: (u64, u64, Drops),
    frame: Vec<u8>,
    ev: [Evidence; 8],
    ext: [u8; 16],
    settings: Arc<Mutex<control::Settings>>,
    live: Arc<AtomicBool>,
    mark: Arc<control::CaptureMark>,
    tee: Option<TeeQueue>,
}

fn declaration(o: &Options, serial: Option<&'static str>, versions: &'static [(&'static str, &'static str)]) -> BackendContract<'static> {
    BackendContract {
        identity: Identity { stream: o.stream, boot: o.boot, sensor: SENSOR, serial, versions },
        acquisition: Acquisition { boundary: Boundary::ReceiverFrames, format: unievent_evt::EvtFormat::Evt3.header_name(), preservation: Preservation::ByteExact, aux: &[] },
        observation: Observation { counters: &COUNTERS, blind_spots: &BLIND_SPOTS },
        clock: ClockContract { tick_hz: TICK_HZ, epochs: &["sensor time, reset at each stream start"], lateness: None, host_stamps: None },
        configuration: &[],
        resources: Resources {
            max_rate: None,
            scratch: &[],
            bus: "USB 3 bulk (IDS uEye EVS, VID 1409 PID 8E00)",
            memory: "each completed bulk transfer is moved into a bounded queue by a reader thread, copied once into a frame buffer at publication, and lent until the next poll; a transfer that finds the queue full is dropped and counted",
            max_packet: MAX_PACKET,
        },
        integrity: Integrity { raw: Coverage::Packet, decoded: Coverage::Packet },
    }
}

impl<L: Link + 'static> Imx636<L> {
    pub fn open(link: L, o: Options) -> io::Result<Self> {
        Self::open_tapped(link, o, Tap::default())
    }

    pub fn open_tapped(link: L, mut o: Options, tap: Tap) -> io::Result<Self> {
        if o.queue == 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "the transfer queue needs at least one slot"));
        }
        if o.mask.len() > protocol::MASK_SLOTS {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, format!("{} masked pixels: the sensor holds {}", o.mask.len(), protocol::MASK_SLOTS)));
        }
        if let Some(&(x, y)) = o.mask.iter().find(|&&(x, y)| x >= protocol::WIDTH || y >= protocol::HEIGHT) {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, format!("masked pixel ({x}, {y}) is outside 1280x720")));
        }
        o.settings.all().iter().try_for_each(control::Setting::check)?;
        for (i, b) in control::ADJUSTABLE.iter().enumerate() {
            if let Some(j) = protocol::BIASES.iter().position(|x| x.0 == b.0).filter(|&j| o.bias_offsets[j] != 0) {
                o.settings.offsets[i] = o.bias_offsets[j];
            }
        }
        let device = Arc::new(Mutex::new(Device::open(link)?));
        let settings = Arc::new(Mutex::new(o.settings));
        let mut b = Imx636 {
            device,
            decl: declaration(&o, None, &[]),
            o,
            digest: 0,
            run: None,
            phase: Phase::Clock,
            seq: 0,
            offset: 0,
            high: None,
            parked: None,
            epoch: 1,
            clock_pending: None,
            opening: ClockReason::Declared,
            stopping: false,
            stop: None,
            cut: None,
            published_overrun: 0,
            published_breaks: 0,
            lost: None,
            gone: false,
            teardown_errors: Vec::new(),
            halted: false,
            tap,
            published: 0,
            serial: None,
            biases: [0; 13],
            data: Vec::with_capacity(TRANSFER_BYTES),
            at: 0,
            tags: (0, 0, Drops::default()),
            frame: Vec::new(),
            ev: [Evidence { counter: COUNTERS[0].id, cause: COUNTERS[0].cause, unit: COUNTERS[0].unit, value: None, saturated: false, wrapped: false }; 8],
            ext: [0; 16],
            settings,
            live: Arc::new(AtomicBool::new(false)),
            mark: Arc::default(),
            tee: None,
        };
        b.start()?;
        Ok(b)
    }

    pub fn tapped(mut self, tap: Tap) -> Self {
        if let Some(r) = &self.run {
            *r.shared.tap.lock().unwrap_or_else(PoisonError::into_inner) = tap.clone();
        }
        self.tap = tap;
        self
    }

    pub fn accounting(&self) -> Accounting {
        let Some(r) = &self.run else { return Accounting { published: self.published, ..Accounting::default() } };
        let sh = &r.shared;
        Accounting {
            received: sh.received.load(Ordering::SeqCst),
            published: self.published,
            overrun: sh.overrun_bytes.load(Ordering::SeqCst),
            lost: sh.lost_bytes.load(Ordering::SeqCst),
            outstanding: sh.queued.load(Ordering::SeqCst) + (self.data.len() - self.at) as u64,
        }
    }

    fn device(&self) -> std::sync::MutexGuard<'_, Device<L>> {
        self.device.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn start(&mut self) -> io::Result<()> {
        let (booted, serial, biases, versions) = {
            let mut base = control::Settings::factory();
            for (i, b) in control::ADJUSTABLE.iter().enumerate() {
                base.offsets[i] = protocol::BIASES.iter().position(|x| x.0 == b.0).map_or(0, |j| self.o.bias_offsets[j]);
            }
            let mut d = self.device();
            let mut held = self.settings.lock().unwrap_or_else(PoisonError::into_inner);
            let changes = held.changed_from(&base);
            let booted = d.boot_with(&self.o.bias_offsets, self.o.external_trigger, &self.o.mask, &mut |d| {
                changes.iter().try_for_each(|s| control::apply(d, s).map(|_| ()).map_err(|e| io::Error::new(e.error.kind(), format!("IMX636 setting {} at start: {e}", s.key()))))
            })?;
            // the start wrote and read back every setting not at its boot value, the unknown ones included
            held.unknown = 0;
            drop(held);
            (booted, d.serial.clone(), d.biases, d.versions())
        };
        let interned = serial.as_deref().and_then(unievent_backend::intern);
        let versions = unievent_backend::intern_versions(&versions).unwrap_or(&[]);
        (self.serial, self.biases) = (serial, biases);
        self.decl = declaration(&self.o, interned, versions);
        self.digest = self.decl.digest();
        let (main, rx) = sync_channel(self.o.queue);
        let shared = Arc::new(Shared { tap: Mutex::new(self.tap.clone()), mark: self.mark.clone(), pool: Mutex::new((0..64).map(|_| { let mut v = vec![1u8; TRANSFER_BYTES]; v.clear(); v }).collect()), ..Shared::default() });
        let tee = (self.o.tee > 0).then(|| {
            let (t, r) = sync_channel(self.o.tee);
            self.tee = Some(TeeQueue { rx: r, shared: shared.clone(), stale: booted.stale_bytes });
            t
        });
        let sh = shared.clone();
        let stall = self.o.usb_stall.map(|(at, len)| (Instant::now() + at, len));
        let tx = Tx { main, tee, dropping: false, synced: false, stall, inject_every: self.o.inject_reserved_every, sent: 0 };
        let thread = std::thread::Builder::new().name("imx636-usb".into()).spawn(move || reader(booted.stream, tx, sh))?;
        self.run = Some(Run { rx: Some(rx), shared, thread: Some(thread), stale: booted.stale_bytes });
        self.halted = false;
        self.live.store(true, Ordering::SeqCst);
        Ok(())
    }

    pub fn take_tee(&mut self) -> Option<TeeQueue> {
        self.tee.take()
    }

    pub fn serial(&self) -> Option<&str> {
        self.serial.as_deref()
    }

    pub fn controls(&self) -> control::Controls {
        control::Controls::new(self.device.clone(), self.settings.clone(), self.live.clone(), self.mark.clone())
    }

    pub fn settings(&self) -> control::Settings {
        *self.settings.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub fn mask(&self) -> &[(u16, u16)] {
        &self.o.mask
    }

    pub fn biases(&self) -> [(&'static str, u8); 13] {
        let mut out = [("", 0u8); 13];
        for (i, (&(n, _), b)) in protocol::BIASES.iter().zip(self.biases).enumerate() {
            out[i] = (n, b);
        }
        out
    }

    pub fn take_drained(&mut self, mut spare: Vec<u8>) -> Result<Vec<u8>, Vec<u8>> {
        let left = self.data.len() - self.at;
        if left >= 2 {
            return Err(spare);
        }
        spare.clear();
        if left == 0 {
            self.at = 0;
            return Ok(std::mem::replace(&mut self.data, spare));
        }
        spare.extend_from_slice(&self.data[..self.at]);
        self.data.drain(..self.at);
        self.at = 0;
        Ok(spare)
    }

    pub fn overrun_bytes(&self) -> u64 {
        self.run.as_ref().map_or(0, |r| r.shared.overrun_bytes.load(Ordering::SeqCst))
    }

    pub fn drops(&self) -> Drops {
        self.run.as_ref().map_or_else(Drops::default, |r| r.shared.drops())
    }

    pub fn writing(&self) -> Arc<AtomicBool> {
        self.run.as_ref().map_or_else(Arc::default, |r| r.shared.main_writing.clone())
    }

    pub fn injected(&self) -> Arc<dyn Fn() -> u64 + Send + Sync> {
        let sh = self.run.as_ref().map(|r| r.shared.clone());
        Arc::new(move || sh.as_ref().map_or(0, |s| s.injected.load(Ordering::SeqCst)))
    }

    pub fn stale_bytes(&self) -> u64 {
        self.run.as_ref().map_or(0, |r| r.stale)
    }

    pub fn lost(&self) -> Option<&str> {
        self.lost.as_deref()
    }

    pub fn teardown_errors(&self) -> &[String] {
        &self.teardown_errors
    }

    fn evidence(&self, overrun: u64, breaks: u64, d: Drops) -> [Evidence; 8] {
        let e = |c: &Counter, v: u64| Evidence { counter: c.id, cause: c.cause, unit: c.unit, value: Some(v), saturated: false, wrapped: false };
        let lost = self.run.as_ref().map_or(0, |r| r.shared.lost_bytes.load(Ordering::SeqCst));
        [
            e(&COUNTERS[0], overrun),
            e(&COUNTERS[1], breaks),
            e(&COUNTERS[2], self.stale_bytes()),
            e(&COUNTERS[3], lost),
            e(&COUNTERS[4], self.teardown_errors.len() as u64),
            e(&COUNTERS[5], d.events),
            e(&COUNTERS[6], d.io_bytes),
            e(&COUNTERS[7], d.io_events),
        ]
    }

    /// The tick span of the packet that starts with `bytes`, and how many of them it holds. TIME_HIGH follows the
    /// shared decoder's rules (`Evt3Decoder`, evt3.rs:888-897): a fall of 2048 or more is a wrap; a smaller fall is a
    /// sensor clock reset, so the packet ends before that word and the next one opens a new clock epoch.
    fn ticks(&mut self, bytes: &[u8]) -> (Option<(u64, u64)>, usize) {
        let (mut lo, mut hi) = (self.high, self.high);
        let mut high = self.high;
        let mut see = |w: u16, high: &mut Option<u64>| -> bool {
            if w >> 12 != 0x8 {
                return false;
            }
            let raw = u64::from(w & 0x0FFF);
            let tick = match *high {
                None => raw << 12,
                Some(prev) => {
                    let (loops, prev_raw) = (prev >> 24, (prev >> 12) & 0x0FFF);
                    if prev_raw >= 2048 + raw {
                        ((loops + 1) << 24) | (raw << 12)
                    } else if raw < prev_raw {
                        *high = None;
                        return true;
                    } else {
                        (loops << 24) | (raw << 12)
                    }
                }
            };
            *high = Some(tick);
            lo = Some(lo.map_or(tick, |l| l.min(tick)));
            hi = Some(hi.map_or(tick, |h| h.max(tick)));
            false
        };
        const LO: u64 = 0x000F_000F_000F_000F;
        const B4: u64 = 0x0010_0010_0010_0010;
        let mut used = 0;
        'scan: while used + 2 <= bytes.len() {
            used += unievent_evt::evt3::high_free_prefix(&bytes[used..]);
            if used + 2 > bytes.len() {
                break;
            }
            if let Some(q) = bytes.get(used..used + 8) {
                let n = (u64::from_le_bytes([q[0], q[1], q[2], q[3], q[4], q[5], q[6], q[7]]) >> 12) & LO;
                if (n ^ 0x0008_0008_0008_0008).wrapping_add(LO) & B4 == B4 {
                    used += 8;
                    continue;
                }
                for _ in 0..4 {
                    if see(u16::from_le_bytes([bytes[used], bytes[used + 1]]), &mut high) {
                        self.clock_pending = Some(ClockReason::Reset);
                        break 'scan;
                    }
                    used += 2;
                }
                continue;
            }
            if see(u16::from_le_bytes([bytes[used], bytes[used + 1]]), &mut high) {
                self.clock_pending = Some(ClockReason::Reset);
                break;
            }
            used += 2;
        }
        self.high = high;
        (lo.zip(hi).map(|(l, h)| (l, h + 0x0FFF)), used)
    }

    fn packet<'p>(&self, record: Record<'p>, ticks: Option<(u64, u64)>, evidence: &'p [Evidence], extensions: Extensions<'p>) -> Packet<'p> {
        Packet {
            stream: self.o.stream,
            boot: self.o.boot,
            contract: self.digest,
            seq: self.seq,
            clock_epoch: ClockEpochId(self.epoch),
            tick_hz: TICK_HZ,
            ticks,
            config: ConfigRef::Transition(ConfigEpochId(0)),
            coverage: Coverage::Packet,
            evidence: evidence.into(),
            extensions,
            record,
        }
    }

    fn uncertain() -> Tail {
        Tail::Uncertain(Count::at_least(Unit::Events, 0))
    }

    fn begin_stop(&mut self) {
        self.live.store(false, Ordering::SeqCst);
        let (drained_tx, drained_rx) = channel();
        let (events_tx, events_rx) = channel();
        let device = self.device.clone();
        let limit = self.o.drain + COLLECT + POLL;
        let Some(sh) = self.run.as_ref().map(|r| r.shared.clone()) else { return };
        let spawned = std::thread::Builder::new().name("imx636-stop".into()).spawn(move || teardown(device, sh, drained_rx, events_tx, limit));
        if let Err(e) = spawned {
            self.teardown_errors.push(format!("the stop thread did not start: {e}"));
        }
        self.halted = true;
        self.stop = Some(Stopping { drained: Some(drained_tx), events: events_rx, drain_until: Instant::now() + self.o.drain, cancelled: false, halt_until: None, halted: false });
    }

    fn teardown_events(&mut self, deadline: Option<Instant>) -> bool {
        let Some(s) = &self.stop else { return true };
        if s.halted {
            return true;
        }
        loop {
            let Some(s) = &self.stop else { return true };
            let got = match deadline {
                None => s.events.try_recv().map_err(|e| e == TryRecvError::Disconnected),
                Some(d) => s.events.recv_timeout(d.saturating_duration_since(Instant::now())).map_err(|e| e == RecvTimeoutError::Disconnected),
            };
            match got {
                Ok(Teardown::Cut(r)) => {
                    self.cut = Some(r.is_ok());
                    if let Err(e) = r {
                        self.teardown_errors.push(e);
                    }
                }
                Ok(Teardown::Halted(failed)) => {
                    self.teardown_errors.extend(failed);
                    self.stop.as_mut().expect("stopping").halted = true;
                    return true;
                }
                Err(true) => {
                    self.teardown_errors.push("the stop thread ended without reporting".into());
                    self.stop.as_mut().expect("stopping").halted = true;
                    return true;
                }
                Err(false) => return false,
            }
        }
    }

    fn join_reader(&mut self) {
        if let Some(t) = self.run.as_mut().and_then(|r| r.thread.take()) {
            let _ = t.join();
        }
    }

    fn halt(&mut self) {
        self.live.store(false, Ordering::SeqCst);
        if let Some(mut r) = self.run.take() {
            r.end();
            self.published_overrun = self.published_overrun.max(r.shared.overrun_bytes.load(Ordering::SeqCst));
            self.run = Some(r);
        }
        if !self.halted && !self.gone {
            let failed = self.device().halt();
            self.teardown_errors.extend(failed);
        }
        self.halted = true;
    }

    fn unresolved(&mut self, n: usize) {
        if n > 0 {
            self.teardown_errors.push(format!("{n} bulk transfers were still in flight {COLLECT:?} after the cancel: their bytes are unaccounted"));
        }
    }

    fn after_error(&mut self, e: String, gone: bool) {
        self.lost.get_or_insert(e);
        self.gone = gone;
        if gone {
            self.stop = None;
            self.phase = Phase::End(Self::uncertain());
            return;
        }
        if self.stop.is_none() && !self.halted {
            self.begin_stop();
        }
        self.phase = if self.stop.is_some() { Phase::Halting(Self::uncertain()) } else { Phase::End(Self::uncertain()) };
    }
}

impl<L: Link + 'static> Backend<'static> for Imx636<L> {
    fn contract(&self) -> BackendContract<'static> {
        self.decl
    }

    fn poll(&mut self, deadline: Instant) -> io::Result<Poll<'_>> {
        loop {
            match self.phase {
                Phase::Done => return Ok(Poll::Ended),
                Phase::Clock => {
                    self.phase = Phase::Raw;
                    self.seq += 1;
                    let p = self.packet(Record::Clock { wrap_bits: WRAP_BITS, reason: self.opening }, None, &[], Extensions::NONE);
                    return Ok(Poll::Packet(p));
                }
                Phase::Halting(tail) => {
                    if let Some(tx) = self.stop.as_mut().and_then(|s| s.drained.take()) {
                        let _ = tx.send(());
                    }
                    let now = Instant::now();
                    let halt_until = match self.stop.as_mut() {
                        Some(s) => *s.halt_until.get_or_insert(now + TEARDOWN_LIMIT),
                        None => now,
                    };
                    if self.teardown_events(Some(deadline.min(halt_until).max(now))) {
                        self.stop = None;
                        let ok = self.cut == Some(true);
                        self.phase = Phase::End(if ok { tail } else { Self::uncertain() });
                    } else if Instant::now() >= halt_until {
                        self.teardown_errors.push(format!("the stop and destroy sequences did not finish within {TEARDOWN_LIMIT:?}"));
                        self.stop = None;
                        self.phase = Phase::End(if self.cut == Some(true) { tail } else { Self::uncertain() });
                    } else {
                        return Ok(Poll::Pending);
                    }
                }
                Phase::End(tail) => {
                    self.join_reader();
                    let (overrun, breaks, lost, drops) = self.run.as_ref().map_or((0, 0, 0, Drops::default()), |r| {
                        let sh = &r.shared;
                        (sh.overrun_bytes.load(Ordering::SeqCst), sh.breaks.load(Ordering::SeqCst), sh.lost_bytes.load(Ordering::SeqCst), sh.drops())
                    });
                    let tail = if overrun != self.published_overrun || lost != 0 { Self::uncertain() } else { tail };
                    self.halt();
                    self.phase = Phase::Done;
                    let last = self.seq;
                    self.seq += 1;
                    let ev = self.evidence(overrun, breaks, drops);
                    let p = self.packet(Record::End { last_committed_seq: last, tail }, None, &ev, Extensions::NONE);
                    return framed(&mut self.frame, &p).map(Poll::Packet);
                }
                Phase::Raw if self.data.len() - self.at >= 2 || (self.at < self.data.len() && self.parked.is_some()) => {
                    if let Some(reason) = self.clock_pending.take() {
                        (self.epoch, self.seq) = (self.epoch + 1, self.seq + 1);
                        return Ok(Poll::Packet(self.packet(Record::Clock { wrap_bits: WRAP_BITS, reason }, None, &[], Extensions::NONE)));
                    }
                    let start = self.at;
                    let (ticks, used) = if self.data.len() - start == 1 {
                        (None, 1)
                    } else {
                        let chunk = std::mem::take(&mut self.data);
                        let got = self.ticks(&chunk[start..(start + ROOM).min(chunk.len())]);
                        self.data = chunk;
                        got
                    };
                    if used == 0 {
                        continue;
                    }
                    let end = start + used;
                    self.at = end;
                    let (overrun, breaks, drops) = self.tags;
                    let at = self.offset;
                    self.offset += (end - start) as u64;
                    self.published += (end - start) as u64;
                    self.seq += 1;
                    if end == self.data.len() {
                        self.mark.published(self.seq);
                    }
                    self.ev = self.evidence(overrun, breaks, drops);
                    self.ext = Extensions::source_offset(at);
                    let extensions = Extensions::wire(&self.ext).expect("one source-offset extension");
                    return Ok(Poll::Packet(self.packet(Record::RawPacket(&self.data[start..end]), ticks, &self.ev, extensions)));
                }
                Phase::Raw => {
                    if self.stopping && self.stop.is_none() && !self.halted {
                        self.begin_stop();
                    }
                    self.teardown_events(None);
                    let now = Instant::now();
                    if let Some(s) = self.stop.as_mut().filter(|s| !s.cancelled && now >= s.drain_until) {
                        s.cancelled = true;
                        if let Some(r) = &self.run {
                            r.shared.cancel.store(true, Ordering::SeqCst);
                        }
                    }
                    let until = match &self.stop {
                        Some(s) if !s.cancelled => deadline.min(s.drain_until).min(now + POLL).max(now),
                        Some(_) => deadline.min(now + POLL).max(now),
                        None => deadline.max(now),
                    };
                    let got = match (self.parked.take(), self.run.as_ref().and_then(|r| r.rx.as_ref())) {
                        (Some(got), _) => got,
                        (None, Some(rx)) => rx.recv_timeout(until.saturating_duration_since(now)),
                        (None, None) => Err(RecvTimeoutError::Disconnected),
                    };
                    let odd = self.at < self.data.len();
                    let joins = matches!(&got, Ok(Item::Data { breaks, .. }) if *breaks == self.published_breaks);
                    if odd && !joins && !matches!(got, Err(RecvTimeoutError::Timeout)) {
                        self.parked = Some(got);
                        continue;
                    }
                    match got {
                        Ok(Item::Data { bytes, overrun_bytes, breaks, drops }) => {
                            if let Some(r) = &self.run {
                                r.shared.queued.fetch_sub(bytes.len() as u64, Ordering::SeqCst);
                            }
                            if breaks != self.published_breaks {
                                (self.high, self.clock_pending) = (None, Some(ClockReason::Unknown));
                            }
                            let bytes = if odd {
                                let mut whole = Vec::with_capacity(bytes.len() + 1);
                                whole.push(self.data[self.at]);
                                whole.extend_from_slice(&bytes);
                                whole
                            } else {
                                bytes
                            };
                            let old = std::mem::replace(&mut self.data, bytes);
                            if let Some(r) = &self.run {
                                r.shared.recycle(old);
                            }
                            (self.at, self.tags) = (0, (overrun_bytes, breaks, drops));
                            (self.published_overrun, self.published_breaks) = (overrun_bytes, breaks);
                        }
                        Ok(Item::Finished { quiet, unresolved }) => {
                            self.join_reader();
                            self.unresolved(unresolved);
                            let tail = if quiet { Tail::Complete } else { Self::uncertain() };
                            self.phase = if self.stop.is_some() { Phase::Halting(tail) } else { Phase::End(Self::uncertain()) };
                        }
                        Ok(Item::Lost(e, unresolved)) => {
                            self.join_reader();
                            self.unresolved(unresolved);
                            self.after_error(e.to_string(), device::lost(&e));
                        }
                        Err(RecvTimeoutError::Disconnected) => {
                            self.after_error("the USB reader thread ended".into(), false);
                        }
                        Err(RecvTimeoutError::Timeout) => {
                            if Instant::now() >= deadline {
                                return Ok(Poll::Pending);
                            }
                        }
                    }
                }
            }
        }
    }

    fn control(&self) -> Arc<dyn Control> {
        Arc::new(NoControl)
    }

    fn stop(&mut self) {
        self.stopping = true;
    }

    fn restart(&mut self) -> io::Result<()> {
        self.halt();
        if let Some(mut r) = self.run.take() {
            r.end();
        }
        self.o.boot = BootId(self.o.boot.0.wrapping_add(1));
        (self.phase, self.seq, self.offset, self.high, self.parked) = (Phase::Clock, 0, 0, None, None);
        (self.epoch, self.clock_pending) = (1, None);
        (self.data, self.at) = (Vec::new(), 0);
        (self.stopping, self.stop, self.cut, self.lost, self.gone) = (false, None, None, None, false);
        (self.published_overrun, self.published_breaks, self.published) = (0, 0, 0);
        self.teardown_errors.clear();
        self.opening = ClockReason::Restart;
        self.start()
    }
}

impl<L: Link + 'static> Drop for Imx636<L> {
    fn drop(&mut self) {
        self.halt();
    }
}
