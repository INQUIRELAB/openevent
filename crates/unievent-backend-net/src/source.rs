//! [`NetSource`]: a contract backend fed by a socket. A reader thread owns the socket and hands whole frames to the
//! polling thread through a bounded queue; the poll orders them, counts gaps, and publishes each payload as one
//! RawPacket carrying every counter's cumulative reading.

use crate::wire::{aestream_events, count_events, AeEvent, Gap, Header, Order, OrderStats, HEADER, MAX_PAYLOAD};
use std::collections::VecDeque;
use std::io::{self, Read};
use std::net::{SocketAddr, TcpListener, UdpSocket};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, SyncSender, TrySendError};
use std::sync::Arc;
use std::time::{Duration, Instant};
use unievent_backend::{framed, Backend, Control, NoControl, Poll};
use unievent_contract::{
    cause, Acquisition, BackendContract, Boundary, ClockContract, Counter, Coverage, Evidence, Extensions, Identity, Integrity,
    Observation, Packet, Preservation, Record, Resources, StreamTail as Tail,
};
use unievent_core::{BootId, ClockEpochId, ConfigEpochId, ConfigRef, Geometry, StreamId, Unit};
use unievent_evt::EvtFormat;

/// Packets missing from the sender's sequence numbers. Ids 1 and 2 match the GenX320 backend's sequence-gap and
/// time-base-break counters, which viewers read by id.
pub const GAP_PACKETS: u16 = 1;
/// Events in those packets, from the sender's event offsets: exact.
pub const GAP_EVENTS: u16 = 3;
/// Packets after which the decoder's state was lost (one per gap): clear it before this packet's bytes.
pub const BREAKS: u16 = 2;
/// Frames refused unread: bad magic, version or format, truncated, trailing bytes.
pub const MALFORMED: u16 = 4;
/// Frames that arrived after their seq was delivered or counted lost.
pub const STALE: u16 = 5;
/// AEStream events whose timestamp stepped back, published at the latest time seen (the wire carries no order).
pub const RAISED: u16 = 6;
/// Message events with a sub-microsecond part, published at the microsecond below (ROS 2 times are nanoseconds).
pub const FLOORED: u16 = 7;
pub const INCONSISTENT: u16 = 8;
/// Frames from a new sender epoch before the old epoch's end packet: the sender restarted, the stream ends uncertain there.
pub const RESTARTED: u16 = 9;
/// One reading slot per counter id, 0 included: size per-counter arrays with it.
pub const COUNTER_SLOTS: usize = RESTARTED as usize + 1;

const COUNTERS: [Counter<'static>; 9] = [
    Counter { id: GAP_PACKETS, cause: cause::SEQUENCE_GAP, name: "packets missing from the sender's sequence numbers", unit: Unit::Packets, bits: 64, saturates: false },
    Counter { id: BREAKS, cause: cause::DISCONTINUITY, name: "packets published after a sequence gap: a subscriber clears its decoder's time base before the bytes of the packet whose reading rises", unit: Unit::Packets, bits: 64, saturates: false },
    Counter { id: GAP_EVENTS, cause: cause::SEQUENCE_GAP, name: "events in the packets missing from the sender's sequence numbers, from its event offsets", unit: Unit::Events, bits: 64, saturates: false },
    Counter { id: MALFORMED, cause: cause::LOCAL, name: "frames refused unread (bad magic, version, format or length, truncated, trailing bytes)", unit: Unit::Packets, bits: 64, saturates: false },
    Counter { id: STALE, cause: cause::LOCAL + 1, name: "frames that arrived after their seq was published or counted lost; not published", unit: Unit::Packets, bits: 64, saturates: false },
    Counter { id: RAISED, cause: cause::LOCAL + 2, name: "AEStream events whose timestamp stepped back, published at the latest time seen", unit: Unit::Events, bits: 64, saturates: false },
    Counter { id: FLOORED, cause: cause::LOCAL + 3, name: "message events with a sub-microsecond time, published at the microsecond below", unit: Unit::Events, bits: 64, saturates: false },
    Counter { id: INCONSISTENT, cause: cause::LOCAL + 4, name: "packets whose header offsets contradict the packets before them, or whose payload decodes to a different event count than its header; the gaps from the first one on are not exact", unit: Unit::Packets, bits: 64, saturates: false },
    Counter { id: RESTARTED, cause: cause::LOCAL + 5, name: "frames from a new sender epoch before the old epoch's end packet; the stream ends at the first one with an uncertain tail", unit: Unit::Packets, bits: 64, saturates: false },
];

/// Decodes one message datagram into events `(x, y, polarity, nanoseconds)`; an error refuses the whole message.
pub type MessageDecoder = fn(&[u8], &mut Vec<(u16, u16, u8, i64)>) -> Result<(), String>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Transport {
    Udp,
    Tcp,
}

#[derive(Clone, Copy, Debug)]
pub enum Wire {
    /// Our sequenced framing of EVT words in the declared format.
    Ours(EvtFormat),
    /// AEStream's UDP word format, re-encoded as EVT 2.1 at the receiver. Loss is invisible on this wire.
    AeStream,
    /// One serialized message per UDP datagram (a ROS 2 event array), decoded by the given function and re-encoded
    /// as EVT 2.1. Messages carry no sequence number: loss is invisible on this wire.
    Messages(&'static str, MessageDecoder),
}

/// A receiver stall planted for a test: the reader thread stops reading the socket once, at `at` after the boot,
/// for `len`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stall {
    pub at: Duration,
    pub len: Duration,
}

#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub stream: StreamId,
    pub boot: BootId,
    pub transport: Transport,
    pub bind: SocketAddr,
    pub wire: Wire,
    pub geometry: Geometry,
    /// Packets held to put reordered datagrams back in order; 0 on TCP.
    pub reorder: usize,
    /// Frames the reader thread queues for the poll. A full queue blocks a TCP reader (the sender sees backpressure)
    /// and drops a UDP datagram (counted as a sequence gap).
    pub queue: usize,
    pub end_drain: Duration,
    pub stall: Option<Stall>,
}

impl Options {
    pub fn new(transport: Transport, bind: SocketAddr, wire: Wire) -> Self {
        Options {
            stream: StreamId(1),
            boot: BootId(1),
            transport,
            bind,
            wire,
            geometry: Geometry::new(320, 320),
            reorder: if transport == Transport::Udp { 64 } else { 0 },
            queue: 1024,
            end_drain: Duration::from_millis(500),
            stall: None,
        }
    }

    pub fn buffer_bytes(&self) -> usize {
        (self.queue.max(1) + self.reorder + 1) * FRAME_BYTES
    }
}

pub const FRAME_BYTES: usize = 65_536;

/// Largest published packet: a [`MAX_PAYLOAD`] payload with the contract header, offset extension and CRC.
pub const MAX_PACKET: u32 = 1 << 16;

enum Msg {
    Frame(Vec<u8>),
    Malformed,
    Closed(Option<io::Error>),
}

enum Phase {
    Clock,
    Run,
    End(Tail),
    Done,
    Failed,
}

/// What the reader thread and the poll counted, for a report.
#[derive(Clone, Copy, Debug, Default)]
pub struct NetStats {
    pub order: OrderStats,
    pub malformed: u64,
    pub queue_drops: u64,
    pub raised: u64,
    pub floored: u64,
    pub end_seen: bool,
    pub stalled: bool,
}

pub struct NetSource {
    o: Options,
    decl: BackendContract<'static>,
    digest: u64,
    local: SocketAddr,
    socket: Option<Sock>,
    rx: Option<Receiver<Msg>>,
    quit: Arc<AtomicBool>,
    queue_drops: Arc<AtomicU64>,
    stalled: Arc<AtomicBool>,
    reader: Option<std::thread::JoinHandle<()>>,
    order: Order,
    ready: VecDeque<(Header, Vec<u8>, Option<Gap>)>,
    phase: Phase,
    seq: u64,
    malformed: u64,
    raised: u64,
    floored: u64,
    breaks: u64,
    gap_packets: u64,
    gap_events: u64,
    end_seen: bool,
    end_at: Option<Instant>,
    stopping: bool,
    payload: Vec<u8>,
    frame: Vec<u8>,
    evid: [Evidence; COUNTERS.len()],
    epoch: Option<u64>,
    restarted: u64,
    miscounted: u64,
    ae: AeState,
}

enum Sock {
    Udp(UdpSocket),
    Tcp(TcpListener),
}

#[derive(Default)]
struct AeState {
    t0: Option<Instant>,
    last: u64,
    high: Option<u64>,
    epoch: u64,
    prev_raw: Option<u32>,
    seq: u64,
    events: u64,
}

impl NetSource {
    /// Binds the socket now (so a sender can connect before the first poll); reading starts at the first poll.
    pub fn bind(o: Options) -> io::Result<Self> {
        let (socket, local) = match o.transport {
            Transport::Udp => {
                let s = UdpSocket::bind(o.bind)?;
                let a = s.local_addr()?;
                (Sock::Udp(s), a)
            }
            Transport::Tcp => {
                let s = TcpListener::bind(o.bind)?;
                let a = s.local_addr()?;
                (Sock::Tcp(s), a)
            }
        };
        let format = match o.wire {
            Wire::Ours(f) => f,
            Wire::AeStream | Wire::Messages(..) => EvtFormat::Evt21,
        };
        let decl = BackendContract {
            identity: Identity { stream: o.stream, boot: o.boot, sensor: "network", serial: None, versions: &[] },
            acquisition: Acquisition {
                boundary: Boundary::ReceiverFrames,
                format: format.header_name(),
                preservation: if matches!(o.wire, Wire::Ours(_)) { Preservation::ByteExact } else { Preservation::Derived },
                aux: &[],
            },
            observation: Observation {
                counters: &COUNTERS,
                blind_spots: if !matches!(o.wire, Wire::Ours(_)) {
                    &["datagrams of this wire carry no sequence number: those lost on the network are not counted", "losses before the sender framed the events"]
                } else {
                    &["losses before the sender framed the events", "packets after the last one received when the stream ends without its end packet"]
                },
            },
            clock: ClockContract { tick_hz: 1_000_000, epochs: &["stream start"], lateness: None, host_stamps: None },
            configuration: &[],
            resources: Resources {
                max_rate: None,
                scratch: &[],
                bus: if o.transport == Transport::Udp { "udp" } else { "tcp" },
                memory: "the reader thread queues at most `queue` frames; each published packet is encoded into one frame buffer",
                max_packet: MAX_PACKET,
            },
            integrity: Integrity { raw: Coverage::Packet, decoded: Coverage::Packet },
        };
        let evid = core::array::from_fn(|i| Evidence { counter: COUNTERS[i].id, cause: COUNTERS[i].cause, unit: COUNTERS[i].unit, value: Some(0), saturated: false, wrapped: false });
        Ok(NetSource {
            o,
            digest: decl.digest(),
            decl,
            local,
            socket: Some(socket),
            rx: None,
            quit: Arc::new(AtomicBool::new(false)),
            queue_drops: Arc::new(AtomicU64::new(0)),
            stalled: Arc::new(AtomicBool::new(false)),
            reader: None,
            order: Order::new(o.reorder),
            ready: VecDeque::new(),
            phase: Phase::Clock,
            seq: 1,
            malformed: 0,
            raised: 0,
            floored: 0,
            breaks: 0,
            gap_packets: 0,
            gap_events: 0,
            end_seen: false,
            end_at: None,
            stopping: false,
            payload: Vec::new(),
            frame: Vec::new(),
            evid,
            epoch: None,
            restarted: 0,
            miscounted: 0,
            ae: AeState::default(),
        })
    }

    pub fn local_addr(&self) -> SocketAddr {
        self.local
    }

    pub fn loss_observable(&self) -> bool {
        matches!(self.o.wire, Wire::Ours(_))
    }

    pub fn stats(&self) -> NetStats {
        NetStats {
            order: self.order.stats,
            malformed: self.malformed,
            queue_drops: self.queue_drops.load(Ordering::Relaxed),
            raised: self.raised,
            floored: self.floored,
            end_seen: self.end_seen,
            stalled: self.stalled.load(Ordering::Relaxed),
        }
    }

    fn start_reader(&mut self) -> io::Result<()> {
        let socket = match self.socket.take() {
            Some(s) => s,
            None => return Ok(()),
        };
        let (tx, rx) = mpsc::sync_channel(self.o.queue.max(1));
        self.rx = Some(rx);
        let (quit, drops, stalled, stall) = (self.quit.clone(), self.queue_drops.clone(), self.stalled.clone(), self.o.stall);
        let t0 = Instant::now();
        let handle = std::thread::Builder::new().name("event-vision-sdk-net-reader".into()).spawn(move || {
            let mut stall_at = stall;
            let mut maybe_stall = || {
                if let Some(s) = stall_at.filter(|s| t0.elapsed() >= s.at) {
                    stall_at = None;
                    stalled.store(true, Ordering::Relaxed);
                    std::thread::sleep(s.len);
                }
            };
            match socket {
                Sock::Udp(s) => udp_reader(s, tx, quit, drops, &mut maybe_stall),
                Sock::Tcp(l) => tcp_reader(l, tx, quit, &mut maybe_stall),
            }
        })?;
        self.reader = Some(handle);
        Ok(())
    }

    fn take(&mut self, msg: Msg) {
        match msg {
            Msg::Frame(b) => match self.o.wire {
                Wire::Ours(f) => match Header::datagram(&b) {
                    Ok((h, _)) if h.format != f => self.malformed += 1,
                    Ok((h, _)) if self.epoch.is_some_and(|e| e != h.epoch) => self.restarted += 1,
                    Ok((h, _)) => {
                        self.epoch = Some(h.epoch);
                        let mut out = Vec::new();
                        let mut b = b;
                        b.drain(..HEADER);
                        if h.end {
                            self.end_at.get_or_insert_with(Instant::now);
                        }
                        self.order.push(h, b, &mut out);
                        self.ready.extend(out);
                    }
                    Err(_) => self.malformed += 1,
                },
                Wire::AeStream => self.aestream(&b),
                Wire::Messages(_, decode) => {
                    let mut ev = Vec::new();
                    match decode(&b, &mut ev) {
                        Ok(()) => {
                            let ev: Vec<(u16, u16, u8, Option<u64>)> = ev.into_iter().map(|(x, y, p, t)| {
                                if t % 1000 != 0 {
                                    self.floored += 1;
                                }
                                (x, y, p, Some(t.max(0) as u64 / 1000))
                            }).collect();
                            self.publish_events(&ev);
                        }
                        Err(_) => self.malformed += 1,
                    }
                }
            },
            Msg::Malformed => self.malformed += 1,
            Msg::Closed(_) => {}
        }
    }

    /// One AEStream datagram as EVT 2.1 words, published with our own seq so it flows through the same path.
    fn aestream(&mut self, b: &[u8]) {
        let mut ev: Vec<AeEvent> = Vec::new();
        if aestream_events(b, &mut ev) != 0 {
            self.malformed += 1;
        }
        let mut wraps = Vec::with_capacity(ev.len());
        for e in &ev {
            let t = e.t.map(|raw| {
                if self.ae.prev_raw.is_some_and(|p| raw < p && p - raw > 1 << 31) {
                    self.ae.epoch += 1 << 32;
                }
                self.ae.prev_raw = Some(raw);
                self.ae.epoch + u64::from(raw)
            });
            wraps.push((e.x, e.y, e.p, t));
        }
        self.publish_events(&wraps);
    }

    /// Events as EVT 2.1 words in one packet, our own seq; an event without a time takes the arrival time.
    fn publish_events(&mut self, ev: &[(u16, u16, u8, Option<u64>)]) {
        let now = {
            let t0 = *self.ae.t0.get_or_insert_with(Instant::now);
            t0.elapsed().as_micros() as u64
        };
        let mut words: Vec<u8> = Vec::with_capacity(ev.len() * 8 + 8);
        let mut n = 0u32;
        for &(x, y, p, t) in ev {
            let e = AeEvent { x, y, p, t: None };
            let t = t.unwrap_or(now);
            let t = if t < self.ae.last {
                self.raised += 1;
                self.ae.last
            } else {
                t
            };
            self.ae.last = t;
            if e.x >= self.o.geometry.width || e.y >= self.o.geometry.height {
                self.malformed += 1;
                continue;
            }
            if words.len() + 16 > MAX_PAYLOAD {
                self.publish_words(std::mem::take(&mut words), n);
                n = 0;
            }
            let high = t >> 6;
            if self.ae.high != Some(high) || words.is_empty() {
                words.extend_from_slice(&((8u64 << 60) | ((high & 0x0fff_ffff) << 32)).to_le_bytes());
                self.ae.high = Some(high);
            }
            let x0 = e.x & !31;
            let w = (u64::from(e.p) << 60) | ((t & 63) << 54) | (u64::from(x0) << 43) | (u64::from(e.y) << 32) | (1u64 << (e.x - x0));
            words.extend_from_slice(&w.to_le_bytes());
            n += 1;
        }
        self.publish_words(words, n);
    }

    fn publish_words(&mut self, words: Vec<u8>, n: u32) {
        if words.is_empty() {
            return;
        }
        let h = Header { format: EvtFormat::Evt21, end: false, epoch: 0, seq: self.ae.seq, first_event: self.ae.events, events: n, len: words.len() as u32 };
        self.ae.seq += 1;
        self.ae.events += u64::from(n);
        let mut out = Vec::new();
        self.order.push(h, words, &mut out);
        self.ready.extend(out);
    }

    fn packet<'p>(&self, record: Record<'p>, evidence: &'p [Evidence]) -> Packet<'p> {
        Packet {
            stream: self.o.stream,
            boot: self.o.boot,
            contract: self.digest,
            seq: self.seq,
            clock_epoch: ClockEpochId(1),
            tick_hz: 1_000_000,
            ticks: None,
            config: ConfigRef::Transition(ConfigEpochId(0)),
            coverage: Coverage::Packet,
            evidence: evidence.into(),
            extensions: Extensions::NONE,
            record,
        }
    }

    fn readings(&mut self) {
        let s = self.order.stats;
        let v = [self.gap_packets, self.breaks, self.gap_events, self.malformed, s.stale, self.raised, self.floored, s.inconsistent + self.miscounted, self.restarted];
        for (e, v) in self.evid.iter_mut().zip(v) {
            e.value = Some(v);
        }
    }

    fn end_tail(&self) -> Tail {
        if self.end_seen && self.order.held() == 0 && self.restarted == 0 {
            Tail::Complete
        } else {
            Tail::Uncertain(unievent_core::count::Count::at_least(Unit::Events, 0))
        }
    }
}

fn udp_reader(s: UdpSocket, tx: SyncSender<Msg>, quit: Arc<AtomicBool>, drops: Arc<AtomicU64>, stall: &mut dyn FnMut()) {
    let _ = s.set_read_timeout(Some(Duration::from_millis(50)));
    let mut buf = vec![0u8; 65_536];
    while !quit.load(Ordering::Relaxed) {
        stall();
        match s.recv(&mut buf) {
            Ok(n) => match tx.try_send(Msg::Frame(buf[..n].to_vec())) {
                Ok(()) => {}
                Err(TrySendError::Full(_)) => {
                    drops.fetch_add(1, Ordering::Relaxed);
                }
                Err(TrySendError::Disconnected(_)) => return,
            },
            Err(e) if matches!(e.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut | io::ErrorKind::Interrupted) => {}
            Err(e) => {
                let _ = tx.send(Msg::Closed(Some(e)));
                return;
            }
        }
    }
}

fn tcp_reader(l: TcpListener, tx: SyncSender<Msg>, quit: Arc<AtomicBool>, stall: &mut dyn FnMut()) {
    let _ = l.set_nonblocking(true);
    let mut c = loop {
        if quit.load(Ordering::Relaxed) {
            return;
        }
        match l.accept() {
            Ok((c, _)) => break c,
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => std::thread::sleep(Duration::from_millis(10)),
            Err(e) => {
                let _ = tx.send(Msg::Closed(Some(e)));
                return;
            }
        }
    };
    let _ = c.set_nonblocking(false);
    let _ = c.set_read_timeout(Some(Duration::from_millis(50)));
    let mut head = [0u8; HEADER];
    loop {
        stall();
        match read_full(&mut c, &mut head, &quit) {
            Ok(true) => {}
            Ok(false) => {
                let _ = tx.send(Msg::Closed(None));
                return;
            }
            Err(e) => {
                let _ = tx.send(Msg::Closed(Some(e)));
                return;
            }
        }
        let h = match Header::parse(&head) {
            Ok(h) => h,
            Err(e) => {
                let _ = tx.send(Msg::Malformed);
                let _ = tx.send(Msg::Closed(Some(io::Error::new(io::ErrorKind::InvalidData, format!("framing lost: {e:?}")))));
                return;
            }
        };
        let mut frame = vec![0u8; HEADER + h.len as usize];
        frame[..HEADER].copy_from_slice(&head);
        match read_full(&mut c, &mut frame[HEADER..], &quit) {
            Ok(true) => {}
            Ok(false) => {
                let _ = tx.send(Msg::Malformed);
                let _ = tx.send(Msg::Closed(None));
                return;
            }
            Err(e) => {
                let _ = tx.send(Msg::Closed(Some(e)));
                return;
            }
        }
        if tx.send(Msg::Frame(frame)).is_err() {
            return;
        }
    }
}

/// Fills `buf`; false at a clean end of stream before its first byte, an error on one inside it.
fn read_full(c: &mut std::net::TcpStream, buf: &mut [u8], quit: &AtomicBool) -> io::Result<bool> {
    let mut at = 0;
    while at < buf.len() {
        if quit.load(Ordering::Relaxed) {
            return Err(io::Error::new(io::ErrorKind::Interrupted, "source stopped"));
        }
        match c.read(&mut buf[at..]) {
            Ok(0) if at == 0 => return Ok(false),
            Ok(0) => return Err(io::Error::new(io::ErrorKind::UnexpectedEof, format!("stream cut {at} bytes into a {}-byte read", buf.len()))),
            Ok(n) => at += n,
            Err(e) if matches!(e.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut | io::ErrorKind::Interrupted) => {}
            Err(e) => return Err(e),
        }
    }
    Ok(true)
}

impl Backend<'static> for NetSource {
    fn contract(&self) -> BackendContract<'static> {
        self.decl
    }

    fn poll(&mut self, deadline: Instant) -> io::Result<Poll<'_>> {
        let record_end = |s: &mut Self| {
            let tail = s.end_tail();
            s.phase = Phase::End(tail);
        };
        loop {
            match self.phase {
                Phase::Done => return Ok(Poll::Ended),
                Phase::Failed => return Err(io::Error::new(io::ErrorKind::BrokenPipe, "the network source failed; restart it")),
                Phase::Clock => {
                    if let Err(e) = self.start_reader() {
                        self.phase = Phase::Failed;
                        return Err(e);
                    }
                    self.phase = Phase::Run;
                    self.seq += 1;
                    let wrap_bits = match self.o.wire {
                        Wire::Ours(EvtFormat::Evt3) => 24,
                        _ => 34,
                    };
                    let p = Packet { seq: self.seq - 1, ..self.packet(Record::Clock { wrap_bits, reason: unievent_contract::ClockReason::Declared }, &[]) };
                    return Ok(Poll::Packet(p));
                }
                Phase::End(tail) => {
                    self.phase = Phase::Done;
                    self.quit.store(true, Ordering::Relaxed);
                    let last = self.seq - 1;
                    self.seq += 1;
                    self.readings();
                    let p = Packet { seq: self.seq - 1, ..self.packet(Record::End { last_committed_seq: last, tail }, &self.evid) };
                    return Ok(Poll::Packet(p));
                }
                Phase::Run => {}
            }
            if let Some((h, payload, gap)) = self.ready.pop_front() {
                if let Some(g) = gap {
                    self.breaks += 1;
                    self.gap_packets += g.packets;
                    self.gap_events += g.events;
                }
                if h.end {
                    self.end_seen = true;
                    continue;
                }
                if let Wire::Ours(f) = self.o.wire {
                    if count_events(f, Some(self.o.geometry), &payload) != u64::from(h.events) {
                        self.miscounted += 1;
                    }
                }
                self.readings();
                self.payload = payload;
                self.seq += 1;
                let p = Packet { seq: self.seq - 1, ..self.packet(Record::RawPacket(&self.payload), &self.evid) };
                let p = framed(&mut self.frame, &p);
                return p.map(Poll::Packet);
            }
            if self.order.stats.exhausted {
                self.phase = Phase::Failed;
                self.quit.store(true, Ordering::Relaxed);
                return Err(io::Error::new(io::ErrorKind::InvalidData, "the sender's sequence number or event offset reached 2^64: the stream cannot continue exactly"));
            }
            if self.stopping {
                if let Some(rx) = self.rx.take() {
                    self.quit.store(true, Ordering::Relaxed);
                    loop {
                        let done = self.reader.as_ref().is_none_or(|h| h.is_finished());
                        while let Ok(m) = rx.try_recv() {
                            if matches!(m, Msg::Frame(_) | Msg::Malformed) {
                                self.take(m);
                            }
                        }
                        if done {
                            break;
                        }
                        std::thread::sleep(Duration::from_millis(1));
                    }
                    continue;
                }
            }
            if self.stopping || self.end_seen || self.restarted > 0 {
                let mut out = Vec::new();
                self.order.flush(&mut out);
                if out.is_empty() {
                    record_end(self);
                } else {
                    self.ready.extend(out);
                }
                continue;
            }
            let drain_until = self.end_at.map(|t| t + self.o.end_drain);
            if drain_until.is_some_and(|t| Instant::now() >= t) {
                let mut out = Vec::new();
                self.order.flush(&mut out);
                self.ready.extend(out);
                self.end_at = None;
                continue;
            }
            let Some(rx) = self.rx.as_ref() else {
                record_end(self);
                continue;
            };
            let wait = drain_until.map_or(deadline, |t| t.min(deadline)).saturating_duration_since(Instant::now());
            match rx.recv_timeout(wait) {
                Ok(Msg::Closed(None)) | Err(RecvTimeoutError::Disconnected) => {
                    let mut out = Vec::new();
                    self.order.flush(&mut out);
                    self.ready.extend(out);
                    self.rx = None;
                }
                Ok(Msg::Closed(Some(e))) => {
                    self.phase = Phase::Failed;
                    self.quit.store(true, Ordering::Relaxed);
                    return Err(e);
                }
                Ok(m) => self.take(m),
                Err(RecvTimeoutError::Timeout) if drain_until.is_some_and(|t| Instant::now() >= t) => {}
                Err(RecvTimeoutError::Timeout) => return Ok(Poll::Pending),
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
        Err(io::Error::new(io::ErrorKind::Unsupported, "a network source binds its socket once; open a new one"))
    }
}

impl Drop for NetSource {
    fn drop(&mut self) {
        self.quit.store(true, Ordering::Relaxed);
        self.rx = None;
        if let Some(h) = self.reader.take() {
            let _ = h.join();
        }
    }
}

const _: () = assert!(MAX_PAYLOAD + 128 <= MAX_PACKET as usize);
