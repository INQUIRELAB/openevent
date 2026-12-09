//! The sender: a block of sensor words cut into self-contained packets, streamed at a set event rate, looped with
//! its time shifted so the stream's time keeps rising. A full queue drops whole packets, still numbered.

use crate::source::{Transport, MAX_PACKET};
use crate::wire::{count_events, shift_time, split, Header, MAX_PAYLOAD};
use std::io::{self, Write};
use std::net::{SocketAddr, TcpStream, UdpSocket};
use std::sync::mpsc::{self, TrySendError};
use std::time::{Duration, Instant};
use unievent_core::{ClockEpoch, Geometry, Sink, Timestamp};
use unievent_evt::{AnyDecoder, Decoder, EvtFormat, TimeBase, WordOrder};
use unievent_stream::EventBatch;

/// Packets ready to send, each with its event count, and the sensor time one pass covers.
pub struct Block {
    pub format: EvtFormat,
    pub packets: Vec<(Vec<u8>, u32)>,
    pub span_us: u64,
    /// Bytes at the end that are not a whole word: not sent.
    pub partial: usize,
}

impl Block {
    pub fn events(&self) -> u64 {
        self.packets.iter().map(|p| u64::from(p.1)).sum()
    }

    /// Cuts native-order words into packets of at most `cap` payload bytes and counts each one's events.
    pub fn from_words(format: EvtFormat, geometry: Option<Geometry>, bytes: &[u8], cap: usize) -> Block {
        let (chunks, partial) = split(format, bytes, cap.min(MAX_PAYLOAD));
        let packets: Vec<(Vec<u8>, u32)> = chunks.into_iter().map(|c| {
            let n = count_events(format, geometry, &c) as u32;
            (c, n)
        }).collect();
        let mut top = Top(0);
        AnyDecoder::new(format, geometry, WordOrder::Native, TimeBase::Absolute).decode(bytes, &mut top);
        let unit = if format == EvtFormat::Evt3 { 4096 } else { 64 };
        Block { format, packets, span_us: (top.0 + 1).div_ceil(unit) * unit, partial }
    }

    /// `events` generated events over `span_us` (a multiple of 4096) on a 320x320 sensor, seeded: groups of eight
    /// neighbouring pixels of one row firing together at one tick and polarity, as an edge crossing does.
    pub fn synthetic(events: u64, span_us: u64, seed: u64) -> io::Result<Block> {
        let bad = |e: String| io::Error::new(io::ErrorKind::InvalidInput, e);
        if span_us == 0 || span_us % 4096 != 0 {
            return Err(bad(format!("span {span_us} us is not a positive multiple of 4096")));
        }
        let mut rng = seed | 1;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        let groups = events.div_ceil(8);
        let mut g: Vec<(u64, u16, u16, u8)> = (0..groups).map(|_| {
            let r = next();
            ((r >> 40) % span_us, ((r >> 8) % 320) as u16, (((r >> 20) % 10) * 32) as u16 + (((r >> 30) % 3) * 8) as u16, (r & 1) as u8)
        }).collect();
        g.sort_unstable();
        let (mut xs, mut ys, mut ts, mut ps) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let mut left = events;
        for (t, y, x0, p) in g {
            for i in 0..left.min(8) as u16 {
                xs.push(x0 + i);
                ys.push(y);
                ts.push(t as i64);
                ps.push(p);
            }
            left = left.saturating_sub(8);
        }
        let batch = EventBatch::from_columns(xs, ys, ts, ps, Geometry::new(320, 320)).map_err(|e| bad(format!("{e:?}")))?;
        let words = unievent_evt::encode::encode_evt21(&batch.as_slice(), WordOrder::Native).map_err(|e| bad(format!("{e:?}")))?;
        let mut b = Block::from_words(EvtFormat::Evt21, Some(Geometry::new(320, 320)), &words, MAX_PAYLOAD);
        b.span_us = span_us;
        Ok(b)
    }
}

struct Top(u64);

impl Sink for Top {
    fn cd_vector(&mut self, _x0: u16, _y: u16, _p: u8, t: Timestamp, _mask: u32) {
        self.0 = self.0.max(t as u64);
    }
    fn trigger(&mut self, t: Timestamp, _id: u8, _value: bool) {
        self.0 = self.0.max(t as u64);
    }
    fn others(&mut self, _: Timestamp, _: u16, _: u32) {}
    fn clock_epoch(&mut self, _: ClockEpoch, _: i64) {}
    fn flush(&mut self) {}
}

#[derive(Clone, Copy, Debug)]
pub struct SendOptions {
    pub to: SocketAddr,
    pub transport: Transport,
    /// Events per second; 0 sends as fast as the link takes them.
    pub rate: f64,
    /// Stop after this long (or after one pass when `looped` is false).
    pub secs: f64,
    pub looped: bool,
    /// Packets queued for the socket before the sender drops.
    pub queue: usize,
    /// Drop exactly these seqs (a test plant of network loss).
    pub drop_seqs: (u64, u64),
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SendReport {
    /// Packets numbered, sent or dropped, the end packet excluded.
    pub packets: u64,
    pub events: u64,
    pub dropped_packets: u64,
    pub dropped_events: u64,
    pub end_sent: bool,
    pub micros: u64,
    pub unsent_tail_bytes: u64,
    pub pass_events: u64,
    pub stopped_mid_pass: bool,
}

impl SendReport {
    pub fn to_json(&self) -> String {
        format!(
            "{{\"packets\":{},\"events\":{},\"dropped_packets\":{},\"dropped_events\":{},\"sent_packets\":{},\"sent_events\":{},\"end_sent\":{},\"secs\":{:.3},\"unsent_tail_bytes\":{},\"pass_events\":{},\"stopped_mid_pass\":{}}}",
            self.packets, self.events, self.dropped_packets, self.dropped_events, self.packets - self.dropped_packets,
            self.events - self.dropped_events, self.end_sent, self.micros as f64 / 1e6, self.unsent_tail_bytes, self.pass_events, self.stopped_mid_pass
        )
    }
}

enum Link {
    Tcp(TcpStream),
    Udp(UdpSocket, SocketAddr),
}

impl Link {
    fn open(o: &SendOptions) -> io::Result<Link> {
        match o.transport {
            Transport::Tcp => {
                let until = Instant::now() + Duration::from_secs(30);
                loop {
                    match TcpStream::connect(o.to) {
                        Ok(s) => {
                            s.set_nodelay(true)?;
                            return Ok(Link::Tcp(s));
                        }
                        Err(e) if Instant::now() < until => {
                            let _ = e;
                            std::thread::sleep(Duration::from_millis(100));
                        }
                        Err(e) => return Err(e),
                    }
                }
            }
            Transport::Udp => {
                let local: SocketAddr = if o.to.is_ipv4() { "0.0.0.0:0".parse().unwrap() } else { "[::]:0".parse().unwrap() };
                Ok(Link::Udp(bind_udp(local)?, o.to))
            }
        }
    }

    fn put(&mut self, frame: &[u8]) -> io::Result<()> {
        match self {
            Link::Tcp(s) => s.write_all(frame),
            Link::Udp(s, to) => loop {
                match s.send_to(frame, *to) {
                    Ok(_) => return Ok(()),
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                    Err(e) if e.raw_os_error() == Some(111) || e.kind() == io::ErrorKind::ConnectionRefused => return Ok(()),
                    Err(e) => return Err(e),
                }
            },
        }
    }
}

/// Binds a UDP socket whose send buffer holds the largest packet.
pub fn bind_udp(local: SocketAddr) -> io::Result<UdpSocket> {
    let s = UdpSocket::bind(local)?;
    ensure_send_buffer(&s, MAX_PACKET as usize)?;
    Ok(s)
}

/// The socket's send buffer size in bytes, as the system reports it.
#[cfg(unix)]
pub fn send_buffer(s: &UdpSocket) -> io::Result<usize> {
    use std::os::fd::AsRawFd;
    let mut v: libc::c_int = 0;
    let mut len = std::mem::size_of::<libc::c_int>() as libc::socklen_t;
    let r = unsafe { libc::getsockopt(s.as_raw_fd(), libc::SOL_SOCKET, libc::SO_SNDBUF, (&mut v as *mut libc::c_int).cast(), &mut len) };
    if r != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(v as usize)
}

#[cfg(unix)]
fn set_send_buffer(s: &UdpSocket, bytes: usize) -> io::Result<()> {
    use std::os::fd::AsRawFd;
    let v = bytes as libc::c_int;
    let r = unsafe { libc::setsockopt(s.as_raw_fd(), libc::SOL_SOCKET, libc::SO_SNDBUF, (&v as *const libc::c_int).cast(), std::mem::size_of::<libc::c_int>() as libc::socklen_t) };
    if r != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

#[cfg(unix)]
fn ensure_send_buffer(s: &UdpSocket, min: usize) -> io::Result<()> {
    if send_buffer(s)? < min {
        set_send_buffer(s, min)?;
    }
    Ok(())
}

#[cfg(not(unix))]
fn ensure_send_buffer(_: &UdpSocket, _: usize) -> io::Result<()> {
    Ok(())
}

/// Streams `block` to `o.to`; returns what was numbered, dropped and sent.
pub fn send(block: &Block, o: &SendOptions) -> io::Result<SendReport> {
    let mut link = Link::open(o)?;
    let (tx, rx) = mpsc::sync_channel::<Vec<u8>>(o.queue.max(1));
    let writer = std::thread::Builder::new().name("event-vision-sdk-net-send".into()).spawn(move || -> io::Result<()> {
        for f in rx {
            link.put(&f)?;
        }
        if let Link::Tcp(s) = &mut link {
            s.flush()?;
            let _ = s.shutdown(std::net::Shutdown::Write);
        }
        Ok(())
    })?;
    let mut r = SendReport { unsent_tail_bytes: block.partial as u64, pass_events: block.events(), ..SendReport::default() };
    let epoch = new_epoch();
    let t0 = Instant::now();
    let limit = Duration::try_from_secs_f64(o.secs.max(0.0)).unwrap_or(Duration::MAX);
    let mut pass = 0u64;
    'outer: loop {
        for (i, (payload, n)) in block.packets.iter().enumerate() {
            if t0.elapsed() >= limit {
                r.stopped_mid_pass = i > 0 || pass == 0;
                break 'outer;
            }
            if o.rate > 0.0 {
                let due = t0 + Duration::from_secs_f64(r.events as f64 / o.rate);
                let now = Instant::now();
                if due > now {
                    std::thread::sleep(due - now);
                }
            }
            let h = Header { format: block.format, end: false, epoch, seq: r.packets, first_event: r.events, events: *n, len: payload.len() as u32 };
            let mut f = Vec::with_capacity(crate::wire::HEADER + payload.len());
            h.write(&mut f);
            f.extend_from_slice(payload);
            if pass > 0 {
                shift_time(block.format, &mut f[crate::wire::HEADER..], pass * block.span_us);
            }
            r.packets += 1;
            r.events += u64::from(*n);
            let planted = (o.drop_seqs.0..o.drop_seqs.1).contains(&h.seq);
            let dropped = planted || match tx.try_send(f) {
                Ok(()) => false,
                Err(TrySendError::Full(_)) => true,
                Err(TrySendError::Disconnected(_)) => {
                    r.stopped_mid_pass = true;
                    break 'outer;
                }
            };
            if dropped {
                r.dropped_packets += 1;
                r.dropped_events += u64::from(*n);
            }
        }
        pass += 1;
        if !o.looped {
            break;
        }
    }
    let end = Header { format: block.format, end: true, epoch, seq: r.packets, first_event: r.events, events: 0, len: 0 };
    let mut f = Vec::new();
    end.write(&mut f);
    r.end_sent = tx.send(f).is_ok();
    drop(tx);
    let written = writer.join().map_err(|_| io::Error::other("sender thread panicked"))?;
    r.micros = t0.elapsed().as_micros() as u64;
    written.map(|()| r)
}

/// A sender run's epoch: the wall clock in nanoseconds mixed with the process id, so a restarted sender differs.
fn new_epoch() -> u64 {
    let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64);
    nanos ^ (u64::from(std::process::id()) << 40)
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    fn local() -> SocketAddr {
        "127.0.0.1:0".parse().unwrap()
    }

    #[test]
    fn sender_send_buffer_fits_the_largest_frame() {
        let s = bind_udp(local()).unwrap();
        assert!(send_buffer(&s).unwrap() >= MAX_PACKET as usize);
    }

    #[test]
    fn a_small_send_buffer_is_raised() {
        let s = UdpSocket::bind(local()).unwrap();
        set_send_buffer(&s, 4096).unwrap();
        assert!(send_buffer(&s).unwrap() < MAX_PACKET as usize);
        ensure_send_buffer(&s, MAX_PACKET as usize).unwrap();
        assert!(send_buffer(&s).unwrap() >= MAX_PACKET as usize);
    }

    #[test]
    fn a_large_send_buffer_is_kept() {
        let s = UdpSocket::bind(local()).unwrap();
        set_send_buffer(&s, 4 * MAX_PACKET as usize).unwrap();
        let before = send_buffer(&s).unwrap();
        ensure_send_buffer(&s, MAX_PACKET as usize).unwrap();
        assert_eq!(send_buffer(&s).unwrap(), before);
    }

    #[test]
    fn the_largest_frame_goes_out_in_one_datagram() {
        let rx = UdpSocket::bind(local()).unwrap();
        let s = bind_udp(local()).unwrap();
        let frame = vec![7u8; crate::wire::MAX_PAYLOAD + crate::wire::HEADER];
        assert_eq!(s.send_to(&frame, rx.local_addr().unwrap()).unwrap(), frame.len());
    }
}
