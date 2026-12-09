use std::io::Write;
use std::net::{SocketAddr, TcpStream, UdpSocket};
use std::time::{Duration, Instant};
use unievent_backend::{Backend, Poll};
use unievent_backend_net::send::{send, Block, SendOptions};
use unievent_backend_net::source::{BREAKS, GAP_EVENTS, GAP_PACKETS, INCONSISTENT, MALFORMED, RESTARTED, STALE};
use unievent_backend_net::wire::{self, aestream_datagram, aestream_events, count_events, split, AeEvent, FrameError, Header, Order, HEADER};
use unievent_backend_net::{NetSource, Options, Stall, Transport, Wire};
use unievent_contract::{Record, StreamTail};
use unievent_core::Geometry;
use unievent_evt::EvtFormat;

fn h(seq: u64, first_event: u64, events: u32) -> Header {
    Header { format: EvtFormat::Evt21, end: false, epoch: 7, seq, first_event, events, len: 0 }
}

#[test]
fn header_round_trips_and_refuses_damage() {
    let x = Header { format: EvtFormat::Evt3, end: false, epoch: 7, seq: 7, first_event: 1 << 40, events: 9, len: 16 };
    let mut b = Vec::new();
    x.write(&mut b);
    assert_eq!(b.len(), HEADER);
    b.extend_from_slice(&[0; 16]);
    assert_eq!(Header::datagram(&b).unwrap().0, x);
    assert_eq!(Header::datagram(&b[..HEADER + 8]), Err(FrameError::Truncated { needed: HEADER + 16, got: HEADER + 8 }));
    assert_eq!(Header::datagram(&b[..10]), Err(FrameError::Truncated { needed: HEADER, got: 10 }));
    let mut long = b.clone();
    long.push(0);
    assert_eq!(Header::datagram(&long), Err(FrameError::Trailing { extra: 1 }), "NET_TRAILING_BYTES_REFUSED");
    let mut magic = b.clone();
    magic[0] = b'X';
    assert_eq!(Header::parse(&magic), Err(FrameError::BadMagic));
    let mut ver = b.clone();
    ver[4] = 9;
    assert_eq!(Header::parse(&ver), Err(FrameError::Version(9)));
    let mut odd = b.clone();
    odd[36] = 3;
    assert_eq!(Header::parse(&odd), Err(FrameError::Length(3)));
    for (events, len) in [(9, 16), (0, 16), (9, 0)] {
        let mut end = Vec::new();
        Header { format: EvtFormat::Evt3, end: true, epoch: 7, seq: 7, first_event: 1 << 40, events, len }.write(&mut end);
        end.resize(HEADER + len as usize, 0);
        assert_eq!(Header::datagram(&end), Err(FrameError::EndPayload { len, events }), "NET_END_CARRIES_NOTHING");
    }
}

#[test]
fn order_counts_gaps_exactly() {
    let mut o = Order::new(0);
    let mut out = Vec::new();
    o.push(h(0, 0, 10), vec![], &mut out);
    o.push(h(3, 37, 5), vec![], &mut out);
    assert_eq!(out.iter().map(|d| d.2).collect::<Vec<_>>(), vec![None, Some(wire::Gap { packets: 2, events: 27 })], "NET_GAP_EVENTS_EXACT");
    o.push(h(1, 10, 12), vec![], &mut out);
    assert_eq!((o.stats.gap_packets, o.stats.gap_events, o.stats.stale, o.stats.delivered_events), (2, 27, 1, 15));
}

#[test]
fn order_puts_reordered_packets_back_without_loss() {
    let mut o = Order::new(4);
    let mut out = Vec::new();
    for (s, e) in [(0, 0), (2, 20), (1, 10), (4, 40), (3, 30), (3, 30)] {
        o.push(h(s, e, 10), vec![], &mut out);
    }
    assert_eq!(out.iter().map(|d| d.0.seq).collect::<Vec<_>>(), vec![0, 1, 2, 3, 4], "NET_REORDER_WITHOUT_LOSS");
    assert!(out.iter().all(|d| d.2.is_none()));
    assert_eq!((o.stats.gaps, o.stats.stale, o.stats.reordered), (0, 1, 2));
}

#[test]
fn order_declares_a_gap_once_the_hold_overflows() {
    let mut o = Order::new(2);
    let mut out = Vec::new();
    for (s, e) in [(0, 0), (2, 20), (3, 30), (4, 40)] {
        o.push(h(s, e, 10), vec![], &mut out);
    }
    assert_eq!(out.iter().map(|d| (d.0.seq, d.2.map(|g| g.events))).collect::<Vec<_>>(), vec![(0, None), (2, Some(10)), (3, None), (4, None)]);
    o.push(h(1, 10, 10), vec![], &mut out);
    assert_eq!((o.stats.gap_events, o.stats.stale), (10, 1));
}

fn words(format: EvtFormat) -> Vec<u8> {
    let b = Block::synthetic(200_000, 4096 * 8, 3).unwrap();
    let all: Vec<u8> = b.packets.iter().flat_map(|p| p.0.clone()).collect();
    if format == EvtFormat::Evt21 {
        return all;
    }
    let rec = decode_columns(&all);
    let batch = unievent_stream::EventBatch::from_columns(rec.0, rec.1, rec.2, rec.3, Geometry::new(320, 320)).unwrap();
    match format {
        EvtFormat::Evt3 => unievent_evt::encode::encode_evt3(&batch.as_slice()).unwrap(),
        _ => unievent_evt::encode::encode_evt2(&batch.as_slice()).unwrap(),
    }
}

fn decode_columns(bytes: &[u8]) -> (Vec<u16>, Vec<u16>, Vec<i64>, Vec<u8>) {
    struct C(Vec<u16>, Vec<u16>, Vec<i64>, Vec<u8>);
    impl unievent_core::Sink for C {
        fn cd_vector(&mut self, x0: u16, y: u16, p: u8, t: i64, mask: u32) {
            for i in 0..32 {
                if mask >> i & 1 == 1 {
                    self.0.push(x0 + i);
                    self.1.push(y);
                    self.2.push(t);
                    self.3.push(p);
                }
            }
        }
        fn trigger(&mut self, _: i64, _: u8, _: bool) {}
        fn others(&mut self, _: i64, _: u16, _: u32) {}
        fn clock_epoch(&mut self, _: unievent_core::ClockEpoch, _: i64) {}
        fn flush(&mut self) {}
    }
    use unievent_evt::Decoder;
    let mut c = C(vec![], vec![], vec![], vec![]);
    unievent_evt::AnyDecoder::new(EvtFormat::Evt21, None, unievent_evt::WordOrder::Native, unievent_evt::TimeBase::Absolute).decode(bytes, &mut c);
    (c.0, c.1, c.2, c.3)
}

#[test]
fn split_packets_each_decode_alone_to_every_event() {
    let g = Some(Geometry::new(320, 320));
    for format in [EvtFormat::Evt21, EvtFormat::Evt2, EvtFormat::Evt3] {
        let w = words(format);
        let whole = count_events(format, g, &w);
        assert_eq!(whole, 200_000, "{format:?}");
        let (chunks, partial) = split(format, &w, 4096);
        assert_eq!(partial, 0);
        assert!(chunks.len() > 10, "{format:?}");
        let alone: u64 = chunks.iter().map(|c| count_events(format, g, c)).sum();
        assert_eq!(alone, whole, "NET_PACKETS_DECODE_ALONE {format:?}");
        let joined: Vec<u8> = chunks.concat();
        assert_eq!(count_events(format, g, &joined), whole, "{format:?}: packets decoded as one stream");
        let mut shifted = joined.clone();
        wire::shift_time(format, &mut shifted, 4096 * 64);
        assert_eq!(count_events(format, g, &shifted), whole, "{format:?}: shifted");
    }
}

#[test]
fn aestream_words_match_the_v0_6_4_encoder() {
    let x: u32 = 300;
    let y: u32 = 17;
    let no_ts = ((x | 0x8000) << 16) | (y & 0x7fff);
    let with_ts_word = ((x & 0x7fff) << 16) | (y | 0x8000);
    let mut b = no_ts.to_ne_bytes().to_vec();
    b.extend_from_slice(&with_ts_word.to_ne_bytes());
    b.extend_from_slice(&1234u32.to_ne_bytes());
    let mut ev = Vec::new();
    assert_eq!(aestream_events(&b, &mut ev), 0);
    assert_eq!(ev, vec![AeEvent { x: 300, y: 17, p: 0, t: None }, AeEvent { x: 300, y: 17, p: 1, t: Some(1234) }], "NET_AESTREAM_LAYOUT");
    assert_eq!(aestream_datagram(&ev), b);
    let mut cut = Vec::new();
    assert_eq!(aestream_events(&b[..8], &mut cut), 4);
}

struct Seen {
    refused: Vec<String>,
    events: u64,
    raw: u64,
    evidence: Vec<(u16, u64)>,
    raw_evidence: Vec<(u16, u64)>,
    per_raw: Vec<Vec<(u16, u64)>>,
    raw_max: usize,
    tail: Option<StreamTail>,
    error: Option<std::io::Error>,
}

fn drain(src: &mut NetSource, secs: u64) -> Seen {
    let decl = src.contract();
    let mut adm = unievent_contract::Admission::new(&decl);
    let mut s = Seen { refused: vec![], events: 0, raw: 0, evidence: vec![], raw_evidence: vec![], per_raw: vec![], raw_max: 0, tail: None, error: None };
    let until = Instant::now() + Duration::from_secs(secs);
    let g = Some(Geometry::new(320, 320));
    while Instant::now() < until {
        match src.poll(Instant::now() + Duration::from_millis(20)) {
            Ok(Poll::Packet(p)) => {
                if let unievent_contract::Verdict::Refused(v) = adm.admit(&p) {
                    s.refused.push(format!("seq {} {:?}: {v:?}", p.seq, std::mem::discriminant(&p.record)));
                }
                if !p.evidence.is_empty() {
                    s.evidence = p.evidence.iter().map(|e| (e.counter, e.value.unwrap())).collect();
                }
                match p.record {
                    Record::RawPacket(b) => {
                        s.raw_evidence = s.evidence.clone();
                        s.per_raw.push(s.evidence.clone());
                        s.raw_max = s.raw_max.max(b.len());
                        s.raw += 1;
                        s.events += count_events(EvtFormat::Evt21, g, b);
                    }
                    Record::End { tail, .. } => s.tail = Some(tail),
                    _ => {}
                }
            }
            Ok(Poll::Pending) => {}
            Ok(Poll::Ended) => return s,
            Err(e) => {
                s.error = Some(e);
                return s;
            }
        }
    }
    panic!("source did not end in {secs} s");
}

fn reading(s: &Seen, id: u16) -> u64 {
    s.evidence.iter().find(|e| e.0 == id).map_or(0, |e| e.1)
}

fn local() -> SocketAddr {
    "127.0.0.1:0".parse().unwrap()
}

fn sender(to: SocketAddr, t: Transport, drop_seqs: (u64, u64)) -> SendOptions {
    SendOptions { to, transport: t, rate: 0.0, secs: 60.0, looped: false, queue: 1 << 16, drop_seqs }
}

#[test]
fn tcp_and_udp_count_planted_loss_exactly() {
    let block = Block::synthetic(300_000, 4096 * 16, 5).unwrap();
    for t in [Transport::Tcp, Transport::Udp] {
        let mut o = Options::new(t, local(), Wire::Ours(EvtFormat::Evt21));
        o.queue = 1 << 16;
        let mut src = NetSource::bind(o).unwrap();
        let to = src.local_addr();
        let b = &block;
        let (seen, sent) = std::thread::scope(|sc| {
            let tx = sc.spawn(move || {
                std::thread::sleep(Duration::from_millis(200));
                send(b, &sender(to, t, (2, 5))).unwrap()
            });
            let seen = drain(&mut src, 30);
            (seen, tx.join().unwrap())
        });
        assert!(seen.error.is_none(), "{t:?}: {:?}", seen.error);
        assert!(seen.refused.is_empty(), "{t:?}: admission refused {:?}", seen.refused);
        assert_eq!(sent.dropped_packets, 3, "{t:?}");
        assert_eq!(reading(&seen, GAP_PACKETS), 3, "{t:?}");
        assert_eq!(reading(&seen, GAP_EVENTS), sent.dropped_events, "NET_SOURCE_GAP_EVENTS {t:?}");
        assert_eq!(reading(&seen, BREAKS), 1, "{t:?}");
        assert_eq!(seen.events + sent.dropped_events, block.events(), "{t:?}");
        assert_eq!(seen.tail, Some(StreamTail::Complete), "{t:?}");
    }
}

#[test]
fn udp_reordered_datagrams_are_delivered_in_order_without_loss() {
    let words: Vec<u8> = Block::synthetic(40_000, 4096 * 4, 9).unwrap().packets.iter().flat_map(|p| p.0.clone()).collect();
    let block = Block::from_words(EvtFormat::Evt21, Some(Geometry::new(320, 320)), &words, 4096);
    assert!(block.packets.len() > 6);
    let mut src = NetSource::bind(Options::new(Transport::Udp, local(), Wire::Ours(EvtFormat::Evt21))).unwrap();
    let to = src.local_addr();
    let mut frames = Vec::new();
    let mut ev = 0u64;
    for (i, (p, n)) in block.packets.iter().enumerate() {
        let mut f = Vec::new();
        Header { format: EvtFormat::Evt21, end: false, epoch: 7, seq: i as u64, first_event: ev, events: *n, len: p.len() as u32 }.write(&mut f);
        f.extend_from_slice(p);
        frames.push(f);
        ev += u64::from(*n);
    }
    let mut end = Vec::new();
    Header { format: EvtFormat::Evt21, end: true, epoch: 7, seq: frames.len() as u64, first_event: ev, events: 0, len: 0 }.write(&mut end);
    frames.swap(1, 3);
    frames.push(frames[2].clone());
    frames.push(end);
    let seen = std::thread::scope(|sc| {
        sc.spawn(|| {
            std::thread::sleep(Duration::from_millis(200));
            let s = UdpSocket::bind(local()).unwrap();
            for f in &frames {
                s.send_to(f, to).unwrap();
            }
        });
        drain(&mut src, 10)
    });
    assert_eq!((reading(&seen, GAP_PACKETS), reading(&seen, STALE)), (0, 1), "NET_UDP_REORDER");
    assert_eq!(seen.events, block.events());
    assert_eq!(seen.tail, Some(StreamTail::Complete));
}

#[test]
fn truncated_frames_are_refused_and_counted() {
    let mut src = NetSource::bind(Options::new(Transport::Udp, local(), Wire::Ours(EvtFormat::Evt21))).unwrap();
    let to = src.local_addr();
    let mut f = Vec::new();
    Header { format: EvtFormat::Evt21, end: false, epoch: 7, seq: 0, first_event: 0, events: 1, len: 16 }.write(&mut f);
    f.extend_from_slice(&[0; 8]);
    let mut end = Vec::new();
    Header { format: EvtFormat::Evt21, end: true, epoch: 7, seq: 1, first_event: 1, events: 0, len: 0 }.write(&mut end);
    let seen = std::thread::scope(|sc| {
        sc.spawn(|| {
            std::thread::sleep(Duration::from_millis(200));
            let s = UdpSocket::bind(local()).unwrap();
            s.send_to(&f, to).unwrap();
            s.send_to(&end, to).unwrap();
        });
        drain(&mut src, 10)
    });
    assert_eq!(seen.raw, 0, "NET_TRUNCATED_REFUSED");
    assert_eq!((reading(&seen, MALFORMED), reading(&seen, GAP_EVENTS)), (1, 1), "the End packet carries the readings");

    let mut tcp = NetSource::bind(Options::new(Transport::Tcp, local(), Wire::Ours(EvtFormat::Evt21))).unwrap();
    let to = tcp.local_addr();
    let seen = std::thread::scope(|sc| {
        sc.spawn(|| {
            let mut c = TcpStream::connect(to).unwrap();
            c.write_all(&f).unwrap();
        });
        drain(&mut tcp, 10)
    });
    assert_eq!(seen.error.map(|e| e.kind()), Some(std::io::ErrorKind::UnexpectedEof), "NET_TCP_CUT_IS_AN_ERROR");
}

#[test]
fn a_receiver_stall_over_tcp_is_a_sequence_gap_of_what_the_sender_dropped() {
    let block = Block::synthetic(50_000, 4096, 11).unwrap();
    let mut o = Options::new(Transport::Tcp, local(), Wire::Ours(EvtFormat::Evt21));
    o.queue = 4;
    o.stall = Some(Stall { at: Duration::from_millis(500), len: Duration::from_millis(1500) });
    let mut src = NetSource::bind(o).unwrap();
    let to = src.local_addr();
    let b = &block;
    let (seen, sent) = std::thread::scope(|sc| {
        let tx = sc.spawn(move || {
            let o = SendOptions { to, transport: Transport::Tcp, rate: 4_000_000.0, secs: 3.0, looped: true, queue: 8, drop_seqs: (0, 0) };
            send(b, &o).unwrap()
        });
        let seen = drain(&mut src, 30);
        (seen, tx.join().unwrap())
    });
    assert!(src.stats().stalled);
    assert!(seen.refused.is_empty(), "admission refused {:?}", seen.refused);
    assert!(sent.dropped_packets > 0, "the stall dropped nothing: {sent:?}");
    assert_eq!(reading(&seen, GAP_PACKETS), sent.dropped_packets);
    assert_eq!(seen.raw_evidence.iter().find(|e| e.0 == GAP_EVENTS).map(|e| e.1), Some(sent.dropped_events), "NET_STALL_IS_A_SEQUENCE_GAP");
    assert_eq!(reading(&seen, GAP_EVENTS), sent.dropped_events);
    assert_eq!(seen.events + sent.dropped_events, sent.events);
}

#[test]
fn aestream_datagrams_flow_as_evt21() {
    let mut src = NetSource::bind(Options::new(Transport::Udp, local(), Wire::AeStream)).unwrap();
    let to = src.local_addr();
    let ev: Vec<AeEvent> = (0..100u16).map(|i| AeEvent { x: i, y: i, p: (i % 2) as u8, t: Some(1000 + u32::from(i)) }).collect();
    let s = std::thread::scope(|sc| {
        sc.spawn(|| {
            std::thread::sleep(Duration::from_millis(200));
            let s = UdpSocket::bind(local()).unwrap();
            s.send_to(&aestream_datagram(&ev[..50]), to).unwrap();
            s.send_to(&aestream_datagram(&ev[50..]), to).unwrap();
        });
        let mut n = 0;
        let until = Instant::now() + Duration::from_secs(5);
        while n < 100 && Instant::now() < until {
            if let Ok(Poll::Packet(p)) = src.poll(Instant::now() + Duration::from_millis(20)) {
                if let Record::RawPacket(b) = p.record {
                    n += count_events(EvtFormat::Evt21, Some(Geometry::new(320, 320)), b);
                }
            }
        }
        src.stop();
        n
    });
    assert_eq!(s, 100);
}



fn cdr_event_array(stamp_ns: &[i64], w: u32, h: u32) -> Vec<u8> {
    let mut body: Vec<u8> = Vec::new();
    fn align(body: &mut Vec<u8>, a: usize) {
        while body.len() % a != 0 {
            body.push(0);
        }
    }
    body.extend_from_slice(&5i32.to_le_bytes());
    body.extend_from_slice(&7u32.to_le_bytes());
    body.extend_from_slice(&4u32.to_le_bytes());
    body.extend_from_slice(b"cam\0");
    body.extend_from_slice(&h.to_le_bytes());
    body.extend_from_slice(&w.to_le_bytes());
    body.extend_from_slice(&(stamp_ns.len() as u32).to_le_bytes());
    for (i, t) in stamp_ns.iter().enumerate() {
        align(&mut body, 2);
        body.extend_from_slice(&(i as u16).to_le_bytes());
        body.extend_from_slice(&(2 * i as u16).to_le_bytes());
        align(&mut body, 4);
        body.extend_from_slice(&((t / 1_000_000_000) as i32).to_le_bytes());
        body.extend_from_slice(&((t % 1_000_000_000) as u32).to_le_bytes());
        body.push((i % 2) as u8);
    }
    let mut b = vec![0u8, 1, 0, 0];
    b.extend_from_slice(&body);
    b
}

fn ros2_dvs(b: &[u8], out: &mut Vec<(u16, u16, u8, i64)>) -> Result<(), String> {
    unievent_datasets::ros2_event_array(b, &mut |x, y, p, t| out.push((x, y, p, t))).map(|_| ())
}

#[test]
fn ros2_event_arrays_from_a_loopback_publisher_flow_as_evt21() {
    let mut src = NetSource::bind(Options::new(Transport::Udp, local(), Wire::Messages("ROS 2 dvs_msgs/msg/EventArray", ros2_dvs))).unwrap();
    let to = src.local_addr();
    let ts: Vec<i64> = (0..100).map(|i| 1_000_000_000 + i * 1000).collect();
    let mut odd = ts.clone();
    odd[3] += 57;
    let (n, stats) = std::thread::scope(|sc| {
        sc.spawn(|| {
            std::thread::sleep(Duration::from_millis(200));
            let s = UdpSocket::bind(local()).unwrap();
            s.send_to(&cdr_event_array(&ts, 320, 320), to).unwrap();
            s.send_to(&cdr_event_array(&odd, 320, 320), to).unwrap();
            let mut bad = cdr_event_array(&ts, 320, 320);
            bad.truncate(bad.len() - 3);
            s.send_to(&bad, to).unwrap();
        });
        let mut n = 0;
        let until = Instant::now() + Duration::from_secs(3);
        while Instant::now() < until {
            if let Ok(Poll::Packet(p)) = src.poll(Instant::now() + Duration::from_millis(20)) {
                if let Record::RawPacket(b) = p.record {
                    n += count_events(EvtFormat::Evt21, Some(Geometry::new(320, 320)), b);
                }
            }
        }
        src.stop();
        (n, src.stats())
    });
    assert_eq!(n, 200);
    assert_eq!((stats.floored, stats.malformed), (1, 1), "NET_ROS2_FLOORED_AND_REFUSED");
}

fn numbered(block: &Block) -> (Vec<Vec<u8>>, Vec<u8>, Vec<u64>) {
    let (mut frames, mut firsts, mut ev) = (Vec::new(), Vec::new(), 0u64);
    for (i, (p, n)) in block.packets.iter().enumerate() {
        let mut f = Vec::new();
        Header { format: block.format, end: false, epoch: 7, seq: i as u64, first_event: ev, events: *n, len: p.len() as u32 }.write(&mut f);
        f.extend_from_slice(p);
        frames.push(f);
        firsts.push(ev);
        ev += u64::from(*n);
    }
    let mut end = Vec::new();
    Header { format: block.format, end: true, epoch: 7, seq: frames.len() as u64, first_event: ev, events: 0, len: 0 }.write(&mut end);
    firsts.push(ev);
    (frames, end, firsts)
}

fn small_block() -> Block {
    let words: Vec<u8> = Block::synthetic(40_000, 4096 * 4, 9).unwrap().packets.iter().flat_map(|p| p.0.clone()).collect();
    Block::from_words(EvtFormat::Evt21, Some(Geometry::new(320, 320)), &words, 4096)
}

fn udp_drain(datagrams: &[Vec<u8>]) -> Seen {
    let mut src = NetSource::bind(Options::new(Transport::Udp, local(), Wire::Ours(EvtFormat::Evt21))).unwrap();
    let to = src.local_addr();
    std::thread::scope(|sc| {
        sc.spawn(|| {
            std::thread::sleep(Duration::from_millis(200));
            let s = UdpSocket::bind(local()).unwrap();
            for f in datagrams {
                s.send_to(f, to).unwrap();
            }
        });
        drain(&mut src, 10)
    })
}

#[test]
fn separated_gaps_released_together_rise_packet_by_packet() {
    let block = small_block();
    let (frames, _, firsts) = numbered(&block);
    let mut end = Vec::new();
    Header { format: EvtFormat::Evt21, end: true, epoch: 7, seq: 5, first_event: firsts[5], events: 0, len: 0 }.write(&mut end);
    let seen = udp_drain(&[frames[0].clone(), frames[2].clone(), frames[4].clone(), end]);
    let gap_at = |i: usize, id: u16| seen.per_raw[i].iter().find(|e| e.0 == id).map_or(0, |e| e.1);
    let (e1, e3) = (u64::from(block.packets[1].1), u64::from(block.packets[3].1));
    assert_eq!(seen.raw, 3);
    assert_eq!([gap_at(1, GAP_PACKETS), gap_at(1, GAP_EVENTS)], [1, e1], "NET_GAP_READINGS_FOLLOW_PAYLOADS");
    assert_eq!([gap_at(2, GAP_PACKETS), gap_at(2, GAP_EVENTS)], [2, e1 + e3]);
    assert_eq!(seen.tail, Some(StreamTail::Complete));
}

#[test]
fn udp_end_waits_for_the_packets_it_overtook() {
    let block = small_block();
    let (mut frames, end, _) = numbered(&block);
    let last = frames.pop().unwrap();
    frames.push(end);
    frames.push(last);
    let seen = udp_drain(&frames);
    assert_eq!((reading(&seen, GAP_PACKETS), reading(&seen, STALE)), (0, 0), "NET_UDP_END_WAITS");
    assert_eq!(seen.events, block.events());
    assert_eq!(seen.tail, Some(StreamTail::Complete));
}

#[test]
fn inconsistent_offsets_are_counted_not_clamped() {
    let mut o = Order::new(0);
    let mut out = Vec::new();
    o.push(h(0, 0, 10), vec![], &mut out);
    o.push(h(2, 5, 10), vec![], &mut out);
    o.push(h(3, 99, 10), vec![], &mut out);
    assert!(format!("{:?}", o.stats).contains("inconsistent: 2"), "NET_INCONSISTENT_OFFSETS {:?}", o.stats);
    assert!(!o.stats.exhausted);
    o.push(h(u64::MAX, 200, 10), vec![], &mut out);
    assert!(o.stats.exhausted && o.stats.inconsistent == 2, "NET_SEQUENCE_EXHAUSTION_COUNTED {:?}", o.stats);
    assert_eq!(out.len(), 4);
    let mut o = Order::new(0);
    o.push(h(0, 0, 10), vec![], &mut out);
    o.push(h(1, 10, 10), vec![], &mut out);
    assert!(format!("{:?}", o.stats).contains("inconsistent: 0"), "{:?}", o.stats);
}

#[test]
fn each_format_declares_its_own_clock_width() {
    for (format, bits) in [(EvtFormat::Evt21, 34), (EvtFormat::Evt2, 34), (EvtFormat::Evt3, 24)] {
        let mut src = NetSource::bind(Options::new(Transport::Udp, local(), Wire::Ours(format))).unwrap();
        let wrap = match src.poll(Instant::now() + Duration::from_millis(50)) {
            Ok(Poll::Packet(p)) => match p.record {
                Record::Clock { wrap_bits, .. } => wrap_bits,
                _ => panic!("first packet is not a Clock record"),
            },
            _ => panic!("no first packet"),
        };
        assert_eq!(wrap, bits, "NET_CLOCK_WIDTH_PER_FORMAT {format:?}");
    }
}

#[test]
fn aestream_datagrams_larger_than_a_packet_are_split() {
    let mut src = NetSource::bind(Options::new(Transport::Udp, local(), Wire::AeStream)).unwrap();
    let to = src.local_addr();
    let ev: Vec<AeEvent> = (0..16_000u32).map(|i| AeEvent { x: (i % 320) as u16, y: (i / 320 % 320) as u16, p: (i % 2) as u8, t: None }).collect();
    let datagram = aestream_datagram(&ev);
    let (n, max, err) = std::thread::scope(|sc| {
        sc.spawn(|| {
            std::thread::sleep(Duration::from_millis(200));
            unievent_backend_net::send::bind_udp(local()).unwrap().send_to(&datagram, to).unwrap();
        });
        let (mut n, mut max, mut err) = (0, 0, None);
        let until = Instant::now() + Duration::from_secs(5);
        while n < 16_000 && Instant::now() < until && err.is_none() {
            match src.poll(Instant::now() + Duration::from_millis(20)) {
                Ok(Poll::Packet(p)) => {
                    if let Record::RawPacket(b) = p.record {
                        max = max.max(b.len());
                        n += count_events(EvtFormat::Evt21, Some(Geometry::new(320, 320)), b);
                    }
                }
                Ok(_) => {}
                Err(e) => err = Some(e),
            }
        }
        (n, max, err)
    });
    assert!(err.is_none() && n == 16_000 && max <= wire::MAX_PAYLOAD, "NET_AESTREAM_SPLIT {err:?}: {n} events, largest packet {max} bytes");
}

#[test]
fn sequence_exhaustion_fails_the_source() {
    let block = small_block();
    let (frames, _, firsts) = numbered(&block);
    let mut last = Vec::new();
    Header { format: EvtFormat::Evt21, end: false, epoch: 7, seq: u64::MAX, first_event: firsts[1], events: block.packets[1].1, len: block.packets[1].0.len() as u32 }.write(&mut last);
    last.extend_from_slice(&block.packets[1].0);
    let mut o = Options::new(Transport::Udp, local(), Wire::Ours(EvtFormat::Evt21));
    o.reorder = 0;
    let mut src = NetSource::bind(o).unwrap();
    let to = src.local_addr();
    let seen = std::thread::scope(|sc| {
        sc.spawn(|| {
            std::thread::sleep(Duration::from_millis(200));
            let s = UdpSocket::bind(local()).unwrap();
            for f in [&frames[0], &last] {
                s.send_to(f, to).unwrap();
            }
        });
        let (mut raw, until) = (0, Instant::now() + Duration::from_secs(5));
        while Instant::now() < until {
            match src.poll(Instant::now() + Duration::from_millis(20)) {
                Ok(Poll::Packet(p)) => raw += u64::from(matches!(p.record, Record::RawPacket(_))),
                Ok(Poll::Ended) => break,
                Ok(_) => {}
                Err(e) => return (raw, Some(e)),
            }
        }
        (raw, None)
    });
    assert!(seen.1.as_ref().is_some_and(|e| e.kind() == std::io::ErrorKind::InvalidData) && seen.0 == 2, "NET_SEQUENCE_EXHAUSTION_IS_AN_ERROR: {:?}, {} packets", seen.1, seen.0);
}

#[test]
fn a_sender_restart_before_its_end_ends_the_stream_uncertain() {
    let block = small_block();
    let (old, _, _) = numbered(&block);
    let (new, end, _) = numbered(&block);
    let restarted = |f: &Vec<u8>| { let mut f = f.clone(); f[8..16].copy_from_slice(&8u64.to_le_bytes()); f };
    let started = Instant::now();
    let seen = udp_drain(&[old[0].clone(), old[1].clone(), restarted(&new[0]), restarted(&new[1]), restarted(&end)]);
    assert!(seen.tail.is_some_and(|t| t != StreamTail::Complete) && reading(&seen, RESTARTED) >= 1 && seen.raw == 2 && started.elapsed() < Duration::from_secs(5),
        "NET_SENDER_RESTART_ENDS_THE_STREAM: tail {:?}, restarted {}, {} packets in {:?}", seen.tail, reading(&seen, RESTARTED), seen.raw, started.elapsed());
}

fn receipt_sink() -> (SocketAddr, std::thread::JoinHandle<usize>) {
    let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = l.local_addr().unwrap();
    (addr, std::thread::spawn(move || {
        let (mut s, _) = l.accept().unwrap();
        let mut v = Vec::new();
        std::io::Read::read_to_end(&mut s, &mut v).unwrap();
        v.len()
    }))
}

fn receipt_words(n: u64) -> Vec<u8> {
    (0..n).flat_map(|t| [8u64 << 60 | (100 + t) << 32, (t % 9 * 32) << 43 | (t % 320) << 32 | 0xF]).flat_map(|w| w.to_le_bytes()).collect()
}

#[test]
fn the_sender_receipt_names_what_it_did_not_send() {
    let mut words = receipt_words(64);
    words.extend_from_slice(&[1, 2, 3]);
    let block = Block::from_words(EvtFormat::Evt21, Some(Geometry::new(320, 320)), &words, 256);
    let (addr, d) = receipt_sink();
    let o = SendOptions { to: addr, transport: Transport::Tcp, rate: 0.0, secs: 1e9, looped: false, queue: 8, drop_seqs: (0, 0) };
    let j = send(&block, &o).unwrap().to_json();
    d.join().unwrap();
    assert!(j.contains("\"unsent_tail_bytes\":3") && j.contains("\"stopped_mid_pass\":false"), "NET_SENDER_RECEIPT_NAMES_UNSENT_BYTES: {j}");
    let block = Block::from_words(EvtFormat::Evt21, Some(Geometry::new(320, 320)), &receipt_words(64), 256);
    let (addr, d) = receipt_sink();
    let j = send(&block, &SendOptions { secs: 0.0, to: addr, ..o }).unwrap().to_json();
    d.join().unwrap();
    assert!(j.contains("\"stopped_mid_pass\":true") && j.contains("\"pass_events\":256"), "NET_SENDER_RECEIPT_NAMES_A_CUT_PASS: {j}");
}

#[test]
fn a_payload_that_decodes_to_fewer_events_than_its_header_is_inconsistent() {
    let block = small_block();
    let (mut frames, end, _) = numbered(&block);
    let at = (HEADER..frames[1].len()).step_by(8).find(|&i| {
        let w = u64::from_le_bytes(frames[1][i..i + 8].try_into().unwrap());
        w >> 61 == 0 && (w as u32).count_ones() > 1
    }).unwrap();
    let w = u64::from_le_bytes(frames[1][at..at + 8].try_into().unwrap());
    let one = (w as u32) & (w as u32).wrapping_neg();
    frames[1][at..at + 8].copy_from_slice(&((w & !0xFFFF_FFFF) | u64::from(one)).to_le_bytes());
    let clean = udp_drain(&[numbered(&block).0, vec![end.clone()]].concat());
    frames.push(end);
    let seen = udp_drain(&frames);
    assert!(reading(&clean, INCONSISTENT) == 0 && reading(&seen, INCONSISTENT) == 1 && seen.events < block.events(), "NET_PAYLOAD_COUNT_MATCHES_HEADER: clean {} damaged {} events {} of {}", reading(&clean, INCONSISTENT), reading(&seen, INCONSISTENT), seen.events, block.events());
}
