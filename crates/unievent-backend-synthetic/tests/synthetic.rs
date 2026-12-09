//! The synthetic source's ground truth holds (its raw words decode to exactly its decoded events, its last counter
//! reading before End counts every event it dropped, also when the run ends between periodic readings), and its
//! configuration lifecycle is closed: a request accepted in the last window concludes before End, a request with no
//! window left or after End is refused, and the control works from another thread while the source is polled.

use std::time::Instant;
use unievent_backend::{Backend, ConfigError, Poll};
use unievent_backend_synthetic::{Faults, Options, Synthetic, RATE};
use unievent_contract::{Packet, Progress, Record};
use unievent_core::{EventCD, Sink, Timestamp};
use unievent_evt::{Decoder, Evt21Decoder, TimeBase};

#[derive(Default)]
struct Events(Vec<EventCD>);

impl Sink for Events {
    fn cd_vector(&mut self, x0: u16, y: u16, p: u8, t: Timestamp, mut mask: u32) {
        while mask != 0 {
            self.0.push(EventCD { x: x0 + mask.trailing_zeros() as u16, y, p: p as i16, t });
            mask &= mask - 1;
        }
    }
    fn trigger(&mut self, _: i64, _: u8, _: bool) {}
    fn others(&mut self, _: i64, _: u16, _: u32) {}
    fn clock_epoch(&mut self, _: unievent_core::ClockEpoch, _: i64) {}
    fn flush(&mut self) {}
}

/// Polls until End, calling `each` with every packet.
fn drain(s: &mut Synthetic, mut each: impl FnMut(&Packet)) {
    while let Poll::Packet(p) = s.poll(Instant::now()).unwrap() {
        each(&p);
    }
}

#[test]
fn raw_words_hold_the_decoded_events_and_drops_are_counted() {
    // 25 windows: the run ends between periodic readings (every 3).
    let mut s = Synthetic::new(Options { windows: 25, faults: Faults { drop_every: Some(7), ..Faults::default() }, ..Options::default() }).unwrap();
    let (mut raw, mut decoded, mut counted) = (Vec::new(), Vec::new(), None);
    drain(&mut s, |p| match p.record {
        Record::RawPacket(b) => raw.extend_from_slice(b),
        Record::Decoded(e) => decoded.extend(e.iter()),
        Record::Progress(Progress::Heartbeat) => counted = p.evidence.iter().last().and_then(|e| e.value).or(counted),
        _ => {}
    });
    let mut d = Evt21Decoder::new().with_time_base(TimeBase::Absolute);
    let mut words = Events::default();
    d.decode(&raw, &mut words);
    let key = |e: &EventCD| (e.t, e.x, e.y, e.p);
    words.0.sort_by_key(key);
    decoded.sort_by_key(key);
    assert_eq!(words.0, decoded, "raw words and decoded events");
    let (dropped, generated) = s.dropped();
    assert!(dropped > 0 && dropped + decoded.len() as u64 == generated, "{dropped} dropped + {} published of {generated}", decoded.len());
    assert_eq!(counted, Some(dropped), "last counter reading");
}

#[test]
fn requests_conclude_before_end_or_are_refused() {
    let rate = 25u32.to_le_bytes();
    let mut s = Synthetic::new(Options { windows: 4, ..Options::default() }).unwrap();
    let control = s.control();
    let (mut asked, mut configs, mut ended) = (Vec::new(), 0, false);
    loop {
        let window = match s.poll(Instant::now()).unwrap() {
            Poll::Packet(p) => {
                configs += matches!(p.record, Record::Config(_)) as usize;
                ended = matches!(p.record, Record::End { .. });
                match p.record {
                    Record::Aux { data, .. } => u64::from_le_bytes(data.try_into().unwrap()),
                    _ => continue,
                }
            }
            _ => break,
        };
        // After window 2 a request starts in window 3, the last; after window 3 none can start.
        if window >= 2 {
            asked.push(control.configure(RATE, &rate));
        }
    }
    assert_eq!(asked, [Ok(()), Err(ConfigError::Ended)]);
    assert!(ended && configs == 2, "{configs} Config records: the boot's and the last window's, before End");
    assert_eq!(control.configure(RATE, &rate), Err(ConfigError::Ended), "after End");
}

#[test]
fn today_open_source_accepts_cross_thread_control() {
    let mut s = Synthetic::new(Options::default()).unwrap();
    let control = s.control();
    let (start_tx, start_rx) = std::sync::mpsc::sync_channel(0);
    let (done_tx, done_rx) = std::sync::mpsc::sync_channel(0);
    let asked = std::thread::spawn(move || {
        start_rx.recv().unwrap();
        let result = control.configure(RATE, &30u32.to_le_bytes());
        done_tx.send(result).unwrap();
    });
    let mut configs = 0;
    // Publish the boot record before asking from another thread; hold the source open until it answers.
    match s.poll(Instant::now()).unwrap() {
        Poll::Packet(p) => configs += matches!(p.record, Record::Config(_)) as usize,
        _ => panic!("source ended before rendezvous"),
    }
    start_tx.send(()).unwrap();
    let result = done_rx.recv().expect("configure completion acknowledgment");
    assert_eq!(result, Ok(()), "a request while the source is open");
    drain(&mut s, |p| configs += matches!(p.record, Record::Config(_)) as usize);
    asked.join().unwrap();
    assert_eq!(configs, 2, "boot and committed requested configuration");
}
