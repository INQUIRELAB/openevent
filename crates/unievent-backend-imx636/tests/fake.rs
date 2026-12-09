use sha2::{Digest, Sha256};
use std::path::PathBuf;
use std::time::{Duration, Instant};
use unievent_backend::{Backend, Discontinuity, Follow, Meter, Poll};
use unievent_backend_imx636::fake::{FakeLink, FIRMWARE_BIASES};
use unievent_backend_imx636::{protocol, Imx636, Options, GEOMETRY, OVERRUN_BYTES, STALE_BYTES, TEARDOWN_ERRORS, TIME_BASE_BREAKS};
use unievent_contract::{Record, StreamTail};
use unievent_core::{Sink, Timestamp};
use unievent_evt::{Decoder, Evt3Decoder, TimeBase};
use unievent_raw::RawHeader;

fn ci_time_scale_from(v: Option<&str>) -> f64 {
    v.and_then(|v| v.parse::<f64>().ok()).filter(|s| s.is_finite() && *s >= 1.0).unwrap_or(1.0)
}

fn ci_time_scale() -> f64 {
    ci_time_scale_from(std::env::var("EVENT_VISION_SDK_CI_TIME_SCALE").ok().as_deref())
}

#[test]
fn ci_time_scale_is_one_unless_a_runner_sets_a_larger_one() {
    assert_eq!(ci_time_scale_from(None), 1.0);
    assert_eq!(ci_time_scale_from(Some("3")), 3.0);
    assert_eq!(ci_time_scale_from(Some("0.5")), 1.0);
    assert_eq!(ci_time_scale_from(Some("fast")), 1.0);
}

fn payload_of(file: &[u8]) -> Vec<u8> {
    let mut r = file;
    let h = RawHeader::read(&mut r).expect("RAW header");
    file[h.header_bytes as usize..].to_vec()
}

fn control_fixture() -> Vec<u8> {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../unievent-raw/fixtures/fault_detect_evt3_control.raw");
    payload_of(&std::fs::read(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display())))
}

fn laser_fixture(bytes: usize) -> Option<Vec<u8>> {
    use std::io::Read;
    let root = PathBuf::from(std::env::var("EVENT_VISION_SDK_OPENEB_REF").unwrap_or_default());
    let f = std::fs::File::open(root.join("data/laser.raw")).ok()?;
    let mut head = Vec::new();
    f.take(bytes as u64 + 4096).read_to_end(&mut head).ok()?;
    let mut p = payload_of(&head);
    p.truncate(bytes & !1);
    Some(p)
}

#[derive(Default)]
struct Hashed {
    events: u64,
    sha: Sha256,
}

impl Sink for Hashed {
    fn cd_vector(&mut self, x0: u16, y: u16, p: u8, t: Timestamp, mask: u32) {
        for b in 0..32 {
            if mask >> b & 1 == 1 {
                self.events += 1;
                self.sha.update((x0 + b).to_le_bytes());
                self.sha.update(y.to_le_bytes());
                self.sha.update([p]);
                self.sha.update(t.to_le_bytes());
            }
        }
    }
    fn trigger(&mut self, t: Timestamp, id: u8, value: bool) {
        self.sha.update([0xFF, id, value as u8]);
        self.sha.update(t.to_le_bytes());
    }
    fn others(&mut self, _: Timestamp, _: u16, _: u32) {}
    fn clock_epoch(&mut self, _: unievent_core::ClockEpoch, _: i64) {}
    fn flush(&mut self) {}
}

fn decoder() -> Evt3Decoder {
    Evt3Decoder::new(GEOMETRY).with_time_base(TimeBase::Absolute)
}

fn whole(payload: &[u8]) -> (u64, String) {
    let mut s = Hashed::default();
    let mut d = decoder();
    d.decode(payload, &mut s);
    d.finish(&mut s);
    (s.events, format!("{:x}", s.sha.finalize()))
}

#[derive(Default)]
struct Took {
    kinds: Vec<&'static str>,
    bytes: Vec<u8>,
    tail: Option<StreamTail>,
    evidence: Vec<Vec<(u16, Option<u64>)>>,
    follows: Vec<Discontinuity>,
    events: u64,
    sha: String,
}

fn take(b: &mut Imx636<FakeLink>, stop_when: impl Fn(&Took) -> bool, limit: Duration) -> Took {
    let mut t = Took::default();
    let mut follow = Follow::default();
    let mut s = Hashed::default();
    let mut d = decoder();
    let until = Instant::now() + limit;
    let mut stopped = false;
    loop {
        if !stopped && stop_when(&t) {
            b.stop();
            stopped = true;
        }
        assert!(Instant::now() < until, "IMX636_FAKE_CAPTURE_MUST_END_IN_TIME: {:?}", t.kinds);
        let polled = b.poll(Instant::now() + Duration::from_millis(50)).expect("poll");
        match polled {
            Poll::Pending => {}
            Poll::Ended => break,
            Poll::Packet(p) => {
                t.evidence.push(p.evidence.iter().map(|e| (e.counter, e.value)).collect());
                match p.record {
                    Record::Clock { .. } => t.kinds.push("clock"),
                    Record::RawPacket(bytes) => {
                        let f = follow.before(&p);
                        t.follows.push(f);
                        if f != Discontinuity::None {
                            d.finish(&mut s);
                            d = decoder();
                        }
                        d.decode(bytes, &mut s);
                        t.bytes.extend_from_slice(bytes);
                        t.kinds.push("raw");
                    }
                    Record::End { tail, .. } => {
                        t.tail = Some(tail);
                        t.kinds.push("end");
                    }
                    _ => t.kinds.push("other"),
                }
            }
        }
    }
    let a = b.accounting();
    assert!(a.closed() && a.outstanding == 0, "IMX636_EVERY_RECEIVED_BYTE_MUST_BE_PUBLISHED_OR_DECLARED_BY_END: {a:?}");
    d.finish(&mut s);
    t.events = s.events;
    t.sha = format!("{:x}", s.sha.finalize());
    t
}

fn counter(ev: &[(u16, Option<u64>)], id: u16) -> Option<u64> {
    ev.iter().find(|e| e.0 == id).and_then(|e| e.1)
}

fn irregular_cuts(len: usize) -> Vec<usize> {
    let mut cuts = Vec::new();
    let mut at = 0;
    for k in 0.. {
        at += [1024, 16 * 1024, 2, 6 * 1024 + 2, 128 * 1024][k % 5];
        if at >= len {
            break;
        }
        cuts.push(at);
    }
    cuts
}

fn equal_to_file(payload: Vec<u8>) {
    let want = whole(&payload);
    let link = FakeLink::with_cuts(payload.clone(), irregular_cuts(payload.len()));
    let watch = link.clone();
    let mut b = Imx636::open(link, Options { queue: 4096, ..Options::default() }).expect("open the fake camera");
    let t = take(&mut b, |_| watch.exhausted(), Duration::from_secs(30));
    assert_eq!(t.bytes.len(), payload.len(), "IMX636_PUBLISHED_BYTES_MUST_COUNT_THE_STREAM");
    assert!(t.bytes == payload, "IMX636_PUBLISHED_BYTES_MUST_EQUAL_THE_STREAM");
    assert!(want.0 > 0, "the fixture must hold events");
    assert_eq!((t.events, t.sha.clone()), want, "IMX636_CAPTURE_EVENTS_MUST_EQUAL_THE_FILE_DECODE");
    assert_eq!(t.tail, Some(StreamTail::Complete), "IMX636_DRAINED_STOP_MUST_END_COMPLETE");
    assert!(t.follows.iter().all(|&f| f == Discontinuity::None), "IMX636_NO_DROP_MUST_ANNOUNCE_NO_DISCONTINUITY: {:?}", t.follows);
}

#[test]
fn the_capture_of_a_streamed_recording_equals_its_file_decode() {
    equal_to_file(control_fixture());
}

#[test]
fn a_1280x720_recording_streams_byte_exact_and_decodes_equal() {
    let Some(p) = laser_fixture(4 << 20) else {
        eprintln!("NOT RUN: data/laser.raw not under EVENT_VISION_SDK_OPENEB_REF");
        return;
    };
    equal_to_file(p);
}

#[test]
fn residue_before_start_is_drained_counted_and_never_published() {
    let payload = control_fixture();
    let link = FakeLink::new(payload.clone(), 256).stale(vec![0xAB; 3000]);
    let watch = link.clone();
    let mut b = Imx636::open(link, Options::default()).expect("open");
    assert_eq!(b.stale_bytes(), 3000, "IMX636_RESIDUE_MUST_BE_COUNTED");
    let t = take(&mut b, |_| watch.exhausted(), Duration::from_secs(10));
    assert!(t.bytes == payload, "IMX636_RESIDUE_MUST_NOT_BE_PUBLISHED");
    assert_eq!(counter(&t.evidence[1], STALE_BYTES), Some(3000), "IMX636_RESIDUE_MUST_BE_DECLARED");
}

fn wait_for(what: &str, f: impl Fn() -> bool) {
    let until = Instant::now() + Duration::from_secs(10);
    while !f() {
        assert!(Instant::now() < until, "timed out waiting for {what}");
        std::thread::sleep(Duration::from_millis(2));
    }
}

#[test]
fn a_full_queue_drops_transfers_and_declares_them_before_the_next_packet() {
    let payload = control_fixture();
    let chunk = 128;
    let link = FakeLink::new(payload.clone(), chunk).hold(4);
    let watch = link.clone();
    let mut b = Imx636::open(link, Options { queue: 2, ..Options::default() }).expect("open");
    wait_for("four transfers served", || watch.state().transfers == 4);
    let mut kinds = Vec::new();
    let mut ev = Vec::new();
    let mut follow = Follow::default();
    let mut follows = Vec::new();
    let mut raws = 0;
    while raws < 3 {
        if raws == 2 && watch.state().allow == Some(4) {
            watch.release(1);
        }
        if let Poll::Packet(p) = b.poll(Instant::now() + Duration::from_millis(50)).expect("poll") {
            ev.push(p.evidence.iter().map(|e| (e.counter, e.value)).collect::<Vec<_>>());
            if let Record::RawPacket(_) = p.record {
                follows.push(follow.before(&p));
                raws += 1;
            }
            kinds.push(format!("{:?}", std::mem::discriminant(&p.record)));
        }
    }
    assert_eq!(counter(&ev[1], OVERRUN_BYTES), Some(0), "the first queued transfer precedes the drops");
    assert_eq!(counter(ev.last().unwrap(), OVERRUN_BYTES), Some(2 * chunk as u64), "IMX636_OVERRUN_MUST_BE_DECLARED_BEFORE_THE_NEXT_PACKET");
    assert_eq!(counter(ev.last().unwrap(), TIME_BASE_BREAKS), Some(1), "IMX636_OVERRUN_MUST_COUNT_ONE_BREAK_PER_RUN");
    assert_eq!(kinds.len(), 5, "a Clock of unknown continuity opens after the drops: {kinds:?}");
    assert_eq!(follows, [Discontinuity::None, Discontinuity::None, Discontinuity::Gap], "IMX636_OVERRUN_MUST_RESET_THE_SUBSCRIBER_DECODER");
}

#[test]
fn drops_after_the_last_packet_leave_the_end_uncertain() {
    let payload = control_fixture();
    let link = FakeLink::new(payload, 128).hold(5);
    let mut b = Imx636::open(link, Options { queue: 2, ..Options::default() }).expect("open");
    wait_for("three dropped transfers", || b.overrun_bytes() == 3 * 128);
    let t = take(&mut b, |t| t.kinds.len() >= 3, Duration::from_secs(10));
    assert_eq!(t.kinds, ["clock", "raw", "raw", "end"]);
    assert_eq!(counter(t.evidence.last().unwrap(), OVERRUN_BYTES), Some(3 * 128), "IMX636_END_MUST_CARRY_THE_LAST_DROPS");
    assert!(matches!(t.tail, Some(StreamTail::Uncertain(_))), "IMX636_UNPUBLISHED_DROPS_MUST_LEAVE_THE_END_UNCERTAIN: {:?}", t.tail);
}

#[test]
fn bytes_the_camera_still_holds_after_the_cutoff_are_drained_before_end() {
    let payload = control_fixture();
    let link = FakeLink::new(payload.clone(), 128).hold(3).linger(Duration::from_millis(60));
    let mut b = Imx636::open(link, Options::default()).expect("open");
    let t = take(&mut b, |t| t.kinds.len() >= 4, Duration::from_secs(10));
    assert!(t.bytes == payload, "IMX636_STOP_MUST_DRAIN_WHAT_THE_CAMERA_HOLDS: {} of {} bytes", t.bytes.len(), payload.len());
    assert_eq!(t.tail, Some(StreamTail::Complete));
}

#[test]
fn an_unplug_ends_the_capture_with_an_uncertain_tail() {
    let payload = control_fixture();
    let link = FakeLink::new(payload.clone(), 256).unplug_after(3);
    let mut b = Imx636::open(link, Options::default()).expect("open");
    let t = take(&mut b, |_| false, Duration::from_secs(10));
    assert_eq!(t.kinds, ["clock", "raw", "raw", "raw", "end"], "IMX636_UNPLUG_MUST_END_THE_STREAM");
    assert!(t.bytes == payload[..768], "the transfers before the unplug are published whole");
    assert!(matches!(t.tail, Some(StreamTail::Uncertain(_))), "IMX636_UNPLUG_MUST_LEAVE_THE_END_UNCERTAIN: {:?}", t.tail);
    assert!(b.lost().is_some(), "IMX636_UNPLUG_MUST_NAME_THE_LOSS");
    assert!(matches!(b.poll(Instant::now()), Ok(Poll::Ended)));
}

#[test]
fn open_runs_the_reference_sequence_and_starts_output_last() {
    let link = FakeLink::new(control_fixture(), 256);
    let watch = link.clone();
    let mut o = Options::default();
    o.bias_offsets[4] = 10;
    o.bias_offsets[0] = -300;
    let b = Imx636::open(link, o).expect("open");
    assert_eq!(b.serial(), Some("12345678"));
    let writes = watch.state().writes.clone();
    let start: Vec<(u32, u32)> = protocol::start().iter().filter_map(|s| match *s { protocol::Step::Write(a, v) => Some((a, v)), _ => None }).collect();
    assert_eq!(&writes[writes.len() - start.len()..], &start[..], "IMX636_START_MUST_BE_THE_LAST_WRITES");
    let bias = |a: u32| writes.iter().rev().find(|w| w.0 == a).map(|w| w.1);
    assert_eq!(bias(0x1014), Some(protocol::bias_word(FIRMWARE_BIASES[4] + 10)), "IMX636_BIAS_OFFSET_MUST_ADD_TO_THE_FIRMWARE_DEFAULT");
    assert_eq!(bias(0x1000), Some(protocol::bias_word(0)), "IMX636_BIAS_MUST_CLAMP_AT_ZERO");
    assert_eq!(bias(0x7004), Some(0xC5FF), "the external trigger input is enabled by default");
    assert_eq!(writes.iter().filter(|w| w.0 >= 0x6400 && w.0 < 0x6800).count(), 256, "the drop LUT is written whole");
}

#[test]
fn a_camera_that_is_not_an_imx636_is_refused() {
    let link = FakeLink::new(control_fixture(), 256);
    link.state().sensor_type = 0x30;
    let e = Imx636::open(link, Options::default()).err().map(|e| e.to_string());
    assert!(e.as_deref().is_some_and(|e| e.contains("not an IMX636")), "IMX636_OTHER_SENSORS_MUST_BE_REFUSED: {e:?}");
}

#[test]
fn register_frames_match_the_reference_driver() {
    assert_eq!(protocol::write_request(0x9028, 0x2), [2, 1, 1, 0x40, 0x0c, 0, 0, 0, 0, 0, 0, 0, 0x28, 0x90, 0, 0, 2, 0, 0, 0]);
    let mut reply = protocol::read_request(0x1014).to_vec();
    reply[16..20].copy_from_slice(&0x11A1_504Du32.to_le_bytes());
    assert_eq!(protocol::read_reply(0x1014, &reply).unwrap(), 0x11A1_504D);
    reply[12] ^= 1;
    assert!(protocol::read_reply(0x1014, &reply).is_err(), "IMX636_MISMATCHED_REPLY_MUST_BE_REFUSED");
    assert_eq!(protocol::bias_word(0x4D), 0x11A1_004D);
    assert_eq!(protocol::init(false).last(), Some(&protocol::Step::Write(0x7004, 0xC1FF)));
}

#[test]
fn a_restart_opens_a_new_boot_from_seq_one() {
    let payload = control_fixture();
    let link = FakeLink::new(payload.clone(), 256);
    let watch = link.clone();
    let mut b = Imx636::open(link, Options::default()).expect("open");
    let first = take(&mut b, |_| watch.exhausted(), Duration::from_secs(10));
    assert_eq!(first.tail, Some(StreamTail::Complete));
    {
        let mut s = watch.state();
        s.at = 0;
        s.transfers = 0;
    }
    b.restart().expect("restart");
    assert_eq!(b.contract().identity.boot.0, 2);
    let second = take(&mut b, |_| watch.exhausted(), Duration::from_secs(10));
    assert!(second.bytes == payload, "IMX636_RESTART_MUST_STREAM_AGAIN");
}

#[test]
fn the_bytes_of_a_failed_completion_are_published_before_the_loss() {
    let payload = control_fixture();
    let link = FakeLink::new(payload.clone(), 256).unplug_after(3).partial_at_unplug(100);
    let mut b = Imx636::open(link, Options::default()).expect("open");
    let t = take(&mut b, |_| false, Duration::from_secs(10));
    assert!(t.bytes == payload[..868], "IMX636_ERRORED_COMPLETION_BYTES_MUST_BE_PUBLISHED: {} bytes", t.bytes.len());
    assert!(matches!(t.tail, Some(StreamTail::Uncertain(_))));
    let a = b.accounting();
    assert_eq!((a.received, a.published, a.declared(), a.outstanding), (868, 868, 0, 0), "{a:?}");
}

#[test]
fn the_tap_counts_every_received_byte_before_queue_admission() {
    let payload = control_fixture();
    let link = FakeLink::new(payload, 128).hold(5);
    let meter = Meter::default();
    let mut b = Imx636::open_tapped(link, Options { queue: 2, ..Options::default() }, meter.tap()).expect("open");
    wait_for("three dropped transfers", || b.overrun_bytes() == 3 * 128);
    assert_eq!(meter.units(), 5 * 128, "IMX636_TAP_MUST_COUNT_BEFORE_QUEUE_ADMISSION");
    let t = take(&mut b, |t| t.kinds.len() >= 3, Duration::from_secs(10));
    let a = b.accounting();
    assert_eq!((a.received, a.published, a.overrun), (5 * 128, t.bytes.len() as u64, 3 * 128), "{a:?}");
    assert_eq!(meter.units(), a.received);
}

#[test]
fn a_camera_that_keeps_streaming_after_the_cutoff_ends_by_the_drain_deadline() {
    let payload = control_fixture();
    let link = FakeLink::new(payload, 256).endless_and_deaf();
    let mut b = Imx636::open(link, Options { drain: Duration::from_millis(300), ..Options::default() }).expect("open");
    let stopped = Instant::now();
    let t = take(&mut b, |t| t.kinds.len() >= 4, Duration::from_secs(5));
    assert!(stopped.elapsed() < Duration::from_secs(3), "IMX636_STOP_MUST_END_BY_ITS_DRAIN_DEADLINE: {:?}", stopped.elapsed());
    assert!(matches!(t.tail, Some(StreamTail::Uncertain(_))), "IMX636_UNQUIET_STOP_MUST_END_UNCERTAIN: {:?}", t.tail);
}

#[test]
fn no_poll_blocks_past_its_deadline_while_the_camera_is_slow_to_stop() {
    let payload = control_fixture();
    let link = FakeLink::new(payload.clone(), 256);
    let watch = link.clone();
    let mut b = Imx636::open(link, Options::default()).expect("open");
    wait_for("the stream served", || watch.exhausted());
    watch.state().slow = Some(Duration::from_millis(80));
    b.stop();
    let until = Instant::now() + Duration::from_secs(10);
    let (mut worst, mut bytes, mut tail) = (Duration::ZERO, Vec::new(), None);
    loop {
        assert!(Instant::now() < until, "IMX636_SLOW_STOP_MUST_END_IN_TIME");
        let at = Instant::now();
        let polled = b.poll(at + Duration::from_millis(20)).expect("poll");
        worst = worst.max(at.elapsed());
        match polled {
            Poll::Ended => break,
            Poll::Packet(p) => match p.record {
                Record::RawPacket(r) => bytes.extend_from_slice(r),
                Record::End { tail: t, .. } => tail = Some(t),
                _ => {}
            },
            Poll::Pending => {}
        }
    }
    assert!(worst < Duration::from_millis(70).mul_f64(ci_time_scale()), "IMX636_POLL_MUST_KEEP_ITS_DEADLINE_DURING_STOP: {worst:?}");
    assert!(bytes == payload);
    assert_eq!(tail, Some(StreamTail::Complete));
}

#[test]
fn teardown_failures_are_kept_and_reach_the_end() {
    let payload = control_fixture();
    let link = FakeLink::new(payload, 256);
    let watch = link.clone();
    let mut b = Imx636::open(link, Options { drain: Duration::from_millis(200), ..Options::default() }).expect("open");
    wait_for("the stream served", || watch.exhausted());
    watch.state().fail_commands = true;
    let t = take(&mut b, |_| true, Duration::from_secs(10));
    assert!(matches!(t.tail, Some(StreamTail::Uncertain(_))), "a failed cutoff cannot end complete: {:?}", t.tail);
    let errors = b.teardown_errors().join("; ");
    assert!(errors.contains("cutoff") && errors.contains("destroy"), "IMX636_TEARDOWN_FAILURES_MUST_BE_KEPT: {errors}");
    assert!(counter(t.evidence.last().unwrap(), TEARDOWN_ERRORS).is_some_and(|n| n >= 2), "IMX636_TEARDOWN_FAILURES_MUST_REACH_THE_END: {:?}", t.evidence.last());
}

#[test]
fn transfers_cancelled_at_stop_are_collected_before_end() {
    let payload = control_fixture();
    let link = FakeLink::new(payload.clone(), 256).hold(2).cancel_holds(100);
    let mut b = Imx636::open(link, Options::default()).expect("open");
    let t = take(&mut b, |t| t.kinds.len() >= 3, Duration::from_secs(10));
    assert!(t.bytes == payload[..612], "IMX636_CANCELLED_TRANSFER_BYTES_MUST_BE_PUBLISHED: {} bytes", t.bytes.len());
    assert_eq!(t.tail, Some(StreamTail::Complete));
}

#[test]
fn a_register_write_whose_reply_does_not_echo_it_is_refused() {
    let link = FakeLink::new(control_fixture(), 256);
    link.state().bad_write_reply = Some(0x1014);
    let e = Imx636::open(link, Options::default()).err().map(|e| e.to_string());
    assert!(e.as_deref().is_some_and(|e| e.contains("mismatched device or address")), "IMX636_WRITE_REPLIES_MUST_BE_VERIFIED: {e:?}");
}

#[test]
fn the_hot_pixel_mask_is_programmed_and_declared_never_cleared() {
    use unievent_backend_imx636::capture::{read_mask, record, MASK_KEY};
    use unievent_evidence::Cause;
    let mask = read_mask(include_str!("hot_pixels.csv")).expect("the fixture parses");
    assert_eq!(mask.len(), 9);
    let link = FakeLink::new(control_fixture(), 256);
    let watch = link.clone();
    let b = Imx636::open(link, Options { mask: mask.clone(), ..Options::default() }).expect("open");
    let slots: Vec<u32> = (0..64u32).map(|i| watch.state().regs.get(&(0x9100 + 4 * i)).copied().unwrap_or(0)).collect();
    let want: Vec<u32> = (0..64).map(|i| mask.get(i).map_or(0, |&(x, y)| 1 << 31 | u32::from(y) << 16 | u32::from(x))).collect();
    assert_eq!(slots, want, "IMX636_MASK_MUST_BE_PROGRAMMED");
    let mut out = Vec::new();
    let s = record(b, &mut out, Duration::from_millis(300)).expect("record");
    let mut r = &out[..];
    let h = RawHeader::read(&mut r).expect("header");
    assert_eq!(h.get(MASK_KEY), Some("975:31,180:637,883:66,839:87,635:466,394:460,330:640,248:190,66:652"), "IMX636_MASK_MUST_BE_IN_THE_RECORDING");
    assert!(s.ledger.records().iter().any(|r| r.cause == Cause::IntentionalFilter), "IMX636_MASK_MUST_BE_DECLARED_IN_THE_LEDGER: {}", s.report());
    assert!(s.declared() && s.ledger.state() == unievent_evidence::LedgerState::LossyDeclared && s.exit_code() == 1, "a declared mask leaves the capture lossy, declared: {}", s.report());
    assert!(Imx636::open(FakeLink::new(control_fixture(), 256), Options { mask: vec![(1280, 0)], ..Options::default() }).is_err(), "a pixel off the sensor is refused");
}

type Seen = (&'static str, u64, Option<(u64, u64)>, Option<unievent_contract::ClockReason>, Vec<u8>);

fn packets(b: &mut Imx636<FakeLink>, release: impl Fn(usize) -> bool) -> Vec<Seen> {
    let mut out = Vec::new();
    let until = Instant::now() + Duration::from_secs(10);
    let mut stopped = false;
    loop {
        assert!(Instant::now() < until, "IMX636_EPOCH_CAPTURE_MUST_END_IN_TIME");
        let raws = out.iter().filter(|p: &&Seen| p.0 == "raw").count();
        if !stopped && release(raws) {
            b.stop();
            stopped = true;
        }
        match b.poll(Instant::now() + Duration::from_millis(20)).expect("poll") {
            Poll::Ended => return out,
            Poll::Pending => {}
            Poll::Packet(p) => out.push(match p.record {
                Record::Clock { reason, .. } => ("clock", p.clock_epoch.0, p.ticks, Some(reason), Vec::new()),
                Record::RawPacket(r) => ("raw", p.clock_epoch.0, p.ticks, None, r.to_vec()),
                _ => ("other", p.clock_epoch.0, p.ticks, None, Vec::new()),
            }),
        }
    }
}

fn evt3(words: &[u16]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

#[test]
fn a_sensor_clock_reset_opens_a_new_epoch_as_the_shared_decoder_does() {
    let words: Vec<u16> = [0x8100, 0x0005, 0x2010, 0x8101, 0x2011, 0x8050, 0x2012, 0x8051, 0x2013, 0x8FFF, 0x2014, 0x8001, 0x2015].to_vec();
    let link = FakeLink::new(evt3(&words), 1 << 16);
    let watch = link.clone();
    let mut b = Imx636::open(link, Options::default()).expect("open");
    wait_for("the stream served", || watch.exhausted());
    let ps = packets(&mut b, |_| true);
    let kinds: Vec<(&str, u64)> = ps.iter().map(|p| (p.0, p.1)).collect();
    assert_eq!(kinds.get(..4), Some(&[("clock", 1), ("raw", 1), ("clock", 2), ("raw", 2)][..]), "IMX636_A_CLOCK_RESET_MUST_OPEN_A_NEW_EPOCH: {ps:?}");
    assert_eq!(ps[2].3, Some(unievent_contract::ClockReason::Reset));
    assert_eq!(ps[1].2, Some((0x100 << 12, (0x101 << 12) + 0xFFF)), "{ps:?}");
    assert_eq!(ps[3].2, Some((0x050 << 12, (1 << 24 | 0x001 << 12) + 0xFFF)), "IMX636_A_WRAP_MUST_COUNT_AS_THE_DECODER_COUNTS_IT: {ps:?}");
}

#[test]
fn a_clock_reset_word_split_across_transfers_is_published_only_in_its_new_epoch() {
    let words: Vec<u16> = [0x8100, 0x0005, 0x2010, 0x8101, 0x2011, 0x8050, 0x2012, 0x8051, 0x2013].to_vec();
    let payload = evt3(&words);
    let link = FakeLink::with_cuts(payload.clone(), vec![11, 15]);
    let watch = link.clone();
    let mut b = Imx636::open(link, Options::default()).expect("open");
    wait_for("the stream served", || watch.exhausted());
    let ps = packets(&mut b, |_| true);
    let kinds: Vec<(&str, u64)> = ps.iter().map(|p| (p.0, p.1)).collect();
    let old: Vec<u8> = ps.iter().filter(|p| p.0 == "raw" && p.1 == 1).flat_map(|p| p.4.clone()).collect();
    let new: Vec<u8> = ps.iter().filter(|p| p.0 == "raw" && p.1 == 2).flat_map(|p| p.4.clone()).collect();
    assert_eq!(old, payload[..10], "IMX636_A_SPLIT_RESET_WORD_MUST_NOT_BE_PUBLISHED_IN_THE_OLD_EPOCH: {kinds:?}");
    assert_eq!(new, payload[10..], "IMX636_A_SPLIT_RESET_WORD_MUST_OPEN_THE_NEW_EPOCH: {kinds:?}");
    let reset = ps.iter().position(|p| p.0 == "clock" && p.1 == 2).expect("a second epoch");
    assert_eq!(ps[reset].3, Some(unievent_contract::ClockReason::Reset), "{kinds:?}");
    assert!(ps[..reset].iter().all(|p| p.1 == 1) && ps[reset..].iter().all(|p| p.1 == 2), "{kinds:?}");
    assert_eq!(ps.iter().find(|p| p.0 == "raw" && p.1 == 2).and_then(|p| p.2).map(|t| t.0), Some(0x050 << 12), "IMX636_THE_NEW_EPOCH_MUST_START_AT_THE_RESET_TICK: {ps:?}");
}

#[test]
fn a_drop_invalidates_the_clock_and_opens_an_epoch_of_unknown_continuity() {
    let mut words = vec![0x8100u16, 0x0005];
    for i in 0..400u16 {
        words.extend([0x8100 + (i >> 4), 0x2000 | (i & 0x3FF)]);
    }
    let payload = evt3(&words);
    let cuts: Vec<usize> = (1..12).map(|k| k * 129).collect();
    let link = FakeLink::with_cuts(payload, cuts).hold(4);
    let watch = link.clone();
    let mut b = Imx636::open(link, Options { queue: 2, ..Options::default() }).expect("open");
    wait_for("two dropped transfers", || b.overrun_bytes() > 0);
    let ps = packets(&mut b, |raws| {
        if raws == 2 && watch.state().allow == Some(4) {
            watch.release(100);
        }
        watch.exhausted()
    });
    let at = ps.iter().position(|p| p.0 == "clock" && p.1 == 2);
    assert!(at.is_some(), "IMX636_A_DROP_MUST_OPEN_AN_EPOCH_OF_UNKNOWN_CONTINUITY: {ps:?}");
    let at = at.unwrap();
    assert_eq!(ps[at].3, Some(unievent_contract::ClockReason::Unknown), "{ps:?}");
    assert_eq!(ps[at - 1].0, "raw");
    assert!(ps[at + 1..].windows(2).all(|w| w[1].1 >= w[0].1), "{ps:?}");
    assert!(ps[at + 1..].iter().all(|p| p.1 >= 2), "{ps:?}");
    assert!(ps[at + 1..].iter().filter(|p| p.0 == "clock").all(|p| p.3 == Some(unievent_contract::ClockReason::Unknown)), "IMX636_EVERY_LATER_DROP_OPENS_AN_UNKNOWN_EPOCH: {ps:?}");
    let after = &ps[at + 1];
    let high = after.4.chunks_exact(2).map(|w| u16::from_le_bytes([w[0], w[1]])).find(|w| w >> 12 == 0x8).expect("a TIME_HIGH after the drop");
    assert_eq!(after.2.map(|t| t.0), Some(u64::from(high & 0xFFF) << 12), "IMX636_A_DROP_MUST_INVALIDATE_THE_CARRY_AND_HIGH");
}

#[test]
fn a_vendor_marker_cut_by_the_stop_is_a_declared_empty_tail_and_cd_bits_are_not() {
    use unievent_backend_imx636::capture::record;
    use unievent_evidence::Cause;
    let run = |extra: &[u16]| {
        let mut p = control_fixture();
        p.extend(extra.iter().flat_map(|w| w.to_le_bytes()));
        let b = Imx636::open(FakeLink::new(p, 256), Options::default()).expect("open");
        record(b, &mut Vec::new(), Duration::from_millis(300)).expect("record")
    };
    let s = run(&[0xE020]);
    assert!(s.ledger.records().iter().any(|r| r.cause == Cause::VerifiedEmptyTail && r.bytes == 2), "{}", s.report());
    assert!(s.declared(), "IMX636_A_VENDOR_MARKER_CUT_BY_THE_STOP_MUST_NOT_FAIL_THE_CAPTURE: {}", s.report());
    let s = run(&[0x40F0]);
    assert_eq!(s.exit_code(), 1, "IMX636_CD_BITS_CUT_BY_THE_STOP_MUST_STAY_A_LOSS: {}", s.report());
    assert!(s.ledger.records().iter().any(|r| r.cause == Cause::InvalidVectorBase) && !s.ledger.records().iter().any(|r| r.cause == Cause::VerifiedEmptyTail), "{}", s.report());
}

#[test]
fn the_file_reader_sees_the_stopping_tail_exactly_as_the_capture_declared_it() {
    use unievent_backend_imx636::capture::{record, write_sidecar};
    use unievent_evidence::{Cause, LossRecord};
    let mut p = control_fixture();
    p.extend(0xE020u16.to_le_bytes());
    let b = Imx636::open(FakeLink::new(p, 256), Options::default()).expect("open");
    let mut out = Vec::new();
    let s = record(b, &mut out, Duration::from_millis(300)).expect("record");
    let dir = std::env::temp_dir().join(format!("imx636_tail_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let raw = dir.join("tail.raw");
    std::fs::write(&raw, &out).unwrap();
    write_sidecar(&raw, &s).unwrap();
    let file = unievent_raw::RawReader::open(&raw).and_then(|mut r| r.read_all()).map(|(_, l)| l);
    let mut swapped = out.clone();
    let n = swapped.len();
    swapped[n - 2..].copy_from_slice(&0x40F0u16.to_le_bytes());
    std::fs::write(&raw, &swapped).unwrap();
    let cd = unievent_raw::RawReader::open(&raw).and_then(|mut r| r.read_all()).map(|(_, l)| l);
    std::fs::remove_dir_all(&dir).unwrap();
    let file = file.expect("the file reads");
    let tail = |l: &unievent_evidence::LossLedger| -> Vec<LossRecord> { l.records().into_iter().filter(|r| matches!(r.cause, Cause::VerifiedEmptyTail | Cause::TruncatedStream)).collect() };
    assert_eq!(tail(&file), tail(&s.ledger), "IMX636_FILE_AND_LIVE_TAILS_MUST_AGREE_BYTE_FOR_BYTE: live {} file {}", s.ledger.to_json(), file.to_json());
    assert!(file.is_clean_except_declared(), "IMX636_A_DECLARED_STOPPING_TAIL_MUST_LEAVE_THE_FILE_CLEAN: {}", file.to_json());
    let cd = cd.expect("the swapped file reads");
    assert!(cd.records().iter().any(|r| r.cause == Cause::InvalidVectorBase) && !cd.records().iter().any(|r| r.cause == Cause::VerifiedEmptyTail) && !cd.is_clean_except_declared(), "IMX636_A_TAIL_THAT_IS_NOT_THE_DECLARED_ONE_MUST_STAY_A_LOSS: {}", cd.to_json());
}

#[test]
fn a_transport_error_still_stops_and_destroys_the_sensor_without_blocking_a_poll() {
    let payload = control_fixture();
    let link = FakeLink::new(payload, 256).fail_stream_after(3, std::io::ErrorKind::TimedOut);
    let watch = link.clone();
    let mut b = Imx636::open(link, Options::default()).expect("open");
    let before = watch.state().writes.len();
    watch.state().slow = Some(Duration::from_millis(20));
    let until = Instant::now() + Duration::from_secs(10);
    let (mut worst, mut tail, mut last) = (Duration::ZERO, None, Vec::new());
    loop {
        assert!(Instant::now() < until, "IMX636_ERROR_TEARDOWN_MUST_END_IN_TIME");
        let at = Instant::now();
        let polled = b.poll(at + Duration::from_millis(20)).expect("poll");
        worst = worst.max(at.elapsed());
        match polled {
            Poll::Ended => break,
            Poll::Packet(p) => {
                if let Record::End { tail: t, .. } = p.record {
                    tail = Some(t);
                    last = p.evidence.iter().map(|e| (e.counter, e.value)).collect();
                }
            }
            Poll::Pending => {}
        }
    }
    assert!(b.lost().is_some_and(|e| e.contains("fake transfer failed")), "{:?}", b.lost());
    assert!(matches!(tail, Some(StreamTail::Uncertain(_))), "{tail:?}");
    let writes = watch.state().writes[before..].to_vec();
    assert!(writes.contains(&(protocol::RO_CTRL, protocol::OUTPUT_DISABLE)), "IMX636_A_TRANSPORT_ERROR_MUST_STILL_STOP_THE_SENSOR: {} writes after the error", writes.len());
    assert_eq!(writes.last(), Some(&(0xB07C, 0)), "IMX636_A_TRANSPORT_ERROR_MUST_STILL_DESTROY: {} writes after the error", writes.len());
    assert_eq!(counter(&last, TEARDOWN_ERRORS), Some(0), "the stop after the error succeeded");
    assert!(worst < Duration::from_millis(70).mul_f64(ci_time_scale()), "IMX636_ERROR_TEARDOWN_MUST_KEEP_THE_POLL_DEADLINE: {worst:?}");
}

#[test]
fn transfers_still_in_flight_after_the_collection_are_reported() {
    let payload = control_fixture();
    let link = FakeLink::new(payload, 256).hold(2).never_complete(3);
    let mut b = Imx636::open(link, Options::default()).expect("open");
    let t = take(&mut b, |t| t.kinds.len() >= 3, Duration::from_secs(10));
    assert!(matches!(t.tail, Some(StreamTail::Uncertain(_))), "{:?}", t.tail);
    let errors = b.teardown_errors().join("; ");
    assert!(errors.contains("3 bulk transfers were still in flight"), "IMX636_UNRESOLVED_TRANSFERS_MUST_BE_REPORTED: {errors:?}");
    assert!(counter(t.evidence.last().unwrap(), TEARDOWN_ERRORS).is_some_and(|n| n >= 1), "IMX636_UNRESOLVED_TRANSFERS_MUST_REACH_THE_END: {:?}", t.evidence.last());
}
