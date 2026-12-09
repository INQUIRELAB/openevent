use std::io::{self, Write};
use std::path::PathBuf;
use std::sync::mpsc::{channel, Receiver};
use std::time::Duration;
use unievent_backend_imx636::capture::{record, record_tee, write_sidecar, Counted, Summary};
use unievent_backend_imx636::fake::FakeLink;
use unievent_backend_imx636::{Imx636, Options};
use unievent_evidence::{Cause, Stage};
use unievent_contract::StreamTail;
use unievent_raw::RawHeader;

fn control_fixture() -> Vec<u8> {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../unievent-raw/fixtures/fault_detect_evt3_control.raw");
    let file = std::fs::read(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
    let mut r = &file[..];
    let h = RawHeader::read(&mut r).unwrap();
    file[h.header_bytes as usize..].to_vec()
}

struct Gated {
    gate: Receiver<()>,
    entered: std::sync::mpsc::Sender<()>,
    open: bool,
    buf: Vec<u8>,
}

impl Write for Gated {
    fn write(&mut self, b: &[u8]) -> io::Result<usize> {
        if !self.open {
            let _ = self.entered.send(());
            let _ = self.gate.recv();
            self.open = true;
        }
        self.buf.extend_from_slice(b);
        Ok(b.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

struct Slow(Vec<u8>, Duration);

impl Write for Slow {
    fn write(&mut self, b: &[u8]) -> io::Result<usize> {
        std::thread::sleep(self.1);
        self.0.extend_from_slice(b);
        Ok(b.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn two_sinks<W: Write + Send + 'static>(payload: &[u8], transfer: usize, tee_queue: usize, w: W, ready: Option<Receiver<()>>, after_main: impl FnOnce()) -> (Summary, Vec<u8>, Summary, W) {
    let link = FakeLink::new(payload.to_vec(), transfer);
    let held = ready.as_ref().map(|_| link.clone().hold(0));
    let mut b = Imx636::open(link, Options { tee: tee_queue, ..Options::default() }).unwrap();
    let q = b.take_tee().expect("tee queue");
    let (serial, mask) = (b.serial().map(str::to_string), b.mask().to_vec());
    let tee = std::thread::spawn(move || {
        let mut w = w;
        let s = record_tee(q, serial.as_deref(), mask, &mut w).unwrap();
        (s, w)
    });
    if let (Some(r), Some(l)) = (ready, held) {
        r.recv().unwrap();
        l.release(payload.len());
    }
    let mut a = Vec::new();
    let sa = record(b, &mut a, Duration::from_millis(400)).unwrap();
    after_main();
    let (sb, w) = tee.join().unwrap();
    (sa, a, sb, w)
}

fn transport_overflow(s: &Summary) -> u64 {
    s.ledger.records().iter().filter(|r| matches!(r.stage, Stage::Transport | Stage::Io) && r.cause == Cause::QueueOverflow).map(|r| r.bytes).sum()
}

fn overflow_events(s: &Summary) -> (u64, Option<u64>) {
    let r: Vec<_> = s.ledger.records().into_iter().filter(|r| r.cause == Cause::QueueOverflow).collect();
    assert!(!r.is_empty(), "OVERFLOW_RECORDED: {}", s.report());
    (r.iter().map(|r| r.events.lo()).sum(), r.iter().map(|r| r.events.hi()).sum())
}

fn file_bound(bytes: &[u8], s: &Summary, name: &str) -> Vec<(u64, u64, Option<u64>)> {
    let dir = std::env::temp_dir().join(format!("imx636_tee_{}_{name}_bound", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let raw = dir.join("b.raw");
    std::fs::write(&raw, bytes).unwrap();
    write_sidecar(&raw, s).unwrap();
    let mut r = unievent_raw::RawReader::open(&raw).unwrap();
    r.decode_all(&mut Counted::default()).unwrap();
    let v = r.ledger().records().iter().filter(|x| x.cause == Cause::QueueOverflow).map(|x| (x.bytes, x.events.lo(), x.events.hi())).collect();
    std::fs::remove_dir_all(&dir).unwrap();
    v
}

fn check_bound(sa: &Summary, sb: &Summary, b: &[u8], name: &str) {
    let truth = sa.events - sb.events;
    let (lo, hi) = overflow_events(sb);
    assert_eq!((lo, hi), (sb.drops.events, Some(sb.drops.events)), "OVERFLOW_EVENTS_MUST_BE_THE_COUNT: {}", sb.report());
    let (blo, bhi) = sb.events_bound();
    assert!(blo <= truth && bhi.is_some_and(|h| truth <= h), "SESSION_BOUND_MUST_HOLD_THE_TRUE_LOSS: truth={truth} bound=[{blo},{bhi:?}] {}", sb.report());
    assert_eq!(truth, sb.drops.events + sb.resync_events, "TRUE_LOSS_MUST_EQUAL_COUNTED_DROPS_PLUS_RESYNC: {}", sb.report());
    let f = file_bound(b, sb, name);
    assert!(!f.is_empty() && f.iter().all(|&(_, l, h)| h == Some(l)), "FILE_BREAKS_MUST_BE_EXACT: {f:?}");
    assert_eq!(f.iter().map(|x| x.0).sum::<u64>(), sb.overrun_bytes, "FILE_BREAKS_MUST_DECLARE_EVERY_BYTE: {f:?}");
    assert_eq!(f.iter().map(|x| x.1).sum::<u64>(), sb.drops.events, "FILE_EVENTS_MUST_EQUAL_THE_LIVE_COUNT: {f:?}");
    let line = sb.report().lines().find(|l| l.starts_with("lost=")).unwrap().to_string();
    assert!(line != "lost=none" && line.contains("_overrun bytes="), "REPORT_MUST_NAME_DECLARED_LOSS: {line}");
    eprintln!("BOUND {name}: dropped_bytes={} truth_events={truth} counted={} resync={} io_bytes={} file_breaks={}", sb.overrun_bytes, sb.drops.events, sb.resync_events, sb.drops.io_bytes, f.len());
}

fn decode_file(bytes: &[u8], s: &Summary, name: &str) -> (u64, u64) {
    let dir = std::env::temp_dir().join(format!("imx636_tee_{}_{name}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let raw = dir.join("b.raw");
    std::fs::write(&raw, bytes).unwrap();
    write_sidecar(&raw, s).unwrap();
    let mut r = unievent_raw::RawReader::open(&raw).unwrap();
    let mut n = Counted::default();
    r.decode_all(&mut n).unwrap();
    let declared = r.ledger().records().iter().filter(|x| x.cause == Cause::QueueOverflow).map(|x| x.bytes).sum();
    std::fs::remove_dir_all(&dir).unwrap();
    (n.0, declared)
}

#[test]
fn tee_blocked_writer_declares_its_drops_while_the_main_sink_loses_nothing() {
    let p = control_fixture();
    let ((open, gate), (entered, ready)) = (channel(), channel());
    let (sa, a, sb, w) = two_sinks(&p, 32, 1, Gated { gate, entered, open: false, buf: Vec::new() }, Some(ready), move || open.send(()).unwrap());
    let b = w.buf;
    assert_eq!((sa.overrun_bytes, sa.lane_lost, sa.refused), (0, 0, 0), "MAIN_SINK_MUST_LOSE_NOTHING: {}", sa.report());
    assert_eq!(sa.exit_code(), 0, "MAIN_SINK_MUST_BE_CLEAN: {}", sa.report());
    let mut r = &a[..];
    let h = RawHeader::read(&mut r).unwrap();
    assert!(a[h.header_bytes as usize..] == p[..], "MAIN_SINK_MUST_HOLD_THE_STREAM");
    assert!(sb.overrun_bytes > 0, "TEE_MUST_DROP_WHEN_ITS_QUEUE_IS_FULL: {}", sb.report());
    assert_eq!(sb.overrun_bytes % 32, 0, "TEE_MUST_DROP_WHOLE_TRANSFERS: {}", sb.report());
    assert_eq!(transport_overflow(&sb), sb.overrun_bytes, "TEE_LEDGER_MUST_DECLARE_ITS_DROPS: {}", sb.report());
    assert_eq!(sb.exit_code(), 1, "TEE_WITH_DROPS_MUST_EXIT_1: {}", sb.report());
    assert_eq!((a.len() - b.len()) as u64, sb.overrun_bytes, "DECLARED_BYTES_MUST_EQUAL_THE_SIZE_DIFFERENCE");
    assert_eq!(sb.bytes + sb.overrun_bytes, sa.bytes, "TEE_BYTES_PLUS_DROPS_MUST_EQUAL_MAIN_BYTES");
    assert!(sb.events < sa.events, "TEE_MUST_HOLD_FEWER_EVENTS: {} vs {}", sb.events, sa.events);
    let (events, declared) = decode_file(&b, &sb, "blocked");
    assert_eq!(events, sb.events, "TEE_FILE_DECODE_MUST_EQUAL_ITS_LIVE_DECODE");
    assert_eq!(declared, sb.overrun_bytes, "TEE_FILE_MUST_DECLARE_EVERY_DROPPED_BYTE");
    assert!(sb.drops.io_bytes * 2 > sb.overrun_bytes && sb.drops.io_bytes <= sb.overrun_bytes, "A_WRITER_BLOCKED_IN_WRITE_MUST_BE_BLAMED_ON_STORAGE: {}", sb.report());
    check_bound(&sa, &sb, &b, "blocked");
}

#[test]
fn tee_slow_writer_declares_its_drops_while_the_main_sink_loses_nothing() {
    let p = control_fixture();
    let (sa, a, sb, w) = two_sinks(&p, 16, 1, Slow(Vec::new(), Duration::from_millis(5)), None, || {});
    let b = w.0;
    assert_eq!((sa.overrun_bytes, sa.lane_lost, sa.exit_code()), (0, 0, 0), "MAIN_SINK_MUST_LOSE_NOTHING: {}", sa.report());
    assert!(sb.overrun_bytes > 0, "SLOW_TEE_MUST_DROP: {}", sb.report());
    assert_eq!(transport_overflow(&sb), sb.overrun_bytes, "TEE_LEDGER_MUST_DECLARE_ITS_DROPS: {}", sb.report());
    assert_eq!((a.len() - b.len()) as u64, sb.overrun_bytes, "DECLARED_BYTES_MUST_EQUAL_THE_SIZE_DIFFERENCE");
    check_bound(&sa, &sb, &b, "slow");
}

#[test]
fn tee_bound_holds_over_throttle_sweep() {
    let p = control_fixture();
    let mut lossy = 0;
    for (transfer, ms) in [(16, 1), (16, 2), (32, 1), (32, 3), (64, 2), (128, 1)] {
        let (sa, _, sb, w) = two_sinks(&p, transfer, 1, Slow(Vec::new(), Duration::from_millis(ms)), None, || {});
        assert_eq!(sa.exit_code(), 0, "{}", sa.report());
        if sb.overrun_bytes > 0 {
            lossy += 1;
            check_bound(&sa, &sb, &w.0, &format!("t{transfer}_ms{ms}"));
        }
    }
    assert!(lossy >= 3, "SWEEP_MUST_LOSE_IN_SEVERAL_RUNS: {lossy}");
}

#[test]
fn tee_with_room_is_a_byte_identical_copy() {
    let p = control_fixture();
    let (sa, a, sb, b) = two_sinks(&p, 32, 256, Vec::new(), None, || {});
    assert_eq!(sa.exit_code(), 0, "{}", sa.report());
    assert_eq!(sb.exit_code(), 0, "TEE_WITH_ROOM_MUST_BE_CLEAN: {}", sb.report());
    assert!(a == b, "TEE_WITH_ROOM_MUST_EQUAL_THE_MAIN_FILE");
    assert_eq!((sb.events, sb.overrun_bytes), (sa.events, 0));
    assert!(sb.report().contains("
lost=none
"), "CLEAN_TEE_REPORTS_NONE: {}", sb.report());
}

#[test]
fn transfers_still_in_flight_leave_both_sinks_uncertain() {
    let link = FakeLink::new(control_fixture(), 256).hold(2).never_complete(3);
    let mut b = Imx636::open(link, Options { tee: 64, ..Options::default() }).unwrap();
    let q = b.take_tee().expect("tee queue");
    let (serial, mask) = (b.serial().map(str::to_string), b.mask().to_vec());
    let tee = std::thread::spawn(move || record_tee(q, serial.as_deref(), mask, &mut Vec::new()).unwrap());
    let sa = record(b, &mut Vec::new(), Duration::from_millis(400)).unwrap();
    let sb = tee.join().unwrap();
    assert!(!sa.declared(), "MAIN_WITH_UNRESOLVED_TRANSFERS_MUST_NOT_BE_DECLARED: {}", sa.report());
    assert!(sb.tail != Some(StreamTail::Complete) && sb.lost.is_some() && !sb.declared(), "TEE_WITH_UNRESOLVED_TRANSFERS_MUST_NOT_BE_COMPLETE: {}", sb.report());
}
