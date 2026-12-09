#![cfg(target_os = "linux")]
#[allow(dead_code)]
#[path = "../src/live.rs"]
mod live;
type R = Result<(), Box<dyn std::error::Error>>;
fn usage_error(message: impl Into<String>) -> Box<dyn std::error::Error> {
    message.into().into()
}
use std::cell::{Cell, RefCell};
use std::io::{self, Write};
use std::rc::Rc;
struct FailedWriter {
    calls: usize,
}
impl Write for FailedWriter {
    fn write(&mut self, _: &[u8]) -> io::Result<usize> {
        self.calls += 1;
        Err(io::Error::other("recording device full"))
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}
#[test]
fn today_live_write_error_stops_before_next_packet() {
    let mut writer = FailedWriter { calls: 0 };
    let mut error = None;
    let mut unwritten = 0;
    let stopped = Cell::new(0);
    let mut packets = 0;
    for _ in 0..10 {
        packets += 1;
        if !live::record_payload_or_stop(
            Some(&mut writer),
            b"packet",
            &mut error,
            &mut unwritten,
            || stopped.set(stopped.get() + 1),
        ) {
            break;
        }
    }
    assert_eq!(
        (packets, writer.calls, stopped.get(), unwritten),
        (1, 1, 1, 6),
        "live callback continued after the first write error"
    );
    assert!(error.unwrap().to_string().contains("recording device full"));
}
struct DurableWriter {
    log: Rc<RefCell<Vec<&'static str>>>,
    fail_sync: bool,
}
impl Write for DurableWriter {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.log.borrow_mut().push("write");
        Ok(bytes.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        self.log.borrow_mut().push("flush");
        Ok(())
    }
}
impl live::SyncOutput for DurableWriter {
    fn sync_output(&self) -> io::Result<()> {
        self.log.borrow_mut().push("sync");
        if self.fail_sync {
            Err(io::Error::other("fsync failed"))
        } else {
            Ok(())
        }
    }
}
#[test]
fn today_live_output_syncs_before_rename() {
    let log = Rc::new(RefCell::new(Vec::new()));
    let mut writer = io::BufWriter::new(DurableWriter {
        log: log.clone(),
        fail_sync: false,
    });
    writer.write_all(b"payload").unwrap();
    live::finish_recording(&mut writer, || {
        log.borrow_mut().push("rename");
        Ok(())
    })
    .unwrap();
    assert_eq!(
        *log.borrow(),
        ["write", "flush", "sync", "rename"],
        "recording was renamed before fsync"
    );
    log.borrow_mut().clear();
    let mut writer = io::BufWriter::new(DurableWriter {
        log: log.clone(),
        fail_sync: true,
    });
    let result = live::finish_recording(&mut writer, || {
        log.borrow_mut().push("rename");
        Ok(())
    });
    assert!(
        result.is_err() && !log.borrow().contains(&"rename"),
        "fsync failure published the recording"
    );
}
struct GatedFailure(std::sync::mpsc::Receiver<()>);
impl Write for GatedFailure {
    fn write(&mut self, _: &[u8]) -> io::Result<usize> {
        let _ = self.0.recv();
        Err(io::Error::other("recording device full"))
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}
#[test]
fn today_spool_counts_every_queued_byte_after_a_write_error() {
    let (release, gate) = std::sync::mpsc::channel();
    let mut spool = live::Spool::start(GatedFailure(gate), 1 << 20).unwrap();
    for _ in 0..3 {
        spool.write_all(b"packet").unwrap();
    }
    release.send(()).unwrap();
    let (_, error, unwritten) = spool.finish();
    assert!(
        error.is_some_and(|e| e.to_string().contains("recording device full")) && unwritten == 18,
        "SPOOL_MUST_COUNT_UNWRITTEN_BYTES: unwritten={unwritten}"
    );
}
