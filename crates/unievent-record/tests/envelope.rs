//! `storage_envelope`: the declared rate follows a virtual file layer, and open refuses rates that
//! need more than 0.9 of it, framing paid per frame included.

use std::io;
use std::time::Duration;
use unievent_record::{need, probe_rate, OpenError, Probe, Recorder, Settings, StorageDecl};

/// A virtual file layer that charges bytes at `rate` and records every sync.
struct Throttled {
    rate: u64,
    pending: u64,
    written: u64,
    syncs: u64,
}

impl Probe for Throttled {
    fn elapsed(&self, _: std::time::Instant) -> Duration {
        Duration::from_secs_f64(self.written as f64 / self.rate as f64)
    }
    fn write_all(&mut self, b: &[u8]) -> io::Result<()> {
        self.pending += b.len() as u64;
        self.written += b.len() as u64;
        Ok(())
    }
    fn sync_data(&mut self) -> io::Result<()> {
        self.syncs += 1;
        self.pending = 0;
        Ok(())
    }
}

const X: u64 = 64 << 20;

fn decl(frame_ceiling: u64, byte_ceiling: u64) -> StorageDecl {
    StorageDecl { probe_bytes: 16 << 20, frame_ceiling, byte_ceiling, evidence_ceiling: 0, ratio: 1.0 }
}

fn open(d: StorageDecl) -> Result<u64, OpenError> {
    let _runtime = unievent_record::seam::deterministic();
    let s = Settings { storage: d, ..Settings::default() };
    Recorder::open(Vec::new(), s, &mut Throttled { rate: X, pending: 0, written: 0, syncs: 0 }, [7; 16], 1, 1).map(|r| r.rate())
}

#[test]
fn today_rate_follows_the_storage() {
    let mut storage = Throttled { rate: X, pending: 0, written: 0, syncs: 0 };
    let rate = probe_rate(&mut storage, 16 << 20).unwrap();
    assert_eq!(rate, X, "declared rate must use the complete virtual write/sync duration");
    assert_eq!((storage.written, storage.pending, storage.syncs), (16 << 20, 0, 4));
}

#[test]
fn open_refuses_what_cannot_fit() {
    assert!(open(decl(1000, X / 2)).is_ok());
    match open(decl(1, X)) {
        Err(OpenError::Envelope { need, rate }) => assert!(need > rate * 9 / 10 && rate > 0 && rate <= X, "need {need}, rate {rate}"),
        r => panic!("a need above 0.9 of the rate opened: {:?}", r.map_err(|e| format!("{e:?}"))),
    }
    // 148-byte packets (64-byte payloads) at 0.9 X / 160 per second: their bytes alone (0.83 X) would fit
    let frames = X * 9 / 10 / 160;
    assert!(148 * frames < X * 9 / 10);
    assert!(need(&decl(frames, 148 * frames), 9) > X * 9 / 10);
    assert!(matches!(open(decl(frames, 148 * frames)), Err(OpenError::Envelope { .. })), "framing per frame left out of the check");
}


#[test]
fn today_storage_defaults_require_positive_capacity() {
    let d = StorageDecl::default();
    assert!(d.frame_ceiling > 0 && d.byte_ceiling > 0 && d.evidence_ceiling > 0, "default admission has no conservative ceilings: {d:?}");
}
#[test]
fn today_storage_zero_mandatory_ceilings_are_rejected() {
    for (frames, bytes) in [(0, X / 2), (1000, 0)] {
        let result = open(decl(frames, bytes));
        assert!(matches!(result, Err(OpenError::Io(ref e)) if e.kind() == io::ErrorKind::InvalidInput), "zero mandatory ceiling opened: {result:?}");
    }
    for bad in [StorageDecl { probe_bytes: 0, ..StorageDecl::default() }, StorageDecl { ratio: f64::NAN, ..StorageDecl::default() }] {
        assert!(matches!(open(bad), Err(OpenError::Io(ref e)) if e.kind() == io::ErrorKind::InvalidInput));
    }
}
#[test]
fn today_refused_file_open_preserves_destination() {
    let _runtime = unievent_record::seam::deterministic();
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("refused.mcap");
    let mut s = Settings { storage: decl(1, u64::MAX / 1024), ..Settings::default() };
    s.storage.probe_bytes = 4096;
    let result = Recorder::open_file(&path, s.clone(), [7; 16], 1, 1);
    assert!(matches!(result, Err(OpenError::Envelope { .. })));
    assert!(!path.exists(), "refused open left the caller-created empty archive");
    assert_eq!(std::fs::read_dir(directory.path()).unwrap().count(), 0, "refused open left a probe artifact");
    std::fs::write(&path, b"existing archive").unwrap();
    assert!(Recorder::open_file(&path, s, [7; 16], 1, 1).is_err());
    assert_eq!(std::fs::read(&path).unwrap(), b"existing archive", "refused open truncated an existing archive");
}

#[test]
fn real_file_probe_writes_and_syncs_without_a_speed_verdict() {
    struct Observed { inner: unievent_record::FileProbe, writes: u64, syncs: u64 }
    impl Probe for Observed {
        fn write_all(&mut self, bytes: &[u8]) -> io::Result<()> {
            self.inner.write_all(bytes)?;
            self.writes += bytes.len() as u64;
            Ok(())
        }
        fn sync_data(&mut self) -> io::Result<()> {
            self.inner.sync_data()?;
            self.syncs += 1;
            Ok(())
        }
    }
    let directory = tempfile::tempdir().unwrap();
    let mut storage = Observed { inner: unievent_record::FileProbe::beside(&directory.path().join("capture.mcap")).unwrap(), writes: 0, syncs: 0 };
    let _measured_rate = probe_rate(&mut storage, (4 << 20) + 17).unwrap();
    assert_eq!((storage.writes, storage.syncs), ((4 << 20) + 17, 2));
    drop(storage);
    assert_eq!(std::fs::read_dir(directory.path()).unwrap().count(), 0);
}

#[test]
fn virtual_probe_preserves_write_and_sync_boundaries() {
    struct Observed { bytes: u64, writes: Vec<usize>, syncs: Vec<u64> }
    impl Probe for Observed {
        fn elapsed(&self, _: std::time::Instant) -> Duration { Duration::from_secs(1) }
        fn write_all(&mut self, bytes: &[u8]) -> io::Result<()> {
            for (page, data) in bytes.chunks(4096).enumerate() {
                if data.len() >= 8 {
                    assert_eq!(u64::from_le_bytes(data[..8].try_into().unwrap()), self.bytes + page as u64 * 4096);
                }
            }
            self.bytes += bytes.len() as u64;
            self.writes.push(bytes.len());
            Ok(())
        }
        fn sync_data(&mut self) -> io::Result<()> { self.syncs.push(self.bytes); Ok(()) }
    }
    for bytes in [0, 1, 4096, (4 << 20) - 1, 4 << 20, (4 << 20) + 1, (8 << 20) + 17] {
        let mut storage = Observed { bytes: 0, writes: Vec::new(), syncs: Vec::new() };
        assert_eq!(probe_rate(&mut storage, bytes).unwrap(), bytes);
        assert_eq!(storage.bytes, bytes);
        assert!(storage.writes.iter().all(|&n| n <= 1 << 20));
        let expected: Vec<_> = (1..=bytes.div_ceil(4 << 20)).map(|n| (n * (4 << 20)).min(bytes)).collect();
        assert_eq!(storage.syncs, expected);
    }
}
