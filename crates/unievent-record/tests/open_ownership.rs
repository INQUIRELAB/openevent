//! Path creation is SDK-owned; generic storage ownership is returned to its caller on a failed recoverable open.
use std::{fmt, fs::File, io, sync::{Arc, atomic::{AtomicUsize, Ordering}}, time::Duration};
use unievent_record::{OpenError, Probe, Recorder, Settings, Storage, StorageDecl};
struct Fast;
impl Probe for Fast {
    fn elapsed(&self, _: std::time::Instant) -> std::time::Duration { std::time::Duration::from_nanos(1) }
    fn write_all(&mut self, _: &[u8]) -> io::Result<()> { Ok(()) }
    fn sync_data(&mut self) -> io::Result<()> { Ok(()) }
}
fn settings(bytes: u64) -> Settings {
    Settings { storage: StorageDecl { probe_bytes: 4096, frame_ceiling: 1, byte_ceiling: bytes, evidence_ceiling: 0, ratio: 1.0 }, ..Settings::default() }
}
struct Tracked(Arc<AtomicUsize>);
impl Drop for Tracked { fn drop(&mut self) { self.0.fetch_add(1, Ordering::SeqCst); } }
impl Storage for Tracked {
    fn write_all(&mut self, _: &[u8]) -> io::Result<()> { Ok(()) }
    fn sync_data(&mut self) -> io::Result<()> { Ok(()) }
}
// The test owner holds the returned failure until it explicitly decides to release its storage.
fn rejected_owner(out: Tracked) -> Option<impl fmt::Debug> {
    Recorder::try_open(out, settings(u64::MAX / 1024), &mut Fast, [1; 16], 0, 0).err()
}
#[test]
fn refused_open_keeps_the_caller_storage_alive() {
    let dropped = Arc::new(AtomicUsize::new(0));
    let error = rejected_owner(Tracked(dropped.clone()));
    assert!(error.is_some(), "envelope was not refused");
    assert_eq!(dropped.load(Ordering::SeqCst), 0, "refused generic open destroyed the caller's storage instead of returning ownership");
    drop(error);
    assert_eq!(dropped.load(Ordering::SeqCst), 1);
}
#[test]
fn preferred_file_api_cleans_admission_and_initialization_refusals() {
    let _runtime = unievent_record::seam::deterministic();
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("capture.mcap");
    let result = Recorder::open_file(&path, settings(u64::MAX / 1024), [1; 16], 0, 0);
    assert!(matches!(result, Err(OpenError::Envelope { .. })));
    assert!(!path.exists(), "SDK-owned refused archive was left on disk");
    let mut config = settings(1); config.sync_stall = Duration::ZERO;
    let result = Recorder::open_file(&path, config, [1; 16], 0, 0);
    assert!(matches!(result, Err(OpenError::Io(ref e)) if e.kind() == io::ErrorKind::TimedOut), "test did not reach post-create initialization: {:?}", result.err());
    assert!(!path.exists(), "SDK-owned archive survived partial header initialization");
    assert_eq!(std::fs::read_dir(directory.path()).unwrap().count(), 0, "an index or probe artifact survived failed open");
    std::fs::write(&path, b"existing caller data").unwrap();
    let result = Recorder::open_file(&path, settings(1), [1; 16], 0, 0);
    assert!(matches!(result, Err(OpenError::Io(ref e)) if e.kind() == io::ErrorKind::AlreadyExists));
    assert_eq!(std::fs::read(&path).unwrap(), b"existing caller data");
}

#[test]
fn real_file_owner_and_existing_bytes_return_after_envelope_and_probe_errors() {
    use std::io::{Read, Seek, SeekFrom};
    struct BadProbe;
    impl Probe for BadProbe {
        fn elapsed(&self, _: std::time::Instant) -> std::time::Duration { std::time::Duration::from_nanos(1) }
        fn write_all(&mut self, _: &[u8]) -> io::Result<()> { Err(io::Error::from_raw_os_error(28)) }
        fn sync_data(&mut self) -> io::Result<()> { unreachable!() }
    }
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("owned.mcap");
    for bad_probe in [false, true] {
        std::fs::write(&path, b"existing caller bytes").unwrap();
        let file = File::options().read(true).write(true).open(&path).unwrap();
        #[cfg(unix)]
        let original_fd = { use std::os::fd::AsRawFd; file.as_raw_fd() };
        let failure = if bad_probe {
            Recorder::try_open(file, settings(1), &mut BadProbe, [1; 16], 0, 0).err().unwrap()
        } else {
            Recorder::try_open(file, settings(u64::MAX / 1024), &mut Fast, [1; 16], 0, 0).err().unwrap()
        };
        if bad_probe {
            assert!(matches!(failure.error, OpenError::Io(ref e) if e.raw_os_error() == Some(28)), "probe error changed: {failure:?}");
        } else {
            assert!(matches!(failure.error, OpenError::Envelope { .. }), "envelope refusal changed: {failure:?}");
        }
        let (mut file, _) = failure.into_parts();
        #[cfg(unix)]
        { use std::os::fd::AsRawFd; assert_eq!(file.as_raw_fd(), original_fd, "returned file was reopened or replaced"); }
        file.seek(SeekFrom::Start(0)).unwrap();
        let mut bytes = Vec::new(); file.read_to_end(&mut bytes).unwrap();
        assert_eq!(bytes, b"existing caller bytes", "refusal changed caller-owned bytes");
        assert!(path.exists(), "caller-owned path was unlinked");
    }
}
#[test]
fn validation_failure_returns_owner_without_running_the_probe() {
    struct Untouched(usize);
    impl Probe for Untouched {
        fn elapsed(&self, _: std::time::Instant) -> std::time::Duration { std::time::Duration::from_nanos(1) }
        fn write_all(&mut self, _: &[u8]) -> io::Result<()> { self.0 += 1; Ok(()) }
        fn sync_data(&mut self) -> io::Result<()> { self.0 += 1; Ok(()) }
    }
    let dropped = Arc::new(AtomicUsize::new(0));
    let mut probe = Untouched(0);
    let failure = Recorder::try_open(Tracked(dropped.clone()), Settings::default(), &mut probe, [1; 16], 0, 0).err().unwrap();
    assert!(matches!(failure.error, OpenError::Io(ref e) if e.kind() == io::ErrorKind::InvalidInput));
    assert_eq!(probe.0, 0, "invalid declarations reached the storage probe");
    assert_eq!(dropped.load(Ordering::SeqCst), 0, "validation refusal dropped its caller-owned storage");
    drop(failure);
    assert_eq!(dropped.load(Ordering::SeqCst), 1);
}
#[test]
fn either_index_spool_failure_returns_unwritten_storage() {
    struct SpoolFailure { calls: std::cell::Cell<usize>, fail_at: usize, directory: std::path::PathBuf, bytes: Vec<u8> }
    impl Storage for SpoolFailure {
        fn write_all(&mut self, b: &[u8]) -> io::Result<()> { self.bytes.extend_from_slice(b); Ok(()) }
        fn sync_data(&mut self) -> io::Result<()> { Ok(()) }
        fn create_index_spool(&self) -> io::Result<File> {
            let n = self.calls.get() + 1; self.calls.set(n);
            if n == self.fail_at { Err(io::Error::from_raw_os_error(28)) } else { tempfile::tempfile_in(&self.directory) }
        }
    }
    let directory = tempfile::tempdir().unwrap();
    for fail_at in [1, 2] {
        let storage = SpoolFailure { calls: std::cell::Cell::new(0), fail_at, directory: directory.path().to_owned(), bytes: Vec::new() };
        let failure = Recorder::try_open(storage, settings(1), &mut Fast, [1; 16], 0, 0).err().unwrap();
        assert!(matches!(failure.error, OpenError::Io(ref e) if e.raw_os_error() == Some(28)), "index-spool error changed: {failure:?}");
        assert_eq!(failure.storage.calls.get(), fail_at);
        assert!(failure.storage.bytes.is_empty(), "archive bytes were written before index spools were ready");
        assert_eq!(std::fs::read_dir(directory.path()).unwrap().count(), 0, "failed spool creation left an artifact");
    }
}
#[test]
fn partial_header_failure_returns_the_same_inspectable_file() {
    let _runtime = unievent_record::seam::deterministic();
    use std::io::{Read, Seek, SeekFrom};
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("partial.mcap");
    let file = File::options().create_new(true).read(true).write(true).open(&path).unwrap();
    let mut config = settings(1); config.sync_stall = Duration::ZERO;
    let failure = Recorder::try_open(file, config, &mut Fast, [1; 16], 0, 0).err().unwrap();
    assert!(matches!(failure.error, OpenError::Io(ref e) if e.kind() == io::ErrorKind::TimedOut), "did not reach the header write: {failure:?}");
    let mut file = failure.storage;
    file.seek(SeekFrom::Start(0)).unwrap();
    let mut bytes = Vec::new(); file.read_to_end(&mut bytes).unwrap();
    assert_eq!(bytes, unievent_record::mcap::MAGIC, "partial header was unavailable to its returned owner");
    assert!(path.exists(), "generic recovery unlinked caller-owned storage");
}
