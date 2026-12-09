//! Real-file guards for packet input ownership and the ready batch budget.
use super::*;
use std::sync::Mutex;
use std::thread::ThreadId;
mod wire { include!("persistent_wire.rs"); }

static IO_TEST: Mutex<()> = Mutex::new(());
#[cfg(unix)]
static TARGET: Mutex<Option<(u64, u64, Vec<ThreadId>, bool)>> = Mutex::new(None);

#[cfg(unix)]
pub(crate) fn record_read(file: &File, end: u64) {
    use std::os::unix::fs::MetadataExt;
    let mut target = TARGET.lock().unwrap();
    if let Some((device, inode, ids, move_cursor)) = target.as_mut() {
        let m = file.metadata().unwrap();
        if (*device, *inode) == (m.dev(), m.ino()) {
            ids.push(std::thread::current().id());
            // Windows seek_read updates this shared cursor. Exercise that documented effect on Unix too.
            if *move_cursor { let mut handle = file; handle.seek(SeekFrom::Start(end)).unwrap(); }
        }
    }
}

struct Fixture(std::path::PathBuf);
impl Fixture {
    fn new(per: usize) -> Self {
        static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let id = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("aedat_worker_io_{}_{}", std::process::id(), id));
        let packets: Vec<_> = (0..40).map(|k| (0, (0..per).map(|i| (k * per + i) as i64).collect())).collect();
        std::fs::write(&path, wire::file(&packets, false)).unwrap();
        Self(path)
    }
    fn reader(&self, workers: usize) -> Aedat4Reader<File> {
        Aedat4Reader::open(&self.0).unwrap().with_workers(workers)
            .with_acquisition(AcquisitionId::durable(777).unwrap()).unwrap()
    }
}
impl Drop for Fixture { fn drop(&mut self) { let _ = std::fs::remove_file(&self.0); } }

fn decode(mut rd: Aedat4Reader<File>, rows: bool) -> (Vec<(u16, u16, u8, i64)>, AedatCounters, String) { decode_ref(&mut rd, rows) }
fn decode_ref(rd: &mut Aedat4Reader<File>, rows: bool) -> (Vec<(u16, u16, u8, i64)>, AedatCounters, String) {
    let mut out = Vec::new();
    if rows {
        let mut batch = EventBatch::new(Geometry::new(100, 100));
        rd.decode_all(None, &mut SoaSink::new(&mut batch)).unwrap();
        out.extend((0..batch.len()).map(|i| (batch.x()[i], batch.y()[i], batch.p()[i], batch.t()[i])));
    } else {
        rd.decode_all(None, &mut unievent_core::Each(|x, y, p, t| out.push((x, y, p, t)))).unwrap();
    }
    (out, rd.counters, rd.ledger().to_json())
}

#[cfg(unix)]
fn observe_file_io(rows: bool) {
    use std::os::unix::fs::MetadataExt;
    let _guard = IO_TEST.lock().unwrap_or_else(|p| p.into_inner());
    let fixture = Fixture::new(4096);
    let expected = decode(fixture.reader(1), rows);
    let reader = fixture.reader(3);
    let stream = reader.event_stream(None).unwrap();
    assert_eq!(reader.workers_for(stream), 3, "fixture must use three workers");
    let m = std::fs::metadata(&fixture.0).unwrap();
    *TARGET.lock().unwrap() = Some((m.dev(), m.ino(), Vec::new(), false));
    let actual = decode(reader, rows);
    let (_, _, ids, _) = TARGET.lock().unwrap().take().unwrap();
    assert_eq!(actual, expected, "file worker output, counters and ledger must match serial");
    let caller = std::thread::current().id();
    assert!(!ids.is_empty() && ids.iter().all(|id| *id != caller), "AEDAT_BODY_IO_MUST_RUN_ON_WORKERS");
}

#[test]
#[cfg(unix)]
fn today_aedat_rows_positioned_io_on_workers() { observe_file_io(true); }

#[test]
#[cfg(unix)]
fn today_aedat_direct_positioned_io_on_workers() { observe_file_io(false); }

#[test]
fn today_aedat_pairs_keep_one_ready_batch() {
    use std::cell::Cell;
    let filled = Cell::new(0usize);
    let first_emit = Cell::new(None);
    let mut output = Vec::new();
    parallel::ordered(3, |job: &mut usize| {
        let n = filled.get();
        if n == 19 { return false; }
        *job = n; filled.set(n + 1); true
    }, || (), |_, j| *j, |_, v| {
        if first_emit.get().is_none() { first_emit.set(Some(filled.get())); }
        output.push(v);
    });
    assert_eq!(output, (0..19).collect::<Vec<_>>());
    assert_eq!(first_emit.get(), Some(8), "AEDAT_PAIRS_NEED_ONE_READY_BATCH");
}

#[test]
fn today_aedat_open_file_changes_keep_serial_evidence() {
    let _guard = IO_TEST.lock().unwrap_or_else(|p| p.into_inner());
    for per in [2000, 4096] {
        for rows in [false, true] {
            let fixture = Fixture::new(per);
            let serial = fixture.reader(1);
            let parallel = fixture.reader(3);
            // Both readers already parsed the table. Leave a readable prefix and a partial packet.
            std::fs::OpenOptions::new().write(true).open(&fixture.0).unwrap().set_len(160_001).unwrap();
            let expected = decode(serial, rows);
            let actual = decode(parallel, rows);
            assert_eq!(actual, expected, "AEDAT_SHORT_FILE_MUST_KEEP_SERIAL_EVIDENCE");
        }
    }
    #[cfg(unix)] {
        // The worker must keep the opened inode if the path is replaced after open.
        let fixture = Fixture::new(4096);
        let serial = fixture.reader(1); let parallel = fixture.reader(3);
        let held = fixture.0.with_extension("held");
        std::fs::rename(&fixture.0, &held).unwrap();
        std::fs::write(&fixture.0, b"replacement is not an AEDAT file").unwrap();
        let expected = decode(serial, true); let actual = decode(parallel, true);
        std::fs::remove_file(held).unwrap();
        assert_eq!(actual, expected, "AEDAT_OPEN_INODE_MUST_SURVIVE_PATH_REPLACEMENT");
    }
}

#[test]
#[cfg(unix)]
fn today_aedat_positioned_reads_invalidate_shared_cursor() {
    use std::os::unix::fs::MetadataExt;
    let _guard = IO_TEST.lock().unwrap_or_else(|p| p.into_inner());
    for rows in [false, true] {
        for per in [2000, 4096] {
            let fixture = Fixture::new(per);
            let m = std::fs::metadata(&fixture.0).unwrap();
            *TARGET.lock().unwrap() = Some((m.dev(), m.ino(), Vec::new(), true));
            let mut reader = fixture.reader(3);
            let first = decode_ref(&mut reader, rows);
            let (_, _, ids, _) = TARGET.lock().unwrap().take().unwrap();
            assert!(!ids.is_empty(), "cursor guard must execute actual positioned file reads");
            // A legal completion order can leave the cursor after an earlier packet. Make it deterministic.
            let packet = reader.packets[9];
            reader.r.seek(SeekFrom::Start(packet.offset + packet.size as u64)).unwrap();
            reader = reader.with_workers(1);
            let next = decode_ref(&mut reader, rows);
            assert_eq!(next.0, first.0, "AEDAT_POSITIONED_CURSOR_MUST_NOT_REACH_LATER_SERIAL_READ");
        }
    }
}
