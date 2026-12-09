#[path="support/checked.rs"]
mod checked;
use std::fs::File;
use std::io::{self, Write};
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use unievent_backend::Backend;
use unievent_backend_genx320::fake::{cut, FakeDevice, FakeFaults, Recorded};
use unievent_backend_genx320::{Genx320, Options};
use unievent_capture::SourceGuarantees;
use unievent_raw::RawHeader;
use unievent_record::{recover, FileProbe, Level, Mode, OpenError, Recorder, SessionRecorder, Settings, Storage, StorageDecl};
use unievent_session::{Builder, Config, Item, Lane, Policy, RecvError};

/// A file that takes `left` more bytes, then fails every write with ENOSPC, as a full disk does.
struct FillsUp {
    file: File,
    left: u64,
}

impl Storage for FillsUp {
    fn write_all(&mut self, b: &[u8]) -> io::Result<()> {
        if b.len() as u64 > self.left {
            self.left = 0;
            return Err(io::Error::from_raw_os_error(28)); // ENOSPC: no space left on device
        }
        self.left -= b.len() as u64;
        Write::write_all(&mut self.file, b)
    }
    fn sync_data(&mut self) -> io::Result<()> {
        self.file.sync_data()
    }
}

// Checked transcripts exercise the full finite capture before the disk-failure branch drains its queue.
// The source-drop notification follows publication of every lane terminal, so host scheduling cannot
// decide how many packets the already failing archive lane admitted.
#[cfg(feature="test-seams")]
struct AfterCapture<S> {
    inner: S,
    captured: Option<std::sync::mpsc::Receiver<()>>,
    armed: Arc<std::sync::atomic::AtomicBool>,
}
#[cfg(feature="test-seams")]
impl<S: Storage> Storage for AfterCapture<S> {
    fn write_all(&mut self, bytes: &[u8]) -> io::Result<()> {
        if self.armed.load(std::sync::atomic::Ordering::SeqCst) {
            if let Some(captured) = self.captured.take() {
                captured.recv().map_err(|_| io::Error::new(io::ErrorKind::BrokenPipe, "capture completion was not acknowledged"))?;
            }
        }
        self.inner.write_all(bytes)
    }
    fn sync_data(&mut self) -> io::Result<()> { self.inner.sync_data() }
    fn create_index_spool(&self) -> io::Result<File> { self.inner.create_index_spool() }
}

/// The settings of every archive here: chunks of 16 KiB, a sync at most every 100 ms, a 4 MiB storage probe and the
/// rates this source can reach.
fn settings(byte_ceiling: u64) -> Settings {
    let storage = StorageDecl { probe_bytes: 4 << 20, frame_ceiling: 1_000, byte_ceiling, ..StorageDecl::default() };
    Settings { chunk_raw_bytes: 16 << 10, level: Level::Interval(Duration::from_millis(100)), storage, ..Settings::default() }
}

/// The camera: the file's EVT 2.1 words in frames of at most 128 words, from a device that clears its buffers.
fn camera(frames: &Arc<[Recorded]>) -> io::Result<Genx320<FakeDevice>> {
    let device = FakeDevice::new(Arc::clone(frames), FakeFaults::default())
        .clearing()
        .declaring(SourceGuarantees { startup_continuous: false, unwritten_zero: true });
    Genx320::new(device, Options::default()).map(|backend| {
        #[cfg(feature="test-seams")]
        let backend = backend.with_clock(checked::Clock::default().reader());
        backend
    })
}

/// Packets the recorder did not accept, including those its lane lost before delivery.
pub(crate) fn unrecorded_packets(written: u64, unwritten: u64, lane_lost: u64, admitted: u64) -> io::Result<u64> {
    let unrecorded = unwritten.checked_add(lane_lost)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "unrecorded packet count overflow"))?;
    if written.checked_add(unrecorded) != Some(admitted) {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "archive packet counts do not match source admission"));
    }
    Ok(unrecorded)
}

/// One session: the archive on its own required lane, and a second lane read here, as a display would.
fn record<S: Storage + Send + 'static>(frames: &Arc<[Recorded]>, out: S, path: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let backend = camera(frames)?;
    #[cfg(feature="test-seams")]
    let (backend, captured) = checked::completed(backend);
    #[cfg(feature="test-seams")]
    let armed = Arc::new(std::sync::atomic::AtomicBool::new(false));
    #[cfg(feature="test-seams")]
    let out = AfterCapture { inner: out, captured: Some(captured), armed: Arc::clone(&armed) };
    let wall_ns = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos() as u64;
    let mut probe = checked::probe(FileProbe::beside(path)?);
    let mut archive = Recorder::open(checked::storage(out), settings(8 << 20), &mut probe, [7; 16], wall_ns, 0).map_err(|e| format!("{e}"))?;
    archive.source(&backend.contract(), 0)?; // the declaration goes in before the first packet
    #[cfg(feature="test-seams")]
    armed.store(true, std::sync::atomic::Ordering::SeqCst);
    let recorder = SessionRecorder::new(archive)?;

    let mut builder = Builder::new(Config::default()).map_err(|e| format!("session: {e:?}"))?;

    checked::freeze(&mut builder);
    let required = Lane { credits: 512, control: 64, policy: Policy::Required { fail: true } };
    builder.record("archive", required, Box::new(recorder)).map_err(|e| format!("archive lane: {e:?}"))?;
    // Budget every frame of the finite fixture even when the display thread is delayed. Cap the credits so
    // this lane plus the recorder and capture reserve still fit the session's fixed 1024 slots.
    let display = builder.subscribe("display", Lane { credits: frames.len().clamp(64, 256), control: 32, policy: Policy::DropOldest }).map_err(|e| format!("display lane: {e:?}"))?;
    let session = builder.start(backend);

    let mut shown = 0u64;
    let ended = loop {
        match display.recv(Duration::from_millis(100)) {
            Ok(Item::Packet(_)) => shown += 1,
            Ok(Item::Ended(why)) => break why,
            Ok(_) | Err(RecvError::Timeout) => {}
            Err(_) => return Err("the display lane was closed".into()),
        }
    };
    let health = session.finish(Duration::from_secs(10)).map_err(|s| format!("session still running: {:?}", s.0))?;
    let b = &health.branches[0];
    let archive_lane = &health.lanes[0];
    let unrecorded = unrecorded_packets(b.written, b.unwritten, archive_lane.lost, health.admitted)?;
    println!("  display:  {shown} packets, ended {ended:?}");
    println!("  archive:  written {}, unrecorded {}, failed {:?}", b.written, unrecorded, b.failed);
    println!("  lane {:8} ended {:?}", archive_lane.name, archive_lane.ended);
    for l in health.lanes.iter().filter(|l| l.name != b.name) {
        println!("  lane {:8} delivered {}, lost {}, ended {:?}, tail {:?}", l.name, l.delivered, l.lost, l.ended, l.tail);
    }
    println!("  source:   tail {:?}, stored {:?}", health.tail, health.stored);
    Ok(())
}

/// What recovery finds in the archive at `path`.
fn check(path: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let bytes = std::fs::read(path)?;
    let r = recover(&bytes, Mode::PointInTime, &[], &[]).map_err(|e| format!("recover: {e:?}"))?;
    println!("  recovered {} records from {} bytes: closed {}, stop {:?}, durability {:?}", r.records.len(), bytes.len(), r.closed, r.stop, r.durability);
    for boot in &r.boots {
        println!("  boot {}/{}: uncertain {:?}", boot.stream, boot.boot, boot.uncertain);
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let _runtime=checked::runtime();
    let mut args = std::env::args().skip(1);
    let (Some(raw), Some(dir)) = (args.next(), args.next()) else {
        eprintln!("usage: record_1 <genx320.raw> <output folder>");
        std::process::exit(1);
    };
    let file = std::fs::read(&raw)?;
    let header = RawHeader::read(&mut &file[..])?;
    let frames: Arc<[Recorded]> = cut(&file[header.header_bytes as usize..], 5, 128, |_| 4000).into();
    let dir = Path::new(&dir);

    // 1. Storage admission: the recorder measures the disk before it opens, and refuses rates the disk cannot take.
    println!("1. a declared rate of 1 TiB/s");
    let path = dir.join("too_fast.mcap");
    let mut probe = checked::probe(FileProbe::beside(&path)?);
    match Recorder::open(checked::storage(File::create(&path)?), settings(1 << 40), &mut probe, [7; 16], 0, 0) {
        Err(OpenError::Envelope { need, rate }) => println!("  refused: needs {need} B/s, the disk took {} MB/s", rate / 1_000_000),
        Err(e) => return Err(e.into()),
        Ok(_) => return Err("the recorder opened".into()),
    }

    // 2. A recording that ends in order.
    println!("2. a recording on a working disk");
    let path = dir.join("good.mcap");
    record(&frames, File::create(&path)?, &path)?;
    check(&path)?;

    // 3. The disk fills up after 40 KB.
    println!("3. a disk that fills up after 40 KB");
    let path = dir.join("full.mcap");
    record(&frames, FillsUp { file: File::create(&path)?, left: 40_000 }, &path)?;
    check(&path)?;
    Ok(())
}
