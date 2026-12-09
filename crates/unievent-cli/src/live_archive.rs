//! Optional exact session archives alongside RAW output. `--archive FILE` requires
//! positive `--archive-byte-ceiling BPS` and `--archive-frame-ceiling PPS`: ceilings
//! cover all delivered wire bytes and packets, including control records. Storage
//! probing and startup run in the bounded SessionRecorder worker. A sibling temp
//! file is renamed only after the recorder lane closes successfully; failures keep
//! the existing destination. An uncertain source End remains recorded as uncertain.
use std::fs::{self, OpenOptions};
use std::io;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use unievent_contract::BackendContract;
use unievent_record::{FileProbe, OwnedDeclaration, Recorder, SessionRecorder, Settings, StorageDecl};
use unievent_session::{Builder, Config, Health, Lane, Policy, Reason, Refused};

static NEXT: AtomicU64 = AtomicU64::new(0);
pub const ARCHIVE_CREDITS: usize = 480;

pub fn builder(config: Config) -> Result<Builder, Refused> { Builder::new(config) }

#[derive(Clone, Debug)]
pub struct Options {
    pub path: PathBuf,
    pub byte_ceiling: u64,
    pub frame_ceiling: u64,
}

/// Consume archive options before the existing live parser sees its arguments.
pub fn parse(args: &[String]) -> Result<(Vec<String>, Option<Options>), String> {
    let (mut path, mut bytes, mut frames) = (None, None, None);
    let mut remaining = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let name = args[i].as_str();
        if matches!(name, "--archive" | "--archive-byte-ceiling" | "--archive-frame-ceiling") {
            let value = args.get(i + 1).filter(|v| !v.starts_with("--")).ok_or_else(|| format!("{name} needs a value"))?;
            if name == "--archive" {
                if path.replace(PathBuf::from(value)).is_some() { return Err("--archive was repeated".into()); }
            } else {
                let n = value.parse::<u64>().ok().filter(|n| *n > 0).ok_or_else(|| format!("{name} needs a positive integer"))?;
                let slot = if name == "--archive-byte-ceiling" { &mut bytes } else { &mut frames };
                if slot.replace(n).is_some() { return Err(format!("{name} was repeated")); }
            }
            i += 2;
        } else {
            remaining.push(args[i].clone());
            i += 1;
        }
    }
    let options = match path {
        Some(path) => {
            let byte_ceiling = bytes.ok_or("--archive needs --archive-byte-ceiling")?;
            let frame_ceiling = frames.ok_or("--archive needs --archive-frame-ceiling")?;
            let options = Options { path, byte_ceiling, frame_ceiling };
            options.storage()?;
            Some(options)
        }
        None if bytes.is_some() || frames.is_some() => return Err("archive ceilings need --archive FILE".into()),
        None => None,
    };
    Ok((remaining, options))
}

impl Options {
    pub fn require_distinct(&self, raw: &std::path::Path) -> io::Result<()> {
        let normalized = |path: &std::path::Path| -> io::Result<PathBuf> {
            if path.exists() { return path.canonicalize(); }
            let parent = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or_else(|| std::path::Path::new("."));
            Ok(parent.canonicalize()?.join(path.file_name().ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "output needs a file name"))?))
        };
        if normalized(raw)? == normalized(&self.path)? {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "--out and --archive need different paths"));
        }
        Ok(())
    }

    fn storage(&self) -> Result<StorageDecl, String> {
        if self.byte_ceiling == 0 || self.frame_ceiling == 0 { return Err("archive ceilings must be positive".into()); }
        // At most 4 KiB of witness/framing JSON per delivered packet, plus a
        // 64 KiB/s allowance for periodic clock/durability/session metadata.
        let evidence_ceiling = self.frame_ceiling.checked_mul(4096).and_then(|n| n.checked_add(65536)).ok_or("archive evidence ceiling overflows")?;
        self.byte_ceiling.checked_add(evidence_ceiling).and_then(|n| self.frame_ceiling.checked_mul(79).and_then(|f| n.checked_add(f)))
            .filter(|n| *n <= u64::MAX / 2).ok_or("archive storage ceiling overflows")?;
        Ok(StorageDecl { byte_ceiling: self.byte_ceiling, frame_ceiling: self.frame_ceiling, evidence_ceiling, ..StorageDecl::default() })
    }
}

pub struct Pending {
    destination: PathBuf,
    temporary: PathBuf,
    directory: PathBuf,
}

impl Pending {
    pub fn attach(builder: &mut Builder, declaration: &BackendContract<'_>, options: &Options) -> io::Result<Self> {
        let storage = options.storage().map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
        let parent = options.path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or_else(|| std::path::Path::new("."));
        let name = options.path.file_name().ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "archive needs a file name"))?;
        let directory = loop {
            let mut temp_name = name.to_os_string();
            temp_name.push(format!(".event-vision-sdk-{}-{}.tmp", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
            let candidate = parent.join(temp_name);
            match fs::create_dir(&candidate) {
                Ok(()) => break candidate,
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e),
            }
        };
        let pending = Self { destination: options.path.clone(), temporary: directory.join("recording.mcap"), directory };
        let mut size = 0usize;
        declaration.walk(&mut |b| size = size.saturating_add(b.len()));
        if size > 1 << 20 { return Err(io::Error::new(io::ErrorKind::InvalidInput, "archive declaration exceeds 1 MiB")); }
        let mut walk = Vec::with_capacity(size);
        declaration.walk(&mut |b| walk.extend_from_slice(b));
        let owned = OwnedDeclaration::decode(&walk).ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "archive declaration"))?;
        let stream = declaration.identity.stream.0;
        let boot = declaration.identity.boot.0;
        let serial = declaration.identity.serial.map(str::to_owned);
        let max_packet = declaration.resources.max_packet as usize;
        let path = pending.temporary.clone();
        let settings = Settings { storage, ..Settings::default() };
        let stall = settings.sync_stall;
        let realtime = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_nanos();
        let clock = (Instant::now(), 0);
        let rid = (realtime ^ ((std::process::id() as u128) << 64) ^ NEXT.load(Ordering::Relaxed) as u128).to_le_bytes();
        let recorder = SessionRecorder::from_factory(stall, max_packet, clock, move || {
            let file = OpenOptions::new().create_new(true).write(true).open(&path)?;
            let mut probe = FileProbe::beside(&path)?;
            let mut recorder = Recorder::open(file, settings, &mut probe, rid, realtime.min(u64::MAX as u128) as u64, 0).map_err(|e| io::Error::other(format!("opening archive: {e}")))?;
            owned.with(stream, boot, serial.as_deref(), |d| recorder.source(d, 0))?;
            Ok(recorder)
        })?;
        builder.record("archive", Lane { credits: ARCHIVE_CREDITS, control: 8, policy: Policy::Required { fail: true } }, Box::new(recorder))
            .map_err(|e| io::Error::other(format!("archive lane: {e}")))?;
        Ok(pending)
    }

    pub fn publish(self, health: &Health) -> io::Result<()> {
        let branch = health.branches.iter().find(|b| b.name == "archive");
        let lane = health.lanes.iter().find(|l| l.name == "archive");
        if !branch.is_some_and(|b| b.failed.is_none() && b.unwritten == 0)
            || !lane.is_some_and(|l| l.lost == 0 && l.ended == Some(Reason::SourceEnded) && l.cause.as_ref().is_none_or(|r| *r == Reason::SourceEnded)) {
            return Err(io::Error::other("archive recorder did not close successfully; destination preserved"));
        }
        fs::rename(&self.temporary, &self.destination)
    }
}

impl Drop for Pending {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.temporary);
        let _ = fs::remove_dir(&self.directory);
    }
}
