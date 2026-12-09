//! A live camera is opened only while this process owns the canonical ordered locks.
//! Inherited descriptors must name those exact lock files and already hold an exclusive lock.
use serde_json::{json, Value};
use std::sync::OnceLock;

pub const FRESHNESS_MS: u64 = 2_000;

#[derive(Clone)]
pub struct Identity {
    pub value: Value,
}

pub fn identity() -> &'static Identity {
    static IDENTITY: OnceLock<Identity> = OnceLock::new();
    IDENTITY.get_or_init(|| {
        use sha2::{Digest, Sha256};
        let pid = std::process::id();
        let stat = std::fs::read_to_string("/proc/self/stat").unwrap_or_default();
        let fields: Vec<&str> = stat.rsplit_once(") ").map(|(_, f)| f.split_whitespace().collect()).unwrap_or_default();
        let ticks = fields.get(19).and_then(|s| s.parse::<u64>().ok()).unwrap_or(0);
        let parent = fields.get(1).and_then(|s| s.parse::<u64>().ok()).unwrap_or(0);
        let boot = std::fs::read_to_string("/proc/sys/kernel/random/boot_id").unwrap_or_default().trim().to_string();
        // /proc resolves the actual executable inode even when its launch path has since been replaced.
        let executable = if cfg!(target_os = "linux") { Some(std::path::PathBuf::from("/proc/self/exe")) } else { std::env::current_exe().ok() };
        let hash = executable.and_then(|p| std::fs::read(p).ok())
            .map(|bytes| format!("{:x}", Sha256::digest(bytes))).unwrap_or_default();
        let launch = format!("{boot}:{pid}:{ticks}");
        Identity { value: json!({"schema": 1, "pid": pid, "start_ticks": ticks, "boot_id": boot,
            "launch_id": launch, "exe_sha256": hash, "parent_pid": parent,
            "run_id": std::env::var("STUDIO_RUN_ID").unwrap_or_else(|_| "manual".into()),
            "service_id": std::env::var("STUDIO_SERVICE_ID").or_else(|_| std::env::var("INVOCATION_ID")).unwrap_or_else(|_| "manual".into())}) }
    })
}

pub fn audit(event: &str, extra: Value) {
    use std::io::Write;
    let mut value = identity().value.clone();
    let map = value.as_object_mut().expect("identity object");
    if let Some(extra) = extra.as_object() { map.extend(extra.clone()); }
    map.insert("event".into(), json!(event));
    map.insert("unix_s".into(), json!(std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_secs_f64()));
    #[cfg(target_os = "linux")]
    {
        let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
        // SAFETY: ts is a valid writable timespec.
        if unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) } == 0 {
            map.insert("monotonic_s".into(), json!(ts.tv_sec as f64 + ts.tv_nsec as f64 / 1e9));
        }
    }
    let line = format!("{value}\n");
    if let Ok(path) = std::env::var("STUDIO_LIFECYCLE_LOG") {
        if let Ok(mut file) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
            let _ = file.write_all(line.as_bytes());
        }
    } else {
        eprint!("{line}");
    }
}

/// Generation and packet progress are published under Shared::source's lock in the live path.
pub fn ready(generation: u64, packets: u64, last_packet: u64, events: u64, last_event: u64, now: u64, source_state: &str) -> bool {
    source_state == "streaming" && generation > 0 && packets > 0 && events > 0 && last_packet > 0 && last_event > 0
        && now >= last_packet && now - last_packet <= FRESHNESS_MS * 1_000
        && now >= last_event && now - last_event <= FRESHNESS_MS * 1_000
}

#[cfg(target_os = "linux")]
pub struct CameraOwnership {
    // Files, rather than integer fds, keep ownership through every camera retry and HTTP lifetime.
    _camera: std::fs::File,
    _timing: std::fs::File,
}

#[cfg(target_os = "linux")]
impl CameraOwnership {
    pub fn acquire() -> Result<Self, String> {
        let camera_path = std::env::var("STUDIO_CAMERA_LOCK").unwrap_or_else(|_| "/tmp/genx_camera.lock".into());
        let timing_path = std::env::var("STUDIO_TIMING_LOCK").unwrap_or_else(|_| "/tmp/pi_timing.lock".into());
        let camera_fd = inherited_fd("STUDIO_CAMERA_LOCK_FD", std::env::var("STUDIO_CAMERA_LOCK_FD"), &camera_path, Some(9))?;
        let timing_fd = inherited_fd("STUDIO_TIMING_LOCK_FD", std::env::var("STUDIO_TIMING_LOCK_FD"), &timing_path, Some(8))?;
        if timing_fd.is_some() && camera_fd.is_none() {
            return Err("timing descriptor inherited without the ordered camera descriptor".into());
        }
        let camera = take_lock(&camera_path, camera_fd)?;
        let timing = take_lock(&timing_path, timing_fd)?;
        Ok(Self { _camera: camera, _timing: timing })
    }
}

#[cfg(target_os = "linux")]
fn inherited_fd(name: &str, raw: Result<String, std::env::VarError>, path: &str, legacy: Option<i32>) -> Result<Option<i32>, String> {
    use std::os::unix::fs::MetadataExt;
    if let Ok(raw) = raw {
        return raw.parse::<i32>().ok().filter(|fd| *fd >= 0).map(Some).ok_or_else(|| format!("invalid {name}"));
    }
    // Existing start.sh handed Studio fd 9 without an environment marker. Accept it only if it names this file.
    Ok(legacy.filter(|fd| {
        match (std::fs::metadata(format!("/proc/self/fd/{fd}")), std::fs::metadata(path)) {
            (Ok(a), Ok(b)) => a.dev() == b.dev() && a.ino() == b.ino(),
            _ => false,
        }
    }))
}

#[cfg(target_os = "linux")]
fn take_lock(path: &str, inherited: Option<i32>) -> Result<std::fs::File, String> {
    use std::os::fd::{AsRawFd, FromRawFd};
    use std::os::unix::fs::MetadataExt;
    let open = || std::fs::OpenOptions::new().read(true).write(true).create(true).truncate(false).open(path).map_err(|e| format!("{path}: {e}"));
    let canonical = open()?;
    if let Some(fd) = inherited {
        // Dup owns a reference, not the caller's descriptor. FD_CLOEXEC prevents unrelated subprocesses retaining it.
        let dup = unsafe { libc::fcntl(fd, libc::F_DUPFD_CLOEXEC, 3) };
        if dup < 0 { return Err(format!("inherited fd {fd}: {}", std::io::Error::last_os_error())); }
        // SAFETY: fcntl returned a new descriptor which this File owns.
        let held = unsafe { std::fs::File::from_raw_fd(dup) };
        let a = held.metadata().map_err(|e| e.to_string())?;
        let b = canonical.metadata().map_err(|e| e.to_string())?;
        if a.dev() != b.dev() || a.ino() != b.ino() {
            return Err(format!("inherited fd {fd} does not name {path}"));
        }
        // A second open description must be blocked, proving a lock existed before validation.
        let probe = unsafe { libc::flock(canonical.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
        if probe == 0 {
            unsafe { libc::flock(canonical.as_raw_fd(), libc::LOCK_UN); }
            return Err(format!("inherited fd {fd} has no existing lock on {path}"));
        }
        if std::io::Error::last_os_error().raw_os_error() != Some(libc::EWOULDBLOCK) {
            return Err(format!("cannot prove inherited lock on {path}: {}", std::io::Error::last_os_error()));
        }
        // The inherited open description must itself own the lock; an unrelated holder cannot satisfy the probe.
        if unsafe { libc::flock(held.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
            return Err(format!("inherited fd {fd} does not own {path}"));
        }
        return Ok(held);
    }
    if unsafe { libc::flock(canonical.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
        return Err(format!("{path} is held by another owner: {}", std::io::Error::last_os_error()));
    }
    Ok(canonical)
}

#[cfg(not(target_os = "linux"))]
pub struct CameraOwnership;
#[cfg(not(target_os = "linux"))]
impl CameraOwnership {
    pub fn acquire() -> Result<Self, String> { Err("live camera ownership requires Linux".into()) }
}

#[cfg(test)]
mod tests {
    use super::ready;
    #[test]
    fn lifecycle_readiness_requires_fresh_actual_progress_in_current_generation() {
        assert!(!ready(0, 10, 1_000_000, 10, 1_000_000, 1_100_000, "streaming"));
        assert!(!ready(2, 0, 0, 0, 0, 1_100_000, "streaming"));
        assert!(!ready(2, 10, 1_000_000, 0, 0, 1_100_000, "streaming"));
        assert!(!ready(2, 10, 1_000_000, 10, 1_000_000, 1_100_000, "starting"));
        assert!(!ready(2, 10, 1_000_000, 10, 1_000_000, 3_000_001, "streaming"));
        assert!(!ready(2, 10, 1_000_000, 10, 1_000_000, 999_999, "streaming"));
        assert!(ready(2, 10, 1_000_000, 10, 1_000_000, 1_100_000, "streaming"));
    }
}
