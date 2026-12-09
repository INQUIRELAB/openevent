//! A fresh executable is the cancellation boundary; arbitrary Rust closures cannot cross exec.

use super::{Checker, ConfigCase, Plan, Report, SLACK, Watch};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc::{self, RecvTimeoutError}, PoisonError};
use std::time::{Duration, Instant};

const REQUEST: &[u8] = b"EVENT-VISION-SDK-CERTIFY-REQUEST-v2\n";
const RESULT: &[u8] = b"\nEVENT_VISION_SDK-CERTIFY-RESULT-v1\n";
const LIMIT: usize = 1 << 20;
static NEXT: AtomicU64 = AtomicU64::new(0);

/// Failure of process-isolated certification. OS failures keep their original source.
#[derive(Debug)]
#[non_exhaustive]
pub enum ProcessError {
    /// A parent-side OS operation failed.
    Io { operation: &'static str, source: io::Error },
    /// The plan or its serialized protocol is invalid.
    Protocol(String),
    /// The worker exceeded the whole-run budget.
    Timeout { budget: Duration, call: Option<String> },
    /// The worker exited without a successful result.
    WorkerExit(Option<i32>),
}
impl std::fmt::Display for ProcessError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io { operation, source } => write!(f, "{operation}: {source}"),
            Self::Protocol(message) => f.write_str(message),
            Self::Timeout { budget, call } => { if let Some(call) = call { write!(f, "{call}: ")?; } write!(f, "worker certification timed out at its whole-run deadline of {budget:?}") },
            Self::WorkerExit(code) => write!(f, "certification worker exited unsuccessfully: {code:?}"),
        }
    }
}
impl std::error::Error for ProcessError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self { Self::Io { source, .. } => Some(source), _ => None }
    }
}
impl From<String> for ProcessError { fn from(value: String) -> Self { Self::Protocol(value) } }
impl From<&str> for ProcessError { fn from(value: &str) -> Self { Self::Protocol(value.into()) } }

/// An executable worker and its application-defined, serialized input.
///
/// The command must dispatch to [`certify_worker`] before doing backend work. Its stdin and stdout are reserved for
/// the versioned harness protocol (ordinary stdout before the result is tolerated up to 1 MiB); stderr is available
/// for diagnostics. No shell is involved. The worker must not create detached descendant processes: the deadline
/// terminates and reaps this direct child. Use a separate job for each certification.
pub struct ProcessJob {
    command: Command,
    input: Vec<u8>,
    #[cfg(feature = "seam")]
    clock: super::clock::Clock,
    #[cfg(feature = "seam")]
    after_kill: Option<std::sync::Arc<dyn Fn() + Send + Sync>>,
}

impl ProcessJob {
    pub fn new(command: Command, input: Vec<u8>) -> Self {
        Self { command, input, #[cfg(feature = "seam")] clock: super::clock::Clock::default(), #[cfg(feature = "seam")] after_kill: None }
    }
    /// Injects deadline observations while retaining the real spawn, kill, wait and protocol paths.
    #[cfg(feature = "seam")]
    pub fn with_clock(mut self, now: super::clock::Now) -> Self {
        self.clock = super::clock::injected(now);
        self
    }
    /// Observes the real kill attempt before waiting, allowing a deliberately un-killed test child to clean up.
    #[cfg(feature = "seam")]
    pub fn after_kill(mut self, observe: std::sync::Arc<dyn Fn() + Send + Sync>) -> Self {
        self.after_kill = Some(observe);
        self
    }
}

/// Certifies one job in a fresh process. Its whole-run deadline includes executable startup and protocol exchange.
///
/// At the deadline, the direct child is killed and waited for before returning an error containing `timed out`.
/// A result first observed past the deadline is also rejected. Every error after spawn kills and reaps the child;
/// worker panics, malformed replies and unsuccessful exits fail certification. A bounded worker watch snapshot names
/// a backend call blocked at the deadline when available. The child entry retains the poll
/// watchdog, so blocked polls are also bounded by [`SLACK`] within this process boundary.
///
/// Uses portable `std::process` operations; the kill/reap regression is exercised on Linux. Windows and macOS are
/// supported by the API but their runtime lifecycle behavior has not been validated in this repository.
pub fn certify_process(plan: Plan, mut job: ProcessJob) -> Result<Report, ProcessError> {
    #[cfg(feature = "seam")]
    let clock = job.clock.clone();
    #[cfg(not(feature = "seam"))]
    let clock = super::clock::Clock::default();
    let end = clock.now().checked_add(plan.budget).ok_or("certification budget exceeds the monotonic clock range")?;
    let timeout = || ProcessError::Timeout { budget: plan.budget, call: None };
    if clock.now() >= end {
        return Err(timeout());
    }
    let dir = Exchange::new().map_err(|source| ProcessError::Io { operation: "certification exchange", source })?;
    let request = encode_request(&plan, &job.input, &dir.0.join("watch"))?;
    fs::write(dir.0.join("request"), request).map_err(|source| ProcessError::Io { operation: "certification request", source })?;
    let input = File::open(dir.0.join("request")).map_err(|source| ProcessError::Io { operation: "open certification request", source })?;
    let output = OpenOptions::new().write(true).create_new(true).open(dir.0.join("result")).map_err(|source| ProcessError::Io { operation: "open certification result", source })?;
    if clock.now() >= end {
        return Err(timeout());
    }
    let child = job.command.stdin(Stdio::from(input)).stdout(Stdio::from(output)).spawn().map_err(|source| ProcessError::Io { operation: "certification worker spawn", source })?;
    let mut worker = Worker { child, reaped: false, #[cfg(feature = "seam")] after_kill: job.after_kill.clone() };
    loop {
        if clock.now() >= end {
            // Read only a bounded diagnostic snapshot. Lifecycle cleanup does not depend on its contents.
            worker.terminate().map_err(|source| ProcessError::Io { operation: "terminating timed-out worker", source })?;
            let call = File::open(dir.0.join("watch")).and_then(|f| { let mut s = String::new(); f.take(4096).read_to_string(&mut s)?; Ok(s) }).unwrap_or_default();
            return Err(ProcessError::Timeout { budget: plan.budget, call: (!call.is_empty()).then_some(call) });
        }
        if let Some(status) = worker.child.try_wait().map_err(|source| ProcessError::Io { operation: "certification worker wait", source })? {
            worker.child.wait().map_err(|source| ProcessError::Io { operation: "certification worker reap", source })?;
            worker.reaped = true;
            if clock.now() >= end {
                return Err(timeout());
            }
            if !status.success() {
                return Err(ProcessError::WorkerExit(status.code()));
            }
            let mut bytes = Vec::new();
            File::open(dir.0.join("result")).and_then(|f| f.take((LIMIT + 1) as u64).read_to_end(&mut bytes)).map_err(|source| ProcessError::Io { operation: "certification result", source })?;
            let result = decode_result(&bytes);
            if clock.now() >= end { return Err(timeout()); }
            return result.map_err(ProcessError::Protocol);
        }
        std::thread::sleep((SLACK / 10).min(end.saturating_duration_since(clock.now())));
    }
}

/// Entry point for an explicitly selected worker mode of the application's executable.
///
/// Read the plan and application bytes from stdin, construct the backend/truth from `input` inside `job`, and send
/// the result on stdout. This function always exits the process, including when the watchdog detects a blocked
/// call: no detached backend thread can survive the worker. Invoke it only in the child selected by your command
/// dispatch, never in the application's ordinary mode. Inputs must be reconstructed from serialized bytes; do not
/// open a live device before entering this function. The outer process also covers a stalled worker dispatch.
pub fn certify_worker<J>(job: J) -> !
where
    J: FnOnce(&Checker, &[u8]) -> Result<Report, String> + Send + 'static,
{
    let result = (|| {
        let mut request = Vec::new();
        io::stdin().take((LIMIT + 1) as u64).read_to_end(&mut request).map_err(|e| format!("certification request: {e}"))?;
        let (plan, input, watch_path) = decode_request(&request)?;
        run_worker(plan, watch_path, move |checker| job(checker, &input))
    })();
    let result = encode_result(result);
    let mut out = io::stdout().lock();
    let written = out.write_all(RESULT).and_then(|_| out.write_all(&result)).and_then(|_| out.flush());
    std::process::exit(if written.is_ok() { 0 } else { 1 });
}

/// Runs the real worker watchdog with injected monotonic observations.
#[cfg(feature = "seam")]
pub fn certify_worker_with_clock<J>(now: super::clock::Now, job: J) -> !
where J: FnOnce(&Checker, &[u8]) -> Result<Report, String> + Send + 'static,
{
    super::clock::with(super::clock::injected(now), || certify_worker(job))
}

// This watchdog may return with its job thread alive, but is called only by certify_worker, which always exits
// the child process immediately after reporting. It is deliberately private and has no in-process public caller.
fn run_worker<J>(plan: Plan, watch_path: PathBuf, job: J) -> Result<Report, String>
where
    J: FnOnce(&Checker) -> Result<Report, String> + Send + 'static,
{
    let clock = super::clock::Clock::capture();
    let end = clock.now().checked_add(plan.budget).ok_or("certification budget exceeds the monotonic clock range")?;
    let checker = Checker { plan, watch: Watch::default() };
    let (watch, budget) = (checker.watch.clone(), checker.plan.budget);
    let (tx, rx) = mpsc::channel();
    let job_clock = clock.clone();
    std::thread::spawn(move || {
        let run = || drop(tx.send((job(&checker), job_clock.now())));
        #[cfg(feature = "seam")]
        super::clock::with(job_clock.clone(), run);
        #[cfg(not(feature = "seam"))]
        run();
    });
    let mut published = String::new();
    loop {
        match rx.recv_timeout((SLACK / 10).min(end.saturating_duration_since(clock.now()))) {
            Ok((_, done)) if done > end => return Err(format!("certification completed past its whole-run deadline of {budget:?}")),
            Ok((r, _)) => return r,
            Err(RecvTimeoutError::Disconnected) => return Err("the harness thread panicked".into()),
            Err(RecvTimeoutError::Timeout) => {
                let call = watch.lock().unwrap_or_else(PoisonError::into_inner).clone();
                let what = call.as_ref().map_or("", |c| c.0.as_str());
                if what != published && !watch_path.as_os_str().is_empty() {
                    // Replace atomically so the parent never observes a partial call name.
                    let next = watch_path.with_extension("next");
                    let diagnostic: String = what.chars().take(1024).collect(); // at most 4096 UTF-8 bytes
                    if fs::write(&next, diagnostic).and_then(|_| fs::rename(next, &watch_path)).is_ok() { published = what.to_owned(); }
                }
                let (now, call) = watchdog_observation(&clock, &watch);
                if let Some((what, Some(deadline))) = &call {
                    if now > *deadline + SLACK {
                        return Err(format!("{what}: a poll is still running {SLACK:?} past its deadline"));
                    }
                }
                if now > end {
                    let what = call.map_or("between backend calls".into(), |c| c.0);
                    return Err(format!("{what}: certification still running at its whole-run deadline of {budget:?}"));
                }
            }
        }
    }
}

/// Read time before the current call: a later clock cannot expire an already finished poll.
fn watchdog_observation(clock: &super::clock::Clock, watch: &Watch) -> (Instant, Option<(String, Option<Instant>)>) {
    let now = clock.now();
    let call = watch.lock().unwrap_or_else(PoisonError::into_inner).clone();
    (now, call)
}

struct Worker {
    child: Child,
    reaped: bool,
    #[cfg(feature = "seam")]
    after_kill: Option<std::sync::Arc<dyn Fn() + Send + Sync>>,
}
impl Worker {
    fn terminate(&mut self) -> io::Result<()> {
        let killed: io::Result<()> = self.child.kill();
        #[cfg(feature = "seam")]
        if let Some(observe) = &self.after_kill { observe(); }
        let waited = self.child.wait();
        if waited.is_ok() { self.reaped = true; }
        waited?;
        // A child that exited between try_wait and kill is still reaped successfully.
        if let Err(e) = killed { if e.kind() != io::ErrorKind::InvalidInput { return Err(e); } }
        Ok(())
    }
}
impl Drop for Worker {
    fn drop(&mut self) {
        if !self.reaped { let _ = self.terminate(); }
    }
}

struct Exchange(PathBuf);
impl Exchange {
    fn new() -> io::Result<Self> {
        for _ in 0..100 {
            let n = NEXT.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!("event-vision-sdk-certify-{}-{n}", std::process::id()));
            match fs::create_dir(&path) {
                Ok(()) => return Ok(Self(path)),
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e),
            }
        }
        Err(io::Error::new(io::ErrorKind::AlreadyExists, "certification exchange names exhausted"))
    }
}
impl Drop for Exchange {
    fn drop(&mut self) { let _ = fs::remove_dir_all(&self.0); }
}

fn put(out: &mut Vec<u8>, n: u64) { out.extend_from_slice(&n.to_le_bytes()); }
fn blob(out: &mut Vec<u8>, bytes: &[u8]) { put(out, bytes.len() as u64); out.extend_from_slice(bytes); }
fn duration(out: &mut Vec<u8>, d: Duration) { put(out, d.as_secs()); put(out, d.subsec_nanos() as u64); }
fn encode_request(p: &Plan, input: &[u8], watch_path: &std::path::Path) -> Result<Vec<u8>, String> {
    let mut out = REQUEST.to_vec();
    for n in [p.stop_after, p.settle] { put(&mut out, n as u64); }
    for d in [p.idle, p.poll, p.budget] { duration(&mut out, d); }
    put(&mut out, p.configs.len() as u64);
    for c in &p.configs { put(&mut out, c.after as u64); blob(&mut out, c.facility.as_bytes()); blob(&mut out, &c.value); }
    // Diagnostics are optional on a non-UTF-8 temporary path; certification and cleanup still work.
    blob(&mut out, watch_path.to_str().unwrap_or("").as_bytes());
    blob(&mut out, input);
    if out.len() > LIMIT { return Err("certification request exceeds 1 MiB".into()); }
    Ok(out)
}

struct Bytes<'a>(&'a [u8]);
impl<'a> Bytes<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        if n > self.0.len() { return Err("truncated certification protocol".into()); }
        let (a, b) = self.0.split_at(n); self.0 = b; Ok(a)
    }
    fn number(&mut self) -> Result<u64, String> { Ok(u64::from_le_bytes(self.take(8)?.try_into().map_err(|_| "invalid protocol integer")?)) }
    fn size(&mut self) -> Result<usize, String> { self.number()?.try_into().map_err(|_| "protocol integer exceeds platform usize".into()) }
    fn blob(&mut self) -> Result<&'a [u8], String> { let n = self.size()?; self.take(n) }
    fn duration(&mut self) -> Result<Duration, String> {
        let (secs, nanos) = (self.number()?, self.number()?);
        if nanos >= 1_000_000_000 { return Err("invalid protocol duration".into()); }
        Ok(Duration::new(secs, nanos as u32))
    }
    fn finished(&self) -> Result<(), String> { if self.0.is_empty() { Ok(()) } else { Err("trailing certification protocol bytes".into()) } }
}
fn decode_request(bytes: &[u8]) -> Result<(Plan, Vec<u8>, PathBuf), String> {
    if bytes.len() > LIMIT || !bytes.starts_with(REQUEST) { return Err("invalid certification request/version/size".into()); }
    let mut b = Bytes(&bytes[REQUEST.len()..]);
    let (stop_after, settle) = (b.size()?, b.size()?);
    let (idle, poll, budget) = (b.duration()?, b.duration()?, b.duration()?);
    let count = b.size()?;
    if count > LIMIT / 24 { return Err("too many certification configurations".into()); }
    let mut configs = Vec::new();
    for _ in 0..count {
        let after = b.size()?;
        let facility = std::str::from_utf8(b.blob()?).map_err(|e| e.to_string())?.to_owned();
        let value = b.blob()?.to_vec();
        // Plan's public facility type is static. These names live only until this worker process exits.
        configs.push(ConfigCase { after, facility: Box::leak(facility.into_boxed_str()), value });
    }
    let watch_path = PathBuf::from(std::str::from_utf8(b.blob()?).map_err(|e| e.to_string())?);
    let input = b.blob()?.to_vec();
    b.finished()?;
    Ok((Plan { configs, stop_after, idle, settle, poll, budget }, input, watch_path))
}
fn encode_result(r: Result<Report, String>) -> Vec<u8> {
    let mut out = Vec::new();
    match r {
        Ok(r) => { out.push(0); for n in [r.packets, r.faults, r.verdicts, r.pending] { put(&mut out, n as u64); } }
        Err(e) => {
            out.push(1);
            blob(&mut out, if e.len() > LIMIT / 2 { b"certification worker error exceeds protocol limit" } else { e.as_bytes() });
        }
    }
    out
}
fn decode_result(bytes: &[u8]) -> Result<Report, String> {
    if bytes.len() > LIMIT { return Err("certification worker output exceeds 1 MiB".into()); }
    let at = bytes.windows(RESULT.len()).position(|w| w == RESULT).ok_or("certification worker returned no protocol result")?;
    let mut b = Bytes(&bytes[at + RESULT.len()..]);
    let result = match b.take(1)? {
        [0] => Ok(Report { packets: b.size()?, faults: b.size()?, verdicts: b.size()?, pending: b.size()? }),
        [1] => Err(std::str::from_utf8(b.blob()?).map_err(|e| e.to_string())?.to_owned()),
        _ => return Err("invalid certification worker result tag".into()),
    };
    b.finished()?;
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    #[test]
    fn watchdog_clock_precedes_current_call_snapshot() {
        let base = Instant::now();
        let watch = Watch::default();
        let job_watch = watch.clone();
        let (poll_started, polling) = mpsc::channel();
        let (finish_poll, poll_finished) = mpsc::channel();
        let (stop_started, stopped) = mpsc::channel();
        let (finish_stop, stop_finished) = mpsc::channel();
        let worker = std::thread::spawn(move || {
            super::super::watched(&job_watch, "packet 145", Some(base), || {
                poll_started.send(()).unwrap();
                poll_finished.recv().unwrap();
            });
            super::super::watched(&job_watch, "stop after End", None, || {
                stop_started.send(()).unwrap();
                stop_finished.recv().unwrap();
            });
        });
        polling.recv().unwrap();
        let stopped = Mutex::new(stopped);
        let clock = super::super::clock::injected(Arc::new(move || {
            finish_poll.send(()).unwrap();
            stopped.lock().unwrap().recv().unwrap();
            base + Duration::from_secs(10_000)
        }));
        let (now, call) = watchdog_observation(&clock, &watch);
        finish_stop.send(()).unwrap();
        worker.join().unwrap();
        assert!(now > base + SLACK);
        assert_eq!(call, Some(("stop after End".to_owned(), None)), "WATCHDOG_CLOCK_MUST_PRECEDE_CALL_SNAPSHOT");
    }
}
