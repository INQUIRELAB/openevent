use crate::common::{geometry, Columns};
use crate::registry::{EventSlice, Format, FormatReader, FormatWriter, ReaderEntry, WriterEntry};
use crate::{Kind, OpenError, Opened, Request};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::process::{Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use unievent_core::Sink;
use unievent_evt::TimeBase;

pub const PATH_VAR: &str = "EVENT_VISION_SDK_FORMAT_PATH";
pub const DEFAULT_TIMEOUT_S: u64 = 20;
const HEAD_MAX: u64 = 1 << 20;
const STDERR_KEEP: usize = 64 << 10;

fn strings(v: &Value, key: &str) -> Result<Vec<String>, String> {
    match v.get(key) {
        None => Ok(Vec::new()),
        Some(Value::Array(a)) => a.iter().map(|s| s.as_str().map(str::to_string).ok_or_else(|| format!("{key} must hold strings"))).collect(),
        Some(_) => Err(format!("{key} must be a list of strings")),
    }
}

fn hex(s: &str) -> Result<Vec<u8>, String> {
    if s.len() % 2 != 0 { return Err(format!("magic_hex {s:?} has an odd length")); }
    (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).map_err(|_| format!("magic_hex {s:?} is not hex"))).collect()
}

type Manifest = (Format, Option<Vec<String>>, Option<Vec<String>>, Duration);

fn manifest(bytes: &[u8]) -> Result<Manifest, String> {
    let v: Value = serde_json::from_slice(bytes).map_err(|e| e.to_string())?;
    let name = v.get("name").and_then(Value::as_str).ok_or("a manifest needs a name")?;
    let mut f = Format::new(name);
    f.aliases = strings(&v, "aliases")?.iter().map(|s| s.to_ascii_lowercase()).collect();
    f.extensions = strings(&v, "extensions")?.iter().map(|s| s.trim_start_matches('.').to_ascii_lowercase()).collect();
    f.magic = strings(&v, "magic_hex")?.iter().map(|s| hex(s)).collect::<Result<_, _>>()?;
    f.description = v.get("description").and_then(Value::as_str).unwrap_or("").to_string();
    let read = v.get("read").map(|_| strings(&v, "read")).transpose()?;
    let write = v.get("write").map(|_| strings(&v, "write")).transpose()?;
    if read.as_ref().is_some_and(Vec::is_empty) || write.as_ref().is_some_and(Vec::is_empty) { return Err("read and write commands must not be empty".into()); }
    if read.is_none() && write.is_none() { return Err("a manifest needs a read or a write command".into()); }
    let timeout = match v.get("timeout_s") {
        None => DEFAULT_TIMEOUT_S,
        Some(t) => t.as_u64().filter(|&t| t > 0).ok_or("timeout_s must be a whole number of seconds above 0")?,
    };
    Ok((f, read, write, Duration::from_secs(timeout)))
}

pub(crate) fn load(readers: &mut Vec<ReaderEntry>, writers: &mut Vec<WriterEntry>) {
    let Some(dirs) = std::env::var_os("EVENT_VISION_SDK_FORMAT_PATH") else { return };
    let builtin = (readers.len(), writers.len());
    for (p, bytes, dir) in crate::trust::manifests(PATH_VAR, &dirs) {
        let (format, read, write, timeout) = match bytes.and_then(|b| manifest(&b)) {
            Ok(m) => m,
            Err(e) => { eprintln!("event-vision-sdk: format manifest {} ignored: {e}", p.display()); continue }
        };
        let clash = |names: Vec<&Format>| names.into_iter().find(|f| std::iter::once(&format.name).chain(&format.aliases).any(|n| f.answers_to(n))).map(|f| f.name.clone());
        if read.is_some() {
            if let Some(c) = clash(readers.iter().map(|e| &e.format).collect()) { eprintln!("event-vision-sdk: format manifest {} ignored: reader name taken by '{c}'", p.display()); continue }
        }
        if write.is_some() {
            if let Some(c) = clash(writers.iter().map(|e| &e.format).collect()) { eprintln!("event-vision-sdk: format manifest {} ignored: writer name taken by '{c}'", p.display()); continue }
        }
        if let Some(why) = crate::registry::builtin_claim(&format, &readers[..builtin.0], &writers[..builtin.1]) {
            eprintln!("event-vision-sdk: format manifest {} ignored: {why}; built-in detection always wins", p.display());
            continue;
        }
        let base = p.parent().map(|d| d.to_path_buf()).unwrap_or_default();
        let ext = |cmd| Arc::new(External { name: format.name.clone(), cmd, base: base.clone(), dir: dir.clone(), timeout });
        if let Some(cmd) = read {
            readers.push(ReaderEntry { format: format.clone(), kind: Kind::Registered, reader: Some(ext(cmd)) });
        }
        if let Some(cmd) = write {
            writers.push(WriterEntry { format: format.clone(), writer: ext(cmd) });
        }
    }
}

pub(crate) fn command_reader(name: &str, cmd: Vec<String>, base: std::path::PathBuf, dir: Arc<crate::trust::Dir>, timeout: Duration) -> Arc<dyn FormatReader> {
    Arc::new(External { name: name.to_string(), cmd, base, dir, timeout })
}

struct External {
    name: String,
    cmd: Vec<String>,
    base: std::path::PathBuf,
    #[cfg_attr(not(windows), allow(dead_code))]
    dir: Arc<crate::trust::Dir>,
    timeout: Duration,
}

fn fill(arg: &str, path: &str, dir: &str) -> (String, Vec<usize>) {
    let mut out = String::with_capacity(arg.len());
    let mut at = Vec::new();
    let mut rest = arg;
    while let Some(i) = rest.find('{') {
        out.push_str(&rest[..i]);
        let tail = &rest[i..];
        rest = if let Some(t) = tail.strip_prefix("{path}") {
            out.push_str(path);
            t
        } else if let Some(t) = tail.strip_prefix("{dir}") {
            at.push(out.len());
            out.push_str(dir);
            if cfg!(windows) {
                let n = t.find('{').unwrap_or(t.len());
                out.push_str(&t[..n].replace('/', "\\"));
                &t[n..]
            } else {
                t
            }
        } else {
            out.push('{');
            &tail[1..]
        };
    }
    out.push_str(rest);
    (out, at)
}

#[cfg(windows)]
fn fits(targets: &[(std::path::PathBuf, bool)]) -> bool {
    use std::os::windows::ffi::OsStrExt;
    const MAX_PATH: usize = 260;
    const MAX_DIR: usize = MAX_PATH - 12;
    targets.iter().all(|(p, program)| {
        let file = *program || std::fs::metadata(p).is_ok_and(|m| m.is_file());
        p.as_os_str().encode_wide().count() + 1 <= if file { MAX_PATH } else { MAX_DIR }
    })
}

struct Progress(Instant, AtomicU64);

impl Progress {
    fn tick(&self) { self.1.store(self.0.elapsed().as_millis() as u64, Ordering::Relaxed) }
    fn idle(&self) -> Duration { self.0.elapsed().saturating_sub(Duration::from_millis(self.1.load(Ordering::Relaxed))) }
}

#[cfg(windows)]
struct Job(windows_sys::Win32::Foundation::HANDLE);

#[cfg(windows)]
unsafe impl Send for Job {}

#[cfg(windows)]
impl Job {
    fn holding(child: &std::process::Child) -> Option<Job> {
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::System::JobObjects::*;
        unsafe {
            let h = CreateJobObjectW(std::ptr::null(), std::ptr::null());
            if h.is_null() { return None }
            let job = Job(h);
            let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
            info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            if SetInformationJobObject(h, JobObjectExtendedLimitInformation, &info as *const _ as *const _, std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32) == 0 { return None }
            if AssignProcessToJobObject(h, child.as_raw_handle() as _) == 0 { return None }
            Some(job)
        }
    }
    fn terminate(&self) {
        unsafe { windows_sys::Win32::System::JobObjects::TerminateJobObject(self.0, 1); }
    }
}

#[cfg(windows)]
impl Drop for Job {
    fn drop(&mut self) {
        unsafe { windows_sys::Win32::Foundation::CloseHandle(self.0); }
    }
}

struct Child {
    child: std::process::Child,
    reaped: bool,
    #[cfg(windows)]
    job: Option<Job>,
}

impl Child {
    fn kill(&mut self) {
        if self.reaped { return }
        #[cfg(unix)]
        unsafe { libc::kill(-(self.child.id() as libc::pid_t), libc::SIGKILL); }
        #[cfg(windows)]
        if let Some(j) = &self.job { j.terminate() }
        let _ = self.child.kill();
    }
    fn exited(&mut self) -> std::io::Result<Option<ExitStatus>> {
        let s = self.child.try_wait()?;
        self.reaped |= s.is_some();
        Ok(s)
    }
}

impl Drop for Child {
    fn drop(&mut self) {
        if !self.reaped {
            self.kill();
            let _ = self.child.wait();
        }
    }
}

enum Io {
    Read(std::process::ChildStdout),
    Write(std::process::ChildStdin),
}

impl External {
    #[cfg_attr(not(windows), allow(unused_variables))]
    fn dir(&self, path: &str) -> std::path::PathBuf {
        #[cfg(windows)]
        if !fits(&self.targets(path)) { return self.dir.long.clone() }
        self.base.clone()
    }

    #[cfg(windows)]
    fn targets(&self, path: &str) -> Vec<(std::path::PathBuf, bool)> {
        let dir = self.base.to_string_lossy();
        let mut out = Vec::new();
        for (i, a) in self.cmd.iter().enumerate() {
            let (s, at) = fill(a, path, &dir);
            for (k, &start) in at.iter().enumerate() {
                out.push((std::path::PathBuf::from(&s[start..at.get(k + 1).copied().unwrap_or(s.len())]), i == 0));
            }
            let program = std::path::Path::new(&s);
            if i == 0 && program.is_relative() && program.components().count() > 1 { out.push((self.base.join(program), true)) }
        }
        out.into_iter().map(|(p, program)| (std::path::absolute(&p).unwrap_or(p), program)).collect()
    }

    fn command(&self, path: &str, base: &std::path::Path) -> Command {
        let path = match path.strip_prefix("/proc/self/") {
            Some(rest) => format!("/proc/{}/{rest}", std::process::id()),
            None => path.to_string(),
        };
        let dir = base.to_string_lossy();
        let args: Vec<String> = self.cmd.iter().map(|a| fill(a, &path, &dir).0).collect();
        let program = std::path::Path::new(&args[0]);
        let mut c = if program.is_relative() && program.components().count() > 1 {
            Command::new(base.join(program.components().filter(|c| *c != std::path::Component::CurDir).collect::<std::path::PathBuf>()))
        } else {
            Command::new(program)
        };
        c.args(&args[1..]);
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            c.process_group(0);
            #[cfg(target_os = "linux")]
            unsafe {
                c.pre_exec(|| {
                    if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL) != 0 { return Err(std::io::Error::last_os_error()) }
                    Ok(())
                });
            }
        }
        c
    }

    fn failed(&self, what: &str, status: ExitStatus, stderr: &[u8]) -> OpenError {
        format!("format plugin '{}' {what} failed ({status}): {}", self.name, String::from_utf8_lossy(stderr).trim()).into()
    }

    fn run<T: Send>(&self, path: &str, what: &str, writing: bool, work: impl FnOnce(Io, &Progress) -> Result<T, String> + Send) -> Result<T, OpenError> {
        let base = self.dir(path);
        let mut cmd = self.command(path, &base);
        cmd.stdin(if writing { Stdio::piped() } else { Stdio::null() }).stdout(if writing { Stdio::null() } else { Stdio::piped() }).stderr(Stdio::piped());
        #[cfg(windows)]
        let _pinned = crate::trust::pin(&self.dir, &base).map_err(|e| OpenError::from(format!("format plugin '{}': {e}", self.name)))?;
        #[cfg(windows)]
        for (t, _) in self.targets(path) {
            crate::trust::inside(&self.dir, &t).map_err(|e| OpenError::from(format!("format plugin '{}': {e}", self.name)))?;
        }
        let child = cmd.spawn().map_err(|e| OpenError::from(format!("format plugin '{}': cannot start {:?}: {e}", self.name, self.cmd[0])))?;
        #[cfg(windows)]
        let job = Job::holding(&child);
        let mut child = Child { child, reaped: false, #[cfg(windows)] job };
        let io = if writing { Io::Write(child.child.stdin.take().unwrap()) } else { Io::Read(child.child.stdout.take().unwrap()) };
        let stderr = child.child.stderr.take().unwrap();
        let progress = Progress(Instant::now(), AtomicU64::new(0));
        let (etx, erx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let mut keep = Vec::new();
            let mut r = stderr;
            let _ = r.by_ref().take(STDERR_KEEP as u64).read_to_end(&mut keep);
            let _ = std::io::copy(&mut r, &mut std::io::sink());
            let _ = etx.send(keep);
        });
        let (status, result, late) = std::thread::scope(|s| {
            let (tx, rx) = std::sync::mpsc::channel();
            let progress = &progress;
            s.spawn(move || { let _ = tx.send(work(io, progress)); });
            let mut late = false;
            let mut result = None;
            let status = loop {
                if result.is_none() {
                    let got = match rx.recv_timeout(Duration::from_millis(10)) {
                        Ok(r) => Some(r),
                        Err(std::sync::mpsc::RecvTimeoutError::Timeout) => None,
                        Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => Some(Err("the plug-in pipe thread stopped".into())),
                    };
                    if let Some(r) = got {
                        progress.tick();
                        if r.is_err() { child.kill(); }
                        result = Some(r);
                    }
                } else {
                    match child.exited() {
                        Ok(Some(st)) => break Ok(st),
                        Ok(None) => std::thread::sleep(Duration::from_millis(5)),
                        Err(e) => { child.kill(); break Err(e) }
                    }
                }
                if !late && progress.idle() > self.timeout {
                    late = true;
                    child.kill();
                }
            };
            (status, result.unwrap_or_else(|| Err("the plug-in pipe thread stopped".into())), late)
        });
        let status = status?;
        let err = erx.recv_timeout(Duration::from_secs(1)).unwrap_or_default();
        if late {
            return Err(format!("format plugin '{}' {what} made no progress for {} s and was stopped (raise timeout_s in its manifest if it needs longer)", self.name, self.timeout.as_secs()).into());
        }
        if !status.success() { return Err(self.failed(what, status, &err)); }
        result.map_err(|e| format!("format plugin '{}' {what}: {e}", self.name).into())
    }
}

fn read_records(out: std::process::ChildStdout, progress: &Progress) -> Result<(Value, Vec<u8>), String> {
    let mut r = BufReader::new(out);
    let mut line = Vec::new();
    r.by_ref().take(HEAD_MAX).read_until(b'\n', &mut line).map_err(|e| e.to_string())?;
    if line.pop() != Some(b'\n') { return Err(format!("wrote no JSON header line (one line of at most {HEAD_MAX} bytes)")); }
    progress.tick();
    let head: Value = serde_json::from_slice(&line).map_err(|e| format!("header: {e}"))?;
    let n = head.get("events").and_then(Value::as_u64).ok_or("the header line must announce \"events\": the number of records that follow")?;
    let want = n.checked_mul(16).ok_or("announced event count is too large")?;
    let mut buf = Vec::with_capacity(want.min(1 << 26) as usize);
    let mut chunk = vec![0u8; 1 << 16];
    loop {
        let room = (want - buf.len() as u64).min(chunk.len() as u64) as usize;
        let k = r.read(&mut chunk[..room.max(1)]).map_err(|e| e.to_string())?;
        if k == 0 { break }
        if room == 0 { return Err(format!("wrote more than the {n} records it announced")) }
        buf.extend_from_slice(&chunk[..k]);
        progress.tick();
    }
    if buf.len() as u64 != want {
        return Err(format!("wrote {} record bytes, not the {n} 16-byte records it announced", buf.len()));
    }
    Ok((head, buf))
}

impl FormatReader for External {
    fn decode(&self, path: &str, req: &Request, _: TimeBase, sink: &mut dyn Sink) -> Result<Opened, OpenError> {
        if req.stream.is_some() || req.columns.is_some() || req.chip.is_some() || req.convention.is_some() || req.time_unit.is_some() || req.timestamp_unit.is_some() {
            return Err(format!("format plugin '{}' takes no stream, columns, chip, convention or time unit", self.name).into());
        }
        let (head, records) = self.run(path, "reader", false, |io, progress| match io {
            Io::Read(out) => read_records(out, progress),
            Io::Write(_) => unreachable!(),
        })?;
        let stored = match (head.get("width").and_then(Value::as_u64), head.get("height").and_then(Value::as_u64)) {
            (Some(w), Some(h)) => Some((u16::try_from(w).map_err(|_| "plugin width too large")?, u16::try_from(h).map_err(|_| "plugin height too large")?)),
            _ => None,
        };
        let g = geometry(stored, req.geometry, &self.name)?;
        let mut cols = Columns::with_capacity(records.len() / 16);
        for (i, r) in records.chunks_exact(16).enumerate() {
            let x = u16::from_le_bytes([r[0], r[1]]) as i64;
            let y = u16::from_le_bytes([r[2], r[3]]) as i64;
            let p = i16::from_le_bytes([r[4], r[5]]) as i64;
            let t = i64::from_le_bytes(r[8..16].try_into().unwrap());
            cols.push(i, x, y, p, t, g)?;
        }
        let header = head.get("header").and_then(Value::as_object).map(|m| m.iter().map(|(k, v)| (k.clone(), v.as_str().map_or_else(|| v.to_string(), str::to_string))).collect()).unwrap_or_default();
        let format = head.get("format").and_then(Value::as_str).unwrap_or(&self.name).to_string();
        cols.deliver(path, &format, g, header, sink)
    }

    fn runs_command(&self) -> bool { true }
}

impl FormatWriter for External {
    fn write(&self, path: &str, ev: &EventSlice<'_>, header: &[(String, String)]) -> Result<u64, OpenError> {
        let head = json!({"width": ev.geometry.width, "height": ev.geometry.height, "events": ev.len(), "header": header.iter().map(|(k, v)| (k.clone(), Value::String(v.clone()))).collect::<serde_json::Map<_, _>>()});
        self.run(path, "writer", true, |io, progress| {
            let Io::Write(stdin) = io else { unreachable!() };
            let mut stdin = std::io::BufWriter::new(stdin);
            (|| -> std::io::Result<()> {
                stdin.write_all(head.to_string().as_bytes())?;
                stdin.write_all(b"\n")?;
                for i in 0..ev.len() {
                    let mut r = [0u8; 16];
                    r[0..2].copy_from_slice(&ev.x[i].to_le_bytes());
                    r[2..4].copy_from_slice(&ev.y[i].to_le_bytes());
                    r[4..6].copy_from_slice(&(ev.p[i] as i16).to_le_bytes());
                    r[8..16].copy_from_slice(&ev.t[i].to_le_bytes());
                    stdin.write_all(&r)?;
                    if i % 4096 == 0 { progress.tick(); }
                }
                stdin.flush()
            })().map_err(|e| e.to_string())
        })?;
        Ok(16 * ev.len() as u64)
    }
}
