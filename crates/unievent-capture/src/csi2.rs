//! Raspberry Pi 5 CSI-2 receiver (rp1-cfe) discard counters, read from debugfs `csi2_regs`.
//!
//! Register layout (rp1_cfe `csi2.c`): bits 23..0 = discard count, 29..24 = data type of the last discarded
//! packet, 31..30 = virtual channel. The counters are never cleared, so a capture compares two reads: the count
//! difference modulo 2^24, and at least one new discard when the DT/VC byte changed even though the count delta is
//! 0. A count at 0xFFFFFF cannot prove "no new discard", so it is reported as saturated (the ledger then records
//! `Unknown`, never zero). Same rules as the GenX320 driver's capture verifier.

use std::collections::VecDeque;
use std::fs::File;
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

pub const NAMES: [&str; 4] = ["OVERFLOW", "INACTIVE", "UNMATCHED", "LEN_LIMIT"];
const SAT: u32 = 0x00FF_FFFF;
pub const DEFAULT_PATH: &str = "/sys/kernel/debug/rp1-cfe:1f00110000.csi/csi2_regs";

/// Raw register values in [`NAMES`] order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Snapshot(pub [u32; 4]);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Delta {
    /// New discards (count difference mod 2^24, at least 1 when the DT/VC byte changed).
    pub new: u64,
    pub count_delta: u32,
    pub dt_vc_changed: bool,
    /// Either read sat at 0xFFFFFF: zero new discards cannot be proven.
    pub saturated: bool,
    /// When saturated: the discards known to be new (the earlier read was below 0xFFFFFF, the later one at it).
    pub at_least: u64,
}

/// A malformed receiver register snapshot. Parsing performs no I/O.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ParseError {
    /// A named register is absent.
    Missing(&'static str),
    /// A named register is not a hexadecimal u32.
    BadValue { counter: &'static str, value: String },
}
impl std::fmt::Display for ParseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Missing(counter) => write!(f, "CSI2_DISCARDS_{counter} missing from csi2_regs"),
            Self::BadValue { counter, value } => write!(f, "bad value '{value}' for CSI2_DISCARDS_{counter}"),
        }
    }
}
impl std::error::Error for ParseError {}

impl Snapshot {
    /// Parses `CSI2_DISCARDS_<NAME> 0x...` lines; every one of the four must be present.
    pub fn parse(text: &str) -> Result<Self, ParseError> {
        let mut v = [None; 4];
        for line in text.lines() {
            let mut it = line.split_whitespace();
            let (Some(k), Some(val)) = (it.next(), it.next()) else { continue };
            let Some(name) = k.strip_prefix("CSI2_DISCARDS_") else { continue };
            if let Some(i) = NAMES.iter().position(|n| *n == name) {
                let h = val.trim_start_matches("0x").trim_start_matches("0X");
                v[i] = Some(u32::from_str_radix(h, 16).map_err(|_| ParseError::BadValue { counter: NAMES[i], value: val.into() })?);
            }
        }
        let mut out = [0u32; 4];
        for (i, x) in v.iter().enumerate() {
            out[i] = x.ok_or(ParseError::Missing(NAMES[i]))?;
        }
        Ok(Snapshot(out))
    }

    pub fn count(&self, i: usize) -> u32 {
        self.0[i] & SAT
    }

    /// New discards of counter `i` between `self` (earlier) and `later`.
    pub fn delta(&self, later: &Snapshot, i: usize) -> Delta {
        let (a, b) = (self.0[i], later.0[i]);
        let count_delta = (b & SAT).wrapping_sub(a & SAT) & SAT;
        let dt_vc_changed = (a >> 24) != (b >> 24);
        Delta {
            new: if count_delta > 0 { count_delta as u64 } else { dt_vc_changed as u64 },
            count_delta,
            dt_vc_changed,
            saturated: (a & SAT) == SAT || (b & SAT) == SAT,
            at_least: if (b & SAT) == SAT && (a & SAT) != SAT { (SAT - (a & SAT)) as u64 } else { 0 },
        }
    }

    pub fn to_json(&self) -> String {
        let mut s = String::from("{");
        for (i, n) in NAMES.iter().enumerate() {
            let v = self.0[i];
            s += &format!("{}\"{n}\":{{\"raw\":\"0x{v:08x}\",\"count\":{},\"dt\":{},\"vc\":{}}}", if i > 0 { "," } else { "" }, v & SAT, (v >> 24) & 0x3F, v >> 30);
        }
        s.push('}');
        s
    }
}

/// Finds the rp1-cfe `csi2_regs` file: the first `/sys/kernel/debug/rp1-cfe*` directory that has one, else
/// [`DEFAULT_PATH`] (debugfs may not be listable without root).
pub fn find_regs() -> PathBuf {
    if let Ok(rd) = std::fs::read_dir("/sys/kernel/debug") {
        for e in rd.flatten() {
            if e.file_name().to_string_lossy().starts_with("rp1-cfe") {
                let p = e.path().join("csi2_regs");
                if p.exists() {
                    return p;
                }
            }
        }
    }
    PathBuf::from(DEFAULT_PATH)
}

/// Counter reader whose setup happens in [`Reader::open`], before STREAMON, so that [`Reader::request`] inside the
/// capture loop never spawns a process or waits on one (a `sudo -n cat` takes about 7 ms on the Pi 5, nearly the
/// whole 7.7 ms that 32 buffers hold at a 240 us window).
/// - Direct: the file opened once (root); a read is seek(0) and read of that fd (debugfs regenerates the text).
/// - Helper: when the open is refused, one `sudo -n` shell is started (no password prompt; fails rather than
///   blocks) that prints the file once per request line. `request` writes one line to its stdin and returns;
///   `collect` reads the replies later, in request order.
pub struct Reader {
    path: PathBuf,
    mode: Mode,
    /// One entry per request not yet collected: `Some` = already known, `None` = the helper's next reply.
    pending: VecDeque<Option<Result<Snapshot, String>>>,
}

enum Mode {
    Direct(File),
    Helper { child: Child, stdin: Option<ChildStdin>, stdout: BufReader<ChildStdout> },
    Failed(String),
}

const END: &str = "@@csi2_regs_end";

impl Reader {
    pub fn open(path: &Path) -> Self {
        let mode = match File::open(path) {
            Ok(f) => Mode::Direct(f),
            Err(e) => {
                let script = format!("while read -r _; do cat -- \"$1\" 2>&1; echo \"{END} $?\"; done");
                match Command::new("sudo").args(["-n", "sh", "-c", &script, "sh"]).arg(path).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn() {
                    Ok(mut child) => {
                        let (stdin, stdout) = (child.stdin.take(), child.stdout.take());
                        match (stdin, stdout) {
                            (Some(i), Some(o)) => Mode::Helper { child, stdin: Some(i), stdout: BufReader::new(o) },
                            _ => Mode::Failed(format!("open {}: {e}; sudo helper without pipes", path.display())),
                        }
                    }
                    Err(e2) => Mode::Failed(format!("open {}: {e}; sudo -n sh: {e2}", path.display())),
                }
            }
        };
        Self { path: path.to_path_buf(), mode, pending: VecDeque::new() }
    }

    /// Starts one read without waiting for a process: direct mode reads now (tens of microseconds), helper mode
    /// queues a request line.
    pub fn request(&mut self) {
        let now = match &mut self.mode {
            Mode::Direct(f) => {
                let mut text = String::with_capacity(2048);
                Some(f.seek(SeekFrom::Start(0)).and_then(|_| f.read_to_string(&mut text)).map_err(|e| format!("read {}: {e}", self.path.display())).and_then(|_| Snapshot::parse(&text).map_err(|e| e.to_string())))
            }
            Mode::Helper { stdin, .. } => match stdin.as_mut().map(|i| i.write_all(b"r\n").and_then(|_| i.flush())) {
                Some(Ok(())) => None,
                Some(Err(e)) => Some(Err(format!("sudo helper for {}: {e}", self.path.display()))),
                None => Some(Err("sudo helper closed".into())),
            },
            Mode::Failed(s) => Some(Err(s.clone())),
        };
        self.pending.push_back(now);
    }

    /// The oldest uncollected request's result (waits for the helper's reply if it has not arrived).
    pub fn collect(&mut self) -> Result<Snapshot, String> {
        match self.pending.pop_front() {
            None => Err("no counter read was requested".into()),
            Some(Some(r)) => r,
            Some(None) => {
                let Mode::Helper { child, stdout, .. } = &mut self.mode else { unreachable!("only the helper defers replies") };
                let mut text = String::new();
                loop {
                    let mut line = String::new();
                    match stdout.read_line(&mut line) {
                        Ok(0) | Err(_) => {
                            let mut err = String::new();
                            if let Some(e) = child.stderr.as_mut() {
                                let _ = e.read_to_string(&mut err);
                            }
                            return Err(format!("sudo -n helper for {} ended: {}", self.path.display(), err.trim()));
                        }
                        Ok(_) => match line.strip_prefix(END) {
                            Some(rc) if rc.trim() == "0" => return Snapshot::parse(&text).map_err(|e| e.to_string()),
                            Some(rc) => return Err(format!("cat {} (rc {}): {}", self.path.display(), rc.trim(), text.trim())),
                            None => text.push_str(&line),
                        },
                    }
                }
            }
        }
    }

    /// True when reads happen at `request` time (the file is open), so their times are known.
    pub fn is_direct(&self) -> bool {
        matches!(self.mode, Mode::Direct(_))
    }

    /// `request` then `collect`: for reads outside the capture loop.
    pub fn read(&mut self) -> Result<Snapshot, String> {
        self.request();
        self.collect()
    }
}

impl Drop for Reader {
    fn drop(&mut self) {
        if let Mode::Helper { child, stdin, .. } = &mut self.mode {
            drop(stdin.take()); // EOF ends the helper's loop
            let _ = child.wait();
        }
    }
}
