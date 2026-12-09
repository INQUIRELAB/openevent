//! The interface every source implements ([`Backend`]), the counting hook ([`Tap`]) it reports its acquisition
//! through, owned by a [`Meter`], and the [`harness`] that checks a source against a [`harness::Truth`] computed from
//! the source's options and the harness's own ledger: each packet validated, then admitted both as published and
//! through the wire; payload, decoded events, effective configuration and counters compared with the truth; faults
//! injected on the published frames, and read failures injected at the counting hook.

pub mod harness;

use std::io;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Instant;
use unievent_contract::{cause, BackendContract, Packet, WireError};
use unievent_core::{BootId, StreamId};

/// The most bytes [`intern`] and [`intern_versions`] keep for the life of the process, over every backend.
pub const IDENTITY_BYTES: usize = 64 << 10;

struct Interned {
    used: usize,
    strs: Vec<&'static str>,
    lists: Vec<&'static [(&'static str, &'static str)]>,
}

static INTERNED: Mutex<Interned> = Mutex::new(Interned { used: 0, strs: Vec::new(), lists: Vec::new() });

impl Interned {
    /// One string kept: the same one again costs nothing; a new one costs its length plus a slot, within the bound.
    fn str(&mut self, s: &str) -> Option<&'static str> {
        if let Some(&k) = self.strs.iter().find(|&&k| k == s) {
            return Some(k);
        }
        let cost = s.len() + core::mem::size_of::<&str>();
        if self.used + cost > IDENTITY_BYTES {
            return None;
        }
        self.used += cost;
        let k: &'static str = Box::leak(s.into());
        self.strs.push(k);
        Some(k)
    }
}

pub fn same_file(a: &std::path::Path, b: &std::path::Path) -> bool {
    let (Ok(ma), Ok(mb)) = (std::fs::metadata(a), std::fs::metadata(b)) else { return false };
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if ma.dev() == mb.dev() && ma.ino() == mb.ino() {
            return true;
        }
    }
    #[cfg(windows)]
    if let (Some(x), Some(y)) = (windows_file_id(a), windows_file_id(b)) {
        return x == y;
    }
    let _ = (ma, mb);
    matches!((std::fs::canonicalize(a), std::fs::canonicalize(b)), (Ok(x), Ok(y)) if x == y)
}

#[cfg(windows)]
fn windows_file_id(p: &std::path::Path) -> Option<(u32, u64)> {
    use std::os::windows::fs::OpenOptionsExt;
    use std::os::windows::io::AsRawHandle;
    #[repr(C)]
    struct ByHandleFileInformation {
        attributes: u32,
        created: [u32; 2],
        accessed: [u32; 2],
        written: [u32; 2],
        volume_serial: u32,
        size_high: u32,
        size_low: u32,
        links: u32,
        index_high: u32,
        index_low: u32,
    }
    extern "system" {
        fn GetFileInformationByHandle(file: *mut core::ffi::c_void, info: *mut ByHandleFileInformation) -> i32;
    }
    const FILE_SHARE_ALL: u32 = 7;
    const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;
    let f = std::fs::OpenOptions::new().access_mode(0).share_mode(FILE_SHARE_ALL).custom_flags(FILE_FLAG_BACKUP_SEMANTICS).open(p).ok()?;
    let mut info = core::mem::MaybeUninit::<ByHandleFileInformation>::zeroed();
    if unsafe { GetFileInformationByHandle(f.as_raw_handle(), info.as_mut_ptr()) } == 0 {
        return None;
    }
    let info = unsafe { info.assume_init() };
    Some((info.volume_serial, (u64::from(info.index_high) << 32) | u64::from(info.index_low)))
}

#[cfg(test)]
mod same_file_tests {
    use super::same_file;

    fn scratch(name: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("event-vision-sdk-same-file-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn a_hard_link_is_the_same_file_and_a_copy_is_not() {
        let d = scratch("hard");
        let (a, link, copy) = (d.join("a.raw"), d.join("link.raw"), d.join("copy.raw"));
        std::fs::write(&a, b"events").unwrap();
        std::fs::hard_link(&a, &link).unwrap();
        std::fs::copy(&a, &copy).unwrap();
        assert!(same_file(&a, &link), "a hard link names the same file");
        assert!(!same_file(&a, &copy), "a copy is another file");
        assert!(!same_file(&a, &d.join("missing.raw")), "a missing output is not the input");
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn a_symlink_is_the_same_file() {
        let d = scratch("sym");
        let (a, link) = (d.join("a.raw"), d.join("link.raw"));
        std::fs::write(&a, b"events").unwrap();
        std::os::unix::fs::symlink(&a, &link).unwrap();
        assert!(same_file(&a, &link));
        std::fs::remove_dir_all(&d).unwrap();
    }
}

/// `s` for the life of the process, so a backend's `BackendContract<'static>` can carry what it reads from its device
/// at run time (a serial number). Each distinct string is kept once, so a restart that reads the same one again
/// keeps nothing new; `None` once [`IDENTITY_BYTES`] are kept, and the declaration then says less, never something
/// else.
pub fn intern(s: &str) -> Option<&'static str> {
    INTERNED.lock().unwrap_or_else(PoisonError::into_inner).str(s)
}

/// The `(component, version)` list for the life of the process, as [`intern`] keeps a string: the same list again
/// costs nothing; `None` once the bound would be passed.
pub fn intern_versions(v: &[(String, String)]) -> Option<&'static [(&'static str, &'static str)]> {
    let mut t = INTERNED.lock().unwrap_or_else(PoisonError::into_inner);
    let same = |l: &&&'static [(&'static str, &'static str)]| l.len() == v.len() && l.iter().zip(v).all(|(a, b)| a.0 == b.0 && a.1 == b.1);
    if let Some(&l) = t.lists.iter().find(same) {
        return Some(l);
    }
    let cost = v.len() * core::mem::size_of::<(&str, &str)>() + core::mem::size_of::<&[u8]>();
    let strings: usize = v.iter().map(|(a, b)| a.len() + b.len() + 2 * core::mem::size_of::<&str>()).sum();
    if t.used + cost + strings > IDENTITY_BYTES {
        return None;
    }
    let mut out = Vec::with_capacity(v.len());
    for (a, b) in v {
        out.push((t.str(a)?, t.str(b)?));
    }
    t.used += cost;
    let l: &'static [(&'static str, &'static str)] = Box::leak(out.into_boxed_slice());
    t.lists.push(l);
    Some(l)
}

/// What a bounded [`Backend::poll`] returns.
#[derive(Debug, PartialEq, Eq)]
pub enum Poll<'a> {
    /// The next packet in publication order, borrowing the backend until the next call.
    Packet(Packet<'a>),
    /// Nothing was ready by the deadline.
    Pending,
    /// The End record has been published; nothing follows until a restart.
    Ended,
}

/// A source of contract packets: a live device, a recording, a generator. Its declaration borrows `'d`, never the
/// backend, so a consumer holds it while it polls.
pub trait Backend<'d> {
    /// The declaration of the current boot; every packet carries its digest.
    fn contract(&self) -> BackendContract<'d>;

    /// The next packet, or [`Poll::Pending`] once `deadline` has passed with none ready (it returns by then, plus the
    /// cost of building one packet), or [`Poll::Ended`] after the End record, on every later poll too. An error is a
    /// source failure: nothing more is published in this boot, even when the transport works again.
    fn poll(&mut self, deadline: Instant) -> io::Result<Poll<'_>>;

    /// A handle that requests configuration changes from any thread, also while another thread polls.
    fn control(&self) -> Arc<dyn Control>;

    /// An orderly stop of the current run: the source publishes everything it has read, concludes every transaction
    /// it accepted, then End; requests from then on are refused [`ConfigError::Ended`]. It changes no option a
    /// restart starts from.
    fn stop(&mut self);

    /// Whether a finite stimulus is naturally exhausted. After `Poll::Ended`, supervision treats this as terminal
    /// even when its End reports uncertainty. Failures, silence and explicit stops do not imply exhaustion.
    fn finished(&self) -> bool { false }

    /// Why the last End came before the stimulus ran out, when the source knows it failed (a device gone, a device
    /// silent past its limit). The session ends such a boot `SourceFailed`, never as a quiet `SourceEnded`. `None`
    /// for a natural end, a requested stop, or an End the source cannot tell apart.
    fn ended_early(&self) -> Option<String> { None }

    /// Starts the source again after a failure or an End: a new boot, its sequence from 1.
    fn restart(&mut self) -> io::Result<()>;
}

/// Configuration requests to a running source.
pub trait Control: Send + Sync {
    /// Requests a change of a declared facility to `value` (its canonical encoding). An accepted request concludes in
    /// one Config record before End; data acquired during the attempt carry `Transition`.
    fn configure(&self, facility: &str, value: &[u8]) -> Result<(), ConfigError>;
}

/// Why a configuration request was not accepted. Nothing was written, and no Config record follows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ConfigError {
    /// The source declares no facility of that name (capability by presence, I9).
    Absent,
    /// The facility refuses this value before anything is written.
    Invalid,
    /// A transaction is under way; one at a time.
    Busy,
    /// The source is stopping or has ended: the change could not conclude before End.
    Ended,
    /// The backend's retained accepted-request history is full. Nothing was accepted or forgotten;
    /// create a new backend to begin a new history.
    HistoryFull,
}

/// The control of a source with no configuration facility.
pub struct NoControl;

impl Control for NoControl {
    fn configure(&self, _facility: &str, _value: &[u8]) -> Result<(), ConfigError> {
        Err(ConfigError::Absent)
    }
}

/// The counting hook a backend reports each read of its stimulus through (windows, bytes). The backend can only add
/// reads; the count is the [`Meter`]'s, which never falls. The hook is not the acquisition itself: a backend that
/// reads around it is caught only by what it then publishes.
#[derive(Clone, Debug, Default)]
pub struct Tap(Arc<Mutex<TapState>>);

#[derive(Debug, Default)]
struct TapState {
    read: u64,
    fail_at: Option<u64>,
}

impl Tap {
    /// Reports `units` more read. The one read that would pass the count set by [`Meter::fail_at`] fails and counts
    /// nothing; the reads after it work again, as a link does after a glitch. A report that would take the count past
    /// `u64::MAX` is refused and counts nothing.
    pub fn read(&self, units: u64) -> io::Result<()> {
        let mut s = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        let Some(read) = s.read.checked_add(units) else {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "read count overflows u64"));
        };
        if s.fail_at.is_some_and(|f| read > f) {
            s.fail_at = None;
            return Err(io::Error::new(io::ErrorKind::BrokenPipe, "injected read failure"));
        }
        s.read = read;
        Ok(())
    }
}

/// The owner of a [`Tap`]'s count: every unit reported through the hooks it issued, over every boot.
#[derive(Debug, Default)]
pub struct Meter(Tap);

impl Meter {
    /// A hook that reports into this count.
    pub fn tap(&self) -> Tap {
        self.0.clone()
    }

    /// Units reported so far.
    pub fn units(&self) -> u64 {
        self.0 .0.lock().unwrap_or_else(PoisonError::into_inner).read
    }

    /// Fails the read that would pass `units`.
    pub fn fail_at(&self, units: u64) {
        self.0 .0.lock().unwrap_or_else(PoisonError::into_inner).fail_at = Some(units);
    }
}

/// Encodes `p` into `frame` and returns the packet read back from it, borrowing the frame. A backend publishes through
/// a frame a packet whose extensions borrow its own buffers, which an in-process packet cannot lend.
pub fn framed<'f>(frame: &'f mut Vec<u8>, p: &Packet) -> io::Result<Packet<'f>> {
    let bad = |e: WireError| io::Error::new(io::ErrorKind::InvalidData, format!("packet {}: {e:?}", p.seq));
    let n = match p.encode(&mut []) {
        Err(WireError::TooShort { needed }) => needed,
        Err(e) => return Err(bad(e)),
        Ok(n) => n,
    };
    frame.clear();
    frame.resize(n, 0);
    p.encode(frame).map_err(bad)?;
    Packet::decode(frame).map_err(bad)
}

/// What a consumer that decodes a source's raw bytes does before a packet's bytes ([`Follow::before`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Discontinuity {
    /// The producer's decoder ran on across this boundary: decode on.
    None,
    /// The producer's decoder lost its time base before this packet ([`cause::DISCONTINUITY`]): clear yours
    /// (`Evt21Decoder::gap`), so no word is placed at a time from before.
    Gap,
    /// The producer doubted the boundary ([`cause::POSSIBLE_DISCONTINUITY`]): doubt it too
    /// (`Evt21Decoder::possible_gap`), so you place exactly the words it placed.
    Possible,
    /// A new boot of the source: its counters, sequence and time base start again; start a fresh decoder.
    Boot,
}

/// Counters a [`Follow`] tracks at once; a source declaring more of the two causes is followed as broken at every
/// reading of the others.
const FOLLOWED: usize = 8;

/// Keeps a consumer's decoder in step with the producer's at the boundaries it announces, for any source: the
/// counters whose cause is [`cause::DISCONTINUITY`] or [`cause::POSSIBLE_DISCONTINUITY`] count those boundaries,
/// cumulative over the boot, so a reading that differs from the last one seen (from 0 at the boot's start) is a
/// boundary before the packet's bytes. A reading that could not be taken is a gap. A packet the consumer did not
/// receive (a loss its lane reports) is the consumer's own gap. No allocation; `no_std`-shaped state.
#[derive(Clone, Copy, Debug, Default)]
pub struct Follow {
    boot: Option<(StreamId, BootId)>,
    /// `(counter id, last reading)`, 0 marking a free entry.
    seen: [(u16, u64); FOLLOWED],
}

impl Follow {
    /// What to do before decoding `p`'s bytes.
    pub fn before(&mut self, p: &Packet) -> Discontinuity {
        let mut d = Discontinuity::None;
        if self.boot.is_some_and(|b| b != (p.stream, p.boot)) {
            *self = Follow::default();
            d = Discontinuity::Boot;
        }
        self.boot = Some((p.stream, p.boot));
        for e in p.evidence.iter().filter(|e| e.cause == cause::DISCONTINUITY || e.cause == cause::POSSIBLE_DISCONTINUITY) {
            let gap = e.cause == cause::DISCONTINUITY;
            let rose = match (e.value, self.seen.iter().position(|s| s.0 == e.counter)) {
                (None, _) => true,
                (Some(v), Some(i)) => std::mem::replace(&mut self.seen[i].1, v) != v,
                (Some(v), None) => match self.seen.iter().position(|s| s.0 == 0) {
                    Some(i) => {
                        self.seen[i] = (e.counter, v);
                        v != 0
                    }
                    None => true,
                },
            };
            d = match (d, rose) {
                (_, false) | (Discontinuity::Boot, _) | (Discontinuity::Gap, _) => d,
                (_, true) if gap => Discontinuity::Gap,
                (_, true) => Discontinuity::Possible,
            };
        }
        d
    }
}


impl std::fmt::Display for ConfigError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Absent => "configuration facility is absent",
            Self::Invalid => "configuration value was refused",
            Self::Busy => "a configuration transaction is already in progress",
            Self::Ended => "the source is stopping or has ended",
            Self::HistoryFull => "accepted configuration history is full; create a new backend",
        })
    }
}
impl std::error::Error for ConfigError {}
