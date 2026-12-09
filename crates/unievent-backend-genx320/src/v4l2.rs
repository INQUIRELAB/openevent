//! The GenX320 on Linux: V4L2 capture into DMA-BUF buffers from a cached dma-heap, and the sensor's registers over
//! I2C ([`V4l2Device`]). Moved here from `unievent-capture` in B5.
//!
//! Ported from genx_rs `dmabuf.rs` (the path OpenEB takes with `V4L2_HEAP=vidbuf_cached`): the driver's own mmap
//! buffers are uncached on the Pi 5, so the CPU reads through the cache here instead, with an explicit
//! `DMA_BUF_IOCTL_SYNC` around each buffer. The ioctl structures are written out by hand (no bindgen); their sizes
//! and field offsets follow the target's Linux C ABI. Buffer/format sizes are 88/208 bytes on LP64 and 68/204
//! on ILP32; ioctl requests derive their sizes from those same structures through libc's target-specific builders.
//!
//! Lease rule: [`DmabufStream::next_frame`] returns a [`Frame`] that borrows the stream; the buffer behind it goes
//! back to the driver only on the next call, so borrowed bytes can never be overwritten by DMA while in use.

use crate::device::{written_end, Bus, DeviceIdentity, Ops};
use std::ffi::CString;
use std::io;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::time::Instant;
use unievent_backend::harness::{Controls, Delivered, Stimulus};
use unievent_capture::{Frame, FrameMeta, FrameSource, SourceGuarantees};

const BUF_TYPE: u32 = 1; // V4L2_BUF_TYPE_VIDEO_CAPTURE
const MEM_DMABUF: u32 = 4; // V4L2_MEMORY_DMABUF
const FLAG_ERROR: u32 = 0x40; // V4L2_BUF_FLAG_ERROR

#[path = "v4l2_abi.rs"]
mod abi;
use abi::*;

const SYNC_READ: u64 = 1; // DMA_BUF_SYNC_READ | DMA_BUF_SYNC_START (0)
const SYNC_RW: u64 = 3; // DMA_BUF_SYNC_READ | DMA_BUF_SYNC_WRITE
const SYNC_END: u64 = 4;
/// Tries of a `DMA_BUF_IOCTL_SYNC` that the kernel answers `EAGAIN` (each after 10 us) before it counts as failed.
const SYNC_TRIES: u32 = 1000;

/// Host clearing (I2): each buffer, once its frame is decoded and every view of it
/// released, is cleared on the CPU up to its last non-zero byte and only then queued again, so a later frame that
/// does not reach as far leaves zeros, never an earlier frame's words. The buffer is mapped for writing, its CPU
/// access begins read-write after DQBUF (`SYNC_START | SYNC_RW`) and ends read-write after the clear (`SYNC_END |
/// SYNC_RW`); a buffer whose sync fails is quarantined, never queued uncleared. Platform note (Pi 5): rp1-cfe maps
/// its buffers `DMA_FROM_DEVICE`, so a read-write sync is a direction the driver did not ask for; it does the cache
/// maintenance on the ARM64 path without bounce buffers, which the clearing proof checks on the device.
/// Every default opener clears, as does [`Clearing::default`]. Timing tools can explicitly opt out with
/// [`DmabufStream::open_without_clearing`] or [`genx320_stream_without_clearing`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Clearing {
    pub on: bool,
    /// Proof controls only: skip the sync that ends CPU access after the clear, or the one that begins it.
    pub omit_end: bool,
    pub omit_start: bool,
    /// Proof control: wait this long between DQBUF and the sync that begins CPU access.
    pub start_delay: std::time::Duration,
    /// Proof control: read one byte of every cache line of the buffer right after it is queued, as a speculative
    /// fetch may, so a missing begin-access sync leaves those lines (the clear's zeros) cached over the DMA's bytes.
    pub touch: bool,
}

impl Clearing {
    pub const OFF: Clearing = Clearing { on: false, omit_end: false, omit_start: false, start_delay: std::time::Duration::ZERO, touch: false };
    pub const ON: Clearing = Clearing { on: true, ..Clearing::OFF };
}

impl Default for Clearing {
    fn default() -> Self {
        Self::ON
    }
}

/// What clearing cost and did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ClearStats {
    pub buffers: u64,
    pub bytes: u64,
    pub nanos: u64,
    /// Buffers taken out of rotation after a failed sync.
    pub quarantined: u64,
}

fn zeroed_buffer() -> V4l2Buffer {
    // SAFETY: plain-old-data struct; all-zero is a valid value.
    unsafe { core::mem::zeroed() }
}

/// How many interruptions one system call is retried through before the interruption is its error.
pub const INTERRUPTED_TRIES: u32 = 10_000;

/// How long the stream's teardown (`VIDIOC_STREAMOFF`, `VIDIOC_REQBUFS` 0 at drop) retries interrupted calls.
pub const TEARDOWN: std::time::Duration = std::time::Duration::from_millis(500);

/// One system call, retried while interrupted, [`INTERRUPTED_TRIES`] times at most: its return value when it succeeds
/// (not negative), else the error it set. `errno` is read only after a failure, so a success never sees a stale one.
pub fn retry(call: impl FnMut() -> libc::c_int) -> io::Result<libc::c_int> {
    retry_until(None, call)
}

/// [`retry`], and never retried past `deadline`: an interruption at or after it is [`past_deadline`]'s
/// error. A call that does not return at all is bounded by nothing here.
pub fn retry_until(deadline: Option<Instant>, call: impl FnMut() -> libc::c_int) -> io::Result<libc::c_int> {
    retry_until_with_clock(deadline, call, Instant::now)
}

/// The retry state machine with an injected monotonic observation.
pub fn retry_until_with_clock(deadline: Option<Instant>, mut call: impl FnMut() -> libc::c_int, mut now: impl FnMut() -> Instant) -> io::Result<libc::c_int> {
    let mut tries = 0;
    loop {
        let r = call();
        if r >= 0 {
            return Ok(r);
        }
        let e = io::Error::last_os_error();
        tries += 1;
        if e.kind() != io::ErrorKind::Interrupted || tries >= INTERRUPTED_TRIES {
            return Err(e);
        }
        if deadline.is_some_and(|d| now() >= d) {
            return Err(past_deadline());
        }
    }
}

/// The error of a call retried until its deadline passed.
pub fn past_deadline() -> io::Error {
    io::Error::new(io::ErrorKind::TimedOut, "interrupted until past the deadline")
}

/// Whether `e` is [`past_deadline`]'s (not an errno the kernel set).
pub fn is_past_deadline(e: &io::Error) -> bool {
    e.kind() == io::ErrorKind::TimedOut && e.raw_os_error().is_none()
}

/// The outcome of an `I2C_RDWR` of `sent` messages. It returns how many messages it transferred (Linux
/// `i2c-dev.c`, `i2cdev_ioctl_rdwr`, returns the `i2c_transfer` count), so success is all of them, never 0.
pub fn transferred(r: io::Result<libc::c_int>, sent: usize) -> io::Result<()> {
    match r? {
        n if n >= 0 && n as usize == sent => Ok(()),
        n => Err(io::Error::other(format!("I2C transferred {n} of {sent} messages"))),
    }
}

fn xioctl<T>(fd: i32, req: libc::c_ulong, arg: &mut T) -> io::Result<libc::c_int> {
    xioctl_until(fd, req, arg, None)
}

fn xioctl_until<T>(fd: i32, req: libc::c_ulong, arg: &mut T, deadline: Option<Instant>) -> io::Result<libc::c_int> {
    retry_until(deadline, || {
        // The unit fixture replaces only ioctls on this test thread; open, mmap, poll and munmap stay real.
        #[cfg(test)]
        if let Some(r) = tests::ioctl(fd, req, (arg as *mut T).cast()) {
            return r;
        }
        // SAFETY: `arg` points to a live, correctly sized structure for `req` (sizes asserted above).
        unsafe { libc::ioctl(fd, req as _, arg as *mut T) }
    })
}

/// Milliseconds left until `deadline`, rounded up, for `poll`.
#[cfg(test)]
fn remaining_ms(deadline: Instant) -> i32 {
    remaining_ms_at(deadline, Instant::now())
}

fn remaining_ms_at(deadline: Instant, now: Instant) -> i32 {
    deadline.saturating_duration_since(now).as_micros().div_ceil(1000).min(i32::MAX as u128) as i32
}

/// How long a ready poll whose dequeue found nothing waits before it polls again.
pub const SPURIOUS_WAIT: std::time::Duration = std::time::Duration::from_millis(1);

/// Waits until `deadline` for a filled buffer: `poll` waits up to the given milliseconds and returns the events it
/// saw (0 when none came), `dq` dequeues. `true` once `dq` succeeded, `false` when none came by the deadline, an
/// error when the descriptor reports an error or a hang-up. A poll that reads ready while the dequeue finds nothing
/// (`EAGAIN`) waits [`SPURIOUS_WAIT`] before it polls again, so a descriptor stuck ready never spins a core.
pub fn dequeue(deadline: Instant, poll: impl FnMut(i32) -> io::Result<i16>, dq: impl FnMut() -> io::Result<()>) -> io::Result<bool> {
    dequeue_with_clock(deadline, poll, dq, Instant::now, std::thread::sleep)
}

/// The dequeue state machine with injected monotonic observations and waiting.
pub fn dequeue_with_clock(deadline: Instant, mut poll: impl FnMut(i32) -> io::Result<i16>, mut dq: impl FnMut() -> io::Result<()>, mut now: impl FnMut() -> Instant, mut sleep: impl FnMut(std::time::Duration)) -> io::Result<bool> {
    loop {
        let revents = match poll(remaining_ms_at(deadline, now())) {
            Ok(0) => return Ok(false),
            Ok(r) => r,
            Err(e) if e.kind() == io::ErrorKind::Interrupted && now() >= deadline => return Ok(false),
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        };
        // Streaming stopped with nothing queued, or the device went away: an I/O error, which ends the source.
        if revents & (libc::POLLERR | libc::POLLHUP | libc::POLLNVAL) != 0 {
            return Err(io::Error::from_raw_os_error(libc::EIO));
        }
        match dq() {
            Ok(()) => return Ok(true),
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                let left = deadline.saturating_duration_since(now());
                if left.is_zero() {
                    return Ok(false);
                }
                sleep(left.min(SPURIOUS_WAIT));
            }
            Err(e) => return Err(e),
        }
    }
}

pub struct DmabufStream {
    fd: OwnedFd,
    bufs: Vec<(OwnedFd, *const u8, usize)>,
    /// The buffer dequeued and not yet returned to the driver.
    held: Option<u32>,
    /// Its CPU access began (`DMA_BUF_IOCTL_SYNC` start): only then are its bytes lent.
    synced: bool,
    /// Its CPU access ended (or never began, clearing off): only its QBUF is left, retried at the next release.
    ended: bool,
    /// Streaming: until the cutoff ([`DmabufStream::stream_off`]).
    streaming: bool,
    meta: FrameMeta,
    /// Size of each buffer in bytes (sizeimage rounded up to a page).
    pub buffer_bytes: usize,
    declared: SourceGuarantees,
    clear: Clearing,
    stats: ClearStats,
}

impl DmabufStream {
    /// Opens `dev` (non-blocking), allocates `count` buffers from `heap`, queues them and starts streaming. Each
    /// released buffer is cleared on the host before it is queued again ([`Clearing::ON`]).
    pub fn open(dev: &str, count: u32, heap: &str) -> io::Result<Self> {
        Self::open_clearing(dev, count, heap, Clearing::ON)
    }

    /// Opens a stream without host clearing for raw timing measurements. Reused buffers can retain old frame
    /// bytes after the latest frame's end; callers must account for those stale tails.
    pub fn open_without_clearing(dev: &str, count: u32, heap: &str) -> io::Result<Self> {
        Self::open_clearing(dev, count, heap, Clearing::OFF)
    }

    /// As [`DmabufStream::open`], each buffer cleared on the host before it is queued again when `clear` says so.
    pub fn open_clearing(dev: &str, count: u32, heap: &str, clear: Clearing) -> io::Result<Self> {
        Self::open_checked(dev, count, heap, clear, |_| Ok(()))
    }

    fn open_checked(dev: &str, count: u32, heap: &str, clear: Clearing, check: impl FnOnce(i32) -> io::Result<()>) -> io::Result<Self> {
        let c = CString::new(dev).map_err(|_| io::Error::other("device path contains NUL"))?;
        // SAFETY: valid NUL-terminated path.
        let raw = unsafe { libc::open(c.as_ptr(), libc::O_RDWR | libc::O_NONBLOCK | libc::O_CLOEXEC) };
        if raw < 0 {
            let e = io::Error::last_os_error();
            return Err(io::Error::new(e.kind(), format!("open {dev}: {e}")));
        }
        // SAFETY: `raw` is a fresh fd we own.
        let fd = unsafe { OwnedFd::from_raw_fd(raw) };
        check(raw)?;
        let mut fmt = V4l2Format { type_: BUF_TYPE, _align: [], fmt: [0; 200] };
        xioctl(raw, VIDIOC_G_FMT, &mut fmt)?;
        let sizeimage = u32::from_ne_bytes(fmt.fmt[20..24].try_into().unwrap()) as usize; // pix.sizeimage
        let size = (sizeimage + 4095) & !4095;
        let heap_f = std::fs::File::open(heap).map_err(|e| io::Error::new(e.kind(), format!("open {heap}: {e}")))?;
        let mut req = V4l2RequestBuffers { count, type_: BUF_TYPE, memory: MEM_DMABUF, capabilities: 0, flags: 0, reserved: [0; 3] };
        xioctl(raw, VIDIOC_REQBUFS, &mut req)?;
        // From here on, Drop releases whatever was set up if a later step fails.
        let mut s = Self { fd, bufs: Vec::new(), held: None, synced: false, ended: false, streaming: false, meta: FrameMeta::default(), buffer_bytes: size, declared: SourceGuarantees::default(), clear, stats: ClearStats::default() };
        let prot = if clear.on { libc::PROT_READ | libc::PROT_WRITE } else { libc::PROT_READ };
        for i in 0..req.count {
            let mut a = HeapAlloc { len: size as u64, fd: 0, fd_flags: (libc::O_RDWR | libc::O_CLOEXEC) as u32, heap_flags: 0 };
            xioctl(heap_f.as_raw_fd(), DMA_HEAP_IOCTL_ALLOC, &mut a)?;
            // SAFETY: the heap returned a fresh fd we own.
            let dfd = unsafe { OwnedFd::from_raw_fd(a.fd as i32) };
            // SAFETY: mapping a dma-buf fd of `size` bytes, read-only unless the host clears it.
            let p = unsafe { libc::mmap(std::ptr::null_mut(), size, prot, libc::MAP_SHARED, dfd.as_raw_fd(), 0) };
            if p == libc::MAP_FAILED {
                return Err(io::Error::last_os_error());
            }
            s.bufs.push((dfd, p as *const u8, size));
            s.qbuf(i, None)?;
        }
        let mut t = BUF_TYPE as libc::c_int;
        xioctl(raw, VIDIOC_STREAMON, &mut t)?;
        s.streaming = true;
        Ok(s)
    }

    /// What the receiver says it is (`VIDIOC_QUERYCAP`): its driver and the driver's version, the receiver's name and
    /// its bus. The driver reads no serial number from the GenX320, so there is none.
    pub fn identity(&self) -> io::Result<DeviceIdentity> {
        // SAFETY: plain-old-data struct; all-zero is a valid value.
        let mut c: V4l2Capability = unsafe { core::mem::zeroed() };
        xioctl(self.fd.as_raw_fd(), VIDIOC_QUERYCAP, &mut c)?;
        let text = |b: &[u8]| String::from_utf8_lossy(&b[..b.iter().position(|&x| x == 0).unwrap_or(b.len())]).into_owned();
        let v = c.version;
        let versions = vec![
            ("driver".into(), text(&c.driver)),
            ("driver version".into(), format!("{}.{}.{}", v >> 16, (v >> 8) & 0xFF, v & 0xFF)),
            ("receiver".into(), text(&c.card)),
            ("bus".into(), text(&c.bus_info)),
        ];
        Ok(DeviceIdentity { serial: None, versions })
    }

    pub fn buffer_count(&self) -> usize {
        self.bufs.len()
    }

    /// Allocated bytes in each receiver buffer, including page alignment.
    pub fn buffer_capacity(&self) -> usize {
        self.buffer_bytes
    }

    /// Declares what a verified device and transport contract guarantees (for example, a receiver proven unable to
    /// discard a frame while buffers are queued, a sensor proven never to send the all-zero word). Unverified, the
    /// stream guarantees nothing.
    pub fn declare_verified(&mut self, contract: SourceGuarantees) {
        self.declared = contract;
    }

    fn qbuf(&self, i: u32, deadline: Option<Instant>) -> io::Result<()> {
        let mut b = zeroed_buffer();
        b.index = i;
        b.type_ = BUF_TYPE;
        b.memory = MEM_DMABUF;
        b.m.fd = self.bufs[i as usize].0.as_raw_fd();
        b.length = self.bufs[i as usize].2 as u32;
        xioctl_until(self.fd.as_raw_fd(), VIDIOC_QBUF, &mut b, deadline).map(drop)
    }

    /// One `DMA_BUF_IOCTL_SYNC`, retried while interrupted and, up to [`SYNC_TRIES`], while the kernel asks again,
    /// never past `deadline` ([`past_deadline`]).
    fn sync(&self, i: u32, flags: u64, deadline: Option<Instant>) -> io::Result<()> {
        let mut tries = 0;
        loop {
            let mut f = flags;
            match xioctl_until(self.bufs[i as usize].0.as_raw_fd(), DMA_BUF_IOCTL_SYNC, &mut f, deadline) {
                Err(e) if e.kind() == io::ErrorKind::WouldBlock && tries < SYNC_TRIES => {
                    if deadline.is_some_and(|d| Instant::now() >= d) {
                        return Err(past_deadline());
                    }
                    tries += 1;
                    std::thread::sleep(std::time::Duration::from_micros(10));
                }
                r => return r.map(drop),
            }
        }
    }

    /// The cutoff: `VIDIOC_STREAMOFF`, retried until `deadline` at most. The buffers stay mapped until the stream is
    /// dropped.
    pub fn stream_off(&mut self, deadline: Instant) -> io::Result<()> {
        if !self.streaming {
            return Ok(());
        }
        let mut t = BUF_TYPE as libc::c_int;
        xioctl_until(self.fd.as_raw_fd(), VIDIOC_STREAMOFF, &mut t, Some(deadline))?;
        self.streaming = false;
        Ok(())
    }

    /// What clearing did so far.
    pub fn clear_stats(&self) -> ClearStats {
        self.stats
    }

    /// Returns the held buffer (if any) to the driver now instead of at the next `next_frame` call. A buffer whose
    /// CPU access does not end, or (clearing) cannot begin, is quarantined: never queued again, and the error returned.
    pub fn release(&mut self) -> io::Result<()> {
        self.release_by(None).map(drop)
    }

    /// [`DmabufStream::release`], its calls retried until `deadline` at most: `false` when one was still
    /// interrupted then, the buffer held, and the release resumed where it stopped at the next call.
    fn release_by(&mut self, deadline: Option<Instant>) -> io::Result<bool> {
        let Some(i) = self.held else { return Ok(true) };
        let quarantine = |s: &mut Self, e: io::Error| {
            (s.held, s.synced, s.ended) = (None, false, false);
            s.stats.quarantined += 1;
            Err(io::Error::new(e.kind(), format!("buffer {i} quarantined: {e}")))
        };
        if !self.ended {
            if self.clear.on {
                if !self.synced && !self.clear.omit_start {
                    // its CPU access did not begin by the hold's deadline: it begins now, so the buffer is cleared
                    match self.sync(i, SYNC_RW, deadline) {
                        Err(e) if is_past_deadline(&e) => return Ok(false),
                        Err(e) => return quarantine(self, e),
                        Ok(()) => self.synced = true,
                    }
                }
                let t = Instant::now();
                let (_, p, len) = &self.bufs[i as usize];
                // SAFETY: mapped read-write (clearing), dequeued and not queued, and no view of it is borrowed any
                // more: `current` lends it only until this call (the lease rule).
                let b = unsafe { std::slice::from_raw_parts_mut(*p as *mut u8, *len) };
                let n = written_end(b);
                b[..n].fill(0);
                self.stats.buffers += 1;
                self.stats.bytes += n as u64;
                self.stats.nanos += t.elapsed().as_nanos() as u64;
                if !self.clear.omit_end {
                    match self.sync(i, SYNC_END | SYNC_RW, deadline) {
                        Err(e) if is_past_deadline(&e) => return Ok(false),
                        Err(e) => return quarantine(self, e),
                        Ok(()) => {}
                    }
                }
            } else if self.synced {
                // a buffer whose CPU access never began has none to end; one whose end failed is never queued
                match self.sync(i, SYNC_END | SYNC_READ, deadline) {
                    Err(e) if is_past_deadline(&e) => return Ok(false),
                    Err(e) => return quarantine(self, e),
                    Ok(()) => {}
                }
            }
            (self.synced, self.ended) = (false, true);
        }
        match self.qbuf(i, deadline) {
            Err(e) if is_past_deadline(&e) => return Ok(false),
            r => {
                (self.held, self.ended) = (None, false);
                r?;
            }
        }
        if self.clear.on && self.clear.touch {
            let (_, p, len) = &self.bufs[i as usize];
            // SAFETY: mapped and `len` bytes long; the device owns its bytes now, which only this proof control
            // reads, its values unused.
            let sum = (0..*len).step_by(64).fold(0u8, |a, k| a ^ unsafe { std::ptr::read_volatile(p.add(k)) });
            std::hint::black_box(sum);
        }
        Ok(true)
    }
}

impl FrameSource for DmabufStream {
    /// Only what [`DmabufStream::declare_verified`] declared: a bare stream knows neither its sensor nor its receiver
    /// ([`VERIFIED`] is the GenX320 device's declaration).
    fn guarantees(&self) -> SourceGuarantees {
        self.declared
    }

    fn next_frame(&mut self) -> io::Result<Option<Frame<'_>>> {
        if !self.take(Instant::now() + std::time::Duration::from_secs(5))? {
            return Err(io::Error::new(io::ErrorKind::TimedOut, "no frame within 5 s"));
        }
        Ok(self.current())
    }
}

impl DmabufStream {
    /// Returns the held buffer, then holds the next filled one; `false` when none came by `deadline`, which holds
    /// across interrupted polls and dequeue retries.
    pub fn take(&mut self, deadline: Instant) -> io::Result<bool> {
        if !self.release_by(Some(deadline))? {
            return Ok(false);
        }
        let fd = self.fd.as_raw_fd();
        let mut b = zeroed_buffer();
        b.type_ = BUF_TYPE;
        b.memory = MEM_DMABUF;
        let poll = |ms| {
            let mut pfd = libc::pollfd { fd, events: libc::POLLIN, revents: 0 };
            // SAFETY: one valid pollfd.
            match unsafe { libc::poll(&mut pfd, 1, ms) } {
                r if r < 0 => Err(io::Error::last_os_error()),
                0 => Ok(0),
                _ => Ok(pfd.revents),
            }
        };
        match dequeue(deadline, poll, || xioctl_until(fd, VIDIOC_DQBUF, &mut b, Some(deadline)).map(drop)) {
            Ok(true) => {}
            Ok(false) => return Ok(false),
            Err(e) if is_past_deadline(&e) => return Ok(false),
            Err(e) => return Err(e),
        }
        match self.hold(&b, Some(deadline)) {
            // its CPU access did not begin by the deadline: never lent (its sequence number shows the loss), and the
            // next release begins it before the clear, or (clearing off) has none to end
            Err(e) if is_past_deadline(&e) => Ok(false),
            r => r.map(|()| true),
        }
    }

    /// Holds the dequeued buffer `b` and begins CPU access to it. The buffer is held first, so a failed sync still
    /// returns it to the driver next call, but its bytes are lent only once the sync succeeded.
    fn hold(&mut self, b: &V4l2Buffer, deadline: Option<Instant>) -> io::Result<()> {
        (self.held, self.synced, self.ended) = (Some(b.index), false, false);
        self.meta = FrameMeta { sequence: b.sequence, timestamp_us: b.tv_sec as i64 * 1_000_000 + b.tv_usec as i64, error: b.flags & FLAG_ERROR != 0, bytesused: b.bytesused };
        if self.clear.on {
            if !self.clear.start_delay.is_zero() {
                std::thread::sleep(self.clear.start_delay);
            }
            if !self.clear.omit_start {
                self.sync(b.index, SYNC_RW, deadline)?;
            }
        } else {
            self.sync(b.index, SYNC_READ, deadline)?;
        }
        self.synced = true;
        Ok(())
    }

    /// The buffer held since the last [`DmabufStream::take`], once its CPU access began.
    pub fn current(&self) -> Option<Frame<'_>> {
        if !self.synced {
            return None;
        }
        let (_, p, len) = self.bufs.get(self.held? as usize)?;
        let used = (self.meta.bytesused as usize).min(*len);
        // SAFETY: the mapping is `len` bytes, read-only, and stays mapped and unqueued while borrowed.
        Some(Frame { data: unsafe { std::slice::from_raw_parts(*p, used) }, meta: self.meta })
    }

    /// The whole buffer [`DmabufStream::current`] lends a view of, past its `bytesused` too: what the buffer may hold
    /// written when the driver declares fewer bytes used than the sensor wrote, for the source's accounting only.
    pub fn allocation(&self) -> Option<&[u8]> {
        if !self.synced {
            return None;
        }
        let (_, p, len) = self.bufs.get(self.held? as usize)?;
        // SAFETY: as in `current`; the whole mapping, `len` bytes, synced for reading with the view.
        Some(unsafe { std::slice::from_raw_parts(*p, *len) })
    }
}

impl Drop for DmabufStream {
    fn drop(&mut self) {
        let fd = self.fd.as_raw_fd();
        let deadline = Some(Instant::now() + TEARDOWN);
        let mut t = BUF_TYPE as libc::c_int;
        if self.streaming {
            let _ = xioctl_until(fd, VIDIOC_STREAMOFF, &mut t, deadline);
        }
        for (_, p, len) in &self.bufs {
            // SAFETY: each pointer came from mmap with this length.
            unsafe { libc::munmap(*p as *mut libc::c_void, *len) };
        }
        // Free the queue (and its DMA-BUF attachments) now, not when the last fd to the device closes.
        let mut req = V4l2RequestBuffers { count: 0, type_: BUF_TYPE, memory: MEM_DMABUF, capabilities: 0, flags: 0, reserved: [0; 3] };
        let _ = xioctl_until(fd, VIDIOC_REQBUFS, &mut req, deadline);
    }
}

/// The sensor's registers on an I2C bus: address 0x3C, 16-bit register address, 32-bit big-endian value (the framing
/// of the driver's genx320_read and genx320_write, as `pi/genx/noise_chain/genx_hw.py` `Regs` uses it).
pub struct I2c(std::fs::File);

#[repr(C)]
struct I2cMsg {
    addr: u16,
    flags: u16,
    len: u16,
    buf: *mut u8,
}

#[repr(C)]
struct I2cRdwr {
    msgs: *mut I2cMsg,
    nmsgs: u32,
}

const I2C_RDWR: libc::c_ulong = 0x0707;
/// The GenX320's bus on the Raspberry Pi 5 camera connector (genx_hw.py `I2C_BUS`).
pub const I2C_BUS: &str = "/dev/i2c-10";
pub const I2C_ADDR: u16 = 0x3C;

impl I2c {
    pub fn open(path: &str) -> io::Result<Self> {
        let f = std::fs::OpenOptions::new().read(true).write(true).open(path).map_err(|e| io::Error::new(e.kind(), format!("{path}: {e}")))?;
        Ok(Self(f))
    }

    fn xfer(&self, msgs: &mut [I2cMsg]) -> io::Result<()> {
        let mut d = I2cRdwr { msgs: msgs.as_mut_ptr(), nmsgs: msgs.len() as u32 };
        transferred(xioctl(self.0.as_raw_fd(), I2C_RDWR, &mut d), msgs.len())
    }

    pub fn read(&self, reg: u16) -> io::Result<u32> {
        let mut a = reg.to_be_bytes();
        let mut b = [0u8; 4];
        self.xfer(&mut [I2cMsg { addr: I2C_ADDR, flags: 0, len: 2, buf: a.as_mut_ptr() }, I2cMsg { addr: I2C_ADDR, flags: 1, len: 4, buf: b.as_mut_ptr() }])?;
        Ok(u32::from_be_bytes(b))
    }

    pub fn write(&self, reg: u16, val: u32) -> io::Result<()> {
        let mut a = [0u8; 6];
        a[..2].copy_from_slice(&reg.to_be_bytes());
        a[2..].copy_from_slice(&val.to_be_bytes());
        self.xfer(&mut [I2cMsg { addr: I2C_ADDR, flags: 0, len: 6, buf: a.as_mut_ptr() }])
    }
}

/// The sensor's registers as the control thread's [`Bus`].
struct I2cBus(I2c);

impl Bus for I2cBus {
    fn read(&mut self, reg: u16) -> io::Result<u32> {
        self.0.read(reg)
    }
    fn write(&mut self, reg: u16, value: u32) -> io::Result<()> {
        self.0.write(reg, value)
    }
    fn now_us(&mut self) -> i64 {
        let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
        // SAFETY: plain struct filled by the kernel; CLOCK_MONOTONIC is the clock of the V4L2 buffer timestamps.
        unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
        ts.tv_sec as i64 * 1_000_000 + ts.tv_nsec as i64 / 1000
    }
}

/// What the GenX320 on its V4L2 receiver declares ([`DmabufStream::declare_verified`]): never-written buffer bytes
/// read as zero (the dma-heap allocates zeroed pages, `__GFP_ZERO`) and the sensor never sends the all-zero word (0 of
/// 74.3 M recorded words); an all-zero EVT 2.1 word carries no event, so a zero tail taken as unwritten drops none.
pub const VERIFIED: SourceGuarantees = SourceGuarantees { startup_continuous: false, unwritten_zero: true };

/// The GenX320's V4L2 stream with [`VERIFIED`] declared and host clearing enabled by default.
/// Requires a connected GenX320 in the media graph, or a GenX320 token in driver/card/bus, before allocating buffers.
/// Use [`V4l2Device::open_with_identity_policy`] for I2C chip-ID evidence or explicit bring-up override.
pub fn genx320_stream(dev: &str, count: u32, heap: &str) -> io::Result<DmabufStream> {
    genx320_stream_clearing(dev, count, heap, Clearing::ON)
}

/// [`genx320_stream`] without host stale-tail clearing, for raw timing measurements ([`DmabufStream::open_without_clearing`]).
pub fn genx320_stream_without_clearing(dev: &str, count: u32, heap: &str) -> io::Result<DmabufStream> {
    genx320_stream_clearing(dev, count, heap, Clearing::OFF)
}

/// [`genx320_stream`], each buffer cleared on the host before it is queued again as `clear` says ([`Clearing`]).
pub fn genx320_stream_clearing(dev: &str, count: u32, heap: &str, clear: Clearing) -> io::Result<DmabufStream> {
    DmabufStream::open_checked(dev, count, heap, clear, |fd| verify_sensor(fd, None, IdentityPolicy::RequireGenx320)).map(declared)
}

fn declared(mut s: DmabufStream) -> DmabufStream {
    s.declare_verified(VERIFIED);
    s
}

/// Sensor identity admission, retained across reopens. The unchecked policy is an explicit bring-up escape hatch.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum IdentityPolicy {
    /// Require a connected GenX320 sensor in the media graph, falling back to a driver/card/bus token or chip ID.
    /// A connected foreign or ambiguous sensor overrides both fallbacks.
    #[default]
    RequireGenx320,
    /// Permit unknown or mismatched identity for hardware bring-up; the caller takes responsibility for the sensor.
    BringUpUnchecked,
}

// Bound kernel-provided graph sizes and sysfs traversal before allocating or walking them.
const MEDIA_ENTITIES: usize = 256;
const MEDIA_LINKS: usize = 1024;
const MEDIA_PADS: usize = 256;
const MEDIA_CONTROLLERS: usize = 64;

fn media_paths(fd: i32) -> io::Result<Vec<std::path::PathBuf>> {
    #[cfg(test)]
    if let Some(paths) = tests::media_paths() { return Ok(paths); }
    use std::os::unix::fs::MetadataExt;
    let stat = std::fs::metadata(format!("/proc/self/fd/{fd}"))?;
    if stat.mode() & libc::S_IFMT != libc::S_IFCHR {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "video FD is not a character device"));
    }
    let dev = stat.rdev();
    let sys = std::path::PathBuf::from(format!("/sys/dev/char/{}:{}", libc::major(dev), libc::minor(dev)));
    // The device link points at the receiver, whose immediate children include its media controllers.
    // Also inspect the video node's ancestors for drivers that put the controller beside video4linux.
    let mut roots = vec![std::fs::canonicalize(sys.join("device"))?, std::fs::canonicalize(&sys)?];
    let mut controllers = std::collections::BTreeSet::new();
    for root in &mut roots {
        for _ in 0..4 {
            if root == std::path::Path::new("/sys/devices") || !root.starts_with("/sys/devices") { break; }
            for (n, entry) in std::fs::read_dir(&root)?.enumerate() {
                if n >= 4096 { return Err(io::Error::new(io::ErrorKind::InvalidData, "media sysfs directory exceeds 4096 entries")); }
                let entry = entry?;
                let name = entry.file_name();
                let Some(name) = name.to_str() else { continue; };
                if !name.strip_prefix("media").is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit())) { continue; }
                let dev = std::fs::read_to_string(entry.path().join("dev"))?;
                let path = std::path::PathBuf::from("/dev").join(name);
                let stat = std::fs::metadata(&path)?;
                if stat.mode() & libc::S_IFMT != libc::S_IFCHR ||
                    dev.trim() != format!("{}:{}", libc::major(stat.rdev()), libc::minor(stat.rdev())) {
                    return Err(io::Error::new(io::ErrorKind::InvalidData, format!("media node {} does not match sysfs {}", path.display(), dev.trim())));
                }
                controllers.insert(path);
                if controllers.len() > MEDIA_CONTROLLERS { return Err(io::Error::new(io::ErrorKind::InvalidData, "too many associated media controllers")); }
            }
            if !root.pop() { break; }
        }
    }
    Ok(controllers.into_iter().collect())
}

#[derive(Debug, Default)]
struct MediaIdentity {
    sensors: Vec<(std::path::PathBuf, u32, String)>,
    attempts: Vec<String>,
    contradictory: bool,
}

fn media_sensors(fd: i32, video: (u32, u32)) -> io::Result<Vec<(u32, String)>> {
    let mut entities = std::collections::BTreeMap::new();
    let mut last = 0;
    loop {
        // SAFETY: the kernel fills a plain UAPI structure; all-zero is valid.
        let mut e: MediaEntity = unsafe { core::mem::zeroed() };
        e.id = last | MEDIA_ENT_ID_FLAG_NEXT;
        match xioctl(fd, MEDIA_IOC_ENUM_ENTITIES, &mut e) {
            Err(e) if e.raw_os_error() == Some(libc::EINVAL) => break,
            Err(e) => return Err(e),
            Ok(_) => {}
        }
        if entities.len() >= MEDIA_ENTITIES || e.id <= last || e.id & MEDIA_ENT_ID_FLAG_NEXT != 0 ||
            usize::from(e.pads) > MEDIA_PADS || usize::from(e.links) > MEDIA_LINKS {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "media entity enumeration is invalid or exceeds bounds"));
        }
        last = e.id;
        entities.insert(e.id, e);
    }
    let nodes: Vec<_> = entities.values().filter(|e| e.dev[..2] == [video.0, video.1]).map(|e| e.id).collect();
    if nodes.is_empty() { return Err(io::Error::new(io::ErrorKind::NotFound, format!("no entity for opened video {}:{}", video.0, video.1))); }
    if nodes.len() != 1 { return Err(io::Error::new(io::ErrorKind::InvalidData, "ambiguous entities for opened video FD")); }
    // The legacy ioctl returns only outbound links (linux/media.h and mc-device.c). Collect them from every
    // bounded entity before walking backwards; a video sink itself normally has zero outbound links.
    let mut upstream: std::collections::BTreeMap<u32, Vec<u32>> = std::collections::BTreeMap::new();
    for e in entities.values() {
        let mut pads = vec![MediaPad::default(); usize::from(e.pads)];
        let mut links = vec![MediaLink::default(); usize::from(e.links)];
        let mut query = MediaLinks { entity: e.id, pads: pads.as_mut_ptr(), links: links.as_mut_ptr(), reserved: [0; 4] };
        xioctl(fd, MEDIA_IOC_ENUM_LINKS, &mut query)?;
        for link in links {
            if link.source.entity != e.id || link.flags & 0xf000_0000 != 0 ||
                !entities.contains_key(&link.sink.entity) ||
                usize::from(link.source.index) >= usize::from(e.pads) ||
                usize::from(link.sink.index) >= usize::from(entities[&link.sink.entity].pads) ||
                link.source.flags & 2 == 0 || link.sink.flags & 1 == 0 {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "outbound media link has invalid endpoints"));
            }
            if link.flags & MEDIA_LNK_FL_ENABLED != 0 {
                upstream.entry(link.sink.entity).or_default().push(link.source.entity);
            }
        }
    }
    let mut pending = nodes;
    let mut seen = std::collections::BTreeSet::new();
    let mut sensors = Vec::new();
    while let Some(id) = pending.pop() {
        if !seen.insert(id) { continue; }
        let e = &entities[&id];
        let incoming = upstream.get(&id).map(Vec::as_slice).unwrap_or_default();
        if e.type_ == MEDIA_ENT_F_CAM_SENSOR {
            let name = String::from_utf8_lossy(&e.name[..e.name.iter().position(|&b| b == 0).unwrap_or(e.name.len())]).into_owned();
            // A sensor is the terminal upstream entity. Do not let a sensor-shaped intermediate hide another one.
            if !incoming.is_empty() { return Err(io::Error::new(io::ErrorKind::InvalidData, format!("sensor {name:?} is not terminal"))); }
            sensors.push((id, name));
        }
        pending.extend_from_slice(incoming);
    }
    Ok(sensors)
}

fn media_identity(fd: i32) -> MediaIdentity {
    use std::os::unix::fs::MetadataExt;
    let mut result = MediaIdentity::default();
    let discover = || -> io::Result<_> {
        let stat = std::fs::metadata(format!("/proc/self/fd/{fd}"))?;
        Ok(((libc::major(stat.rdev()), libc::minor(stat.rdev())), media_paths(fd)?))
    };
    let (video, paths) = match discover() {
        Ok(found) => found,
        Err(e) => { result.attempts.push(format!("FD/sysfs discovery: {e}")); return result; }
    };
    if paths.is_empty() { result.attempts.push(format!("no associated media controller for video {}:{}", video.0, video.1)); }
    for path in paths {
        let inspect = || -> io::Result<_> {
            let media = std::fs::File::open(&path)?;
            media_sensors(media.as_raw_fd(), video)
        };
        match inspect() {
            Ok(sensors) => {
                result.attempts.push(format!("{}: opened video {}:{}, connected terminal sensors {sensors:?}", path.display(), video.0, video.1));
                result.sensors.extend(sensors.into_iter().map(|(id, name)| (path.clone(), id, name)));
            }
            Err(e) => {
                // A malformed matched graph is contradictory evidence, not an identity fallback.
                result.contradictory |= e.kind() == io::ErrorKind::InvalidData;
                result.attempts.push(format!("{}: {e}", path.display()));
            }
        }
    }
    result.contradictory |= result.sensors.len() > 1 ||
        result.sensors.iter().any(|(_, _, name)| !name.split_ascii_whitespace().next().is_some_and(|n| n.eq_ignore_ascii_case("genx320")));
    result
}

fn verify_sensor(fd: i32, i2c: Option<&I2c>, policy: IdentityPolicy) -> io::Result<()> {
    if policy == IdentityPolicy::BringUpUnchecked { return Ok(()); }
    // SAFETY: the kernel fills this plain capability structure.
    let mut c: V4l2Capability = unsafe { core::mem::zeroed() };
    let queried = xioctl(fd, VIDIOC_QUERYCAP, &mut c);
    let graph = media_identity(fd);
    if !graph.contradictory && graph.sensors.len() == 1 { return Ok(()); }
    let token = |bytes: &[u8]| {
        let bytes = &bytes[..bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len())];
        bytes.split(|b| !b.is_ascii_alphanumeric()).any(|t| t.eq_ignore_ascii_case(b"genx320"))
    };
    if !graph.contradictory && queried.is_ok() && [c.driver.as_slice(), c.card.as_slice(), c.bus_info.as_slice()].into_iter().any(token) { return Ok(()); }
    // Prophesee's Linux genx320 driver: register0x14, MP0xb0602003; its OpenMV driver also supports ES0x30501c01.
    // https://github.com/prophesee-ai/linux-sensor-drivers/blob/kernel-5.15/genx320.c
    // https://github.com/openmv/openmv/blob/master/drivers/genx320/include/psee_genx320.h
    let chip = if graph.contradictory { None } else { i2c.map(|bus| bus.read(0x0014)) };
    if matches!(chip, Some(Ok(0xb060_2003 | 0x3050_1c01))) { return Ok(()); }
    let text = |b: &[u8]| String::from_utf8_lossy(&b[..b.iter().position(|&x| x == 0).unwrap_or(b.len())]).into_owned();
    Err(io::Error::new(io::ErrorKind::InvalidData, format!("GenX320 identity required before streaming: driver={:?}, card={:?}, bus={:?} (query: {queried:?}); media graph: {graph:?}; chip ID: {chip:?} (skipped if connected sensor contradicts GenX320, otherwise supplied I2C address 0x3c register 0x14); use IdentityPolicy::BringUpUnchecked only for explicit bring-up", text(&c.driver), text(&c.card), text(&c.bus_info))))
}

/// The GenX320 as a [`crate::Device`]: its V4L2 stream, reopened at each restart, and its registers.
pub struct V4l2Device {
    dev: String,
    nbuf: u32,
    heap: String,
    stream: Option<DmabufStream>,
    /// `None`: no register access, so every transaction is refused before it writes.
    i2c: Option<I2c>,
    clear: Clearing,
    identity_policy: IdentityPolicy,
}

// SAFETY: the stream's mappings belong to it alone and are reached only through `&self` or `&mut self` of their owner,
// so moving the owner to another thread aliases nothing.
unsafe impl Send for V4l2Device {}

impl V4l2Device {
    /// Starts streaming `dev` into `nbuf` buffers from `heap`, with the sensor's registers on `i2c` when given, each
    /// buffer cleared on the host before it is queued again ([`Clearing::ON`]; `open_clearing` with [`Clearing::OFF`]
    /// opts out).
    pub fn open(dev: &str, nbuf: u32, heap: &str, i2c: Option<I2c>) -> io::Result<Self> {
        Self::open_clearing(dev, nbuf, heap, i2c, Clearing::ON)
    }

    /// As [`V4l2Device::open`], its buffers cleared on the host as `clear` says, at every boot.
    pub fn open_clearing(dev: &str, nbuf: u32, heap: &str, i2c: Option<I2c>, clear: Clearing) -> io::Result<Self> {
        Self::open_clearing_with_identity_policy(dev, nbuf, heap, i2c, clear, IdentityPolicy::RequireGenx320)
    }

    /// As [`Self::open`], with an explicit identity policy retained on restart.
    pub fn open_with_identity_policy(dev: &str, nbuf: u32, heap: &str, i2c: Option<I2c>, policy: IdentityPolicy) -> io::Result<Self> {
        Self::open_clearing_with_identity_policy(dev, nbuf, heap, i2c, Clearing::ON, policy)
    }

    /// As [`Self::open_clearing`], with an explicit identity policy retained on restart.
    pub fn open_clearing_with_identity_policy(dev: &str, nbuf: u32, heap: &str, i2c: Option<I2c>, clear: Clearing, policy: IdentityPolicy) -> io::Result<Self> {
        let stream = Some(declared(DmabufStream::open_checked(dev, nbuf, heap, clear, |fd| verify_sensor(fd, i2c.as_ref(), policy))?));
        Ok(V4l2Device { dev: dev.into(), nbuf, heap: heap.into(), stream, i2c, clear, identity_policy: policy })
    }

    fn regs(&self) -> io::Result<&I2c> {
        self.i2c.as_ref().ok_or_else(|| io::Error::new(io::ErrorKind::Unsupported, "no register access"))
    }

    /// The stream, while it runs.
    pub fn stream(&self) -> Option<&DmabufStream> {
        self.stream.as_ref()
    }
}

impl Stimulus for V4l2Device {
    type Meta = FrameMeta;

    fn advance(&mut self, deadline: Instant) -> io::Result<Delivered> {
        let s = self.stream.as_mut().ok_or_else(|| io::Error::from_raw_os_error(libc::ESHUTDOWN))?;
        Ok(if s.take(deadline)? { Delivered::Unit } else { Delivered::Pending })
    }

    fn held(&self) -> Option<(&[u8], FrameMeta)> {
        self.stream.as_ref()?.current().map(|f| (f.data, f.meta))
    }

    fn allocation(&self) -> Option<&[u8]> {
        self.stream.as_ref()?.allocation()
    }
}

impl Controls for V4l2Device {
    type Ops = dyn Ops;
    fn controls(&mut self) -> &mut Self::Ops {
        self
    }
}

impl Ops for V4l2Device {
    fn restart(&mut self) -> io::Result<()> {
        self.stream = None;
        self.stream = Some(declared(DmabufStream::open_checked(&self.dev, self.nbuf, &self.heap, self.clear, |fd| verify_sensor(fd, self.i2c.as_ref(), self.identity_policy))?));
        Ok(())
    }

    fn halt(&mut self) {
        self.stream = None;
    }

    /// `VIDIOC_STREAMOFF`, retried until `deadline` at most; the stream's buffers stay until the restart or drop.
    fn cutoff(&mut self, deadline: Instant) -> io::Result<()> {
        self.stream.as_mut().map_or(Ok(()), |s| s.stream_off(deadline))
    }

    fn now_us(&mut self) -> i64 {
        let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
        // SAFETY: plain struct filled by the kernel; CLOCK_MONOTONIC is the clock of the V4L2 buffer timestamps.
        unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
        ts.tv_sec as i64 * 1_000_000 + ts.tv_nsec as i64 / 1000
    }

    fn read(&mut self, reg: u16) -> io::Result<u32> {
        self.regs()?.read(reg)
    }

    fn write(&mut self, reg: u16, value: u32) -> io::Result<()> {
        self.regs()?.write(reg, value)
    }

    fn guarantees(&mut self) -> SourceGuarantees {
        self.stream.as_ref().map_or_else(SourceGuarantees::default, FrameSource::guarantees)
    }

    fn cleared(&mut self) -> bool {
        self.clear.on && !self.clear.omit_end && !self.clear.omit_start
    }

    /// A second handle on the sensor's I2C bus, for the backend's control thread: a transaction never runs on the
    /// thread that takes the frames.
    fn bus(&mut self) -> Option<Box<dyn Bus>> {
        let f = self.i2c.as_ref()?.0.try_clone().ok()?;
        Some(Box::new(I2cBus(I2c(f))))
    }

    fn has_bus(&mut self) -> bool {
        self.i2c.is_some()
    }

    /// The receiver's identity; nothing when it cannot be read (the declaration then says less, never something else).
    fn identity(&mut self) -> DeviceIdentity {
        self.stream.as_ref().and_then(|s| s.identity().ok()).unwrap_or_default()
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::os::fd::IntoRawFd;
    use std::os::unix::fs::FileExt;

    const FIXTURE_BYTES: usize = 4096;

    // Each test thread owns its fixture; unrelated tests still reach the real syscall. The guard restores that
    // behavior on panic too, after the stream's real Drop has released its mappings and descriptors.
    thread_local! {
        static IOCTL: RefCell<Option<IoctlFixture>> = const { RefCell::new(None) };
    }

    #[derive(Default)]
    struct IoctlFixture {
        dma: Option<std::fs::File>,
        dequeues: usize,
        requeued: Vec<Vec<u8>>,
        syncs: Vec<u64>,
        stopped: bool,
        freed: bool,
        identity: Option<&'static str>,
        setup: usize,
        identity_field: u8,
        chip_id: u32,
        chip_errno: Option<i32>,
        chip_reads: usize,
        graph: Vec<MediaEntity>,
        pads: Vec<MediaPad>,
        links: Vec<MediaLink>,
        graph_reads: usize,
    }

    struct FixtureGuard;

    impl FixtureGuard {
        fn install() -> Self {
            IOCTL.with(|s| assert!(s.replace(Some(IoctlFixture::default())).is_none()));
            Self
        }
    }

    impl Drop for FixtureGuard {
        fn drop(&mut self) {
            IOCTL.with(|s| { s.replace(None); });
        }
    }

    pub(super) fn ioctl(_fd: i32, req: libc::c_ulong, arg: *mut libc::c_void) -> Option<libc::c_int> {
        IOCTL.with(|slot| {
            let mut slot = slot.borrow_mut();
            let f = slot.as_mut()?;
            // SAFETY: xioctl's callers provide the structure belonging to each request, as for the real syscall.
            unsafe {
                match req {
                    MEDIA_IOC_ENUM_ENTITIES => {
                        f.graph_reads += 1;
                        let e = &mut *arg.cast::<MediaEntity>();
                        let after = e.id & !MEDIA_ENT_ID_FLAG_NEXT;
                        if let Some(next) = f.graph.iter().filter(|e| e.id > after).min_by_key(|e| e.id) {
                            *e = *next;
                        } else {
                            *libc::__errno_location() = libc::EINVAL;
                            return Some(-1);
                        }
                    }
                    MEDIA_IOC_ENUM_LINKS => {
                        let e = &mut *arg.cast::<MediaLinks>();
                        let entity = f.graph.iter().find(|v| v.id == e.entity).unwrap();
                        let links: Vec<_> = f.links.iter().filter(|l| l.source.entity == e.entity).copied().collect();
                        assert_eq!(links.len(), usize::from(entity.links));
                        let pads: Vec<_> = f.pads.iter().filter(|p| p.entity == e.entity).copied().collect();
                        assert_eq!(pads.len(), usize::from(entity.pads));
                        std::ptr::copy_nonoverlapping(pads.as_ptr(), e.pads, pads.len());
                        std::ptr::copy_nonoverlapping(links.as_ptr(), e.links, links.len());
                    }
                    VIDIOC_QUERYCAP => {
                        let c = &mut *arg.cast::<V4l2Capability>();
                        let id = f.identity.unwrap_or("GenX320").as_bytes();
                        c.driver[..7].copy_from_slice(b"rp1-cfe");
                        if !f.graph.is_empty() { c.bus_info[..b"platform:1f00110000.csi".len()].copy_from_slice(b"platform:1f00110000.csi"); }
                        let field = match f.identity_field { 1 => &mut c.driver[..], 2 => &mut c.bus_info[..], _ => &mut c.card[..] };
                        field.fill(0);
                        field[..id.len()].copy_from_slice(id);
                    }
                    VIDIOC_G_FMT => {
                        f.setup += 1;
                        let fmt = &mut *arg.cast::<V4l2Format>();
                        fmt.fmt[20..24].copy_from_slice(&(FIXTURE_BYTES as u32).to_ne_bytes());
                    }
                    VIDIOC_REQBUFS => {
                        let b = &mut *arg.cast::<V4l2RequestBuffers>();
                        assert!(b.count <= 1, "the fixture supplies exactly one DMA buffer");
                        if b.count == 0 { f.freed = true; }
                    }
                    DMA_HEAP_IOCTL_ALLOC => {
                        let a = &mut *arg.cast::<HeapAlloc>();
                        assert_eq!(a.len, FIXTURE_BYTES as u64);
                        let fd = libc::memfd_create(c"event-vision-sdk-clearing".as_ptr(), libc::MFD_CLOEXEC);
                        assert!(fd >= 0, "memfd_create: {}", io::Error::last_os_error());
                        let dma = std::fs::File::from_raw_fd(fd);
                        dma.set_len(a.len).unwrap();
                        a.fd = dma.try_clone().unwrap().into_raw_fd() as u32;
                        f.dma = Some(dma);
                    }
                    VIDIOC_QBUF => {
                        if f.dequeues > 0 {
                            let mut bytes = vec![0; FIXTURE_BYTES];
                            f.dma.as_ref().unwrap().read_exact_at(&mut bytes, 0).unwrap();
                            f.requeued.push(bytes);
                        }
                    }
                    VIDIOC_DQBUF => {
                        let b = &mut *arg.cast::<V4l2Buffer>();
                        b.index = 0;
                        b.sequence = f.dequeues as u32;
                        // The first use fills the allocation. The next writes only a prefix: without clearing,
                        // its tail still contains the first frame, just as when the device reuses a DMA buffer.
                        let used = if f.dequeues == 0 { FIXTURE_BYTES } else { 8 };
                        let bytes = vec![if f.dequeues == 0 { 0xa5 } else { 0x3c }; used];
                        f.dma.as_ref().unwrap().write_all_at(&bytes, 0).unwrap();
                        b.bytesused = used as u32;
                        f.dequeues += 1;
                    }
                    I2C_RDWR => {
                        f.chip_reads += 1;
                        if let Some(errno) = f.chip_errno {
                            *libc::__errno_location() = errno;
                            return Some(-1);
                        }
                        let d = &mut *arg.cast::<I2cRdwr>();
                        assert_eq!(d.nmsgs, 2);
                        let msgs = std::slice::from_raw_parts_mut(d.msgs, 2);
                        assert_eq!(std::slice::from_raw_parts(msgs[0].buf, 2), [0, 0x14]);
                        std::slice::from_raw_parts_mut(msgs[1].buf, 4).copy_from_slice(&f.chip_id.to_be_bytes());
                        return Some(2);
                    }
                    DMA_BUF_IOCTL_SYNC => f.syncs.push(*arg.cast::<u64>()),
                    VIDIOC_STREAMON => {}
                    VIDIOC_STREAMOFF => f.stopped = true,
                    _ => panic!("unexpected fixture ioctl {req:#x}"),
                }
            }
            Some(0)
        })
    }

    // Sysfs discovery is replaced only on the fixture thread; the video and media FDs still open /dev/null.
    pub(super) fn media_paths() -> Option<Vec<std::path::PathBuf>> {
        IOCTL.with(|s| s.borrow().as_ref().map(|f| if f.graph.is_empty() { Vec::new() } else { vec!["/dev/null".into()] }))
    }

    fn graph(sensor: &'static str, enabled: bool, unrelated: bool) {
        IOCTL.with(|s| {
            let mut s = s.borrow_mut();
            let f = s.as_mut().unwrap();
            f.identity = Some("rp1-cfe");
            f.chip_errno = Some(libc::EREMOTEIO);
            let entity = |id, name: &str, type_, dev: (u32, u32), pads| {
                // SAFETY: every field of the Linux UAPI descriptor permits zero.
                let mut e: MediaEntity = unsafe { core::mem::zeroed() };
                e.id = id; e.name[..name.len()].copy_from_slice(name.as_bytes()); e.type_ = type_;
                e.dev[0] = dev.0; e.dev[1] = dev.1; e.pads = pads;
                e
            };
            // The Pi's real graph IDs, pad indices, flags and outgoing link counts. Only the opened video's
            // rdev is /dev/null's real 1:3, so matching still uses the actual FD rather than an assumed video number.
            f.graph = vec![entity(1, "csi2", 0x20000, (81, 25), 8),
                entity(10, "pisp-fe", 0x20000, (81, 26), 5),
                entity(16, sensor, MEDIA_ENT_F_CAM_SENSOR, (81, 27), 1),
                entity(18, "rp1-cfe-csi2_ch0", 0x10001, (1, 3), 1),
                entity(22, "rp1-cfe-embedded", 0x10001, (81, 18), 1),
                entity(26, "rp1-cfe-csi2_ch2", 0x10001, (81, 19), 1),
                entity(30, "rp1-cfe-csi2_ch3", 0x10001, (81, 20), 1),
                entity(34, "rp1-cfe-fe_image0", 0x10001, (81, 21), 1),
                entity(38, "rp1-cfe-fe_image1", 0x10001, (81, 22), 1),
                entity(42, "rp1-cfe-fe_stats", 0x10001, (81, 23), 1),
                entity(46, "rp1-cfe-fe_config", 0x10001, (81, 24), 1)];
            let link = |source, source_pad, sink, sink_pad, flags| MediaLink {
                source: MediaPad { entity: source, index: source_pad, flags: 2, ..MediaPad::default() },
                sink: MediaPad { entity: sink, index: sink_pad, flags: 1, ..MediaPad::default() },
                flags, ..MediaLink::default()
            };
            f.links = vec![link(1, 4, 18, 0, MEDIA_LNK_FL_ENABLED),
                link(1, 4, 10, 0, 0), link(1, 5, 22, 0, 0), link(1, 6, 26, 0, 0),
                link(1, 6, 10, 0, 0), link(1, 7, 30, 0, 0), link(1, 7, 10, 0, 0),
                link(16, 0, 1, 0, 2 | u32::from(enabled)),
                link(10, 2, 34, 0, 0), link(10, 3, 38, 0, 0), link(10, 4, 42, 0, 0),
                link(46, 0, 10, 1, 0)];
            if unrelated {
                f.graph.push(entity(40, "genx320 9-003c", MEDIA_ENT_F_CAM_SENSOR, (81, 29), 1));
                f.graph.push(entity(41, "unrelated output", 0x10001, (81, 99), 1));
                f.links.push(link(40, 0, 41, 0, MEDIA_LNK_FL_ENABLED));
            }
            f.pads = f.graph.iter().flat_map(|e| (0..e.pads).map(move |index| MediaPad {
                entity: e.id, index,
                flags: match e.id { 1 if index >= 4 => 2, 10 if index >= 2 => 2, 46 => 2,
                    _ if e.type_ == MEDIA_ENT_F_CAM_SENSOR => 2, _ => 1 },
                ..MediaPad::default()
            })).collect();
            for e in &mut f.graph {
                // ENUM_ENTITIES and ENUM_LINKS expose outbound links only, never backlinks.
                e.links = f.links.iter().filter(|l| l.source.entity == e.id).count() as u16;
            }
        });
    }

    pub(crate) fn media_graph_admission_failures() -> Vec<String> {
        let mut failures = Vec::new();
        for opener in 0..4 {
            let _fixture = FixtureGuard::install();
            graph("genx320 10-003c", true, false);
            let result = match opener {
                0 => V4l2Device::open("/dev/null", 1, "/dev/null", Some(I2c::open("/dev/null").unwrap())).map(|_| ()),
                1 => genx320_stream("/dev/null", 1, "/dev/null").map(|_| ()),
                2 => genx320_stream_without_clearing("/dev/null", 1, "/dev/null").map(|_| ()),
                _ => genx320_stream_clearing("/dev/null", 1, "/dev/null", Clearing::OFF).map(|_| ()),
            };
            let evidence = IOCTL.with(|s| {
                let s = s.borrow(); let f = s.as_ref().unwrap();
                (f.setup, f.chip_reads, f.graph_reads)
            });
            if result.is_err() || evidence.0 == 0 || evidence.1 != 0 || evidence.2 == 0 {
                failures.push(format!("Pi opener {opener}: result={result:?}, setup/chip/graph={evidence:?}"));
            }
        }
        failures
    }

    pub(crate) fn media_graph_foreign_failures() -> Vec<String> {
        let mut failures = Vec::new();
        for (sensor, enabled, unrelated) in [
            ("imx219 10-0010", true, false),
            ("imx219 10-0010", true, true),
            ("genx320-impostor 10-003c", true, true),
            ("notgenx320 10-003c", true, true),
            ("genx320 10-003c", false, true),
        ] {
            let _fixture = FixtureGuard::install();
            graph(sensor, enabled, unrelated);
            let foreign = enabled;
            IOCTL.with(|s| {
                let mut s = s.borrow_mut(); let f = s.as_mut().unwrap();
                if foreign { f.identity = Some("GenX320"); f.chip_errno = None; f.chip_id = 0xb060_2003; }
            });
            let result = V4l2Device::open("/dev/null", 1, "/dev/null", Some(I2c::open("/dev/null").unwrap())).map(|_| ());
            let refused = result.as_ref().err().is_some_and(|e| e.kind() == io::ErrorKind::InvalidData && e.to_string().contains("media graph") && e.to_string().contains("chip ID"));
            let evidence = IOCTL.with(|s| {
                let s = s.borrow(); let f = s.as_ref().unwrap();
                (f.setup, f.chip_reads)
            });
            if !refused || evidence.0 != 0 || (foreign && evidence.1 != 0) {
                failures.push(format!("{sensor}, enabled={enabled}, unrelated={unrelated}: result={result:?}, setup/chip={evidence:?}"));
            }
        }
        for ambiguous in [false, true] {
            let _fixture = FixtureGuard::install();
            graph("genx320 10-003c", true, true);
            IOCTL.with(|s| {
                let mut s = s.borrow_mut(); let f = s.as_mut().unwrap();
                if ambiguous {
                    f.identity = Some("GenX320");
                    f.chip_errno = None; f.chip_id = 0xb060_2003;
                    // Two enabled GenX320 sensors feed the opened video. Even equal names are ambiguous.
                    f.links.push(MediaLink {
                        source: MediaPad { entity: 40, flags: 2, ..MediaPad::default() },
                        sink: MediaPad { entity: 1, flags: 1, ..MediaPad::default() },
                        flags: MEDIA_LNK_FL_ENABLED, ..MediaLink::default()
                    });
                    for e in &mut f.graph {
                        e.links = f.links.iter().filter(|l| l.source.entity == e.id).count() as u16;
                    }
                } else {
                    // A GenX320 graph for another video device cannot identify this real descriptor.
                    f.graph.iter_mut().find(|e| e.id == 18).unwrap().dev[1] = 99;
                }
            });
            let result = V4l2Device::open("/dev/null", 1, "/dev/null", Some(I2c::open("/dev/null").unwrap())).map(|_| ());
            let evidence = IOCTL.with(|s| { let s = s.borrow(); let f = s.as_ref().unwrap(); (f.setup, f.chip_reads) });
            if result.is_ok() || evidence.0 != 0 || (ambiguous && evidence.1 != 0) {
                failures.push(format!("ambiguous={ambiguous}: result={result:?}, setup/chip={evidence:?}"));
            }
        }
        {
            let _fixture = FixtureGuard::install();
            graph("genx320 10-003c", true, false);
            match V4l2Device::open("/dev/null", 1, "/dev/null", None) {
                Ok(mut d) => {
                    graph("imx219 10-0010", true, true);
                    IOCTL.with(|s| s.borrow_mut().as_mut().unwrap().setup = 0);
                    if Ops::restart(&mut d).is_ok() || IOCTL.with(|s| s.borrow().as_ref().unwrap().setup) != 0 {
                        failures.push("reopen did not reject changed connected sensor before setup".into());
                    }
                }
                Err(e) => failures.push(format!("reopen fixture initial GenX320 open failed: {e}")),
            }
        }
        failures
    }

    pub(crate) fn unidentified_device_refusals() -> Vec<String> {
        let mut failures = Vec::new();
        for (id, opener) in ["", "rp1-cfe", "OtherSensor"].into_iter().flat_map(|id| (0..4).map(move |opener| (id, opener))) {
            let _fixture = FixtureGuard::install();
            IOCTL.with(|s| s.borrow_mut().as_mut().unwrap().identity = Some(id));
            let result = match opener {
                0 => V4l2Device::open("/dev/null", 1, "/dev/null", None).map(|_| ()),
                1 => genx320_stream("/dev/null", 1, "/dev/null").map(|_| ()),
                2 => genx320_stream_without_clearing("/dev/null", 1, "/dev/null").map(|_| ()),
                _ => genx320_stream_clearing("/dev/null", 1, "/dev/null", Clearing::OFF).map(|_| ()),
            };
            let refused = result.as_ref().err().is_some_and(|e| e.kind() == io::ErrorKind::InvalidData && e.to_string().contains("GenX320") && e.to_string().contains(id));
            drop(result);
            let untouched = IOCTL.with(|s| s.borrow().as_ref().unwrap().setup == 0);
            if !(refused && untouched) { failures.push(format!("identity {id:?}: refused={refused}, untouched={untouched}")); }
        }
        failures
    }

    #[test]
    fn sensor_identity_paths_and_reopens() {
        for field in 0..3 {
            let _fixture = FixtureGuard::install();
            IOCTL.with(|s| { let mut s = s.borrow_mut(); let f = s.as_mut().unwrap(); f.identity = Some("gEnX320"); f.identity_field = field; });
            let mut d = V4l2Device::open("/dev/null", 1, "/dev/null", None).unwrap();
            IOCTL.with(|s| { let mut s = s.borrow_mut(); let f = s.as_mut().unwrap(); f.identity = Some("OtherSensor"); f.setup = 0; });
            assert!(Ops::restart(&mut d).is_err());
            assert_eq!(IOCTL.with(|s| s.borrow().as_ref().unwrap().setup), 0);
        }
        for id in [0xb060_2003, 0x3050_1c01, 0x1234] {
            let _fixture = FixtureGuard::install();
            IOCTL.with(|s| { let mut s = s.borrow_mut(); let f = s.as_mut().unwrap(); f.identity = Some("rp1-cfe"); f.chip_id = id; });
            let d = V4l2Device::open("/dev/null", 1, "/dev/null", Some(I2c::open("/dev/null").unwrap()));
            assert_eq!(d.is_ok(), id != 0x1234, "chip ID {id:x}");
        }
        let _fixture = FixtureGuard::install();
        IOCTL.with(|s| s.borrow_mut().as_mut().unwrap().identity = Some("OtherSensor"));
        let mut d = V4l2Device::open_with_identity_policy("/dev/null", 1, "/dev/null", None, IdentityPolicy::BringUpUnchecked).unwrap();
        Ops::restart(&mut d).unwrap();
    }

    fn exercise_requeue(mut stream: DmabufStream) -> (ClearStats, Vec<Vec<u8>>, Vec<u64>) {
        assert_eq!(stream.buffer_count(), 1);
        for used in [FIXTURE_BYTES, 8] {
            assert!(stream.take(Instant::now() + std::time::Duration::from_secs(1)).unwrap());
            assert_eq!(stream.current().unwrap().data.len(), used);
            assert!(stream.current().unwrap().data.iter().all(|&b| b == if used == FIXTURE_BYTES { 0xa5 } else { 0x3c }));
            stream.release().unwrap();
        }
        let stats = stream.clear_stats();
        drop(stream);
        IOCTL.with(|s| {
            let s = s.borrow();
            let f = s.as_ref().unwrap();
            assert!(f.stopped && f.freed, "real stream teardown must stop and free the queue");
            (stats, f.requeued.clone(), f.syncs.clone())
        })
    }

    // The assertion lives in lib.rs so the mutation registry can locate it through the library target's source.
    pub(crate) fn default_opener_failures() -> Vec<String> {
        let mut failures = Vec::new();
        for name in ["bare stream", "declared stream", "device", "default config"] {
            let _fixture = FixtureGuard::install();
            let stream = match name {
                "bare stream" => DmabufStream::open("/dev/null", 1, "/dev/null").unwrap(),
                "declared stream" => genx320_stream("/dev/null", 1, "/dev/null").unwrap(),
                "device" => V4l2Device::open("/dev/null", 1, "/dev/null", None).unwrap().stream.take().unwrap(),
                _ => DmabufStream::open_clearing("/dev/null", 1, "/dev/null", Clearing::default()).unwrap(),
            };
            assert_eq!(stream.guarantees(), if matches!(name, "declared stream" | "device") { VERIFIED } else { SourceGuarantees::default() });
            let (stats, queued, syncs) = exercise_requeue(stream);
            if !(queued.len() == 2 && queued.iter().flatten().all(|&b| b == 0) && stats.buffers == 2 && stats.bytes == (FIXTURE_BYTES + 8) as u64 && syncs == [SYNC_RW, SYNC_END | SYNC_RW, SYNC_RW, SYNC_END | SYNC_RW]) {
                failures.push(format!("{name}, cleared {} buffers/{} bytes, syncs {syncs:?}", stats.buffers, stats.bytes));
            }
        }
        failures
    }

    #[test]
    fn explicit_opt_out_preserves_uncleared_streams() {
        for name in ["bare stream", "declared stream", "explicit stream", "explicit declared", "explicit device"] {
            let _fixture = FixtureGuard::install();
            let stream = match name {
                "bare stream" => DmabufStream::open_without_clearing("/dev/null", 1, "/dev/null").unwrap(),
                "declared stream" => genx320_stream_without_clearing("/dev/null", 1, "/dev/null").unwrap(),
                "explicit stream" => DmabufStream::open_clearing("/dev/null", 1, "/dev/null", Clearing::OFF).unwrap(),
                "explicit declared" => genx320_stream_clearing("/dev/null", 1, "/dev/null", Clearing::OFF).unwrap(),
                _ => V4l2Device::open_clearing("/dev/null", 1, "/dev/null", None, Clearing::OFF).unwrap().stream.take().unwrap(),
            };
            assert_eq!(stream.guarantees(), if matches!(name, "bare stream" | "explicit stream") { SourceGuarantees::default() } else { VERIFIED });
            let (stats, queued, syncs) = exercise_requeue(stream);
            assert_eq!(stats, ClearStats::default(), "{name}");
            assert_eq!(syncs, [SYNC_READ, SYNC_END | SYNC_READ, SYNC_READ, SYNC_END | SYNC_READ], "{name}");
            assert_eq!(queued.len(), 2);
            assert!(queued[0].iter().all(|&b| b == 0xa5) && queued[1][..8].iter().all(|&b| b == 0x3c) && queued[1][8..].iter().all(|&b| b == 0xa5), "explicit opt-out must preserve stale bytes: {name}");
        }
    }

    #[test]
    fn unverified_device_declares_nothing() {
        // A bare stream declares nothing; the GenX320 device declares its zero tails unwritten ([`VERIFIED`]). The
        // evidence settles that point: zeroed heap pages, 0 all-zero words in
        // 74.3 M recorded, and a zero word carries no event. Nothing proves the receiver cannot discard a frame.
        let fd = std::fs::File::open("/dev/null").unwrap().into();
        let s = DmabufStream { fd, bufs: Vec::new(), held: None, synced: false, ended: false, streaming: false, meta: FrameMeta::default(), buffer_bytes: 0, declared: SourceGuarantees::default(), clear: Clearing::OFF, stats: ClearStats::default() };
        assert_eq!(s.guarantees(), SourceGuarantees::default());
    }

    #[test]
    fn genx320_stream_declares_verified() {
        // The one way the GenX320's stream is opened (V4l2Device, `event-vision-sdk latency`) declares VERIFIED.
        let fd = std::fs::File::open("/dev/null").unwrap().into();
        let s = DmabufStream { fd, bufs: Vec::new(), held: None, synced: false, ended: false, streaming: false, meta: FrameMeta::default(), buffer_bytes: 0, declared: SourceGuarantees::default(), clear: Clearing::OFF, stats: ClearStats::default() };
        assert_eq!(declared(s).guarantees(), VERIFIED);
    }

    #[test]
    fn failed_sync_lends_nothing() {
        // Regression: a buffer whose DMA_BUF_IOCTL_SYNC start fails is held (it goes back to the driver next call),
        // but its bytes are never lent. /dev/null refuses the sync ioctl; the buffer is a real anonymous mapping, so
        // Drop's munmap releases it.
        let len = 4096;
        // SAFETY: a fresh private anonymous mapping of `len` bytes.
        let p = unsafe { libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0) };
        assert_ne!(p, libc::MAP_FAILED);
        let null = || -> OwnedFd { std::fs::File::open("/dev/null").unwrap().into() };
        let mut s = DmabufStream { fd: null(), bufs: vec![(null(), p as *const u8, len)], held: None, synced: false, ended: false, streaming: false, meta: FrameMeta::default(), buffer_bytes: len, declared: SourceGuarantees::default(), clear: Clearing::OFF, stats: ClearStats::default() };
        let mut b = zeroed_buffer();
        b.bytesused = 64;
        let failed = s.hold(&b, None).is_err();
        assert!(failed && s.held == Some(0) && s.current().is_none(), "sync failed {failed}, held {:?}, lent {}", s.held, s.current().is_some());
    }

    #[test]
    fn written_end_finds_the_last_non_zero_byte() {
        let mut b = vec![0u8; 4096 * 3 + 5];
        assert_eq!(written_end(&b), 0);
        for at in [0, 7, 8, 511, 512, 4095, 4096 * 2 + 1, 4096 * 3 + 4] {
            b[at] = 1;
            assert_eq!(written_end(&b), at + 1, "a byte at {at}");
            assert_eq!(written_end(&b[1..]), at, "unaligned, a byte at {at}");
        }
    }

    #[test]
    fn deadline_survives_retries() {
        // Regression: each poll waits only for what is left of the one deadline, so retries cannot extend it.
        let start = Instant::now();
        let deadline = start + std::time::Duration::from_millis(30);
        assert_eq!(remaining_ms_at(deadline, start + std::time::Duration::from_millis(20)), 10);
        assert_eq!(remaining_ms_at(deadline, start + std::time::Duration::from_millis(35)), 0);
        // The real clock adapter is exercised without requiring any scheduling speed.
        assert_eq!(remaining_ms(start), 0);
    }
}
