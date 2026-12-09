//! The device layer: the seam between the backend and the hardware. [`crate::v4l2::V4l2Device`] is the GenX320 on
//! a Linux V4L2 receiver with its I2C registers; [`crate::fake::FakeDevice`] serves recorded frames over an emulated
//! register file with planted faults. Frames reach the backend only through [`Stimulus`], so the harness can count
//! them at its own adapter ([`Counted`]), which passes the layer's [`Ops`] through and nothing that takes a frame.

use std::io;
use unievent_backend::harness::{Controls, Counted, Stimulus};
use unievent_capture::{FrameMeta, SourceGuarantees};

/// Linux errno values that mean the device is gone, not that one read failed.
pub const ENODEV: i32 = 19;
pub const ENXIO: i32 = 6;
pub const EIO: i32 = 5;
pub const ESHUTDOWN: i32 = 108;

/// Whether `e` says the device disappeared (unplugged, powered off, its driver unbound).
pub fn lost(e: &io::Error) -> bool {
    matches!(e.raw_os_error(), Some(ENODEV | ENXIO | EIO | ESHUTDOWN))
}

/// What a device says it is, read at each boot's start ([`Ops::identity`]): its serial number and the versions of its
/// components (driver, receiver, firmware), which the backend's declaration carries.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DeviceIdentity {
    pub serial: Option<String>,
    /// `(component, version)`.
    pub versions: Vec<(String, String)>,
}

/// A device's sensor registers apart from its frames: the backend runs configuration transactions on a
/// control thread of its own over this handle, so taking a frame never waits on the bus.
pub trait Bus: Send {
    fn read(&mut self, reg: u16) -> io::Result<u32>;
    fn write(&mut self, reg: u16, value: u32) -> io::Result<()>;
    /// Now, on the clock of [`FrameMeta::timestamp_us`].
    fn now_us(&mut self) -> i64;
}

/// What a device layer does besides handing frames across.
pub trait Ops: Send {
    /// Stops streaming and starts again: the device's next boot. Register settings do not survive it (the sensor is
    /// powered down between streams and the driver configures it at stream start).
    fn restart(&mut self) -> io::Result<()>;
    /// Stops streaming; nothing is held afterwards.
    fn halt(&mut self);
    /// The cutoff before End: stops streaming, so nothing is acquired after it, bounded by `deadline`
    /// where the device can bound it; an error says it may not have stopped. By default [`Ops::halt`], which cannot
    /// fail. The backend never calls it under a transaction on the bus.
    fn cutoff(&mut self, deadline: std::time::Instant) -> io::Result<()> {
        let _ = deadline;
        self.halt();
        Ok(())
    }
    /// Now, on the clock of [`FrameMeta::timestamp_us`].
    fn now_us(&mut self) -> i64;
    /// A sensor register (16-bit address, 32-bit value).
    fn read(&mut self, reg: u16) -> io::Result<u32>;
    fn write(&mut self, reg: u16, value: u32) -> io::Result<()>;
    /// What the device declares about its frames ([`SourceGuarantees`]), read at each boot's start; by default nothing.
    fn guarantees(&mut self) -> SourceGuarantees {
        SourceGuarantees::default()
    }
    /// Whether every buffer is zero when the receiver fills it (the host cleared it before queueing it again,
    /// [`crate::v4l2::Clearing`]), read at each boot's start: then every non-zero byte is the frame's own; by default
    /// not.
    fn cleared(&mut self) -> bool {
        false
    }
    /// What the device says it is, read at each boot's start; by default nothing.
    fn identity(&mut self) -> DeviceIdentity {
        DeviceIdentity::default()
    }
    /// Its registers as a handle a control thread can own ([`Bus`]); by default none, and transactions then run on
    /// the thread that takes the frames, through [`Ops::read`] and [`Ops::write`].
    fn bus(&mut self) -> Option<Box<dyn Bus>> {
        None
    }
    /// Whether the device's registers are on a bus a control thread should own, even when [`Ops::bus`] could not
    /// hand it over (a failed clone): then no transaction runs on the capture thread. By default not.
    fn has_bus(&mut self) -> bool {
        false
    }
}

/// A device layer: frames through [`Stimulus`], everything else through [`Ops`].
pub trait Device: Stimulus<Meta = FrameMeta> + Ops {}

impl<D: Stimulus<Meta = FrameMeta> + Ops> Device for D {}

/// The harness adapter forwards everything that is not stimulus through the layer's [`Controls`], which cannot take
/// a frame; it counts only frames.
impl<D: Controls<Ops = dyn Ops> + Send> Ops for Counted<D> {
    fn restart(&mut self) -> io::Result<()> {
        self.controls().restart()
    }
    fn halt(&mut self) {
        self.controls().halt()
    }
    fn cutoff(&mut self, deadline: std::time::Instant) -> io::Result<()> {
        self.controls().cutoff(deadline)
    }
    fn now_us(&mut self) -> i64 {
        self.controls().now_us()
    }
    fn read(&mut self, reg: u16) -> io::Result<u32> {
        self.controls().read(reg)
    }
    fn write(&mut self, reg: u16, value: u32) -> io::Result<()> {
        self.controls().write(reg, value)
    }
    fn guarantees(&mut self) -> SourceGuarantees {
        self.controls().guarantees()
    }
    fn identity(&mut self) -> DeviceIdentity {
        self.controls().identity()
    }
    fn cleared(&mut self) -> bool {
        self.controls().cleared()
    }
    fn bus(&mut self) -> Option<Box<dyn Bus>> {
        self.controls().bus()
    }
    fn has_bus(&mut self) -> bool {
        self.controls().has_bus()
    }
}

/// The device as the capture's frame source: [`unievent_capture::Capture::step`] takes the frame the backend's last
/// advance left held, so a frame is decoded and accounted where it lies, uncopied. It carries what the device
/// declared at the boot's start ([`Ops::guarantees`]).
pub(crate) struct Held<D>(pub D, pub SourceGuarantees);

impl<D: Device> unievent_capture::FrameSource for Held<D> {
    fn next_frame(&mut self) -> io::Result<Option<unievent_capture::Frame<'_>>> {
        Ok(self.0.held().map(|(data, meta)| unievent_capture::Frame { data, meta }))
    }

    fn guarantees(&self) -> SourceGuarantees {
        self.1
    }
}

/// One past the last non-zero byte of `b`.
pub fn written_end(b: &[u8]) -> usize {
    // SAFETY: reading `b` as u64 words where aligned; every bit pattern is a valid u64.
    let (pre, words, post) = unsafe { b.align_to::<u64>() };
    if let Some(i) = post.iter().rposition(|&x| x != 0) {
        return pre.len() + 8 * words.len() + i + 1;
    }
    // The last chunk of 64 words holding a non-zero one, found by OR over whole chunks (vectorized), then the word.
    const CHUNK: usize = 64;
    let tail = words.len() % CHUNK;
    let last = words[words.len() - tail..].iter().rposition(|&w| w != 0).map(|i| words.len() - tail + i).or_else(|| {
        let c = words[..words.len() - tail].chunks_exact(CHUNK).rposition(|c| c.iter().fold(0, |a, &w| a | w) != 0)?;
        words[c * CHUNK..(c + 1) * CHUNK].iter().rposition(|&w| w != 0).map(|i| c * CHUNK + i)
    });
    if let Some(i) = last {
        let w = words[i].to_ne_bytes();
        return pre.len() + 8 * i + w.iter().rposition(|&x| x != 0).expect("a non-zero word") + 1;
    }
    pre.iter().rposition(|&x| x != 0).map_or(0, |i| i + 1)
}
