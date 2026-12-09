/// Ticks of the clock epoch in effect ([`Sink::clock_epoch`](crate::Sink::clock_epoch) names its tick rate), not wall
/// time. Every EVT, DAT, AEDAT4 and HDF5 source ticks in microseconds; EVT decoders shift time so the stream's first
/// TIME_HIGH is zero unless told otherwise.
pub type Timestamp = i64;

/// One contrast-detection event in OpenEB's `Metavision::EventCD` memory layout (16 bytes: u16 x, u16 y,
/// i16 p, 2 padding bytes, i64 t), so an array of them can be handed to C, C++ or numpy without conversion.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct EventCD {
    pub x: u16,
    pub y: u16,
    pub p: i16,
    pub t: i64,
}

const _: () = assert!(core::mem::size_of::<EventCD>() == 16 && core::mem::align_of::<EventCD>() == 8);

impl EventCD {
    /// The 16 bytes OpenEB writes for this event on a little-endian machine, padding zeroed.
    pub fn to_le_bytes(&self) -> [u8; 16] {
        let mut b = [0u8; 16];
        b[0..2].copy_from_slice(&self.x.to_le_bytes());
        b[2..4].copy_from_slice(&self.y.to_le_bytes());
        b[4..6].copy_from_slice(&self.p.to_le_bytes());
        b[8..16].copy_from_slice(&self.t.to_le_bytes());
        b
    }
}

/// Sensor size in pixels. Valid coordinates are `x < width`, `y < height`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Geometry {
    pub width: u16,
    pub height: u16,
}

impl Geometry {
    pub const fn new(width: u16, height: u16) -> Self {
        Self { width, height }
    }
    /// The full 11-bit address space of the Prophesee formats (2048 x 2048).
    pub const MAX_EVT: Geometry = Geometry::new(2048, 2048);

    #[inline(always)]
    pub fn contains(&self, x: u16, y: u16) -> bool {
        x < self.width && y < self.height
    }
    pub fn pixels(&self) -> usize {
        self.width as usize * self.height as usize
    }
}
