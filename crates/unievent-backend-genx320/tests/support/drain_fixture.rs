//! The live certifier's explicit queue, allocation and timestamp preconditions.
use std::{io, time::Instant};
use unievent_backend::harness::{Controls, Delivered, Stimulus};
use unievent_backend_genx320::{device::{Bus, DeviceIdentity, Ops}, Device, Options};
use unievent_capture::{FrameMeta, SourceGuarantees};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Geometry { pub buffers: usize, pub capacity: usize }

impl Geometry {
    pub fn settle(self, options: Options) -> usize {
        // lib.rs: HEADER80, <=5 evidence ENTRY16, OFFSET_EXT16, CRC4; whole8-byte words.
        let room = (options.max_packet as usize - 80 - 5*16 - 16 - 4) & !7;
        // <=4 reset splits add4 RawPackets and4 Clocks; prefix Clock and heartbeat add at most2.
        // B includes held/queued/in-flight; one future timestamp can tie the microsecond cutoff,
        // then the first strictly later frame completes the drain. End is outside Plan::settle.
        (self.buffers + 2) * (self.capacity.div_ceil(room) + 2*4 + 2)
    }
}

pub struct Guarded<D> {
    inner: D,
    expected: Geometry,
    inspect: fn(&D) -> Geometry,
    last: Option<i64>,
    clock_ahead: i64,
}

impl<D: Device> Guarded<D> {
    pub fn new(inner: D, expected: Geometry, inspect: fn(&D) -> Geometry) -> Self {
        assert_eq!(inspect(&inner), expected, "live drain geometry changed before the boot");
        Self { inner, expected, inspect, last: None, clock_ahead: 0 }
    }
    // Offline queue fixture: 31 completed frames wait behind the held one at the stop.
    pub fn with_clock_ahead(mut self, micros: i64) -> Self { self.clock_ahead = micros; self }
}

impl<D: Device> Stimulus for Guarded<D> {
    type Meta = FrameMeta;
    fn advance(&mut self, deadline: Instant) -> io::Result<Delivered> {
        let got = self.inner.advance(deadline)?;
        if got == Delivered::Unit {
            let (data, meta) = self.inner.held().ok_or_else(|| io::Error::other("live drain fixture received no held frame"))?;
            if self.last.is_some_and(|last| meta.timestamp_us <= last) {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "live drain fixture requires strictly increasing V4L2 completion timestamps per boot"));
            }
            if data.len() > self.expected.capacity {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "live drain frame exceeds the declared allocation"));
            }
            self.last = Some(meta.timestamp_us);
        }
        Ok(got)
    }
    fn held(&self) -> Option<(&[u8], FrameMeta)> { self.inner.held() }
    fn allocation(&self) -> Option<&[u8]> { self.inner.allocation() }
}

impl<D: Device + 'static> Controls for Guarded<D> {
    type Ops = dyn Ops;
    fn controls(&mut self) -> &mut Self::Ops { self }
}

impl<D: Device> Ops for Guarded<D> {
    fn restart(&mut self) -> io::Result<()> {
        self.inner.restart()?;
        if (self.inspect)(&self.inner) != self.expected { return Err(io::Error::other("live drain geometry changed on restart")); }
        self.last = None;
        Ok(())
    }
    fn halt(&mut self) { self.inner.halt() }
    fn cutoff(&mut self, deadline: Instant) -> io::Result<()> { self.inner.cutoff(deadline) }
    fn now_us(&mut self) -> i64 { self.inner.now_us() + self.clock_ahead }
    fn read(&mut self, register: u16) -> io::Result<u32> { self.inner.read(register) }
    fn write(&mut self, register: u16, value: u32) -> io::Result<()> { self.inner.write(register, value) }
    fn guarantees(&mut self) -> SourceGuarantees { self.inner.guarantees() }
    fn cleared(&mut self) -> bool { self.inner.cleared() }
    fn identity(&mut self) -> DeviceIdentity { self.inner.identity() }
    fn bus(&mut self) -> Option<Box<dyn Bus>> { self.inner.bus() }
    fn has_bus(&mut self) -> bool { self.inner.has_bus() }
}
