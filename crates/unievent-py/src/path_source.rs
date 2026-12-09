//! Carry a recording's path through decoder and worker error messages.
use crate::buf::{ChunkData, Layout};
use crate::sinks::Trig;
use crate::source::ChunkSource;
use unievent_evidence::LossLedger;

pub struct PathSource {
    inner: Box<dyn ChunkSource>,
    path: String,
}

impl PathSource {
    pub fn new(inner: Box<dyn ChunkSource>, path: String) -> Self { Self { inner, path } }
}

impl ChunkSource for PathSource {
    fn next(&mut self) -> Result<Option<ChunkData>, String> {
        self.inner.next().map_err(|e| crate::io_error::with_filename(e, &self.path))
    }
    fn ledger(&self) -> Option<LossLedger> { self.inner.ledger() }
    fn final_ledger(&mut self) -> Option<LossLedger> { self.inner.final_ledger() }
    fn cancel(&mut self) -> Option<LossLedger> { self.inner.cancel() }
    fn bytes_read(&self) -> u64 { self.inner.bytes_read() }
    fn is_live(&self) -> bool { self.inner.is_live() }
    fn take_triggers(&mut self) -> Vec<Trig> { self.inner.take_triggers() }
    fn read_all(&mut self, layout: Layout, geometry: (u16, u16)) -> Result<ChunkData, String> {
        self.inner.read_all(layout, geometry).map_err(|e| crate::io_error::with_filename(e, &self.path))
    }
}
