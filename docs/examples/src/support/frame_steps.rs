//! Scheduling for checked fake-camera examples. Each real frame is released by its consumer.
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;
use unievent_backend::{Backend, Control, Poll};
use unievent_backend_genx320::{Device, Genx320};
use unievent_contract::BackendContract;

#[derive(Clone)]
pub struct Steps(Arc<(Mutex<(bool, bool)>, Condvar)>);
impl Steps {
    pub fn new(first: bool) -> Self { Self(Arc::new((Mutex::new((first, false)), Condvar::new()))) }
    pub fn next(&self) {
        let (state, changed) = &*self.0;
        let mut state = state.lock().unwrap();
        while !state.0 && !state.1 { state = changed.wait(state).unwrap(); }
        state.0 = false;
    }
    pub fn pass(&self) { let (state, changed) = &*self.0; state.lock().unwrap().0 = true; changed.notify_all(); }
    pub fn finish(&self) { let (state, changed) = &*self.0; state.lock().unwrap().1 = true; changed.notify_all(); }
}

/// The real control/ledger workers acknowledge prior work before the next observation.
pub struct Checked<D: Device>(Genx320<D>, bool);
impl<D: Device> Checked<D> {
    pub fn new(inner: Genx320<D>, now: Instant, controls: bool) -> Self { Self(inner.with_clock(Arc::new(move || now)), controls) }
}
impl<D: Device> Backend<'static> for Checked<D> {
    fn contract(&self) -> BackendContract<'static> { self.0.contract() }
    fn control(&self) -> Arc<dyn Control> { self.0.control() }
    fn stop(&mut self) { self.0.stop(); }
    fn finished(&self) -> bool { self.0.finished() }
    fn restart(&mut self) -> std::io::Result<()> { self.0.restart() }
    fn poll(&mut self, deadline: Instant) -> std::io::Result<Poll<'_>> {
        if self.1 { self.0.synchronize_control(); }
        self.0.ledger_barrier()();
        self.0.poll(deadline)
    }
}

/// Resetting fake-camera host timestamps start a new boot at zero; real register operations still run.
pub struct BusClock {
    inner: Box<dyn unievent_backend_genx320::device::Bus>,
    now: Arc<std::sync::atomic::AtomicI64>,
}
impl BusClock {
    pub fn new(inner: Box<dyn unievent_backend_genx320::device::Bus>, now: Arc<std::sync::atomic::AtomicI64>) -> Self { Self { inner, now } }
}
impl unievent_backend_genx320::device::Bus for BusClock {
    fn read(&mut self, reg: u16) -> std::io::Result<u32> { self.inner.read(reg) }
    fn write(&mut self, reg: u16, value: u32) -> std::io::Result<()> { self.inner.write(reg, value) }
    fn now_us(&mut self) -> i64 { self.now.load(std::sync::atomic::Ordering::SeqCst) }
}
