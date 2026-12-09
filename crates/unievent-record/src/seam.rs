//! Test observation of the duration requested from the real adapter receive operation.
use std::{cell::RefCell, sync::{Arc, Mutex}, time::Duration};
thread_local! { static WAITS: RefCell<Option<Arc<Mutex<Vec<Duration>>>>> = const { RefCell::new(None) }; }
pub struct Waits(Arc<Mutex<Vec<Duration>>>);
pub fn observe_waits() -> Waits {
    let waits = Arc::new(Mutex::new(Vec::new()));
    WAITS.with(|slot| *slot.borrow_mut() = Some(waits.clone()));
    Waits(waits)
}
impl Waits {
    pub fn within(&self, bound: Duration) -> bool {
        let waits = self.0.lock().unwrap();
        !waits.is_empty() && waits.iter().all(|wait| *wait <= bound)
    }
}
impl Drop for Waits { fn drop(&mut self) { WAITS.with(|slot| slot.borrow_mut().take()); } }
pub(crate) fn wait(duration: Duration) {
    WAITS.with(|slot| { if let Some(waits) = &*slot.borrow() { waits.lock().unwrap().push(duration); } });
}


/// How a test observes the real reply channel at a facade wait boundary.
#[derive(Clone, Copy)]
pub enum Receive { Real, Reply, Timeout }
#[derive(Clone)]
pub(crate) struct Runtime {
    now: Arc<dyn Fn() -> std::time::Instant + Send + Sync>,
    receive: Arc<dyn Fn(Duration) -> Receive + Send + Sync>,
}
thread_local! { static RUNTIME: RefCell<Option<Runtime>> = const { RefCell::new(None) }; }
pub struct RuntimeGuard(Option<Runtime>);
/// Installs a test clock and wait observation, captured by each adapter created in this scope.
pub fn install(now: Arc<dyn Fn() -> std::time::Instant + Send + Sync>, receive: Arc<dyn Fn(Duration) -> Receive + Send + Sync>) -> RuntimeGuard {
    RuntimeGuard(RUNTIME.with(|slot| slot.replace(Some(Runtime { now, receive }))))
}
/// Finite fixture work completes through its real acknowledgement, independent of host scheduling.
pub fn deterministic() -> RuntimeGuard {
    let now = std::time::Instant::now();
    install(Arc::new(move || now), Arc::new(|_| Receive::Reply))
}
impl Drop for RuntimeGuard { fn drop(&mut self) { RUNTIME.with(|slot| *slot.borrow_mut() = self.0.take()); } }
pub(crate) fn snapshot() -> Option<Runtime> { RUNTIME.with(|slot| slot.borrow().clone()) }
impl Runtime {
    pub(crate) fn now(&self) -> std::time::Instant { (self.now)() }
    pub(crate) fn receive(&self, duration: Duration) -> Receive { (self.receive)(duration) }
}

pub(crate) fn enter(runtime: Option<Runtime>) -> RuntimeGuard {
    RuntimeGuard(RUNTIME.with(|slot| slot.replace(runtime)))
}
pub(crate) fn elapsed(start: std::time::Instant) -> Duration {
    RUNTIME.with(|slot| slot.borrow().as_ref().map_or_else(|| start.elapsed(), |runtime| runtime.now().saturating_duration_since(start)))
}
