//! Clock injection for certification tests. Ordinary certification always uses the monotonic host clock.
use std::sync::Arc;
use std::time::Instant;

pub type Now = Arc<dyn Fn() -> Instant + Send + Sync>;

#[derive(Clone, Default)]
pub(crate) struct Clock(Option<Now>);
impl Clock {
    pub(crate) fn now(&self) -> Instant { self.0.as_ref().map_or_else(Instant::now, |f| f()) }
    pub(crate) fn capture() -> Self {
        #[cfg(any(feature = "seam", test))]
        { CURRENT.with(|c| c.borrow().clone()) }
        #[cfg(not(any(feature = "seam", test)))]
        { Self::default() }
    }
}
pub(crate) fn now() -> Instant { Clock::capture().now() }

#[cfg(any(feature = "seam", test))]
thread_local! { static CURRENT: std::cell::RefCell<Clock> = std::cell::RefCell::new(Clock::default()); }

#[cfg(any(feature = "seam", test))]
pub(crate) fn with<R>(clock: Clock, f: impl FnOnce() -> R) -> R {
    struct Restore(Clock);
    impl Drop for Restore { fn drop(&mut self) { CURRENT.with(|c| *c.borrow_mut() = self.0.clone()); } }
    let _restore = Restore(CURRENT.with(|c| c.replace(clock)));
    f()
}

#[cfg(any(feature = "seam", test))]
pub(crate) fn injected(now: Now) -> Clock { Clock(Some(now)) }

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn default_clock_reads_the_real_monotonic_clock() {
        let before = Instant::now();
        let observed = Clock::default().now();
        let after = Instant::now();
        assert!(before <= observed && observed <= after);
    }
}
