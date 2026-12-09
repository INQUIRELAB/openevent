//! Test seam: a hook run on the calling thread at fixed points, so a test can hold a consumer's or health's state
//! across capture steps, stop inside a credit's return, or (installed from a backend) stall capture as it closes a
//! lane or publishes its terminal record. Public only with the `seam` feature, which only the conformance crate
//! enables; without it every point is a no-op.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum At {
    /// A consumer holds its queue.
    Recv,
    /// Health is taking its snapshot.
    Health,
    /// A reference released its slot and is about to return its credit.
    CreditReturn,
    /// Capture is about to close a lane.
    Close,
    /// A lane's terminal record is prepared, and its publisher is about to exchange it in.
    Publish,
    /// A receive is about to delegate to the actual bell lock.
    BellAttempt,
    /// A consumer holds the lane's `bell`, naming itself the lane's waiter.
    Bell,
    /// A consumer found another the bell's waiter: it does not take the bell, and looks again after a short sleep.
    Rejected,
    /// A consumer turned away from the bell is about to sleep this long before it looks again.
    Backoff(std::time::Duration),

    /// A consumer looked at the bell, found it not rung, and is about to park.
    Park,
    /// A held queue refused a receive's lock attempt.
    LockRetry,
    /// A finish is about to delegate to a real unfinished worker join.
    JoinAttempt(bool),
    /// Recorder health is reading the actual failure cell.
    FailureRead,
    /// An explicit stop has delegated to the real source halt.
    Stop,
    /// Finish is waiting for a worker or the session's terminal verdict.
    FinishWait,
    /// A decoded packet was appended to the current batch, before checking its age.
    BatchPart,
    /// The running-lane registry holds its entry lock while moving a reference.
    RegistryLocked(bool),
    /// Capture completed a pending handover, released the queue and reconciled its credits.
    Handoff,
}

/// The runtime's monotonic clock. The real clock is the only implementation without `seam`.
#[derive(Clone, Default)]
pub(crate) struct Clock {
    #[cfg(feature = "seam")]
    now: Option<std::sync::Arc<dyn Fn() -> std::time::Instant + Send + Sync>>,
    #[cfg(feature = "seam")]
    wake: Option<std::sync::Arc<dyn Fn(std::thread::ThreadId) + Send + Sync>>,
}

impl Clock {
    pub(crate) fn now(&self) -> std::time::Instant {
        #[cfg(feature = "seam")]
        if let Some(now) = &self.now { return now(); }
        std::time::Instant::now()
    }

    pub(crate) fn waking(&self, thread: std::thread::ThreadId) {
        #[cfg(feature = "seam")]
        if let Some(wake) = &self.wake { wake(thread); }
        #[cfg(not(feature = "seam"))]
        let _ = thread;
    }

    #[cfg(feature = "seam")]
    pub(crate) fn set_wake(&mut self, wake: std::sync::Arc<dyn Fn(std::thread::ThreadId) + Send + Sync>) { self.wake = Some(wake); }

    #[cfg(feature = "seam")]
    pub(crate) fn injected(now: std::sync::Arc<dyn Fn() -> std::time::Instant + Send + Sync>) -> Self {
        Self { now: Some(now), wake: None }
    }
}

#[cfg(any(test, feature = "seam"))]
mod hook {
    use super::At;
    use std::cell::RefCell;

    type Hook = Box<dyn FnMut(At)>;
    thread_local!(static HOOK: RefCell<Option<Hook>> = const { RefCell::new(None) });

    pub fn set(hook: Option<Hook>) {
        HOOK.with(|h| *h.borrow_mut() = hook);
    }

    pub(crate) fn at(a: At) {
        let _ = HOOK.try_with(|h| {
            if let Ok(mut h) = h.try_borrow_mut() {
                if let Some(f) = h.as_mut() {
                    f(a);
                }
            }
        });
    }
}

#[cfg(any(test, feature = "seam"))]
pub use hook::set;
#[cfg(any(test, feature = "seam"))]
pub(crate) use hook::at;

#[cfg(not(any(test, feature = "seam")))]
#[inline(always)]
pub(crate) fn at(_: At) {}

/// A publication mutex observed only on a thread which explicitly installs a test observer.
#[cfg(any(test, feature = "seam"))]
pub struct ObservedMutex<T>(std::sync::Mutex<T>);
#[cfg(any(test, feature = "seam"))]
impl<T> ObservedMutex<T> {
    pub const fn new(value: T) -> Self { Self(std::sync::Mutex::new(value)) }
    pub fn try_lock(&self) -> std::sync::TryLockResult<std::sync::MutexGuard<'_, T>> { self.0.try_lock() }
    pub fn lock(&self) -> std::sync::LockResult<std::sync::MutexGuard<'_, T>> {
        let _ = LOCK_ATTEMPT.try_with(|slot| {
            if let Ok(mut slot) = slot.try_borrow_mut() {
                if let Some(observe) = slot.as_mut() { observe(); }
            }
        });
        self.0.lock()
    }
}
#[cfg(any(test, feature = "seam"))]
impl<T> std::ops::Deref for ObservedMutex<T> {
    type Target = std::sync::Mutex<T>;
    fn deref(&self) -> &Self::Target { &self.0 }
}
#[cfg(any(test, feature = "seam"))]
type LockAttempt = Box<dyn FnMut()>;
#[cfg(any(test, feature = "seam"))]
thread_local! { static LOCK_ATTEMPT: std::cell::RefCell<Option<LockAttempt>> = const { std::cell::RefCell::new(None) }; }
#[cfg(any(test, feature = "seam"))]
pub struct LockObserver(Option<LockAttempt>);
#[cfg(any(test, feature = "seam"))]
pub fn observe_lock_attempts(observer: impl FnMut() + 'static) -> LockObserver {
    LockObserver(LOCK_ATTEMPT.with(|slot| slot.replace(Some(Box::new(observer)))))
}
#[cfg(any(test, feature = "seam"))]
impl Drop for LockObserver { fn drop(&mut self) { LOCK_ATTEMPT.with(|slot| *slot.borrow_mut() = self.0.take()); } }

#[cfg(test)]
mod observer_tests {
    use super::*;
    #[test]
    fn lock_observer_preserves_real_mutex() {
        use std::sync::{Arc, atomic::{AtomicUsize, Ordering}};
        let attempts = Arc::new(AtomicUsize::new(0));
        let observed = attempts.clone();
        let mutex = ObservedMutex::new(3);
        {
            let _observer = observe_lock_attempts(move || { observed.fetch_add(1, Ordering::SeqCst); });
            let mut held = mutex.lock().unwrap();
            *held = 7;
            assert!(matches!(mutex.try_lock(), Err(std::sync::TryLockError::WouldBlock)), "TRY_LOCK_MUST_RESPECT_REAL_OWNER");
        }
        let value = *mutex.try_lock().unwrap();
        assert!(value == 7 && *mutex.lock().unwrap() == 7 && attempts.load(Ordering::SeqCst) == 1,
            "LOCK_OBSERVER_MUST_REPORT_REAL_LOCK");
    }
}

#[cfg(feature = "seam")]
pub fn set_lock_attempts(observer: Option<Box<dyn FnMut()>>) {
    LOCK_ATTEMPT.with(|slot| *slot.borrow_mut() = observer);
}

#[cfg(any(test, feature = "seam"))]
pub(crate) struct ObservedJoin<T>(std::thread::JoinHandle<T>);
#[cfg(any(test, feature = "seam"))]
impl<T> std::ops::Deref for ObservedJoin<T> {
    type Target = std::thread::JoinHandle<T>;
    fn deref(&self) -> &Self::Target { &self.0 }
}
#[cfg(any(test, feature = "seam"))]
impl<T> ObservedJoin<T> {
    pub(crate) fn join(self) -> std::thread::Result<T> {
        at(At::JoinAttempt(!self.0.is_finished()));
        self.0.join()
    }
}
#[cfg(feature = "seam")]
pub(crate) fn worker<T>(handle: std::thread::JoinHandle<T>) -> ObservedJoin<T> { ObservedJoin(handle) }
#[cfg(not(feature = "seam"))]
#[inline(always)]
pub(crate) fn worker<T>(handle: std::thread::JoinHandle<T>) -> std::thread::JoinHandle<T> { handle }

#[cfg(any(test, feature = "seam"))]
pub(crate) struct ObservedFailure(std::sync::OnceLock<String>);
#[cfg(any(test, feature = "seam"))]
impl ObservedFailure {
    pub(crate) fn new() -> Self { Self(std::sync::OnceLock::new()) }
    pub(crate) fn set(&self, value: String) -> Result<(), String> { self.0.set(value) }
    pub(crate) fn get(&self) -> Option<&String> { at(At::FailureRead); self.0.get() }
}

#[cfg(test)]
mod completion_observer_tests {
    use super::*;
    use std::sync::{Arc, atomic::{AtomicUsize, Ordering}};
    #[test]
    fn join_observer_preserves_real_worker_result() {
        let worker = std::thread::spawn(|| 17);
        while !worker.is_finished() { std::thread::yield_now(); }
        let attempts = Arc::new(AtomicUsize::new(0));
        let seen = attempts.clone();
        set(Some(Box::new(move |at| {
            if matches!(at, At::JoinAttempt(_)) { seen.fetch_add(1, Ordering::SeqCst); }
        })));
        let result = ObservedJoin(worker).join().unwrap();
        set(None);
        assert!(result == 17 && attempts.load(Ordering::SeqCst) == 1, "JOIN_OBSERVER_MUST_DELEGATE_REAL_JOIN");
    }
    #[test]
    fn failure_observer_preserves_real_once_cell() {
        let failure = ObservedFailure::new();
        let attempts = Arc::new(AtomicUsize::new(0));
        let seen = attempts.clone();
        set(Some(Box::new(move |at| { if at == At::FailureRead { seen.fetch_add(1, Ordering::SeqCst); } })));
        let empty = failure.get().is_none();
        failure.set("failed".into()).unwrap();
        let value = failure.get().cloned();
        set(None);
        assert!(empty && value.as_deref() == Some("failed") && attempts.load(Ordering::SeqCst) == 2,
            "FAILURE_OBSERVER_MUST_DELEGATE_REAL_CELL");
    }
}
