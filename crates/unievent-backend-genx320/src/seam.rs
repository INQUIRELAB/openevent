//! Test seam: a hook run on the polling thread at fixed points, so a test can act between the backend's steps (a
//! request made just as the backend takes the one before). Public only with the `seam` feature, which only the
//! conformance crate enables; without it every point is a no-op.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum At {
    /// The poll has just taken the waiting request, if any, before running it.
    Taken,
    CutoffWait,
    FinalReadWait,
    RestartWait,
    WorkerReleaseWait,
}

#[cfg(feature = "seam")]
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

#[cfg(feature = "seam")]
pub use hook::set;
#[cfg(feature = "seam")]
pub(crate) use hook::at;

#[cfg(not(feature = "seam"))]
#[inline(always)]
pub(crate) fn at(_: At) {}

/// A real ledger mutex whose blocking calls can be observed by conformance fixtures. Nonblocking probes retain
/// `std::sync::Mutex::try_lock` semantics and never announce a blocking attempt.
#[cfg(any(feature = "seam", test))]
pub struct ObservedMutex<T> {
    inner: std::sync::Mutex<T>,
    observer: std::sync::Mutex<Option<std::sync::Arc<dyn Fn() + Send + Sync>>>,
}
#[cfg(any(feature = "seam", test))]
impl<T> ObservedMutex<T> {
    pub fn new(value: T) -> Self { Self { inner: std::sync::Mutex::new(value), observer: std::sync::Mutex::new(None) } }
    pub fn observe_lock(&self, observer: Option<std::sync::Arc<dyn Fn() + Send + Sync>>) {
        *self.observer.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = observer;
    }
    fn notify_lock(&self) {
        let observer = self.observer.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone();
        if let Some(observer) = observer { observer(); }
    }
    pub fn lock(&self) -> std::sync::LockResult<std::sync::MutexGuard<'_, T>> {
        self.notify_lock();
        self.inner.lock()
    }
    pub fn try_lock(&self) -> std::sync::TryLockResult<std::sync::MutexGuard<'_, T>> {
        self.inner.try_lock()
    }
}
#[cfg(any(feature = "seam", test))]
impl<T: Default> Default for ObservedMutex<T> { fn default() -> Self { Self::new(T::default()) } }
#[cfg(any(feature = "seam", test))]
impl<T: std::fmt::Debug> std::fmt::Debug for ObservedMutex<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { self.inner.fmt(f) }
}

#[cfg(test)]
mod mutex_tests {
    use super::ObservedMutex;
    use std::sync::{mpsc, Arc};
    #[test]
    fn observed_mutex_keeps_real_locking_and_nonblocking_probes() {
        let mutex = Arc::new(ObservedMutex::new(7u64));
        *mutex.try_lock().unwrap() = 8;
        let held = mutex.lock().unwrap();
        let (events, seen) = mpsc::channel();
        mutex.observe_lock(Some(Arc::new(move || { let _ = events.send(()); })));
        assert!(matches!(mutex.try_lock(), Err(std::sync::TryLockError::WouldBlock)) && seen.try_recv().is_err(),
            "nonblocking probes must not announce a blocking lock");
        let other = mutex.clone();
        let (done, completed) = mpsc::channel();
        let worker = std::thread::spawn(move || { *other.lock().unwrap() = 9; done.send(()).unwrap(); });
        seen.recv().unwrap();
        let before_release = completed.try_recv().is_ok();
        mutex.observe_lock(None);
        drop(held);
        completed.recv().unwrap();
        worker.join().unwrap();
        assert!(!before_release && *mutex.lock().unwrap() == 9, "observer must preserve the real held mutex and update");
    }
}
