//! Bounded Python signal polling inside detached native loops.
use pyo3::prelude::*;
use std::cell::{Cell, RefCell};
use std::time::{Duration, Instant};

struct Interrupted(PyErr);

thread_local! {
    static LAST_CHECK: RefCell<Option<Instant>> = const { RefCell::new(None) };
    static ACTIVE: Cell<usize> = const { Cell::new(0) };
}

#[cfg(any(test, feature = "test-seams"))]
pub fn reset_poll_clock() { LAST_CHECK.with(|last| *last.borrow_mut() = None); }

/// Call at least every bounded block of work. Native workers may call this too;
/// CPython delivers the signal when the main Python thread polls.
pub fn checkpoint() {
    if !ACTIVE.with(|depth| depth.get() > 0) { return; }
    let due = LAST_CHECK.with(|last| {
        let mut last = last.borrow_mut();
        if last.is_some_and(|at| {
            #[cfg(feature = "test-seams")]
            let age = crate::test_control::elapsed(at);
            #[cfg(not(feature = "test-seams"))]
            let age = at.elapsed();
            age < Duration::from_millis(100)
        }) {
            false
        } else {
            *last = Some(Instant::now());
            true
        }
    });
    if due {
        #[cfg(feature = "test-seams")]
        crate::test_control::checkpoint("signals.poll");
        let pid = std::process::id();
        if let Err(error) = Python::attach(|py| py.check_signals()) {
            std::panic::resume_unwind(Box::new(Interrupted(error)));
        }
        if std::process::id() != pid {
            split();
        }
    }
}

pub fn split_error() -> PyErr {
    pyo3::exceptions::PyRuntimeError::new_err("a signal handler forked during this read; the read stays with the parent, so read again in the child")
}

pub fn split() -> ! {
    std::panic::resume_unwind(Box::new(Interrupted(split_error())))
}

pub fn same_process(pid: u32) -> PyResult<()> {
    if std::process::id() == pid { Ok(()) } else { Err(split_error()) }
}

#[cfg(test)]
pub fn is_split(payload: &(dyn std::any::Any + Send)) -> bool {
    payload.downcast_ref::<Interrupted>().is_some()
}

/// Translate only our private interruption payload; every other panic retains
/// its normal unwind behavior.
pub fn run<T>(f: impl FnOnce() -> T) -> PyResult<T> {
    struct Guard;
    impl Drop for Guard {
        fn drop(&mut self) { ACTIVE.with(|depth| depth.set(depth.get() - 1)); }
    }
    ACTIVE.with(|depth| depth.set(depth.get() + 1));
    let _guard = Guard;
    #[cfg(feature = "test-seams")]
    let f = || {
        crate::test_control::checkpoint("signals.enter");
        f()
    };
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        Ok(value) => Ok(value),
        Err(payload) => match payload.downcast::<Interrupted>() {
            Ok(interrupted) => Err(interrupted.0),
            Err(payload) => std::panic::resume_unwind(payload),
        },
    }
}
