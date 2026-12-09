//! Explicit acceptance-test controls. This module is absent from production wheels.
use pyo3::prelude::*;
use std::cell::RefCell;
use std::sync::{Arc, Condvar, Mutex};
use std::sync::mpsc::{Receiver, RecvTimeoutError};
use std::time::{Duration, Instant};

// This acceptance module runs only in CPython test wheels. PyO3 hides this
// non-limited-API query when compiling abi3, but CPython exports the observer.
// It must not acquire the GIL merely to observe whether the caller owns it.
#[cfg(not(windows))]
unsafe extern "C" {
    fn PyGILState_Check() -> std::ffi::c_int;
}

#[cfg(windows)]
static GIL_STATE_CHECK: std::sync::OnceLock<unsafe extern "C" fn() -> std::ffi::c_int> = std::sync::OnceLock::new();

#[cfg(windows)]
#[allow(non_snake_case)]
unsafe fn PyGILState_Check() -> std::ffi::c_int {
    unsafe { GIL_STATE_CHECK.get().expect("test_control::register resolves PyGILState_Check")() }
}

#[cfg(windows)]
fn resolve_gil_state_check(py: Python<'_>) -> PyResult<()> {
    let handle: usize = py.import("sys")?.getattr("dllhandle")?.extract()?;
    let f = unsafe { windows_sys::Win32::System::LibraryLoader::GetProcAddress(handle as _, c"PyGILState_Check".as_ptr().cast()) }
        .ok_or_else(|| pyo3::exceptions::PyRuntimeError::new_err("the interpreter DLL does not export PyGILState_Check"))?;
    let _ = GIL_STATE_CHECK.set(unsafe { std::mem::transmute::<unsafe extern "system" fn() -> isize, unsafe extern "C" fn() -> std::ffi::c_int>(f) });
    Ok(())
}

#[derive(Default)]
struct State {
    hits: usize,
    waiting: bool,
    gil_held: bool,
    released: bool,
    cancelled: bool,
    values: Vec<u64>,
    elapsed_us: Option<u64>,
}

pub struct Probe {
    point: String,
    block_at: usize,
    state: Mutex<State>,
    changed: Condvar,
}

impl Probe {
    pub fn checkpoint(&self, point: &str) {
        if self.point != point { return; }
        // Observe the calling operation before the acceptance handshake releases
        // anything. A held-GIL mutation must fail semantically, not strand the
        // Python releaser until the child-process containment deadline.
        let entered_with_gil = unsafe { PyGILState_Check() != 0 };
        let block = {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            state.hits += 1;
            state.gil_held |= entered_with_gil;
            let block = self.block_at != 0 && state.hits == self.block_at;
            if block {
                state.waiting = true;
                self.changed.notify_all();
            }
            block
        };
        if !block { return; }
        let wait = || {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            while !state.released && !state.cancelled {
                state = self.changed.wait(state).unwrap_or_else(|e| e.into_inner());
            }
        };
        if entered_with_gil {
            // Test-only cleanup aid. The recorded state remains forbidden even
            // when this release lets the Python handshake finish.
            Python::attach(|py| py.detach(wait));
        } else {
            wait();
        }
    }

    pub fn pace(&self, due: Duration) -> bool {
        if self.point != "live.pace" { return false; }
        self.state.lock().unwrap_or_else(|e| e.into_inner()).values.push(due.as_micros() as u64);
        true
    }
}

thread_local! {
    static ACTIVE: RefCell<Option<Arc<Probe>>> = const { RefCell::new(None) };
}

pub fn capture() -> Option<Arc<Probe>> { ACTIVE.with(|p| p.borrow().clone()) }
/// The frame count a test armed at `point` (`live.vanish`): the next replay's device fails there.
pub fn fault(point: &str) -> Option<usize> { capture().filter(|p| p.point == point).map(|p| p.block_at) }
pub fn checkpoint(point: &str) {
    if let Some(p) = capture() { p.checkpoint(point); }
}
pub fn elapsed(start: Instant) -> Duration {
    match capture().and_then(|p| p.state.lock().unwrap_or_else(|e| e.into_inner()).elapsed_us) {
        Some(age) => Duration::from_micros(age),
        None => start.elapsed(),
    }
}

pub fn receive<T>(rx: &Receiver<T>, duration: Duration) -> Result<T, RecvTimeoutError> {
    if let Some(p) = capture().filter(|p| p.point == "prefetch.wait") {
        let first = {
            let mut state = p.state.lock().unwrap_or_else(|e| e.into_inner());
            state.values.push(duration.as_micros() as u64);
            state.hits == 0
        };
        if first {
            p.checkpoint("prefetch.wait");
            return Err(RecvTimeoutError::Timeout);
        }
    }
    rx.recv_timeout(duration)
}

#[pyclass(name = "_TestControl", frozen)]
pub struct Control { probe: Arc<Probe> }

#[pymethods]
impl Control {
    fn set_elapsed_us(&self, age: u64) {
        self.probe.state.lock().unwrap_or_else(|e| e.into_inner()).elapsed_us = Some(age);
    }
    fn wait(&self, py: Python<'_>) -> bool {
        py.detach(|| {
            let mut state = self.probe.state.lock().unwrap_or_else(|e| e.into_inner());
            while !state.waiting && !state.cancelled {
                state = self.probe.changed.wait(state).unwrap_or_else(|e| e.into_inner());
            }
            state.waiting
        })
    }
    fn release(&self) {
        self.probe.state.lock().unwrap_or_else(|e| e.into_inner()).released = true;
        self.probe.changed.notify_all();
    }
    fn cancel(&self) {
        self.probe.state.lock().unwrap_or_else(|e| e.into_inner()).cancelled = true;
        self.probe.changed.notify_all();
    }
    #[getter]
    fn hits(&self) -> usize { self.probe.state.lock().unwrap_or_else(|e| e.into_inner()).hits }
    #[getter]
    fn gil_held(&self) -> bool { self.probe.state.lock().unwrap_or_else(|e| e.into_inner()).gil_held }
    #[getter]
    fn values(&self) -> Vec<u64> { self.probe.state.lock().unwrap_or_else(|e| e.into_inner()).values.clone() }
}

#[pyfunction]
#[pyo3(signature = (point, block_at=1))]
fn _test_arm(point: String, block_at: usize) -> Control {
    let state = State { elapsed_us: Some(100_000), ..State::default() };
    let probe = Arc::new(Probe { point, block_at, state: Mutex::new(state), changed: Condvar::new() });
    ACTIVE.with(|p| *p.borrow_mut() = Some(probe.clone()));
    Control { probe }
}

#[pyfunction]
fn _test_clear() { ACTIVE.with(|p| *p.borrow_mut() = None); }

#[pyfunction]
fn _test_refuse_seal(refused: bool) { crate::buf::SEAL_REFUSED.set(refused); }

#[pyfunction]
fn _test_reset_poll_clock() { crate::signals::reset_poll_clock(); }

#[pyfunction]
fn _test_signal_checkpoint(py: Python<'_>) -> PyResult<()> {
    py.detach(|| crate::signals::run(crate::signals::checkpoint))
}

#[pyfunction]
fn _test_checkpoint_gil(py: Python<'_>, detached: bool) {
    if detached {
        py.detach(|| checkpoint("test.gil"));
    } else {
        checkpoint("test.gil");
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    #[cfg(windows)]
    resolve_gil_state_check(m.py())?;
    m.add_function(wrap_pyfunction!(_test_arm, m)?)?;
    m.add_function(wrap_pyfunction!(_test_clear, m)?)?;
    m.add_function(wrap_pyfunction!(_test_refuse_seal, m)?)?;
    m.add_function(wrap_pyfunction!(_test_reset_poll_clock, m)?)?;
    m.add_function(wrap_pyfunction!(_test_signal_checkpoint, m)?)?;
    m.add_function(wrap_pyfunction!(_test_checkpoint_gil, m)?)?;
    Ok(())
}
