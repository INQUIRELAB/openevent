//! Internal, std-only finite-task pools shared by whole-file readers.
//!
//! Callers must not run blocking coordinator loops on these workers. Keep callbacks and I/O on the caller with
//! `in_place_scope`, and use the serial path when `in_worker()` is true.
use rayon_core::{ThreadPool, ThreadPoolBuilder};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicPtr, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

const CACHE_LIMIT: usize = 8;

static CAP: AtomicUsize = AtomicUsize::new(0);

pub fn set_threads(n: usize) { CAP.store(n, Ordering::Relaxed); }

pub fn thread_cap() -> usize { CAP.load(Ordering::Relaxed) }

pub fn threads() -> usize {
    let n = std::thread::available_parallelism().map_or(1, usize::from);
    match CAP.load(Ordering::Relaxed) { 0 => n, c => n.min(c) }
}

#[derive(PartialEq, Eq)]
struct Key { workers: usize, affinity: Vec<usize> }
struct Entry { key: Key, pool: Arc<ThreadPool> }
struct CacheState { pid: u32, entries: Mutex<VecDeque<Entry>> }

// States are process-long allocations. In particular, neither the mutex nor a Rayon registry inherited across
// fork is locked or dropped in the child, even if the child exits without asking for another pool.
static STATE: AtomicPtr<CacheState> = AtomicPtr::new(std::ptr::null_mut());

fn state() -> &'static CacheState {
    let pid = std::process::id();
    loop {
        let old = STATE.load(Ordering::Acquire);
        // SAFETY: every published pointer stays allocated forever; pid is immutable and publication is release/acquire.
        if !old.is_null() && unsafe { (*old).pid } == pid {
            // SAFETY: same process-long allocation, and the pid was checked before touching any synchronization.
            return unsafe { &*old };
        }
        let new = Box::into_raw(Box::new(CacheState { pid, entries: Mutex::new(VecDeque::new()) }));
        if STATE.compare_exchange(old, new, Ordering::AcqRel, Ordering::Acquire).is_ok() {
            // SAFETY: this process published the process-long allocation above.
            return unsafe { &*new };
        }
        // SAFETY: a failed exchange did not publish this empty state; no other thread has its address.
        unsafe { drop(Box::from_raw(new)); }
    }
}

#[cfg(target_os = "linux")]
fn affinity() -> Option<Vec<usize>> {
    // The kernel affinity set may exceed libc's fixed cpu_set_t. Grow an aligned word buffer on EINVAL.
    let mut words = vec![0usize; 16];
    loop {
        // SAFETY: words owns size writable bytes with at least cpu_set_t alignment. The syscall only fills bytes.
        let result = unsafe { libc::sched_getaffinity(0, words.len() * std::mem::size_of::<usize>(), words.as_mut_ptr().cast()) };
        if result == 0 { return Some(words); }
        if std::io::Error::last_os_error().raw_os_error() != Some(libc::EINVAL) || words.len() >= 16384 { return None; }
        words.resize(words.len() * 2, 0);
    }
}

#[cfg(not(target_os = "linux"))]
fn affinity() -> Option<Vec<usize>> { Some(Vec::new()) }

/// Whether this caller already occupies a Rayon worker, including a pool not owned by this crate.
pub fn in_worker() -> bool { rayon_core::current_thread_index().is_some() }

/// Build an uncached exact-count pool. Kept separate so creation regression plants retain the same type.
#[doc(hidden)]
pub fn build_pool(workers: usize) -> Option<Arc<ThreadPool>> {
    assert!(workers > 0);
    Some(Arc::new(ThreadPoolBuilder::new().num_threads(workers).thread_name(|i| format!("event-vision-sdk-{i}")).build().expect("start reader workers")))
}

/// Return a process-owned pool with the exact requested count and current Linux caller affinity.
/// No cache lock survives this function. Active scopes retain their own Arc across replacement and eviction.
pub fn pool_for(workers: usize) -> Option<Arc<ThreadPool>> {
    // An unknown Linux affinity cannot safely identify inherited worker placement. The caller must run serially.
    let affinity = affinity()?;
    let key = Key { workers, affinity };
    let state = state();
    {
        let mut entries = state.entries.lock().unwrap();
        if let Some(at) = entries.iter().position(|e| e.key == key) {
            let entry = entries.remove(at).unwrap();
            let pool = entry.pool.clone();
            entries.push_back(entry);
            return Some(pool);
        }
    }
    // Thread startup, racing duplicate disposal and eviction disposal all occur outside the cache mutex.
    let built = build_pool(workers)?;
    let (pool, evicted) = {
        let mut entries = state.entries.lock().unwrap();
        if let Some(entry) = entries.iter().find(|e| e.key == key) {
            (entry.pool.clone(), None)
        } else {
            entries.push_back(Entry { key, pool: built.clone() });
            let evicted = (entries.len() > CACHE_LIMIT).then(|| entries.pop_front()).flatten();
            (built.clone(), evicted)
        }
    };
    drop(evicted);
    Some(pool)
}
