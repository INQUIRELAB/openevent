//! Bounded round-robin pipeline: at most one job per lane, committed in source order.
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::mpsc::{channel, Sender};
use std::sync::Mutex;

pub(crate) fn workers(requested: usize) -> usize {
    requested.clamp(1, 4).min(unievent_parallel::threads())
}

pub(crate) fn ordered<J: Default + Send, O: Send, C: Send>(
    workers: usize,
    mut fill: impl FnMut(&mut J) -> bool,
    init: impl Fn() -> C + Sync,
    decode: impl Fn(&mut C, &mut J) -> O + Sync,
    mut emit: impl FnMut(&J, O),
) {
    if workers == 1 || unievent_parallel::in_worker() {
        let mut context = init();
        let mut job = J::default();
        while fill(&mut job) { let result = decode(&mut context, &mut job); emit(&job, result); }
        return;
    }
    let Some(pool) = unievent_parallel::pool_for(workers) else {
        let mut context = init();
        let mut job = J::default();
        while fill(&mut job) { let result = decode(&mut context, &mut job); emit(&job, result); }
        return;
    };
    // Contexts and jobs belong to this invocation and retain their original lane. Only one task
    // from a lane can be live; pool workers never wait for a lane refill or result capacity.
    let contexts: Vec<Mutex<Option<C>>> = (0..workers).map(|_| Mutex::new(None)).collect();
    #[cfg(test)]
    let trace = test_trace::current();
    pool.in_place_scope(|scope| {
        let submit = |lane: usize, mut job: J, done: Sender<(J, std::thread::Result<O>)>| {
            let (context, init, decode) = (&contexts[lane], &init, &decode);
            #[cfg(test)]
            let trace = trace.clone();
            scope.spawn(move |_| {
                let mut context = context.lock().unwrap();
                // Initialization must complete with a result even if it panics, or the caller
                // could wait forever. A panicked codec is discarded before unlocking its slot.
                let result = catch_unwind(AssertUnwindSafe(|| {
                    let context = context.get_or_insert_with(|| {
                        #[cfg(test)]
                        if let Some(trace) = &trace { trace.context_init(); }
                        init()
                    });
                    decode(context, &mut job)
                }));
                if result.is_err() { *context = None; }
                drop(context);
                // On caller cancellation the receivers are dropped before the scope joins.
                // An unbounded, fallible send lets every borrowed job finish and return.
                let _ = done.send((job, result));
            });
        };
        let mut lanes = Vec::new();
        for lane in 0..workers {
            let (done, results) = channel();
            let mut job = J::default();
            let sender = if fill(&mut job) { submit(lane, job, done.clone()); Some(done) } else { None };
            lanes.push((sender, results));
        }
        while lanes.iter().any(|(tx, _)| tx.is_some()) {
            // Receiving by lane, never completion order, also preserves empty/bad packet boundaries.
            for (lane, (tx, rx)) in lanes.iter_mut().enumerate() {
                if tx.is_none() { continue; }
                let (mut job, result) = rx.recv().unwrap();
                let result = result.unwrap_or_else(|panic| resume_unwind(panic));
                emit(&job, result);
                if fill(&mut job) { submit(lane, job, tx.as_ref().unwrap().clone()); }
                else { *tx = None; }
            }
        }
    });
}

// The coordinator explicitly carries its observation into worker closures. Other tests' caller TLS
// stays empty, and production builds contain neither the trace nor the participation barrier.
#[cfg(test)]
pub(crate) mod test_trace {
    use std::cell::RefCell;
    use std::collections::HashSet;
    use std::sync::{Arc, Barrier, Mutex};
    use std::thread::{self, ThreadId};

    thread_local! {
        static CURRENT: RefCell<Option<Arc<Trace>>> = const { RefCell::new(None) };
    }
    static SEEN: Mutex<Option<HashSet<ThreadId>>> = Mutex::new(None);

    #[derive(Clone, Debug, Default)]
    pub(crate) struct Snapshot {
        pub first_seen: Vec<ThreadId>,
        pub contexts: HashSet<ThreadId>,
        pub tasks: Vec<(&'static str, ThreadId)>,
    }

    pub(crate) struct Trace {
        state: Mutex<Snapshot>,
        init_barrier: Barrier,
    }

    impl Trace {
        pub(crate) fn new(workers: usize) -> Arc<Self> {
            Arc::new(Self { state: Mutex::new(Snapshot::default()), init_barrier: Barrier::new(workers) })
        }
        pub(crate) fn context_init(&self) {
            let id = thread::current().id();
            let first = SEEN.lock().unwrap().get_or_insert_with(HashSet::new).insert(id);
            let mut state = self.state.lock().unwrap();
            if first { state.first_seen.push(id); }
            state.contexts.insert(id);
            drop(state);
            self.init_barrier.wait();
        }
        pub(crate) fn task_entry(&self, phase: &'static str) {
            self.state.lock().unwrap().tasks.push((phase, thread::current().id()));
        }
        pub(crate) fn snapshot(&self) -> Snapshot { self.state.lock().unwrap().clone() }
    }

    pub(crate) fn current() -> Option<Arc<Trace>> { CURRENT.with(|slot| slot.borrow().clone()) }

    pub(crate) fn with_trace<T>(trace: Arc<Trace>, f: impl FnOnce() -> T) -> T {
        struct Reset(Option<Arc<Trace>>);
        impl Drop for Reset {
            fn drop(&mut self) { CURRENT.with(|slot| *slot.borrow_mut() = self.0.take()); }
        }
        let _reset = Reset(CURRENT.with(|slot| slot.replace(Some(trace))));
        f()
    }
}
