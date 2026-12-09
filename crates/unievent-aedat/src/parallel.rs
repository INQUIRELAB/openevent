//! Bounded pipeline: two-packet tasks go to free workers and publish in source order.
//! One further full batch can wait while all workers are occupied.
use std::collections::VecDeque;
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::mpsc::channel;
use std::sync::Mutex;

/// Most threads one traversal starts.
pub(crate) const MAX_WORKERS: usize = 64;

/// Packets in one finite task; the flight budget includes one additional ready batch.
const DEPTH: usize = 2;

/// One thread per core this process may run on (its affinity mask on Linux), at most [`MAX_WORKERS`].
pub(crate) fn available() -> usize {
    #[cfg(test)]
    AVAILABLE_QUERIES.with(|n| n.set(n.get() + 1));
    unievent_parallel::threads().min(MAX_WORKERS)
}

/// Results that arrive in any order, released in sequence order from 0.
pub(crate) struct Reorder<T> {
    next: usize,
    early: VecDeque<Option<T>>,
}

impl<T> Reorder<T> {
    pub(crate) fn new() -> Self {
        Self { next: 0, early: VecDeque::new() }
    }

    /// Holds result `seq`, one not released or held yet.
    pub(crate) fn put(&mut self, seq: usize, item: T) {
        let at = seq - self.next;
        if self.early.len() <= at {
            self.early.resize_with(at + 1, || None);
        }
        self.early[at] = Some(item);
    }

    /// The next result in sequence order, once it is held.
    pub(crate) fn pop(&mut self) -> Option<T> {
        let item = self.early.front_mut()?.take()?;
        self.early.pop_front();
        self.next += 1;
        Some(item)
    }

    /// Results released so far.
    pub(crate) fn released(&self) -> usize {
        self.next
    }
}

pub(crate) fn ordered<J: Default + Send, O: Send, C: Send>(
    workers: usize,
    mut fill: impl FnMut(&mut J) -> bool,
    init: impl Fn() -> C + Sync,
    decode: impl Fn(&mut C, &mut J) -> O + Sync,
    mut emit: impl FnMut(&mut J, O),
) {
    if workers == 1 || unievent_parallel::in_worker() {
        let mut context = init();
        let mut job = J::default();
        while fill(&mut job) { let result = decode(&mut context, &mut job); emit(&mut job, result); }
        return;
    }
    let flight = (workers + 1) * DEPTH;
    let Some(pool) = unievent_parallel::pool_for(workers) else {
        let mut context = init();
        let mut job = J::default();
        while fill(&mut job) { let result = decode(&mut context, &mut job); emit(&mut job, result); }
        return;
    };
    let contexts: Vec<Mutex<Option<C>>> = (0..workers).map(|_| Mutex::new(None)).collect();
    let (done, results) = channel::<Vec<(usize, J, std::thread::Result<O>)>>();
    pool.in_place_scope(|scope| {
        let (mut sent, mut filling) = (0usize, true);
        let mut spare: Vec<J> = Vec::new();
        let mut order = Reorder::new();
        loop {
            // Capacity is counted in packets, including completed packets awaiting publication.
            // Refill only after a two-packet slot opens; the final batch may contain one packet.
            while filling && flight - (sent - order.released()) >= DEPTH {
                let mut batch = Vec::with_capacity(DEPTH);
                for _ in 0..DEPTH {
                    let mut job = spare.pop().unwrap_or_default();
                    if !fill(&mut job) { filling = false; spare.push(job); break; }
                    batch.push((sent, job));
                    sent += 1;
                }
                if batch.is_empty() { break; }
                let (done, contexts, pool, init, decode) = (done.clone(), &contexts, &pool, &init, &decode);
                scope.spawn(move |_| {
                    let index = pool.current_thread_index().expect("task on selected pool");
                    let mut context = contexts[index].lock().unwrap();
                    let mut completed = Vec::with_capacity(batch.len());
                    for (seq, mut job) in batch {
                        let result = catch_unwind(AssertUnwindSafe(|| {
                            let context = context.get_or_insert_with(init);
                            decode(context, &mut job)
                        }));
                        let panicked = result.is_err();
                        if panicked { *context = None; }
                        completed.push((seq, job, result));
                        // Do not delay a panic with another decode. Scope joining still protects lent rows.
                        if panicked { break; }
                    }
                    drop(context);
                    let _ = done.send(completed);
                });
            }
            if order.released() == sent { break; }
            let (mut job, result) = loop {
                if let Some(r) = order.pop() { break r; }
                for (seq, job, result) in results.recv().unwrap() {
                    // Preserve arrival-time panic propagation; ordinary errors inside O remain source ordered.
                    order.put(seq, (job, result.unwrap_or_else(|panic| resume_unwind(panic))));
                }
            };
            emit(&mut job, result);
            spare.push(job);
        }
    });
}

#[cfg(test)]
thread_local! { static AVAILABLE_QUERIES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) }; }
#[cfg(test)]
pub(crate) fn take_available_queries() -> usize { AVAILABLE_QUERIES.with(|n| n.replace(0)) }
