//! Parallel ECF decoding with serial, source-ordered accounting and publication.
use super::*;
#[derive(Default)]
struct Job { raw: Vec<u8>, scratch: ecf::Scratch, chunk: Option<ChunkRef>, expect: u64, last: bool, error: Option<String> }

impl<R: Read + Seek> Hdf5Reader<R> {
    /// Explicit whole-file pipeline; one worker runs the serial reference path. Chunks past the extent are counted as
    /// `decode_all` counts them, and the clock epoch is announced before the first event.
    pub fn decode_all_parallel<S: Sink>(&mut self, sink: &mut S, requested: usize) -> Result<(), H5Error> {
        let workers = parallel::workers(requested);
        if workers == 1 || unievent_parallel::in_worker() { return self.decode_all(sink); }
        let (w,h) = self.geometry.map_or((u32::MAX,u32::MAX), |g| (g.width as u32,g.height as u32));
        let (len,ce) = (self.dataset.len,self.dataset.chunk_elems);
        let mut next = 0;
        let last = last_below(&self.dataset.chunks, len);
        // References/gaps are decided before scheduling. Publish their counters separately, in source order.
        let mut refs = Vec::new();
        for c in self.dataset.chunks.clone() {
            if c.start >= len { self.count_past_extent(&c); continue; }
            if c.start % ce != 0 || c.start < next { refs.push((c,0,0,true)); continue; }
            let expect = ce.min(len-c.start);
            let gap = c.start-next;
            next = c.start+expect;
            refs.push((c,expect,gap,false));
        }
        let mut counters = self.counters;
        let mut announced = false;
        let mut previous = i64::MIN;
        sink.reserve_events(self.event_bound());
        let mut refs = refs.into_iter();
        // Metadata is retained in the job; workers see only private raw bytes and scratch.
        #[derive(Default)]
        struct Task { job: Job, gap: u64, bad_ref: bool }
        #[cfg(test)]
        let trace = parallel::test_trace::current();
        parallel::ordered(workers,
            |task: &mut Task| {
                let Some((c,expect,gap,bad_ref)) = refs.next() else { return false; };
                task.gap=gap; task.bad_ref=bad_ref;
                task.job.chunk=Some(c); task.job.expect=expect; task.job.last=Some(c.start)==last;
                task.job.error = if bad_ref { None } else { h5::to_len(c.size as u64).and_then(|n| self.file.src.at_into(c.addr,n,&mut task.job.raw)).err().map(|e|e.to_string()) };
                true
            }, || (),
            |_, task| -> Result<u64,String> {
                if task.bad_ref { return Ok(0); }
                let job=&mut task.job;
                if let Some(e)=&job.error { return Err(e.clone()); }
                #[cfg(test)]
                if let Some(trace) = &trace {
                    trace.task_entry(if job.chunk.unwrap().filter_mask & 1 == 1 { "raw-filter" } else { "ECF" });
                }
                if job.chunk.unwrap().filter_mask & 1 == 1 { job.scratch.raw(&job.raw); }
                else { job.scratch.decode(&job.raw).map_err(|e|e.0.to_string())?; }
                deliverable(job.scratch.len() as u64, job.expect, ce, job.chunk.unwrap().filter_mask & 1 == 1, job.last)
            },
            |task,result| {
                counters.chunks += 1;
                if task.bad_ref { counters.bad_chunk_refs += 1; return; }
                if task.gap > 0 { counters.bad_chunks += 1; counters.lost_events += task.gap; }
                let job=&task.job;
                match result {
                    Ok(n) => {
                        announce(&mut announced, job.scratch.first_t(n as usize), sink);
                        let (g,p)=job.scratch.emit(n as usize,(job.chunk.unwrap().filter_mask & 1 == 1).then_some(job.raw.as_slice()),w,h,sink, &mut previous, &mut counters.cd_time_regressions);
                        counters.out_of_geometry += g; counters.polarity_not_binary += p; counters.events += n;
                        if n < job.expect { counters.short_chunks += 1; counters.short_events += job.expect - n; }
                    }
                    Err(_) => { counters.bad_chunks += 1; counters.lost_events += job.expect; }
                }
            });
        if next < len { counters.bad_chunks += 1; counters.lost_events += len-next; }
        self.counters=counters;
        self.announced=announced;
        Ok(())
    }
}

#[cfg(all(test, workspace_tests))]
#[path = "whole_tests.rs"]
mod tests;
