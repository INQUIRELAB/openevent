//! Cuts a stream of decode chunks into the slices a caller asked for: native chunks, `n` events, or time windows.
//! Pure Rust (no Python objects), so it is tested without an interpreter. A slice is a list of [`Piece`]s, which are
//! views of chunks; it is one piece, and so zero copy, unless it spans a chunk boundary.

use crate::buf::{stitch, ChunkData, Layout, Piece, Vecs};
use std::collections::VecDeque;
use std::sync::Arc;

#[derive(Clone, Copy, Debug)]
pub struct Plan {
    pub delta_t: Option<i64>,
    pub n_events: Option<usize>,
    pub start_ts: Option<i64>,
    pub skip_empty: bool,
    pub max_gap_windows: u64,
    pub max_pending_events: usize,
    pub trim: bool,
}

impl Default for Plan {
    fn default() -> Self {
        Plan { delta_t: None, n_events: None, start_ts: None, skip_empty: true, max_gap_windows: 1_000_000, max_pending_events: 8_000_000, trim: false }
    }
}

#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub struct SliceStats {
    pub out_of_order: u64,
    pub skipped_windows: u64,
}

pub struct Slice {
    pub pieces: Vec<Piece>,
    pub len: usize,
    pub split: bool,
    /// The window `[t0, t1)` of a time slice.
    pub window: Option<(i64, i64)>,
}

impl Slice {
    /// One piece for the whole slice, stitching when it spans chunks. An empty slice is an empty chunk.
    pub fn into_piece(self, layout: Layout, geometry: (u16, u16)) -> Piece {
        if self.pieces.is_empty() {
            return Piece::whole(Arc::new(Vecs::new(layout, 0).seal(true, geometry)));
        }
        stitch(&self.pieces, layout, geometry)
    }
}

pub struct Slicer {
    plan: Plan,
    pending: VecDeque<Piece>,
    pending_len: usize,
    win: Option<(i128, i128)>,
    scanned_pieces: usize,
    scanned_events: usize,
    pub stats: SliceStats,
}

fn window(w: (i128, i128)) -> (i64, i64) {
    (w.0.clamp(i64::MIN as i128, i64::MAX as i128) as i64,
     w.1.clamp(i64::MIN as i128, i64::MAX as i128) as i64)
}

impl Slicer {
    pub fn new(plan: Plan) -> Result<Slicer, String> {
        if plan.delta_t.is_some_and(|d| d <= 0) {
            return Err("delta_t must be a positive number of microseconds".into());
        }
        if plan.n_events == Some(0) {
            return Err("n_events must be positive".into());
        }
        if plan.max_pending_events == 0 {
            return Err("max_pending_events must be positive".into());
        }
        Ok(Slicer { plan, scanned_pieces: 0, scanned_events: 0, pending: VecDeque::new(), pending_len: 0, win: None, stats: SliceStats::default() })
    }

    pub fn push(&mut self, c: ChunkData) {
        if c.len() == 0 {
            return;
        }
        self.pending_len += c.len();
        self.pending.push_back(Piece::whole(Arc::new(c)));
    }

    pub fn pending(&self) -> usize {
        self.pending_len
    }

    /// The next slice, or `None` when it needs more data (or, with `eof`, when nothing is left).
    pub fn next(&mut self, eof: bool) -> Option<Slice> {
        match (self.plan.delta_t, self.plan.n_events) {
            (None, None) => {
                let p = self.pending.pop_front()?;
                self.pending_len -= p.len;
                Some(Slice { len: p.len, pieces: vec![p], window: None, split: false })
            }
            (None, Some(n)) => {
                if self.pending_len >= n {
                    Some(self.take(n, None))
                } else if eof && self.pending_len > 0 {
                    let all = self.pending_len;
                    Some(self.take(all, None))
                } else {
                    None
                }
            }
            (Some(dt), cap) => self.by_time(dt, cap, eof),
        }
    }

    /// Everything still pending, for a live stream that stops waiting for a window to close.
    pub fn flush(&mut self) -> Option<Slice> {
        if self.pending_len == 0 {
            return None;
        }
        let all = self.pending_len;
        let win = self.win.map(window);
        let mut s = self.take(all, win);
        s.split = true;
        Some(s)
    }

    fn trim_before(&mut self, origin: i64) {
        while let Some(p) = self.pending.front_mut() {
            let c = p.data.first_at_or_after(p.off, p.off + p.len, origin) - p.off;
            self.pending_len -= c;
            if c < p.len {
                p.off += c;
                p.len -= c;
                return;
            }
            self.pending.pop_front();
        }
    }

    fn take(&mut self, n: usize, window: Option<(i64, i64)>) -> Slice {
        self.scanned_pieces = 0;
        self.scanned_events = 0;
        let mut pieces = Vec::new();
        let mut left = n;
        while left > 0 {
            let Some(p) = self.pending.pop_front() else { break };
            if p.len <= left {
                left -= p.len;
                self.pending_len -= p.len;
                pieces.push(p);
            } else {
                let head = Piece { data: p.data.clone(), off: p.off, len: left };
                self.pending.push_front(Piece { data: p.data, off: p.off + left, len: p.len - left });
                self.pending_len -= left;
                pieces.push(head);
                left = 0;
            }
        }
        if let Some((ws, _)) = window {
            for p in &pieces {
                let c = p.data.first_at_or_after(p.off, p.off + p.len, ws) - p.off;
                // events of a mono chunk before the window start sit at its front; a non-mono chunk is scanned
                self.stats.out_of_order += if p.data.mono { c as u64 } else { count_before(p, ws) };
            }
        }
        Slice { len: n - left, pieces, window, split: false }
    }

    fn by_time(&mut self, dt: i64, cap: Option<usize>, eof: bool) -> Option<Slice> {
        let dt = dt as i128;
        loop {
            if self.plan.trim && self.win.is_none() {
                self.trim_before(self.plan.start_ts.unwrap_or(i64::MIN));
            }
            if self.pending_len == 0 {
                return None;
            }
            let first = self.pending[0].first_t() as i128;
            let (ws, we) = *self.win.get_or_insert_with(|| {
                let origin = self.plan.start_ts.unwrap_or(0) as i128;
                let ws = if self.plan.start_ts.is_some() && (first < origin || !self.plan.skip_empty) { origin }
                         else { origin + (first - origin).div_euclid(dt) * dt };
                (ws, ws + dt)
            });
            if first >= we {
                let gap = (first - ws).div_euclid(dt).max(1);
                if self.plan.skip_empty || gap > self.plan.max_gap_windows as i128 {
                    if !self.plan.skip_empty {
                        self.stats.skipped_windows = self.stats.skipped_windows.saturating_add(gap.min(u64::MAX as i128) as u64);
                    }
                    let start = ws + gap * dt;
                    self.win = Some((start, start + dt));
                    continue;
                }
                self.win = Some((we, we + dt));
                return Some(Slice { pieces: Vec::new(), len: 0, window: Some(window((ws, we))), split: false });
            }
            let limit = cap.unwrap_or(self.plan.max_pending_events);
            let mut count = self.scanned_events;
            let mut closed = false;
            for index in self.scanned_pieces..self.pending.len() {
                let p = &self.pending[index];
                let hi = p.off + p.len;
                // An upper boundary past MAX includes MAX; it is never saturated back onto its event.
                let end = if we > i64::MAX as i128 || (p.data.mono && (p.last_t() as i128) < we) {
                    hi
                } else {
                    p.data.first_at_or_after(p.off, hi, we as i64)
                };
                count += end - p.off;
                closed = end < hi;
                if closed || count >= limit { break; }
                self.scanned_pieces = index + 1;
                self.scanned_events = count;
            }
            if closed || count >= limit || eof {
                let split = count >= limit && !(closed && count == limit);
                let n = count.min(limit);
                let mut s = self.take(n, Some(window((ws, we))));
                s.split = split;
                if !split { self.win = Some((we, we + dt)); }
                return Some(s);
            }
            return None;
        }
    }

}

fn count_before(p: &Piece, bound: i64) -> u64 {
    (p.off..p.off + p.len).filter(|&i| p.data.t_at(i) < bound).count() as u64
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::buf::Rec;

    fn chunk(ts: &[i64]) -> ChunkData {
        let mut v = Vecs::new(Layout::Aos, ts.len());
        if let Vecs::Aos(a) = &mut v {
            a.extend(ts.iter().map(|&t| Rec { x: 1, y: 2, p: 1, pad: 0, t }));
        }
        let mono = ts.windows(2).all(|w| w[0] <= w[1]);
        v.seal(mono, (8, 8))
    }

    fn drain(s: &mut Slicer, chunks: Vec<Vec<i64>>) -> Vec<(Option<(i64, i64)>, Vec<i64>)> {
        let mut out = Vec::new();
        let n = chunks.len();
        for (k, c) in chunks.into_iter().enumerate() {
            s.push(chunk(&c));
            while let Some(sl) = s.next(k + 1 == n) {
                let w = sl.window;
                let p = sl.into_piece(Layout::Aos, (8, 8));
                out.push((w, (p.off..p.off + p.len).map(|i| p.data.t_at(i)).collect()));
            }
        }
        out
    }

    #[test]
    fn count_slices_span_chunks_and_keep_order() {
        let mut s = Slicer::new(Plan { n_events: Some(4), ..Plan::default() }).unwrap();
        let r = drain(&mut s, vec![vec![0, 1, 2], vec![3, 4, 5], vec![6, 7, 8]]);
        let flat: Vec<Vec<i64>> = r.into_iter().map(|x| x.1).collect();
        assert_eq!(flat, vec![vec![0, 1, 2, 3], vec![4, 5, 6, 7], vec![8]]);
    }

    #[test]
    fn time_windows_close_at_the_first_later_event() {
        let mut s = Slicer::new(Plan { delta_t: Some(10), ..Plan::default() }).unwrap();
        let r = drain(&mut s, vec![vec![1, 5, 9, 10, 12], vec![19, 20, 41]]);
        assert_eq!(r[0], (Some((0, 10)), vec![1, 5, 9]));
        assert_eq!(r[1], (Some((10, 20)), vec![10, 12, 19]));
        assert_eq!(r[2], (Some((20, 30)), vec![20]));
        assert_eq!(r[3], (Some((40, 50)), vec![41]));
        assert_eq!(r.len(), 4);
    }

    #[test]
    fn empty_windows_are_yielded_when_asked() {
        let mut s = Slicer::new(Plan { delta_t: Some(10), skip_empty: false, ..Plan::default() }).unwrap();
        let r = drain(&mut s, vec![vec![1, 35]]);
        let w: Vec<_> = r.iter().map(|x| (x.0.unwrap(), x.1.len())).collect();
        assert_eq!(w, vec![((0, 10), 1), ((10, 20), 0), ((20, 30), 0), ((30, 40), 1)]);
    }

    #[test]
    fn a_late_event_stays_in_the_window_current_at_its_position() {
        let mut s = Slicer::new(Plan { delta_t: Some(10), ..Plan::default() }).unwrap();
        let r = drain(&mut s, vec![vec![1, 12, 3, 14, 25]]);
        // 3 arrives after the event at 12 closed window 0
        assert_eq!(r[0].1, vec![1]);
        assert_eq!(r[1].1, vec![12, 3, 14]);
        assert_eq!(s.stats.out_of_order, 1);
    }

    #[test]
    fn count_cap_splits_a_window() {
        let mut s = Slicer::new(Plan { delta_t: Some(100), n_events: Some(3), ..Plan::default() }).unwrap();
        let r = drain(&mut s, vec![vec![1, 2, 3, 4, 5, 6, 7], vec![120]]);
        let l: Vec<_> = r.iter().map(|x| x.1.clone()).collect();
        assert_eq!(l, vec![vec![1, 2, 3], vec![4, 5, 6], vec![7], vec![120]]);
    }

    #[test]
    fn empty_windows_start_at_start_ts() {
        let mut s = Slicer::new(Plan { delta_t: Some(10), start_ts: Some(0), skip_empty: false, ..Plan::default() }).unwrap();
        let r = drain(&mut s, vec![vec![35, 36]]);
        let w: Vec<_> = r.iter().map(|x| (x.0.unwrap(), x.1.len())).collect();
        assert_eq!(w, vec![((0, 10), 0), ((10, 20), 0), ((20, 30), 0), ((30, 40), 2)]);
    }

    #[test]
    fn start_ts_aligns_windows() {
        let mut s = Slicer::new(Plan { delta_t: Some(10), start_ts: Some(3), ..Plan::default() }).unwrap();
        let r = drain(&mut s, vec![vec![3, 12, 13, 14]]);
        assert_eq!(r[0].0, Some((3, 13)));
        assert_eq!(r[0].1, vec![3, 12]);
        assert_eq!(r[1].1, vec![13, 14]);
    }

    #[test]
    fn extreme_alignment_and_terminal_event() {
        for (start, ts) in [
            (Some(i64::MIN), vec![0, 1, i64::MAX]),
            (None, vec![i64::MIN, i64::MIN + 1, i64::MAX]),
            (Some(i64::MAX - 1), vec![i64::MAX - 1, i64::MAX]),
        ] {
            let mut s = Slicer::new(Plan { delta_t: Some(10), start_ts: start, ..Plan::default() }).unwrap();
            let out = drain(&mut s, vec![ts.clone()]);
            assert_eq!(out.into_iter().flat_map(|r| r.1).collect::<Vec<_>>(), ts);
            assert_eq!(s.pending(), 0);
        }
    }

    #[test]
    fn retained_chunks_are_scanned_once_until_the_budget() {
        let mut s = Slicer::new(Plan { delta_t: Some(100), max_pending_events: 1000, ..Plan::default() }).unwrap();
        for n in 1..100 {
            s.push(chunk(&[1; 10]));
            assert!(s.next(false).is_none());
            assert_eq!(s.scanned_pieces, n);
            assert_eq!(s.scanned_events, n * 10);
        }
        s.push(chunk(&[1; 10]));
        let out = s.next(false).unwrap();
        assert_eq!(out.len, 1000);
        assert!(out.split);
        assert_eq!(s.pending(), 0);
    }
}

pub fn micros(v: Option<&pyo3::Bound<'_, pyo3::PyAny>>, name: &str) -> pyo3::PyResult<Option<i64>> {
    use pyo3::prelude::*;
    let Some(v) = v.filter(|v| !v.is_none()) else { return Ok(None) };
    if v.is_instance_of::<pyo3::types::PyFloat>() {
        return Err(pyo3::exceptions::PyTypeError::new_err(format!("{name} is a whole number of microseconds ({name}=10_000 is 10 ms), not the float {}", v.str()?)));
    }
    v.extract::<i64>().map(Some)
}
