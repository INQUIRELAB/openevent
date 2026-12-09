//! Sparse voxel accumulation with bounded worker counts.
//!
//! Workers gather the in-geometry time extent and row counts, then partition rows
//! into bands. Each band processes its events in input order and either accumulates
//! a local dense grid or sorts cell/value records stably. Band outputs are merged
//! into C-order indices before applying the same normalization as the dense path.
//! This preserves the dense path's per-cell floating-point addition order.
//!
//! Flattened cell indices are `u32`. The builder accepts at most `u32::MAX`
//! total cells; a shape with exactly `2^32` cells is also rejected.

use super::*;

#[cfg(test)]
#[path = "sparse_worker_tests.rs"]
mod worker_tests;

/// Maximum requested worker count used by [`represent_voxel_sparse`], currently 16.
///
/// The request is clamped to at least one. Short inputs and a small number of
/// sensor rows can reduce the number of active workers. The limit is independent
/// of hardware CPU count.
pub const MAX_THREADS: usize = 16;

/// Owned sparse voxel tensor with C-order flat indices and parallel `f32` values.
///
/// [`represent_voxel_sparse`] returns strictly ascending unique indices, each below
/// the product of `shape`, and equally long index/value vectors. Cells whose
/// accumulated value is exactly zero are omitted before normalization. Normalization
/// can produce explicit stored zeros, so [`Self::nnz`] counts stored entries.
///
/// Shapes are `[2, bins, H, W]` for split polarity and `[bins, H, W]` otherwise.
/// The public fields permit malformed tensors without validation; conversion methods
/// document their behavior for those inputs. The default contains three empty
/// vectors and has no voxel shape suitable for [`Self::coords`].
///
/// ```
/// use unievent_repr::SparseTensor;
/// let sparse = SparseTensor {
///     shape: vec![1, 1, 2],
///     indices: vec![1],
///     values: vec![3.0],
/// };
/// assert_eq!(sparse.nnz(), 1);
/// assert_eq!(sparse.coords(1).unwrap(), [0, 0, 0, 1]);
/// assert_eq!(sparse.to_dense().data, [0.0, 3.0]);
/// ```
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SparseTensor {
    /// Dense dimension lengths in C order, normally three or four voxel dimensions.
    pub shape: Vec<usize>,
    /// Flat dense cell indices, strictly ascending for builder-produced tensors.
    pub indices: Vec<u32>,
    /// Owned values paired with `indices`; normalization may leave explicit zeros.
    pub values: Vec<f32>,
}

impl SparseTensor {
    /// Return the number of stored indices without allocating.
    ///
    /// Includes explicit zero values and does not inspect `values`. For a manually
    /// constructed tensor, unequal index/value lengths are not detected.
    pub fn nnz(&self) -> usize {
        self.indices.len()
    }

    /// Convert to dense, returning an empty default tensor for malformed public fields.
    /// Use [`Self::try_to_dense`] to receive the validation error. Valid builder output
    /// always converts exactly. This compatibility wrapper also serves language bindings.
    pub fn to_dense(&self) -> Tensor {
        self.try_to_dense().unwrap_or_default()
    }

    /// Validate public fields and convert to dense. No partial result is returned on error.
    pub fn try_to_dense(&self) -> Result<Tensor, ReprError> {
        let mut out = Tensor::default();
        self.to_dense_into(&mut out)?;
        Ok(out)
    }

    /// Validate shape, lengths and indices before replacing the output. Duplicate
    /// indices retain the last value, as before. Allocation failure is an input error.
    pub fn to_dense_into(&self, out: &mut Tensor) -> Result<(), ReprError> {
        let n = self.cell_count()?;
        if self.indices.len() != self.values.len() || self.indices.iter().any(|&i| i as usize >= n) {
            return Err(ReprError::BadInput("invalid sparse indices or value lengths".into()));
        }
        out.data.try_reserve_exact(n.saturating_sub(out.data.len()))
            .map_err(|_| ReprError::BadInput("sparse shape exceeds available capacity".into()))?;
        out.shape.clone_from(&self.shape);
        out.data.clear();
        out.data.resize(n, 0.0);
        for (&i, &v) in self.indices.iter().zip(&self.values) { out.data[i as usize] = v; }
        Ok(())
    }

    fn cell_count(&self) -> Result<usize, ReprError> {
        if !(3..=4).contains(&self.shape.len()) {
            return Err(ReprError::BadInput("sparse shape must have three or four dimensions".into()));
        }
        self.shape.iter().try_fold(1usize, |n, &v| n.checked_mul(v))
            .ok_or_else(|| ReprError::BadInput("sparse shape overflows".into()))
    }

    /// Decode an in-bounds flat index into `[channel, bin, y, x]`.
    /// Rejects empty or zero shapes, overflowing products, and indices outside the shape.
    pub fn coords(&self, flat: u32) -> Result<[usize; 4], ReprError> {
        let n = self.cell_count()?;
        if flat as usize >= n { return Err(ReprError::BadInput("sparse coordinate outside shape".into())); }
        let (w, h) = (self.shape[self.shape.len() - 1], self.shape[self.shape.len() - 2]);
        let bins = self.shape[self.shape.len() - 3];
        let f = flat as usize;
        let (plane, rem) = (f / (w * h), f % (w * h));
        Ok([plane / bins, plane % bins, rem / w, rem % w])
    }
}

/// Build an owned sparse voxel tensor and event report from borrowed event columns.
///
/// For the same input and configuration, densification matches [`represent`] with
/// [`Repr::Voxel`] cell for cell, including floating-point bits and event counts.
/// Each cell receives contributions in input order, even with unsorted timestamps.
/// Zero accumulated cells are omitted before normalization; normalization can leave
/// explicit stored zeros. Empty inputs return the configured shape and no entries.
///
/// `threads` is clamped to `1..=MAX_THREADS` and limited further to
/// `event_count / 4096 + 1`; the number of row bands can reduce concurrency again.
/// Zero requests one worker. The builder borrows its inputs only during the call,
/// reuses cached workers for finite scoped tasks, and allocates output, row counts, records or band-local
/// grids, and sorting/merge scratch storage. Dense band storage may be used for
/// well-filled bands, so memory use is not bounded by the returned entry count.
/// A phase with at most one task runs on the caller, as do calls originating on
/// a pool worker and calls whose worker affinity cannot be identified.
///
/// # Errors
///
/// Returns [`ReprError::BadInput`] for unequal event-column lengths and
/// [`ReprError::BadParam`] for zero bins, a window with `t1 <= t0`, or more than
/// `u32::MAX` total cells. In particular, exactly `2^32` cells are rejected.
/// Geometry and time exclusions are counted in the report.
///
/// # Panics
///
/// Worker creation failures and worker panics propagate to the caller. Arithmetic
/// or vector-capacity limits can panic; the per-worker row histogram uses `u32`
/// counters, which can overflow if a single worker sees more than `u32::MAX`
/// in-geometry events on one row.
///
/// ```
/// use unievent_core::Geometry;
/// use unievent_repr::{represent_voxel_sparse, VoxelCfg};
/// use unievent_stream::EventBatch;
/// let mut events = EventBatch::new(Geometry::new(2, 1));
/// events.push(1, 0, 1, 10);
/// let (sparse, report) = represent_voxel_sparse(&events.as_slice(), &VoxelCfg::default(), 2).unwrap();
/// assert_eq!(sparse.shape, [5, 1, 2]);
/// assert_eq!(sparse.nnz(), 1);
/// assert_eq!(sparse.coords(sparse.indices[0]).unwrap(), [0, 0, 0, 1]);
/// assert_eq!(report.used, 1);
/// ```
pub fn represent_voxel_sparse(ev: &EventSlice, cfg: &VoxelCfg, threads: usize) -> Result<(SparseTensor, ReprReport), ReprError> {
    let n = ev.t.len();
    if ev.x.len() != n || ev.y.len() != n || ev.p.len() != n {
        return Err(ReprError::BadInput(format!("column lengths x={} y={} t={} p={}", ev.x.len(), ev.y.len(), n, ev.p.len())));
    }
    VoxelPlan::check(cfg)?;
    let bins = cfg.bins as usize;
    let (w, h) = (ev.geometry.width as usize, ev.geometry.height as usize);
    let chans = VoxelPlan::channels(cfg);
    let planes = chans * bins;
    let total = planes as u128 * (w * h) as u128;
    if total > u32::MAX as u128 {
        return Err(ReprError::BadParam("sparse voxel: more than 2^32 cells"));
    }
    let shape: Vec<usize> = if chans == 2 { vec![2, bins, h, w] } else { vec![bins, h, w] };
    let threads = threads.clamp(1, MAX_THREADS).min(n / 4096 + 1);
    let on_worker = unievent_parallel::in_worker();

    // 1. span, row histogram, out-of-geometry count, in parallel over event chunks.
    struct Pre {
        lo: i64,
        hi: i64,
        rows: Vec<u32>,
        oog: u64,
    }
    let chunk = n.div_ceil(threads).max(1);
    #[cfg(test)]
    let trace = worker_tests::current();
    let pre_tasks = n.div_ceil(chunk);
    let pre_task = |k: usize| {
        #[cfg(test)]
        worker_tests::enter(&trace, worker_tests::Phase::Extent, k, ((k + 1) * chunk).min(n) - k * chunk);
        let mut p = Pre { lo: i64::MAX, hi: i64::MIN, rows: vec![0; h], oog: 0 };
        for i in k * chunk..((k + 1) * chunk).min(n) {
            let (x, y) = (ev.x[i] as usize, ev.y[i] as usize);
            if x >= w || y >= h {
                p.oog += 1;
                continue;
            }
            p.rows[y] += 1;
            p.lo = p.lo.min(ev.t[i]);
            p.hi = p.hi.max(ev.t[i]);
        }
        p
    };
    let pre_pool = if pre_tasks > 1 && !on_worker { unievent_parallel::pool_for(pre_tasks) } else { None };
    let pre: Vec<Pre> = if let Some(pool) = pre_pool {
        let mut slots: Vec<Option<Pre>> = (0..pre_tasks).map(|_| None).collect();
        pool.in_place_scope(|scope| {
            for (k, slot) in slots.iter_mut().enumerate() {
                let task = &pre_task;
                scope.spawn(move |_| *slot = Some(task(k)));
            }
        });
        slots.into_iter().map(|slot| slot.expect("extent task completed")).collect()
    } else {
        (0..pre_tasks).map(pre_task).collect()
    };
    let (mut lo, mut hi, mut oog) = (i64::MAX, i64::MIN, 0u64);
    let mut rows = vec![0u64; h];
    for p in &pre {
        lo = lo.min(p.lo);
        hi = hi.max(p.hi);
        oog += p.oog;
        for (a, &b) in rows.iter_mut().zip(&p.rows) {
            *a += b as u64;
        }
    }
    let span = if lo > hi { (0, 0) } else { (lo, hi) };
    let plan = VoxelPlan::new(ev, cfg, Some(span))?;

    let plane_cells = (w * h).max(1) as u64;

    // 2. bands of rows with about equal event counts.
    let in_geom: u64 = rows.iter().sum();
    let nb = threads.min(h.max(1));
    let mut bands: Vec<(usize, usize)> = Vec::new();
    let (mut start, mut acc) = (0usize, 0u64);
    for (y, &c) in rows.iter().enumerate() {
        acc += c;
        // close band k when the running count reaches (k+1)/nb of the total
        if bands.len() + 1 < nb && acc * nb as u64 >= in_geom * (bands.len() as u64 + 1) && acc > 0 {
            bands.push((start, y + 1));
            start = y + 1;
        }
    }
    if start < h {
        bands.push((start, h));
    }

    // 3. one worker per band.
    struct Band {
        idx: Vec<u32>,
        val: Vec<f32>,
        used: u64,
        outside: u64,
    }
    let (plan, rows) = (&plan, &rows);
    #[cfg(test)]
    let trace = worker_tests::current();
    let band_task = |band: usize| {
        let (y_lo, y_hi) = bands[band];
        #[cfg(test)]
        worker_tests::enter(&trace, worker_tests::Phase::Bands, y_lo, y_hi - y_lo);
        let band_cells = ((y_hi - y_lo) * w).max(1) as u64;
        let band_base = (y_lo * w) as u64;
        let (mut used, mut outside) = (0u64, 0u64);
        // at most (events in the band) x (cells per event) records: allocate once, no regrowth
        let cap = rows[y_lo..y_hi].iter().sum::<u64>() as usize * if plan.cfg.interp == Interp::Bilinear { 2 } else { 1 };
        // Well-filled band (>= 1/16 of its cells receive records, e.g. 5 bilinear bins): add straight into a
        // band-local grid of all planes and scan it once (it is 1/threads of the dense grid, so it stays in
        // cache). Otherwise (the usual voxel: records are sparse): stable radix sort of the records.
        let direct = cap as u64 * 16 >= planes as u64 * band_cells;
        let use_f32 = plan.cfg.interp == Interp::Nearest && n <= EXACT_F32;
        let mut grid32: Vec<f32> = if direct && use_f32 { vec![0f32; (planes as u64 * band_cells) as usize] } else { Vec::new() };
        let mut grid64: Vec<f64> = if direct && !use_f32 { vec![0f64; (planes as u64 * band_cells) as usize] } else { Vec::new() };
        let mut recs: Vec<u64> = Vec::with_capacity(if direct { 0 } else { cap });
        for i in 0..n {
            let y = ev.y[i] as usize;
            if y < y_lo || y >= y_hi {
                continue;
            }
            let x = ev.x[i] as usize;
            if x >= w {
                continue;
            }
            let t = ev.t[i];
            if !in_window(&plan.cfg.window, t) {
                outside += 1;
                continue;
            }
            let c = plan.contrib(x, y, t, ev.p[i]);
            let local = (c.pixel - y_lo * w) as u64;
            for j in 0..c.n {
                if direct {
                    let at = (c.plane[j] as u64 * band_cells + local) as usize;
                    if use_f32 {
                        grid32[at] += c.val[j];
                    } else {
                        grid64[at] += c.val[j] as f64;
                    }
                } else {
                    recs.push((c.plane[j] as u64 * band_cells + local) << 32 | c.val[j].to_bits() as u64);
                }
            }
            used += 1;
        }
        let (mut idx, mut val): (Vec<u32>, Vec<f32>) = (Vec::new(), Vec::new());
        if direct && use_f32 {
            for p in 0..planes {
                let plane_base = p as u64 * plane_cells + band_base;
                let cells = &grid32[(p as u64 * band_cells) as usize..((p as u64 + 1) * band_cells) as usize];
                for (local, &v) in cells.iter().enumerate() {
                    if v != 0.0 {
                        idx.push((plane_base + local as u64) as u32);
                        val.push(v);
                    }
                }
            }
        } else if direct {
            for p in 0..planes {
                let plane_base = p as u64 * plane_cells + band_base;
                let cells = &grid64[(p as u64 * band_cells) as usize..((p as u64 + 1) * band_cells) as usize];
                for (local, &v) in cells.iter().enumerate() {
                    let v = v as f32;
                    if v != 0.0 {
                        idx.push((plane_base + local as u64) as u32);
                        val.push(v);
                    }
                }
            }
        } else {
            let key_bits = (32 - ((planes as u64 * band_cells).saturating_sub(1) as u32).leading_zeros()).max(1);
            let recs = radix_sort_by_key(recs, key_bits);
            idx.reserve(recs.len());
            val.reserve(recs.len());
            let mut i = 0;
            while i < recs.len() {
                let key = (recs[i] >> 32) as u32;
                let acc = if use_f32 {
                    let mut s = 0.0f32;
                    while i < recs.len() && (recs[i] >> 32) as u32 == key {
                        s += f32::from_bits(recs[i] as u32);
                        i += 1;
                    }
                    s
                } else {
                    let mut s = 0.0f64;
                    while i < recs.len() && (recs[i] >> 32) as u32 == key {
                        s += f32::from_bits(recs[i] as u32) as f64;
                        i += 1;
                    }
                    s as f32
                };
                if acc != 0.0 {
                    let (p, local) = (key as u64 / band_cells, key as u64 % band_cells);
                    idx.push((p * plane_cells + band_base + local) as u32);
                    val.push(acc);
                }
            }
        }
        Band { idx, val, used, outside }
    };
    let band_pool = if bands.len() > 1 && !on_worker { unievent_parallel::pool_for(bands.len()) } else { None };
    let results: Vec<Band> = if let Some(pool) = band_pool {
        let mut slots: Vec<Option<Band>> = (0..bands.len()).map(|_| None).collect();
        pool.in_place_scope(|scope| {
            for (band, slot) in slots.iter_mut().enumerate() {
                let task = &band_task;
                scope.spawn(move |_| *slot = Some(task(band)));
            }
        });
        slots.into_iter().map(|slot| slot.expect("band task completed")).collect()
    } else {
        (0..bands.len()).map(band_task).collect()
    };
    let report = ReprReport {
        used: results.iter().map(|b| b.used).sum(),
        out_of_geometry: oog,
        outside_window: results.iter().map(|b| b.outside).sum(),
    };

    // 4. interleave the band lists plane by plane into one sorted list.
    let mut out = if results.len() == 1 {
        let b = results.into_iter().next().unwrap();
        SparseTensor { shape, indices: b.idx, values: b.val }
    } else {
        // seg[b][p] = start of plane p in band b's list
        let seg: Vec<Vec<usize>> = results
            .iter()
            .map(|b| (0..=planes).map(|p| b.idx.partition_point(|&k| (k as u64) < p as u64 * plane_cells)).collect())
            .collect();
        let nnz: usize = results.iter().map(|b| b.idx.len()).sum();
        let mut off = vec![0usize; planes + 1];
        for p in 0..planes {
            off[p + 1] = off[p] + seg.iter().map(|s| s[p + 1] - s[p]).sum::<usize>();
        }
        let (mut indices, mut values) = (vec![0u32; nnz], vec![0f32; nnz]);
        // contiguous plane groups of about equal size, one per worker
        let groups = threads.min(planes);
        let mut cuts = vec![0usize];
        for g in 1..groups {
            let target = nnz * g / groups;
            let p = off.partition_point(|&o| o < target).min(planes);
            cuts.push(p.max(*cuts.last().unwrap()));
        }
        cuts.push(planes);
        #[cfg(test)]
        let trace = worker_tests::current();
        let merge_task = |g: usize, gi: &mut [u32], gv: &mut [f32]| {
            #[cfg(test)]
            worker_tests::enter(&trace, worker_tests::Phase::Merge, g, gi.len());
            let (p0, p1) = (cuts[g], cuts[g + 1]);
            let mut o = 0;
            for p in p0..p1 {
                for (b, band) in results.iter().enumerate() {
                    let (a, e) = (seg[b][p], seg[b][p + 1]);
                    gi[o..o + e - a].copy_from_slice(&band.idx[a..e]);
                    gv[o..o + e - a].copy_from_slice(&band.val[a..e]);
                    o += e - a;
                }
            }
        };
        // Each finite task owns disjoint output slices; plane groups stay in C order.
        let mut jobs = Vec::with_capacity(groups);
        let (mut ri, mut rv) = (&mut indices[..], &mut values[..]);
        for g in 0..groups {
            let len = off[cuts[g + 1]] - off[cuts[g]];
            let (gi, rest_i) = std::mem::take(&mut ri).split_at_mut(len);
            let (gv, rest_v) = std::mem::take(&mut rv).split_at_mut(len);
            (ri, rv) = (rest_i, rest_v);
            jobs.push((g, gi, gv));
        }
        let merge_pool = if groups > 1 && !on_worker { unievent_parallel::pool_for(groups) } else { None };
        if let Some(pool) = merge_pool {
            pool.in_place_scope(|scope| {
                for (g, gi, gv) in jobs {
                    let task = &merge_task;
                    scope.spawn(move |_| task(g, gi, gv));
                }
            });
        } else {
            for (g, gi, gv) in jobs { merge_task(g, gi, gv); }
        }
        SparseTensor { shape, indices, values }
    };

    sparse_normalize(&mut out.values, cfg.normalize);
    Ok((out, report))
}

/// Stable LSD radix sort of `key << 32 | payload` words by the key (high half), `key_bits` significant bits.
fn radix_sort_by_key(mut a: Vec<u64>, key_bits: u32) -> Vec<u64> {
    const D: u32 = 11;
    if a.len() < 2 {
        return a;
    }
    let mut b = vec![0u64; a.len()];
    let mut shift = 0;
    while shift < key_bits {
        let mut count = [0usize; 1 << D];
        for &v in &a {
            count[((v >> (32 + shift)) & ((1 << D) - 1)) as usize] += 1;
        }
        if count.iter().any(|&c| c == a.len()) {
            shift += D;
            continue; // every record has the same digit: this pass would not move anything
        }
        let mut sum = 0;
        for c in count.iter_mut() {
            let n = *c;
            *c = sum;
            sum += n;
        }
        for &v in &a {
            let d = ((v >> (32 + shift)) & ((1 << D) - 1)) as usize;
            b[count[d]] = v;
            count[d] += 1;
        }
        std::mem::swap(&mut a, &mut b);
        shift += D;
    }
    a
}

/// [`normalize`] on the stored cells only. Zero cells are 0 in the dense grid and stay 0 under all three rules, and
/// the sums run over the stored cells in flat-index order, the order in which the dense pass meets the nonzeros.
fn sparse_normalize(v: &mut [f32], n: Normalize) {
    normalize(v, n)
}
