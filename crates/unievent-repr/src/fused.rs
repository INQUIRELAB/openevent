use crate::{count_block, filled, round_into, surface_block, surface_channels, surface_finish, voxel, voxel_block, voxel_shape, normalize, Polarity, Repr, ReprError, ReprReport, Tensor, TimeWindow, VoxelPlan};
use unievent_core::{CdSpare, ClockEpoch, Excluded, Geometry, Sink, SpareRows, Timestamp};
use unievent_stream::{EventBatch, EventSlice};

const STAGE: usize = 4096;
const ROOM: usize = 2 * STAGE + 32;

/// Storage a [`ReprSink`] works in, kept by the caller between files so a repeated build touches no fresh memory.
#[derive(Debug, Default)]
pub struct ReprScratch {
    x: Vec<u16>,
    y: Vec<u16>,
    p: Vec<u8>,
    t: Vec<Timestamp>,
    last: Vec<i64>,
    at_min: Vec<bool>,
    acc: Vec<f64>,
    kept: Option<EventBatch>,
}

enum Plan {
    Count,
    Surface { ch: usize, t_max: i64 },
    Voxel(VoxelPlan),
    Keep,
}

/// A representation built while a reader decodes: the same tensor and report as [`crate::represent_into`] over the
/// reader's events, in one pass. A voxel grid over all timestamps needs the time span first, so it keeps the events in
/// the scratch and bins them at [`ReprSink::finish`]. Triggers, OTHERS words and clock epochs are counted, not used.
pub struct ReprSink<'a> {
    repr: Repr,
    geometry: Geometry,
    out: &'a mut Tensor,
    kept: Option<&'a mut EventBatch>,
    last: &'a mut Vec<i64>,
    at_min: &'a mut Vec<bool>,
    acc: &'a mut Vec<f64>,
    plan: Plan,
    report: ReprReport,
    excluded: Excluded,
    n: usize,
    px: *mut u16,
    py: *mut u16,
    pp: *mut u8,
    pt: *mut Timestamp,
}

// SAFETY: the pointers point into the scratch the sink borrows exclusively.
unsafe impl Send for ReprSink<'_> {}

impl<'a> ReprSink<'a> {
    /// A sink for `repr` over events of `geometry`, writing `out` and working in `scratch`.
    pub fn new(repr: &Repr, geometry: Geometry, out: &'a mut Tensor, scratch: &'a mut ReprScratch) -> Result<Self, ReprError> {
        Self::make(repr, geometry, None, out, scratch)
    }

    /// [`ReprSink::new`] for a voxel grid over all timestamps whose span, `[min t, max t]` of the in-geometry events
    /// (`(0, 0)` when there are none), is already known: it bins while the reader decodes and keeps no events.
    pub fn with_span(repr: &Repr, geometry: Geometry, span: (i64, i64), out: &'a mut Tensor, scratch: &'a mut ReprScratch) -> Result<Self, ReprError> {
        Self::make(repr, geometry, Some(span), out, scratch)
    }

    fn make(repr: &Repr, geometry: Geometry, span: Option<(i64, i64)>, out: &'a mut Tensor, scratch: &'a mut ReprScratch) -> Result<Self, ReprError> {
        let (w, h) = (geometry.width as usize, geometry.height as usize);
        let empty = EventSlice { x: &[], y: &[], t: &[], p: &[], geometry };
        let plan = match repr {
            Repr::EventCount(c) => {
                crate::check_window(&c.window)?;
                out.reset(&if c.polarity == Polarity::Split { vec![2, h, w] } else { vec![h, w] })?;
                Plan::Count
            }
            Repr::TimeSurface(c) => {
                let ch = surface_channels(c)?;
                scratch.last.clear();
                if scratch.last.capacity() < ch * w * h {
                    scratch.last = filled(ch * w * h, i64::MIN)?;
                } else {
                    scratch.last.resize(ch * w * h, i64::MIN);
                }
                scratch.at_min.clear();
                if scratch.at_min.capacity() < ch * w * h {
                    scratch.at_min = filled(ch * w * h, false)?;
                } else {
                    scratch.at_min.resize(ch * w * h, false);
                }
                Plan::Surface { ch, t_max: i64::MIN }
            }
            Repr::Voxel(c) if matches!(c.window, TimeWindow::Range { .. }) || span.is_some() => {
                voxel_shape(c, (w, h), out)?;
                Plan::Voxel(VoxelPlan::new(&empty, c, span)?)
            }
            Repr::Voxel(c) => {
                VoxelPlan::check(c)?;
                let kept = scratch.kept.get_or_insert_with(|| EventBatch::new(geometry));
                kept.reset(geometry);
                Plan::Keep
            }
        };
        room(&mut scratch.x);
        room(&mut scratch.y);
        room(&mut scratch.p);
        room(&mut scratch.t);
        let (px, py, pp, pt) = (scratch.x.as_mut_ptr(), scratch.y.as_mut_ptr(), scratch.p.as_mut_ptr(), scratch.t.as_mut_ptr());
        scratch.acc.clear();
        if matches!(plan, Plan::Count | Plan::Voxel(_)) {
            if scratch.acc.capacity() < out.data.len() {
                scratch.acc = filled(out.data.len(), 0f64)?;
            } else {
                scratch.acc.resize(out.data.len(), 0.0);
            }
        }
        let kept = if matches!(plan, Plan::Keep) { scratch.kept.as_mut() } else { None };
        Ok(Self { repr: *repr, geometry, out, kept, last: &mut scratch.last, at_min: &mut scratch.at_min, acc: &mut scratch.acc, plan, report: ReprReport::default(), excluded: Excluded::default(), n: 0, px, py, pp, pt })
    }

    /// The triggers, OTHERS words and clock epochs received and not used.
    pub fn excluded(&self) -> Excluded {
        self.excluded
    }

    #[inline(never)]
    fn drain(&mut self) {
        let n = core::mem::take(&mut self.n);
        if n == 0 {
            return;
        }
        // SAFETY: rows below n of each staging column were written in full; the columns hold ROOM rows.
        let ev = unsafe {
            EventSlice {
                x: core::slice::from_raw_parts(self.px, n),
                y: core::slice::from_raw_parts(self.py, n),
                t: core::slice::from_raw_parts(self.pt, n),
                p: core::slice::from_raw_parts(self.pp, n),
                geometry: self.geometry,
            }
        };
        self.feed(&ev);
    }

    #[inline]
    fn feed(&mut self, ev: &EventSlice) {
        match (&mut self.plan, &self.repr) {
            (Plan::Count, Repr::EventCount(c)) => count_block(ev, c, self.acc, &mut self.report),
            (Plan::Surface { ch, t_max }, Repr::TimeSurface(c)) => surface_block(ev, c, *ch, self.last, self.at_min, t_max, &mut self.report),
            (Plan::Voxel(plan), Repr::Voxel(c)) => voxel_block(ev, c, plan, self.acc, &mut self.report),
            (Plan::Keep, _) => {
                if let Some(k) = self.kept.as_deref_mut() {
                    let mut s = unievent_stream::SoaSink::new(k);
                    s.cd_columns(ev.x, ev.y, ev.p, ev.t);
                }
            }
            _ => unreachable!("plan made from this request"),
        }
    }

    /// The tensor is complete: its report, as [`crate::represent_into`] gives it.
    pub fn finish(mut self) -> Result<ReprReport, ReprError> {
        self.drain();
        let (w, h) = (self.geometry.width as usize, self.geometry.height as usize);
        match (&self.plan, &self.repr) {
            (Plan::Surface { ch, t_max }, Repr::TimeSurface(c)) => surface_finish(c, *ch, (w, h), self.last, self.at_min, *t_max, self.out)?,
            (Plan::Count, _) => round_into(self.acc, &mut self.out.data),
            (Plan::Voxel(_), Repr::Voxel(c)) => {
                round_into(self.acc, &mut self.out.data);
                normalize(&mut self.out.data, c.normalize)
            }
            (Plan::Keep, Repr::Voxel(c)) => {
                let k = self.kept.as_deref().expect("kept events");
                return voxel(&k.as_slice(), c, self.out);
            }
            _ => {}
        }
        Ok(self.report)
    }

    #[inline(always)]
    fn put(&mut self, x: u16, y: u16, p: u8, t: Timestamp) {
        let n = self.n;
        // SAFETY: n < ROOM between calls (a call that reaches STAGE drains).
        unsafe {
            self.px.add(n).write(x);
            self.py.add(n).write(y);
            self.pp.add(n).write(p);
            self.pt.add(n).write(t);
        }
        self.n = n + 1;
    }
}

fn room<T: Default + Clone>(v: &mut Vec<T>) {
    if v.len() < ROOM {
        v.resize(ROOM, T::default());
    }
}

impl SpareRows for ReprSink<'_> {
    unsafe fn rows_pushed(&mut self, k: usize) {
        self.n += k;
        if self.n >= STAGE {
            self.drain();
        }
    }
}

impl Sink for ReprSink<'_> {
    #[inline(always)]
    fn cd_vector(&mut self, x0: u16, y: u16, p: u8, t: Timestamp, mut mask: u32) {
        while mask != 0 {
            self.put(x0.wrapping_add(mask.trailing_zeros() as u16), y, p, t);
            mask &= mask - 1;
        }
        if self.n >= STAGE {
            self.drain();
        }
    }
    #[inline(always)]
    fn cd(&mut self, x: u16, y: u16, p: u8, t: Timestamp) {
        self.put(x, y, p, t);
        if self.n >= STAGE {
            self.drain();
        }
    }
    fn cd_columns(&mut self, xs: &[u16], ys: &[u16], ps: &[u8], ts: &[Timestamp]) {
        unievent_core::sink::same_len(xs, ys, ps, ts);
        self.drain();
        let geometry = self.geometry;
        self.feed(&EventSlice { x: xs, y: ys, t: ts, p: ps, geometry });
    }
    #[inline(always)]
    fn cd_spare(&mut self, k: usize) -> Option<CdSpare<'_>> {
        if ROOM - self.n < STAGE {
            self.drain();
        }
        let (n, room) = (self.n, (ROOM - self.n).min(k));
        let (px, py, pp, pt) = (self.px, self.py, self.pp, self.pt);
        // SAFETY: rows n..n + room lie inside the ROOM-row staging columns, which only this sink writes.
        Some(unsafe { CdSpare::new(px.add(n), py.add(n), pp.add(n), pt.add(n), room, self) })
    }
    fn trigger(&mut self, _: Timestamp, _: u8, _: bool) {
        self.excluded.triggers += 1;
    }
    fn others(&mut self, _: Timestamp, _: u16, _: u32) {
        self.excluded.others += 1;
    }
    fn clock_epoch(&mut self, _: ClockEpoch, _: Timestamp) {
        self.excluded.epochs += 1;
    }
    fn flush(&mut self) {}
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{represent, Decay, EventCountCfg, Interp, Normalize, TimeRef, TimeSurfaceCfg, VoxelCfg};

    fn requests(t0: i64, t1: i64) -> Vec<Repr> {
        let half = TimeWindow::Range { t0: (3 * t0 + t1) / 4, t1: (t0 + 3 * t1) / 4 };
        let mut v = Vec::new();
        for p in [Polarity::Split, Polarity::Signed, Polarity::Merged] {
            for w in [TimeWindow::All, half] {
                v.push(Repr::EventCount(EventCountCfg { polarity: p, window: w }));
                for interp in [Interp::Bilinear, Interp::Nearest] {
                    for normalize in [Normalize::None, Normalize::MeanStdNonZero, Normalize::MaxAbs] {
                        v.push(Repr::Voxel(VoxelCfg { bins: 7, interp, polarity: p, normalize, window: w }));
                    }
                }
            }
        }
        for p in [Polarity::Split, Polarity::Merged, Polarity::Signed] {
            for decay in [Decay::Exponential, Decay::Linear] {
                for t_ref in [TimeRef::LastEvent, TimeRef::At((t0 + t1) / 2)] {
                    v.push(Repr::TimeSurface(TimeSurfaceCfg { tau_us: 5_000.0, t_ref, decay, polarity: p, window: half }));
                }
            }
        }
        v
    }

    fn drive(sink: &mut ReprSink, reference: &mut EventBatch, seed: u64) {
        let mut s = seed;
        let mut rnd = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        for _ in 0..4000 {
            let r = rnd();
            let (x, y, p, t) = ((r % 70) as u16, ((r >> 8) % 50) as u16, ((r >> 16) & 1) as u8, ((r >> 20) % 100_000) as i64);
            match (r >> 40) % 5 {
                0 => {
                    let mask = (rnd() as u32) | (r as u32 & 1);
                    sink.cd_vector(x, y, p, t, mask);
                    for b in 0..32 {
                        if mask >> b & 1 == 1 {
                            reference.push(x.wrapping_add(b), y, p, t);
                        }
                    }
                }
                1 => {
                    let n = (r >> 44) as usize % 600;
                    let cols: Vec<(u16, u16, u8, i64)> = (0..n).map(|i| ((x + i as u16) % 70, y, p, t + i as i64)).collect();
                    let (xs, ys, ps, ts): (Vec<u16>, Vec<u16>, Vec<u8>, Vec<i64>) =
                        (cols.iter().map(|c| c.0).collect(), cols.iter().map(|c| c.1).collect(), cols.iter().map(|c| c.2).collect(), cols.iter().map(|c| c.3).collect());
                    sink.cd_columns(&xs, &ys, &ps, &ts);
                    for c in cols {
                        reference.push(c.0, c.1, c.2, c.3);
                    }
                }
                2 => {
                    let want = (r >> 44) as usize % 9000;
                    let mut sp = sink.cd_spare(want).expect("a staging sink lends rows");
                    let k = sp.room().min(want);
                    for i in 0..k {
                        sp.push((x + i as u16) % 64, y, p, t - i as i64);
                        reference.push((x + i as u16) % 64, y, p, t - i as i64);
                    }
                }
                3 => sink.trigger(t, 0, true),
                _ => {
                    sink.cd(x, y, p, t);
                    reference.push(x, y, p, t);
                }
            }
        }
    }

    #[test]
    fn a_sink_fed_during_decode_equals_represent_over_the_same_events() {
        let geometry = Geometry::new(64, 48);
        let mut scratch = ReprScratch::default();
        let mut out = Tensor::default();
        for seed in [1u64, 0x9E37_79B9_7F4A_7C15] {
            let mut reference = EventBatch::new(geometry);
            {
                let mut probe = ReprSink::new(&Repr::EventCount(EventCountCfg::default()), geometry, &mut out, &mut scratch).unwrap();
                drive(&mut probe, &mut reference, seed);
                probe.finish().unwrap();
            }
            let t = reference.t();
            let (t0, t1) = (*t.iter().min().unwrap(), *t.iter().max().unwrap());
            for req in requests(t0, t1) {
                let want = represent(&reference.as_slice(), &req);
                let got = ReprSink::new(&req, geometry, &mut out, &mut scratch).and_then(|mut sink| {
                    drive(&mut sink, &mut EventBatch::new(geometry), seed);
                    sink.finish()
                });
                match (want, got) {
                    (Ok((tensor, report)), Ok(r)) => {
                        assert_eq!(r, report, "FUSED_REPORT_MUST_EQUAL_REPRESENT {req:?}");
                        assert!(tensor.shape == out.shape && tensor.data.iter().zip(&out.data).all(|(a, b)| a.to_bits() == b.to_bits()) && tensor.data.len() == out.data.len(), "FUSED_TENSOR_MUST_EQUAL_REPRESENT {req:?}");
                    }
                    (Err(a), Err(b)) => assert_eq!(a, b),
                    (a, b) => panic!("FUSED_MUST_FAIL_AS_REPRESENT_FAILS {req:?}: {a:?} against {:?}", b.map(|_| ())),
                }
            }
        }
    }
}
