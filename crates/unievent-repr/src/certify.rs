use crate::{represent, surface_block, surface_channels, Decay, Interp, Normalize, Polarity, Repr, ReprError, ReprReport, Tensor, TimeRef, TimeSurfaceCfg, TimeWindow, VoxelCfg, VoxelPlan};
use unievent_core::Timestamp;
use unievent_stream::EventSlice;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Gap {
    pub t0: Timestamp,
    pub t1: Timestamp,
}

impl Gap {
    pub const UNPLACED: Gap = Gap { t0: i64::MIN, t1: i64::MAX };
}

#[derive(Clone, Debug, PartialEq)]
pub struct Enclosure {
    pub value: Tensor,
    pub lo: Vec<f32>,
    pub hi: Vec<f32>,
}

impl Enclosure {
    pub fn exact(&self, i: usize) -> bool {
        self.lo[i] == self.hi[i]
    }

    pub fn exact_cells(&self) -> usize {
        (0..self.lo.len()).filter(|&i| self.exact(i)).count()
    }

    pub fn all_exact(&self) -> bool {
        self.exact_cells() == self.lo.len()
    }

    pub fn contains(&self, t: &Tensor) -> bool {
        t.shape == self.value.shape && t.data.iter().zip(self.lo.iter().zip(&self.hi)).all(|(&v, (&l, &h))| l <= v && v <= h)
    }
}

fn accepted(gaps: &[Gap], window: &TimeWindow, cap: Option<Timestamp>) -> Vec<(i64, i64)> {
    let (w0, w1) = match *window {
        TimeWindow::All => (i64::MIN, i64::MAX),
        TimeWindow::Range { t0, t1 } => (t0, t1),
    };
    let mut v: Vec<(i64, i64)> = gaps
        .iter()
        .filter_map(|g| {
            let a = g.t0.max(w0);
            let mut b = g.t1.min(w1).checked_sub(1)?;
            if let Some(c) = cap {
                b = b.min(c);
            }
            (g.t0 < g.t1 && a <= b).then_some((a, b))
        })
        .collect();
    v.sort_unstable();
    v
}

pub fn enclose(ev: &EventSlice, repr: &Repr, gaps: &[Gap]) -> Result<Enclosure, ReprError> {
    let (value, _) = represent(ev, repr)?;
    let mut e = Enclosure { lo: value.data.clone(), hi: value.data.clone(), value };
    match repr {
        Repr::EventCount(c) => {
            if !accepted(gaps, &c.window, None).is_empty() {
                if c.polarity == Polarity::Signed {
                    e.lo.iter_mut().for_each(|l| *l = f32::NEG_INFINITY);
                }
                e.hi.iter_mut().for_each(|h| *h = f32::INFINITY);
            }
        }
        Repr::TimeSurface(c) => surface(ev, c, gaps, &mut e)?,
        Repr::Voxel(c) => voxel(ev, c, gaps, &mut e)?,
    }
    Ok(e)
}

fn decay(c: &TimeSurfaceCfg, dt: i128) -> f32 {
    let inv_tau = 1.0 / c.tau_us;
    let dt = dt as f64;
    match c.decay {
        Decay::Exponential => (-dt * inv_tau).exp() as f32,
        Decay::Linear => (1.0 - dt * inv_tau).max(0.0) as f32,
    }
}

fn surface(ev: &EventSlice, c: &TimeSurfaceCfg, gaps: &[Gap], e: &mut Enclosure) -> Result<(), ReprError> {
    let cap = match c.t_ref {
        TimeRef::At(tr) => Some(tr),
        TimeRef::LastEvent => None,
    };
    let a = accepted(gaps, &c.window, cap);
    let (Some(&(a_lo, _)), Some(a_hi)) = (a.first(), a.iter().map(|s| s.1).max()) else { return Ok(()) };
    let ch = surface_channels(c)?;
    let (w, h) = (ev.geometry.width as usize, ev.geometry.height as usize);
    let mut last = vec![i64::MIN; ch * w * h];
    let mut at_min = vec![false; ch * w * h];
    let mut t_obs = i64::MIN;
    surface_block(ev, c, ch, &mut last, &mut at_min, &mut t_obs, &mut ReprReport::default());
    let (r_lo, r_hi) = match c.t_ref {
        TimeRef::At(tr) => (tr, tr),
        TimeRef::LastEvent if t_obs == i64::MIN => (a_lo, a_hi),
        TimeRef::LastEvent => (t_obs, t_obs.max(a_hi)),
    };
    let above = |l: i64| a.iter().any(|s| s.1 > l);
    for (k, &l) in last.iter().enumerate() {
        let seen = l != i64::MIN;
        let lo = if seen { decay(c, r_hi as i128 - l as i128) } else { 0.0 };
        let hi = match (above(l), seen) {
            (true, _) => decay(c, (r_lo as i128 - a_hi as i128).max(0)),
            (false, true) => decay(c, r_lo as i128 - l as i128),
            (false, false) => 0.0,
        };
        e.lo[k] = lo;
        e.hi[k] = hi;
    }
    Ok(())
}

fn voxel(ev: &EventSlice, c: &VoxelCfg, gaps: &[Gap], e: &mut Enclosure) -> Result<(), ReprError> {
    let a = accepted(gaps, &c.window, None);
    if a.is_empty() {
        return Ok(());
    }
    let unbounded = |e: &mut Enclosure| {
        e.lo.iter_mut().for_each(|l| *l = f32::NEG_INFINITY);
        e.hi.iter_mut().for_each(|h| *h = f32::INFINITY);
    };
    if c.normalize != Normalize::None {
        unbounded(e);
        return Ok(());
    }
    let (w, h) = (ev.geometry.width as usize, ev.geometry.height as usize);
    if c.window == TimeWindow::All {
        let (mut lo, mut hi) = (i64::MAX, i64::MIN);
        for i in 0..ev.t.len() {
            if (ev.x[i] as usize) < w && (ev.y[i] as usize) < h {
                lo = lo.min(ev.t[i]);
                hi = hi.max(ev.t[i]);
            }
        }
        if lo > a[0].0 || hi < a.iter().map(|s| s.1).max().unwrap_or(i64::MIN) {
            unbounded(e);
            return Ok(());
        }
    }
    let plan = VoxelPlan::new(ev, c, None)?;
    let bins = c.bins as usize;
    let plane_of = |t: i64| plan.contrib(0, 0, t, 0).plane[0] as usize;
    let mut hit = vec![false; bins];
    for &(s0, s1) in &a {
        let (b0, b1) = (plane_of(s0), plane_of(s1));
        let extra = usize::from(c.interp == Interp::Bilinear);
        for b in b0..=(b1 + extra).min(bins - 1) {
            hit[b] = true;
        }
    }
    let ch = if c.polarity == Polarity::Split { 2 } else { 1 };
    let px = w * h;
    for chan in 0..ch {
        for (b, _) in hit.iter().enumerate().filter(|(_, &x)| x) {
            for i in (chan * bins + b) * px..(chan * bins + b + 1) * px {
                if c.polarity == Polarity::Signed {
                    e.lo[i] = f32::NEG_INFINITY;
                }
                e.hi[i] = f32::INFINITY;
            }
        }
    }
    Ok(())
}
