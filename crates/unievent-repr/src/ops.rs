use std::collections::VecDeque;

use unievent_core::EventCD;
use unievent_filter_k::{Baf, Config, Filter, Neighbourhood, Roi, Window};

use crate::Tensor;

pub type Geometry = (u16, u16);

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OpError {
    BadParam(String),
    OutOfGeometry { index: usize, x: u16, y: u16, geometry: Geometry },
    Overflow { index: usize },
    Unsorted { index: usize },
    OutOfMemory,
}

impl core::fmt::Display for OpError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::BadParam(s) => write!(f, "{s}"),
            Self::OutOfGeometry { index, x, y, geometry } => {
                write!(f, "event {index} at ({x}, {y}) lies outside the {}x{} geometry", geometry.0, geometry.1)
            }
            Self::Overflow { index } => write!(f, "event {index}: the shifted timestamp overflows i64"),
            Self::Unsorted { index } => write!(f, "event {index} is earlier than the event before it; sort_by_time first"),
            Self::OutOfMemory => write!(f, "cannot allocate the op output"),
        }
    }
}

impl core::error::Error for OpError {}

fn with_capacity<T>(n: usize) -> Result<Vec<T>, OpError> {
    let mut v = Vec::new();
    v.try_reserve_exact(n).map_err(|_| OpError::OutOfMemory)?;
    Ok(v)
}

fn filled<T: Clone>(n: usize, value: T) -> Result<Vec<T>, OpError> {
    let mut v = with_capacity(n)?;
    v.resize(n, value);
    Ok(v)
}

fn keep_if(ev: &[EventCD], f: impl Fn(&EventCD) -> bool) -> Result<Vec<EventCD>, OpError> {
    let mut out = with_capacity(ev.len())?;
    out.extend(ev.iter().filter(|e| f(e)).copied());
    Ok(out)
}

fn map_checked(ev: &[EventCD], f: impl Fn(usize, &EventCD) -> Result<EventCD, OpError>) -> Result<Vec<EventCD>, OpError> {
    let mut out = with_capacity(ev.len())?;
    for (i, e) in ev.iter().enumerate() {
        out.push(f(i, e)?);
    }
    Ok(out)
}

fn outside(i: usize, e: &EventCD, g: Geometry) -> OpError {
    OpError::OutOfGeometry { index: i, x: e.x, y: e.y, geometry: g }
}

fn pixel_index(ev: &[EventCD], g: Geometry) -> Result<(), OpError> {
    match ev.iter().position(|e| e.x >= g.0 || e.y >= g.1) {
        Some(i) => Err(outside(i, &ev[i], g)),
        None => Ok(()),
    }
}

pub fn crop(ev: &[EventCD], g: Geometry, x0: u16, y0: u16, width: u16, height: u16) -> Result<(Vec<EventCD>, Geometry), OpError> {
    if width == 0 || height == 0 || x0 as u32 + width as u32 > g.0 as u32 || y0 as u32 + height as u32 > g.1 as u32 {
        return Err(OpError::BadParam(format!("crop ({x0}, {y0}, {width}, {height}) does not lie inside the {}x{} geometry", g.0, g.1)));
    }
    let mut out = with_capacity(ev.len())?;
    for e in ev {
        let (x, y) = (e.x.wrapping_sub(x0), e.y.wrapping_sub(y0));
        if x < width && y < height {
            out.push(EventCD { x, y, p: e.p, t: e.t });
        }
    }
    Ok((out, (width, height)))
}

pub fn flip_x(ev: &[EventCD], g: Geometry) -> Result<Vec<EventCD>, OpError> {
    map_checked(ev, |i, e| if e.x < g.0 { Ok(EventCD { x: g.0 - 1 - e.x, ..*e }) } else { Err(outside(i, e, g)) })
}

pub fn flip_y(ev: &[EventCD], g: Geometry) -> Result<Vec<EventCD>, OpError> {
    map_checked(ev, |i, e| if e.y < g.1 { Ok(EventCD { y: g.1 - 1 - e.y, ..*e }) } else { Err(outside(i, e, g)) })
}

pub fn transpose(ev: &[EventCD], g: Geometry) -> Result<(Vec<EventCD>, Geometry), OpError> {
    let mut out = with_capacity(ev.len())?;
    out.extend(ev.iter().map(|e| EventCD { x: e.y, y: e.x, p: e.p, t: e.t }));
    Ok((out, (g.1, g.0)))
}

pub fn time_window(ev: &[EventCD], t0: Option<i64>, t1: Option<i64>) -> Result<Vec<EventCD>, OpError> {
    let (lo, hi) = (t0.unwrap_or(i64::MIN), t1);
    if let (Some(a), Some(b)) = (t0, t1) {
        if b <= a {
            return Err(OpError::BadParam(format!("time_window needs t1 > t0, got t0={a} t1={b}")));
        }
    }
    match hi {
        Some(hi) => keep_if(ev, |e| e.t >= lo && e.t < hi),
        None => keep_if(ev, |e| e.t >= lo),
    }
}

pub fn time_window_sorted(ev: &[EventCD], t0: Option<i64>, t1: Option<i64>) -> Result<Vec<EventCD>, OpError> {
    if let (Some(a), Some(b)) = (t0, t1) {
        if b <= a {
            return Err(OpError::BadParam(format!("time_window needs t1 > t0, got t0={a} t1={b}")));
        }
    }
    let i0 = match t0 {
        Some(lo) => ev.partition_point(|e| e.t < lo),
        None => 0,
    };
    let i1 = match t1 {
        Some(hi) => i0 + ev[i0..].partition_point(|e| e.t < hi),
        None => ev.len(),
    };
    let mut out = with_capacity(i1 - i0)?;
    out.extend_from_slice(&ev[i0..i1]);
    Ok(out)
}

pub fn time_shift(ev: &[EventCD], dt: i64) -> Result<Vec<EventCD>, OpError> {
    map_checked(ev, |i, e| e.t.checked_add(dt).map(|t| EventCD { t, ..*e }).ok_or(OpError::Overflow { index: i }))
}

pub fn downsample_xy(ev: &[EventCD], g: Geometry, factor: u16) -> Result<(Vec<EventCD>, Geometry), OpError> {
    if factor == 0 {
        return Err(OpError::BadParam("downsample_xy needs factor >= 1".into()));
    }
    let mut out = with_capacity(ev.len())?;
    out.extend(ev.iter().map(|e| EventCD { x: e.x / factor, y: e.y / factor, p: e.p, t: e.t }));
    Ok((out, (g.0.div_ceil(factor), g.1.div_ceil(factor))))
}

pub fn polarity_select(ev: &[EventCD], polarity: i16) -> Result<Vec<EventCD>, OpError> {
    keep_if(ev, |e| e.p == polarity)
}

pub fn merge_polarity(ev: &[EventCD], value: i16) -> Result<Vec<EventCD>, OpError> {
    let mut out = with_capacity(ev.len())?;
    out.extend(ev.iter().map(|e| EventCD { p: value, ..*e }));
    Ok(out)
}

pub fn hot_pixel_remove(ev: &[EventCD], g: Geometry, max_count: u64) -> Result<Vec<EventCD>, OpError> {
    pixel_index(ev, g)?;
    let w = g.0 as usize;
    let mut counts = filled(w * g.1 as usize, 0u64)?;
    for e in ev {
        counts[e.y as usize * w + e.x as usize] += 1;
    }
    keep_if(ev, |e| counts[e.y as usize * w + e.x as usize] <= max_count)
}

pub fn denoise_neighbour(ev: &[EventCD], g: Geometry, mask: Option<&[u32]>, baf: Baf) -> Result<Vec<EventCD>, OpError> {
    denoise_neighbour_mono(ev, false, g, mask, baf)
}

pub fn denoise_neighbour_mono(ev: &[EventCD], mono: bool, g: Geometry, mask: Option<&[u32]>, baf: Baf) -> Result<Vec<EventCD>, OpError> {
    if mono && mask.is_none() && baf.min_support == 1 && g.0 > 0 && g.1 > 0 {
        if let Window::Fixed { dt } = baf.window {
            if ev.is_empty() {
                return Ok(Vec::new());
            }
            let t0 = ev[0].t;
            let t1 = ev[ev.len() - 1].t;
            let span = t1 as i128 - t0 as i128;
            if span >= 0 && span + (dt as i128) + 2 <= u32::MAX as i128 {
                let w = g.0;
                let h = g.1;
                let stride = w as usize + 2;
                let mut ts = filled((h as usize + 2) * stride, 0u32)?;
                let mut out = with_capacity(ev.len())?;
                let off = dt + 1;
                match baf.neighbourhood {
                    Neighbourhood::Block => {
                        for &e in ev {
                            if e.x < w && e.y < h {
                                let cur = (e.t - t0) as u32 + off;
                                let thresh = cur - dt;
                                let idx = (e.y as usize + 1) * stride + (e.x as usize + 1);
                                let best = unsafe {
                                    let p0 = *ts.get_unchecked(idx - stride - 1);
                                    let p1 = *ts.get_unchecked(idx - stride);
                                    let p2 = *ts.get_unchecked(idx - stride + 1);
                                    let m0 = *ts.get_unchecked(idx - 1);
                                    let m2 = *ts.get_unchecked(idx + 1);
                                    let b0 = *ts.get_unchecked(idx + stride - 1);
                                    let b1 = *ts.get_unchecked(idx + stride);
                                    let b2 = *ts.get_unchecked(idx + stride + 1);
                                    p0.max(p1).max(p2.max(m0)).max(m2.max(b0).max(b1.max(b2)))
                                };
                                unsafe { *ts.get_unchecked_mut(idx) = cur; }
                                if best >= thresh {
                                    out.push(e);
                                }
                            }
                        }
                    }
                    Neighbourhood::Cross => {
                        for &e in ev {
                            if e.x < w && e.y < h {
                                let cur = (e.t - t0) as u32 + off;
                                let thresh = cur - dt;
                                let idx = (e.y as usize + 1) * stride + (e.x as usize + 1);
                                let best = unsafe {
                                    let p1 = *ts.get_unchecked(idx - stride);
                                    let m0 = *ts.get_unchecked(idx - 1);
                                    let m2 = *ts.get_unchecked(idx + 1);
                                    let b1 = *ts.get_unchecked(idx + stride);
                                    p1.max(m0).max(m2.max(b1))
                                };
                                unsafe { *ts.get_unchecked_mut(idx) = cur; }
                                if best >= thresh {
                                    out.push(e);
                                }
                            }
                        }
                    }
                }
                return Ok(out);
            }
        }
    }
    let roi = Roi { x: 0, y: 0, width: g.0, height: g.1 };
    let bad = |e: unievent_filter_k::Error| OpError::BadParam(format!("denoise_neighbour: {e:?}"));
    let need = Filter::<u64>::state_len(roi).ok_or(OpError::OutOfMemory)?;
    let mut state = filled(need, 0u64)?;
    let mut f = Filter::new(Config { roi, mask, baf: Some(baf) }, &mut state).map_err(bad)?;
    let mut keep = filled(ev.len(), false)?;
    f.run(ev, &mut keep).map_err(bad)?;
    let mut out = with_capacity(keep.iter().filter(|k| **k).count())?;
    out.extend(ev.iter().zip(&keep).filter(|(_, k)| **k).map(|(e, _)| *e));
    Ok(out)
}

pub fn refractory(ev: &[EventCD], g: Geometry, period: i64) -> Result<Vec<EventCD>, OpError> {
    if period < 0 {
        return Err(OpError::BadParam("refractory needs period_us >= 0".into()));
    }
    pixel_index(ev, g)?;
    let w = g.0 as usize;
    let mut last = filled(w * g.1 as usize, None::<i64>)?;
    let mut out = with_capacity(ev.len())?;
    for e in ev {
        let k = e.y as usize * w + e.x as usize;
        if last[k].is_none_or(|prev| e.t as i128 - prev as i128 > period as i128) {
            out.push(*e);
        }
        last[k] = Some(e.t);
    }
    Ok(out)
}

pub const GOLDEN: u64 = 0x9E37_79B9_7F4A_7C15;

#[inline(always)]
pub fn mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

pub fn drop_threshold(p: f64) -> Result<u64, OpError> {
    if !(0.0..=1.0).contains(&p) {
        return Err(OpError::BadParam(format!("random_drop needs 0 <= p <= 1, got {p}")));
    }
    Ok((p * (1u64 << 53) as f64) as u64)
}

pub fn random_drop(ev: &[EventCD], p: f64, seed: u64) -> Result<Vec<EventCD>, OpError> {
    let threshold = drop_threshold(p)?;
    let mut out = with_capacity(ev.len())?;
    for (i, e) in ev.iter().enumerate() {
        if mix(seed.wrapping_add((i as u64).wrapping_mul(GOLDEN))) >> 11 >= threshold {
            out.push(*e);
        }
    }
    Ok(out)
}

pub fn sort_by_time(ev: &[EventCD]) -> Result<Vec<EventCD>, OpError> {
    let mut out = with_capacity(ev.len())?;
    out.extend_from_slice(ev);
    if !out.windows(2).all(|w| w[0].t <= w[1].t) {
        out.sort_by_key(|e| e.t);
    }
    Ok(out)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HatsCfg {
    pub cell: u16,
    pub radius: u16,
    pub delta_t: i64,
    pub tau: f64,
}

pub fn hats(ev: &[EventCD], g: Geometry, c: &HatsCfg) -> Result<Tensor, OpError> {
    if c.cell == 0 || c.delta_t < 0 || !(c.tau.is_finite() && c.tau > 0.0) {
        return Err(OpError::BadParam("hats needs cell >= 1, delta_t_us >= 0 and a finite tau_us > 0".into()));
    }
    pixel_index(ev, g)?;
    if let Some(i) = ev.windows(2).position(|w| w[1].t < w[0].t) {
        return Err(OpError::Unsorted { index: i + 1 });
    }
    let (gx, gy) = (g.0.div_ceil(c.cell) as usize, g.1.div_ceil(c.cell) as usize);
    let side = 2 * c.radius as usize + 1;
    let surface = side * side;
    let groups = 2 * gy * gx;
    let mut hist = filled(groups * surface, 0f64)?;
    let mut counts = filled(groups, 0u64)?;
    let mut memory: Vec<VecDeque<(i32, i32, i64)>> = Vec::new();
    memory.try_reserve_exact(groups).map_err(|_| OpError::OutOfMemory)?;
    memory.resize_with(groups, VecDeque::new);
    let r = c.radius as i32;
    for e in ev {
        let cell = (e.y / c.cell) as usize * gx + (e.x / c.cell) as usize;
        let group = (e.p as usize & 1) * gy * gx + cell;
        let mem = &mut memory[group];
        while mem.front().is_some_and(|m| e.t as i128 - m.2 as i128 > c.delta_t as i128) {
            mem.pop_front();
        }
        mem.try_reserve(1).map_err(|_| OpError::OutOfMemory)?;
        mem.push_back((e.x as i32, e.y as i32, e.t));
        let h = &mut hist[group * surface..(group + 1) * surface];
        for &(x, y, t) in mem.iter() {
            let (dx, dy) = (x - e.x as i32, y - e.y as i32);
            if dx.abs() <= r && dy.abs() <= r {
                h[((dy + r) as usize) * side + (dx + r) as usize] += (-((e.t - t) as f64) / c.tau).exp();
            }
        }
        counts[group] += 1;
    }
    let mut data = with_capacity(hist.len())?;
    for (group, &n) in counts.iter().enumerate() {
        let h = &hist[group * surface..(group + 1) * surface];
        data.extend(h.iter().map(|v| if n > 0 { (v / n as f64) as f32 } else { 0.0 }));
    }
    let mut shape = with_capacity(5)?;
    shape.extend([2, gy, gx, side, side]);
    Ok(Tensor { shape, data })
}


#[cfg(test)]
mod fast_op_tests {
    use super::*;

    #[test]
    fn fast_denoise_matches_filter_u64() {
        let g = (16, 12);
        let mut ev = Vec::new();
        let mut t = 1000i64;
        for i in 0..400u64 {
            t += (i % 7) as i64 * 400;
            let x = ((i * 5 + 1) % 18) as u16;
            let y = ((i * 3 + 2) % 14) as u16;
            let p = if i & 1 == 0 { 1 } else { 0 };
            ev.push(EventCD { x, y, p, t });
        }
        for &nb in &[Neighbourhood::Block, Neighbourhood::Cross] {
            for &dt in &[0u32, 800, 2000] {
                let baf = Baf { neighbourhood: nb, min_support: 1, window: Window::Fixed { dt } };
                let a = denoise_neighbour(&ev, g, None, baf).unwrap();
                let b = denoise_neighbour_mono(&ev, true, g, None, baf).unwrap();
                assert_eq!(a, b);
            }
        }
    }

    #[test]
    fn sorted_time_window_matches_scan() {
        let ev: Vec<EventCD> = (0..100).map(|i| EventCD { x: 1, y: 1, p: 1, t: (i / 3) * 10 }).collect();
        for &(t0, t1) in &[(None, None), (Some(50), None), (None, Some(150)), (Some(40), Some(180)), (Some(500), Some(600))] {
            assert_eq!(time_window(&ev, t0, t1).unwrap(), time_window_sorted(&ev, t0, t1).unwrap());
        }
    }
}
