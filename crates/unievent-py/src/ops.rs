use crate::buf::{Cols, Piece, Rec, Vecs};
use crate::events::{to_events, Events};
use crate::represent::same_geometry;
use numpy::{PyArray1, PyArrayMethods};
use pyo3::exceptions::{PyMemoryError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::sync::Arc;
use unievent_core::EventCD;
use unievent_repr::ops::{self, HatsCfg, OpError};

fn oe(e: OpError) -> PyErr {
    match e {
        OpError::OutOfMemory => PyMemoryError::new_err(e.to_string()),
        other => PyValueError::new_err(other.to_string()),
    }
}

fn only(params: Option<&Bound<'_, PyDict>>, op: &str, allowed: &[&str]) -> PyResult<()> {
    if let Some(d) = params {
        for k in d.keys() {
            let k: String = k.extract()?;
            if !allowed.contains(&k.as_str()) {
                return Err(PyTypeError::new_err(format!("{op}() got an unexpected keyword argument '{k}' (allowed: {})", allowed.join(", "))));
            }
        }
    }
    Ok(())
}

macro_rules! get {
    ($p:expr, $k:expr, $t:ty) => {
        match $p.map(|d| d.get_item($k)).transpose()?.flatten() {
            Some(v) if !v.is_none() => Some(v.extract::<$t>()?),
            _ => None,
        }
    };
}

macro_rules! need {
    ($p:expr, $op:expr, $k:expr, $t:ty) => {
        get!($p, $k, $t).ok_or_else(|| PyTypeError::new_err(format!("{}() needs the keyword argument '{}'", $op, $k)))?
    };
}

fn records(piece: &Piece) -> PyResult<&[EventCD]> {
    match &piece.data.cols {
        Cols::Aos(b) => {
            let recs: &[Rec] = &b.as_slice()[piece.off..piece.off + piece.len];
            Ok(unsafe { std::slice::from_raw_parts(recs.as_ptr() as *const EventCD, recs.len()) })
        }
        _ => Err(PyTypeError::new_err("internal: an AoS piece was expected")),
    }
}

fn into_recs(v: Vec<EventCD>) -> Vec<Rec> {
    let mut v = std::mem::ManuallyDrop::new(v);
    let ptr = v.as_mut_ptr() as *mut Rec;
    let len = v.len();
    let cap = v.capacity();
    unsafe {
        let s = std::slice::from_raw_parts_mut(ptr, len);
        for r in s.iter_mut() {
            r.pad = 0;
        }
        Vec::from_raw_parts(ptr, len, cap)
    }
}

fn events_out(src: &Events, v: Vec<EventCD>, mono: bool, geometry: (u16, u16)) -> Events {
    let piece = Piece::whole(Arc::new(Vecs::Aos(into_recs(v)).seal(mono, geometry)));
    Events::new(piece, geometry, src.ledger.clone()).in_ns(src.ns).with_upstream(src.upstream.clone())
}

#[pyfunction]
#[pyo3(signature = (events, name, *, geometry=None, **params))]
pub fn _op(py: Python<'_>, events: &Bound<'_, PyAny>, name: &str, geometry: Option<(u16, u16)>, params: Option<&Bound<'_, PyDict>>) -> PyResult<Events> {
    let owned = to_events(py, events, geometry)?;
    let ev = owned.bind(py).get();
    same_geometry(geometry, ev.geometry)?;
    let g = ev.geometry;
    let p = params;
    let (allowed, micro): (&[&str], bool) = match name {
        "crop" => (&["x", "y", "width", "height"], false),
        "flip_x" | "flip_y" | "transpose" | "sort_by_time" => (&[], false),
        "time_window" => (&["t0", "t1"], false),
        "time_shift" => (&["dt"], false),
        "downsample_xy" => (&["factor"], false),
        "polarity_select" => (&["polarity"], false),
        "merge_polarity" => (&["value"], false),
        "hot_pixel_remove" => (&["max_count"], false),
        "denoise_neighbour" => (&["mask", "neighbourhood", "min_support", "window"], true),
        "refractory" => (&["period_us"], true),
        "random_drop" => (&["p", "seed"], false),
        other => return Err(PyValueError::new_err(format!("unknown op '{other}'"))),
    };
    only(p, name, allowed)?;
    if micro {
        ev.microseconds(name)?;
    }
    if name == "flip_x" {
        let piece = ev.live()?.clone();
        let mono = piece.data.mono;
        let w1 = g.0.checked_sub(1).ok_or_else(|| PyValueError::new_err("empty geometry"))?;
        match &piece.data.cols {
            Cols::Soa { x, y, p: pol, t } => {
                let (xs, ys, ps, ts) = (
                    &x.as_slice()[piece.off..piece.off + piece.len],
                    &y.as_slice()[piece.off..piece.off + piece.len],
                    &pol.as_slice()[piece.off..piece.off + piece.len],
                    &t.as_slice()[piece.off..piece.off + piece.len],
                );
                let out = py.detach(|| -> Result<Vecs, OpError> {
                    let n = xs.len();
                    let mut mx = 0u16;
                    for &xv in xs {
                        mx = mx.max(xv);
                    }
                    if mx >= g.0 {
                        let i = xs.iter().position(|&v| v >= g.0).unwrap();
                        return Err(OpError::OutOfGeometry { index: i, x: xs[i], y: ys[i], geometry: g });
                    }
                    let mut xo = Vec::<u16>::new();
                    xo.try_reserve_exact(n).map_err(|_| OpError::OutOfMemory)?;
                    unsafe {
                        let dst = xo.as_mut_ptr();
                        for i in 0..n {
                            *dst.add(i) = w1 - *xs.get_unchecked(i);
                        }
                        xo.set_len(n);
                    }
                    let mut yo = Vec::new();
                    yo.try_reserve_exact(n).map_err(|_| OpError::OutOfMemory)?;
                    yo.extend_from_slice(ys);
                    let mut po = Vec::new();
                    po.try_reserve_exact(n).map_err(|_| OpError::OutOfMemory)?;
                    po.extend_from_slice(ps);
                    let mut to = Vec::new();
                    to.try_reserve_exact(n).map_err(|_| OpError::OutOfMemory)?;
                    to.extend_from_slice(ts);
                    Ok(Vecs::Soa { x: xo, y: yo, p: po, t: to })
                }).map_err(oe)?;
                let out_piece = Piece::whole(Arc::new(out.seal(mono, g)));
                return Ok(Events::new(out_piece, g, ev.ledger.clone()).in_ns(ev.ns).with_upstream(ev.upstream.clone()));
            }
            Cols::Aos(b) => {
                let recs = &b.as_slice()[piece.off..piece.off + piece.len];
                let out = py.detach(|| -> Result<Vec<Rec>, OpError> {
                    let mut v = Vec::<Rec>::new();
                    v.try_reserve_exact(recs.len()).map_err(|_| OpError::OutOfMemory)?;
                    for (i, r) in recs.iter().enumerate() {
                        if r.x >= g.0 {
                            return Err(OpError::OutOfGeometry { index: i, x: r.x, y: r.y, geometry: g });
                        }
                        v.push(Rec { x: w1 - r.x, y: r.y, p: r.p, pad: 0, t: r.t });
                    }
                    Ok(v)
                }).map_err(oe)?;
                let out_piece = Piece::whole(Arc::new(Vecs::Aos(out).seal(mono, g)));
                return Ok(Events::new(out_piece, g, ev.ledger.clone()).in_ns(ev.ns).with_upstream(ev.upstream.clone()));
            }
        }
    }
    if name == "time_window" {
        let piece = ev.live()?.clone();
        if piece.data.mono {
            if let Cols::Soa { x, y, p: pol, t } = &piece.data.cols {
                let (t0, t1) = (get!(p, "t0", i64), get!(p, "t1", i64));
                if let (Some(a), Some(b)) = (t0, t1) {
                    if b <= a {
                        return Err(oe(OpError::BadParam(format!("time_window needs t1 > t0, got t0={a} t1={b}"))));
                    }
                }
                let (xs, ys, ps, ts) = (
                    &x.as_slice()[piece.off..piece.off + piece.len],
                    &y.as_slice()[piece.off..piece.off + piece.len],
                    &pol.as_slice()[piece.off..piece.off + piece.len],
                    &t.as_slice()[piece.off..piece.off + piece.len],
                );
                let out = py.detach(|| -> Result<Vecs, OpError> {
                    let i0 = match t0 { Some(lo) => ts.partition_point(|&v| v < lo), None => 0 };
                    let i1 = match t1 { Some(hi) => i0 + ts[i0..].partition_point(|&v| v < hi), None => ts.len() };
                    let n = i1 - i0;
                    let mut xo = Vec::new(); xo.try_reserve_exact(n).map_err(|_| OpError::OutOfMemory)?; xo.extend_from_slice(&xs[i0..i1]);
                    let mut yo = Vec::new(); yo.try_reserve_exact(n).map_err(|_| OpError::OutOfMemory)?; yo.extend_from_slice(&ys[i0..i1]);
                    let mut po = Vec::new(); po.try_reserve_exact(n).map_err(|_| OpError::OutOfMemory)?; po.extend_from_slice(&ps[i0..i1]);
                    let mut to = Vec::new(); to.try_reserve_exact(n).map_err(|_| OpError::OutOfMemory)?; to.extend_from_slice(&ts[i0..i1]);
                    Ok(Vecs::Soa { x: xo, y: yo, p: po, t: to })
                }).map_err(oe)?;
                let out_piece = Piece::whole(Arc::new(out.seal(true, g)));
                return Ok(Events::new(out_piece, g, ev.ledger.clone()).in_ns(ev.ns).with_upstream(ev.upstream.clone()));
            }
        }
    }
    if name == "denoise_neighbour" {
        let piece = ev.live()?.clone();
        if piece.data.mono {
            if let Cols::Soa { x, y, p: pol, t } = &piece.data.cols {
                let baf_d = PyDict::new(py);
                for k in ["neighbourhood", "min_support", "window"] {
                    if let Some(v) = p.map(|d| d.get_item(k)).transpose()?.flatten() {
                        baf_d.set_item(k, v)?;
                    }
                }
                let mask_v = p.map(|d| d.get_item("mask")).transpose()?.flatten();
                let cfg = crate::filter::parse_cfg(g.0, g.1, None, mask_v.as_ref(), Some(baf_d.as_any()))?;
                let baf = cfg.baf.ok_or_else(|| PyValueError::new_err("denoise_neighbour needs a filter configuration"))?;
                if cfg.mask.is_none() && baf.min_support == 1 && g.0 > 0 && g.1 > 0 {
                    if let unievent_filter_k::Window::Fixed { dt } = baf.window {
                        let (xs, ys, ps, ts_in) = (
                            &x.as_slice()[piece.off..piece.off + piece.len],
                            &y.as_slice()[piece.off..piece.off + piece.len],
                            &pol.as_slice()[piece.off..piece.off + piece.len],
                            &t.as_slice()[piece.off..piece.off + piece.len],
                        );
                        let n = ts_in.len();
                        let fits = n == 0 || {
                            let span = ts_in[n - 1] as i128 - ts_in[0] as i128;
                            span >= 0 && span + (dt as i128) + 2 <= u32::MAX as i128
                        };
                        if fits {
                            let out = py.detach(|| -> Result<Vecs, OpError> {
                                if n == 0 {
                                    return Ok(Vecs::Soa { x: Vec::new(), y: Vec::new(), p: Vec::new(), t: Vec::new() });
                                }
                                let t0 = ts_in[0];
                                let w = g.0;
                                let h = g.1;
                                let stride = w as usize + 2;
                                let mut tab = Vec::<u32>::new();
                                let tlen = (h as usize + 2) * stride;
                                tab.try_reserve_exact(tlen).map_err(|_| OpError::OutOfMemory)?;
                                tab.resize(tlen, 0u32);
                                let mut xo = Vec::<u16>::new(); xo.try_reserve_exact(n).map_err(|_| OpError::OutOfMemory)?;
                                let mut yo = Vec::<u16>::new(); yo.try_reserve_exact(n).map_err(|_| OpError::OutOfMemory)?;
                                let mut po = Vec::<u8>::new(); po.try_reserve_exact(n).map_err(|_| OpError::OutOfMemory)?;
                                let mut to = Vec::<i64>::new(); to.try_reserve_exact(n).map_err(|_| OpError::OutOfMemory)?;
                                let off = dt + 1;
                                let mut k = 0usize;
                                let (xp, yp, pp, tp) = (xo.as_mut_ptr(), yo.as_mut_ptr(), po.as_mut_ptr(), to.as_mut_ptr());
                                match baf.neighbourhood {
                                    unievent_filter_k::Neighbourhood::Block => {
                                        for i in 0..n {
                                            let xv = unsafe { *xs.get_unchecked(i) };
                                            let yv = unsafe { *ys.get_unchecked(i) };
                                            if xv < w && yv < h {
                                                let tv = unsafe { *ts_in.get_unchecked(i) };
                                                let cur = (tv - t0) as u32 + off;
                                                let thresh = cur - dt;
                                                let idx = (yv as usize + 1) * stride + (xv as usize + 1);
                                                let best = unsafe {
                                                    let p0 = *tab.get_unchecked(idx - stride - 1);
                                                    let p1 = *tab.get_unchecked(idx - stride);
                                                    let p2 = *tab.get_unchecked(idx - stride + 1);
                                                    let m0 = *tab.get_unchecked(idx - 1);
                                                    let m2 = *tab.get_unchecked(idx + 1);
                                                    let b0 = *tab.get_unchecked(idx + stride - 1);
                                                    let b1 = *tab.get_unchecked(idx + stride);
                                                    let b2 = *tab.get_unchecked(idx + stride + 1);
                                                    p0.max(p1).max(p2.max(m0)).max(m2.max(b0).max(b1.max(b2)))
                                                };
                                                unsafe { *tab.get_unchecked_mut(idx) = cur; }
                                                if best >= thresh {
                                                    unsafe {
                                                        *xp.add(k) = xv;
                                                        *yp.add(k) = yv;
                                                        *pp.add(k) = *ps.get_unchecked(i);
                                                        *tp.add(k) = tv;
                                                    }
                                                    k += 1;
                                                }
                                            }
                                        }
                                    }
                                    unievent_filter_k::Neighbourhood::Cross => {
                                        for i in 0..n {
                                            let xv = unsafe { *xs.get_unchecked(i) };
                                            let yv = unsafe { *ys.get_unchecked(i) };
                                            if xv < w && yv < h {
                                                let tv = unsafe { *ts_in.get_unchecked(i) };
                                                let cur = (tv - t0) as u32 + off;
                                                let thresh = cur - dt;
                                                let idx = (yv as usize + 1) * stride + (xv as usize + 1);
                                                let best = unsafe {
                                                    let p1 = *tab.get_unchecked(idx - stride);
                                                    let m0 = *tab.get_unchecked(idx - 1);
                                                    let m2 = *tab.get_unchecked(idx + 1);
                                                    let b1 = *tab.get_unchecked(idx + stride);
                                                    p1.max(m0).max(m2.max(b1))
                                                };
                                                unsafe { *tab.get_unchecked_mut(idx) = cur; }
                                                if best >= thresh {
                                                    unsafe {
                                                        *xp.add(k) = xv;
                                                        *yp.add(k) = yv;
                                                        *pp.add(k) = *ps.get_unchecked(i);
                                                        *tp.add(k) = tv;
                                                    }
                                                    k += 1;
                                                }
                                            }
                                        }
                                    }
                                }
                                unsafe {
                                    xo.set_len(k);
                                    yo.set_len(k);
                                    po.set_len(k);
                                    to.set_len(k);
                                }
                                Ok(Vecs::Soa { x: xo, y: yo, p: po, t: to })
                            }).map_err(oe)?;
                            let out_piece = Piece::whole(Arc::new(out.seal(true, g)));
                            return Ok(Events::new(out_piece, g, ev.ledger.clone()).in_ns(ev.ns).with_upstream(ev.upstream.clone()));
                        }
                    }
                }
            }
        }
    }
    let piece = ev.aos()?;
    let mono = piece.data.mono;
    let baf_cfg = if name == "denoise_neighbour" {
        let baf = PyDict::new(py);
        for k in ["neighbourhood", "min_support", "window"] {
            if let Some(v) = p.map(|d| d.get_item(k)).transpose()?.flatten() {
                baf.set_item(k, v)?;
            }
        }
        let mask = p.map(|d| d.get_item("mask")).transpose()?.flatten();
        let cfg = crate::filter::parse_cfg(g.0, g.1, None, mask.as_ref(), Some(baf.as_any()))?;
        Some((cfg.mask, cfg.baf.ok_or_else(|| PyValueError::new_err("denoise_neighbour needs a filter configuration"))?))
    } else {
        None
    };
    let args = (
        get!(p, "t0", i64), get!(p, "t1", i64), get!(p, "dt", i64),
        get!(p, "factor", u16), get!(p, "polarity", i16), get!(p, "value", i16),
        get!(p, "max_count", u64), get!(p, "period_us", i64), get!(p, "p", f64), get!(p, "seed", u64),
    );
    let crop_args = if name == "crop" {
        Some((need!(p, name, "x", u16), need!(p, name, "y", u16), need!(p, name, "width", u16), need!(p, name, "height", u16)))
    } else {
        None
    };
    match name {
        "time_shift" if args.2.is_none() => return Err(PyTypeError::new_err("time_shift() needs the keyword argument 'dt'")),
        "downsample_xy" if args.3.is_none() => return Err(PyTypeError::new_err("downsample_xy() needs the keyword argument 'factor'")),
        "polarity_select" if args.4.is_none() => return Err(PyTypeError::new_err("polarity_select() needs the keyword argument 'polarity'")),
        "hot_pixel_remove" if args.6.is_none() => return Err(PyTypeError::new_err("hot_pixel_remove() needs the keyword argument 'max_count'")),
        "refractory" if args.7.is_none() => return Err(PyTypeError::new_err("refractory() needs the keyword argument 'period_us'")),
        "random_drop" if args.8.is_none() => return Err(PyTypeError::new_err("random_drop() needs the keyword argument 'p'")),
        _ => {}
    }
    let recs = records(&piece)?;
    let name = name.to_string();
    let result = py.detach(|| -> Result<(Vec<EventCD>, (u16, u16), bool), OpError> {
        let same = |v: Vec<EventCD>| (v, g, mono);
        Ok(match name.as_str() {
            "crop" => {
                let (x, y, w, h) = crop_args.expect("crop arguments were read");
                let (v, ng) = ops::crop(recs, g, x, y, w, h)?;
                (v, ng, mono)
            }
            "flip_x" => same(ops::flip_x(recs, g)?),
            "flip_y" => same(ops::flip_y(recs, g)?),
            "transpose" => {
                let (v, ng) = ops::transpose(recs, g)?;
                (v, ng, mono)
            }
            "time_window" => same(if mono { ops::time_window_sorted(recs, args.0, args.1)? } else { ops::time_window(recs, args.0, args.1)? }),
            "time_shift" => same(ops::time_shift(recs, args.2.unwrap_or(0))?),
            "downsample_xy" => {
                let (v, ng) = ops::downsample_xy(recs, g, args.3.unwrap_or(1))?;
                (v, ng, mono)
            }
            "polarity_select" => same(ops::polarity_select(recs, args.4.unwrap_or(1))?),
            "merge_polarity" => same(ops::merge_polarity(recs, args.5.unwrap_or(0))?),
            "hot_pixel_remove" => same(ops::hot_pixel_remove(recs, g, args.6.unwrap_or(u64::MAX))?),
            "denoise_neighbour" => {
                let (mask, baf) = baf_cfg.as_ref().expect("denoise configuration was read");
                same(ops::denoise_neighbour_mono(recs, mono, g, mask.as_deref(), *baf)?)
            }
            "refractory" => same(ops::refractory(recs, g, args.7.unwrap_or(0))?),
            "random_drop" => same(ops::random_drop(recs, args.8.unwrap_or(0.0), args.9.unwrap_or(0))?),
            _ => (ops::sort_by_time(recs)?, g, true),
        })
    });
    let (v, ng, mono) = result.map_err(oe)?;
    Ok(events_out(ev, v, mono, ng))
}

#[pyfunction]
#[pyo3(signature = (events, *, geometry=None, cell=10, radius=3, delta_t_us=100_000, tau_us=1_000_000.0))]
pub fn _hats<'py>(py: Python<'py>, events: &Bound<'py, PyAny>, geometry: Option<(u16, u16)>, cell: u16, radius: u16, delta_t_us: i64, tau_us: f64) -> PyResult<Bound<'py, PyAny>> {
    let owned = to_events(py, events, geometry)?;
    let ev = owned.bind(py).get();
    same_geometry(geometry, ev.geometry)?;
    ev.microseconds("hats")?;
    let g = ev.geometry;
    let piece = ev.aos()?;
    let recs = records(&piece)?;
    let cfg = HatsCfg { cell, radius, delta_t: delta_t_us, tau: tau_us };
    let t = py.detach(|| ops::hats(recs, g, &cfg)).map_err(oe)?;
    Ok(PyArray1::from_vec(py, t.data).reshape(t.shape)?.into_any())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn today_op_output_padding_is_zero() {
        let n = 4;
        let mut v: Vec<EventCD> = Vec::with_capacity(n);
        unsafe {
            v.as_mut_ptr().cast::<u8>().write_bytes(0xAA, n * std::mem::size_of::<EventCD>());
            for i in 0..n {
                let e = v.as_mut_ptr().add(i);
                std::ptr::addr_of_mut!((*e).x).write(i as u16);
                std::ptr::addr_of_mut!((*e).y).write(1);
                std::ptr::addr_of_mut!((*e).p).write(1);
                std::ptr::addr_of_mut!((*e).t).write(i as i64);
            }
            v.set_len(n);
        }
        let recs = into_recs(v);
        assert!(recs.iter().all(|r| r.pad == 0), "OPS_OUTPUT_PADDING_MUST_BE_ZERO");
        assert_eq!(recs.iter().map(|r| (r.x, r.y, r.p, r.t)).collect::<Vec<_>>(), [(0, 1, 1, 0), (1, 1, 1, 1), (2, 1, 1, 2), (3, 1, 1, 3)]);
    }
}
