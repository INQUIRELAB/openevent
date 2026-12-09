use sha2::{Digest, Sha256};
use std::hint::black_box;
use std::time::Instant;
use unievent_evt::TimeBase;
use unievent_open::{decode_all, read_into, represent_into, Kind, Request};
use unievent_raw::{dat::DatReader, RawReader};
use unievent_repr::{represent, Decay, EventCountCfg, Interp, Normalize, Polarity, Repr, ReprScratch, Tensor, TimeRef, TimeSurfaceCfg, TimeWindow, VoxelCfg};
use unievent_stream::{EventBatch, SoaSink};

const TB: TimeBase = TimeBase::FirstTimeHigh;

fn today_whole(path: &str) -> EventBatch {
    let mut b = EventBatch::new(unievent_core::Geometry::MAX_EVT);
    let o = decode_all(path, &Request::default(), TB, &mut SoaSink::new(&mut b)).expect("decode_all");
    b.geometry = o.geometry.map_or(unievent_open::default_geometry(o.kind), |(w, h)| unievent_core::Geometry::new(w, h));
    b
}

fn chunks(path: &str, kind: Kind, b: &mut EventBatch) -> Option<u64> {
    let mut n = 0u64;
    match kind {
        Kind::Raw => {
            let mut r = RawReader::open_with(path, TB).expect("open");
            loop {
                b.clear();
                let more = r.next_chunk(&mut SoaSink::new(b)).expect("chunk");
                n += b.len() as u64;
                if !more {
                    break;
                }
            }
        }
        Kind::Dat => {
            let mut r = DatReader::open(path).expect("open");
            loop {
                b.clear();
                let more = r.next_chunk(&mut SoaSink::new(b)).expect("chunk");
                n += b.len() as u64;
                if !more {
                    break;
                }
            }
        }
        _ => return None,
    }
    Some(n)
}

fn evcd_sha(b: &EventBatch) -> String {
    let mut h = Sha256::new();
    let mut buf = Vec::with_capacity(16 << 16);
    for i in 0..b.len() {
        buf.extend_from_slice(&b.x()[i].to_le_bytes());
        buf.extend_from_slice(&b.y()[i].to_le_bytes());
        buf.extend_from_slice(&(b.p()[i] as i16).to_le_bytes());
        buf.extend_from_slice(&[0, 0]);
        buf.extend_from_slice(&b.t()[i].to_le_bytes());
        if buf.len() >= 16 << 16 {
            h.update(&buf);
            buf.clear();
        }
    }
    h.update(&buf);
    format!("{:x}", h.finalize())
}

fn reprs(t0: i64, t1: i64) -> Vec<(String, Repr)> {
    let mut v = Vec::new();
    let win = TimeWindow::Range { t0, t1: t1 + 1 };
    let half = TimeWindow::Range { t0: t0 + (t1 - t0) / 4, t1: t0 + 3 * (t1 - t0) / 4 + 1 };
    for (pn, p) in [("split", Polarity::Split), ("signed", Polarity::Signed), ("merged", Polarity::Merged)] {
        for (wn, w) in [("all", TimeWindow::All), ("half", half)] {
            v.push((format!("count/{pn}/{wn}"), Repr::EventCount(EventCountCfg { polarity: p, window: w })));
        }
        for (iname, i) in [("bilinear", Interp::Bilinear), ("nearest", Interp::Nearest)] {
            for (nn, n) in [("none", Normalize::None), ("mean_std", Normalize::MeanStdNonZero), ("max_abs", Normalize::MaxAbs)] {
                for (wn, w) in [("all", TimeWindow::All), ("range", win), ("half", half)] {
                    v.push((format!("voxel/{pn}/{iname}/{nn}/{wn}"), Repr::Voxel(VoxelCfg { bins: 5, interp: i, polarity: p, normalize: n, window: w })));
                }
            }
        }
    }
    v.push(("voxel/v0".into(), Repr::Voxel(VoxelCfg::event_vision_sdk_v0())));
    for (pn, p) in [("split", Polarity::Split), ("merged", Polarity::Merged)] {
        for (dn, d) in [("exp", Decay::Exponential), ("linear", Decay::Linear)] {
            for (rn, r) in [("last", TimeRef::LastEvent), ("mid", TimeRef::At((t0 + t1) / 2))] {
                for (wn, w) in [("all", TimeWindow::All), ("half", half)] {
                    v.push((format!("surface/{pn}/{dn}/{rn}/{wn}"), Repr::TimeSurface(TimeSurfaceCfg { tau_us: 30_000.0, t_ref: r, decay: d, polarity: p, window: w })));
                }
            }
        }
    }
    v
}

fn same(a: &Tensor, b: &Tensor) -> bool {
    a.shape == b.shape && a.data.len() == b.data.len() && a.data.iter().zip(&b.data).all(|(x, y)| x.to_bits() == y.to_bits())
}

fn check(name: &str, path: &str, want_sha: &str) -> bool {
    let req = Request::default();
    let ref_b = today_whole(path);
    let ref_l = format!("{:?}", decode_all(path, &req, TB, &mut unievent_core::CountSink::default()).expect("ledger").ledger);
    let mut out = EventBatch::new(unievent_core::Geometry::new(1, 1));
    let mut ok = true;
    for pass in 0..2 {
        let o = read_into(path, &req, TB, &mut out).expect("read_into");
        let sha = evcd_sha(&out);
        let eq = out == ref_b;
        let led = format!("{:?}", o.ledger) == ref_l;
        println!("{name}\texact\tread_into_pass{pass}\tevents={}\tequal_to_today={eq}\tledger_equal={led}\tsha_equal_ref={}", out.len(), sha == want_sha);
        ok &= eq && led && sha == want_sha;
    }
    let s = ref_b.as_slice();
    let (t0, t1) = (s.t.iter().copied().min().unwrap_or(0), s.t.iter().copied().max().unwrap_or(0));
    let mut scratch = ReprScratch::default();
    let mut fused = Tensor::default();
    let (mut n, mut bad) = (0, Vec::new());
    for (label, r) in reprs(t0, t1) {
        let want = represent(&s, &r);
        let got = represent_into(path, &req, TB, &r, None, &mut fused, &mut scratch);
        let eq = match (&want, &got) {
            (Ok((wt, wr)), Ok((gr, _))) => same(wt, &fused) && wr == gr,
            (Err(a), Err(b)) => format!("{a}") == format!("{b}"),
            _ => false,
        };
        n += 1;
        if !eq {
            bad.push(label);
        }
    }
    println!("{name}\texact\trepr\tconfigs={n}\tequal={}\tdiffer={:?}", n - bad.len(), bad);
    ok && bad.is_empty()
}

fn minflt() -> u64 {
    let s = std::fs::read_to_string("/proc/self/stat").unwrap_or_default();
    s.rsplit(')').next().and_then(|r| r.split_whitespace().nth(7)).and_then(|v| v.parse().ok()).unwrap_or(0)
}

fn time(reps: usize, f: &mut dyn FnMut() -> u64) -> (f64, u64) {
    let mut v = Vec::with_capacity(reps);
    let mut n = 0;
    for _ in 0..reps {
        let t0 = Instant::now();
        n = black_box(f());
        v.push(t0.elapsed().as_secs_f64());
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    (v[reps / 2], n)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mode = args[0].as_str();
    let rounds: usize = args[1].parse().expect("rounds");
    let files: Vec<(String, String, String)> = args[2..].iter().map(|a| {
        let mut it = a.splitn(3, '=');
        (it.next().unwrap().to_string(), it.next().unwrap().to_string(), it.next().unwrap_or("").to_string())
    }).collect();
    if mode == "check" {
        let mut all = true;
        for (name, path, sha) in &files {
            all &= check(name, path, sha);
        }
        println!("ALL_EXACT={all}");
        return;
    }
    let req = Request::default();
    let count = Repr::EventCount(EventCountCfg::default());
    let surface = Repr::TimeSurface(TimeSurfaceCfg::default());
    let voxel = Repr::Voxel(VoxelCfg::default());
    let mut state: Vec<_> = files.iter().map(|(name, path, _)| {
        let b = today_whole(path);
        let s = b.as_slice();
        let (t0, t1) = (s.t.iter().copied().min().unwrap_or(0), s.t.iter().copied().max().unwrap_or(0));
        let vr = Repr::Voxel(VoxelCfg { window: TimeWindow::Range { t0, t1: t1 + 1 }, ..VoxelCfg::default() });
        let kind = unievent_open::detect(path, None).expect("detect");
        let reps = if b.len() > 50_000_000 { 1 } else { 3 };
        (name.clone(), path.clone(), kind, vr, reps, EventBatch::new(b.geometry), EventBatch::new(b.geometry), Tensor::default(), ReprScratch::default())
    }).collect();
    for round in 0..rounds {
        for (name, path, kind, vr, reps, reused, chunk_b, tens, scratch) in state.iter_mut() {
            let (path, kind, reps) = (path.as_str(), *kind, *reps);
            let mut res: Vec<(&str, f64, u64, u64)> = Vec::new();
            let mut paths: Vec<(&str, Box<dyn FnMut() -> u64 + '_>)> = Vec::new();
            paths.push(("whole_today", Box::new(|| today_whole(path).len() as u64)));
            paths.push(("whole_read_into", Box::new(|| { read_into(path, &req, TB, reused).expect("read_into"); reused.len() as u64 })));
            if matches!(kind, Kind::Raw | Kind::Dat) {
                paths.push(("chunks", Box::new(|| chunks(path, kind, chunk_b).unwrap_or(0))));
            }
            for (label_t, label_f, r) in [("count_today", "count_fused", count), ("surface_today", "surface_fused", surface), ("voxel_today", "voxel_fused", voxel), ("voxelrange_today", "voxelrange_fused", *vr)] {
                paths.push((label_t, Box::new(move || represent(&today_whole(path).as_slice(), &r).expect("repr").1.used)));
                let (tens, scratch) = (&mut *tens as *mut Tensor, &mut *scratch as *mut ReprScratch);
                paths.push((label_f, Box::new(move || {
                    let (tens, scratch) = unsafe { (&mut *tens, &mut *scratch) };
                    represent_into(path, &Request::default(), TB, &r, None, tens, scratch).expect("fused").0.used
                })));
            }
            let k = paths.len();
            for j in 0..k {
                let (label, f) = &mut paths[(j + round) % k];
                let m0 = minflt();
                let (t, n) = time(reps, f.as_mut());
                res.push((label, t, n, (minflt() - m0) / reps as u64));
            }
            drop(paths);
            for (label, t, n, f) in res {
                println!("{name}\t{label}\t{round}\t{t:.6}\t{n}\t{:.1}\t{f}", n as f64 / t / 1e6);
            }
        }
    }
}
