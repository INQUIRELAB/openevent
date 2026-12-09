use unievent_gpu::cmax::{default_levels, default_refine, Camera, CmaxGpu, Level, Model, Refine};
use unievent_gpu::Format;

struct Rng(u64);

impl Rng {
    fn f(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

fn evt3(ev: &[(i64, u16, u16, u8)]) -> Vec<u8> {
    let mut w: Vec<u16> = vec![];
    let (mut th, mut tl, mut y) = (-1i64, -1i64, -1i32);
    for &(t, x, yy, p) in ev {
        if t >> 12 != th {
            th = t >> 12;
            w.push(0x8000 | (th & 0xFFF) as u16);
            tl = -1;
        }
        if t & 0xFFF != tl {
            tl = t & 0xFFF;
            w.push(0x6000 | tl as u16);
        }
        if yy as i32 != y {
            y = yy as i32;
            w.push(yy & 0x7FF);
        }
        w.push(0x2000 | ((p as u16) << 11) | (x & 0x7FF));
    }
    w.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn rot(b: [f64; 3], th: [f64; 3]) -> [f64; 3] {
    let a = (th[0] * th[0] + th[1] * th[1] + th[2] * th[2]).sqrt();
    if a < 1e-12 {
        return b;
    }
    let k = [th[0] / a, th[1] / a, th[2] / a];
    let (s, c) = a.sin_cos();
    let kb = (k[0] * b[0] + k[1] * b[1] + k[2] * b[2]) * (1.0 - c);
    let cr = [k[1] * b[2] - k[2] * b[1], k[2] * b[0] - k[0] * b[2], k[0] * b[1] - k[1] * b[0]];
    [b[0] * c + cr[0] * s + k[0] * kb, b[1] * c + cr[1] * s + k[1] * kb, b[2] * c + cr[2] * s + k[2] * kb]
}

fn events(model: Model, truth: [f64; 3], windows: i64, l: i64) -> Vec<(i64, u16, u16, u8)> {
    let (w, h, f, cx, cy) = (240.0, 180.0, 200.0, 120.0, 90.0);
    let mut r = Rng(7);
    let pts: Vec<[f64; 2]> = (0..300).map(|_| [r.f() * w, r.f() * h]).collect();
    let mut ev = vec![];
    for j in 0..windows {
        let tm = (j * l) as f64 + 0.5 * l as f64;
        for _ in 0..6000 {
            let t = (j * l) as f64 + r.f() * l as f64;
            let dt = (t - tm) * 1e-6;
            let p = pts[(r.f() * pts.len() as f64) as usize];
            let (u, v) = match model {
                Model::Rotation => {
                    let b = rot([(p[0] - cx) / f, (p[1] - cy) / f, 1.0], [-truth[0] * dt, -truth[1] * dt, -truth[2] * dt]);
                    (f * b[0] / b[2] + cx, f * b[1] / b[2] + cy)
                }
                Model::Translation => (p[0] + truth[0] * dt, p[1] + truth[1] * dt),
            };
            let (x, y) = (u.round(), v.round());
            if x >= 0.0 && y >= 0.0 && x < w && y < h {
                ev.push((t as i64, x as u16, y as u16, (r.f() > 0.5) as u8));
            }
        }
    }
    ev.sort_by_key(|e| e.0);
    ev
}

fn scene(model: Model, truth: [f64; 3], windows: i64, l: i64) -> Vec<u8> {
    evt3(&events(model, truth, windows, l))
}

fn run(model: Model, truth: [f64; 3], levels: &[Level], tol: f64) {
    let l = 50_000;
    let words = scene(model, truth, 4, l);
    let mut g = CmaxGpu::new(0, &[]).expect("a CUDA device");
    let (windows, events) = g.load_host(&words, Format::Evt3, 180, 240, Camera::pinhole(200.0, 200.0, 120.0, 90.0), l).unwrap();
    assert_eq!(windows, 4);
    let s = g.solve(model, levels).unwrap();
    assert_eq!(s.events.iter().sum::<u64>(), events);
    for wdx in 0..windows as usize {
        for a in 0..model.dims() {
            let got = s.params[wdx * model.dims() + a] as f64;
            assert!((got - truth[a]).abs() < tol, "window {wdx} axis {a}: {got} vs {}", truth[a]);
        }
    }
}

#[test]
fn rotation_recovers_known_angular_velocity() {
    run(Model::Rotation, [0.8, -1.2, 2.0], &default_levels(Model::Rotation), 0.1);
}

#[test]
fn translation_recovers_known_velocity() {
    run(Model::Translation, [180.0, -95.0, 0.0], &default_levels(Model::Translation), 4.0);
}

#[test]
fn rejects_even_grid() {
    let mut g = CmaxGpu::new(0, &[]).expect("a CUDA device");
    let words = scene(Model::Translation, [0.0; 3], 1, 50_000);
    g.load_host(&words, Format::Evt3, 180, 240, Camera::pinhole(200.0, 200.0, 120.0, 90.0), 50_000).unwrap();
    assert!(g.solve(Model::Translation, &[Level { n: 4, step: 1.0, downsample: 1, max_events: 0, blur: false, gate: 0.0 }]).is_err());
}

#[test]
fn refined_rotation_recovers_known_angular_velocity() {
    let l = 50_000;
    let truth = [0.8, -1.2, 2.0];
    let words = scene(Model::Rotation, truth, 4, l);
    let mut g = CmaxGpu::new(0, &[]).expect("a CUDA device");
    g.load_host(&words, Format::Evt3, 180, 240, Camera::pinhole(200.0, 200.0, 120.0, 90.0), l).unwrap();
    let s = g.solve_refined(Model::Rotation, &default_levels(Model::Rotation), &default_refine(Model::Rotation)).unwrap();
    for (i, got) in s.params.iter().enumerate() {
        assert!((*got as f64 - truth[i % 3]).abs() < 0.1, "entry {i}: {got}");
    }
}

#[test]
fn solve_from_scores_the_given_motion() {
    let l = 50_000;
    let words = scene(Model::Translation, [120.0, 40.0, 0.0], 2, l);
    let mut g = CmaxGpu::new(0, &[]).expect("a CUDA device");
    g.load_host(&words, Format::Evt3, 180, 240, Camera::pinhole(200.0, 200.0, 120.0, 90.0), l).unwrap();
    let one = [Level { n: 1, step: 1.0, downsample: 1, max_events: 0, blur: true, gate: 0.0 }];
    let at_truth = g.solve_from(Model::Translation, &[120.0, 40.0, 120.0, 40.0], &one).unwrap();
    assert_eq!(at_truth.params, vec![120.0, 40.0, 120.0, 40.0]);
    let off = g.solve_from(Model::Translation, &[60.0, -20.0, 60.0, -20.0], &one).unwrap();
    assert!(at_truth.score.iter().zip(&off.score).all(|(a, b)| a > b));
    assert!(g.solve_from(Model::Translation, &[0.0; 3], &one).is_err());
}

fn lv(n: u32, step: f32) -> Level {
    Level { n, step, downsample: 2, max_events: 0, blur: true, gate: 0.0 }
}

#[test]
fn neighbour_refine_recovers_rotation() {
    let l = 50_000;
    let truth = [0.8, -1.2, 2.0];
    let mut g = CmaxGpu::new(0, &[]).expect("a CUDA device");
    g.load_host(&scene(Model::Rotation, truth, 4, l), Format::Evt3, 180, 240, Camera::pinhole(200.0, 200.0, 120.0, 90.0), l).unwrap();
    let r = Refine { radius: 2, passes: 1, levels: vec![lv(5, 0.08), lv(5, 0.03)], local: vec![], gate: 0.0, sparse: 0.0 };
    let s = g.solve_refined(Model::Rotation, &default_levels(Model::Rotation), &r).unwrap();
    for (i, got) in s.params.iter().enumerate() {
        assert!((*got as f64 - truth[i % 3]).abs() < 0.1, "entry {i}: {got}");
    }
}

#[test]
fn partial_last_window_is_solved_on_its_own_span() {
    let l = 50_000;
    let truth = [0.0, 0.0, 3.0];
    let ev: Vec<_> = events(Model::Rotation, truth, 4, l).into_iter().filter(|e| e.0 < 3 * l + l / 2).collect();
    let mut g = CmaxGpu::new(0, &[]).expect("a CUDA device");
    let (windows, _) = g.load_host(&evt3(&ev), Format::Evt3, 180, 240, Camera::pinhole(200.0, 200.0, 120.0, 90.0), l).unwrap();
    assert_eq!(windows, 4);
    let s = g.solve(Model::Rotation, &default_levels(Model::Rotation)).unwrap();
    assert!((s.params[11] as f64 - 3.0).abs() < 0.3, "last window z rate {}", s.params[11]);
}

#[test]
fn sparse_window_is_searched_near_zero_only() {
    let l = 50_000;
    let truth = [0.0, 0.0, 4.0];
    let mut k = 0u64;
    let ev: Vec<_> = events(Model::Rotation, truth, 4, l)
        .into_iter()
        .filter(|e| {
            k += 1;
            e.0 / l != 2 || k % 50 == 0
        })
        .collect();
    let mut g = CmaxGpu::new(0, &[]).expect("a CUDA device");
    g.load_host(&evt3(&ev), Format::Evt3, 180, 240, Camera::pinhole(200.0, 200.0, 120.0, 90.0), l).unwrap();
    let s = g.solve_refined(Model::Rotation, &default_levels(Model::Rotation), &default_refine(Model::Rotation)).unwrap();
    assert!((s.params[5] as f64 - 4.0).abs() < 0.1 && (s.params[11] as f64 - 4.0).abs() < 0.1);
    assert!(s.params[6..9].iter().all(|v| v.abs() <= 0.8), "sparse window {:?}", &s.params[6..9]);
}
