use std::collections::HashMap;
use std::fmt::Write as _;
use std::time::Instant;

use unievent_gpu::cmax::{default_levels, Camera, CmaxGpu, Level, Model, Refine};
use unievent_gpu::Format;

fn levels(v: &str) -> Vec<Level> {
    v.split(',')
        .map(|l| {
            let q: Vec<&str> = l.split(':').collect();
            Level {
                n: q[0].parse().unwrap(),
                step: q[1].parse().unwrap(),
                downsample: q[2].parse().unwrap(),
                max_events: q.get(3).map_or(0, |v| v.parse().unwrap()),
                blur: q.get(4).is_some_and(|v| *v == "b"),
                gate: q.get(5).map_or(0.0, |v| v.parse().unwrap()),
            }
        })
        .collect()
}

fn main() {
    let a: HashMap<String, String> = std::env::args().skip(1).filter_map(|s| s.split_once('=').map(|(k, v)| (k.to_string(), v.to_string()))).collect();
    let get = |k: &str| a.get(k).unwrap_or_else(|| panic!("missing {k}=")).clone();
    let words = std::fs::read(get("words")).expect("read words");
    let w: u32 = get("w").parse().unwrap();
    let h: u32 = get("h").parse().unwrap();
    let c: Vec<f32> = get("cam").split(',').map(|x| x.parse().unwrap()).collect();
    let mut cam = Camera::pinhole(c[0], c[1], c[2], c[3]);
    if c.len() == 9 {
        cam.k1 = c[4];
        cam.k2 = c[5];
        cam.p1 = c[6];
        cam.p2 = c[7];
        cam.k3 = c[8];
    }
    let window: i64 = get("window_us").parse().unwrap();
    let model = if get("model") == "rotation" { Model::Rotation } else { Model::Translation };
    let reps: usize = a.get("reps").map_or(3, |s| s.parse().unwrap());
    let device: i32 = a.get("device").map_or(0, |s| s.parse().unwrap());
    let lv: Vec<Level> = a.get("levels").map_or_else(|| default_levels(model), |v| levels(v));
    let refine: Option<Refine> = a.get("refine").map(|v| {
        let q: Vec<&str> = v.split(':').collect();
        Refine {
            radius: q[0].parse().unwrap(),
            passes: q[1].parse().unwrap(),
            levels: if q[1] == "0" { vec![] } else { levels(&get("rlevels")) },
            local: a.get("local").map_or_else(Vec::new, |v| levels(v)),
            gate: q.get(2).map_or(0.0, |v| v.parse().unwrap()),
            sparse: q.get(3).map_or(0.0, |v| v.parse().unwrap()),
        }
    });
    let init: Option<Vec<f32>> = a.get("init").map(|p| std::fs::read(p).expect("read init").chunks(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect());
    let t = Instant::now();
    let mut g = CmaxGpu::new(device, &[]).expect("gpu");
    let init_s = t.elapsed().as_secs_f64();
    let mut loads = vec![];
    let mut solves = vec![];
    let mut sol = None;
    for _ in 0..reps {
        let t = Instant::now();
        g.load_host(&words, Format::Evt3, h, w, cam, window).expect("load");
        loads.push(t.elapsed().as_secs_f64());
        let t = Instant::now();
        sol = Some(
            match (&init, &refine) {
                (Some(v), _) => g.solve_from(model, v, &lv),
                (None, Some(r)) => g.solve_refined(model, &lv, r),
                (None, None) => g.solve(model, &lv),
            }
            .expect("solve"),
        );
        solves.push(t.elapsed().as_secs_f64());
    }
    let sol = sol.unwrap();
    let mut o = String::new();
    write!(o, "{{\"windows\":{},\"events\":{},\"window_us\":{window},\"init_s\":{init_s},\"load_s\":{:?},\"solve_s\":{:?},\"levels\":\"{:?}\",\"refine\":\"{:?}\",\"dims\":{},\"params\":{:?},\"score\":{:?},\"win_events\":{:?}}}", g.windows(), g.events(), loads, solves, lv, refine, sol.dims, sol.params, sol.score, sol.events).unwrap();
    std::fs::write(get("out"), o).expect("write out");
    let best = solves.iter().cloned().fold(f64::INFINITY, f64::min);
    println!("windows {} events {} solve_min_s {best:.4} solves_per_s {:.1} load_min_s {:.4}", g.windows(), g.events(), g.windows() as f64 / best, loads.iter().cloned().fold(f64::INFINITY, f64::min));
}
