use std::collections::HashMap;
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use unievent_backend_video::{Params, Simulator};
use unievent_core::EventCD;
use unievent_sim_gpu::{GpuSimulator, Window};

fn arg(m: &HashMap<String, String>, k: &str) -> Option<String> {
    m.get(k).cloned()
}

fn main() {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    let mut m = HashMap::new();
    for kv in raw.chunks(2) {
        m.insert(kv[0].trim_start_matches("--").to_string(), kv.get(1).cloned().unwrap_or_default());
    }
    let frames_path = arg(&m, "frames").expect("--frames");
    let w: u16 = arg(&m, "w").expect("--w").parse().unwrap();
    let h: u16 = arg(&m, "h").expect("--h").parse().unwrap();
    let fps: f64 = arg(&m, "fps").unwrap_or("30".into()).parse().unwrap();
    let threads: usize = arg(&m, "threads").unwrap_or("1".into()).parse().unwrap();
    let interp: u32 = arg(&m, "interpolate").unwrap_or("1".into()).parse().unwrap();
    let modes: Vec<String> = arg(&m, "modes").unwrap_or("cpu,gpu_device,gpu_host,gpu_tensor".into()).split(',').map(String::from).collect();
    let out = PathBuf::from(arg(&m, "out").expect("--out"));
    let nvrtc: Vec<PathBuf> = arg(&m, "nvrtc").map(|s| vec![PathBuf::from(s)]).unwrap_or_default();
    let counts_path = arg(&m, "counts");
    let batch: usize = arg(&m, "batch").unwrap_or("1".into()).parse().unwrap();
    let mut p = match arg(&m, "profile").as_deref() {
        Some("clean") => Params::clean(),
        _ => Params::default(),
    };
    if let Some(t) = arg(&m, "thres") {
        let t: f64 = t.parse().unwrap();
        p.pos_thres = t;
        p.neg_thres = t;
    }
    p.v2e_slots = arg(&m, "refractory").as_deref() == Some("v2e");
    p.interpolate = interp;
    p.seed = 1;
    let data = std::fs::read(&frames_path).expect("frames file");
    let n = w as usize * h as usize;
    assert!(data.len() % n == 0, "frames file is not a whole number of {w}x{h} frames");
    let nf = data.len() / n;
    let ts: Vec<i64> = (0..nf).map(|k| (k as f64 * 1e6 / fps).round() as i64).collect();
    let mut rows = Vec::new();
    let mut reference: Option<Vec<EventCD>> = None;
    for mode in &modes {
        let mut ev: Vec<EventCD> = Vec::new();
        let (secs, setup, total, extra) = match mode.as_str() {
            "cpu" => {
                let mut q = p;
                q.threads = threads;
                let t0 = Instant::now();
                let mut s = Simulator::new(w, h, q).unwrap();
                let setup = t0.elapsed().as_secs_f64();
                let t1 = Instant::now();
                for k in 0..nf {
                    s.push(ts[k], &data[k * n..(k + 1) * n], &mut ev).unwrap();
                }
                (t1.elapsed().as_secs_f64(), setup, ev.len(), format!("\"threads\": {threads}"))
            }
            "gpu_device" | "gpu_host" | "gpu_tensor" => {
                let t0 = Instant::now();
                let mut s = GpuSimulator::new(0, w, h, p, &nvrtc).unwrap();
                let setup = t0.elapsed().as_secs_f64();
                let bin_us = 50_000i64;
                let bins = ((ts[nf - 1] / bin_us) + 1) as u32;
                if mode == "gpu_tensor" {
                    s.set_window(Some(Window { t_begin: 0, bin_us, bins })).unwrap();
                }
                let mut total = 0usize;
                let t1 = Instant::now();
                let mut k = 0;
                while k < nf {
                    let e = (k + batch).min(nf);
                    let frames = &data[k * n..e * n];
                    match mode.as_str() {
                        "gpu_host" => s.push_batch(&ts[k..e], frames, &mut ev).unwrap(),
                        _ => total += s.push_frames(&ts[k..e], frames).unwrap().iter().sum::<usize>(),
                    }
                    k = e;
                }
                s.sync().unwrap();
                let secs = t1.elapsed().as_secs_f64();
                let st = s.stats().unwrap();
                let mut extra = format!("\"batch\": {batch}, \"on\": {}, \"off\": {}, \"dropped\": {}", st.on, st.off, st.refractory_dropped);
                if mode == "gpu_tensor" {
                    let tens = s.tensor().unwrap();
                    let sum: f64 = tens.iter().map(|v| *v as f64).sum();
                    extra += &format!(", \"tensor_bins\": {bins}, \"bin_us\": {bin_us}, \"tensor_sum\": {sum}");
                    total = sum as usize;
                }
                if mode == "gpu_host" {
                    total = ev.len();
                }
                (secs, setup, total, extra)
            }
            other => panic!("mode {other}"),
        };
        let mut parity = String::from("null");
        if !ev.is_empty() {
            match &reference {
                None => reference = Some(ev.clone()),
                Some(r) => {
                    let same = r.len() == ev.len() && r.iter().zip(&ev).all(|(a, b)| a == b);
                    let mut ca: HashMap<(u16, u16, i16), i64> = HashMap::new();
                    for e in r {
                        *ca.entry((e.x, e.y, e.p)).or_default() += 1;
                    }
                    for e in &ev {
                        *ca.entry((e.x, e.y, e.p)).or_default() -= 1;
                    }
                    let cells = ca.values().filter(|v| **v != 0).count();
                    let absdiff: i64 = ca.values().map(|v| v.abs()).sum();
                    parity = format!("{{\"identical_list\": {same}, \"ref_events\": {}, \"events\": {}, \"cells_differ\": {cells}, \"abs_count_diff\": {absdiff}}}", r.len(), ev.len());
                }
            }
        }
        if let (Some(cp), true) = (&counts_path, !ev.is_empty()) {
            let mut c = vec![0u32; 2 * n];
            for e in &ev {
                c[(e.y as usize * w as usize + e.x as usize) * 2 + e.p as usize] += 1;
            }
            let bytes: Vec<u8> = c.iter().flat_map(|v| v.to_le_bytes()).collect();
            std::fs::write(format!("{cp}.{mode}.u32"), bytes).unwrap();
        }
        rows.push(format!(
            "{{\"mode\": \"{mode}\", \"frames\": {nf}, \"secs\": {secs:.6}, \"setup_secs\": {setup:.4}, \"frames_per_s\": {:.2}, \"events\": {total}, \"events_per_s\": {:.1}, {extra}, \"parity_vs_first\": {parity}}}",
            (nf - 1) as f64 / secs,
            total as f64 / secs
        ));
        eprintln!("{}", rows.last().unwrap());
    }
    let mut f = std::fs::File::create(&out).unwrap();
    writeln!(f, "{{\"frames_file\": \"{frames_path}\", \"w\": {w}, \"h\": {h}, \"fps\": {fps}, \"interpolate\": {interp}, \"v2e_slots\": {}, \"profile\": \"{}\", \"runs\": [{}]}}", p.v2e_slots, arg(&m, "profile").unwrap_or("default".into()), rows.join(", ")).unwrap();
}
