use std::collections::HashMap;
use std::io::Write;
use std::time::Instant;

use unievent_sim_gpu::FastEsimGpu;

fn arg(m: &HashMap<String, String>, k: &str) -> Option<String> {
    m.get(k).cloned()
}

fn median(mut v: Vec<f64>) -> (f64, f64, f64) {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = v.len();
    (v[n / 2], v[n / 4], v[(3 * n) / 4])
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
    let thres: f32 = arg(&m, "thres").unwrap_or("0.2".into()).parse().unwrap();
    let reps: usize = arg(&m, "reps").unwrap_or("9".into()).parse().unwrap();
    let dump_events = arg(&m, "dump-events");
    let dump_tensor = arg(&m, "dump-tensor");

    let data = std::fs::read(&frames_path).expect("frames file");
    let hw = w as usize * h as usize;
    assert!(data.len() % hw == 0);
    let nf = data.len() / hw;
    let ts_ns: Vec<i64> = (0..nf).map(|k| ((k as f64 / fps) * 1e9).round() as i64).collect();
    let max_ts = *ts_ns.last().unwrap();
    let bin_ns = 50_000_000i64;
    let nbins = ((max_ts / bin_ns) + 1) as i32;

    let mut sim = FastEsimGpu::new(0, w, h, thres, thres, 20.0).expect("FastEsimGpu::new");
    sim.upload_frames(&data, &ts_ns, true).expect("upload_frames");

    let n_ev = sim.run_device(nf, max_ts, true, false, false).expect("warmup dev");
    let _ = sim.run_device(nf, max_ts, true, true, true).expect("warmup h2h");
    let _ = sim.run_host_pageable(&data, &ts_ns, true, false).expect("warmup page");
    let tens_sum = sim.run_tensor(nf, 0, bin_ns, nbins, true, false, true).expect("warmup tensor");
    let _ = sim.run_tensor(nf, 0, bin_ns, nbins, true, true, false).expect("warmup tensor h2d");

    let mut t_dev = Vec::with_capacity(reps);
    let mut t_h2d_pin = Vec::with_capacity(reps);
    let mut t_h2d_page = Vec::with_capacity(reps);
    let mut t_h2h_pin = Vec::with_capacity(reps);
    let mut t_tens_dev = Vec::with_capacity(reps);
    let mut t_tens_h2d = Vec::with_capacity(reps);

    for _ in 0..reps {
        let s = Instant::now();
        let c = sim.run_device(nf, max_ts, true, false, false).unwrap();
        assert_eq!(c, n_ev);
        t_dev.push(s.elapsed().as_secs_f64() * 1e3);

        let s = Instant::now();
        let c = sim.run_device(nf, max_ts, true, true, false).unwrap();
        assert_eq!(c, n_ev);
        t_h2d_pin.push(s.elapsed().as_secs_f64() * 1e3);

        let s = Instant::now();
        let c = sim.run_host_pageable(&data, &ts_ns, true, false).unwrap();
        assert_eq!(c, n_ev);
        t_h2d_page.push(s.elapsed().as_secs_f64() * 1e3);

        let s = Instant::now();
        let c = sim.run_device(nf, max_ts, true, true, true).unwrap();
        assert_eq!(c, n_ev);
        t_h2h_pin.push(s.elapsed().as_secs_f64() * 1e3);

        let s = Instant::now();
        let _ = sim.run_tensor(nf, 0, bin_ns, nbins, true, false, false).unwrap();
        t_tens_dev.push(s.elapsed().as_secs_f64() * 1e3);

        let s = Instant::now();
        let _ = sim.run_tensor(nf, 0, bin_ns, nbins, true, true, false).unwrap();
        t_tens_h2d.push(s.elapsed().as_secs_f64() * 1e3);
    }

    if let Some(path) = dump_events {
        let c = sim.run_device(nf, max_ts, true, false, false).unwrap();
        let pk = sim.download_packed(c).unwrap();
        let bytes = unsafe { std::slice::from_raw_parts(pk.as_ptr() as *const u8, pk.len() * 8) };
        let mut f = std::fs::File::create(&path).unwrap();
        f.write_all(bytes).unwrap();
    }
    if let Some(path) = dump_tensor {
        let _ = sim.run_tensor(nf, 0, bin_ns, nbins, true, false, false).unwrap();
        let tens = sim.download_tensor(nbins as usize).unwrap();
        let bytes = unsafe { std::slice::from_raw_parts(tens.as_ptr() as *const u8, tens.len() * 4) };
        let mut f = std::fs::File::create(&path).unwrap();
        f.write_all(bytes).unwrap();
    }

    let (m_dev, q1_dev, q3_dev) = median(t_dev);
    let (m_h2d_pin, q1_h2d_pin, q3_h2d_pin) = median(t_h2d_pin);
    let (m_h2d_page, q1_h2d_page, q3_h2d_page) = median(t_h2d_page);
    let (m_h2h_pin, q1_h2h_pin, q3_h2h_pin) = median(t_h2h_pin);
    let (m_tens_dev, q1_tens_dev, q3_tens_dev) = median(t_tens_dev);
    let (m_tens_h2d, q1_tens_h2d, q3_tens_h2d) = median(t_tens_h2d);

    println!(
        "{{\"frames\":{nf},\"w\":{w},\"h\":{h},\"fps\":{fps},\"events\":{n_ev},\"tensor_bins\":{nbins},\"tensor_sum\":{tens_sum},\
\"dev_sorted_ms\":{m_dev:.4},\"dev_sorted_iqr\":[{q1_dev:.4},{q3_dev:.4}],\"dev_sorted_fps\":{:.2},\
\"h2d_pin_ms\":{m_h2d_pin:.4},\"h2d_pin_iqr\":[{q1_h2d_pin:.4},{q3_h2d_pin:.4}],\"h2d_pin_fps\":{:.2},\
\"h2d_page_ms\":{m_h2d_page:.4},\"h2d_page_iqr\":[{q1_h2d_page:.4},{q3_h2d_page:.4}],\"h2d_page_fps\":{:.2},\
\"h2h_pin_ms\":{m_h2h_pin:.4},\"h2h_pin_iqr\":[{q1_h2h_pin:.4},{q3_h2h_pin:.4}],\"h2h_pin_fps\":{:.2},\
\"tensor_dev_ms\":{m_tens_dev:.4},\"tensor_dev_iqr\":[{q1_tens_dev:.4},{q3_tens_dev:.4}],\"tensor_dev_fps\":{:.2},\
\"tensor_h2d_pin_ms\":{m_tens_h2d:.4},\"tensor_h2d_pin_iqr\":[{q1_tens_h2d:.4},{q3_tens_h2d:.4}],\"tensor_h2d_pin_fps\":{:.2}}}",
        (nf - 1) as f64 / (m_dev * 1e-3),
        (nf - 1) as f64 / (m_h2d_pin * 1e-3),
        (nf - 1) as f64 / (m_h2d_page * 1e-3),
        (nf - 1) as f64 / (m_h2h_pin * 1e-3),
        (nf - 1) as f64 / (m_tens_dev * 1e-3),
        (nf - 1) as f64 / (m_tens_h2d * 1e-3),
    );
}
