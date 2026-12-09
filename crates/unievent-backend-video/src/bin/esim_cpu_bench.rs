use std::collections::HashMap;
use std::io::Write;
use std::time::Instant;

use unievent_backend_video::esim::{lin_log_lut, Esim, EsimEvent, EsimModel};

fn main() {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    let m: HashMap<String, String> = raw.chunks(2).map(|kv| (kv[0].trim_start_matches("--").to_string(), kv.get(1).cloned().unwrap_or_default())).collect();
    let get = |k: &str| m.get(k).cloned();
    let w: u16 = get("w").expect("--w").parse().unwrap();
    let h: u16 = get("h").expect("--h").parse().unwrap();
    let fps: f64 = get("fps").unwrap_or("30".into()).parse().unwrap();
    let threads: usize = get("threads").unwrap_or("1".into()).parse().unwrap();
    let reps: usize = get("reps").unwrap_or("3".into()).parse().unwrap();
    let thres: f32 = get("thres").unwrap_or("0.2".into()).parse().unwrap();
    let model = match get("model").as_deref() {
        Some("py") => EsimModel::Py,
        _ => EsimModel::Torch,
    };
    let lut: [f32; 256] = match get("lut") {
        Some(p) => {
            let b = std::fs::read(&p).expect("lut file");
            assert_eq!(b.len(), 1024, "lut file holds 256 f32 values");
            std::array::from_fn(|i| f32::from_le_bytes(b[4 * i..4 * i + 4].try_into().unwrap()))
        }
        None => lin_log_lut(20.0),
    };
    let data = std::fs::read(get("frames").expect("--frames")).expect("frames file");
    let n = w as usize * h as usize;
    assert_eq!(data.len() % n, 0);
    let nf = data.len() / n;
    let ts: Vec<f64> = (0..nf).map(|k| if model == EsimModel::Torch { (k as f64 / fps * 1e9).round() } else { k as f64 / fps }).collect();
    let mut rows = Vec::new();
    let mut last: Vec<EsimEvent> = Vec::new();
    for rep in 0..=reps {
        let mut s = Esim::new(model, w, h, thres, thres, 0.0, lut, threads).unwrap();
        let mut ev: Vec<EsimEvent> = Vec::new();
        let t1 = Instant::now();
        for k in 0..nf {
            s.push(&data[k * n..(k + 1) * n], ts[k], &mut ev).unwrap();
        }
        let secs = t1.elapsed().as_secs_f64();
        if rep > 0 {
            rows.push(format!("{{\"rep\": {rep}, \"secs\": {secs:.6}, \"events\": {}, \"events_per_s\": {:.1}, \"frames_per_s\": {:.2}}}", ev.len(), ev.len() as f64 / secs, (nf - 1) as f64 / secs));
            eprintln!("{}", rows.last().unwrap());
        }
        last = ev;
    }
    if let Some(p) = get("events") {
        let mut f = std::io::BufWriter::new(std::fs::File::create(p).unwrap());
        for e in &last {
            for v in [e.x as f64, e.y as f64, e.t, e.p as f64] {
                f.write_all(&v.to_le_bytes()).unwrap();
            }
        }
    }
    let out = get("out").expect("--out");
    let mut f = std::fs::File::create(out).unwrap();
    writeln!(f, "{{\"lib\": \"ours_cpu\", \"model\": \"{:?}\", \"threads\": {threads}, \"w\": {w}, \"h\": {h}, \"frames\": {nf}, \"fps\": {fps}, \"thres\": {thres}, \"runs\": [{}]}}", model, rows.join(", ")).unwrap();
}
