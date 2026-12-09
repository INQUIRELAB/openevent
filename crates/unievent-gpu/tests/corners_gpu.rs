use unievent_corners::{Efast, Harris};
use unievent_gpu::corners::{CornersGpu, Detector};
use unievent_gpu::Format;

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 >> 33
    }
}

fn synth(n: usize, w: usize, h: usize, seed: u64) -> (Vec<i64>, Vec<i64>, Vec<i64>, Vec<i64>) {
    let mut r = Lcg(seed);
    let (mut x, mut y, mut p, mut t) = (vec![], vec![], vec![], vec![]);
    let mut tt = 0i64;
    for k in 0..n {
        tt += (r.next() % 3) as i64;
        let cx = (8 + k * 200 / n) % w;
        let cy = (6 + k * 90 / n) % h;
        let on = r.next() % 10 < 7;
        let xi = if on { (cx + (r.next() % 9) as usize).min(w - 1) } else { (r.next() % w as u64) as usize };
        let yi = if on { (cy + (r.next() % 9) as usize).min(h - 1) } else { (r.next() % h as u64) as usize };
        x.push(xi as i64);
        y.push(yi as i64);
        p.push((r.next() % 2) as i64);
        t.push(tt);
    }
    (x, y, p, t)
}

fn dat(x: &[i64], y: &[i64], p: &[i64], t: &[i64]) -> Vec<u8> {
    let mut b = Vec::with_capacity(t.len() * 8);
    for i in 0..t.len() {
        b.extend_from_slice(&(t[i] as u32).to_le_bytes());
        b.extend_from_slice(&((x[i] | (y[i] << 14) | (p[i] << 28)) as u32).to_le_bytes());
    }
    b
}

fn gpu() -> Option<CornersGpu> {
    match CornersGpu::new(0, &[]) {
        Ok(g) => Some(g),
        Err(e) if std::env::var_os("CORNERS_GPU_REQUIRED").is_some() => panic!("{e}"),
        Err(_) => None,
    }
}

fn flags(g: &CornersGpu, run: &unievent_gpu::corners::CornerRun) -> Vec<bool> {
    let mut f = vec![0u8; run.events as usize];
    g.download(run.flags, &mut f).unwrap();
    f.into_iter().map(|v| v != 0).collect()
}

const HARRIS: Detector = Detector::Harris { threshold: 0.0, scale: 1e-3, time_offset: 0 };

#[test]
fn gpu_corners_equal_cpu_corners_on_synthetic_dat() {
    let Some(mut g) = gpu() else { return };
    let (w, h) = (346, 260);
    let (x, y, p, t) = synth(700_000, w, h, 11);
    let words = dat(&x, &y, &p, &t);
    let mut want = vec![false; t.len()];
    let ne = Efast::new(w, h).run(&x, &y, &p, &t, &mut want).unwrap();
    let run = g.run_host(&words, Format::Dat, h as u32, w as u32, Detector::Efast).unwrap();
    assert_eq!(run.events as usize, t.len());
    assert_eq!(run.corners as usize, ne);
    assert!(ne > 0);
    assert_eq!(flags(&g, &run), want);
    g.reset();
    let mut want = vec![false; t.len()];
    let nh = Harris::new(w, h, 0.0, 1e-3, 0).run(&x, &y, &p, &t, &mut want).unwrap();
    let run = g.run_host(&words, Format::Dat, h as u32, w as u32, HARRIS).unwrap();
    assert_eq!(run.corners as usize, nh);
    assert_eq!(flags(&g, &run), want);
}

#[test]
fn gpu_batches_carry_the_surface() {
    let Some(mut g) = gpu() else { return };
    let (w, h) = (240, 180);
    let (x, y, p, t) = synth(300_000, w, h, 12);
    for det in [Detector::Efast, HARRIS] {
        g.reset();
        let whole = g.run_host(&dat(&x, &y, &p, &t), Format::Dat, h as u32, w as u32, det).unwrap();
        let fw = flags(&g, &whole);
        g.reset();
        let mut got = vec![];
        for (a, b) in [(0usize, 70_001usize), (70_001, 220_000), (220_000, 300_000)] {
            let r = g.run_host(&dat(&x[a..b], &y[a..b], &p[a..b], &t[a..b]), Format::Dat, h as u32, w as u32, det).unwrap();
            got.extend(flags(&g, &r));
        }
        assert_eq!(got, fw);
    }
}

#[test]
fn gpu_rejects_time_going_backwards() {
    let Some(mut g) = gpu() else { return };
    let (x, y, p) = (vec![10i64, 11], vec![10i64, 10], vec![0i64, 0]);
    let e = g.run_host(&dat(&x, &y, &p, &[5, 4]), Format::Dat, 32, 32, Detector::Efast).unwrap_err();
    assert!(e.0.contains("backwards"), "{e}");
}

#[test]
fn gpu_corners_equal_cpu_corners_on_raw_file() {
    let Some(path) = std::env::var_os("CORNERS_RAW") else { return };
    let Some(mut g) = gpu() else { return };
    let data = std::fs::read(path).unwrap();
    let mut pos = 0;
    while data.get(pos) == Some(&b'%') {
        pos += data[pos..].iter().position(|&c| c == b'\n').unwrap() + 1;
    }
    let body = &data[pos..pos + (data.len() - pos) / 2 * 2];
    let (h, w) = (720usize, 1280usize);
    for det in [Detector::Efast, HARRIS] {
        g.reset();
        let run = g.run_host(body, Format::Evt3, h as u32, w as u32, det).unwrap();
        let n = run.events as usize;
        let mut q = vec![0u8; n * 4];
        let mut tb = vec![0u8; n * 8];
        g.download(run.xyp, &mut q).unwrap();
        g.download(run.times, &mut tb).unwrap();
        let q: Vec<u32> = q.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        let t: Vec<i64> = tb.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect();
        let x: Vec<i64> = q.iter().map(|v| (v & 0x3FFF) as i64).collect();
        let y: Vec<i64> = q.iter().map(|v| ((v >> 14) & 0x3FFF) as i64).collect();
        let p: Vec<i64> = q.iter().map(|v| (v >> 28) as i64).collect();
        let mut want = vec![false; n];
        let nc = match det {
            Detector::Efast => Efast::new(w, h).run(&x, &y, &p, &t, &mut want).unwrap(),
            Detector::Harris { .. } => Harris::new(w, h, 0.0, 1e-3, 0).run(&x, &y, &p, &t, &mut want).unwrap(),
        };
        assert_eq!(run.corners as usize, nc);
        assert_eq!(flags(&g, &run), want);
    }
}
