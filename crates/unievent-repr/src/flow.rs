#![allow(missing_docs)]
pub const FLOW_Q: i64 = 32768;
pub const FLOW_INVALID: (i32, i32) = (i32::MIN, i32::MIN);
const R: usize = 2;
const AGE: u32 = 192;
const CLIP: i32 = 4;
const TILE: usize = 64;

#[derive(Clone, Copy, Debug)]
pub struct NormalFlow {
    pub width: usize,
    pub height: usize,
    pub quantum_us: u32,
}

#[derive(Default, Clone, Copy)]
struct Moments {
    n: i64,
    x: i64,
    y: i64,
    xx: i64,
    xy: i64,
    yy: i64,
    z: i64,
    xz: i64,
    yz: i64,
}

fn rounded_ratio(num: i128, den: i128) -> i32 {
    let half = den / 2;
    ((num + if num < 0 { -half } else { half }) / den) as i32
}

fn finish(m: Moments) -> (i32, i32) {
    if m.n < 5 {
        return FLOW_INVALID;
    }
    let a = m.n * m.xx - m.x * m.x;
    let b = m.n * m.xy - m.x * m.y;
    let c = m.n * m.yy - m.y * m.y;
    let u = m.n * m.xz - m.x * m.z;
    let v = m.n * m.yz - m.y * m.z;
    let det = a * c - b * b;
    if det == 0 {
        return FLOW_INVALID;
    }
    let nx = (b * v - c * u) as i128;
    let ny = (b * u - a * v) as i128;
    let norm2 = nx * nx + ny * ny;
    if norm2 < (det as i128) * (det as i128) {
        return FLOW_INVALID;
    }
    let scale = FLOW_Q as i128 * det as i128;
    (rounded_ratio(scale * nx, norm2), rounded_ratio(scale * ny, norm2))
}

fn fit(surface: &[u32], pitch: usize, top: usize, t: u32) -> (i32, i32) {
    let mut age = [[0i32; 5]; 5];
    for (y, row) in age.iter_mut().enumerate() {
        for (x, a) in row.iter_mut().enumerate() {
            let d = t.wrapping_sub(surface[top + y * pitch + x]);
            *a = if d <= AGE { d as i32 } else { AGE as i32 + 1 };
        }
    }
    let lim = AGE as i32;
    let mut keep = [0u32; 5];
    for y in 0..5 {
        for x in 0..3 {
            let (a, b, c) = (age[y][x], age[y][x + 1], age[y][x + 2]);
            if a <= lim && b <= lim && c <= lim && (a + c - 2 * b).abs() <= CLIP {
                keep[y] |= 7 << x;
            }
        }
    }
    for x in 0..5 {
        for y in 0..3 {
            let (a, b, c) = (age[y][x], age[y + 1][x], age[y + 2][x]);
            if a <= lim && b <= lim && c <= lim && (a + c - 2 * b).abs() <= CLIP {
                keep[y] |= 1 << x;
                keep[y + 1] |= 1 << x;
                keep[y + 2] |= 1 << x;
            }
        }
    }
    if keep[2] & 4 == 0 {
        return FLOW_INVALID;
    }
    let mut m = Moments::default();
    for y in 0..5 {
        for x in 0..5 {
            if keep[y] & (1 << x) != 0 {
                let (dx, dy, z) = (x as i64 - 2, y as i64 - 2, age[y][x] as i64);
                m.n += 1;
                m.x += dx;
                m.y += dy;
                m.xx += dx * dx;
                m.xy += dx * dy;
                m.yy += dy * dy;
                m.z += z;
                m.xz += dx * z;
                m.yz += dy * z;
            }
        }
    }
    finish(m)
}

impl NormalFlow {
    pub fn new(width: usize, height: usize, quantum_us: u32) -> Self {
        assert!(quantum_us > 0);
        NormalFlow { width, height, quantum_us }
    }

    fn stamp(&self, t: u64) -> u32 {
        (t / self.quantum_us as u64) as u32 + AGE + 2
    }

    pub fn to_px_per_s(&self, f: (i32, i32)) -> Option<(f64, f64)> {
        if f == FLOW_INVALID {
            return None;
        }
        let k = 1e6 / (FLOW_Q as f64 * self.quantum_us as f64);
        Some((f.0 as f64 * k, f.1 as f64 * k))
    }

    pub fn run(&self, x: &[u16], y: &[u16], p: &[u8], t: &[u64], out: &mut [(i32, i32)]) {
        let pitch = self.width + 2 * R;
        let plane = (self.height + 2 * R) * pitch;
        let mut surface = vec![0u32; 2 * plane];
        for i in 0..t.len() {
            let ts = self.stamp(t[i]);
            let base = (p[i] != 0) as usize * plane;
            let top = base + y[i] as usize * pitch + x[i] as usize;
            surface[top + R * pitch + R] = ts;
            out[i] = fit(&surface, pitch, top, ts);
        }
    }

    pub fn run_parallel(&self, x: &[u16], y: &[u16], p: &[u8], t: &[u64], out: &mut [(i32, i32)], slab: usize, threads: usize) {
        let n = t.len();
        if n == 0 {
            return;
        }
        let tx = self.width.div_ceil(TILE);
        let ty = self.height.div_ceil(TILE);
        let stamps: Vec<u32> = t.iter().map(|&v| self.stamp(v)).collect();
        let slabs = n.div_ceil(slab);
        let warm: Vec<usize> = (0..slabs)
            .map(|s| {
                let th = stamps[s * slab].saturating_sub(AGE);
                stamps[..s * slab].partition_point(|&v| v < th)
            })
            .collect();
        let work = std::sync::Mutex::new(out.chunks_mut(slab).enumerate().collect::<Vec<_>>());
        std::thread::scope(|sc| {
            for _ in 0..threads.max(1) {
                sc.spawn(|| {
                    let pitch = TILE + 2 * R;
                    let mut surface = vec![0u32; (TILE + 2 * R) * pitch];
                    let mut buckets: Vec<Vec<u32>> = vec![Vec::new(); 2 * tx * ty];
                    loop {
                        let Some((s, chunk)) = work.lock().unwrap().pop() else { break };
                        let begin = s * slab;
                        let end = begin + chunk.len();
                        buckets.iter_mut().for_each(|v| v.clear());
                        for i in warm[s]..end {
                            let (xx, yy) = (x[i] as usize, y[i] as usize);
                            let (cx, cy) = (xx / TILE, yy / TILE);
                            let nx = if xx % TILE < R && cx > 0 { cx - 1 } else if xx % TILE >= TILE - R && cx + 1 < tx { cx + 1 } else { cx };
                            let ny = if yy % TILE < R && cy > 0 { cy - 1 } else if yy % TILE >= TILE - R && cy + 1 < ty { cy + 1 } else { cy };
                            let pol = (p[i] != 0) as usize;
                            let key = |gx: usize, gy: usize| (gy * tx + gx) * 2 + pol;
                            buckets[key(cx, cy)].push(i as u32);
                            if nx != cx {
                                buckets[key(nx, cy)].push(i as u32);
                            }
                            if ny != cy {
                                buckets[key(cx, ny)].push(i as u32);
                                if nx != cx {
                                    buckets[key(nx, ny)].push(i as u32);
                                }
                            }
                        }
                        for (k, list) in buckets.iter().enumerate() {
                            if list.is_empty() {
                                continue;
                            }
                            let tile = k / 2;
                            let (ox, oy) = (((tile % tx) * TILE) as i64, ((tile / tx) * TILE) as i64);
                            surface.iter_mut().for_each(|v| *v = 0);
                            for &iu in list {
                                let i = iu as usize;
                                let lx = x[i] as i64 - ox;
                                let ly = y[i] as i64 - oy;
                                let cell = (ly + R as i64) as usize * pitch + (lx + R as i64) as usize;
                                surface[cell] = stamps[i];
                                if i >= begin && lx >= 0 && ly >= 0 && lx < TILE as i64 && ly < TILE as i64 {
                                    chunk[i - begin] = fit(&surface, pitch, ly as usize * pitch + lx as usize, stamps[i]);
                                }
                            }
                        }
                    }
                });
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn edge(speed: f64, w: usize, h: usize) -> (Vec<u16>, Vec<u16>, Vec<u8>, Vec<u64>) {
        let mut ev: Vec<(u64, u16, u16)> = Vec::new();
        for yy in 0..h {
            for xx in 0..w {
                ev.push(((xx as f64 / speed * 1e6) as u64 + 1000, xx as u16, yy as u16));
            }
        }
        ev.sort();
        (ev.iter().map(|e| e.1).collect(), ev.iter().map(|e| e.2).collect(), vec![1; ev.len()], ev.iter().map(|e| e.0).collect())
    }

    #[test]
    fn moving_edge_speed_and_direction() {
        let (x, y, p, t) = edge(1000.0, 40, 20);
        let f = NormalFlow::new(40, 20, 32);
        let mut out = vec![FLOW_INVALID; t.len()];
        f.run(&x, &y, &p, &t, &mut out);
        let v: Vec<(f64, f64)> = out.iter().filter_map(|&o| f.to_px_per_s(o)).collect();
        assert!(v.len() > 100);
        let mut vx: Vec<f64> = v.iter().map(|a| a.0).collect();
        vx.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med = vx[vx.len() / 2];
        assert!((med - 1000.0).abs() < 50.0, "median vx {med}");
        assert!(v.iter().all(|a| a.1.abs() < 50.0));
    }

    #[test]
    fn unit_quantum_rejects_slow_edge() {
        let (x, y, p, t) = edge(1000.0, 40, 20);
        let f = NormalFlow::new(40, 20, 1);
        let mut out = vec![FLOW_INVALID; t.len()];
        f.run(&x, &y, &p, &t, &mut out);
        assert!(out.iter().all(|&o| o == FLOW_INVALID));
    }

    #[test]
    fn parallel_matches_sequential() {
        let (w, h) = (150usize, 130usize);
        let (x0, y0, _, t0) = edge(1500.0, w, h);
        let mut ev: Vec<(u64, u16, u16, u8)> = (0..t0.len()).map(|i| (t0[i], x0[i], y0[i], (y0[i] % 2) as u8)).collect();
        let mut s: u64 = 7;
        let span = *t0.last().unwrap();
        for _ in 0..ev.len() / 20 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ev.push(((s >> 20) % span, ((s >> 8) % w as u64) as u16, ((s >> 40) % h as u64) as u16, (s >> 63) as u8));
        }
        ev.sort_by_key(|e| e.0);
        let x: Vec<u16> = ev.iter().map(|e| e.1).collect();
        let y: Vec<u16> = ev.iter().map(|e| e.2).collect();
        let p: Vec<u8> = ev.iter().map(|e| e.3).collect();
        let t: Vec<u64> = ev.iter().map(|e| e.0).collect();
        let f = NormalFlow::new(w, h, 8);
        let mut a = vec![FLOW_INVALID; t.len()];
        let mut b = vec![FLOW_INVALID; t.len()];
        f.run(&x, &y, &p, &t, &mut a);
        f.run_parallel(&x, &y, &p, &t, &mut b, 4096, 4);
        assert!(a.iter().filter(|&&o| o != FLOW_INVALID).count() > 1000);
        assert_eq!(a, b);
    }
}
