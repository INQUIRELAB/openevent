#[cfg(target_arch = "aarch64")]
mod bench {
    use std::time::Instant;
    use unievent_evt::evt3_block::par::{decode_parallel, Columns};
    use unievent_evt::evt3_block::{decode, Cols, State, SLACK};

    const CAP: usize = 4096;
    const W: u32 = 1280;
    const H: u32 = 720;

    struct Perf([i32; 3]);

    impl Perf {
        fn open() -> Perf {
            let mut fds = [-1; 3];
            for (i, cfg) in [0u64, 1, 5].iter().enumerate() {
                let mut a = [0u64; 16];
                a[0] = 128u64 << 32;
                a[1] = *cfg;
                a[5] = 1 | 1 << 5 | 1 << 6;
                fds[i] = unsafe { libc::syscall(libc::SYS_perf_event_open, a.as_ptr(), 0, -1, -1, 0) as i32 };
            }
            Perf(fds)
        }
        fn on(&self) {
            for &f in &self.0 {
                if f >= 0 {
                    unsafe {
                        libc::ioctl(f, 0x2403, 0);
                        libc::ioctl(f, 0x2400, 0);
                    }
                }
            }
        }
        fn off(&self) -> [u64; 3] {
            let mut v = [0u64; 3];
            for (i, &f) in self.0.iter().enumerate() {
                if f >= 0 {
                    unsafe {
                        libc::ioctl(f, 0x2401, 0);
                        libc::read(f, (&mut v[i]) as *mut u64 as *mut libc::c_void, 8);
                    }
                }
            }
            v
        }
    }

    fn load(path: &str) -> Vec<u16> {
        let b = std::fs::read(path).expect("read");
        let mut pos = 0;
        while pos < b.len() && b[pos] == b'%' {
            let nl = b[pos..].iter().position(|&c| c == b'\n').map(|k| pos + k + 1).unwrap_or(b.len());
            let end = b[pos..nl].starts_with(b"% end");
            pos = nl;
            if end {
                break;
            }
        }
        b[pos..].chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()
    }

    fn fnv(h: u64, x: u16, y: u16, p: u8, t: i64) -> u64 {
        let h = (h ^ (x as u64 | (y as u64) << 16 | (p as u64) << 32)).wrapping_mul(0x100000001b3);
        (h ^ t as u64).wrapping_mul(0x100000001b3)
    }

    fn stream(w: &[u16], hash: bool) -> (u64, u64, u64) {
        let (mut bx, mut by, mut bp, mut bt) = (vec![0u16; CAP + SLACK], vec![0u16; CAP + SLACK], vec![0u8; CAP + SLACK], vec![0i64; CAP + SLACK]);
        let o = Cols { x: bx.as_mut_ptr(), y: by.as_mut_ptr(), p: bp.as_mut_ptr(), t: bt.as_mut_ptr() };
        let (mut s, mut pos) = (State::default(), 0);
        let (mut n, mut xs, mut h) = (0u64, 0u64, 0xcbf29ce484222325u64);
        while pos < w.len() {
            let k = unsafe { decode(w, &mut pos, &mut s, o, CAP + SLACK, W, H) };
            n += k as u64;
            if hash {
                for i in 0..k {
                    h = fnv(h, bx[i], by[i], bp[i], bt[i]);
                }
            }
            xs += bx[..k].iter().map(|&v| v as u64).sum::<u64>();
        }
        (n, xs, h)
    }

    fn summary(cols: &[Columns]) -> (u64, u64, u64) {
        let (mut n, mut xs, mut h) = (0u64, 0u64, 0xcbf29ce484222325u64);
        for c in cols {
            n += c.len() as u64;
            for i in 0..c.len() {
                h = fnv(h, c.x[i], c.y[i], c.p[i], c.t[i]);
                xs += c.x[i] as u64;
            }
        }
        (n, xs, h)
    }

    pub fn main() {
        let a: Vec<String> = std::env::args().collect();
        let path = &a[1];
        let mode = a[2].as_str();
        let reps: usize = a.get(3).map(|v| v.parse().unwrap()).unwrap_or(5);
        let warm: usize = a.get(4).map(|v| v.parse().unwrap()).unwrap_or(1);
        let threads: usize = std::env::var("THREADS").ok().map(|v| v.parse().unwrap()).unwrap_or(1);
        let w = load(path);
        let perf = Perf::open();
        let (mut ts, mut pc, mut res) = (Vec::new(), [0u64; 3], (0u64, 0u64, 0u64));
        for r in 0..warm + reps {
            perf.on();
            let t0 = Instant::now();
            let out = if mode == "mat" { Some(decode_parallel(&w, threads, W, H)) } else { None };
            let streamed = if out.is_none() { Some(stream(&w, mode == "hash")) } else { None };
            let el = t0.elapsed().as_secs_f64();
            pc = perf.off();
            if r >= warm {
                ts.push(el);
            }
            res = streamed.unwrap_or_else(|| summary(out.as_deref().unwrap()));
        }
        let mut so = ts.clone();
        so.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med = so[so.len() / 2];
        let tl: Vec<String> = ts.iter().map(|v| format!("{v:.6}")).collect();
        let (n, xs, h) = res;
        let h = if mode == "xsum" { 0xcbf29ce484222325 } else { h };
        let th = if mode == "mat" { threads } else { 1 };
        println!(
            "{{\"lib\":\"ours_rs\",\"mode\":\"{mode}\",\"threads\":{th},\"file\":\"{path}\",\"words\":{},\"events\":{n},\"x_sum\":{xs},\"hash\":\"{h:016x}\",\"reps\":{reps},\"median_s\":{med:.6},\"mev_per_s\":{:.3},\"times_s\":[{}],\"cycles\":{},\"instr\":{},\"brmiss\":{}}}",
            w.len(),
            n as f64 / med / 1e6,
            tl.join(","),
            pc[0],
            pc[1],
            pc[2]
        );
    }
}

fn main() {
    #[cfg(target_arch = "aarch64")]
    bench::main();
}
