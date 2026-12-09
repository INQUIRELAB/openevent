use super::*;
use std::time::Instant;

const SAT_FROM: &str = "if (!closed && b >= cutoff) return;";
const SAT_TO: &str = "if (b >= (closed ? 255u : cutoff)) return;";

fn nvrtc() -> Vec<PathBuf> {
    std::env::var("NVRTC").ok().map(|s| vec![PathBuf::from(s)]).unwrap_or_default()
}

fn env_or<T: std::str::FromStr>(k: &str, v: T) -> T {
    std::env::var(k).ok().and_then(|s| s.parse().ok()).unwrap_or(v)
}

struct Dev(u64);

impl Drop for Dev {
    fn drop(&mut self) {
        if let Ok(d) = driver() {
            unsafe {
                (d.free)(self.0);
            }
        }
    }
}

unsafe fn alloc(n: usize) -> Dev {
    let d = driver().unwrap();
    let mut p = 0u64;
    d.check((d.alloc)(&mut p, n.max(256)), "cuMemAlloc").unwrap();
    Dev(p)
}

unsafe fn upload(b: &[u8]) -> Dev {
    let d = driver().unwrap();
    let p = alloc(b.len());
    d.check((d.htod_sync)(p.0, b.as_ptr() as *const c_void, b.len()), "cuMemcpyHtoD").unwrap();
    p
}

unsafe fn download(p: u64, v: &mut [u8]) {
    let d = driver().unwrap();
    d.check((d.dtoh)(v.as_mut_ptr() as Ptr, p, v.len(), std::ptr::null_mut()), "cuMemcpyDtoHAsync").unwrap();
    d.check((d.sync)(std::ptr::null_mut()), "cuStreamSynchronize").unwrap();
}

fn sync() {
    let d = driver().unwrap();
    unsafe { d.check((d.sync)(std::ptr::null_mut()), "cuStreamSynchronize").unwrap() };
}

fn sat_src() -> String {
    assert!(SRC.contains(SAT_FROM));
    SRC.replace(SAT_FROM, SAT_TO)
}

fn input(data: u64, bytes: u64, format: Format, sh: u32, sw: u32, h: u32, w: u32, f: u32, cutoff: u32, closed: bool) -> Input {
    Input { data, bytes, format, sensor_height: sh, sensor_width: sw, height: h, width: w, downsample: f, bins: 10, cutoff, closed, window_us: 50_000 }
}

fn planted(n: usize) -> Vec<u8> {
    let mut w: Vec<u16> = vec![(8 << 12) | 1, 5, (6 << 12) | 100];
    w.extend(std::iter::repeat_n((2 << 12) | (1 << 11) | 7, n));
    w.iter().flat_map(|v| v.to_le_bytes()).collect()
}

#[test]
fn recon_source_holds_decode_scans_and_fills() {
    assert!(RECON_SRC.starts_with(SRC));
    for k in ["k_off", "k_vox", "k_hpf", "k_stats", "k_s3"] {
        assert!(RECON_SRC.contains(&format!("__global__ void {k}(")));
    }
}

#[test]
#[ignore]
fn recon_source_compiles() {
    let nv = nvrtc();
    RvtGpu::with_source(0, &nv, RECON_SRC).unwrap();
}

#[test]
fn shared_decode_header_leads_the_source() {
    assert!(SRC.starts_with(EVT3_DECODE));
    assert!(EVT3_DECODE.contains("evt3_walk_vec") && EVT3_DECODE.contains("evt3_segment"));
    assert!(!include_str!("rvt.cu").contains("decode("));
}

#[test]
#[ignore]
fn planted_hot_cell_matches_official_rvt() {
    let nv = nvrtc();
    let mut gpu = RvtGpu::new(0, &nv).unwrap();
    let mut sat = RvtGpu::with_source(0, &nv, &sat_src()).unwrap();
    let (s, bins) = (16u32, 10usize);
    let plane = (s * s) as usize;
    let cell = 2 * bins * plane;
    let at = bins * plane + 5 * s as usize + 7;
    let out = unsafe { alloc(cell) };
    let mut host = vec![0u8; cell];
    for n in [1usize, 10, 255, 256, 257, 266, 300, 511, 512] {
        let raw = planted(n);
        let dev = unsafe { upload(&raw) };
        for closed in [true, false] {
            for cutoff in [10u32, 50] {
                for (name, g, want) in [
                    ("shipped", &mut gpu, if closed { (n % 256).min(cutoff as usize) } else { n.min(cutoff as usize) }),
                    ("exact", &mut sat, n.min(cutoff as usize)),
                ] {
                    let i = input(dev.0, raw.len() as u64, Format::Evt3, s, s, s, s, 1, cutoff, closed);
                    let plan = unsafe { g.plan(&i, 0).unwrap() };
                    assert_eq!(plan, Plan::Windows { windows: 1, events: n as u64 }, "{name} n={n}");
                    unsafe {
                        g.fill(out.0, 0, 1, 0).unwrap();
                        download(out.0, &mut host);
                    }
                    let got = host[at] as usize;
                    let rest: usize = host.iter().enumerate().filter(|(k, v)| *k != at && **v != 0).count();
                    println!("{name} closed={closed} cutoff={cutoff} n={n}: got {got} want {want}");
                    assert_eq!(got, want, "{name} closed={closed} cutoff={cutoff} n={n}");
                    assert_eq!(rest, 0);
                }
            }
        }
    }
}

struct Geo {
    format: Format,
    sh: u32,
    sw: u32,
    h: u32,
    w: u32,
    f: u32,
}

fn geo() -> Geo {
    let format = if std::env::var("FMT").as_deref() == Ok("dat") { Format::Dat } else { Format::Evt3 };
    Geo { format, sh: env_or("SH", 240), sw: env_or("SW", 304), h: env_or("HO", 240), w: env_or("WO", 304), f: env_or("F", 1) }
}

fn files() -> Vec<String> {
    let list = std::env::var("LIST").expect("LIST names a file with one recording path per line");
    std::fs::read_to_string(list).unwrap().lines().map(str::trim).filter(|l| !l.is_empty()).map(String::from).collect()
}

fn header_len(path: &str, format: Format) -> usize {
    use std::io::Read;
    let mut b = vec![0u8; 1 << 16];
    let n = std::fs::File::open(path).unwrap().read(&mut b).unwrap();
    let b = &b[..n];
    let mut at = 0usize;
    while at < b.len() && b[at] == b'%' {
        at += b[at..].iter().position(|&c| c == b'\n').map(|p| p + 1).unwrap_or(b.len() - at);
    }
    if format == Format::Dat {
        at += 2;
    }
    at
}

fn payload(path: &str, format: Format) -> Vec<u8> {
    let b = std::fs::read(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    b[header_len(path, format)..].to_vec()
}

const WDIFF: &str = r#"
extern "C" __global__ void k_wdiff(const unsigned char *a, const unsigned char *b, long long cell, unsigned int *diff, unsigned int *full) {
    long long w = blockIdx.y;
    const unsigned char *x = a + w * cell, *y = b + w * cell;
    unsigned int d = 0, f = 0;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < cell; i += (long long)gridDim.x * blockDim.x) {
        unsigned char p = x[i], q = y[i];
        d += p != q;
        f += q == 255;
    }
    d = __reduce_add_sync(0xFFFFFFFFu, d);
    f = __reduce_add_sync(0xFFFFFFFFu, f);
    if ((threadIdx.x & 31) == 0) {
        if (d) atomicAdd(diff + w, d);
        if (f) atomicAdd(full + w, f);
    }
}
"#;

#[derive(Default, Clone, Copy)]
struct Tally {
    windows: u64,
    windows_diff: u64,
    cells_diff: u64,
    windows_255: u64,
    cells_255: u64,
    fallback: u64,
}

#[test]
#[ignore]
fn recorded_windows_census() {
    let nv = nvrtc();
    let g = geo();
    let old_src = std::fs::read_to_string(std::env::var("OLD_SRC").expect("OLD_SRC names the shipped rvt.cu")).unwrap();
    let mut old = RvtGpu::with_source(0, &nv, &old_src).unwrap();
    let mut new = RvtGpu::with_source(0, &nv, &(SRC.to_string() + WDIFF)).unwrap();
    let mut sat = RvtGpu::with_source(0, &nv, &sat_src()).unwrap();
    let d = driver().unwrap();
    let kdiff = unsafe {
        let mut p: Ptr = std::ptr::null_mut();
        d.check((d.function)(&mut p, new.module, c"k_wdiff".as_ptr()), "k_wdiff").unwrap();
        p
    };
    let chunk: u64 = env_or("CHUNK", 128);
    let cell = 2 * 10 * g.h as u64 * g.w as u64;
    let (ba, bb, cnt) = unsafe { (alloc((chunk * cell) as usize), alloc((chunk * cell) as usize), alloc((chunk * 8) as usize)) };
    let mut hc = vec![0u32; 2 * chunk as usize];
    let names = ["refactor_closed_c10", "refactor_open_c10", "wrap_vs_exact_c255", "wrap_vs_exact_c10"];
    let pairs: Vec<usize> = std::env::var("PAIRS").map(|s| s.split(',').map(|x| x.parse().unwrap()).collect()).unwrap_or(vec![0, 1, 2, 3]);
    let mut tally = [Tally::default(); 4];
    let list = files();
    let t0 = Instant::now();
    for (fi, path) in list.iter().enumerate() {
        let raw = payload(path, g.format);
        let len = raw.len();
        let dev = unsafe { upload(&raw) };
        drop(raw);
        for &pi in &pairs {
            let (cutoff, closed) = [(10u32, true), (10, false), (255, true), (10, true)][pi];
            let i = input(dev.0, len as u64, g.format, g.sh, g.sw, g.h, g.w, g.f, cutoff, closed);
            let (a, b) = if pi < 2 { (&mut old as *mut RvtGpu, &mut new as *mut RvtGpu) } else { (&mut new as *mut RvtGpu, &mut sat as *mut RvtGpu) };
            let (a, b) = unsafe { (&mut *a, &mut *b) };
            let pa = unsafe { a.plan(&i, 0).unwrap() };
            let pb = unsafe { b.plan(&i, 0).unwrap() };
            assert_eq!(pa, pb, "{path} plan differs for {}", names[pi]);
            let Plan::Windows { windows, .. } = pa else {
                println!("{{\"stage\":\"fallback\",\"path\":\"{path}\",\"pair\":\"{}\",\"plan\":\"{pa:?}\"}}", names[pi]);
                tally[pi].fallback += 1;
                continue;
            };
            let mut at = 0;
            while at < windows {
                let n = chunk.min(windows - at);
                unsafe {
                    a.fill(ba.0, at, n, 0).unwrap();
                    b.fill(bb.0, at, n, 0).unwrap();
                    d.check((d.memset)(cnt.0, 0, (n * 8) as usize, std::ptr::null_mut()), "memset").unwrap();
                    let (pa, pb, pc, pf) = (ba.0, bb.0, cnt.0, cnt.0 + n * 4);
                    let mut args = [arg(&pa), arg(&pb), arg(&cell), arg(&pc), arg(&pf)];
                    d.check((d.launch)(kdiff, 64, n as u32, 1, 256, 1, 1, 0, std::ptr::null_mut(), args.as_mut_ptr(), std::ptr::null_mut()), "k_wdiff").unwrap();
                    let bytes = std::slice::from_raw_parts_mut(hc.as_mut_ptr() as *mut u8, (n * 8) as usize);
                    download(cnt.0, bytes);
                }
                for k in 0..n as usize {
                    let (dc, fc) = (hc[k] as u64, hc[n as usize + k] as u64);
                    tally[pi].windows_diff += (dc > 0) as u64;
                    tally[pi].cells_diff += dc;
                    tally[pi].windows_255 += (fc > 0) as u64;
                    tally[pi].cells_255 += fc;
                }
                at += n;
            }
            tally[pi].windows += windows;
        }
        println!("{{\"stage\":\"file\",\"i\":{fi},\"path\":\"{path}\",\"s\":{:.1}}}", t0.elapsed().as_secs_f64());
    }
    let mut out = String::from("{\"stage\":\"census\",\"files\":");
    out += &format!("{},\"seconds\":{:.1}", list.len(), t0.elapsed().as_secs_f64());
    for &pi in &pairs {
        let t = tally[pi];
        out += &format!(
            ",\"{}\":{{\"windows\":{},\"windows_diff\":{},\"cells_diff\":{},\"windows_255\":{},\"cells_255\":{},\"fallback\":{}}}",
            names[pi], t.windows, t.windows_diff, t.cells_diff, t.windows_255, t.cells_255, t.fallback
        );
    }
    out += "}";
    println!("{out}");
    if let Ok(p) = std::env::var("OUT") {
        std::fs::write(p, &out).unwrap();
    }
    assert_eq!(tally[0].windows_diff + tally[1].windows_diff, 0);
}

#[test]
#[ignore]
fn recorded_windows_speed() {
    let nv = nvrtc();
    let g = geo();
    let old_src = std::fs::read_to_string(std::env::var("OLD_SRC").expect("OLD_SRC names the shipped rvt.cu")).unwrap();
    let mut arms = [RvtGpu::with_source(0, &nv, &old_src).unwrap(), RvtGpu::new(0, &nv).unwrap()];
    let reps: usize = env_or("REPS", 7);
    let chunk: u64 = env_or("CHUNK", 512);
    let cell = 2 * 10 * g.h as u64 * g.w as u64;
    let out = unsafe { alloc((chunk * cell) as usize) };
    let raws: Vec<Vec<u8>> = files().iter().map(|p| payload(p, g.format)).collect();
    let devs: Vec<Dev> = raws.iter().map(|r| unsafe { upload(r) }).collect();
    let mut times = [Vec::new(), Vec::new()];
    let mut total = 0u64;
    for rep in 0..=reps {
        for k in if rep % 2 == 0 { [0, 1] } else { [1, 0] } {
            let a = &mut arms[k];
            sync();
            let t = Instant::now();
            let mut wins = 0u64;
            for (r, d) in raws.iter().zip(&devs) {
                let i = input(d.0, r.len() as u64, g.format, g.sh, g.sw, g.h, g.w, g.f, 10, true);
                let Plan::Windows { windows, .. } = (unsafe { a.plan(&i, 0).unwrap() }) else { continue };
                let mut at = 0;
                while at < windows {
                    let n = chunk.min(windows - at);
                    unsafe { a.fill(out.0, at, n, 0).unwrap() };
                    at += n;
                }
                wins += windows;
            }
            sync();
            let s = t.elapsed().as_secs_f64();
            if rep > 0 {
                times[k].push(s);
            }
            total = wins;
        }
    }
    let med = |v: &mut Vec<f64>| {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[v.len() / 2]
    };
    let (mo, mn) = (med(&mut times[0].clone()), med(&mut times[1].clone()));
    let out = format!(
        "{{\"stage\":\"speed\",\"windows\":{total},\"reps\":{reps},\"old_s\":{:?},\"new_s\":{:?},\"old_wps_median\":{:.0},\"new_wps_median\":{:.0},\"ratio_new_over_old\":{:.4}}}",
        times[0], times[1], total as f64 / mo, total as f64 / mn, mo / mn
    );
    println!("{out}");
    if let Ok(p) = std::env::var("OUT") {
        std::fs::write(p, &out).unwrap();
    }
}
