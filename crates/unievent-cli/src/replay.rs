use std::io;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{channel, sync_channel, Receiver, Sender, SyncSender, TrySendError};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};
use unievent_backend_imx636::fake::FakeLink;
use unievent_backend_imx636::usb::UsbLink;
use unievent_backend_imx636::protocol::TRANSFER_BYTES;
use unievent_backend_imx636::{Link, Stream};

pub struct Plan {
    pub payload: Vec<u8>,
    pub cuts: Vec<(usize, usize, i64, usize, usize)>,
    pub th: Vec<usize>,
    pub period_us: i64,
    pub phi: u16,
    pub loops: usize,
    pub speed: f64,
    pub t0: i64,
    pub span_us: i64,
    pub events_per_loop: u64,
}

impl Plan {
    pub fn load(path: &str, transfer: usize, speed: f64, wall_secs: f64, cut_us: i64) -> io::Result<Plan> {
        let mut all = std::fs::read(path)?;
        let mut pos = 0usize;
        while all.get(pos) == Some(&b'%') {
            let nl = all[pos..].iter().position(|&c| c == b'\n').map_or(all.len(), |n| pos + n + 1);
            let line = &all[pos..nl];
            pos = nl;
            if line.starts_with(b"% end") {
                break;
            }
        }
        all.drain(..pos);
        let even = all.len() / 2 * 2;
        all.truncate(even);
        let payload = all;
        let (mut high, mut low, mut loops, mut seen) = (0i64, 0i64, 0i64, false);
        let mut th = Vec::new();
        let mut cuts = Vec::new();
        let mut events = 0u64;
        let mut t0 = None;
        let (mut a, mut i0, mut k) = (0usize, 0usize, 0usize);
        let mut ts: Option<i64> = None;
        while k < payload.len() {
            let w = u16::from_le_bytes([payload[k], payload[k + 1]]);
            match w >> 12 {
                0x8 => {
                    let v = i64::from(w & 0x0FFF);
                    if seen && v < high {
                        loops += 1;
                    }
                    high = v;
                    low = 0;
                    seen = true;
                    th.push(k);
                }
                0x6 => low = i64::from(w & 0x0FFF),
                0x2 if seen => events += 1,
                0x4 if seen => events += u64::from((w & 0x0FFF).count_ones()),
                0x5 if seen => events += u64::from((w & 0x00FF).count_ones()),
                _ => {}
            }
            k += 2;
            let t = if seen { (loops << 24) | (high << 12) | low } else { -1 };
            if seen && ts.is_none() {
                ts = Some(t);
            }
            if k - a >= transfer || k == payload.len() || ts.is_some_and(|s| t - s >= cut_us) {
                if seen && t0.is_none() {
                    t0 = Some(t);
                }
                cuts.push((a, k, t, i0, th.len()));
                (a, i0, ts) = (k, th.len(), None);
            }
        }
        let t0 = t0.ok_or_else(|| io::Error::other("no TIME_HIGH in the replay file"))?;
        for c in cuts.iter_mut() {
            if c.2 < t0 {
                c.2 = t0;
            }
        }
        let span_us = cuts.last().map_or(0, |c| c.2) - t0;
        let phi = (span_us / 4096 + 2) as u16;
        let period_us = i64::from(phi) * 4096;
        let want = (wall_secs * speed * 1e6) as i64;
        let loops = ((want + period_us - 1) / period_us).max(1) as usize;
        Ok(Plan { payload, cuts, th, period_us, phi, loops, speed, t0, span_us, events_per_loop: events })
    }

    pub fn wall_secs(&self) -> f64 {
        ((self.loops as i64 - 1) * self.period_us + self.span_us) as f64 / self.speed / 1e6
    }

    pub fn sched_ns(&self, t_us: i64) -> i64 {
        ((t_us - self.t0) as f64 * 1000.0 / self.speed) as i64
    }
}

#[derive(Default)]
pub struct Shared {
    pub start: OnceLock<Instant>,
    pub tid: AtomicU64,
    pub late_max_ns: AtomicU64,
    pub late_over_1ms: AtomicU64,
    pub delivered: AtomicU64,
    pub done: AtomicBool,
    pub src_ticks: AtomicU64,
    pub src_overrun_bytes: AtomicU64,
    pub stalls: Mutex<Vec<[i64; 9]>>,
    pub drop_log: Mutex<Vec<(u64, u64)>>,
    pub gaps: Mutex<Vec<[i64; 7]>>,
}

pub struct ReplayLink {
    ctl: FakeLink,
    plan: Arc<Plan>,
    sh: Arc<Shared>,
}

impl ReplayLink {
    pub fn new(plan: Arc<Plan>, sh: Arc<Shared>) -> Self {
        ReplayLink { ctl: FakeLink::new(Vec::new(), 2), plan, sh }
    }
}

pub enum AnyLink {
    Usb(UsbLink),
    Replay(ReplayLink),
}

impl Link for AnyLink {
    fn sensor_type(&mut self) -> io::Result<u8> {
        match self {
            AnyLink::Usb(l) => l.sensor_type(),
            AnyLink::Replay(l) => l.ctl.sensor_type(),
        }
    }
    fn command(&mut self, request: &[u8]) -> io::Result<Vec<u8>> {
        match self {
            AnyLink::Usb(l) => l.command(request),
            AnyLink::Replay(l) => l.ctl.command(request),
        }
    }
    fn sleep_us(&mut self, us: u32) {
        match self {
            AnyLink::Usb(l) => l.sleep_us(us),
            AnyLink::Replay(l) => l.ctl.sleep_us(us),
        }
    }
    fn stream(&mut self) -> io::Result<Box<dyn Stream>> {
        match self {
            AnyLink::Usb(l) => l.stream(),
            AnyLink::Replay(l) => Ok(Box::new(ReplayStream { ctl: l.ctl.clone(), plan: l.plan.clone(), sh: l.sh.clone(), rx: None, back: None, last: None })),
        }
    }
    fn versions(&mut self) -> Vec<(String, String)> {
        match self {
            AnyLink::Usb(l) => l.versions(),
            AnyLink::Replay(_) => vec![("transport".into(), "replay".into())],
        }
    }
}

pub const SRC_QUEUE: usize = 32;

fn src_queue() -> usize {
    std::env::var("REPLAY_SRC_QUEUE").ok().and_then(|v| v.parse().ok()).unwrap_or(SRC_QUEUE)
}

struct ReplayStream {
    ctl: FakeLink,
    plan: Arc<Plan>,
    sh: Arc<Shared>,
    rx: Option<Receiver<Vec<u8>>>,
    back: Option<Sender<Vec<u8>>>,
    last: Option<(Instant, [i64; 5])>,
}

impl Stream for ReplayStream {
    fn next(&mut self, out: &mut Vec<u8>, timeout: Duration) -> io::Result<bool> {
        if self.rx.is_none() {
            if !self.ctl.state().streaming() {
                std::thread::sleep(timeout.min(Duration::from_millis(1)));
                return Ok(false);
            }
            let (tx, rx) = sync_channel::<Vec<u8>>(src_queue());
            let (back, pool) = channel::<Vec<u8>>();
            let (plan, sh) = (self.plan.clone(), self.sh.clone());
            std::thread::Builder::new().name("replay-source".into()).spawn(move || source(&plan, &sh, &tx, &pool))?;
            (self.rx, self.back) = (Some(rx), Some(back));
        }
        let t_in = Instant::now();
        if let Some((t_ret, u)) = self.last {
            let g = (t_in - t_ret).as_nanos() as i64;
            if g > 2_000_000 {
                let ru = usage();
                if let (Ok(mut v), Some(st)) = (self.sh.gaps.lock(), self.sh.start.get()) {
                    v.push([(t_in - *st).as_nanos() as i64, g, ru[0] - u[0], ru[1] - u[1], ru[2] - u[2], ru[3] - u[3], ru[4] - u[4]]);
                }
            }
        }
        match self.rx.as_ref().map(|r| r.recv_timeout(timeout)) {
            Some(Ok(v)) => {
                out.extend_from_slice(&v);
                if let Some(b) = &self.back {
                    let _ = b.send(v);
                }
                self.last = Some((Instant::now(), usage()));
                Ok(true)
            }
            _ => {
                self.last = None;
                Ok(false)
            }
        }
    }
}

fn source(p: &Plan, sh: &Shared, tx: &SyncSender<Vec<u8>>, pool: &Receiver<Vec<u8>>) {
    sh.tid.store(gettid(), Ordering::SeqCst);
    pin_source();
    let spin = std::env::var("REPLAY_SPIN").is_ok_and(|v| v == "1");
    let skip: std::collections::HashSet<usize> = std::env::var("REPLAY_DROPS").ok().and_then(|f| std::fs::read_to_string(f).ok()).map_or_else(Default::default, |s| s.lines().filter_map(|l| l.split(',').next().and_then(|v| v.trim().parse().ok())).collect());
    let mut pre: Vec<Vec<u8>> = (0..src_queue() + 8)
        .map(|_| {
            let mut v = vec![1u8; TRANSFER_BYTES];
            v.clear();
            v
        })
        .collect();
    let start = *sh.start.get_or_init(Instant::now);
    let n = p.cuts.len();
    let (mut ret, mut last) = (None::<Instant>, usage());
    for j in 0..n * p.loops {
        let (c, l) = (j % n, j / n);
        let (a, b, tend, i0, i1) = p.cuts[c];
        if skip.contains(&j) {
            continue;
        }
        let due = start + Duration::from_nanos(p.sched_ns(tend + l as i64 * p.period_us).max(0) as u64);
        let now = Instant::now();
        if now < due {
            let wait = due - now;
            if !spin && wait > Duration::from_micros(300) {
                std::thread::sleep(wait - Duration::from_micros(150));
            }
            while Instant::now() < due {
                std::hint::spin_loop();
            }
        } else {
            let late = (now - due).as_nanos() as u64;
            sh.late_max_ns.fetch_max(late, Ordering::Relaxed);
            if late > 1_000_000 {
                sh.late_over_1ms.fetch_add(1, Ordering::Relaxed);
            }
            if late > 500_000 {
                let ru = usage();
                let d: Vec<i64> = ru.iter().zip(last.iter()).map(|(x, y)| x - y).collect();
                let outside = ret.map_or(0, |r: Instant| (now - r).as_nanos() as i64);
                if let Ok(mut v) = sh.stalls.lock() {
                    v.push([j as i64, late as i64, outside, 0, d[0], d[1], d[2], d[3], d[4]]);
                }
            }
        }
        let mut v = pool.try_recv().ok().or_else(|| pre.pop()).unwrap_or_else(|| Vec::with_capacity(TRANSFER_BYTES));
        v.clear();
        v.extend_from_slice(&p.payload[a..b]);
        if l > 0 {
            let add = (l as u32 * u32::from(p.phi)) & 0x0FFF;
            for &k in &p.th[i0..i1] {
                let o = k - a;
                let w = u16::from_le_bytes([v[o], v[o + 1]]);
                let x = 0x8000 | ((u32::from(w & 0x0FFF) + add) & 0x0FFF) as u16;
                v[o..o + 2].copy_from_slice(&x.to_le_bytes());
            }
        }
        let len = v.len() as u64;
        match tx.try_send(v) {
            Ok(()) => {}
            Err(TrySendError::Full(_)) => {
                sh.src_overrun_bytes.fetch_add(len, Ordering::Relaxed);
                if let Ok(mut d) = sh.drop_log.lock() {
                    d.push((j as u64, (Instant::now() - start).as_nanos() as u64));
                }
            }
            Err(TrySendError::Disconnected(_)) => break,
        }
        sh.delivered.fetch_add(1, Ordering::Relaxed);
        ret = Some(Instant::now());
        last = usage();
    }
    sh.src_ticks.store(cpu_ticks(Some(sh.tid.load(Ordering::SeqCst))), Ordering::SeqCst);
    sh.done.store(true, Ordering::SeqCst);
}

#[cfg(target_os = "linux")]
fn gettid() -> u64 {
    unsafe { libc::syscall(libc::SYS_gettid) as u64 }
}

#[cfg(not(target_os = "linux"))]
fn gettid() -> u64 {
    0
}

#[cfg(not(target_os = "linux"))]
fn pin_source() {}

#[cfg(target_os = "linux")]
fn pin_source() {
    let Some(cpu) = std::env::var("REPLAY_SRC_CPU").ok().and_then(|v| v.parse::<usize>().ok()) else { return };
    let rc = unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_SET(cpu, &mut set);
        libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set)
    };
    eprintln!("replay source pinned to cpu {cpu}: rc {rc}");
}

pub fn cpu_ticks(tid: Option<u64>) -> u64 {
    let path = match tid {
        Some(t) => format!("/proc/self/task/{t}/stat"),
        None => "/proc/self/stat".into(),
    };
    let s = std::fs::read_to_string(path).unwrap_or_default();
    let rest = s.rsplit_once(')').map_or("", |r| r.1);
    let f: Vec<&str> = rest.split_whitespace().collect();
    let g = |i: usize| f.get(i).and_then(|v| v.parse::<u64>().ok()).unwrap_or(0);
    g(11) + g(12)
}

#[cfg(target_os = "linux")]
pub fn ticks_per_s() -> f64 {
    unsafe { libc::sysconf(libc::_SC_CLK_TCK) as f64 }
}

#[cfg(not(target_os = "linux"))]
pub fn ticks_per_s() -> f64 {
    100.0
}

#[cfg(not(target_os = "linux"))]
fn usage() -> [i64; 5] {
    [0; 5]
}

#[cfg(target_os = "linux")]
fn usage() -> [i64; 5] {
    let mut u: libc::rusage = unsafe { std::mem::zeroed() };
    unsafe { libc::getrusage(libc::RUSAGE_THREAD, &mut u) };
    let wait = std::fs::read_to_string("/proc/thread-self/schedstat").ok().and_then(|s| s.split_whitespace().nth(1).and_then(|v| v.parse::<i64>().ok())).unwrap_or(0);
    [u.ru_minflt as i64, u.ru_majflt as i64, u.ru_nvcsw as i64, u.ru_nivcsw as i64, wait]
}

pub fn dump_stalls(sh: &Shared, path: &str) -> io::Result<()> {
    let v = sh.stalls.lock().map(|v| v.clone()).unwrap_or_default();
    let mut s = String::from("chunk,late_ns,since_prev_ns,unused,minflt,majflt,nvcsw,nivcsw,runq_wait_ns\n");
    for r in v {
        s.push_str(&r.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","));
        s.push('\n');
    }
    std::fs::write(path, s)?;
    let d = sh.drop_log.lock().map(|v| v.clone()).unwrap_or_default();
    let mut s = String::from("chunk,wall_ns\n");
    for (j, n) in d {
        s.push_str(&format!("{j},{n}\n"));
    }
    std::fs::write(path.replace("replay_stalls", "replay_drops"), s)?;
    let g = sh.gaps.lock().map(|v| v.clone()).unwrap_or_default();
    let mut s = String::from("wall_ns,gap_ns,minflt,majflt,nvcsw,nivcsw,runq_wait_ns\n");
    for r in g {
        s.push_str(&r.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","));
        s.push('\n');
    }
    std::fs::write(path.replace("replay_stalls", "replay_gaps"), s)
}
