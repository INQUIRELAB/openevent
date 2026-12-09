//! The Linux body of the `unattended` example.

use std::io;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use unievent_backend::harness::{Delivered, Stimulus};
use unievent_backend_genx320::device::{Bus, DeviceIdentity, Ops};
use unievent_backend_genx320::v4l2::{I2c, V4l2Device, I2C_BUS};
use unievent_backend_genx320::{heap_path, Genx320, Options};
use unievent_capture::FrameMeta;
use unievent_session::{Builder, Config, Item, Lane, LostBy, Policy, Supervise};

/// The device with an `EIO` forced at each of `at` (since the start), once each.
struct Forced {
    d: V4l2Device,
    t0: Instant,
    at: Vec<Duration>,
    forced: Arc<std::sync::atomic::AtomicU64>,
}

impl Stimulus for Forced {
    type Meta = FrameMeta;
    fn advance(&mut self, deadline: Instant) -> io::Result<Delivered> {
        if self.at.first().is_some_and(|&a| self.t0.elapsed() >= a) {
            self.at.remove(0);
            self.forced.fetch_add(1, Ordering::SeqCst);
            return Err(io::Error::from_raw_os_error(libc::EIO));
        }
        self.d.advance(deadline)
    }
    fn held(&self) -> Option<(&[u8], FrameMeta)> {
        self.d.held()
    }
}

impl Ops for Forced {
    fn restart(&mut self) -> io::Result<()> {
        self.d.restart()
    }
    fn halt(&mut self) {
        self.d.halt()
    }
    fn now_us(&mut self) -> i64 {
        self.d.now_us()
    }
    fn read(&mut self, reg: u16) -> io::Result<u32> {
        self.d.read(reg)
    }
    fn write(&mut self, reg: u16, value: u32) -> io::Result<()> {
        self.d.write(reg, value)
    }
    fn guarantees(&mut self) -> unievent_capture::SourceGuarantees {
        self.d.guarantees()
    }
    fn identity(&mut self) -> DeviceIdentity {
        self.d.identity()
    }
    fn bus(&mut self) -> Option<Box<dyn Bus>> {
        self.d.bus()
    }
    fn cleared(&mut self) -> bool {
        self.d.cleared()
    }
}

/// What one consumer saw: items in order (seqs strictly rising), packets, seqs lost by the lane and by the source,
/// uncertain suffixes, and the reason it ended.
#[derive(Default, Debug)]
struct Seen {
    packets: u64,
    lane_lost: u64,
    source_lost: u64,
    source_runs: u64,
    uncertain: u64,
    out_of_order: u64,
    first_loss: Option<(u64, u64)>,
    last: u64,
    boots: u64,
    ended: Option<String>,
}

impl Seen {
    fn see(&mut self, it: &Item, boot: &mut Option<u64>) {
        let (first, last) = match it {
            Item::Packet(d) => {
                self.packets += 1;
                if *boot != Some(d.boot.0) {
                    (*boot, self.boots) = (Some(d.boot.0), self.boots + 1);
                }
                (d.seq, d.seq)
            }
            Item::Lost { first, last, by } => {
                match by {
                    LostBy::Lane => self.lane_lost += last - first + 1,
                    LostBy::Source => (self.source_lost, self.source_runs) = (self.source_lost + last - first + 1, self.source_runs + 1),
                }
                self.first_loss.get_or_insert((*first, *last));
                (*first, *last)
            }
            Item::Skipped { first, last, lost } => {
                self.lane_lost += lost;
                if *lost > 0 { self.first_loss.get_or_insert((*first, *last)); }
                (*first, *last)
            }
            Item::Uncertain { .. } => {
                self.uncertain += 1;
                return;
            }
            Item::Ended(r) => {
                self.ended = Some(format!("{r:?}"));
                return;
            }
        };
        if first <= self.last && self.last != 0 {
            self.out_of_order += 1;
        }
        self.last = self.last.max(last);
    }
    fn json(&self) -> String {
        format!(
            "{{\"packets\":{},\"lane_lost\":{},\"source_lost\":{},\"source_runs\":{},\"uncertain\":{},\"out_of_order\":{},\"first_loss\":{:?},\"last_seq\":{},\"boots\":{},\"ended\":{:?}}}",
            self.packets, self.lane_lost, self.source_lost, self.source_runs, self.uncertain, self.out_of_order, self.first_loss.map(|(a, b)| [a, b]), self.last, self.boots, self.ended
        )
    }
}

fn arg(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1).cloned())
}

pub fn main() {
    let args: Vec<String> = std::env::args().collect();
    let secs: u64 = arg(&args, "--secs").map_or(60, |v| v.parse().expect("--secs N"));
    let fail_at: Vec<Duration> = arg(&args, "--fail-at").map_or(Vec::new(), |v| v.split(',').map(|s| Duration::from_secs(s.parse().expect("--fail-at S,S"))).collect());
    let viewer_secs: u64 = arg(&args, "--viewer-secs").map_or(300, |v| v.parse().expect("--viewer-secs S"));
    let forced = Arc::new(std::sync::atomic::AtomicU64::new(0));
    let i2c = I2c::open(I2C_BUS).ok();
    // the receiver's counters read before the device streams, so the boot's start is counted
    let rx = args.iter().any(|a| a == "--receiver").then(|| {
        let mut r = unievent_capture::csi2::Reader::open(&unievent_capture::csi2::find_regs());
        let before = r.read().ok();
        (r, before)
    });
    let d = V4l2Device::open("/dev/video0", 32, &heap_path("vidbuf_cached"), i2c).expect("the V4L2 stream");
    let t0 = Instant::now();
    let mut b = Genx320::new(Forced { d, t0, at: fail_at.clone(), forced: Arc::clone(&forced) }, Options::default()).expect("the backend");
    if let Some((r, before)) = rx {
        b = match before {
            Some(s) => b.with_receiver_from(r, s),
            None => b.with_receiver(r),
        };
    }
    let mut builder = Builder::new(Config::default()).expect("the session");
    builder.supervise(Supervise::default());
    let viewer = Lane { credits: 64, control: 32, policy: Policy::DropOldest };
    builder.spare(viewer.credits + viewer.control).expect("the viewer's spare");
    let ledger = builder.subscribe("ledger", Lane { credits: 512, control: 128, policy: Policy::Required { fail: false } }).expect("the ledger lane");
    let s = builder.start(b);
    let done = Arc::new(AtomicBool::new(false));
    let reader = {
        let done = Arc::clone(&done);
        std::thread::spawn(move || {
            let (mut seen, mut boot) = (Seen::default(), None);
            loop {
                match ledger.recv(Duration::from_millis(200)) {
                    Ok(it) => {
                        let end = matches!(it, Item::Ended(_));
                        seen.see(&it, &mut boot);
                        if end {
                            return seen;
                        }
                    }
                    Err(unievent_session::RecvError::Closed) => return seen,
                    Err(unievent_session::RecvError::Timeout) if done.load(Ordering::SeqCst) && seen.ended.is_some() => return seen,
                    Err(_) => {}
                }
            }
        })
    };
    let mut views = Vec::new();
    while t0.elapsed() < Duration::from_secs(secs) {
        // A viewer connects, reads for `viewer_secs` (or what is left), and disconnects.
        let sub = match s.subscribe("viewer", viewer) {
            Ok(sub) => sub,
            Err(e) => {
                views.push(format!("{{\"refused\":\"{e:?}\"}}"));
                std::thread::sleep(Duration::from_secs(1));
                continue;
            }
        };
        let (mut seen, mut boot, until) = (Seen::default(), None, Instant::now() + Duration::from_secs(viewer_secs));
        while Instant::now() < until && t0.elapsed() < Duration::from_secs(secs) {
            if let Ok(it) = sub.recv(Duration::from_millis(200)) {
                seen.see(&it, &mut boot);
            }
        }
        views.push(seen.json());
        drop(sub);
        std::thread::sleep(Duration::from_secs(1));
    }
    s.stop();
    done.store(true, Ordering::SeqCst);
    let h = s.finish(Duration::from_secs(10)).unwrap_or_else(|e| e.0);
    let seen = reader.join().expect("the ledger reader");
    println!(
        "{{\"secs\":{:.1},\"forced_errors\":{},\"restarts\":{},\"admitted\":{},\"source_lost\":{},\"starved\":{},\"tail\":\"{:?}\",\"live_at_end\":{},\"ledger\":{},\"ledger_lane\":\"{:?}\",\"viewers\":[{}]}}",
        t0.elapsed().as_secs_f64(),
        forced.load(Ordering::SeqCst),
        h.restarts,
        h.admitted,
        h.source_lost,
        h.starved,
        h.tail,
        h.live,
        seen.json(),
        h.lanes.first().map(|l| (l.delivered, l.lost, l.ended.clone())),
        views.join(",")
    );
}
