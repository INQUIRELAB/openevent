//! The Linux body of the `clear_proof` example.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use unievent_backend_genx320::tx::{self, Regs, Stc};
use unievent_backend_genx320::v4l2::{genx320_stream_clearing, Clearing, I2c, I2C_BUS};
use unievent_backend_genx320::heap_path;

const EOF_MASK: u64 = 0xE000_00FF_0000_0000;
const EOF_MARK: u64 = 0xE000_0019_0000_0000;
/// EVT 2.1 word types: CD off, CD on, TIME_HIGH, EXT_TRIGGER, OTHERS, CONTINUED.
const TYPES: [u64; 6] = [0x0, 0x1, 0x8, 0xA, 0xE, 0xF];

#[derive(Default, Clone, Copy)]
struct Tally {
    frames: u64,
    markers: u64,
    no_marker: u64,
    error_flag: u64,
    zero_before_marker: u64,
    nonzero_after_zero: u64,
    marker_like_after_zero: u64,
    bad_type: u64,
    after_marker_nonzero: u64,
    /// Non-zero words between the marker and the first zero word, in all, and the first such word seen.
    after_marker_words: u64,
    after_marker_first: u64,
    /// Frames with a word between the marker and the first zero word that does not pass the end-of-frame test (data
    /// the clearing rule withholds), and such words in all.
    after_marker_other: u64,
    after_marker_other_words: u64,
    /// Bytes the clearing rule publishes (before each marker) and withholds (after a marker and the words after it
    /// that pass the end-of-frame test, to the last non-zero word; all of a frame without its marker).
    published_bytes: u64,
    withheld_bytes: u64,
    seq_gaps: u64,
    bytes_min: u64,
    bytes_max: u64,
    bytes_sum: u64,
}

impl Tally {
    fn violations(&self) -> u64 {
        self.zero_before_marker + self.nonzero_after_zero + self.marker_like_after_zero + self.bad_type
    }
    fn json(&self, label: &str, extra: &str) -> String {
        format!(
            "{{\"phase\":\"{label}\",\"frames\":{},\"markers\":{},\"no_marker\":{},\"error_flag\":{},\"zero_before_marker\":{},\"nonzero_after_zero\":{},\"marker_like_after_zero\":{},\"bad_type\":{},\"after_marker_nonzero\":{},\"after_marker_words\":{},\"after_marker_first\":\"{:#018x}\",\"after_marker_other\":{},\"after_marker_other_words\":{},\"published_bytes\":{},\"withheld_bytes\":{},\"violations\":{},\"seq_gaps\":{},\"frame_bytes_min\":{},\"frame_bytes_mean\":{},\"frame_bytes_max\":{}{extra}}}",
            self.frames, self.markers, self.no_marker, self.error_flag, self.zero_before_marker, self.nonzero_after_zero, self.marker_like_after_zero, self.bad_type, self.after_marker_nonzero, self.after_marker_words, self.after_marker_first, self.after_marker_other, self.after_marker_other_words, self.published_bytes, self.withheld_bytes, self.violations(), self.seq_gaps, self.bytes_min, self.bytes_sum / self.frames.max(1), self.bytes_max
        )
    }
    fn add(&mut self, o: &Tally) {
        let min = if self.frames == 0 { o.bytes_min } else if o.frames == 0 { self.bytes_min } else { self.bytes_min.min(o.bytes_min) };
        self.frames += o.frames;
        self.markers += o.markers;
        self.no_marker += o.no_marker;
        self.error_flag += o.error_flag;
        self.zero_before_marker += o.zero_before_marker;
        self.nonzero_after_zero += o.nonzero_after_zero;
        self.marker_like_after_zero += o.marker_like_after_zero;
        self.bad_type += o.bad_type;
        self.after_marker_nonzero += o.after_marker_nonzero;
        self.after_marker_words += o.after_marker_words;
        self.after_marker_other += o.after_marker_other;
        self.after_marker_other_words += o.after_marker_other_words;
        self.published_bytes += o.published_bytes;
        self.withheld_bytes += o.withheld_bytes;
        if self.after_marker_first == 0 {
            self.after_marker_first = o.after_marker_first;
        }
        self.seq_gaps += o.seq_gaps;
        self.bytes_min = min;
        self.bytes_max = self.bytes_max.max(o.bytes_max);
        self.bytes_sum += o.bytes_sum;
    }
}

/// Judges one frame's whole buffer; `used` is the driver's `bytesused`.
fn judge(t: &mut Tally, buf: &[u8], used: usize, error: bool) {
    let n = buf.len() / 8;
    let word = |i: usize| u64::from_le_bytes(buf[8 * i..8 * i + 8].try_into().unwrap());
    let marker = (0..n).find(|&i| word(i) & EOF_MASK == EOF_MARK);
    let zero = (0..n).find(|&i| word(i) == 0);
    t.frames += 1;
    t.error_flag += error as u64;
    let len = marker.map_or(used as u64, |m| 8 * m as u64);
    t.bytes_min = if t.frames == 1 { len } else { t.bytes_min.min(len) };
    t.bytes_max = t.bytes_max.max(len);
    t.bytes_sum += len;
    let written = (0..n).rev().find(|&i| word(i) != 0).map_or(0, |i| i + 1);
    match marker {
        Some(m) => {
            // the backend's rule with clearing: the marker alone is framing, every later word may be the sensor's
            t.published_bytes += 8 * m as u64;
            t.withheld_bytes += 8 * written.saturating_sub(m + 1) as u64;
        }
        None => t.withheld_bytes += 8 * written as u64,
    }
    match marker {
        Some(m) => {
            t.markers += 1;
            if zero.is_some_and(|z| z < m) {
                t.zero_before_marker += 1;
            }
            if (0..m).any(|i| !TYPES.contains(&(word(i) >> 60))) {
                t.bad_type += 1;
            }
            if m + 1 < n && word(m + 1) != 0 {
                t.after_marker_nonzero += 1;
                if t.after_marker_first == 0 {
                    t.after_marker_first = word(m + 1);
                }
                let end = zero.unwrap_or(n).max(m + 1);
                t.after_marker_words += (end - m - 1) as u64;
                let other = (m + 1..end).filter(|&i| word(i) & EOF_MASK != EOF_MARK).count() as u64;
                t.after_marker_other += (other > 0) as u64;
                t.after_marker_other_words += other;
            }
        }
        None => t.no_marker += 1,
    }
    if let Some(z) = zero {
        // every byte from the first zero word on, a partial last word included
        if buf[8 * z..].iter().any(|&b| b != 0) {
            t.nonzero_after_zero += 1;
        }
        if (z..n).any(|i| word(i) & EOF_MASK == EOF_MARK) {
            t.marker_like_after_zero += 1;
        }
    }
}

/// The sensor's registers for the STC filter, which sets the scene's event rate (quiet with it on).
struct Bus(I2c);

impl Regs for Bus {
    fn read(&mut self, reg: u16) -> std::io::Result<u32> {
        self.0.read(reg)
    }
    fn write(&mut self, reg: u16, value: u32) -> std::io::Result<()> {
        self.0.write(reg, value)
    }
}

fn pressure(stop: Arc<AtomicBool>, core: usize) -> std::thread::JoinHandle<u64> {
    std::thread::spawn(move || {
        // SAFETY: pins this thread to one core; a plain cpu_set_t on the stack.
        unsafe {
            let mut set: libc::cpu_set_t = std::mem::zeroed();
            libc::CPU_SET(core, &mut set);
            libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
        }
        let (mut a, mut b) = (vec![1u8; 8 << 20], vec![2u8; 8 << 20]);
        let mut rounds = 0u64;
        while !stop.load(Ordering::Relaxed) {
            b.copy_from_slice(&a);
            a[rounds as usize % (8 << 20)] ^= 1;
            std::mem::swap(&mut a, &mut b);
            rounds += 1;
        }
        rounds
    })
}

fn arg(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1).cloned())
}

pub fn main() {
    let args: Vec<String> = std::env::args().collect();
    let frames: u64 = arg(&args, "--frames").map_or(10_000, |v| v.parse().expect("--frames N"));
    let phase_frames: u64 = arg(&args, "--phase-frames").map_or(20_000, |v| v.parse().expect("--phase-frames N"));
    let threads: usize = arg(&args, "--pressure").map_or(4, |v| v.parse().expect("--pressure THREADS"));
    let delay_us: u64 = arg(&args, "--delay-us").map_or(0, |v| v.parse().expect("--delay-us MAX"));
    let dev = arg(&args, "--dev").unwrap_or_else(|| "/dev/video0".into());
    let nbuf: u32 = arg(&args, "--nbuf").map_or(32, |v| v.parse().expect("--nbuf N"));
    let mode = arg(&args, "--mode").unwrap_or_else(|| "on".into());
    let judging = !args.iter().any(|a| a == "--no-judge");
    let mut clear = match mode.as_str() {
        "on" => Clearing::ON,
        "omit-end" => Clearing { omit_end: true, ..Clearing::ON },
        "omit-start" => Clearing { omit_start: true, ..Clearing::ON },
        "omit-start-touch" => Clearing { omit_start: true, touch: true, ..Clearing::ON },
        "on-touch" => Clearing { touch: true, ..Clearing::ON },
        "off" => Clearing::OFF,
        m => panic!("--mode {m}: on, on-touch, omit-end, omit-start, omit-start-touch or off"),
    };
    let mut bus = I2c::open(I2C_BUS).ok().map(Bus);
    let stop = Arc::new(AtomicBool::new(false));
    let workers: Vec<_> = (0..threads).map(|c| pressure(Arc::clone(&stop), c % std::thread::available_parallelism().map_or(1, |n| n.get()))).collect();
    let (mut all, cpu0, t0) = (Tally::default(), cpu_ns(), Instant::now());
    let mut rng = 0x9E37_79B9_7F4A_7C15u64;
    let mut phase = 0u64;
    let mut stats_sum = (0u64, 0u64, 0u64, 0u64);
    while all.frames < frames {
        let busy = phase % 2 == 0;
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        clear.start_delay = Duration::from_micros(if delay_us > 0 { rng % delay_us } else { 0 });
        let heap = heap_path("vidbuf_cached");
        let mut s = genx320_stream_clearing(&dev, nbuf, &heap, clear).expect("the V4L2 stream");
        // STC filter off: the scene's full rate; trail filter on: quiet, shorter frames. Set once streaming, since
        // the sensor forgets its registers between streams.
        if let Some(b) = bus.as_mut() {
            let out = tx::apply_on(b, Stc { mode: if busy { 0 } else { 3 }, ms: 10 }, if busy { b"off" } else { b"trail" });
            eprintln!("phase {phase}: filter {} -> {:?} {:?}", if busy { "off" } else { "trail" }, out.outcome, out.error);
        }
        let (mut t, mut last_seq, phase_t0) = (Tally::default(), None::<u32>, Instant::now());
        while t.frames < phase_frames.min(frames - all.frames) {
            if delay_us > 0 {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                std::thread::sleep(Duration::from_micros(rng % delay_us));
            }
            match s.take(Instant::now() + Duration::from_secs(5)) {
                Ok(true) => {}
                Ok(false) => panic!("no frame within 5 s"),
                Err(e) => {
                    eprintln!("take: {e}");
                    break;
                }
            }
            let (Some(f), Some(a)) = (s.current(), s.allocation()) else { continue };
            if let Some(l) = last_seq {
                t.seq_gaps += f.meta.sequence.wrapping_sub(l).saturating_sub(1) as u64;
            }
            last_seq = Some(f.meta.sequence);
            if judging {
                judge(&mut t, a, f.data.len(), f.meta.error);
            } else {
                t.frames += 1;
            }
        }
        let _ = s.release();
        let c = s.clear_stats();
        stats_sum = (stats_sum.0 + c.buffers, stats_sum.1 + c.bytes, stats_sum.2 + c.nanos, stats_sum.3 + c.quarantined);
        let secs = phase_t0.elapsed().as_secs_f64();
        let extra = format!(
            ",\"mode\":\"{mode}\",\"busy\":{busy},\"fps\":{:.1},\"cleared_buffers\":{},\"cleared_bytes_mean\":{},\"clear_ns_mean\":{},\"quarantined\":{}",
            t.frames as f64 / secs,
            c.buffers,
            c.bytes / c.buffers.max(1),
            c.nanos / c.buffers.max(1),
            c.quarantined
        );
        println!("{}", t.json(&format!("{phase}"), &extra));
        all.add(&t);
        phase += 1;
        drop(s);
    }
    stop.store(true, Ordering::Relaxed);
    let rounds: u64 = workers.into_iter().map(|w| w.join().unwrap_or(0)).sum();
    let secs = t0.elapsed().as_secs_f64();
    let cpu = cpu_ns() - cpu0;
    let extra = format!(
        ",\"mode\":\"{mode}\",\"secs\":{secs:.1},\"fps\":{:.1},\"pressure_threads\":{threads},\"pressure_rounds\":{rounds},\"delay_us_max\":{delay_us},\"cleared_buffers\":{},\"cleared_bytes_mean\":{},\"clear_ns_mean\":{},\"quarantined\":{},\"capture_thread_cpu_ns_per_frame\":{},\"judged\":{judging}",
        all.frames as f64 / secs,
        stats_sum.0,
        stats_sum.1 / stats_sum.0.max(1),
        stats_sum.2 / stats_sum.0.max(1),
        stats_sum.3,
        cpu / all.frames.max(1),
    );
    println!("{}", all.json("all", &extra));
}

/// CPU time of this thread so far: the capture loop (take, clear, sync, and the judging unless `--no-judge`).
fn cpu_ns() -> u64 {
    let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: plain struct filled by the kernel.
    unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut ts) };
    ts.tv_sec as u64 * 1_000_000_000 + ts.tv_nsec as u64
}
