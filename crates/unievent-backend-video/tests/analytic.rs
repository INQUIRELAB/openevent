use std::path::PathBuf;
use std::time::Instant;
use unievent_backend::{Backend, Poll};
use unievent_backend_video::{lin_log, simulate_to, Options, Params, Simulator, Video};
use unievent_contract::{Record, StreamTail};
use unievent_core::EventCD;
use unievent_evt::{Decoder, Evt21Decoder};

fn clean(theta: f64) -> Params {
    Params { pos_thres: theta, neg_thres: theta, ..Params::clean() }
}

fn analytic(a: u8, b: u8, theta: f64) -> (i64, u64) {
    let d = lin_log(b as f64, 20.0) - lin_log(a as f64, 20.0);
    let n = (d.abs() / theta).floor() as u64;
    (if d > 0.0 { 1 } else { 0 }, n)
}

fn per_pixel(ev: &[EventCD], w: usize, n: usize) -> Vec<(u64, u64)> {
    let mut c = vec![(0u64, 0u64); n];
    for e in ev {
        let i = e.y as usize * w + e.x as usize;
        if e.p == 1 { c[i].0 += 1 } else { c[i].1 += 1 }
    }
    c
}

fn crossing_times(a: u8, b: u8, theta: f64, dt: f64) -> Vec<i64> {
    let d = (lin_log(b as f64, 20.0) - lin_log(a as f64, 20.0)).abs();
    let (_, n) = analytic(a, b, theta);
    (1..=n).map(|k| (k as f64 * theta / d * dt).floor() as i64).collect()
}

#[test]
fn step_contrast_gives_floor_log_c_over_theta_events_of_one_polarity() {
    let levels: Vec<u8> = (0..16).map(|i| 25 + i * 15).collect();
    let w = levels.len() as u16;
    let a: Vec<u8> = levels.iter().flat_map(|_| levels.iter().copied()).collect();
    let b: Vec<u8> = levels.iter().flat_map(|&v| std::iter::repeat_n(v, levels.len())).collect();
    for theta in [0.1, 0.2, 0.35] {
        let mut s = Simulator::new(w, w, clean(theta)).unwrap();
        let mut ev = Vec::new();
        s.push(0, &a, &mut ev).unwrap();
        s.push(33_333, &b, &mut ev).unwrap();
        let got = per_pixel(&ev, w as usize, a.len());
        for i in 0..a.len() {
            let (pol, n) = analytic(a[i], b[i], theta);
            let want = if pol == 1 { (n, 0) } else { (0, n) };
            assert_eq!(got[i], want, "pixel {i}: {} -> {} DN at theta {theta}", a[i], b[i]);
            let times: Vec<i64> = ev.iter().filter(|e| e.y as usize * w as usize + e.x as usize == i).map(|e| e.t).collect();
            assert!(ev.iter().filter(|e| e.y as usize * w as usize + e.x as usize == i).all(|e| e.p as i64 == pol), "pixel {i}: polarity");
            assert_eq!(times, crossing_times(a[i], b[i], theta, 33_333.0), "pixel {i}: {} -> {} DN at theta {theta}: times", a[i], b[i]);
        }
    }
}

#[test]
fn moving_edge_counts_times_polarity_and_order() {
    let (w, h, frames) = (64usize, 4usize, 40usize);
    let (dark, bright) = (50u8, 200u8);
    let theta = 0.2;
    let mut s = Simulator::new(w as u16, h as u16, clean(theta)).unwrap();
    let mut ev = Vec::new();
    for k in 0..frames {
        let img: Vec<u8> = (0..w * h).map(|i| if i % w < 10 + k { dark } else { bright }).collect();
        s.push(k as i64 * 10_000, &img, &mut ev).unwrap();
    }
    let (_, n) = analytic(bright, dark, theta);
    assert_eq!(n, 6);
    let got = per_pixel(&ev, w, w * h);
    for y in 0..h {
        for x in 0..w {
            let crossed = x >= 10 && x < 10 + frames - 1;
            assert_eq!(got[y * w + x], (0, if crossed { n } else { 0 }), "pixel ({x},{y})");
        }
    }
    assert!(ev.windows(2).all(|p| p[0].t <= p[1].t), "time order");
    for e in &ev {
        let k = e.x as i64 - 9;
        assert!(e.t >= (k - 1) * 10_000 && e.t <= k * 10_000, "event at x={} t={} outside its frame interval", e.x, e.t);
    }
}

#[test]
fn crossing_times_interpolate_inside_the_interval() {
    let mut s = Simulator::new(1, 1, clean(0.2)).unwrap();
    let mut ev = Vec::new();
    s.push(0, &[50], &mut ev).unwrap();
    s.push(1_000_000, &[200], &mut ev).unwrap();
    let (la, lb) = (50f64.ln(), 200f64.ln());
    let want: Vec<i64> = (1..=6).map(|k| ((k as f64 * 0.2 / (lb - la)) * 1e6).floor() as i64).collect();
    let got: Vec<i64> = ev.iter().map(|e| e.t).collect();
    for (g, w) in got.iter().zip(&want) {
        assert!((g - w).abs() <= 1, "{got:?} vs {want:?}");
    }
    assert_eq!(got.len(), 6);
}

fn one_pixel(p: Params, frames: &[(i64, u8)]) -> Vec<EventCD> {
    let mut s = Simulator::new(1, 1, p).unwrap();
    let mut ev = Vec::new();
    for &(t, v) in frames {
        s.push(t, &[v], &mut ev).unwrap();
    }
    ev
}

fn mode(name: &str, refractory_us: u64) -> Params {
    Params { refractory_us, ..Options::parse(&format!("noise=clean,pos_thres=0.2,neg_thres=0.2,refractory={name}")).unwrap().params }
}

fn refractory_case(name: &str) -> (Vec<i64>, Vec<i64>) {
    let k = crossing_times(50, 200, 0.2, 1e6);
    assert_eq!(k.len(), 6);
    let period = (k[2] - k[0]) as u64;
    let ev = one_pixel(mode(name, period), &[(0, 50), (1_000_000, 200), (2_000_000, 200)]);
    assert!(ev.iter().all(|e| e.p == 1));
    (ev.iter().map(|e| e.t).collect(), k)
}

#[test]
fn refractory_esim_consumes_each_blocked_level_and_releases_at_the_period() {
    let (got, k) = refractory_case("esim");
    assert_eq!(got, [k[0], k[2], k[4]], "esim: crossings at {k:?}");
}

#[test]
fn refractory_v2e_fires_at_upstream_slots_and_leaves_blocked_levels_for_the_next_frame() {
    let (got, k) = refractory_case("v2e");
    assert!(k[2] - k[0] > 166_667, "the period exceeds the slot spacing 1 s / 6, so v2e filters");
    assert_eq!(got, [333_333, 666_666, 1_000_000, 1_333_333, 1_666_666, 2_000_000], "v2e 1.7.0: slots k/6 s, then k/3 s for the 3 pending levels");
}

#[test]
fn refractory_v2e_filters_only_when_the_period_exceeds_the_slot_spacing() {
    let ev = one_pixel(mode("v2e", 300_000), &[(0, 50), (1_000_000, 64), (1_100_000, 78)]);
    let got: Vec<(i64, i16)> = ev.iter().map(|e| (e.t, e.p)).collect();
    assert_eq!(got, [(1_000_000, 1), (1_100_000, 1)], "v2e 1.7.0: the first frame's slot spacing (1 s) exceeds the period, so its event is not filtered and not remembered");
}

#[test]
fn v2e_slots_span_the_whole_frame_at_any_thread_count() {
    let (w, h) = (24u16, 16u16);
    let frame = |k: usize| -> Vec<u8> { (0..w as usize * h as usize).map(|i| if i / w as usize == 15 { (40 + 50 * k) as u8 } else { 60 + (i % 5) as u8 * (k as u8 % 2) * 4 }).collect() };
    let run = |threads: usize| {
        let mut s = Simulator::new(w, h, Params { threads, ..mode("v2e", 20_000) }).unwrap();
        let mut ev = Vec::new();
        for k in 0..4 {
            s.push(k as i64 * 33_333, &frame(k), &mut ev).unwrap();
        }
        ev
    };
    let one = run(1);
    assert!(one.iter().any(|e| e.y == 0) && one.iter().any(|e| e.y == 15), "events in both the first and the last row");
    assert_eq!(run(4), one, "v2e slots are counted over every pixel of the frame, not per band");
}

#[test]
fn shot_noise_bypasses_the_refractory_period_with_independent_on_and_off_draws() {
    let p = Params { shot_noise_rate_hz: 1_000.0, refractory_us: 1_000_000_000, ..clean(0.2) };
    let ev = one_pixel(p, &[(0, 100), (10_000, 100), (20_000, 100), (30_000, 100), (40_000, 100)]);
    let got: Vec<(i64, i16)> = ev.iter().map(|e| (e.t, e.p)).collect();
    assert_eq!(got, [(10_000, 0), (10_000, 1), (20_000, 0), (20_000, 1), (30_000, 0), (30_000, 1), (40_000, 0), (40_000, 1)]);
}

#[test]
fn a_refractory_period_past_the_signed_range_is_refused() {
    assert!(Options::parse("refractory_us=9223372036854775807").is_ok());
    assert!(Options::parse("refractory_us=9223372036854775808").is_err(), "refractory_us past i64::MAX must be refused");
}

#[test]
fn static_pixel_leak_events_land_at_their_crossing_times() {
    let p = Params { leak_rate_hz: 10.0, ..clean(0.2) };
    let frames: Vec<(i64, u8)> = (0..40).map(|k| (k * 30_000, 100)).collect();
    let ev = one_pixel(p, &frames);
    let got: Vec<i64> = ev.iter().map(|e| e.t).collect();
    let want: Vec<i64> = (1..=11).map(|k| k * 100_000).collect();
    assert!(ev.iter().all(|e| e.p == 1));
    assert_eq!(got.len(), want.len(), "{got:?}");
    for (g, w) in got.iter().zip(&want) {
        assert!((g - w).abs() <= 1, "leak crossings at {got:?}, want {want:?}");
    }
}

fn scratch(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("event-vision-sdk-video-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn write_sequence(dir: &PathBuf, w: usize, h: usize, frames: usize) {
    for k in 0..frames {
        let mut f = format!("P5\n{w} {h}\n255\n").into_bytes();
        f.extend((0..w * h).map(|i| {
            let (x, y) = (i % w, i / w);
            (40 + ((x * 7 + y * 3 + k * 11) % 180)) as u8
        }));
        std::fs::write(dir.join(format!("f{k:04}.pgm")), f).unwrap();
    }
    let times: String = (0..frames).map(|k| format!("{}\n", k as f64 * 0.02)).collect();
    std::fs::write(dir.join("timestamps.txt"), times).unwrap();
}

fn noisy(threads: usize) -> Options {
    let mut o = Options::parse("pos_thres=0.15,neg_thres=0.15,sigma_thres=0.03,cutoff_hz=200,leak_rate_hz=5,shot_noise_rate_hz=50,refractory_us=100,interpolate=4,seed=7").unwrap();
    o.params.threads = threads;
    o
}

#[test]
fn seeded_runs_are_byte_equal_over_threads_and_seeds_differ() {
    let dir = scratch("seed");
    write_sequence(&dir, 37, 23, 12);
    let run = |o: Options| {
        let mut out = Vec::new();
        simulate_to(&dir, o, &mut out).unwrap();
        out
    };
    let a = run(noisy(1));
    assert_eq!(a, run(noisy(1)));
    assert_eq!(a, run(noisy(5)));
    let mut other = noisy(1);
    other.params.seed = 8;
    assert_ne!(a, run(other));
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn backend_publishes_clock_raw_watermarks_and_complete_end() {
    let dir = scratch("backend");
    write_sequence(&dir, 16, 16, 6);
    let mut v = Video::open(&dir, Options { params: clean(0.2), ..Options::default() }).unwrap();
    let mut d = Evt21Decoder::new().with_geometry(16, 16);
    let (mut n, mut seq, mut last_t, mut kinds) = (0u64, 0u64, i64::MIN, Vec::new());
    let mut ordered = true;
    loop {
        match v.poll(Instant::now()).unwrap() {
            Poll::Packet(p) => {
                assert_eq!(p.seq, seq + 1);
                seq = p.seq;
                kinds.push(match p.record {
                    Record::Clock { .. } => 'C',
                    Record::RawPacket(b) => {
                        d.decode(b, &mut unievent_core::Each(|_, _, _, t| {
                            n += 1;
                            ordered &= t >= last_t;
                            last_t = t;
                        }));
                        'R'
                    }
                    Record::Progress(_) => 'W',
                    Record::End { tail, last_committed_seq } => {
                        assert_eq!(tail, StreamTail::Complete);
                        assert_eq!(last_committed_seq, seq - 1);
                        'E'
                    }
                    _ => '?',
                });
            }
            Poll::Ended => break,
            Poll::Pending => unreachable!(),
        }
    }
    assert!(ordered);
    assert_eq!(n, v.events());
    assert!(n > 0);
    assert_eq!(kinds.first(), Some(&'C'));
    assert_eq!(kinds.last(), Some(&'E'));
    assert!(v.finished());
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn bad_inputs_are_refused_loudly() {
    let dir = scratch("bad");
    assert!(Video::open(&dir, Options::default()).is_err());
    std::fs::write(dir.join("a.pgm"), b"P5\n2 2\n255\n\x01\x02\x03\x04").unwrap();
    std::fs::write(dir.join("b.pgm"), b"P5\n3 2\n255\n\x01\x02\x03\x04\x05\x06").unwrap();
    let mut v = Video::open(&dir, Options::default()).unwrap();
    let mut failed = false;
    for _ in 0..8 {
        match v.poll(Instant::now()) {
            Err(_) => {
                failed = true;
                break;
            }
            Ok(Poll::Ended) => break,
            Ok(_) => {}
        }
    }
    assert!(failed, "a frame of another size must fail the source");
    assert!(Options::parse("pos_thres=0").is_err());
    assert!(Options::parse("bogus=1").is_err());
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn capture_through_the_session_is_clean_and_matches_the_direct_run() {
    let dir = scratch("capture");
    write_sequence(&dir, 24, 18, 10);
    let out = dir.join("out.raw");
    let c = unievent_backend_video::capture::capture(&dir, noisy(3), Some(&out), None, 64).unwrap();
    assert!(c.clean, "{}", c.report());
    assert_eq!(c.backward_steps, 0);
    let mut direct = Vec::new();
    let d = simulate_to(&dir, noisy(1), &mut direct).unwrap();
    assert_eq!(c.events, d.events);
    assert_eq!(std::fs::read(&out).unwrap(), direct);
    let (path, o) = unievent_backend_video::parse_source(&format!("video:{}?noise=clean,pos_thres=0.3", dir.display())).unwrap();
    assert_eq!(path, dir);
    assert_eq!((o.params.pos_thres, o.params.sigma_thres), (0.3, 0.0));
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn time_high_words_advance_one_unit_at_a_time_like_a_sensor() {
    let dir = scratch("timehigh");
    write_sequence(&dir, 16, 8, 6);
    let mut raw = Vec::new();
    simulate_to(&dir, Options { params: clean(0.2), ..Options::default() }, &mut raw).unwrap();
    let body = &raw[raw.windows(6).position(|w| w == b"% end\n").unwrap() + 6..];
    let highs: Vec<u64> = body.chunks_exact(8).map(|w| u64::from_le_bytes(w.try_into().unwrap())).filter(|v| v >> 60 == 8).map(|v| (v >> 32) & 0x0fff_ffff).collect();
    assert_eq!(highs[0], 0);
    assert!(highs.windows(2).all(|p| p[1] == p[0] || p[1] == p[0] + 1), "TIME_HIGH skips a 64 us unit");
    assert!(*highs.last().unwrap() >= 80_000 / 64);
    std::fs::remove_dir_all(&dir).unwrap();
}
