//! Acceptance of `unievent-filter-k` (GenX View's filter chain as a T0 kernel) and `unievent-profile`. The parts
//! bound to an invariant live in `inv_i7` (logical windows, state contracts) and `inv_i9` (absent settings).

use std::cell::Cell;
use unievent_conformance::filt::{self, Item};
use unievent_conformance::gen::{chunks, splits, Rng};
use unievent_core::EventCD;
use unievent_filter_k::{Adaptive, Baf, Closed, Config, Counts, Error, Filter, Neighbourhood, Roi, Tick, Window, REWIND};
use unievent_profile::{genx320, resolve, resolve_with, Effective, Error as PError, Kind, Observed, Preset, Resolved, Session, Value};

fn baf(neighbourhood: Neighbourhood, min_support: u8, window: Window) -> Option<Baf> {
    Some(Baf { neighbourhood, min_support, window })
}

#[test]
fn today_filter_k_buffer_sizing() {
    // The caller sizes every buffer from the const functions (an MCU sizes them statically); a buffer one entry short
    // is refused with what it needs, and a refused call admits nothing.
    const ROI: Roi = Roi { x: 8, y: 4, width: 40, height: 24 };
    const STATE: usize = Filter::<u16>::state_len(ROI).unwrap();
    const MASK: usize = Filter::<u16>::mask_len(ROI);
    let (mut state, mask) = ([0u16; STATE], [0u32; MASK]);
    let cfg = Config { roi: ROI, mask: Some(&mask), baf: baf(Neighbourhood::Block, 1, Window::Fixed { dt: 10_000 }) };
    assert_eq!(Filter::new(cfg, &mut state[..STATE - 1]).err(), Some(Error::StateBuffer { need: STATE, got: STATE - 1 }));
    assert_eq!(Filter::new(Config { mask: Some(&mask[..MASK - 1]), ..cfg }, &mut [0u16; STATE]).err(), Some(Error::MaskBuffer { need: MASK, got: MASK - 1 }));
    let mut f = Filter::new(cfg, &mut state).unwrap();
    // every pixel of the ROI, corners and edges included
    let ev: Vec<EventCD> =
        (0..ROI.height).flat_map(|y| (0..ROI.width).map(move |x| EventCD { x: ROI.x + x, y: ROI.y + y, p: 1, t: 1000 + (y * ROI.width + x) as i64 })).collect();
    let mut keep = vec![false; ev.len()];
    assert_eq!(f.run(&ev, &mut keep[..ev.len() - 1]), Err(Error::KeepBuffer { need: ev.len(), got: ev.len() - 1 }));
    assert_eq!(f.run(&ev, &mut keep), Ok(()));
    assert_eq!(f.counts().admitted, ev.len() as u64, "the refused call admitted events");
    // a ROI wider than the buffer is refused, and the filter keeps its configuration
    let wide = Config { roi: Roi { width: 41, ..ROI }, mask: None, ..cfg };
    assert_eq!(f.configure(wide).err(), Some(Error::StateBuffer { need: Filter::<u16>::state_len(wide.roi).unwrap(), got: STATE }));
    assert_eq!(f.run(&ev[..1], &mut keep), Ok(()));
}

#[test]
fn today_filter_k_tick_widths() {
    // u16 state serves windows up to 2^14 - 1 ticks and refuses a wider one. Within that, u16, u32 and u64 state give
    // the same output, on a stream with a silent second (15 u16 wraps) holding neighbour pairs one, two and three
    // wraps apart, where an unswept u16 tick would read as recent.
    const R: Roi = Roi { x: 0, y: 0, width: 48, height: 48 };
    let fixed = |dt| Config { roi: R, mask: None, baf: baf(Neighbourhood::Block, 1, Window::Fixed { dt }) };
    let len = Filter::<u16>::state_len(R).unwrap();
    assert_eq!(Filter::<u16>::new(fixed(16_384), &mut vec![0; len]).err(), Some(Error::WindowTooWide { dt: 16_384, limit: 16_383 }));
    assert!(Filter::<u16>::new(fixed(16_383), &mut vec![0; len]).is_ok() && Filter::<u32>::new(fixed(16_384), &mut vec![0; len]).is_ok());
    let mut r = Rng(7_400_000);
    let mut ev = filt::events(&mut r, 48, 48, 0, &[4000, 0, 2500, 9000]);
    for (i, apart) in [65_536i64, 131_072, 196_608, 65_535, 65_537].into_iter().enumerate() {
        let (y, t) = (10 + 3 * i as u16, 1_050_000 + i as i64 * 300_000 / 2);
        ev.extend([EventCD { x: 10, y, p: 1, t }, EventCD { x: 11, y, p: 1, t: t + apart }]);
    }
    ev.sort_by_key(|e| e.t);
    let mut items: Vec<Item> = ev.iter().map(|e| Item::Ev(*e)).collect();
    items.insert(items.len() * 3 / 4, Item::Gap);
    let input = filt::encode(&items);
    let cuts: Vec<usize> = splits(&mut r, items.len()).into_iter().map(|i| i * 16).collect();
    let adaptive = Config { baf: baf(Neighbourhood::Cross, 1, Window::Adaptive(Adaptive { period: 1_000_000, history: 4, k: 16_000, dt_min: 2_000, dt_max: 16_000 })), ..fixed(0) };
    for cfg in [fixed(16_383), adaptive] {
        let wide = filt::run::<u64>(&chunks(&input, &cuts), &[cfg], len);
        assert_eq!(filt::run::<u16>(&chunks(&input, &cuts), &[cfg], len), wide, "u16 against u64");
        assert_eq!(filt::run::<u32>(&[&input], &[cfg], len), wide, "u32 against u64");
    }
}

/// GenX View's chain, transliterated for comparison: `server.py` `Hub.push` (the mask, then `_background` on the
/// batch's count and last time, then the BAF with the window it just set; a step back of over 1 s restarts the BAF
/// state) over `evfilt.c` `ef_baf` (i64 last times, never = -2^60, a 322 x 322 grid with a one-pixel border).
struct Viewer {
    last: Vec<i64>,
    mask: Vec<bool>,
    sup: usize,
    dt: i64,
    adapt: bool,
    sec: Vec<f64>,
    sec_t: Option<i64>,
    sec_n: u64,
    active: usize,
    cam_last: i64,
}

const NEVER: i64 = -(1 << 60);

/// `server.py`: `int(max(DT_MIN, min(DT_MAX, DT_K / max(r_px, 1e-3))))`.
fn viewer_dt(r_px: f64) -> i64 {
    5000f64.max(50000f64.min(50000.0 / r_px.max(1e-3))) as i64
}

impl Viewer {
    fn new(mask: &[bool], sup: usize, adapt: bool) -> Viewer {
        let active = mask.iter().filter(|m| !**m).count();
        Viewer { last: vec![NEVER; 322 * 322], mask: mask.to_vec(), sup, dt: 50_000, adapt, sec: Vec::new(), sec_t: None, sec_n: 0, active, cam_last: 0 }
    }
    fn push(&mut self, batch: &[EventCD]) -> Vec<bool> {
        let mut keep = vec![false; batch.len()];
        let idx: Vec<usize> = (0..batch.len()).filter(|&i| !self.mask[batch[i].y as usize * 320 + batch[i].x as usize]).collect();
        let (Some(&first), Some(&end)) = (idx.first(), idx.last()) else { return keep };
        if batch[first].t < self.cam_last - 1_000_000 {
            self.last.fill(NEVER);
            (self.cam_last, self.sec_t, self.sec_n) = (0, None, 0);
        }
        if self.adapt {
            let (t, s) = (batch[end].t, *self.sec_t.get_or_insert(batch[end].t));
            self.sec_n += idx.len() as u64;
            if t - s >= 1_000_000 {
                self.sec.push(self.sec_n as f64 * 1e6 / (t - s) as f64);
                if self.sec.len() > 10 {
                    self.sec.remove(0);
                }
                (self.sec_t, self.sec_n) = (Some(t), 0);
                self.dt = viewer_dt(self.sec.iter().cloned().fold(f64::INFINITY, f64::min) / self.active.max(1) as f64);
            }
        }
        for &i in &idx {
            let e = batch[i];
            let c = (e.y as usize + 1) * 322 + e.x as usize + 1;
            let n = [c - 323, c - 322, c - 321, c - 1, c + 1, c + 321, c + 322, c + 323].iter().filter(|&&j| self.last[j] >= e.t - self.dt).count();
            self.last[c] = e.t;
            keep[i] = n >= self.sup;
        }
        self.cam_last = self.cam_last.max(batch[end].t);
        keep
    }
}

/// `ev` cut at the item offsets of `cuts` (as `splits` gives them).
fn batches<'a>(ev: &'a [EventCD], cuts: &[usize]) -> Vec<&'a [EventCD]> {
    let mut prev = 0;
    cuts.iter().map(|&c| (&ev[prev..c], prev = c).0).collect()
}

#[test]
fn today_filter_k_viewer_parity() {
    // (1) At a fixed window, filter-k keeps exactly what the viewer keeps (the mask, then the 8-neighbour BAF), however
    // the events are batched. (2) Its adaptive window is the viewer's formula on the same complete window. (3) The
    // viewer's own adaptation is not batch-invariant, which is where parity stops: its window follows each batch's
    // count and last time, and a batch's own events get the window its count just set.
    let mut r = Rng(7_500_000);
    let ev = filt::events(&mut r, 320, 320, 5_000_000, &[60_000, 150_000, 90_000]);
    let mask: Vec<bool> = (0..320 * 320).map(|i| i % 97 == 0).collect();
    let bits: Vec<u32> = mask.chunks(32).map(|c| c.iter().enumerate().fold(0, |w, (i, &m)| w | (m as u32) << i)).collect();
    let roi = Roi { x: 0, y: 0, width: 320, height: 320 };
    let input = filt::encode(&ev.iter().map(|e| Item::Ev(*e)).collect::<Vec<_>>());
    for sup in [1u8, 2] {
        let cfg = Config { roi, mask: Some(&bits), baf: baf(Neighbourhood::Block, sup, Window::Fixed { dt: 50_000 }) };
        for s in 0..3 {
            let cuts = splits(&mut r, ev.len());
            let mut v = Viewer::new(&mask, sup as usize, false);
            let viewer: Vec<bool> = batches(&ev, &cuts).into_iter().flat_map(|b| v.push(b)).collect();
            let ours = filt::run::<u32>(&chunks(&input, &cuts.iter().map(|c| c * 16).collect::<Vec<_>>()), &[cfg], Filter::<u32>::state_len(roi).unwrap());
            assert_eq!(ours.keep, viewer, "support {sup}, batching {s}");
        }
    }
    // (2) 48 x 48 = 2304 active pixels; window 0 is partial, window 1 holds c events, one event opens window 2.
    let small = Roi { x: 0, y: 0, width: 48, height: 48 };
    let viewer_window = Window::Adaptive(Adaptive { period: 1_000_000, history: 10, k: 50_000, dt_min: 5_000, dt_max: 50_000 });
    for c in [0u64, 1, 2304, 2305, 7001, 10_001, 15_013, 23_040, 23_041, 200_000] {
        let cfg = Config { roi: small, mask: None, baf: baf(Neighbourhood::Block, 1, viewer_window) };
        let mut st = vec![0u32; Filter::<u32>::state_len(small).unwrap()];
        let mut f = Filter::new(cfg, &mut st).unwrap();
        let at = |i: u64, t: i64| EventCD { x: (i % 48) as u16, y: (i / 48 % 48) as u16, p: 1, t };
        let ev: Vec<EventCD> =
            [at(0, 999_999)].into_iter().chain((0..c).map(|i| at(i, 1_000_000 + (i * 1_000_000 / c) as i64))).chain([at(0, 2_000_000)]).collect();
        f.run(&ev, &mut vec![false; ev.len()]).unwrap();
        assert_eq!(f.dt() as i64, viewer_dt(c as f64 / 2304.0), "{c} events in a complete window over 2304 pixels");
    }
    // (3)
    let fine = splits(&mut r, ev.len());
    let coarse: Vec<usize> = (1..=ev.len() / 20_000).map(|k| k * 20_000).chain([ev.len()]).collect();
    let [a, b] = [&fine, &coarse].map(|cuts| {
        let mut v = Viewer::new(&mask, 1, true);
        batches(&ev, cuts).into_iter().flat_map(|b| v.push(b)).collect::<Vec<bool>>()
    });
    assert_ne!(a, b, "the viewer's adaptive window did not depend on batching on this stream");
}

#[test]
fn today_filter_k_exclusions_close() {
    // Every admitted event is kept or excluded under one cause after every call, through a ROI smaller than the
    // sensor, a mask, a gap, a reset, a new ROI and an undeclared step back in time; each cause holds its true count.
    // An exclusion whose window reaches back before the first event, or across a gap, a reset or a cleared state,
    // counts as uncertain. Sensor time comes from every event, excluded or not.
    const DT: i64 = 20_000;
    let (roi1, roi2) = (Roi { x: 4, y: 4, width: 40, height: 40 }, Roi { x: 0, y: 8, width: 48, height: 32 });
    let masked = |x: u16, y: u16| ((y - roi1.y) as usize * 40 + (x - roi1.x) as usize) % 7 == 0;
    let bits: Vec<u32> = (0..Filter::<u32>::mask_len(roi1)).map(|w| (0..32).filter(|b| (w * 32 + b) % 7 == 0 && w * 32 + b < 1600).fold(0, |m, b| m | 1 << b)).collect();
    let fixed = Window::Fixed { dt: DT as u32 };
    let cfgs = [Config { roi: roi1, mask: Some(&bits), baf: baf(Neighbourhood::Block, 2, fixed) }, Config { roi: roi2, mask: None, baf: baf(Neighbourhood::Block, 2, fixed) }];
    let mut r = Rng(7_600_000);
    let first = filt::events(&mut r, 48, 48, 0, &[5000; 4]);
    let n = first.len();
    let mut items: Vec<Item> = first.iter().map(|e| Item::Ev(*e)).collect();
    items.insert(n * 7 / 10, Item::Config(1));
    items.insert(n / 2, Item::Reset);
    items.insert(n * 3 / 10, Item::Gap);
    items.extend(filt::events(&mut r, 48, 48, 100_000, &[3000]).into_iter().map(Item::Ev)); // 3.9 s back, no record
    let state_len = Filter::<u32>::state_len(roi2).unwrap().max(Filter::<u32>::state_len(roi1).unwrap());
    let mut state = vec![0u32; state_len];
    let mut f = Filter::new(cfgs[0], &mut state).unwrap();
    let (mut truth, mut cfg, mut hw, mut from) = (Counts::default(), 0, None::<i64>, None::<i64>);
    let mut pending = true; // the first event, as after a reset
    let cuts = splits(&mut r, items.len());
    let mut prev = 0;
    for &c in &cuts {
        let mut part = &items[prev..c];
        prev = c;
        while !part.is_empty() {
            let k = part.iter().position(|i| !matches!(i, Item::Ev(_))).unwrap_or(part.len());
            let evs: Vec<EventCD> = part[..k].iter().map(|i| match i { Item::Ev(e) => *e, _ => unreachable!() }).collect();
            let mut keep = vec![false; evs.len()];
            f.run(&evs, &mut keep).unwrap();
            for (e, kept) in evs.iter().zip(keep) {
                truth.admitted += 1;
                // sensor time from every event, the excluded ones too
                if hw.is_some_and(|h| e.t < h - REWIND) {
                    (truth.undeclared_resets, hw, from, pending) = (truth.undeclared_resets + 1, None, Some(e.t), false);
                }
                hw = Some(hw.map_or(e.t, |h| h.max(e.t)));
                if pending {
                    (from, pending) = (Some(e.t), false);
                }
                let roi = cfgs[cfg].roi;
                if !(roi.x..roi.x + roi.width).contains(&e.x) || !(roi.y..roi.y + roi.height).contains(&e.y) {
                    truth.outside_roi += 1;
                    continue;
                }
                if cfg == 0 && masked(e.x, e.y) {
                    truth.masked += 1;
                    continue;
                }
                match (kept, from) {
                    (true, _) => truth.kept += 1,
                    (false, Some(g)) if e.t - DT < g => truth.unsupported_uncertain += 1,
                    (false, _) => truth.unsupported += 1,
                }
            }
            assert!(f.counts().closes(), "admitted {} = kept + excluded fails: {:?}", f.counts().admitted, f.counts());
            if let Some(rec) = part.get(k) {
                match rec {
                    Item::Gap => f.gap(),
                    Item::Reset => f.reset(),
                    Item::Config(i) => {
                        f.configure(cfgs[*i as usize]).unwrap();
                        cfg = *i as usize;
                    }
                    Item::Ev(_) => unreachable!(),
                }
                pending = true;
                if matches!(rec, Item::Reset | Item::Config(_)) {
                    hw = None;
                }
            }
            part = &part[(k + 1).min(part.len())..];
        }
    }
    assert!(truth.undeclared_resets == 1 && truth.unsupported_uncertain > 0 && truth.masked > 0 && truth.outside_roi > 0, "not exercised: {truth:?}");
    assert_eq!(f.counts(), truth);
}

#[test]
fn today_profile_equivalent_hash_equal() {
    // Profiles that ask for the same values hash equal however they are written (defaults omitted or spelled out,
    // keys in any order or dotted, a preset or its values, another name); one changed value or stage parameter
    // changes the hash; settings resolve in the table's order and stages in the file's, which must be roi, mask, baf.
    let dev = genx320();
    let h = |body: &str| resolve_with(&format!("schema_version = 1\n{body}"), &dev, &masks).map(|r| r.hash());
    let base = h("[device]\nbackend = \"genx320\"").unwrap();
    let same = [
        "name = \"a\"\n[device]\nbackend = \"genx320\"\n[sensor]\nstc = \"off\"\nstc_ms = 10\nbias_diff = 51",
        "[sensor]\nbias_diff = 51\nstc_ms = 10\n[device]\nbackend = \"genx320\"\n[transport]\nv4l2_heap = \"vidbuf_cached\"",
        "sensor.preset = \"standard\"\ndevice.backend = \"genx320\"",
        "[device]\nbackend = \"genx320\"\n[sensor]\nbias_diff = 51\nbias_diff_on = 25\nbias_diff_off = 28\nbias_fo = 34\nbias_hpf = 40\nbias_refr = 10",
    ];
    for s in same { assert_eq!(h(s), Ok(base.clone()), "{s}"); }
    let differ = ["[sensor]\nstc_ms = 11", "[sensor]\npreset = \"far\"", "[[pipeline]]\nstage = \"baf\""];
    for s in differ { assert_ne!(h(&format!("[device]\nbackend = \"genx320\"\n{s}")), Ok(base.clone()), "{s}"); }
    let two = |a: &str, b: &str| h(&format!("[device]\nbackend = \"genx320\"\n[[pipeline]]\nstage = \"mask\"\n{a}\n[[pipeline]]\nstage = \"baf\"\n{b}"));
    assert_eq!(two("file = \"hot_gt50\"", "min_support = 1"), two("", "window = \"adaptive\""));
    assert_ne!(two("", "min_support = 2"), two("", ""));
    assert_eq!(h("[device]\nbackend = \"genx320\"\n[[pipeline]]\nstage = \"baf\"\n[[pipeline]]\nstage = \"mask\""), Err(PError::StageOrder { stage: "mask".into() }));
    let r = resolve("schema_version = 1\n[transport]\nv4l2_heap = \"system\"\n[sensor]\nafk = true\n[device]\nbackend = \"genx320\"", &dev).unwrap();
    assert_eq!(r.settings().iter().map(|p| p.key.as_str()).collect::<Vec<_>>(), dev.settings.iter().map(|s| s.key).collect::<Vec<_>>());
}

#[test]
fn today_profile_replays_after_defaults_change() {
    // A resolved profile in canonical form resolves to itself (values, provenance, hash) after the defaults and the
    // presets change; the profile it came from follows the change; a canonical file edited without its hash is
    // refused.
    let v1 = genx320();
    let mut v2 = genx320();
    v2.defaults_version = 2;
    v2.settings.iter_mut().filter(|s| s.key == "sensor.stc_ms").for_each(|s| s.default = Value::Int(20));
    v2.presets.push(Preset { name: "standard", version: 2, source: "a later calibration", values: vec![("sensor.bias_diff", Value::Int(47))] });
    v2.stages.iter_mut().flat_map(|s| s.params.iter_mut()).filter(|p| p.key == "min_support").for_each(|p| p.default = Value::Int(2));
    let profile = "schema_version = 1\nname = \"room\"\n[device]\nbackend = \"genx320\"\n[sensor]\npreset = \"standard\"\nstc = \"stc_cut_trail\"\n\
                   [[pipeline]]\nstage = \"mask\"\n[[pipeline]]\nstage = \"baf\"\nwindow = \"fixed\"";
    let r1 = resolve_with(profile, &v1, &masks).unwrap();
    let canon = r1.to_toml();
    assert_eq!(resolve(&canon, &v2), Ok(r1.clone()), "{canon}");
    assert_eq!(resolve(&canon, &v1), Ok(r1.clone()));
    assert_ne!(resolve_with(profile, &v2, &masks).unwrap().hash(), r1.hash(), "the profile itself did not follow the new defaults");
    assert!(matches!(resolve(&canon.replace("stc_ms = 10", "stc_ms = 12"), &v1), Err(PError::Hash { .. })));
    assert_eq!(r1.preset().map(|p| (p.name.as_str(), p.version)), Some(("standard", 1)));
}

#[test]
fn today_profile_requested_effective() {
    // The device's read-back is kept beside the request: a value read back other than the one requested is a
    // disagreement, a setting with no read-back is unconfirmed, and both survive the session file.
    let dev = genx320();
    let req = resolve("schema_version = 1\n[device]\nbackend = \"genx320\"\n[sensor]\nbias_fo = 40\nstc = \"trail\"", &dev).unwrap();
    let s = Session::new(req.clone(), &dev, |k| match k {
        "sensor.bias_fo" => Some(Value::Int(39)),
        "sensor.afk" => None,
        k => req.setting(k).cloned(),
    });
    let keys = |it: &mut dyn Iterator<Item = &Effective>| it.map(|e| e.key.clone()).collect::<Vec<_>>();
    assert_eq!(keys(&mut s.disagreements()), ["sensor.bias_fo"]);
    assert_eq!(keys(&mut s.effective().iter().filter(|e| e.observed == Observed::Unconfirmed)), ["sensor.mask", "sensor.afk", "transport.v4l2_heap"]);
    assert_eq!(Session::parse(&s.to_toml(), &dev), Ok(s.clone()));
}

#[test]
fn today_profile_v4l2_heap() {
    // The capture heap is a profile setting (it was the V4L2_HEAP environment variable): the GenX320 default or the
    // profile's, as a heap device path.
    let dev = genx320();
    assert_eq!(Resolved::defaults(&dev).unwrap().v4l2_heap(), "vidbuf_cached");
    let r = resolve("schema_version = 1\n[device]\nbackend = \"genx320\"\n[transport]\nv4l2_heap = \"system\"", &dev).unwrap();
    assert_eq!(r.v4l2_heap(), "system");
    #[cfg(target_os = "linux")]
    assert_eq!(
        [unievent_backend_genx320::heap_path(r.v4l2_heap()), unievent_backend_genx320::heap_path("/dev/dma_heap/linux,cma")],
        ["/dev/dma_heap/system", "/dev/dma_heap/linux,cma"]
    );
}

// ---- filter-k and profile regressions, one case per defect ----

#[test]
fn today_filter_k_never_fired_never_support() {
    // A neighbour supports only once it has fired: the regression's case (one-pixel ROI, support 1, the widest u16 window,
    // a step back of one tick) keeps nothing at any width. Widths then agree on a stream that steps back by up to the
    // narrowest width's bound, across sweeps, at the widest window and a narrow one.
    let one = Roi { x: 5, y: 5, width: 1, height: 1 };
    let cfg = Config { roi: one, mask: None, baf: baf(Neighbourhood::Block, 1, Window::Fixed { dt: 16_383 }) };
    let input = filt::encode(&[Item::Ev(EventCD { x: 5, y: 5, p: 1, t: 1 }), Item::Ev(EventCD { x: 5, y: 5, p: 1, t: 0 })]);
    let len = Filter::<u16>::state_len(one).unwrap();
    let keeps = [filt::run::<u16>(&[&input], &[cfg], len).keep, filt::run::<u32>(&[&input], &[cfg], len).keep, filt::run::<u64>(&[&input], &[cfg], len).keep];
    assert_eq!(keeps, [[false, false]; 3].map(|k| k.to_vec()), "a never-fired neighbour supported an event (u16, u32, u64)");

    const R: Roi = Roi { x: 0, y: 0, width: 32, height: 32 };
    let mut r = Rng(7_700_000);
    let mut ev = filt::events(&mut r, 32, 32, 0, &[3000, 500, 0, 2000]);
    let back = Filter::<u16>::back();
    ev.iter_mut().for_each(|e| e.t -= r.below(back as u64 + 1) as i64);
    let input = filt::encode(&ev.iter().map(|e| Item::Ev(*e)).collect::<Vec<_>>());
    let len = Filter::<u16>::state_len(R).unwrap();
    for (dt, sup) in [(16_383u32, 1u8), (2_000, 2)] {
        let cfg = Config { roi: R, mask: None, baf: baf(Neighbourhood::Block, sup, Window::Fixed { dt }) };
        let wide = filt::run::<u64>(&[&input], &[cfg], len);
        assert!(wide.counts.kept > 0 && wide.counts.unsupported > 0 && wide.counts.undeclared_resets == 0, "not exercised: {:?}", wide.counts);
        assert_eq!(filt::run::<u16>(&[&input], &[cfg], len), wide, "u16 against u64, window {dt}");
        assert_eq!(filt::run::<u32>(&[&input], &[cfg], len), wide, "u32 against u64, window {dt}");
    }
}

#[test]
fn today_filter_k_config_discards_across_windows() {
    // A configuration change honours Discard across window boundaries: the windows between the last event before it
    // and the first after it, and the window that first event opens, never enter history; it matches a gap there.
    let roi = Roi { x: 0, y: 0, width: 8, height: 8 };
    let a = Window::Adaptive(Adaptive { period: 1000, history: 16, k: 500, dt_min: 10, dt_max: 500 });
    let cfgs = [Config { roi, mask: None, baf: baf(Neighbourhood::Block, 1, a) }, Config { roi, mask: None, baf: baf(Neighbourhood::Block, 2, a) }];
    let at = |t: i64| Item::Ev(EventCD { x: (t / 10 % 8) as u16, y: (t / 80 % 8) as u16, p: 1, t });
    let before: Vec<Item> = (0..4000).step_by(10).map(at).collect();
    let after = [at(6500), at(7500), at(8500)];
    let len = Filter::<u32>::state_len(roi).unwrap();
    let windows = |rec: Item| filt::run::<u32>(&[&filt::encode(&[&before[..], &[rec], &after[..]].concat())], &cfgs, len).history.iter().map(|c| c.index).collect::<Vec<_>>();
    assert_eq!(windows(Item::Config(1)), [1, 2, 7], "a configuration change let unobserved windows into history");
    assert_eq!(windows(Item::Gap), [1, 2, 7]);
}

#[test]
fn today_filter_k_time_extremes() {
    // Every i64 time is accepted at every width: the regression's monotone jump from zero to i64::MAX, both extremes, and a
    // step back from i64::MAX to i64::MIN (an undeclared reset), with a fixed and an adaptive window.
    let roi = Roi { x: 0, y: 0, width: 2, height: 1 };
    let ev = |x: u16, t: i64| Item::Ev(EventCD { x, y: 0, p: 1, t });
    let input = filt::encode(&[ev(0, i64::MIN), ev(1, i64::MIN + 1), ev(0, 0), ev(1, i64::MAX), ev(0, i64::MAX), ev(0, i64::MIN)]);
    let len = Filter::<u16>::state_len(roi).unwrap();
    for w in [Window::Fixed { dt: 100 }, Window::Adaptive(Adaptive { period: 1, history: 4, k: 100, dt_min: 1, dt_max: 100 })] {
        let cfg = Config { roi, mask: None, baf: baf(Neighbourhood::Cross, 1, w) };
        let outs = std::panic::catch_unwind(|| [filt::run::<u16>(&[&input], &[cfg], len), filt::run::<u32>(&[&input], &[cfg], len), filt::run::<u64>(&[&input], &[cfg], len)]);
        assert!(outs.is_ok(), "{w:?}: arithmetic overflowed on extreme times");
        for o in outs.unwrap() {
            assert_eq!((o.keep, o.counts.undeclared_resets, o.counts.closes()), (vec![false, true, false, false, true, false], 1, true), "{w:?}");
        }
    }
}

/// The mask files the profile tests name: `hot_gt50` and `hot_copy` hold the same bytes, `edge` others.
fn masks(name: &str) -> Option<Vec<u8>> {
    match name {
        "hot_gt50" | "hot_copy" => Some(vec![0x01, 0x80, 0, 0]),
        "edge" => Some(vec![0xFF, 0, 0, 0]),
        _ => None,
    }
}

fn genx(body: &str) -> String {
    format!("schema_version = 1\n[device]\nbackend = \"genx320\"\n{body}")
}

#[test]
fn today_profile_genx320_sourced_ranges() {
    // The sensor filters take the ranges their sources enforce (AFK: OpenEB 5.1.1, 50 <= low <= high <= 520 Hz and
    // 0 < duty; ERC: the driver's count limit, enabled apart from its rate); every row cites a source; a row whose
    // range no source backs refuses every value but its default.
    let dev = genx320();
    let r = |body: &str| resolve(&genx(body), &dev).err();
    let k = |s: &str| s.to_string();
    assert_eq!(r("[sensor]\nafk_low_hz = 49"), Some(PError::Range { key: k("sensor.afk_low_hz"), value: 49, min: 50, max: 520 }));
    assert_eq!(r("[sensor]\nafk_high_hz = 521"), Some(PError::Range { key: k("sensor.afk_high_hz"), value: 521, min: 50, max: 520 }));
    assert_eq!(r("[sensor]\nafk_low_hz = 500\nafk_high_hz = 60"), Some(PError::Order { low: k("sensor.afk_low_hz"), high: k("sensor.afk_high_hz") }));
    assert_eq!(r("[sensor]\nafk_duty_pct = 0"), Some(PError::Range { key: k("sensor.afk_duty_pct"), value: 0, min: 1, max: 100 }));
    assert_eq!(r("[sensor]\nerc_kev_s = 200001"), Some(PError::Range { key: k("sensor.erc_kev_s"), value: 200_001, min: 0, max: 200_000 }));
    assert_eq!(r("[sensor]\nafk_low_hz = 100\nafk_high_hz = 100\nerc = true\nerc_kev_s = 200000"), None);
    let mut rows = dev.settings.iter().chain(dev.stages.iter().flat_map(|s| s.params.iter()));
    assert!(rows.all(|s| s.verified && !s.source.is_empty() && !s.source.starts_with("unverified")), "a row without a cited range");
    let mut open = genx320();
    open.settings.iter_mut().filter(|s| s.key == "sensor.stc_ms").for_each(|s| s.verified = false);
    assert_eq!(resolve(&genx("[sensor]\nstc_ms = 20"), &open).err(), Some(PError::Unverified { key: k("sensor.stc_ms") }));
    assert!(resolve(&genx("[sensor]\nstc_ms = 10"), &open).is_ok());
}

#[test]
fn today_profile_hash_identifies_filtering() {
    // The hash follows what filters: a mask's bytes, not its file name; the canonical text carries each mask's
    // SHA-256, so it resolves without the files, and a file whose bytes differ from the record is refused. Heap
    // spellings that open the same device hash equal.
    let dev = genx320();
    let stage = |file: &str| genx(&format!("[[pipeline]]\nstage = \"mask\"\nfile = \"{file}\""));
    let h = |text: &str| resolve_with(text, &dev, &masks).map(|r| r.hash());
    assert_eq!(h(&stage("hot_gt50")), h(&stage("hot_copy")), "same bytes under another name");
    assert_ne!(h(&stage("hot_gt50")), h(&stage("edge")), "other mask bytes, same hash");
    let swapped = |name: &str| if name == "hot_gt50" { Some(vec![0xFF, 0, 0, 0]) } else { None };
    assert_ne!(h(&stage("hot_gt50")), resolve_with(&stage("hot_gt50"), &dev, &swapped).map(|r| r.hash()), "mask contents replaced, same hash");
    let canon = resolve_with(&stage("hot_gt50"), &dev, &masks).unwrap().to_toml();
    assert_eq!(resolve(&canon, &dev).map(|r| r.hash()), h(&stage("hot_gt50")), "{canon}");
    assert_eq!(resolve_with(&canon, &dev, &swapped).err(), Some(PError::MaskDigest { key: "pipeline.mask.file".into(), name: "hot_gt50".into() }));
    assert_eq!(resolve(&stage("hot_gt50"), &dev).err(), Some(PError::MaskUnbound { key: "pipeline.mask.file".into(), name: "hot_gt50".into() }));
    let heap = |s: &str| h(&genx(&format!("[transport]\nv4l2_heap = \"{s}\"")));
    assert_eq!(heap("system"), heap("/dev/dma_heap/system"), "heap aliases hash apart");
    assert_ne!(heap("system"), heap("/srv/heaps/system"));
}

#[test]
fn today_profile_resolution_validates() {
    // Resolution refuses what the filter chain or the sensor cannot run, with a typed error: support beyond the
    // neighbourhood, adaptive bounds out of order, a ROI past the sensor's edge; and checks preset values and
    // defaults as it checks the profile's own.
    let dev = genx320();
    let r = |body: &str| resolve_with(&genx(body), &dev, &masks).err();
    assert_eq!(r("[[pipeline]]\nstage = \"baf\"\nneighbourhood = \"cross\"\nmin_support = 8"), Some(PError::Filter(Error::Support { min_support: 8, neighbours: 4 })));
    assert_eq!(r("[[pipeline]]\nstage = \"baf\"\ndt_min_us = 9000\ndt_max_us = 100"), Some(PError::Filter(Error::Adaptive)));
    let roi = Roi { x: 300, y: 0, width: 32, height: 320 };
    assert_eq!(r("[[pipeline]]\nstage = \"roi\"\nx = 300\nwidth = 32"), Some(PError::RoiOutside { roi, geometry: (320, 320) }));
    assert_eq!(r("[[pipeline]]\nstage = \"roi\"\nx = 288\nwidth = 32\n[[pipeline]]\nstage = \"baf\"\nwindow = \"fixed\"\nmin_support = 2"), None);
    let mut bad = genx320();
    bad.presets[0].values.push(("sensor.stc_ms", Value::Int(5000)));
    assert_eq!(resolve(&genx("[sensor]\npreset = \"standard\""), &bad).err(), Some(PError::Range { key: "sensor.stc_ms".into(), value: 5000, min: 1, max: 100 }));
    bad.presets[0].values.push(("sensor.bogus", Value::Int(1)));
    assert_eq!(resolve(&genx("[sensor]\npreset = \"standard\""), &bad).err(), Some(PError::Absent { key: "sensor.bogus".into() }));
    let mut bad = genx320();
    bad.settings.iter_mut().filter(|s| s.key == "sensor.bias_fo").for_each(|s| s.default = Value::Int(99));
    assert_eq!(Resolved::defaults(&bad).err(), Some(PError::Range { key: "sensor.bias_fo".into(), value: 99, min: 19, max: 50 }));
}

#[test]
fn today_profile_session_evidence_consistent() {
    // A session file whose evidence disagrees with itself is refused: a disagreement without its read-back value, a
    // value for a setting the device does not describe or does not read back, an edited list, an unknown field.
    let dev = genx320();
    let req = Resolved::defaults(&dev).unwrap();
    let s = Session::new(req.clone(), &dev, |k| if k == "sensor.bias_fo" { Some(Value::Int(40)) } else { req.setting(k).cloned() });
    let text = s.to_toml();
    assert_eq!(Session::parse(&text, &dev), Ok(s.clone()));
    let bad = |t: String, key: &str| assert_eq!(Session::parse(&t, &dev).err(), Some(PError::Evidence { key: key.into() }), "{t}");
    bad(text.replace("\"sensor.bias_fo\" = 40\n", ""), "effective.disagree");
    bad(text.clone() + "\"sensor.bogus\" = 3\n", "effective.values.sensor.bogus");
    bad(text.clone() + "\"transport.v4l2_heap\" = \"system\"\n", "effective.values.transport.v4l2_heap");
    bad(text.replace("unconfirmed = [\"sensor.mask\", ", "unconfirmed = ["), "effective.unconfirmed");
    assert_eq!(Session::parse(&text.replace("[effective]\n", "[effective]\nnote = 1\n"), &dev).err(), Some(PError::Absent { key: "effective.note".into() }));
}

#[test]
fn today_profile_recorder_ceilings() {
    // Resolution declares the recorder's ceilings with units and sources (archive envelope); one no source backs is
    // refused when required.
    let r = Resolved::defaults(&genx320()).unwrap();
    let c = r.ceilings();
    assert_eq!([(c.frame.value, c.frame.unit), (c.byte.value, c.byte.unit), (c.evidence.value, c.evidence.unit)], [(Some(250), "frames/s"), (Some(96_000_000), "bytes/s"), (None, "JSON bytes/s")]);
    assert!([&c.frame, &c.byte, &c.evidence].iter().all(|c| !c.source.is_empty()));
    assert_eq!(c.require(), Err(PError::Unverified { key: "ceiling.evidence".into() }));
    let mut known = c.clone();
    known.evidence.value = Some(4096);
    assert_eq!(known.require(), Ok([250, 96_000_000, 4096]));
}

// ---- filter-k and profile regressions, one case per defect ----

#[test]
fn today_filter_k_excluded_events_keep_time() {
    // Sensor time is read from every admitted event before the ROI and the mask exclude it. The regression's case (ROI
    // 2 x 1, cross support 1, dt 10): (0,0) at 100, an excluded event 2 s later, then (1,0) at 101: the step back is an
    // undeclared reset, so (1,0) gets no support from before it. The excluded event lies outside the ROI, then masked.
    let ev = |x: u16, t: i64| Item::Ev(EventCD { x, y: 0, p: 1, t });
    let input = filt::encode(&[ev(0, 100), ev(2, 2_000_000), ev(1, 101)]);
    let mask = [0b100u32];
    let fixed = baf(Neighbourhood::Cross, 1, Window::Fixed { dt: 10 });
    let cfgs = [Config { roi: Roi { x: 0, y: 0, width: 2, height: 1 }, mask: None, baf: fixed }, Config { roi: Roi { x: 0, y: 0, width: 3, height: 1 }, mask: Some(&mask), baf: fixed }];
    for cfg in cfgs {
        let o = filt::run::<u32>(&[&input], &[cfg], Filter::<u32>::state_len(cfg.roi).unwrap());
        assert_eq!((o.keep, o.counts.undeclared_resets), (vec![false; 3], 1), "an excluded event's time was not read: {cfg:?}");
    }
}

#[test]
fn today_filter_k_late_events_leave_open_window() {
    // An event late for its window (in a window before the open one) never counts in the open window, and the window
    // it belongs to leaves the history. The regression's case: ROI 2 x 1, period 1000, k 10, dt 1..100, times 0, 1000,
    // 2000, 1500, 3000: window 2 holds one event, so dt = 10 * 2 / 1 = 20 (one window kept); with four kept, window 1
    // (short the late event) is gone.
    let roi = Roi { x: 0, y: 0, width: 2, height: 1 };
    let items: Vec<Item> = [0i64, 1000, 2000, 1500, 3000].iter().enumerate().map(|(i, &t)| Item::Ev(EventCD { x: (i % 2) as u16, y: 0, p: 1, t })).collect();
    let run = |history: u8| {
        let a = Window::Adaptive(Adaptive { period: 1000, history, k: 10, dt_min: 1, dt_max: 100 });
        filt::run::<u32>(&[&filt::encode(&items)], &[Config { roi, mask: None, baf: baf(Neighbourhood::Cross, 1, a) }], Filter::<u32>::state_len(roi).unwrap())
    };
    assert_eq!(run(1).dt, 20, "a late event counted in the open window");
    assert_eq!(run(4).history, [Closed { index: 2, events: 1, active: 2 }], "the window a late event belongs to stayed in history");
}

#[test]
fn today_filter_k_startup_uncertain() {
    // A fresh filter and one just reset start alike, with no support state: the regression's case, one unsupported event
    // at 100 with dt 10, is uncertain in both.
    let roi = Roi { x: 0, y: 0, width: 2, height: 1 };
    let cfg = Config { roi, mask: None, baf: baf(Neighbourhood::Cross, 1, Window::Fixed { dt: 10 }) };
    let ev = Item::Ev(EventCD { x: 0, y: 0, p: 1, t: 100 });
    let run = |items: &[Item]| filt::run::<u32>(&[&filt::encode(items)], &[cfg], Filter::<u32>::state_len(roi).unwrap()).counts;
    let (fresh, reset) = (run(&[ev]), run(&[Item::Reset, ev]));
    assert_eq!((fresh, fresh.unsupported_uncertain), (reset, 1), "a fresh filter counted its first exclusion as certain");
}

#[test]
fn today_filter_k_width_domain_behind_high_water() {
    // Widths agree while no event falls more than the narrower width's back() behind the highest time seen; adjacent
    // steps are not the measure. The regression's trace (dt 1): A at 2 back(), A at back(), its neighbour B at 0, each
    // step back() long; B lies 2 back() behind high water, an undeclared reset at u16 but not at u32 or u64. B at
    // back() keeps every width together.
    let roi = Roi { x: 0, y: 0, width: 2, height: 1 };
    let cfg = Config { roi, mask: None, baf: baf(Neighbourhood::Cross, 1, Window::Fixed { dt: 1 }) };
    let back = Filter::<u16>::back();
    let ev = |x: u16, t: i64| Item::Ev(EventCD { x, y: 0, p: 1, t });
    let input = |b: i64| filt::encode(&[ev(0, 2 * back), ev(0, back), ev(1, b)]);
    let len = Filter::<u16>::state_len(roi).unwrap();
    let resets = [filt::run::<u16>(&[&input(0)], &[cfg], len), filt::run::<u32>(&[&input(0)], &[cfg], len), filt::run::<u64>(&[&input(0)], &[cfg], len)].map(|o| o.counts.undeclared_resets);
    assert_eq!(resets, [1, 0, 0], "u16 served an event 2 back() behind high water");
    let wide = filt::run::<u64>(&[&input(back)], &[cfg], len);
    assert_eq!(filt::run::<u16>(&[&input(back)], &[cfg], len), wide);
}

#[test]
fn today_profile_chain_conversions_checked() {
    // The filter chain takes each stage value through a checked conversion: the regression's case, ROI x = 65536 (which
    // wrapped to 0 and resolved), reaches the chain through a table whose range admits it and is refused, named.
    let mut wide = genx320();
    wide.stages.iter_mut().flat_map(|s| s.params.iter_mut()).filter(|p| p.key == "x").for_each(|p| p.kind = Kind::Int { min: 0, max: 70_000, unit: "px" });
    let got = resolve(&genx("[[pipeline]]\nstage = \"roi\"\nx = 65536\nwidth = 1"), &wide).err();
    assert_eq!(got, Some(PError::Range { key: "pipeline.roi.x".into(), value: 65_536, min: 0, max: 65_535 }), "a stage value wrapped into the chain");
}

#[test]
fn today_profile_heap_paths_normalized() {
    // Heap spellings that name one device hash equal: redundant separators, `.` components, a trailing separator, a
    // relative name; a `..` component, which only the file system resolves, is refused.
    let dev = genx320();
    let heap = |s: &str| resolve(&genx(&format!("[transport]\nv4l2_heap = \"{s}\"")), &dev).map(|r| r.hash());
    for s in ["/dev/dma_heap/./system", "//dev//dma_heap/system", "/dev/dma_heap/system/", "./system"] {
        assert_eq!(heap(s), heap("system"), "{s}");
    }
    assert_eq!(heap("/srv//heaps/./system"), heap("/srv/heaps/system"));
    assert!(matches!(heap("/dev/dma_heap/../dma_heap/system"), Err(PError::Type { .. })), "a `..` heap path resolved");
}

// ---- filter-k and profile regressions, one case per defect ----

#[test]
fn today_filter_k_late_event_forgets_own_epoch() {
    // A late event removes its own epoch's window from history, never an earlier epoch's with the same index. The
    // the regression's case: ROI 2 x 1, period 1000, history 4, k 10, dt 1..100; at (0,0) times 0, 1000-1003, 2000; a reset;
    // 0, 1000, 2000-2003, the late 1500, 3000. The second epoch's window 1 (one event) leaves, the first epoch's window
    // 1 and window 2 (four events each) stay, so dt = 10 * 2 / 4 = 5 and the neighbour at 3010 is unsupported.
    let roi = Roi { x: 0, y: 0, width: 2, height: 1 };
    let ev = |x: u16, t: i64| Item::Ev(EventCD { x, y: 0, p: 1, t });
    let mut items = Vec::from([0, 1000, 1001, 1002, 1003, 2000].map(|t| ev(0, t)));
    items.push(Item::Reset);
    items.extend([0, 1000, 2000, 2001, 2002, 2003, 1500, 3000].map(|t| ev(0, t)));
    items.push(ev(1, 3010));
    let a = Window::Adaptive(Adaptive { period: 1000, history: 4, k: 10, dt_min: 1, dt_max: 100 });
    let o = filt::run::<u32>(&[&filt::encode(&items)], &[Config { roi, mask: None, baf: baf(Neighbourhood::Cross, 1, a) }], Filter::<u32>::state_len(roi).unwrap());
    let w = |index, events| Closed { index, events, active: 2 };
    assert_eq!((o.history, o.dt, o.keep.last()), (vec![w(1, 4), w(2, 4)], 5, Some(&false)), "a late event removed an earlier epoch's window");

    // The epoch survives history changes. Epoch A closes windows 1 and 2; after a reset epoch B closes 1 to 3, and A's
    // window 1 leaves the full history of 4. Shrinking to 2 keeps B's newest two, and the late 2500 removes B's window
    // 2, not A's; expanding to 4 keeps B's window 3 beside windows 6 to 8, and the late 6500 removes 6; a period change
    // clears history, and the late 10600 removes the new period's window 21.
    let cfg = |period, history| Config { roi, mask: None, baf: baf(Neighbourhood::Cross, 1, Window::Adaptive(Adaptive { period, history, k: 10, dt_min: 1, dt_max: 100 })) };
    let cfgs = [cfg(1000, 4), cfg(1000, 2), cfg(500, 4)];
    let mut items = Vec::from([0, 1000, 1001, 1002, 1003, 2000, 2001, 3000].map(|t| ev(0, t)));
    items.push(Item::Reset);
    items.extend([0, 1000, 1001, 1002, 2000, 3000, 3001, 4000].map(|t| ev(0, t)));
    items.extend([Item::Config(1), ev(0, 2500)]);
    let shrunk = items.len();
    items.push(Item::Config(0));
    items.extend([5000, 6000, 6001, 7000, 8000, 9000, 6500].map(|t| ev(0, t)));
    let expanded = items.len();
    items.push(Item::Config(2));
    items.extend([10000, 10500, 10501, 11000, 11500, 10600].map(|t| ev(0, t)));
    let history = |n: usize| filt::run::<u32>(&[&filt::encode(&items[..n])], &cfgs, Filter::<u32>::state_len(roi).unwrap()).history;
    let got = [history(shrunk), history(expanded), history(items.len())];
    assert_eq!(got, [vec![w(3, 2)], vec![w(3, 2), w(7, 1), w(8, 1)], vec![w(22, 1)]], "the epoch did not survive a history change");
}

#[test]
fn today_profile_chain_runs_every_stage() {
    // Every stage a pipeline names reaches the filter chain or is refused. The regression's cases: a mask stage whose
    // table lost its file parameter (missing), or holds it under another kind (type); an empty mask the table does not
    // declare optional (missing); a stage the chain does not run (absent). An empty mask declared optional is no mask.
    let k = |s: &str| s.to_string();
    let stage = |s: &str| genx(&format!("[[pipeline]]\nstage = {s}"));
    let file = |dev: &mut unievent_profile::Device| dev.stages.iter_mut().flat_map(|s| s.params.iter_mut()).filter(|p| p.key == "file").for_each(|p| *p = unievent_profile::Spec { kind: Kind::Int { min: 0, max: 1, unit: "" }, default: Value::Int(0), ..p.clone() });
    let mut bare = genx320();
    bare.stages.iter_mut().filter(|s| s.name == "mask").for_each(|s| s.params.clear());
    assert_eq!(resolve(&stage("\"mask\""), &bare).err(), Some(PError::Missing { key: k("pipeline.mask.file") }), "a mask stage without a file resolved");
    let mut int = genx320();
    file(&mut int);
    assert_eq!(resolve(&stage("\"mask\""), &int).err(), Some(PError::Type { key: k("pipeline.mask.file"), expected: "mask" }), "a mask stage with a non-mask file resolved");
    assert_eq!(resolve(&stage("\"mask\"\nfile = \"\""), &genx320()).err(), Some(PError::Missing { key: k("pipeline.mask.file") }), "an undeclared empty mask resolved");
    let mut custom = genx320();
    custom.stages.push(unievent_profile::StageSpec { name: "custom", params: Vec::new() });
    assert_eq!(resolve(&stage("\"custom\""), &custom).err(), Some(PError::Absent { key: k("pipeline.custom") }), "a stage the chain does not run resolved");
    let mut optional = genx320();
    optional.stages.iter_mut().flat_map(|s| s.params.iter_mut()).filter(|p| p.key == "file").for_each(|p| p.kind = Kind::Mask { optional: true });
    let chain = resolve(&stage("\"mask\"
file = \"\""), &optional).and_then(|r| r.filter_chain((320, 320)));
    assert_eq!(chain.map(|c| c.mask), Ok(None), "a declared empty mask was refused");
}

// ---- filter-k and profile regressions, one case per defect ----

#[test]
fn today_profile_session_request_fixed() {
    // A session's evidence is read against the request it was built with, and a different request needs a new session
    // (the field is private; a compile_fail example on `Session` keeps it so). The regression's case: AFK requested off and
    // read back off, then requested on over the same device state, is a disagreement.
    let dev = genx320();
    let (off, on) = (resolve(&genx("[sensor]
afk = false"), &dev).unwrap(), resolve(&genx("[sensor]
afk = true"), &dev).unwrap());
    let device = |k: &str| off.setting(k).cloned();
    let (old, new) = (Session::new(off.clone(), &dev, device), Session::new(on.clone(), &dev, device));
    let disagree = |s: &Session| s.disagreements().map(|e| e.key.clone()).collect::<Vec<_>>();
    assert!(old.requested() == &off && disagree(&old).is_empty() && new.requested() == &on && disagree(&new) == ["sensor.afk"], "a session's evidence describes another request");
}

#[test]
fn today_profile_recorded_mask_named() {
    // A recorded mask names its file: the regression's `{ name = "", sha256 = <64 zeros> }` is refused for the required
    // mask, and where the table declares the mask optional too (there only the empty string is no mask).
    let recorded = genx(&format!("[[pipeline]]
stage = \"mask\"
file = {{ name = \"\", sha256 = \"{}\" }}", "0".repeat(64)));
    let mut optional = genx320();
    optional.stages.iter_mut().flat_map(|s| s.params.iter_mut()).filter(|p| p.key == "file").for_each(|p| p.kind = Kind::Mask { optional: true });
    let refused = |dev: &unievent_profile::Device| matches!(resolve(&recorded, dev), Err(PError::Type { ref key, .. }) if key == "pipeline.mask.file");
    assert!(refused(&genx320()) && refused(&optional), "an empty recorded mask name resolved");
}

thread_local!(static TOUCHED: Cell<u64> = const { Cell::new(0) });

/// A `u32` tick that counts each state entry read or written through it.
#[derive(Clone, Copy, Debug, Default)]
struct Counted(u32);

fn touch() {
    TOUCHED.with(|c| c.set(c.get() + 1));
}

impl Tick for Counted {
    const BITS: u32 = 32;
    const LIMIT: i64 = <u32 as Tick>::LIMIT;
    const BACK: i64 = <u32 as Tick>::BACK;
    fn wrap(t: i64) -> Self {
        touch();
        Counted(t as u32)
    }
    fn age(now: Self, then: Self) -> i64 {
        touch();
        <u32 as Tick>::age(now.0, then.0)
    }
    fn bits(self) -> u64 {
        touch();
        self.0 as u64
    }
}

#[test]
fn today_filter_k_cost_bound() {
    // Tick operations stay within the published bound; Copy assignments and slice fills are not observable
    // through Tick, so this is not a measurement of every state write. Full write-cost coverage needs an SDK
    // instrumentation seam. The regression's case: a 32 x 32 ROI
    // primed at time 0, then one outside event at 2^31 sweeps (four accesses per swept cell); then 8 events stepping
    // forward one tick (no sweep due); then four clock epochs in one call, each primed and swept (an allowance per epoch).
    const ROI: Roi = Roi { x: 0, y: 0, width: 32, height: 32 };
    let (len, period) = (Filter::<Counted>::state_len(ROI).unwrap() as u64, Filter::<Counted>::sweep_period());
    let mut state = vec![Counted::default(); len as usize];
    let mut f = Filter::new(Config { roi: ROI, mask: None, baf: baf(Neighbourhood::Block, 1, Window::Fixed { dt: 10 }) }, &mut state).unwrap();
    let at = |x: u16, y: u16, t: i64| EventCD { x, y, p: 1, t };
    let far = 1i64 << 31;
    let prime: Vec<EventCD> = (0..32).flat_map(|y| (0..32).map(move |x| at(x, y, 0))).collect();
    let epochs: Vec<EventCD> = (0..4).flat_map(|_| prime.iter().copied().chain([at(100, 100, far)])).collect();
    // (events, ticks each clock epoch spans, resets and clears)
    let calls = [
        (prime.clone(), vec![0], 1),
        (vec![at(100, 100, far)], vec![0], 0),
        ((1..=8).map(|d| at(100, 100, far + d)).collect(), vec![7], 0),
        (epochs, vec![far; 4], 4),
    ];
    let (mut touched, mut bound) = (Vec::new(), Vec::new());
    for (ev, spans, clears) in &calls {
        let n = ev.len() as u64;
        let sweeps = spans.iter().map(|s| (s / period + 1) as u64).sum::<u64>().min(n);
        bound.push(20 * n + 4 * sweeps * len + clears * len);
        TOUCHED.with(|c| c.set(0));
        f.run(ev, &mut vec![false; ev.len()]).unwrap();
        touched.push(TOUCHED.with(Cell::get));
    }
    assert!(touched.iter().zip(&bound).all(|(t, b)| t <= b), "a call touched more state than the cost bound: {touched:?}, bound {bound:?}");
}
