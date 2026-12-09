use unievent_core::{CdSpare, ClockEpoch, EventCD, Geometry, Sink, SpareRows};
use unievent_evt::{Decoder, Evt3Decoder, TimeBase};

#[derive(Default, Debug, PartialEq)]
struct Out {
    cd: Vec<(u16, u16, u8, i64)>,
    other: Vec<(u8, i64, u16, u32)>,
    epochs: Vec<(String, i64)>,
}

impl Out {
    fn push(&mut self, x: u16, y: u16, p: u8, t: i64) {
        self.cd.push((x, y, p, t));
    }
    fn trigger(&mut self, t: i64, id: u8, v: bool) {
        self.other.push((0, t, id as u16, v as u32));
    }
    fn others(&mut self, t: i64, s: u16, p: u32) {
        self.other.push((1, t, s, p));
    }
    fn epoch(&mut self, e: ClockEpoch, t: i64) {
        self.epochs.push((format!("{e:?}"), t));
    }
}

#[derive(Default)]
struct Plain(Out);

impl Sink for Plain {
    fn cd_vector(&mut self, x0: u16, y: u16, p: u8, t: i64, mut m: u32) {
        while m != 0 {
            self.0.push(x0.wrapping_add(m.trailing_zeros() as u16), y, p, t);
            m &= m - 1;
        }
    }
    fn cd(&mut self, x: u16, y: u16, p: u8, t: i64) {
        self.0.push(x, y, p, t)
    }
    fn trigger(&mut self, t: i64, id: u8, v: bool) {
        self.0.trigger(t, id, v)
    }
    fn others(&mut self, t: i64, s: u16, p: u32) {
        self.0.others(t, s, p)
    }
    fn clock_epoch(&mut self, e: ClockEpoch, t: i64) {
        self.0.epoch(e, t)
    }
    fn flush(&mut self) {}
}

const SENTINEL: EventCD = EventCD { x: 0xABCD, y: 0xABCD, p: -7, t: -77 };

struct Lender {
    out: Out,
    lend: Vec<usize>,
    at: usize,
    slots: Vec<EventCD>,
    lent: usize,
    runs: usize,
}

impl Lender {
    fn new(lend: Vec<usize>) -> Self {
        Self { out: Out::default(), lend, at: 0, slots: vec![SENTINEL; 8192], lent: 0, runs: 0 }
    }
}

impl Sink for Lender {
    fn cd_vector(&mut self, x0: u16, y: u16, p: u8, t: i64, mut m: u32) {
        while m != 0 {
            self.out.push(x0.wrapping_add(m.trailing_zeros() as u16), y, p, t);
            m &= m - 1;
        }
    }
    fn cd(&mut self, x: u16, y: u16, p: u8, t: i64) {
        self.out.push(x, y, p, t)
    }
    fn cd_slots(&mut self, n: usize) -> Option<&mut [EventCD]> {
        let m = self.lend[self.at % self.lend.len()].min(n);
        self.at += 1;
        self.lent = m;
        self.slots[..m].fill(SENTINEL);
        Some(&mut self.slots[..m])
    }
    fn cd_commit(&mut self, k: usize) {
        assert!(k <= self.lent);
        self.runs += 1;
        assert!(self.slots[k..self.lent].iter().all(|e| *e == SENTINEL), "a slot past the commit was written");
        for e in &self.slots[..k] {
            self.out.push(e.x, e.y, e.p as u8, e.t);
        }
        self.lent = 0;
    }
    unsafe fn cd_commit_written(&mut self, k: usize, ordered: bool) {
        if ordered {
            assert!(self.slots[..k].windows(2).all(|w| w[0].t <= w[1].t), "a commit claimed ordered is not");
        }
        self.cd_commit(k)
    }
    fn trigger(&mut self, t: i64, id: u8, v: bool) {
        self.out.trigger(t, id, v)
    }
    fn others(&mut self, t: i64, s: u16, p: u32) {
        self.out.others(t, s, p)
    }
    fn clock_epoch(&mut self, e: ClockEpoch, t: i64) {
        self.out.epoch(e, t)
    }
    fn flush(&mut self) {}
}

struct Columns {
    out: Out,
    room: usize,
    cols: (Vec<u16>, Vec<u16>, Vec<u8>, Vec<i64>),
    runs: usize,
}

impl SpareRows for Columns {
    unsafe fn rows_pushed(&mut self, k: usize) {
        assert!(k <= self.room);
        self.runs += 1;
        let (x, y, p, t) = &mut self.cols;
        unsafe {
            x.set_len(k);
            y.set_len(k);
            p.set_len(k);
            t.set_len(k);
        }
        for i in 0..k {
            self.out.push(x[i], y[i], p[i], t[i]);
        }
        x.clear();
        y.clear();
        p.clear();
        t.clear();
    }
}

impl Sink for Columns {
    fn cd_vector(&mut self, x0: u16, y: u16, p: u8, t: i64, mut m: u32) {
        while m != 0 {
            self.out.push(x0.wrapping_add(m.trailing_zeros() as u16), y, p, t);
            m &= m - 1;
        }
    }
    fn cd(&mut self, x: u16, y: u16, p: u8, t: i64) {
        self.out.push(x, y, p, t)
    }
    fn cd_spare(&mut self, n: usize) -> Option<CdSpare<'_>> {
        let k = n.min(self.room);
        let (x, y, p, t) = &mut self.cols;
        x.reserve(k);
        y.reserve(k);
        p.reserve(k);
        t.reserve(k);
        let ptrs = (x.as_mut_ptr(), y.as_mut_ptr(), p.as_mut_ptr(), t.as_mut_ptr());
        Some(unsafe { CdSpare::new(ptrs.0, ptrs.1, ptrs.2, ptrs.3, k, self) })
    }
    fn trigger(&mut self, t: i64, id: u8, v: bool) {
        self.out.trigger(t, id, v)
    }
    fn others(&mut self, t: i64, s: u16, p: u32) {
        self.out.others(t, s, p)
    }
    fn clock_epoch(&mut self, e: ClockEpoch, t: i64) {
        self.out.epoch(e, t)
    }
    fn flush(&mut self) {}
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

fn stream(r: &mut Rng, len: usize, g: Geometry) -> Vec<u16> {
    let mut w = Vec::with_capacity(len + 8);
    let mut high = r.below(4096) as u16;
    w.push(0x8000 | high);
    let wild = r.below(4) == 0;
    let clean = !wild && r.below(2) == 0;
    while w.len() < len {
        let k = r.below(if wild { 1000 } else if clean { 92 } else { 120 });
        let y = |r: &mut Rng| if !clean && r.below(50) == 0 { r.below(4096) as u16 } else { r.below(g.height as u64) as u16 };
        match k {
            0..=29 => {
                w.push(y(r));
                w.push(0x2000 | r.below(4096) as u16);
            }
            30..=44 => w.push(0x2000 | r.below(4096) as u16),
            45..=59 => w.push(0x6000 | r.below(4096) as u16),
            60..=79 => {
                let base = if r.below(10) == 0 { r.below(2048) } else { r.below(g.width.saturating_sub(31).max(1) as u64) };
                w.push(0x3000 | (r.below(2) << 11) as u16 | base as u16);
                for _ in 0..r.below(4) {
                    let m = [r.below(4096), r.below(4096), r.below(256)];
                    let s = if r.below(3) == 0 { [m[0] & 1, 0, 0] } else if r.below(20) == 0 { [4095, 4095, 255] } else { m };
                    w.extend([0x4000 | s[0] as u16, 0x4000 | s[1] as u16, 0x5000 | s[2] as u16]);
                }
            }
            80..=91 => {
                high = match r.below(40) + if clean { 2 } else { 0 } {
                    0 => r.below(4096) as u16,
                    1 => high.wrapping_sub(1 + r.below(8) as u16) & 0xFFF,
                    2..=4 => high,
                    _ => (high + 1 + r.below(3) as u16) & 0xFFF,
                };
                w.push(0x8000 | high);
            }
            92..=94 => w.push(0x4000 | r.below(4096) as u16),
            95 => w.push(0x5000 | r.below(256) as u16),
            96 => w.push(0x1000 | r.below(4096) as u16),
            97 => w.push(0xA000 | r.below(4096) as u16),
            98 => w.extend([0xE000 | r.below(24) as u16, 0xF000 | r.below(4096) as u16, 0xF000 | r.below(4096) as u16, 0x7000 | r.below(16) as u16]),
            99 => w.push((r.below(16) << 12 | r.below(4096)) as u16),
            _ => w.push(r.below(65536) as u16),
        }
    }
    w
}

fn decode<S: Sink>(bytes: &[u8], g: Geometry, tb: TimeBase, pieces: &[usize], s: &mut S, wide: bool) -> String {
    let mut d = Evt3Decoder::new(g).with_time_base(tb);
    if !wide {
        d = d.without_wide();
    }
    let mut at = 0;
    let mut i = 0;
    while at < bytes.len() {
        let k = pieces[i % pieces.len()].min(bytes.len() - at);
        d.decode(&bytes[at..at + k], s);
        at += k;
        i += 1;
    }
    d.finish(s);
    format!("{:?} {:?} {:?}", d.counters(), d.epochs(), d.time_shift())
}

#[test]
fn today_evt3_wide_runs_are_on_where_the_cpu_has_avx512() {
    #[cfg(target_arch = "aarch64")]
    let want = true;
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let want = false;
    #[cfg(target_arch = "x86_64")]
    let want = std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx512bw") && std::is_x86_feature_detected!("popcnt") && std::is_x86_feature_detected!("avx512bitalg") && std::is_x86_feature_detected!("avx512vbmi2");
    assert_eq!(Evt3Decoder::new(Geometry::new(1280, 720)).wide(), want);
}

#[test]
fn today_evt3_runs_into_lent_slots_equal_the_plain_path() {
    let mut r = Rng(0x9E37_79B9_7F4A_7C15);
    let (mut runs, mut spares) = (0, 0);
    for case in 0..3000 {
        let g = [Geometry::new(1280, 720), Geometry::new(320, 320), Geometry::new(640, 480), Geometry::new(2048, 2048), Geometry::new(33, 9)][case % 5];
        let len = 1 + r.below(if case % 10 == 0 { 40_000 } else { 600 }) as usize;
        let words = stream(&mut r, len, g);
        let mut bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        if r.below(5) == 0 {
            bytes.truncate(bytes.len() - r.below(5).min(bytes.len() as u64) as usize);
        }
        let tb = if case % 7 == 0 { TimeBase::Absolute } else { TimeBase::FirstTimeHigh };
        let pieces: Vec<usize> = match case % 4 {
            0 => vec![bytes.len().max(1)],
            1 => vec![1 + r.below(9) as usize, 1 + r.below(300) as usize],
            2 => vec![1 << 20],
            _ => vec![1 + r.below(5000) as usize],
        };
        let lend: Vec<usize> = match case % 3 {
            0 => vec![4096],
            1 => vec![1, 2, 3, 31, 32, 33, 7],
            _ => vec![1 + r.below(64) as usize, 1 + r.below(2000) as usize],
        };
        let mut plain = Plain::default();
        let a = decode(&bytes, g, tb, &pieces, &mut plain, false);
        for wide in [false, true] {
            let mut lender = Lender::new(lend.clone());
            let b = decode(&bytes, g, tb, &pieces, &mut lender, wide);
            assert_eq!(a, b, "counters, case {case}, wide {wide}");
            assert!(plain.0 == lender.out, "output, case {case}, wide {wide}: {} against {} events", plain.0.cd.len(), lender.out.cd.len());
            runs += lender.runs;
            let mut columns = Columns { out: Out::default(), room: [4096, 1, 31, 32, 33, 700][case % 6], cols: Default::default(), runs: 0 };
            let c = decode(&bytes, g, tb, &pieces, &mut columns, wide);
            assert_eq!(a, c, "counters, columns, case {case}, wide {wide}");
            assert!(plain.0 == columns.out, "output, columns, case {case}, wide {wide}: {} against {} events", plain.0.cd.len(), columns.out.cd.len());
            spares += columns.runs;
        }
    }
    assert!(runs > 10_000, "only {runs} runs were taken");
    assert!(spares > 10_000, "only {spares} spares were filled");
}

#[test]
fn today_evt3_wide_window_with_a_lone_vect_8_is_cut_without_overflow() {
    let mut w = vec![0x8001u16, 0x0005];
    w.extend((0..20).map(|i| 0x2000 | i));
    w.push(0x5003);
    w.extend((0..60).map(|i| 0x2000 | i));
    let bytes: Vec<u8> = w.iter().flat_map(|w| w.to_le_bytes()).collect();
    let mut plain = Plain::default();
    let a = decode(&bytes, Geometry::new(640, 480), TimeBase::FirstTimeHigh, &[bytes.len()], &mut plain, false);
    let mut lender = Lender::new(vec![4096]);
    let b = decode(&bytes, Geometry::new(640, 480), TimeBase::FirstTimeHigh, &[bytes.len()], &mut lender, true);
    assert_eq!(a, b);
    assert!(plain.0 == lender.out);
    assert_eq!(plain.0.cd.len(), 80);
}

fn regressions(bytes: &[u8], g: Geometry, s: &mut impl Sink, wide: bool) -> u64 {
    let mut d = Evt3Decoder::new(g);
    if !wide {
        d = d.without_wide();
    }
    d.decode(bytes, s);
    d.finish(s);
    d.counters().cd_time_regressions
}

#[test]
fn today_evt3_runs_count_a_planted_descent_at_every_lane() {
    let g = Geometry::new(640, 480);
    for vectors in [false, true] {
        for pad in 0..34u16 {
            for at in 1..120u16 {
                let mut w = vec![0x8001u16, 0x0005];
                w.extend((0..pad).map(|i| 0x6000 | i));
                for i in 0..120u16 {
                    w.push(0x6000 | if i == at { 50 + i } else { 100 + i });
                    if vectors && i % 2 == 1 {
                        w.extend([0x3000 | 64, 0x4000, 0x4010, 0x5000]);
                    } else {
                        w.push(0x2000 | i);
                    }
                }
                let bytes: Vec<u8> = w.iter().flat_map(|w| w.to_le_bytes()).collect();
                let plain = regressions(&bytes, g, &mut Plain::default(), false);
                let columns = || Columns { out: Out::default(), room: 4096, cols: Default::default(), runs: 0 };
                let scalar = regressions(&bytes, g, &mut columns(), false);
                let wide = regressions(&bytes, g, &mut columns(), true);
                assert_eq!((plain, scalar, wide), (1, 1, 1), "EVT3_RUN_DESCENT_COUNT plain, scalar run, wide run; vectors {vectors} pad {pad} at {at}");
            }
        }
    }
}

#[test]
fn today_evt3_quiet_windows_equal_the_plain_path() {
    let mut r = Rng(0xD1B5_4A32_D192_ED03);
    let g = Geometry::new(640, 480);
    for case in 0..2000 {
        let mut w = vec![0x8000u16 | r.below(64) as u16, r.below(480) as u16];
        let mut high = w[0] & 0xFFF;
        let rough = case % 4 == 3;
        while w.len() < 600 {
            for _ in 0..64 + r.below(100) {
                w.push(match r.below(if rough { 22 } else { 20 }) {
                    0..=7 => 0x6000 | r.below(4096) as u16,
                    8..=11 => {
                        high = (high + r.below(2) as u16).min(0xFFF);
                        0x8000 | high
                    }
                    12..=16 => r.below(480) as u16,
                    17..=19 => 0x3000 | (r.below(2) << 11) as u16 | r.below(640) as u16,
                    20 => r.below(4096) as u16,
                    _ => 0x8000 | high.saturating_sub(r.below(3) as u16),
                });
            }
            for _ in 0..r.below(4) {
                w.push(0x2000 | r.below(640) as u16);
            }
            if r.below(2) == 0 {
                w.extend([0x4000 | r.below(4096) as u16, 0x4000 | r.below(4096) as u16, 0x5000 | r.below(256) as u16]);
            }
        }
        let bytes: Vec<u8> = w.iter().flat_map(|w| w.to_le_bytes()).collect();
        let pieces = [vec![bytes.len()], vec![4096], vec![1 + r.below(300) as usize]][case % 3].clone();
        let mut plain = Plain::default();
        let a = decode(&bytes, g, TimeBase::FirstTimeHigh, &pieces, &mut plain, false);
        for wide in [false, true] {
            let mut lender = Lender::new(vec![4096]);
            let b = decode(&bytes, g, TimeBase::FirstTimeHigh, &pieces, &mut lender, wide);
            assert!(a == b && plain.0 == lender.out, "EVT3_QUIET_WINDOWS_EQUAL_THE_PLAIN_PATH case {case} wide {wide}: {a} against {b}");
        }
    }
}
