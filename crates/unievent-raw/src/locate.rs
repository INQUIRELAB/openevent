use std::fs::File;
use unievent_core::{ClockEpoch, Sink, Timestamp};
use unievent_evidence::{Cause, DecodeCounters};
use unievent_evt::{AnyDecoder, Decoder, Evt3Decoder, EvtFormat, WordOrder};

pub(crate) type Site = (&'static str, (u64, u64), (u64, u64));

#[derive(Clone, Debug, Default)]
pub(crate) struct Located {
    pub(crate) sites: Vec<Site>,
    pub(crate) skips: u64,
    pub(crate) cd_backstep: Option<u64>,
    pub(crate) time_low_repeats: u64,
    pub(crate) short_gap_losses: u64,
}

pub(crate) const KEYS: [(&str, bool); 10] = [
    ("words_before_base", false),
    ("reserved_words", false),
    ("out_of_range_words", false),
    ("invalid_vector_words", false),
    ("unsupported_class_events", false),
    ("truncated_bytes", false),
    ("time_high_discrepancies", true),
    ("cd_time_regressions", true),
    ("x_beyond_width_events", false),
    ("time_loops", true),
];
const N: usize = KEYS.len();
const CHUNK: usize = 1 << 18;
pub(crate) const SKIP_RING: usize = 64;
pub(crate) const SKIP_EXPECTED: u64 = 20;
pub(crate) const SUBUNIT_US: u64 = 64;

pub(crate) fn cause_of(name: &str) -> Option<Cause> {
    Some(match name {
        "words_before_base" => Cause::BeforeTimeBase,
        "reserved_words" => Cause::ReservedWord,
        "out_of_range_words" => Cause::OutOfGeometry,
        "invalid_vector_words" => Cause::InvalidVectorBase,
        "unsupported_class_events" => Cause::UnsupportedEventClass,
        "truncated_bytes" => Cause::TruncatedStream,
        "time_high_discrepancies" | "cd_time_regressions" => Cause::TimestampRegression,
        _ => return None,
    })
}

fn key(c: &DecodeCounters, k: usize) -> u64 {
    match k {
        0 => c.words_before_base,
        1 => c.reserved_words,
        2 => c.out_of_range_words + c.out_of_range_events,
        3 => c.invalid_vector_words + c.invalid_vector_events,
        4 => c.unsupported_class_events,
        5 => c.truncated_bytes + c.malformed_continuation_words,
        6 => c.time_high_discrepancies,
        7 => c.cd_time_regressions,
        8 => c.x_beyond_width_events,
        _ => c.time_loops,
    }
}

fn keys(c: &DecodeCounters) -> [u64; N] {
    core::array::from_fn(|k| key(c, k))
}

fn sum(a: &DecodeCounters, b: &DecodeCounters) -> [u64; N] {
    let mut c = *a;
    c.add(b);
    keys(&c)
}

struct Tally(u64);

impl Sink for Tally {
    fn cd_vector(&mut self, _: u16, _: u16, _: u8, _: Timestamp, mask: u32) {
        self.0 += mask.count_ones() as u64;
    }
    fn cd_columns(&mut self, xs: &[u16], _: &[u16], _: &[u8], _: &[Timestamp]) {
        self.0 += xs.len() as u64;
    }
    fn trigger(&mut self, _: Timestamp, _: u8, _: bool) {}
    fn others(&mut self, _: Timestamp, _: u16, _: u32) {}
    fn clock_epoch(&mut self, _: ClockEpoch, _: Timestamp) {}
    fn flush(&mut self) {}
}

#[cfg(unix)]
fn pread(f: &File, buf: &mut [u8], at: u64) -> std::io::Result<usize> {
    std::os::unix::fs::FileExt::read_at(f, buf, at)
}

#[cfg(windows)]
fn pread(f: &File, buf: &mut [u8], at: u64) -> std::io::Result<usize> {
    use std::io::{Seek, SeekFrom};
    let mut h = f;
    let back = h.stream_position()?;
    let n = std::os::windows::fs::FileExt::seek_read(f, buf, at);
    h.seek(SeekFrom::Start(back))?;
    n
}

#[cfg(not(any(unix, windows)))]
fn pread(f: &File, buf: &mut [u8], at: u64) -> std::io::Result<usize> {
    use std::io::{Read, Seek, SeekFrom};
    let mut h = f.try_clone()?;
    let back = h.stream_position()?;
    h.seek(SeekFrom::Start(at))?;
    let n = h.read(buf);
    h.seek(SeekFrom::Start(back))?;
    n
}

pub(crate) fn read_at(f: &File, buf: &mut [u8], at: u64) -> usize {
    let mut n = 0;
    while n < buf.len() {
        match pread(f, &mut buf[n..], at + n as u64) {
            Ok(0) => break,
            Ok(k) => n += k,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(_) => break,
        }
    }
    n
}

fn time_high(fmt: EvtFormat, order: WordOrder, w: &[u8]) -> bool {
    match (fmt, w.len()) {
        (EvtFormat::Evt2, 4) => u32::from_le_bytes(w.try_into().unwrap()) >> 28 == 0x8,
        (EvtFormat::Evt3, 2) => u16::from_le_bytes(w.try_into().unwrap()) >> 12 == 0x8,
        (EvtFormat::Evt21, 8) => {
            let raw = u64::from_le_bytes(w.try_into().unwrap());
            let w = if order == WordOrder::Legacy { raw.rotate_left(32) } else { raw };
            w >> 60 == 0x8
        }
        _ => false,
    }
}

pub(crate) struct Plan<'a, F: Fn() -> AnyDecoder> {
    pub(crate) file: &'a File,
    pub(crate) header: u64,
    pub(crate) len: u64,
    pub(crate) format: EvtFormat,
    pub(crate) order: WordOrder,
    pub(crate) breaks: Vec<u64>,
    pub(crate) total: DecodeCounters,
    pub(crate) base: [u64; N],
    pub(crate) fresh: F,
}

struct Hits {
    want: Vec<usize>,
    found: [Option<Site>; N],
}

impl Hits {
    fn open(&self, k: usize, c: &[u64; N], base: &[u64; N]) -> bool {
        self.found[k].is_none() && c[k] > base[k]
    }
    fn any(&self, c0: &[u64; N], c1: &[u64; N], base: &[u64; N]) -> bool {
        self.want.iter().any(|&k| self.open(k, c1, base) && c1[k] > c0[k])
    }
    fn mark(&mut self, c0: &[u64; N], c1: &[u64; N], base: &[u64; N], at: (u64, u64), t: Option<(u64, u64)>, ev: (u64, u64)) {
        for i in 0..self.want.len() {
            let k = self.want[i];
            if self.open(k, c1, base) && c1[k] > c0[k] {
                let (lo, elo) = if KEYS[k].1 { t.unwrap_or((at.0, ev.0)) } else { (at.0, ev.0) };
                self.found[k] = Some((KEYS[k].0, (lo, at.1), (elo, ev.1)));
            }
        }
    }
    fn done(&self) -> bool {
        self.want.iter().all(|&k| self.found[k].is_some())
    }
}

pub(crate) fn locate<F: Fn() -> AnyDecoder>(p: &Plan<'_, F>, out: &mut Vec<Site>) {
    let want: Vec<usize> = (0..N).filter(|&k| key(&p.total, k) > p.base[k]).collect();
    if want.is_empty() {
        return;
    }
    let wb = p.format.word_bytes();
    let mut hits = Hits { want, found: Default::default() };
    let mut dec = (p.fresh)();
    let mut prior = DecodeCounters::default();
    let mut sink = Tally(0);
    let mut prev: Option<(AnyDecoder, u64, u64)> = None;
    let mut pbuf: Vec<u8> = Vec::with_capacity(2 * CHUNK);
    let mut buf = vec![0u8; CHUNK];
    let mut replay: Vec<u8> = Vec::with_capacity(2 * CHUNK);
    let (mut pos, mut nb) = (0u64, 0usize);
    let mut ended = false;
    loop {
        while p.breaks.get(nb).is_some_and(|&b| b <= pos) {
            if p.breaks[nb] == pos && pos > 0 {
                let (c0, e0) = (sum(&prior, dec.counters()), sink.0);
                dec.finish(&mut sink);
                let c1 = sum(&prior, dec.counters());
                hits.mark(&c0, &c1, &p.base, (pos, pos), None, (e0, sink.0));
                prior.add(dec.counters());
                let epochs = dec.epochs().clone();
                dec = (p.fresh)().with_epochs(epochs);
                prev = None;
            }
            nb += 1;
        }
        let cap = p.breaks.get(nb).map_or(CHUNK as u64, |&b| (b - pos).min(CHUNK as u64)).min(p.len.saturating_sub(pos)) as usize;
        let n = if cap == 0 { 0 } else { read_at(p.file, &mut buf[..cap], p.header + pos) };
        if n == 0 {
            ended = true;
            break;
        }
        let before = dec.clone();
        let (c0, e0) = (sum(&prior, dec.counters()), sink.0);
        dec.decode(&buf[..n], &mut sink);
        let c1 = sum(&prior, dec.counters());
        if hits.any(&c0, &c1, &p.base) {
            replay.clear();
            let (mut d, mut s, start) = match prev.take() {
                Some((d, e, at)) => {
                    replay.extend_from_slice(&pbuf);
                    (d, Tally(e), at)
                }
                None => (before.clone(), Tally(e0), pos),
            };
            replay.extend_from_slice(&buf[..n]);
            let mut t: Option<(u64, u64)> = None;
            let mut i = 0;
            while i < replay.len() {
                let j = (i + wb).min(replay.len());
                let at = start + i as u64;
                let (cb, eb) = (sum(&prior, d.counters()), s.0);
                d.decode(&replay[i..j], &mut s);
                let ca = sum(&prior, d.counters());
                hits.mark(&cb, &ca, &p.base, (at, start + j as u64), t, (eb, s.0));
                if time_high(p.format, p.order, &replay[i..j]) {
                    t = Some((at, eb));
                }
                i = j;
            }
            if hits.done() {
                break;
            }
        }
        prev = Some((before, e0, pos));
        pbuf.clear();
        pbuf.extend_from_slice(&buf[..n]);
        pos += n as u64;
    }
    if ended {
        let (c0, e0) = (sum(&prior, dec.counters()), sink.0);
        let pend = dec.pending_bytes() as u64;
        dec.finish(&mut sink);
        let c1 = sum(&prior, dec.counters());
        hits.mark(&c0, &c1, &p.base, (pos - pend.min(pos), pos), None, (e0, sink.0));
        for &k in &hits.want {
            if c1[k] != key(&p.total, k) {
                hits.found[k] = None;
            }
        }
    }
    out.extend(hits.found.into_iter().flatten());
}

#[derive(Clone, Debug)]
pub(crate) struct Grid {
    on: bool,
    broken: bool,
    marks: Vec<([u64; N], u64)>,
    back: [Option<Evt3Decoder>; 2],
    seen: [bool; N],
    states: Vec<(usize, Option<Evt3Decoder>)>,
    end: Option<(u64, [u64; N], u64, u64, [u64; N], u64)>,
}

impl Grid {
    pub(crate) fn new(on: bool) -> Self {
        Self { on, broken: !on, marks: vec![([0; N], 0)], back: [None, None], seen: [false; N], states: Vec::new(), end: None }
    }

    pub(crate) fn off(&mut self) {
        self.broken = true;
    }

    pub(crate) fn cut(&self, pos: u64) -> Option<u64> {
        (!self.broken).then(|| (pos / CHUNK as u64 + 1) * CHUNK as u64)
    }

    fn first(&mut self, c0: &[u64; N], c1: &[u64; N], chunk: usize) {
        if (0..N).any(|k| c1[k] > c0[k] && !self.seen[k]) {
            (0..N).for_each(|k| self.seen[k] |= c1[k] > c0[k]);
            self.states.push((chunk, self.back[0].clone()));
        }
    }

    pub(crate) fn mark(&mut self, d: &Evt3Decoder, at: u64) {
        if self.broken {
            return;
        }
        let next = self.marks.len() as u64 * CHUNK as u64;
        if at < next {
            return;
        }
        if at > next || self.end.is_some() {
            self.broken = true;
            return;
        }
        let c = keys(d.counters());
        let k = self.marks.len();
        let c0 = self.marks[k - 1].0;
        self.first(&c0, &c, k - 1);
        self.marks.push((c, d.delivered()));
        self.back[0] = self.back[1].take();
        self.back[1] = Some(d.clone());
    }

    pub(crate) fn end(&mut self, at: u64, before: (&DecodeCounters, u64, usize), after: &Evt3Decoder) {
        if self.broken || self.end.is_some() || at < (self.marks.len() as u64 - 1) * CHUNK as u64 || at >= self.marks.len() as u64 * CHUNK as u64 {
            self.broken = true;
            return;
        }
        let c = keys(before.0);
        if at > (self.marks.len() as u64 - 1) * CHUNK as u64 {
            let c0 = self.marks[self.marks.len() - 1].0;
            self.first(&c0, &c, self.marks.len() - 1);
        }
        self.end = Some((at, c, before.1, before.2 as u64, keys(after.counters()), after.delivered()));
    }
}

pub(crate) fn locate_grid<F: Fn() -> AnyDecoder>(p: &Plan<'_, F>, g: &Grid, out: &mut Vec<Site>) -> bool {
    let Some((len, before, e_before, pend, after, e_after)) = g.end else { return false };
    let total = keys(&p.total);
    if !g.on || g.broken || p.format != EvtFormat::Evt3 || !p.breaks.is_empty() || len != p.len || after != total {
        return false;
    }
    let want: Vec<usize> = (0..N).filter(|&k| total[k] > p.base[k]).collect();
    if want.is_empty() {
        return true;
    }
    let mut hits = Hits { want, found: Default::default() };
    let chunks = g.marks.len();
    let mut replay: Vec<u8> = Vec::with_capacity(2 * CHUNK);
    for j in 0..chunks {
        let a = (j * CHUNK) as u64;
        if a >= len {
            break;
        }
        let (c0, c1) = (&g.marks[j].0, if j + 1 < chunks { &g.marks[j + 1].0 } else { &before });
        if !hits.any(c0, c1, &p.base) {
            continue;
        }
        let Some((_, state)) = g.states.iter().find(|s| s.0 == j) else { return false };
        let from = j.saturating_sub(1);
        let start = (from * CHUNK) as u64;
        let stop = (((j + 1) * CHUNK) as u64).min(len);
        replay.resize((stop - start) as usize, 0);
        if read_at(p.file, &mut replay, p.header + start) != replay.len() {
            return false;
        }
        let mut d = state.clone().map_or_else(&p.fresh, AnyDecoder::Evt3);
        let mut s = Tally(g.marks[from].1);
        let mut t: Option<(u64, u64)> = None;
        let mut i = 0;
        while i < replay.len() {
            let k = (i + 2).min(replay.len());
            let at = start + i as u64;
            let (cb, eb) = (keys(d.counters()), s.0);
            d.decode(&replay[i..k], &mut s);
            let ca = keys(d.counters());
            hits.mark(&cb, &ca, &p.base, (at, start + k as u64), t, (eb, s.0));
            if time_high(p.format, p.order, &replay[i..k]) {
                t = Some((at, eb));
            }
            i = k;
        }
        if hits.done() {
            out.extend(hits.found.into_iter().flatten());
            return true;
        }
    }
    hits.mark(&before, &after, &p.base, (len - pend.min(len), len), None, (e_before, e_after));
    for &k in &hits.want {
        if after[k] != total[k] {
            hits.found[k] = None;
        }
    }
    out.extend(hits.found.into_iter().flatten());
    true
}

pub(crate) fn forward_skips(f: &File, header: u64, len: u64, out: &mut Vec<Site>) -> u64 {
    let mut buf = vec![0u8; 1 << 20];
    let (mut pos, mut ev, mut skips) = (0u64, 0u64, 0u64);
    let mut ring = [(0u64, 0u64); SKIP_RING];
    let (mut head, mut filled) = (0usize, 0usize);
    let mut last: Option<(u64, u64)> = None;
    while pos + 4 <= len {
        let cap = ((len - pos).min(buf.len() as u64) as usize) & !3;
        let n = read_at(f, &mut buf[..cap], header + pos) & !3;
        if n == 0 {
            break;
        }
        for (i, w) in buf[..n].chunks_exact(4).enumerate() {
            let w = u32::from_le_bytes(w.try_into().unwrap());
            match w >> 28 {
                0 | 1 => ev += last.is_some() as u64,
                0x8 => {
                    let v = (w & 0x0FFF_FFFF) as u64;
                    let at = pos + 4 * i as u64;
                    if let Some((p, poff)) = last {
                        if v < p {
                            filled = 0;
                        } else if v - p >= 2 && filled > 0 {
                            let (v0, e0) = ring[(head + SKIP_RING - filled) % SKIP_RING];
                            let (_, ep) = ring[(head + SKIP_RING - 1) % SKIP_RING];
                            if p > v0 && (ep - e0).saturating_mul(v - p - 1) >= SKIP_EXPECTED.saturating_mul(p - v0) {
                                skips += 1;
                                if skips == 1 {
                                    out.push(("time_high_forward_skips", (poff, at + 4), (ep, ev)));
                                }
                            }
                        }
                    }
                    ring[head] = (v, ev);
                    head = (head + 1) % SKIP_RING;
                    filled = (filled + 1).min(SKIP_RING);
                    last = Some((v, at));
                }
                _ => {}
            }
        }
        pos += n as u64;
    }
    skips
}

pub(crate) fn cd_backstep_max(f: &File, header: u64, len: u64) -> u64 {
    let mut buf = vec![0u8; 1 << 20];
    let (mut pos, mut th, mut last, mut max) = (0u64, None::<u64>, None::<u64>, 0u64);
    while pos + 4 <= len {
        let cap = ((len - pos).min(buf.len() as u64) as usize) & !3;
        let n = read_at(f, &mut buf[..cap], header + pos) & !3;
        if n == 0 {
            break;
        }
        for w in buf[..n].chunks_exact(4) {
            let w = u32::from_le_bytes(w.try_into().unwrap());
            match w >> 28 {
                0 | 1 => {
                    if let Some(h) = th {
                        let t = (h << 6) | u64::from((w >> 22) & 0x3F);
                        if let Some(l) = last {
                            if t < l {
                                max = max.max(l - t);
                            }
                        }
                        last = Some(last.map_or(t, |l| l.max(t)));
                    }
                }
                0x8 => th = Some(u64::from(w & 0x0FFF_FFFF)),
                _ => {}
            }
        }
        pos += n as u64;
    }
    max
}

pub(crate) const TIME_LOW_REPEAT: &str = "evt3_time_low_repeat";

pub(crate) fn evt3_scan(f: &File, header: u64, len: u64, breaks: &[u64], out: &mut Vec<Site>) -> (u64, u64) {
    let (repeats, hits, _) = evt3_scan_with(f, header, len, breaks, out, wide_scan());
    (repeats, hits)
}

fn wide_scan() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx512bw") && std::arch::is_x86_feature_detected!("avx512bitalg") && std::arch::is_x86_feature_detected!("avx512vbmi2")
    }
    #[cfg(target_arch = "aarch64")]
    {
        true
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        false
    }
}

pub(crate) struct Evt3Fused {
    s: Scan,
    sites: Vec<Site>,
    at: u64,
    wide: bool,
    ok: bool,
}

impl Evt3Fused {
    pub(crate) fn new() -> Self {
        Evt3Fused { s: Scan::default(), sites: Vec::new(), at: 0, wide: wide_scan(), ok: true }
    }

    pub(crate) fn feed(&mut self, b: &[u8], from: u64) {
        if !self.ok {
            return;
        }
        if from != self.at || from % 2 != 0 {
            self.ok = false;
            return;
        }
        self.s.feed(&b[..b.len() & !1], from, &mut self.sites, self.wide);
        self.at = from + b.len() as u64;
    }

    pub(crate) fn result(&self, len: u64, out: &mut Vec<Site>) -> Option<(u64, u64)> {
        if !self.ok || self.at != len {
            return None;
        }
        let mut gap = self.s.gap.clone();
        gap.finish(self.s.ev);
        out.extend(self.sites.iter().copied());
        out.extend(gap.site.take());
        Some((self.s.repeats, gap.hits))
    }
}

#[derive(Clone, Default)]
struct Scan {
    ev: u64,
    repeats: u64,
    th: Option<u32>,
    last: Option<(u32, u64)>,
    gap: GapScan,
}

impl Scan {
    #[inline(always)]
    fn time_word(&mut self, w: u16, at: u64, ev: u64, out: &mut Vec<Site>) {
        let pay = u32::from(w & 0x0FFF);
        if w >> 12 == 8 {
            self.th = Some(pay);
            self.gap.time_high(pay);
            return;
        }
        self.gap.time_low(pay, at, ev);
        let t = self.th.map(|h| (h << 12) | pay);
        if let (Some(t), Some((p, poff))) = (t, self.last) {
            if t == p {
                self.repeats += 1;
                if self.repeats == 1 {
                    out.push((TIME_LOW_REPEAT, (poff, at + 2), (ev, ev)));
                }
            }
        }
        self.last = t.map(|t| (t, at));
    }

    fn feed(&mut self, b: &[u8], pos: u64, out: &mut Vec<Site>, wide: bool) {
        #[cfg(target_arch = "x86_64")]
        let done = if wide { unsafe { self.blocks(b, pos, out) } } else { 0 };
        #[cfg(target_arch = "aarch64")]
        let done = if wide { unsafe { self.blocks_neon(b, pos, out) } } else { 0 };
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        let done = {
            let _ = wide;
            0
        };
        self.words(&b[done..], pos + done as u64, out);
    }

    fn words(&mut self, b: &[u8], pos: u64, out: &mut Vec<Site>) {
        for (i, c) in b.chunks_exact(2).enumerate() {
            let w = u16::from_le_bytes([c[0], c[1]]);
            let pay = u32::from(w & 0x0FFF);
            match w >> 12 {
                2 => self.ev += 1,
                4 => self.ev += u64::from(pay.count_ones()),
                5 => self.ev += u64::from((pay & 0xFF).count_ones()),
                6 | 8 => self.time_word(w, pos + 2 * i as u64, self.ev, out),
                _ => {}
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    fn fast_times(&mut self, b: &[u8], i: usize, pos: u64, mut m: u32, pre: &[u16; 8]) -> u32 {
        let (Some(th), Some((mut lt, mut lat))) = (self.th, self.gap.last) else { return m };
        let base = self.gap.th_u * 4096;
        let due = self.gap.pend.front().map_or(i64::MAX, |p| p.ta + GAP_WIN);
        let mut tl_last = None;
        while m != 0 {
            let k = m.trailing_zeros() as usize;
            let at = i + 2 * k;
            let w = u16::from_le_bytes([b[at], b[at + 1]]);
            let pay = u32::from(w & 0x0FFF);
            if w >> 12 == 8 {
                if pay != th {
                    break;
                }
            } else {
                let t = base + i64::from(pay);
                if !(1..GAP_MIN).contains(&(t - lt)) || t >= due {
                    break;
                }
                self.gap.hist.push(t, self.ev + u64::from(pre[k]));
                (lt, lat, tl_last) = (t, pos + at as u64, Some(pay));
            }
            m &= m - 1;
        }
        if let Some(pay) = tl_last {
            self.gap.last = Some((lt, lat));
            self.last = Some(((th << 12) | pay, lat));
            let bound = self.gap.pend.front().map_or(lt, |p| p.tb.min(lt)) + 1 - GAP_WIN;
            self.gap.hist.trim(bound);
        }
        m
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn vec_times(&mut self, pay: std::arch::aarch64::uint16x8_t, ty: std::arch::aarch64::uint16x8_t, p: std::arch::aarch64::uint16x8_t, at0: u64) -> bool {
        use std::arch::aarch64::*;
        let (Some(th), Some((lt, _))) = (self.th, self.gap.last) else { return false };
        let base = self.gap.th_u * 4096;
        let prev = lt - base;
        if !(-256..4096).contains(&prev) {
            return false;
        }
        unsafe {
            let bits = vld1q_u16(LANE_BITS.as_ptr());
            let m6 = vceqq_u16(ty, vdupq_n_u16(6));
            let m8 = vceqq_u16(ty, vdupq_n_u16(8));
            if vmaxvq_u16(vbicq_u16(m8, vceqq_u16(pay, vdupq_n_u16(th as u16)))) != 0 {
                return false;
            }
            let b6 = vaddvq_u16(vandq_u16(m6, bits)) as usize;
            if b6 == 0 {
                return true;
            }
            let cnt = b6.count_ones() as usize;
            let idx = vld1q_u8(COMPACT16[b6].as_ptr());
            let tc = vreinterpretq_u16_u8(vqtbl1q_u8(vreinterpretq_u8_u16(pay), idx));
            let ec = vreinterpretq_u16_u8(vqtbl1q_u8(vreinterpretq_u8_u16(p), idx));
            let d1 = vsubq_u16(vsubq_u16(tc, vextq_u16::<7>(vdupq_n_u16(prev as u16), tc)), vdupq_n_u16(1));
            let ok = vcltq_u16(d1, vdupq_n_u16((GAP_MIN - 1) as u16));
            if vmaxvq_u16(vbicq_u16(vld1q_u16(FIRST_LANES[cnt].as_ptr()), ok)) != 0 {
                return false;
            }
            let mut tl = [0u16; 8];
            vst1q_u16(tl.as_mut_ptr(), tc);
            let t_last = base + i64::from(tl[cnt - 1]);
            if self.gap.pend.front().is_some_and(|q| q.ta + GAP_WIN <= t_last) {
                return false;
            }
            let h = &mut self.gap.hist;
            h.room(8);
            let n = h.t.len();
            let (tp, ep) = (h.t.as_mut_ptr().add(n).cast::<u64>(), h.e.as_mut_ptr().add(n));
            let (bt, be) = (vdupq_n_u64(base as u64), vdupq_n_u64(self.ev));
            let (ta, tb) = (vmovl_u16(vget_low_u16(tc)), vmovl_high_u16(tc));
            vst1q_u64(tp, vaddw_u32(bt, vget_low_u32(ta)));
            vst1q_u64(tp.add(2), vaddw_high_u32(bt, ta));
            vst1q_u64(tp.add(4), vaddw_u32(bt, vget_low_u32(tb)));
            vst1q_u64(tp.add(6), vaddw_high_u32(bt, tb));
            let (ea, eb) = (vmovl_u16(vget_low_u16(ec)), vmovl_high_u16(ec));
            vst1q_u64(ep, vaddw_u32(be, vget_low_u32(ea)));
            vst1q_u64(ep.add(2), vaddw_high_u32(be, ea));
            vst1q_u64(ep.add(4), vaddw_u32(be, vget_low_u32(eb)));
            vst1q_u64(ep.add(6), vaddw_high_u32(be, eb));
            h.t.set_len(n + cnt);
            h.e.set_len(n + cnt);
            let at = at0 + 2 * (15 - (b6 as u16).leading_zeros()) as u64;
            self.gap.last = Some((t_last, at));
            let bound = self.gap.pend.front().map_or(t_last, |q| q.tb.min(t_last)) + 1 - GAP_WIN;
            self.gap.hist.trim(bound);
            self.last = Some(((th << 12) | u32::from(tl[cnt - 1]), at));
        }
        true
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(never)]
    unsafe fn neon_run(&mut self, b: &[u8], mut i: usize, pos: u64) -> usize {
        use std::arch::aarch64::*;
        let (Some(th), Some((lt, mut lat))) = (self.th, self.gap.last) else { return i };
        let base = self.gap.th_u * 4096;
        if !(-256..4096).contains(&(lt - base)) {
            return i;
        }
        let front = self.gap.pend.front().map(|q| (q.tb, q.ta + GAP_WIN - base));
        let due = front.map_or(1 << 20, |f| f.1).clamp(0, 1 << 20) as u32;
        let mut prev = (lt - base) as u16;
        let mut ev = self.ev;
        let mut any = false;
        unsafe {
            let (f12, f8, one, z) = (vdupq_n_u16(0x0FFF), vdupq_n_u16(0x00FF), vdupq_n_u16(1), vdupq_n_u16(0));
            let (thv, bits, lim) = (vdupq_n_u16(th as u16), vld1q_u16(LANE_BITS.as_ptr()), vdupq_n_u16((GAP_MIN - 1) as u16));
            let (bt, n6, n8) = (vdupq_n_u64(base as u64), vdupq_n_u16(6), vdupq_n_u16(8));
            'outer: loop {
                let k = ((b.len() - i) / 16).min(1024);
                if k == 0 {
                    break;
                }
                let h = &mut self.gap.hist;
                h.room(8 * k);
                let mut n = h.t.len();
                let (tp, ep) = (h.t.as_mut_ptr().cast::<u64>(), h.e.as_mut_ptr());
                let mut stop = false;
                for _ in 0..k {
                    let w = vld1q_u16(b.as_ptr().add(i).cast());
                    let ty = vshrq_n_u16::<12>(w);
                    let m2 = vceqq_u16(ty, vdupq_n_u16(2));
                    let m4 = vceqq_u16(ty, vdupq_n_u16(4));
                    let m5 = vceqq_u16(ty, vdupq_n_u16(5));
                    let m6 = vceqq_u16(ty, n6);
                    let m8 = vceqq_u16(ty, n8);
                    let pay = vandq_u16(w, vbslq_u16(m5, f8, f12));
                    let pc = vpaddlq_u8(vcntq_u8(vreinterpretq_u8_u16(pay)));
                    let c = vorrq_u16(vandq_u16(pc, vorrq_u16(m4, m5)), vandq_u16(one, m2));
                    if vmaxvq_u16(vorrq_u16(m6, m8)) == 0 {
                        ev += u64::from(vaddvq_u16(c));
                        i += 16;
                        continue;
                    }
                    if vmaxvq_u16(vbicq_u16(m8, vceqq_u16(pay, thv))) != 0 {
                        stop = true;
                        break;
                    }
                    let mut p = vaddq_u16(c, vextq_u16::<7>(z, c));
                    p = vaddq_u16(p, vextq_u16::<6>(z, p));
                    p = vaddq_u16(p, vextq_u16::<4>(z, p));
                    let b6 = vaddvq_u16(vandq_u16(m6, bits)) as usize;
                    if b6 != 0 {
                        let idx = vld1q_u8(COMPACT16[b6].as_ptr());
                        let tc = vreinterpretq_u16_u8(vqtbl1q_u8(vreinterpretq_u8_u16(pay), idx));
                        let ec = vreinterpretq_u16_u8(vqtbl1q_u8(vreinterpretq_u8_u16(p), idx));
                        let d1 = vsubq_u16(vsubq_u16(tc, vextq_u16::<7>(vdupq_n_u16(prev), tc)), one);
                        let cnt = b6.count_ones() as usize;
                        if vmaxvq_u16(vbicq_u16(vld1q_u16(FIRST_LANES[cnt].as_ptr()), vcltq_u16(d1, lim))) != 0 {
                            stop = true;
                            break;
                        }
                        let tl = vmaxvq_u16(tc);
                        if u32::from(tl) >= due {
                            stop = true;
                            break;
                        }
                        let be = vdupq_n_u64(ev);
                        let (ta, tb) = (vmovl_u16(vget_low_u16(tc)), vmovl_high_u16(tc));
                        let (t0, e0) = (tp.add(n), ep.add(n));
                        vst1q_u64(t0, vaddw_u32(bt, vget_low_u32(ta)));
                        vst1q_u64(t0.add(2), vaddw_high_u32(bt, ta));
                        vst1q_u64(t0.add(4), vaddw_u32(bt, vget_low_u32(tb)));
                        vst1q_u64(t0.add(6), vaddw_high_u32(bt, tb));
                        let (ea, eb) = (vmovl_u16(vget_low_u16(ec)), vmovl_high_u16(ec));
                        vst1q_u64(e0, vaddw_u32(be, vget_low_u32(ea)));
                        vst1q_u64(e0.add(2), vaddw_high_u32(be, ea));
                        vst1q_u64(e0.add(4), vaddw_u32(be, vget_low_u32(eb)));
                        vst1q_u64(e0.add(6), vaddw_high_u32(be, eb));
                        n += cnt;
                        prev = tl;
                        lat = pos + (i + 2 * (15 - (b6 as u16).leading_zeros() as usize)) as u64;
                        any = true;
                    }
                    ev += u64::from(vgetq_lane_u16::<7>(p));
                    i += 16;
                }
                h.t.set_len(n);
                h.e.set_len(n);
                if any {
                    let t_last = base + i64::from(prev);
                    h.trim(front.map_or(t_last, |f| f.0.min(t_last)) + 1 - GAP_WIN);
                }
                if stop {
                    break 'outer;
                }
            }
        }
        self.ev = ev;
        if any {
            self.gap.last = Some((base + i64::from(prev), lat));
            self.last = Some(((th << 12) | u32::from(prev), lat));
        }
        i
    }

    #[cfg(target_arch = "aarch64")]
    unsafe fn blocks_neon(&mut self, b: &[u8], pos: u64, out: &mut Vec<Site>) -> usize {
        use std::arch::aarch64::*;
        const BITS: [u16; 8] = [1, 2, 4, 8, 16, 32, 64, 128];
        unsafe {
            let (f12, f8, one, z) = (vdupq_n_u16(0x0FFF), vdupq_n_u16(0x00FF), vdupq_n_u16(1), vdupq_n_u16(0));
            let bits = vld1q_u16(BITS.as_ptr());
            let mut pre = [0u16; 8];
            let mut i = 0;
            while i + 16 <= b.len() {
                let w = vld1q_u16(b.as_ptr().add(i).cast());
                let ty = vshrq_n_u16::<12>(w);
                let m2 = vceqq_u16(ty, vdupq_n_u16(2));
                let m4 = vceqq_u16(ty, vdupq_n_u16(4));
                let m5 = vceqq_u16(ty, vdupq_n_u16(5));
                let mt = vorrq_u16(vceqq_u16(ty, vdupq_n_u16(6)), vceqq_u16(ty, vdupq_n_u16(8)));
                let pay = vandq_u16(w, vbslq_u16(m5, f8, f12));
                let pc = vpaddlq_u8(vcntq_u8(vreinterpretq_u8_u16(pay)));
                let c = vorrq_u16(vandq_u16(pc, vorrq_u16(m4, m5)), vandq_u16(one, m2));
                let tm = vaddvq_u16(vandq_u16(mt, bits));
                if tm == 0 {
                    self.ev += u64::from(vaddvq_u16(c));
                    i += 16;
                    continue;
                }
                let mut p = vaddq_u16(c, vextq_u16::<7>(z, c));
                p = vaddq_u16(p, vextq_u16::<6>(z, p));
                p = vaddq_u16(p, vextq_u16::<4>(z, p));
                if self.vec_times(pay, ty, p, pos + i as u64) {
                    self.ev += u64::from(vgetq_lane_u16::<7>(p));
                    i += 16;
                    i = self.neon_run(b, i, pos);
                    continue;
                }
                vst1q_u16(pre.as_mut_ptr(), p);
                let mut m = self.fast_times(b, i, pos, tm as u32, &pre);
                while m != 0 {
                    let k = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let at = i + 2 * k;
                    self.time_word(u16::from_le_bytes([b[at], b[at + 1]]), pos + at as u64, self.ev + u64::from(pre[k]), out);
                }
                self.ev += u64::from(pre[7]);
                i += 16;
            }
            i
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw,avx512bitalg,avx512vbmi2")]
    unsafe fn blocks(&mut self, b: &[u8], pos: u64, out: &mut Vec<Site>) -> usize {
        use std::arch::x86_64::*;
        const LANES: [u16; 32] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31];
        unsafe {
            let lane = _mm512_loadu_si512(LANES.as_ptr().cast());
            let (one, f12, f8) = (_mm512_set1_epi16(1), _mm512_set1_epi16(0x0FFF), _mm512_set1_epi16(0x00FF));
            let mut pre = [0u16; 32];
            let mut i = 0;
            while i + 64 <= b.len() {
                let w = _mm512_loadu_si512(b.as_ptr().add(i).cast());
                let ty = _mm512_srli_epi16::<12>(w);
                let is = |t: i16| _mm512_cmpeq_epi16_mask(ty, _mm512_set1_epi16(t));
                let (m2, m4, m5, m6, m8) = (is(2), is(4), is(5), is(6), is(8));
                let mt = m6 | m8;
                let pay = _mm512_and_si512(w, _mm512_mask_blend_epi16(m5, f12, f8));
                let c = _mm512_mask_mov_epi16(_mm512_maskz_popcnt_epi16(m4 | m5, pay), m2, one);
                if mt != 0 {
                    let mut p = c;
                    for s in [1i16, 2, 4, 8, 16] {
                        p = _mm512_add_epi16(p, _mm512_maskz_permutexvar_epi16(!0u32 << s, _mm512_sub_epi16(lane, _mm512_set1_epi16(s)), p));
                    }
                    let sum = _mm_extract_epi16::<7>(_mm512_extracti32x4_epi32::<3>(p)) as u64;
                    if self.run(m6, m8, pay, lane, pos + i as u64, p) {
                        self.ev += sum;
                        i += 64;
                        continue;
                    }
                    _mm512_storeu_si512(pre.as_mut_ptr().cast(), p);
                    let mut m = mt;
                    while m != 0 {
                        let k = m.trailing_zeros() as usize;
                        m &= m - 1;
                        let at = i + 2 * k;
                        self.time_word(u16::from_le_bytes([b[at], b[at + 1]]), pos + at as u64, self.ev + u64::from(pre[k]), out);
                    }
                    self.ev += sum;
                    i += 64;
                    continue;
                }
                self.ev += _mm512_reduce_add_epi32(_mm512_madd_epi16(c, one)) as u64;
                i += 64;
            }
            i
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw,avx512vbmi2")]
    unsafe fn run(&mut self, m6: u32, m8: u32, pay: std::arch::x86_64::__m512i, lane: std::arch::x86_64::__m512i, at0: u64, pre: std::arch::x86_64::__m512i) -> bool {
        use std::arch::x86_64::*;
        let (Some(th), Some((lt, _))) = (self.th, self.gap.last) else { return false };
        let base = self.gap.th_u * 4096;
        let prev = lt - base;
        if !(-256..4096).contains(&prev) {
            return false;
        }
        unsafe {
            if _mm512_mask_cmpneq_epi16_mask(m8, pay, _mm512_set1_epi16(th as i16)) != 0 {
                return false;
            }
            if m6 == 0 {
                return true;
            }
            let cnt = m6.count_ones() as usize;
            let live = u32::MAX >> (32 - cnt);
            let tc = _mm512_maskz_compress_epi16(m6, pay);
            let pv = _mm512_set1_epi16(prev as i16);
            let d = _mm512_sub_epi16(tc, _mm512_mask_permutexvar_epi16(pv, !1u32, _mm512_sub_epi16(lane, _mm512_set1_epi16(1)), tc));
            let ok = _mm512_mask_cmpge_epi16_mask(live, d, _mm512_set1_epi16(1)) & _mm512_mask_cmplt_epi16_mask(live, d, _mm512_set1_epi16(GAP_MIN as i16));
            if ok != live {
                return false;
            }
            let (mut tl, mut ev) = ([0u16; 32], [0u16; 32]);
            _mm512_storeu_si512(tl.as_mut_ptr().cast(), tc);
            _mm512_storeu_si512(ev.as_mut_ptr().cast(), _mm512_maskz_compress_epi16(m6, pre));
            let k = 31 - m6.leading_zeros() as usize;
            let t_last = base + i64::from(tl[cnt - 1]);
            if self.gap.pend.front().is_some_and(|p| p.ta + GAP_WIN <= t_last) {
                return false;
            }
            let (bt, be) = (_mm512_set1_epi64(base), _mm512_set1_epi64(self.ev as i64));
            self.gap.hist.room(32);
            let n = self.gap.hist.t.len();
            let (tp, ep) = (self.gap.hist.t.as_mut_ptr().add(n), self.gap.hist.e.as_mut_ptr().add(n));
            let mut g = 0;
            while g < cnt {
                _mm512_storeu_si512(tp.add(g).cast(), _mm512_add_epi64(bt, _mm512_cvtepu16_epi64(_mm_loadu_si128(tl.as_ptr().add(g).cast()))));
                _mm512_storeu_si512(ep.add(g).cast(), _mm512_add_epi64(be, _mm512_cvtepu16_epi64(_mm_loadu_si128(ev.as_ptr().add(g).cast()))));
                g += 8;
            }
            self.gap.hist.t.set_len(n + cnt);
            self.gap.hist.e.set_len(n + cnt);
            let at = at0 + 2 * k as u64;
            self.gap.last = Some((t_last, at));
            let bound = self.gap.pend.front().map_or(t_last, |p| p.tb.min(t_last)) + 1 - GAP_WIN;
            self.gap.hist.trim_wide(bound);
            self.last = Some(((th << 12) | u32::from(tl[cnt - 1]), at));
        }
        true
    }
}

pub(crate) fn evt3_scan_with(f: &File, header: u64, len: u64, breaks: &[u64], out: &mut Vec<Site>, wide: bool) -> (u64, u64, u64) {
    let mut buf = vec![0u8; 1 << 20];
    let (mut pos, mut nb) = (0u64, 0usize);
    let mut s = Scan::default();
    while pos + 2 <= len {
        while breaks.get(nb).is_some_and(|&b| b <= pos) {
            if breaks[nb] == pos && pos > 0 {
                s.th = None;
                s.last = None;
                s.gap.finish(s.ev);
            }
            nb += 1;
        }
        let mut cap = (len - pos).min(buf.len() as u64);
        if let Some(&b) = breaks.get(nb) {
            cap = cap.min(b - pos);
        }
        let n = read_at(f, &mut buf[..cap as usize], header + pos);
        if n < 2 {
            break;
        }
        s.feed(&buf[..n & !1], pos, out, wide);
        pos += (n & !1) as u64;
    }
    s.gap.finish(s.ev);
    out.extend(s.gap.site.take());
    (s.repeats, s.gap.hits, s.ev)
}


pub(crate) const SHORT_GAP_LOSS: &str = "evt3_short_gap_loss";
const GAP_MIN: i64 = 200;
const GAP_MAX: i64 = 5000;
const GAP_WIN: i64 = 10_000;
const GAP_BIN: i64 = 1_000;
const GAP_E_MAX: f64 = 4000.0;
const GAP_HIST_CAP: usize = 1 << 20;
const GAP_PEND_CAP: usize = 1 << 16;

#[cfg(target_arch = "aarch64")]
const LANE_BITS: [u16; 8] = [1, 2, 4, 8, 16, 32, 64, 128];

#[cfg(target_arch = "aarch64")]
static COMPACT16: [[u8; 16]; 256] = {
    let mut t = [[0xFFu8; 16]; 256];
    let mut m = 0;
    while m < 256 {
        let (mut k, mut i) = (0, 0);
        while i < 8 {
            if (m >> i) & 1 == 1 {
                t[m][2 * k] = 2 * i as u8;
                t[m][2 * k + 1] = 2 * i as u8 + 1;
                k += 1;
            }
            i += 1;
        }
        m += 1;
    }
    t
};

#[cfg(target_arch = "aarch64")]
static FIRST_LANES: [[u16; 8]; 9] = {
    let mut t = [[0u16; 8]; 9];
    let mut n = 0;
    while n < 9 {
        let mut i = 0;
        while i < n {
            t[n][i] = 0xFFFF;
            i += 1;
        }
        n += 1;
    }
    t
};

#[derive(Clone, Default)]
struct Hist {
    t: Vec<i64>,
    e: Vec<u64>,
    head: usize,
}

impl Hist {
    fn get(&self, i: usize) -> Option<(i64, u64)> {
        let k = self.head + i;
        (k < self.t.len()).then(|| (self.t[k], self.e[k]))
    }

    fn partition_point(&self, a: i64) -> usize {
        self.t[self.head..].partition_point(|&x| x < a)
    }

    #[inline(always)]
    fn room(&mut self, k: usize) {
        if self.t.capacity() - self.t.len() < k || self.e.capacity() - self.e.len() < k {
            self.grow(k);
        }
    }

    #[cold]
    #[inline(never)]
    fn grow(&mut self, k: usize) {
        let (h, n) = (self.head, self.t.len());
        if h > 0 && h >= n - h {
            self.t.copy_within(h..n, 0);
            self.e.copy_within(h..n, 0);
            self.t.truncate(n - h);
            self.e.truncate(n - h);
            self.head = 0;
        }
        let more = k.max(4096).max(self.t.len());
        if self.t.capacity() - self.t.len() < k {
            self.t.reserve(more);
        }
        if self.e.capacity() - self.e.len() < k {
            self.e.reserve(more);
        }
    }

    fn push(&mut self, t: i64, e: u64) {
        self.room(1);
        self.t.push(t);
        self.e.push(e);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn trim_wide(&mut self, bound: i64) {
        use std::arch::x86_64::*;
        let n = self.t.len();
        let mut h = self.head.max(n.saturating_sub(GAP_HIST_CAP));
        let b = _mm512_set1_epi64(bound);
        while h + 8 <= n {
            let m = _mm512_cmplt_epi64_mask(unsafe { _mm512_loadu_si512(self.t.as_ptr().add(h).cast()) }, b);
            h += m.trailing_ones() as usize;
            if m != 0xFF {
                self.head = h;
                return;
            }
        }
        while h < n && self.t[h] < bound {
            h += 1;
        }
        self.head = h;
    }

    #[inline(always)]
    fn trim(&mut self, bound: i64) {
        let n = self.t.len();
        let mut h = self.head.max(n.saturating_sub(GAP_HIST_CAP));
        while h < n && self.t[h] < bound {
            h += 1;
        }
        self.head = h;
    }
}

#[derive(Clone)]
struct Pend {
    tb: i64,
    ta: i64,
    at: (u64, u64),
    ev: u64,
}

#[derive(Clone, Default)]
struct GapScan {
    th: Option<u32>,
    th_u: i64,
    first: Option<i64>,
    last: Option<(i64, u64)>,
    hist: Hist,
    pend: std::collections::VecDeque<Pend>,
    hits: u64,
    site: Option<Site>,
}

impl GapScan {
    fn time_high(&mut self, v: u32) {
        let step = match self.th {
            None => {
                self.th_u = i64::from(v);
                0
            }
            Some(p) => {
                let d = i64::from(v.wrapping_sub(p) & 0xFFF);
                if d >= 2048 { d - 4096 } else { d }
            }
        };
        self.th_u += step;
        self.th = Some(v);
    }

    fn count(&self, a: i64, b: i64, end: u64) -> f64 {
        let at = |i: usize| self.hist.get(i).map_or(end, |e| e.1);
        let (ia, ib) = (self.hist.partition_point(a), self.hist.partition_point(b));
        at(ib).saturating_sub(at(ia)) as f64
    }

    fn judge(&mut self, p: &Pend, t_last: i64, end: u64) {
        let mut c = [0f64; 20];
        let mut n = 0;
        for k in 0..10 {
            let a = p.tb + 1 - GAP_WIN + k * GAP_BIN;
            if self.first.is_some_and(|f| a >= f) {
                c[n] = self.count(a, a + GAP_BIN, end);
                n += 1;
            }
        }
        for k in 0..10 {
            let a = p.ta + k * GAP_BIN;
            if a + GAP_BIN <= t_last + 1 {
                c[n] = self.count(a, a + GAP_BIN, end);
                n += 1;
            }
        }
        if n < 5 {
            return;
        }
        let c = &mut c[..n];
        c.sort_by(f64::total_cmp);
        let median = if n % 2 == 1 { c[n / 2] } else { (c[n / 2 - 1] + c[n / 2]) / 2.0 };
        if (p.ta - p.tb) as f64 * (median / 1000.0) > GAP_E_MAX {
            self.hits += 1;
            self.site.get_or_insert((SHORT_GAP_LOSS, p.at, (p.ev, p.ev)));
        }
    }

    fn time_low(&mut self, tl: u32, at: u64, ev: u64) {
        if self.th.is_none() {
            return;
        }
        let t = self.th_u * 4096 + i64::from(tl);
        self.first.get_or_insert(t);
        self.hist.push(t, ev);
        while self.pend.front().is_some_and(|p| p.ta + GAP_WIN <= t) {
            let p = self.pend.pop_front().unwrap();
            self.judge(&p, t, ev);
        }
        if let Some((prev, poff)) = self.last {
            if (GAP_MIN..GAP_MAX).contains(&(t - prev)) {
                if self.pend.len() >= GAP_PEND_CAP {
                    self.pend.pop_front();
                }
                self.pend.push_back(Pend { tb: prev, ta: t, at: (poff, at + 2), ev });
            }
        }
        self.trim(t);
        self.last = Some((t, at));
    }

    #[inline(always)]
    fn trim(&mut self, t: i64) {
        let bound = self.pend.front().map_or(t, |p| p.tb.min(t)) + 1 - GAP_WIN;
        self.hist.trim(bound);
    }

    fn finish(&mut self, ev: u64) {
        let t_last = self.last.map_or(0, |l| l.0);
        while let Some(p) = self.pend.pop_front() {
            self.judge(&p, t_last, ev);
        }
        *self = GapScan { hits: self.hits, site: self.site.take(), ..GapScan::default() };
    }
}

#[cfg(test)]
mod scan_tests {
    use super::*;
    use std::io::Read;
    use std::path::{Path, PathBuf};

    fn header_of(p: &Path) -> (u64, u64) {
        let mut head = vec![0u8; 1 << 16];
        let n = File::open(p).unwrap().read(&mut head).unwrap();
        let mut at = 0;
        while at < n && head[at] == b'%' {
            at += head[at..n].iter().position(|&c| c == b'\n').unwrap() + 1;
        }
        (at as u64, std::fs::metadata(p).unwrap().len() - at as u64)
    }

    fn both(p: &Path, header: u64, len: u64, breaks: &[u64]) -> (u64, u64, u64, usize) {
        let f = File::open(p).unwrap();
        let (mut a, mut b) = (vec![], vec![]);
        let x = evt3_scan_with(&f, header, len, breaks, &mut a, false);
        let y = evt3_scan_with(&f, header, len, breaks, &mut b, true);
        assert_eq!((x, &a), (y, &b), "{} len {len} breaks {breaks:?}", p.display());
        if breaks.is_empty() {
            let bytes = std::fs::read(p).unwrap();
            let body = &bytes[header as usize..(header + len) as usize];
            for step in [262_144usize, 100_002, 4_098] {
                let mut fz = Evt3Fused::new();
                for (i, c) in body.chunks(step).enumerate() {
                    fz.feed(c, (i * step) as u64);
                }
                let mut sites = vec![];
                assert_eq!(fz.result(len, &mut sites), Some((x.0, x.1)), "{} len {len} step {step}", p.display());
                assert_eq!(sites, a, "{} len {len} step {step}", p.display());
            }
        }
        (x.0, x.1, x.2, a.len())
    }

    fn all_cases(p: &Path, header: u64, len: u64) {
        let cuts = [len, len - 3, len - 64 * 1024 - 2];
        for l in cuts {
            for breaks in [vec![], vec![(l / 3) & !1, (l / 2) & !1, ((l / 2) & !1) + 66]] {
                let r = both(p, header, l, &breaks);
                eprintln!("{} len {l} breaks {}: repeats {} gap hits {} events {} sites {}", p.display(), breaks.len(), r.0, r.1, r.2, r.3);
            }
        }
    }

    #[test]
    fn wide_scan_equals_word_scan() {
        if !wide_scan() {
            return;
        }
        let root = PathBuf::from(std::env::var("EVENT_VISION_SDK_OPENEB_REF").unwrap_or_default());
        for name in ["data/pedestrians.raw", "data/laser.raw"] {
            let p = root.join(name);
            if !p.exists() {
                continue;
            }
            let (h, total) = header_of(&p);
            let len = total.min(24 << 20);
            all_cases(&p, h, len);
            for jump in [false, true] {
                let mut bytes = std::fs::read(&p).unwrap();
                bytes.truncate((h + len) as usize);
                let (mut i, mut lows) = (h as usize, 0);
                while i + 4 <= bytes.len() {
                    if bytes[i + 1] >> 4 == 6 {
                        lows += 1;
                        if jump && lows % 1009 == 0 {
                            let w = (u16::from_le_bytes([bytes[i], bytes[i + 1]]) & 0x0FFF) + 300 * (1 + (lows / 1009) as u16 % 8);
                            bytes[i..i + 2].copy_from_slice(&(0x6000 | (w & 0x0FFF)).to_le_bytes());
                        } else if !jump && lows % 997 == 0 {
                            let w = [bytes[i], bytes[i + 1]];
                            bytes[i + 2..i + 4].copy_from_slice(&w);
                        }
                    }
                    i += 2;
                }
                let q = std::env::temp_dir().join(format!("event-vision-sdk-scan-{}-{}-{jump}", std::process::id(), lows));
                std::fs::write(&q, &bytes).unwrap();
                all_cases(&q, h, len);
                std::fs::remove_file(&q).unwrap();
            }
        }
        let files: Vec<String> = std::env::var("EVENT_VISION_SDK_LOCATE_FILES").map(|v| v.split(':').map(String::from).collect()).unwrap_or_default();
        for f in files {
            let p = PathBuf::from(&f);
            let (h, total) = header_of(&p);
            let r = both(&p, h, total, &[]);
            eprintln!("{f} whole: repeats {} gap hits {} events {} sites {}", r.0, r.1, r.2, r.3);
        }
    }
}
