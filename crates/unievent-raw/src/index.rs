#[cfg(unix)]
use crate::par::{on_blocks, participants, read_range};
use crate::{header_sha256, RawError, RawReader};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
#[cfg(unix)]
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
#[cfg(unix)]
use std::sync::Mutex;
#[cfg(unix)]
use unievent_core::Sink;
#[cfg(unix)]
use unievent_evt::evt3::VectorBase;
use unievent_evt::evt3::Evt3Seam;
#[cfg(unix)]
use unievent_evt::{Decoder, Evt3Decoder, EvtFormat};
use unievent_evt::{AnyDecoder, TimeBase};

pub const STEP: u64 = 256 << 10;
#[cfg(unix)]
const LOOK: u64 = 4 << 10;
const MAGIC: &[u8; 8] = b"UEIDX3\0\x01";
const CUT_WORDS: usize = 3 + Evt3Seam::WORDS;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cut {
    pub offset: u64,
    pub events: u64,
    pub t_before: i64,
    pub seam: Evt3Seam,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Evt3Index {
    pub header_sha256: String,
    pub payload_bytes: u64,
    pub absolute: bool,
    pub monotone: bool,
    pub events: u64,
    pub span: Option<(i64, i64)>,
    pub redone: usize,
    pub cuts: Vec<Cut>,
}

pub fn index_path(raw: &Path) -> PathBuf {
    let mut s = raw.as_os_str().to_owned();
    s.push(".ueidx");
    s.into()
}

#[cfg(unix)]
#[derive(Clone, Copy)]
struct Tally {
    n: u64,
    lo: i64,
    hi: i64,
    first: Option<i64>,
    prev: i64,
    mono: bool,
    epochs: u32,
}

#[cfg(unix)]
impl Tally {
    fn new() -> Self {
        Self { n: 0, lo: i64::MAX, hi: i64::MIN, first: None, prev: i64::MIN, mono: true, epochs: 0 }
    }
    #[inline(always)]
    fn at(&mut self, t: i64, k: u64) {
        self.n += k;
        self.first.get_or_insert(t);
        self.mono &= t >= self.prev;
        self.prev = t;
        self.lo = self.lo.min(t);
        self.hi = self.hi.max(t);
    }
}

#[cfg(unix)]
impl Sink for Tally {
    fn cd_vector(&mut self, _x0: u16, _y: u16, _p: u8, t: i64, mask: u32) {
        if mask != 0 {
            self.at(t, mask.count_ones() as u64);
        }
    }
    fn cd(&mut self, _x: u16, _y: u16, _p: u8, t: i64) {
        self.at(t, 1);
    }
    fn cd_columns(&mut self, _xs: &[u16], _ys: &[u16], _ps: &[u8], ts: &[i64]) {
        for &t in ts {
            self.at(t, 1);
        }
    }
    fn trigger(&mut self, _t: i64, _id: u8, _value: bool) {}
    fn others(&mut self, _t: i64, _subtype: u16, _payload: u32) {}
    fn clock_epoch(&mut self, _epoch: unievent_core::ClockEpoch, _t: i64) {
        self.epochs += 1;
    }
    fn flush(&mut self) {}
}

#[cfg(unix)]
struct Part {
    guess: Option<Evt3Seam>,
    used: VectorBase,
    exit: Evt3Decoder,
    tally: Tally,
}

impl Evt3Index {
    #[cfg(unix)]
    pub fn build(path: impl AsRef<Path>, time_base: TimeBase) -> Result<Self, RawError> {
        Self::build_with(path, time_base, 0)
    }

    #[cfg(unix)]
    pub fn build_with(path: impl AsRef<Path>, time_base: TimeBase, workers: usize) -> Result<Self, RawError> {
        Self::build_with_step(path, time_base, workers, STEP)
    }

    #[cfg(unix)]
    pub fn build_with_step(path: impl AsRef<Path>, time_base: TimeBase, workers: usize, step: u64) -> Result<Self, RawError> {
        let path = path.as_ref();
        let step = step.max(2 * LOOK) & !1;
        let rd = RawReader::open_with(path, time_base)?;
        if rd.spec.format != EvtFormat::Evt3 {
            return Err(RawError::UnsupportedFormat(format!("a decoder-state index is built for EVT3 files, not {}", rd.spec.format.header_name())));
        }
        if !rd.breaks().is_empty() || rd.breaks_unread().is_some() || rd.header.get(crate::BREAKS_KEY).is_some() {
            return Err(RawError::Breaks("a decoder-state index needs a file without loss boundaries".into()));
        }
        let AnyDecoder::Evt3(template) = &rd.decoder else { unreachable!("checked above") };
        let file = File::open(path)?;
        let header = rd.header.header_bytes;
        let payload = file.metadata()?.len().saturating_sub(header);
        let mut head = vec![0u8; header as usize];
        file.read_exact_at(&mut head, 0)?;
        let ranges: Vec<(u64, u64)> = (0..).map(|k| k * step).take_while(|&a| a < payload || a == 0).map(|a| (header + a, header + (a + step).min(payload))).collect();
        let p = participants(workers);
        let mut buf = Vec::new();
        let mut d0 = template.clone();
        let mut t0 = Tally::new();
        if !read_range(&file, ranges[0], &mut buf) {
            return Err(RawError::Io(std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "file shrank while indexed")));
        }
        d0.decode(&buf, &mut t0);
        let looks: Vec<u64> = ranges.iter().map(|&(a, b)| b - (b - a).min(LOOK)).collect();
        let mut mids: Vec<Option<(u64, u64)>> = vec![None; ranges.len()];
        if let Some(mut at) = d0.high_loops() {
            let highs: Vec<Mutex<Option<(unievent_evt::evt3::Evt3Highs, unievent_evt::evt3::Evt3Highs)>>> = ranges.iter().map(|_| Mutex::new(None)).collect();
            on_blocks(p, ranges.len() - 1, |block| {
                let mut buf = Vec::new();
                for i in block.start + 1..block.end + 1 {
                    let r = ranges[i];
                    if read_range(&file, r, &mut buf) {
                        let split = (looks[i] - r.0) as usize;
                        *highs[i].lock().unwrap_or_else(|e| e.into_inner()) = Some((Evt3Decoder::highs_through_marks(&buf[..split]), Evt3Decoder::highs_through_marks(&buf[split..])));
                    }
                }
            });
            for (i, h) in highs.into_iter().enumerate().skip(1) {
                let Some((a, b)) = h.into_inner().unwrap_or_else(|e| e.into_inner()) else { break };
                let Some(mid) = Evt3Decoder::after_highs(at, &a) else { break };
                let Some(next) = Evt3Decoder::after_highs(mid, &b) else { break };
                mids[i] = Some(mid);
                at = next;
            }
        }
        let parts: Vec<Mutex<Option<Part>>> = ranges.iter().map(|_| Mutex::new(None)).collect();
        on_blocks(p, ranges.len() - 1, |block| {
            let mut buf = Vec::new();
            for i in block.start + 1..block.end + 1 {
                let (mut f, from) = match (i, mids[i - 1]) {
                    (1, _) => (d0.clone(), ranges[1].0),
                    (_, Some(mid)) => (d0.fork_at(mid), looks[i - 1]),
                    _ => continue,
                };
                if !read_range(&file, (from, ranges[i].1), &mut buf) {
                    continue;
                }
                let split = (ranges[i].0 - from) as usize;
                if split > 0 {
                    f.decode(&buf[..split], &mut Tally::new());
                }
                let guess = f.seam();
                let used = guess.vector_base_use(&buf[split..]);
                f.restart_counters();
                let mut tally = Tally::new();
                f.decode(&buf[split..], &mut tally);
                *parts[i].lock().unwrap_or_else(|e| e.into_inner()) = Some(Part { guess: Some(guess), used, exit: f, tally });
            }
        });
        let mut cuts = Vec::with_capacity(ranges.len());
        let (mut events, mut hi, mut lo) = (t0.n, t0.hi, t0.lo);
        let mut monotone = t0.mono && t0.epochs <= 1;
        let mut last_t = t0.first.map(|_| t0.prev);
        let mut d = d0;
        let mut redone = 0;
        for (i, part) in parts.into_iter().enumerate().skip(1) {
            let truth = d.seam();
            cuts.push(Cut { offset: ranges[i].0 - header, events, t_before: hi, seam: truth });
            let part = part.into_inner().unwrap_or_else(|e| e.into_inner()).filter(|p| p.guess.is_some_and(|g| g == truth || (p.used != VectorBase::Read && g.equal_but_vector_base(&truth))));
            let (exit, tally) = match part {
                Some(mut p) => {
                    if p.used == VectorBase::Untouched {
                        p.exit.keep_vector_base(&truth);
                    }
                    (p.exit, p.tally)
                }
                None => {
                    redone += 1;
                    let mut f = template.resume(&truth);
                    let mut tally = Tally::new();
                    if !read_range(&file, ranges[i], &mut buf) {
                        return Err(RawError::Io(std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "file shrank while indexed")));
                    }
                    f.decode(&buf, &mut tally);
                    (f, tally)
                }
            };
            if let (Some(first), Some(last)) = (tally.first, last_t) {
                monotone &= first >= last;
            }
            monotone &= tally.mono && tally.epochs == 0;
            if tally.first.is_some() {
                last_t = Some(tally.prev);
            }
            (events, hi, lo) = (events + tally.n, hi.max(tally.hi), lo.min(tally.lo));
            d = exit;
        }
        let mut tail = Tally::new();
        d.finish(&mut tail);
        monotone &= tail.mono && tail.epochs == 0 && tail.first.is_none_or(|f| last_t.is_none_or(|l| f >= l));
        events += tail.n;
        (hi, lo) = (hi.max(tail.hi), lo.min(tail.lo));
        let span = (events > 0).then_some((lo, hi));
        Ok(Self { header_sha256: header_sha256(&head), payload_bytes: payload, absolute: time_base == TimeBase::Absolute, monotone, events, span, redone, cuts })
    }

    pub fn find(&self, start_ts: i64) -> Option<&Cut> {
        let k = self.cuts.partition_point(|c| c.t_before < start_ts);
        k.checked_sub(1).map(|k| &self.cuts[k])
    }

    pub fn save(&self, raw: impl AsRef<Path>) -> Result<PathBuf, RawError> {
        self.save_to(index_path(raw.as_ref()))
    }

    pub fn save_to(&self, path: impl AsRef<Path>) -> Result<PathBuf, RawError> {
        let path = path.as_ref().to_path_buf();
        let mut out = Vec::with_capacity(128 + self.cuts.len() * CUT_WORDS * 8);
        out.extend_from_slice(MAGIC);
        let sha = self.header_sha256.as_bytes();
        out.extend_from_slice(&(sha.len() as u64).to_le_bytes());
        out.extend_from_slice(sha);
        let flags = self.absolute as u64 | (self.monotone as u64) << 1 | (self.span.is_some() as u64) << 2;
        let (lo, hi) = self.span.unwrap_or((0, 0));
        for v in [self.payload_bytes, flags, self.events, lo as u64, hi as u64, self.cuts.len() as u64] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for c in &self.cuts {
            for v in [c.offset, c.events, c.t_before as u64].into_iter().chain(c.seam.to_words()) {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        let parent = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
        let mut tmp = tempfile::Builder::new().prefix(".event-vision-sdk-index-").tempfile_in(parent)?;
        tmp.write_all(&out)?;
        tmp.as_file().sync_all()?;
        tmp.persist(&path).map_err(|e| RawError::Io(e.error))?;
        Ok(path)
    }

    pub fn load(raw: impl AsRef<Path>, time_base: TimeBase) -> Option<Self> {
        Self::load_from(raw.as_ref(), index_path(raw.as_ref()), time_base)
    }

    pub fn load_from(raw: impl AsRef<Path>, index: impl AsRef<Path>, time_base: TimeBase) -> Option<Self> {
        let raw = raw.as_ref();
        let bytes = std::fs::read(index.as_ref()).ok()?;
        let s = Self::parse(&bytes)?;
        let mut f = File::open(raw).ok()?;
        let len = f.metadata().ok()?.len();
        let header = crate::RawHeader::read(&mut std::io::BufReader::new(&mut f)).ok()?;
        let mut head = vec![0u8; header.header_bytes as usize];
        f.seek(SeekFrom::Start(0)).ok()?;
        f.read_exact(&mut head).ok()?;
        let fits = s.payload_bytes == len.saturating_sub(header.header_bytes) && s.header_sha256 == header_sha256(&head) && s.absolute == (time_base == TimeBase::Absolute);
        fits.then_some(s)
    }

    fn parse(b: &[u8]) -> Option<Self> {
        let mut at = 0usize;
        let mut take = |n: usize| -> Option<&[u8]> {
            let s = b.get(at..at + n)?;
            at += n;
            Some(s)
        };
        if take(8)? != MAGIC {
            return None;
        }
        let u = |s: &[u8]| u64::from_le_bytes(s.try_into().unwrap_or([0; 8]));
        let sl = u(take(8)?) as usize;
        let sha = String::from_utf8(take(sl)?.to_vec()).ok()?;
        let mut h = [0u64; 6];
        for v in &mut h {
            *v = u(take(8)?);
        }
        let n = h[5] as usize;
        let body = take(n.checked_mul(CUT_WORDS * 8)?)?;
        let mut cuts = Vec::with_capacity(n);
        for c in body.chunks_exact(CUT_WORDS * 8) {
            let mut w = [0u64; CUT_WORDS];
            for (v, b) in w.iter_mut().zip(c.chunks_exact(8)) {
                *v = u(b);
            }
            let seam = Evt3Seam::from_words(w[3..].try_into().ok()?)?;
            cuts.push(Cut { offset: w[0], events: w[1], t_before: w[2] as i64, seam });
        }
        let span = (h[1] & 4 != 0).then_some((h[3] as i64, h[4] as i64));
        Some(Self { header_sha256: sha, payload_bytes: h[0], absolute: h[1] & 1 != 0, monotone: h[1] & 2 != 0, events: h[2], span, redone: 0, cuts })
    }
}

impl RawReader<File> {
    pub fn seek_to(mut self, cut: &Cut) -> Result<Self, RawError> {
        let AnyDecoder::Evt3(d) = &self.decoder else { return Err(RawError::UnsupportedFormat("seek_to takes an EVT3 file".into())) };
        if self.payload_read != 0 || !self.breaks.is_empty() {
            return Err(RawError::Breaks("seek_to needs a fresh reader of a file without loss boundaries".into()));
        }
        self.decoder = AnyDecoder::Evt3(d.resume(&cut.seam));
        self.reader.seek(SeekFrom::Start(self.header.header_bytes + cut.offset))?;
        self.payload_read = cut.offset;
        self.payload_len = None;
        self.file = None;
        self.grid.off();
        Ok(self)
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use unievent_core::Geometry;

    fn words() -> Vec<u8> {
        let mut w = vec![0x8001u16];
        let mut high = 1u16;
        for i in 0..400_000u32 {
            if i % 97 == 0 {
                high = (high + 1) & 0xFFF;
                w.push(0x8000 | high);
            }
            w.extend([(i % 480) as u16, 0x6000 | ((i % 97) * 40) as u16, 0x2000 | (i * 7 % 640) as u16]);
            if i % 31 == 0 {
                w.extend([0x3000 | 64, 0x40F0, 0x400F, 0x5003]);
            }
        }
        w.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    fn collect(rd: &mut RawReader<File>) -> Vec<(u16, u16, u8, i64)> {
        let mut v = Vec::new();
        let mut sink = unievent_core::Each(|x: u16, y: u16, p: u8, t: i64| v.push((x, y, p, t)));
        while rd.next_chunk(&mut sink).unwrap() {}
        drop(sink);
        v
    }

    #[test]
    fn every_cut_resumes_to_the_sequential_events() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("a.raw");
        let mut f = File::create(&path).unwrap();
        f.write_all(b"% format EVT3;height=480;width=640\n% end\n").unwrap();
        f.write_all(&words()).unwrap();
        drop(f);
        let all = collect(&mut RawReader::open(&path).unwrap());
        let idx = Evt3Index::build_with(&path, TimeBase::FirstTimeHigh, 4).unwrap();
        assert!(idx.cuts.len() > 3);
        assert!(idx.monotone);
        assert_eq!(idx.events, all.len() as u64);
        idx.save(&path).unwrap();
        let back = Evt3Index::load(&path, TimeBase::FirstTimeHigh).unwrap();
        assert_eq!(back.cuts, idx.cuts);
        for c in &idx.cuts {
            let got = collect(&mut RawReader::open(&path).unwrap().seek_to(c).unwrap());
            assert_eq!(&got[..], &all[c.events as usize..]);
        }
        let _ = Geometry::new(1, 1);
    }

    #[test]
    fn a_finer_step_resumes_every_cut_to_the_sequential_events() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("b.raw");
        let mut f = File::create(&path).unwrap();
        f.write_all(b"% format EVT3;height=480;width=640\n% end\n").unwrap();
        f.write_all(&words()).unwrap();
        drop(f);
        let all = collect(&mut RawReader::open(&path).unwrap());
        let coarse = Evt3Index::build_with(&path, TimeBase::FirstTimeHigh, 3).unwrap();
        let idx = Evt3Index::build_with_step(&path, TimeBase::FirstTimeHigh, 3, 16 << 10).unwrap();
        assert!(idx.cuts.len() > 3 * coarse.cuts.len());
        assert_eq!(idx.events, all.len() as u64);
        for c in &idx.cuts {
            let got = collect(&mut RawReader::open(&path).unwrap().seek_to(c).unwrap());
            assert_eq!(&got[..], &all[c.events as usize..]);
        }
    }

    #[test]
    fn save_to_and_load_from_round_trip_and_refuse_another_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("a.raw");
        let mut f = File::create(&path).unwrap();
        f.write_all(b"% format EVT3;height=480;width=640
% end
").unwrap();
        f.write_all(&words()).unwrap();
        drop(f);
        let idx = Evt3Index::build_with(&path, TimeBase::FirstTimeHigh, 2).unwrap();
        let at = dir.path().join("cache").join("x.ueidx");
        std::fs::create_dir_all(at.parent().unwrap()).unwrap();
        idx.save_to(&at).unwrap();
        assert_eq!(Evt3Index::load_from(&path, &at, TimeBase::FirstTimeHigh).unwrap().cuts, idx.cuts);
        assert!(Evt3Index::load_from(&path, &at, TimeBase::Absolute).is_none());
        assert!(Evt3Index::load(&path, TimeBase::FirstTimeHigh).is_none());
    }
}
