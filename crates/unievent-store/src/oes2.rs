use crate::{Error, Event};
use rayon::prelude::*;
use std::fs::File;
use std::os::unix::fs::FileExt;

pub const MAGIC2: [u8; 8] = *b"OESTORE3";
pub const BLOCK2: usize = 65536;
const MAX_PACKET: usize = 16 * BLOCK2 + 64;
const HEAD: usize = 40;
const DIRE: usize = 16;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Ledger {
    pub field: [u64; 4],
    pub book: u64,
    pub overhead: u64,
    pub literals: u64,
    pub context_events: u64,
}

extern "C" {
    fn oes2_encode_block(inp: *const Event, n: u32, out: *mut u8, ledger: *mut Ledger, level: i32) -> usize;
    fn oes2_decode_block(packet: *const u8, len: usize, out: *mut Event, n: u32) -> i32;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Level {
    Fast,
    Max,
    Ctx,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Header2 {
    pub events: u64,
    pub width: u32,
    pub height: u32,
    pub size: u64,
    pub blocks: u64,
    pub monotonic: bool,
}

fn rd32(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}

fn rd64(b: &[u8], o: usize) -> u64 {
    u64::from_le_bytes(b[o..o + 8].try_into().unwrap())
}

struct SendPtr(*mut Event);
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}

pub fn encode2_ledger(ev: &[Event], width: u32, height: u32, level: Level) -> (Vec<u8>, Ledger) {
    let lv = match level { Level::Fast => 0, Level::Max => 1, Level::Ctx => 2 };
    let packets: Vec<(Vec<u8>, Ledger)> = ev
        .par_chunks(BLOCK2)
        .map(|c| {
            let mut buf = vec![0u8; MAX_PACKET];
            let mut l = Ledger::default();
            let len = unsafe { oes2_encode_block(c.as_ptr(), c.len() as u32, buf.as_mut_ptr(), &mut l, lv) };
            buf.truncate(len);
            (buf, l)
        })
        .collect();
    let blocks = packets.len();
    let total = HEAD + DIRE * blocks + packets.iter().map(|p| p.0.len()).sum::<usize>();
    let mut w = Vec::with_capacity(total);
    w.extend_from_slice(&MAGIC2);
    w.extend_from_slice(&(ev.len() as u64).to_le_bytes());
    w.extend_from_slice(&width.to_le_bytes());
    w.extend_from_slice(&height.to_le_bytes());
    w.extend_from_slice(&(total as u64).to_le_bytes());
    let mono = ev.windows(2).all(|p| p[1].t >= p[0].t) as u32;
    w.extend_from_slice(&mono.to_le_bytes());
    w.extend_from_slice(&0u32.to_le_bytes());
    let mut at = (HEAD + DIRE * blocks) as u64;
    let mut ledger = Ledger::default();
    for (b, (p, l)) in packets.iter().enumerate() {
        w.extend_from_slice(&at.to_le_bytes());
        w.extend_from_slice(&ev[b * BLOCK2].t.to_le_bytes());
        at += p.len() as u64;
        for j in 0..4 {
            ledger.field[j] += l.field[j];
        }
        ledger.book += l.book;
        ledger.overhead += l.overhead + DIRE as u64;
        ledger.literals += l.literals;
        ledger.context_events += l.context_events;
    }
    ledger.overhead += HEAD as u64;
    for (p, _) in &packets {
        w.extend_from_slice(p);
    }
    (w, ledger)
}

pub fn encode2(ev: &[Event], width: u32, height: u32, level: Level) -> Vec<u8> {
    encode2_ledger(ev, width, height, level).0
}

pub fn header2(b: &[u8]) -> Result<Header2, Error> {
    if b.len() < HEAD || b[..8] != MAGIC2 {
        return Err(Error::Format("not an OESTORE3 file"));
    }
    let events = rd64(b, 8);
    Ok(Header2 {
        events,
        width: rd32(b, 16),
        height: rd32(b, 20),
        size: rd64(b, 24),
        blocks: events.div_ceil(BLOCK2 as u64),
        monotonic: rd32(b, 32) & 1 != 0,
    })
}

fn check_dir(h: &Header2, dir: &[u8]) -> Result<(), Error> {
    let mut prev = (HEAD + DIRE * h.blocks as usize) as u64;
    for b in 0..h.blocks as usize {
        let off = rd64(dir, DIRE * b);
        if off >= h.size || (b > 0 && off <= prev) || (b == 0 && off != prev) {
            return Err(Error::Format("block directory"));
        }
        prev = off;
    }
    Ok(())
}

fn decode_blocks(bytes: &[u8], base: u64, offsets: &[u64], end: u64, first_block: u64, events: u64, out: &mut Vec<Event>) -> Result<(), Error> {
    let nb = offsets.len();
    let first = first_block as usize * BLOCK2;
    let n = ((first_block as usize + nb) * BLOCK2).min(events as usize) - first;
    out.clear();
    out.reserve(n);
    let ptr = SendPtr(out.as_mut_ptr());
    let job = |i: usize| -> bool {
        let p = &ptr;
        let lo = (offsets[i] - base) as usize;
        let hi = (if i + 1 < nb { offsets[i + 1] } else { end } - base) as usize;
        let m = (n - i * BLOCK2).min(BLOCK2);
        unsafe { oes2_decode_block(bytes[lo..hi].as_ptr(), hi - lo, p.0.add(i * BLOCK2), m as u32) != 0 }
    };
    let ok = if nb > 2 { (0..nb).into_par_iter().all(job) } else { (0..nb).all(job) };
    if !ok {
        return Err(Error::Format("corrupt OESTORE3 block"));
    }
    unsafe { out.set_len(n) };
    Ok(())
}

pub fn decode2(b: &[u8]) -> Result<Vec<Event>, Error> {
    let h = header2(b)?;
    if h.size != b.len() as u64 || b.len() < HEAD + DIRE * h.blocks as usize {
        return Err(Error::Format("OESTORE3 size"));
    }
    let dir = &b[HEAD..HEAD + DIRE * h.blocks as usize];
    check_dir(&h, dir)?;
    let offsets: Vec<u64> = (0..h.blocks as usize).map(|i| rd64(dir, DIRE * i)).collect();
    let mut out = Vec::new();
    decode_blocks(b, 0, &offsets, h.size, 0, h.events, &mut out)?;
    Ok(out)
}

pub struct Store2 {
    file: File,
    pub header: Header2,
    pub offsets: Vec<u64>,
    pub t0: Vec<i64>,
    buf: Vec<u8>,
}

impl Store2 {
    pub fn open(path: &str) -> Result<Store2, Error> {
        let file = File::open(path)?;
        let mut hb = [0u8; HEAD];
        file.read_exact_at(&mut hb, 0)?;
        let header = header2(&hb)?;
        if header.size != file.metadata()?.len() {
            return Err(Error::Format("OESTORE3 size"));
        }
        let mut db = vec![0u8; DIRE * header.blocks as usize];
        file.read_exact_at(&mut db, HEAD as u64)?;
        check_dir(&header, &db)?;
        let offsets = (0..header.blocks as usize).map(|i| rd64(&db, DIRE * i)).collect();
        let t0 = (0..header.blocks as usize).map(|i| rd64(&db, DIRE * i + 8) as i64).collect();
        Ok(Store2 { file, header, offsets, t0, buf: Vec::new() })
    }

    pub fn blocks_for(&self, t0: i64, t1: i64) -> (usize, usize) {
        let a = self.t0.partition_point(|&s| s <= t0).saturating_sub(1);
        let b = self.t0.partition_point(|&s| s < t1);
        (a, b.max(a))
    }

    fn read_blocks(&mut self, a: usize, b: usize) -> Result<Vec<Event>, Error> {
        let lo = self.offsets[a];
        let hi = if b < self.offsets.len() { self.offsets[b] } else { self.header.size };
        self.buf.resize((hi - lo) as usize, 0);
        self.file.read_exact_at(&mut self.buf, lo)?;
        let mut out = Vec::new();
        decode_blocks(&self.buf, lo, &self.offsets[a..b], hi, a as u64, self.header.events, &mut out)?;
        Ok(out)
    }

    pub fn window(&mut self, t0: i64, t1: i64) -> Result<Vec<Event>, Error> {
        if !self.header.monotonic {
            return Err(Error::Format("window needs nondecreasing timestamps"));
        }
        let (a, b) = self.blocks_for(t0, t1);
        if a >= b {
            return Ok(Vec::new());
        }
        let mut out = self.read_blocks(a, b)?;
        let s = out.partition_point(|e| e.t < t0);
        let f = out.partition_point(|e| e.t < t1);
        out.truncate(f);
        out.drain(..s);
        Ok(out)
    }

    pub fn read_all(&mut self) -> Result<Vec<Event>, Error> {
        let b = self.offsets.len();
        if b == 0 {
            return Ok(Vec::new());
        }
        self.read_blocks(0, b)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(s: &mut u64) -> u64 {
        *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *s >> 33
    }

    fn scan(n: usize, seed: u64) -> Vec<Event> {
        let mut s = seed;
        let mut t = 5i64;
        let mut v = Vec::with_capacity(n);
        while v.len() < n {
            t += [0, 0, 1, 3, 70_000][(lcg(&mut s) % 5) as usize] * (lcg(&mut s) % 3 == 0) as i64;
            let y = (lcg(&mut s) % 720) as u16;
            for p in 0..2 {
                let mut x = (lcg(&mut s) % 600) as u16;
                for _ in 0..(lcg(&mut s) % 6) {
                    x += 1 + (lcg(&mut s) % 4) as u16;
                    v.push(Event { x, y, p, pad: 0, t });
                }
            }
        }
        v.truncate(n);
        v
    }

    #[test]
    fn round_trip_both_levels() {
        for (n, seed) in [(0usize, 1u64), (1, 2), (BLOCK2 - 1, 3), (BLOCK2, 4), (3 * BLOCK2 + 17, 5)] {
            let ev = scan(n, seed);
            for level in [Level::Fast, Level::Max, Level::Ctx] {
                let b = encode2(&ev, 1280, 720, level);
                assert_eq!(header2(&b).unwrap().events, n as u64);
                assert_eq!(decode2(&b).unwrap(), ev);
            }
        }
    }

    #[test]
    fn literal_blocks_keep_other_events() {
        let mut ev = scan(2 * BLOCK2 + 5, 9);
        ev[10].p = -1;
        ev[BLOCK2 + 3].t = 2;
        let b = encode2(&ev, 1280, 720, Level::Max);
        assert!(!header2(&b).unwrap().monotonic);
        assert_eq!(decode2(&b).unwrap(), ev);
    }

    #[test]
    fn smaller_than_sixteen_bytes() {
        let ev = scan(4 * BLOCK2, 11);
        let (b, l) = encode2_ledger(&ev, 1280, 720, Level::Max);
        assert!(b.len() * 2 < ev.len() * 16);
        assert_eq!(l.literals, 0);
        let sum: u64 = l.field.iter().sum::<u64>() + l.overhead;
        assert_eq!(sum, b.len() as u64);
    }

    #[test]
    fn truncated_file_is_an_error() {
        let ev = scan(BLOCK2 + 9, 13);
        let b = encode2(&ev, 1280, 720, Level::Fast);
        assert!(decode2(&b[..b.len() - 1]).is_err());
        assert!(decode2(&b[..20]).is_err());
    }

    #[test]
    fn store_window_matches_filter() {
        let ev = scan(5 * BLOCK2 + 100, 17);
        let b = encode2(&ev, 1280, 720, Level::Max);
        let d = std::env::temp_dir().join(format!("oes2_test_{}.oes2", std::process::id()));
        std::fs::write(&d, &b).unwrap();
        let mut st = Store2::open(d.to_str().unwrap()).unwrap();
        assert_eq!(st.read_all().unwrap(), ev);
        let span = ev.last().unwrap().t - ev[0].t;
        for k in 0..20 {
            let t0 = ev[0].t + span * k / 20;
            let t1 = t0 + span / 37 + 1;
            let want: Vec<Event> = ev.iter().copied().filter(|e| e.t >= t0 && e.t < t1).collect();
            assert_eq!(st.window(t0, t1).unwrap(), want);
        }
        std::fs::remove_file(&d).unwrap();
    }
}
