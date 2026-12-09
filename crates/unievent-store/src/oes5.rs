use crate::{Error, Event};
use rayon::prelude::*;
use std::fs::File;
use std::os::unix::fs::FileExt;

pub const MAGIC5: [u8; 8] = *b"OESTORE5";
pub const BLOCK5: usize = 65536;
const MAX_PACKET5: usize = 20 * BLOCK5 + 65536;
const HEAD5: usize = 40;
const DIRE5: usize = 16;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats5 {
    pub blocks: u64,
    pub tok_mode: [u64; 3],
    pub dt_mode: [u64; 4],
    pub sp_mode: [u64; 12],
    pub pol_mode: [u64; 6],
    pub dt_bytes: u64,
    pub sp_bytes: u64,
    pub pol_bytes: u64,
    pub tok_bytes: u64,
    pub hdr_bytes: u64,
}

extern "C" {
    fn oes5_encode_block(
        inp: *const Event,
        n: u32,
        width: u32,
        height: u32,
        out: *mut u8,
        st: *mut Stats5,
        level: i32,
    ) -> usize;
    fn oes5_decode_block(
        packet: *const u8,
        length: usize,
        width: u32,
        height: u32,
        out: *mut Event,
        n: u32,
    ) -> i32;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Level5 {
    Fast,
    Max,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Header5 {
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

pub fn encode5_stats(ev: &[Event], width: u32, height: u32, level: Level5) -> (Vec<u8>, Stats5) {
    let lv = match level {
        Level5::Fast => 0,
        Level5::Max => 1,
    };
    let packets: Vec<(Vec<u8>, Stats5)> = ev
        .par_chunks(BLOCK5)
        .map(|c| {
            let mut buf = vec![0u8; MAX_PACKET5];
            let mut st = Stats5::default();
            let len = unsafe {
                oes5_encode_block(c.as_ptr(), c.len() as u32, width, height, buf.as_mut_ptr(), &mut st, lv)
            };
            buf.truncate(len);
            (buf, st)
        })
        .collect();
    let blocks = packets.len();
    let total = HEAD5 + DIRE5 * blocks + packets.iter().map(|p| p.0.len()).sum::<usize>();
    let mut w = Vec::with_capacity(total);
    w.extend_from_slice(&MAGIC5);
    w.extend_from_slice(&(ev.len() as u64).to_le_bytes());
    w.extend_from_slice(&width.to_le_bytes());
    w.extend_from_slice(&height.to_le_bytes());
    w.extend_from_slice(&(total as u64).to_le_bytes());
    let mono = ev.windows(2).all(|p| p[1].t >= p[0].t) as u32;
    w.extend_from_slice(&mono.to_le_bytes());
    w.extend_from_slice(&0u32.to_le_bytes());
    let mut at = (HEAD5 + DIRE5 * blocks) as u64;
    let mut tot = Stats5::default();
    for (b, (p, s)) in packets.iter().enumerate() {
        w.extend_from_slice(&at.to_le_bytes());
        w.extend_from_slice(&ev[b * BLOCK5].t.to_le_bytes());
        at += p.len() as u64;
        tot.blocks += s.blocks;
        for k in 0..3 {
            tot.tok_mode[k] += s.tok_mode[k];
        }
        for k in 0..4 {
            tot.dt_mode[k] += s.dt_mode[k];
        }
        for k in 0..12 {
            tot.sp_mode[k] += s.sp_mode[k];
        }
        for k in 0..6 {
            tot.pol_mode[k] += s.pol_mode[k];
        }
        tot.dt_bytes += s.dt_bytes;
        tot.sp_bytes += s.sp_bytes;
        tot.pol_bytes += s.pol_bytes;
        tot.tok_bytes += s.tok_bytes;
        tot.hdr_bytes += s.hdr_bytes + DIRE5 as u64;
    }
    tot.hdr_bytes += HEAD5 as u64;
    for (p, _) in &packets {
        w.extend_from_slice(p);
    }
    (w, tot)
}

pub fn encode5(ev: &[Event], width: u32, height: u32, level: Level5) -> Vec<u8> {
    encode5_stats(ev, width, height, level).0
}

pub fn header5(b: &[u8]) -> Result<Header5, Error> {
    if b.len() < HEAD5 || b[..8] != MAGIC5 {
        return Err(Error::Format("not an OESTORE5 file"));
    }
    let events = rd64(b, 8);
    Ok(Header5 {
        events,
        width: rd32(b, 16),
        height: rd32(b, 20),
        size: rd64(b, 24),
        blocks: events.div_ceil(BLOCK5 as u64),
        monotonic: rd32(b, 32) & 1 != 0,
    })
}

fn check_dir5(h: &Header5, dir: &[u8]) -> Result<(), Error> {
    let mut prev = (HEAD5 + DIRE5 * h.blocks as usize) as u64;
    for b in 0..h.blocks as usize {
        let off = rd64(dir, DIRE5 * b);
        if off >= h.size || (b > 0 && off <= prev) || (b == 0 && off != prev) {
            return Err(Error::Format("OESTORE5 block directory"));
        }
        prev = off;
    }
    Ok(())
}

fn decode_blocks5(
    bytes: &[u8],
    base: u64,
    offsets: &[u64],
    end: u64,
    first_block: u64,
    h: &Header5,
    parallel: bool,
    out: &mut Vec<Event>,
) -> Result<(), Error> {
    let nb = offsets.len();
    let first = first_block as usize * BLOCK5;
    let n = ((first_block as usize + nb) * BLOCK5).min(h.events as usize) - first;
    out.clear();
    out.reserve(n);
    let ptr = SendPtr(out.as_mut_ptr());
    let w = h.width;
    let ht = h.height;
    let job = |i: usize| -> bool {
        let p = &ptr;
        let lo = (offsets[i] - base) as usize;
        let hi = (if i + 1 < nb { offsets[i + 1] } else { end } - base) as usize;
        let m = (n - i * BLOCK5).min(BLOCK5);
        unsafe { oes5_decode_block(bytes[lo..hi].as_ptr(), hi - lo, w, ht, p.0.add(i * BLOCK5), m as u32) != 0 }
    };
    let ok = if parallel && nb > 2 {
        (0..nb).into_par_iter().all(job)
    } else {
        (0..nb).all(job)
    };
    if !ok {
        return Err(Error::Format("corrupt OESTORE5 block"));
    }
    unsafe { out.set_len(n) };
    Ok(())
}

pub fn decode5(b: &[u8]) -> Result<Vec<Event>, Error> {
    decode5_impl(b, true)
}

pub fn decode5_serial(b: &[u8]) -> Result<Vec<Event>, Error> {
    decode5_impl(b, false)
}

fn decode5_impl(b: &[u8], parallel: bool) -> Result<Vec<Event>, Error> {
    let h = header5(b)?;
    if h.size != b.len() as u64 || b.len() < HEAD5 + DIRE5 * h.blocks as usize {
        return Err(Error::Format("OESTORE5 size"));
    }
    if h.blocks == 0 {
        if b.len() != HEAD5 {
            return Err(Error::Format("OESTORE5 size"));
        }
        return Ok(Vec::new());
    }
    let dir = &b[HEAD5..HEAD5 + DIRE5 * h.blocks as usize];
    check_dir5(&h, dir)?;
    let offsets: Vec<u64> = (0..h.blocks as usize).map(|i| rd64(dir, DIRE5 * i)).collect();
    let mut out = Vec::new();
    decode_blocks5(b, 0, &offsets, h.size, 0, &h, parallel, &mut out)?;
    Ok(out)
}

pub struct Store5 {
    file: File,
    pub header: Header5,
    pub offsets: Vec<u64>,
    pub t0: Vec<i64>,
    buf: Vec<u8>,
}

impl Store5 {
    pub fn open(path: &str) -> Result<Store5, Error> {
        let file = File::open(path)?;
        let mut hb = [0u8; HEAD5];
        file.read_exact_at(&mut hb, 0)?;
        let header = header5(&hb)?;
        if header.size != file.metadata()?.len() {
            return Err(Error::Format("OESTORE5 size"));
        }
        let mut db = vec![0u8; DIRE5 * header.blocks as usize];
        file.read_exact_at(&mut db, HEAD5 as u64)?;
        check_dir5(&header, &db)?;
        let offsets = (0..header.blocks as usize).map(|i| rd64(&db, DIRE5 * i)).collect();
        let t0 = (0..header.blocks as usize).map(|i| rd64(&db, DIRE5 * i + 8) as i64).collect();
        Ok(Store5 { file, header, offsets, t0, buf: Vec::new() })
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
        decode_blocks5(&self.buf, lo, &self.offsets[a..b], hi, a as u64, &self.header, true, &mut out)?;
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

    fn dups_and_vecs(n: usize, seed: u64) -> Vec<Event> {
        let mut s = seed;
        let mut t = 100i64;
        let mut v = Vec::with_capacity(n);
        while v.len() < n {
            if lcg(&mut s) % 5 == 0 {
                t += (lcg(&mut s) % 200) as i64;
            }
            let y = (lcg(&mut s) % 240) as u16;
            let x = (lcg(&mut s) % 280) as u16;
            let p = (lcg(&mut s) & 1) as i16;
            let dup = 1 + (lcg(&mut s) % 4) as usize;
            for _ in 0..dup {
                if v.len() < n {
                    v.push(Event { x, y, p, pad: 0, t });
                }
            }
            for k in 1..=5u16 {
                if v.len() < n && lcg(&mut s) % 2 == 0 {
                    v.push(Event { x: x + k, y, p, pad: 0, t });
                }
            }
        }
        v.truncate(n);
        v
    }

    #[test]
    fn round_trip_both_levels() {
        for (n, seed) in [(0usize, 1u64), (1, 2), (31, 3), (BLOCK5 - 1, 4), (BLOCK5, 5), (2 * BLOCK5 + 17, 6)] {
            let ev = scan(n, seed);
            for level in [Level5::Fast, Level5::Max] {
                let b = encode5(&ev, 1280, 720, level);
                assert_eq!(header5(&b).unwrap().events, n as u64);
                assert_eq!(decode5(&b).unwrap(), ev);
                assert_eq!(decode5_serial(&b).unwrap(), ev);
            }
        }
    }

    #[test]
    fn round_trip_duplicates_and_vectors() {
        let ev = dups_and_vecs(2 * BLOCK5 + 333, 42);
        for level in [Level5::Fast, Level5::Max] {
            let b = encode5(&ev, 304, 240, level);
            assert_eq!(decode5(&b).unwrap(), ev);
            assert_eq!(decode5_serial(&b).unwrap(), ev);
        }
    }

    #[test]
    fn literal_blocks_keep_nonmonotonic_and_signed() {
        let mut ev = scan(2 * BLOCK5 + 5, 9);
        ev[10].p = -1;
        ev[BLOCK5 + 3].t = 2;
        let b = encode5(&ev, 1280, 720, Level5::Fast);
        assert!(!header5(&b).unwrap().monotonic);
        assert_eq!(decode5(&b).unwrap(), ev);
    }

    #[test]
    fn rejects_truncated_and_corrupt() {
        let ev = scan(BLOCK5 + 9, 13);
        let b = encode5(&ev, 1280, 720, Level5::Fast);
        assert!(decode5(&b[..b.len() - 1]).is_err());
        assert!(decode5(&b[..20]).is_err());
        let mut bad = b.clone();
        bad[0] = b'X';
        assert!(decode5(&bad).is_err());
    }

    #[test]
    fn store5_window_matches_filter() {
        let ev = scan(4 * BLOCK5 + 100, 17);
        let b = encode5(&ev, 1280, 720, Level5::Fast);
        let d = std::env::temp_dir().join(format!("oes5_test_{}.oes5", std::process::id()));
        std::fs::write(&d, &b).unwrap();
        let mut st = Store5::open(d.to_str().unwrap()).unwrap();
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
