use crate::{Error, Event};
use rayon::prelude::*;
use std::fs::File;
use std::os::unix::fs::FileExt;

pub const MAGIC6: [u8; 8] = *b"OESTORE6";
pub const BLOCK6_MAX: usize = 262144;
const MAX_PACKET6: usize = 20 * BLOCK6_MAX + 65536;
const HEAD6: usize = 40;
const DIRE6: usize = 16;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats6 {
    pub blocks: u64,
    pub tok_mode: [u64; 3],
    pub dt_mode: [u64; 6],
    pub sp_mode: [u64; 14],
    pub pol_mode: [u64; 8],
    pub dt_bytes: u64,
    pub sp_bytes: u64,
    pub pol_bytes: u64,
    pub tok_bytes: u64,
    pub hdr_bytes: u64,
}

extern "C" {
    fn oes6_encode_block(
        inp: *const Event,
        n: u32,
        width: u32,
        height: u32,
        out: *mut u8,
        st: *mut Stats6,
        level: i32,
    ) -> usize;
    fn oes6_decode_block(
        packet: *const u8,
        length: usize,
        width: u32,
        height: u32,
        out: *mut Event,
        n: u32,
    ) -> i32;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Level6 {
    Fast,
    Max,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Header6 {
    pub events: u64,
    pub width: u32,
    pub height: u32,
    pub size: u64,
    pub blocks: u64,
    pub block_size: u32,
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

fn block_size_for(n: usize, level: Level6) -> usize {
    match level {
        Level6::Fast => 65536,
        Level6::Max => {
            if n > 16_000_000 {
                262144
            } else if n > 2_000_000 {
                131072
            } else {
                65536
            }
        }
    }
}

pub fn encode6_stats(ev: &[Event], width: u32, height: u32, level: Level6) -> (Vec<u8>, Stats6) {
    let lv = match level {
        Level6::Fast => 0,
        Level6::Max => 1,
    };
    let bs = block_size_for(ev.len(), level);
    let packets: Vec<(Vec<u8>, Stats6)> = ev
        .par_chunks(bs)
        .map(|c| {
            let mut buf = vec![0u8; MAX_PACKET6];
            let mut st = Stats6::default();
            let len = unsafe {
                oes6_encode_block(c.as_ptr(), c.len() as u32, width, height, buf.as_mut_ptr(), &mut st, lv)
            };
            buf.truncate(len);
            (buf, st)
        })
        .collect();
    let blocks = packets.len();
    let total = HEAD6 + DIRE6 * blocks + packets.iter().map(|p| p.0.len()).sum::<usize>();
    let mut w = Vec::with_capacity(total);
    w.extend_from_slice(&MAGIC6);
    w.extend_from_slice(&(ev.len() as u64).to_le_bytes());
    w.extend_from_slice(&width.to_le_bytes());
    w.extend_from_slice(&height.to_le_bytes());
    w.extend_from_slice(&(total as u64).to_le_bytes());
    let mono = ev.windows(2).all(|p| p[1].t >= p[0].t) as u32;
    w.extend_from_slice(&mono.to_le_bytes());
    w.extend_from_slice(&(bs as u32).to_le_bytes());
    let mut at = (HEAD6 + DIRE6 * blocks) as u64;
    let mut tot = Stats6::default();
    for (b, (p, s)) in packets.iter().enumerate() {
        w.extend_from_slice(&at.to_le_bytes());
        w.extend_from_slice(&ev[b * bs].t.to_le_bytes());
        at += p.len() as u64;
        tot.blocks += s.blocks;
        for k in 0..3 {
            tot.tok_mode[k] += s.tok_mode[k];
        }
        for k in 0..6 {
            tot.dt_mode[k] += s.dt_mode[k];
        }
        for k in 0..14 {
            tot.sp_mode[k] += s.sp_mode[k];
        }
        for k in 0..8 {
            tot.pol_mode[k] += s.pol_mode[k];
        }
        tot.dt_bytes += s.dt_bytes;
        tot.sp_bytes += s.sp_bytes;
        tot.pol_bytes += s.pol_bytes;
        tot.tok_bytes += s.tok_bytes;
        tot.hdr_bytes += s.hdr_bytes + DIRE6 as u64;
    }
    tot.hdr_bytes += HEAD6 as u64;
    for (p, _) in &packets {
        w.extend_from_slice(p);
    }
    (w, tot)
}

pub fn encode6(ev: &[Event], width: u32, height: u32, level: Level6) -> Vec<u8> {
    encode6_stats(ev, width, height, level).0
}

pub fn header6(b: &[u8]) -> Result<Header6, Error> {
    if b.len() < HEAD6 || b[..8] != MAGIC6 {
        return Err(Error::Format("not an OESTORE6 file"));
    }
    let events = rd64(b, 8);
    let raw_bs = rd32(b, 36);
    let block_size = if raw_bs == 0 { 65536 } else { raw_bs };
    if block_size < 1024 || block_size as usize > BLOCK6_MAX || (block_size & (block_size - 1)) != 0 {
        return Err(Error::Format("OESTORE6 block size"));
    }
    Ok(Header6 {
        events,
        width: rd32(b, 16),
        height: rd32(b, 20),
        size: rd64(b, 24),
        blocks: events.div_ceil(block_size as u64),
        block_size,
        monotonic: rd32(b, 32) & 1 != 0,
    })
}

fn check_dir6(h: &Header6, dir: &[u8]) -> Result<(), Error> {
    let mut prev = (HEAD6 + DIRE6 * h.blocks as usize) as u64;
    for b in 0..h.blocks as usize {
        let off = rd64(dir, DIRE6 * b);
        if off >= h.size || (b > 0 && off <= prev) || (b == 0 && off != prev) {
            return Err(Error::Format("OESTORE6 block directory"));
        }
        prev = off;
    }
    Ok(())
}

fn decode_blocks6(
    bytes: &[u8],
    base: u64,
    offsets: &[u64],
    end: u64,
    first_block: u64,
    h: &Header6,
    parallel: bool,
    out: &mut Vec<Event>,
) -> Result<(), Error> {
    let nb = offsets.len();
    let bs = h.block_size as usize;
    let first = first_block as usize * bs;
    let n = ((first_block as usize + nb) * bs).min(h.events as usize) - first;
    out.clear();
    out.reserve(n);
    let ptr = SendPtr(out.as_mut_ptr());
    let w = h.width;
    let ht = h.height;
    let job = |i: usize| -> bool {
        let p = &ptr;
        let lo = (offsets[i] - base) as usize;
        let hi = (if i + 1 < nb { offsets[i + 1] } else { end } - base) as usize;
        let m = (n - i * bs).min(bs);
        unsafe { oes6_decode_block(bytes[lo..hi].as_ptr(), hi - lo, w, ht, p.0.add(i * bs), m as u32) != 0 }
    };
    let ok = if parallel && nb > 2 {
        (0..nb).into_par_iter().all(job)
    } else {
        (0..nb).all(job)
    };
    if !ok {
        return Err(Error::Format("corrupt OESTORE6 block"));
    }
    unsafe { out.set_len(n) };
    Ok(())
}

pub fn decode6(b: &[u8]) -> Result<Vec<Event>, Error> {
    decode6_impl(b, true)
}

pub fn decode6_serial(b: &[u8]) -> Result<Vec<Event>, Error> {
    decode6_impl(b, false)
}

fn decode6_impl(b: &[u8], parallel: bool) -> Result<Vec<Event>, Error> {
    let h = header6(b)?;
    if h.size != b.len() as u64 || b.len() < HEAD6 + DIRE6 * h.blocks as usize {
        return Err(Error::Format("OESTORE6 size"));
    }
    if h.blocks == 0 {
        if b.len() != HEAD6 {
            return Err(Error::Format("OESTORE6 size"));
        }
        return Ok(Vec::new());
    }
    let dir = &b[HEAD6..HEAD6 + DIRE6 * h.blocks as usize];
    check_dir6(&h, dir)?;
    let offsets: Vec<u64> = (0..h.blocks as usize).map(|i| rd64(dir, DIRE6 * i)).collect();
    let mut out = Vec::new();
    decode_blocks6(b, 0, &offsets, h.size, 0, &h, parallel, &mut out)?;
    Ok(out)
}

pub struct Store6 {
    file: File,
    pub header: Header6,
    pub offsets: Vec<u64>,
    pub t0: Vec<i64>,
    buf: Vec<u8>,
}

impl Store6 {
    pub fn open(path: &str) -> Result<Store6, Error> {
        let file = File::open(path)?;
        let mut hb = [0u8; HEAD6];
        file.read_exact_at(&mut hb, 0)?;
        let header = header6(&hb)?;
        if header.size != file.metadata()?.len() {
            return Err(Error::Format("OESTORE6 size"));
        }
        let mut db = vec![0u8; DIRE6 * header.blocks as usize];
        file.read_exact_at(&mut db, HEAD6 as u64)?;
        check_dir6(&header, &db)?;
        let offsets = (0..header.blocks as usize).map(|i| rd64(&db, DIRE6 * i)).collect();
        let t0 = (0..header.blocks as usize).map(|i| rd64(&db, DIRE6 * i + 8) as i64).collect();
        Ok(Store6 { file, header, offsets, t0, buf: Vec::new() })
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
        decode_blocks6(&self.buf, lo, &self.offsets[a..b], hi, a as u64, &self.header, true, &mut out)?;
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
            let y = (lcg(&mut s) % 480) as u16;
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
    fn round_trip_both_levels_and_raw_exactness() {
        for (n, seed) in [(0usize, 1u64), (1, 2), (31, 3), (65535, 4), (65536, 5), (140000, 6)] {
            let mut ev = scan(n, seed);
            for (i, e) in ev.iter_mut().enumerate() {
                if i % 997 == 17 {
                    e.pad = (i as u16).wrapping_mul(37).wrapping_add(1);
                }
                if i % 2003 == 19 {
                    e.p = -1;
                }
                if i > 100 && i % 5003 == 23 {
                    e.t = e.t.saturating_sub(150);
                }
            }
            let raw_in: &[u8] = unsafe { std::slice::from_raw_parts(ev.as_ptr() as *const u8, ev.len() * 16) };
            for level in [Level6::Fast, Level6::Max] {
                let b = encode6(&ev, 640, 480, level);
                assert_eq!(header6(&b).unwrap().events, n as u64);
                let d1 = decode6(&b).unwrap();
                let d2 = decode6_serial(&b).unwrap();
                let raw_1: &[u8] = unsafe { std::slice::from_raw_parts(d1.as_ptr() as *const u8, d1.len() * 16) };
                let raw_2: &[u8] = unsafe { std::slice::from_raw_parts(d2.as_ptr() as *const u8, d2.len() * 16) };
                assert_eq!(raw_1, raw_in);
                assert_eq!(raw_2, raw_in);
            }
        }
    }

    #[test]
    fn store6_window_matches() {
        let mut ev = scan(150_000, 11);
        ev.sort_by_key(|e| e.t);
        for level in [Level6::Fast, Level6::Max] {
            let b = encode6(&ev, 640, 480, level);
            let path = std::env::temp_dir().join(format!("store6_test_{}_{:?}.oes6", std::process::id(), level));
            std::fs::write(&path, &b).unwrap();
            let mut s = Store6::open(path.to_str().unwrap()).unwrap();
            let (t0, t1) = (ev[0].t, ev[ev.len() - 1].t);
            let a = t0 + (t1 - t0) / 3;
            let w = a + (t1 - t0) / 4;
            let want: Vec<Event> = ev.iter().copied().filter(|e| e.t >= a && e.t < w).collect();
            assert_eq!(s.window(a, w).unwrap(), want);
            assert_eq!(s.read_all().unwrap(), ev);
            std::fs::remove_file(path).unwrap();
        }
    }
}
