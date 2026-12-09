use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::path::Path;

use unievent_core::{CdSpare, ClockEpoch, Sink, SpareRows, Timestamp};
use unievent_raw::RawReader;

use crate::{Efast, Error};

const CHUNK: usize = 65536;
const STAGE: usize = 16384;
const ROOM: usize = 2 * STAGE + 64;

fn io_err(e: std::io::Error) -> Error {
    Error(e.to_string())
}

fn read_n(f: &mut File, buf: &mut [u8]) -> Result<(), Error> {
    f.read_exact(buf).map_err(io_err)
}

pub fn efast_col_dir_to_file(dir: &Path, width: usize, height: usize, out_flags: &Path) -> Result<(usize, usize), Error> {
    let mut fx = File::open(dir.join("x.u16")).map_err(io_err)?;
    let mut fy = File::open(dir.join("y.u16")).map_err(io_err)?;
    let mut fp = File::open(dir.join("p.u8")).map_err(io_err)?;
    let mut ft = File::open(dir.join("t.u32")).map_err(io_err)?;
    let nx = fx.metadata().map_err(io_err)?.len() as usize / 2;
    let ny = fy.metadata().map_err(io_err)?.len() as usize / 2;
    let np = fp.metadata().map_err(io_err)?.len() as usize;
    let nt = ft.metadata().map_err(io_err)?.len() as usize / 4;
    if nx != nt || ny != nt || np != nt {
        return Err(Error(format!("column file sizes differ: x {nx} y {ny} p {np} t {nt}")));
    }
    let out_f = File::create(out_flags).map_err(io_err)?;
    let mut w = BufWriter::with_capacity(1 << 20, out_f);
    let mut det = Efast::new(width, height);
    let mut bx = vec![0u16; CHUNK];
    let mut by = vec![0u16; CHUNK];
    let mut bp = vec![0u8; CHUNK];
    let mut bt = vec![0u32; CHUNK];
    let mut bo = vec![0u8; CHUNK];
    let mut done = 0usize;
    let mut corners = 0usize;
    while done < nt {
        let m = (nt - done).min(CHUNK);
        unsafe {
            read_n(&mut fx, std::slice::from_raw_parts_mut(bx.as_mut_ptr() as *mut u8, m * 2))?;
            read_n(&mut fy, std::slice::from_raw_parts_mut(by.as_mut_ptr() as *mut u8, m * 2))?;
            read_n(&mut fp, &mut bp[..m])?;
            read_n(&mut ft, std::slice::from_raw_parts_mut(bt.as_mut_ptr() as *mut u8, m * 4))?;
        }
        corners += det.run_compact_u32(&bx[..m], &by[..m], &bp[..m], &bt[..m], &mut bo[..m])?;
        w.write_all(&bo[..m]).map_err(io_err)?;
        done += m;
    }
    w.flush().map_err(io_err)?;
    Ok((nt, corners))
}

struct EfastSink<'a> {
    det: Efast,
    w: &'a mut BufWriter<File>,
    x: Vec<u16>,
    y: Vec<u16>,
    p: Vec<u8>,
    t: Vec<Timestamp>,
    out: Vec<u8>,
    px: *mut u16,
    py: *mut u16,
    pp: *mut u8,
    pt: *mut Timestamp,
    n: usize,
    total: usize,
    corners: usize,
    err: Option<Error>,
}

unsafe impl Send for EfastSink<'_> {}

impl<'a> EfastSink<'a> {
    fn new(width: usize, height: usize, w: &'a mut BufWriter<File>) -> Self {
        let mut x = vec![0u16; ROOM];
        let mut y = vec![0u16; ROOM];
        let mut p = vec![0u8; ROOM];
        let mut t = vec![0i64; ROOM];
        let out = vec![0u8; ROOM];
        let (px, py, pp, pt) = (x.as_mut_ptr(), y.as_mut_ptr(), p.as_mut_ptr(), t.as_mut_ptr());
        Self { det: Efast::new(width, height), w, x, y, p, t, out, px, py, pp, pt, n: 0, total: 0, corners: 0, err: None }
    }

    #[inline(never)]
    fn drain(&mut self) {
        let n = core::mem::take(&mut self.n);
        if n == 0 || self.err.is_some() {
            return;
        }
        match self.det.run_compact_i64(&self.x[..n], &self.y[..n], &self.p[..n], &self.t[..n], &mut self.out[..n]) {
            Ok(c) => {
                self.corners += c;
                self.total += n;
                if let Err(e) = self.w.write_all(&self.out[..n]) {
                    self.err = Some(io_err(e));
                }
            }
            Err(e) => self.err = Some(e),
        }
    }

    #[inline(always)]
    fn put(&mut self, x: u16, y: u16, p: u8, t: Timestamp) {
        let n = self.n;
        unsafe {
            self.px.add(n).write(x);
            self.py.add(n).write(y);
            self.pp.add(n).write(p);
            self.pt.add(n).write(t);
        }
        self.n = n + 1;
    }
}

impl SpareRows for EfastSink<'_> {
    unsafe fn rows_pushed(&mut self, k: usize) {
        self.n += k;
        if self.n >= STAGE {
            self.drain();
        }
    }
}

impl Sink for EfastSink<'_> {
    #[inline(always)]
    fn cd_vector(&mut self, x0: u16, y: u16, p: u8, t: Timestamp, mut mask: u32) {
        while mask != 0 {
            self.put(x0.wrapping_add(mask.trailing_zeros() as u16), y, p, t);
            mask &= mask - 1;
        }
        if self.n >= STAGE {
            self.drain();
        }
    }

    #[inline(always)]
    fn cd(&mut self, x: u16, y: u16, p: u8, t: Timestamp) {
        self.put(x, y, p, t);
        if self.n >= STAGE {
            self.drain();
        }
    }

    fn cd_columns(&mut self, xs: &[u16], ys: &[u16], ps: &[u8], ts: &[Timestamp]) {
        self.drain();
        if self.err.is_some() {
            return;
        }
        let mut a = 0;
        while a < ts.len() {
            let b = (a + STAGE).min(ts.len());
            let m = b - a;
            match self.det.run_compact_i64(&xs[a..b], &ys[a..b], &ps[a..b], &ts[a..b], &mut self.out[..m]) {
                Ok(c) => {
                    self.corners += c;
                    self.total += m;
                    if let Err(e) = self.w.write_all(&self.out[..m]) {
                        self.err = Some(io_err(e));
                        return;
                    }
                }
                Err(e) => {
                    self.err = Some(e);
                    return;
                }
            }
            a = b;
        }
    }

    #[inline(always)]
    fn cd_spare(&mut self, k: usize) -> Option<CdSpare<'_>> {
        if ROOM - self.n < STAGE {
            self.drain();
        }
        let (n, room) = (self.n, (ROOM - self.n).min(k));
        let (px, py, pp, pt) = (self.px, self.py, self.pp, self.pt);
        Some(unsafe { CdSpare::new(px.add(n), py.add(n), pp.add(n), pt.add(n), room, self) })
    }

    fn trigger(&mut self, _: Timestamp, _: u8, _: bool) {}
    fn others(&mut self, _: Timestamp, _: u16, _: u32) {}
    fn clock_epoch(&mut self, _: ClockEpoch, _: Timestamp) {}
    fn flush(&mut self) {
        self.drain();
    }
}

pub fn efast_raw_to_file(raw_path: &Path, out_flags: &Path) -> Result<(usize, usize, usize, usize), Error> {
    let mut reader = RawReader::open(raw_path).map_err(|e| Error(e.to_string()))?.with_workers(1);
    let g = reader.geometry();
    let (w_px, h_px) = (g.width as usize, g.height as usize);
    let out_f = File::create(out_flags).map_err(io_err)?;
    let mut bw = BufWriter::with_capacity(1 << 20, out_f);
    let mut sink = EfastSink::new(w_px, h_px, &mut bw);
    reader.decode_all(&mut sink).map_err(|e| Error(e.to_string()))?;
    sink.drain();
    if let Some(e) = sink.err {
        return Err(e);
    }
    let (total, corners) = (sink.total, sink.corners);
    drop(sink);
    bw.flush().map_err(io_err)?;
    Ok((total, corners, w_px, h_px))
}

pub fn efast_davis_txt_to_file(txt_path: &Path, width: usize, height: usize, out_flags: &Path) -> Result<(usize, usize), Error> {
    let mut f = File::open(txt_path).map_err(io_err)?;
    let out_f = File::create(out_flags).map_err(io_err)?;
    let mut bw = BufWriter::with_capacity(1 << 20, out_f);
    let mut det = Efast::new(width, height);
    let mut bx = vec![0u16; CHUNK];
    let mut by = vec![0u16; CHUNK];
    let mut bp = vec![0u8; CHUNK];
    let mut bt = vec![0u32; CHUNK];
    let mut bo = vec![0u8; CHUNK];
    let mut rbuf = vec![0u8; 1 << 20];
    let mut carry = 0usize;
    let mut m = 0usize;
    let mut total = 0usize;
    let mut corners = 0usize;
    let mut t0_us: Option<i64> = None;
    loop {
        let got = f.read(&mut rbuf[carry..]).map_err(io_err)?;
        let len = carry + got;
        if len == 0 {
            break;
        }
        let end = if got == 0 {
            len
        } else {
            match rbuf[..len].iter().rposition(|&b| b == b'\n') {
                Some(p) => p + 1,
                None => return Err(Error("line exceeds buffer".into())),
            }
        };
        let mut i = 0usize;
        let bytes = &rbuf[..end];
        while i < end {
            while i < end && (bytes[i] == b' ' || bytes[i] == b'\n' || bytes[i] == b'\n') {
                i += 1;
            }
            if i >= end {
                break;
            }
            let mut sec = 0i64;
            while i < end && bytes[i].is_ascii_digit() {
                sec = sec * 10 + (bytes[i] - b'0') as i64;
                i += 1;
            }
            let mut usec = 0i64;
            if i < end && bytes[i] == b'.' {
                i += 1;
                let mut d = 0u32;
                let mut round = 0i64;
                while i < end && bytes[i].is_ascii_digit() {
                    let v = (bytes[i] - b'0') as i64;
                    if d < 6 {
                        usec = usec * 10 + v;
                    } else if d == 6 && v >= 5 {
                        round = 1;
                    }
                    d += 1;
                    i += 1;
                }
                while d < 6 {
                    usec *= 10;
                    d += 1;
                }
                usec += round;
            }
            while i < end && bytes[i] == b' ' {
                i += 1;
            }
            let mut xv = 0u16;
            while i < end && bytes[i].is_ascii_digit() {
                xv = xv * 10 + (bytes[i] - b'0') as u16;
                i += 1;
            }
            while i < end && bytes[i] == b' ' {
                i += 1;
            }
            let mut yv = 0u16;
            while i < end && bytes[i].is_ascii_digit() {
                yv = yv * 10 + (bytes[i] - b'0') as u16;
                i += 1;
            }
            while i < end && bytes[i] == b' ' {
                i += 1;
            }
            let pv = if i < end && bytes[i] != b'0' { 1u8 } else { 0u8 };
            while i < end && bytes[i] != b'\n' {
                i += 1;
            }
            let tus = sec * 1_000_000 + usec;
            let base = *t0_us.get_or_insert(tus);
            bx[m] = xv;
            by[m] = yv;
            bp[m] = pv;
            bt[m] = (tus - base) as u32;
            m += 1;
            if m == CHUNK {
                corners += det.run_compact_u32(&bx[..m], &by[..m], &bp[..m], &bt[..m], &mut bo[..m])?;
                bw.write_all(&bo[..m]).map_err(io_err)?;
                total += m;
                m = 0;
            }
        }
        carry = len - end;
        if carry > 0 {
            rbuf.copy_within(end..len, 0);
        }
    }
    if m > 0 {
        corners += det.run_compact_u32(&bx[..m], &by[..m], &bp[..m], &bt[..m], &mut bo[..m])?;
        bw.write_all(&bo[..m]).map_err(io_err)?;
        total += m;
    }
    bw.flush().map_err(io_err)?;
    Ok((total, corners))
}

pub fn efast_file_auto(source: &Path, width: usize, height: usize, out_flags: &Path) -> Result<(usize, usize), Error> {
    if source.is_dir() {
        efast_col_dir_to_file(source, width, height, out_flags)
    } else if source.extension().and_then(|s| s.to_str()) == Some("raw") {
        let (n, c, _, _) = efast_raw_to_file(source, out_flags)?;
        Ok((n, c))
    } else {
        efast_davis_txt_to_file(source, width, height, out_flags)
    }
}
