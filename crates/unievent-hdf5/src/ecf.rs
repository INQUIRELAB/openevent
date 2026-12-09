//! The ECF event codec of Prophesee's HDF5 files (HDF5 filter id 0x8ECF = 36559).
//!
//! Decoder written from `ecf_codec.cpp` of prophesee-ai/hdf5_ecf (commit b982d90, Apache-2.0), read for behaviour
//! only. One chunk is: `u32` header (`n << 2 | ys_xs_ps_packed << 1 | xs_ps_packed`), then column-wise streams:
//! timestamps (run-length of per-step deltas, with an escape for large deltas), then either y/x/p packed together
//! (4 events in 12 bytes), or y run-lengths followed by x/p packed (4 events in 6 bytes) or by x masks and p
//! run-lengths. Every read is bounds-checked; a corrupt chunk is an error, never a panic or an overread.

/// Largest chunk the reference codec accepts.
pub const MAX_EVENTS: usize = 65535;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Event {
    pub x: u16,
    pub y: u16,
    pub p: i16,
    pub t: i64,
}

#[derive(Debug, PartialEq, Eq)]
pub struct EcfError(pub &'static str);

impl std::fmt::Display for EcfError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "corrupt ECF chunk: {}", self.0)
    }
}
impl std::error::Error for EcfError {}

type R<T> = Result<T, EcfError>;

const PAST_END: EcfError = EcfError("read past end of chunk");

/// The two bytes at `p`.
fn two(b: &[u8], p: usize) -> R<[u8; 2]> {
    b.get(p..p + 2).map(|s| [s[0], s[1]]).ok_or(PAST_END)
}

fn u8_at(b: &[u8], p: usize) -> R<u8> {
    b.get(p).copied().ok_or(EcfError("read past end of chunk"))
}
fn u32_at(b: &[u8], p: usize) -> R<u32> {
    Ok(u32::from_le_bytes([u8_at(b, p)?, u8_at(b, p + 1)?, u8_at(b, p + 2)?, u8_at(b, p + 3)?]))
}

/// The number of events a chunk holds, from its header alone.
pub fn event_count(chunk: &[u8]) -> R<usize> {
    Ok((u32_at(chunk, 0)? >> 2) as usize)
}

/// Decodes one chunk, appending its events to `out`; returns how many.
pub fn decode_chunk(chunk: &[u8], out: &mut Vec<Event>) -> R<usize> {
    let mut scratch = Scratch::default();
    scratch.decode(chunk)?;
    scratch.append_aos(out);
    Ok(scratch.len())
}

/// Reusable decoded columns. A failed decode clears the logical length before publishing anything.
#[derive(Default)]
pub struct Scratch {
    ts: Vec<i64>, ys: Vec<u16>, xs: Vec<u16>, ps: Vec<u8>, n: usize,
}
impl Scratch {
    pub fn len(&self) -> usize { self.n }
    pub fn is_empty(&self) -> bool { self.n == 0 }
    /// The time of the first of the `n` events a caller delivers from these columns, if it delivers any.
    pub fn first_t(&self, n: usize) -> Option<i64> { (n > 0 && self.n > 0).then(|| self.ts[0]) }
    pub fn decode(&mut self, chunk: &[u8]) -> R<usize> {
        self.n = 0;
        let h = u32_at(chunk, 0)?;
        let n = (h >> 2) as usize;
        if n > MAX_EVENTS { return Err(EcfError("too many events in chunk")); }
        // slack past n: a short run writes 8 slots, a group or mask word its whole width
        self.ts.resize(n + 8, 0);
        self.ys.resize(n + 8, 0); self.xs.resize(n + 8, 0); self.ps.resize(n + 8, 0);
        let mut p = 4;
        p += decode_ts(&chunk[p..], n, &mut self.ts)?;
        if h & 2 != 0 {
            decode_ys_xs_ps_packed(&chunk[p..], n, &mut self.ys, &mut self.xs, &mut self.ps)?;
        } else {
            p += decode_ys(&chunk[p..], n, &mut self.ys)?;
            if h & 1 != 0 { decode_xs_ps_packed(&chunk[p..], n, &mut self.xs, &mut self.ps)?; }
            else {
                p += decode_xs_masked(&chunk[p..], n, &mut self.xs)?;
                decode_ps(&chunk[p..], n, &mut self.ps)?;
            }
        }
        self.n = n;
        Ok(n)
    }
    /// Raw chunks have signed 16-bit polarity; retain its full value for anomaly accounting.
    pub(crate) fn raw(&mut self, raw: &[u8]) {
        self.n = raw.len() / 16;
        self.ts.resize(self.n, 0); self.xs.resize(self.n,0); self.ys.resize(self.n,0);
        self.ps.resize(self.n,0);
        for (i,r) in raw.chunks_exact(16).enumerate() {
            self.xs[i] = u16::from_le_bytes([r[0],r[1]]);
            self.ys[i] = u16::from_le_bytes([r[2],r[3]]);
            self.ps[i] = r[4];
            self.ts[i] = i64::from_le_bytes(r[8..].try_into().unwrap());
        }
    }
    pub fn append_aos(&self, out: &mut Vec<Event>) {
        out.reserve(self.n);
        for i in 0..self.n { out.push(Event {x:self.xs[i],y:self.ys[i],p:self.ps[i] as i16,t:self.ts[i]}); }
    }
    /// Appends directly from columns, without an intermediate event vector.
    pub fn append_soa(&self, out: &mut unievent_stream::EventBatch) {
        out.reserve(self.n);
        for i in 0..self.n { out.push(self.xs[i],self.ys[i],self.ps[i],self.ts[i]); }
    }
    /// Delivers the first `n` events as one block of columns ([`Sink::cd_columns`](unievent_core::Sink::cd_columns)),
    /// then flushes; returns the events outside `w` x `h` and those whose polarity is not 0 or 1 (for a raw chunk,
    /// its stored 16-bit value), counted in their own passes over the columns before the block is handed on.
    /// Timestamp evidence follows only these emitted events; `previous` carries across chunks, initially i64::MIN.
    pub(crate) fn columns(&self, n: usize) -> (&[u16], &[u16], &[u8], &[i64]) {
        (&self.xs[..n], &self.ys[..n], &self.ps[..n], &self.ts[..n])
    }
    pub(crate) fn emit<S: unievent_core::Sink>(&self, n: usize, raw: Option<&[u8]>, w: u32, h: u32, sink: &mut S, previous: &mut i64, time_regressions: &mut u64) -> (u64,u64) {
        let counts = self.check(n, raw, w, h, previous, time_regressions);
        let (xs, ys, ps, ts) = self.columns(n);
        sink.cd_columns(xs, ys, ps, ts);
        sink.flush();
        counts
    }
    pub(crate) fn check(&self, n: usize, raw: Option<&[u8]>, w: u32, h: u32, previous: &mut i64, time_regressions: &mut u64) -> (u64,u64) {
        let (xs, ys, ts) = (&self.xs[..n], &self.ys[..n], &self.ts[..n]);
        // the count runs only when some coordinate reaches the bound (one max over each column first)
        let reach = |v: &[u16], b: u32| v.iter().copied().max().is_some_and(|m| m as u32 >= b);
        let geometry = if (w, h) == (u32::MAX, u32::MAX) || !reach(xs, w) && !reach(ys, h) { 0 } else { xs.iter().zip(ys).map(|(&x, &y)| (x as u32 >= w || y as u32 >= h) as u64).sum() };
        // a decoded chunk's polarity is one bit of its stream: 0 or 1
        let polarity = match raw {
            None => 0,
            Some(r) => r.chunks_exact(16).take(n).map(|r| { let p = i16::from_le_bytes([r[4], r[5]]); (p != 0 && p != 1) as u64 }).sum(),
        };
        let mut last = *previous;
        let mut regressions = 0;
        for &timestamp in ts {
            regressions += (timestamp < last) as u64;
            last = timestamp;
        }
        *previous = last;
        *time_regressions += regressions;
        (geometry,polarity)
    }
}

/// Timestamps of `n` events: run-length bytes of time deltas. `ts` holds 8 slots past `n`: a run of up to 8 writes 8.
fn decode_ts(b: &[u8], n: usize, ts: &mut [i64]) -> R<usize> {
    let mut cur_t = i64::from_le_bytes(b.get(0..8).ok_or(PAST_END)?.try_into().unwrap());
    let mut p = 8;
    let mut i = 0;
    while i < n {
        let &v = b.get(p).ok_or(PAST_END)?;
        let mut t = v >> 4;
        let mut c = (v & 15) as usize;
        if t != 15 {
            cur_t = cur_t.wrapping_add(t as i64);
            if c == 15 {
                c = u16::from_le_bytes(two(b, p + 1)?) as usize;
                p += 2;
            }
            if c > n - i {
                return Err(EcfError("timestamp run past the event count"));
            }
            if c <= 8 {
                ts[i..i + 8].fill(cur_t);
            } else {
                ts[i..i + c].fill(cur_t);
            }
            i += c;
            p += 1;
        } else {
            // Escape: 4-bit digits of a large delta, little-endian, until a byte whose high nibble is not 15.
            let mut dt = 0u64;
            let mut j = 0;
            while t == 15 {
                if j >= 16 {
                    return Err(EcfError("timestamp delta too long"));
                }
                dt |= (c as u64) << (4 * j);
                p += 1;
                let v = u8_at(b, p)?;
                t = v >> 4;
                c = (v & 15) as usize;
                j += 1;
            }
            cur_t = cur_t.wrapping_add(dt as i64);
        }
    }
    Ok(p)
}

/// Rows of `n` events: run-length words. `ys` holds 8 slots past `n`: a run of up to 8 writes 8.
fn decode_ys(b: &[u8], n: usize, ys: &mut [u16]) -> R<usize> {
    let (mut p, mut i) = (0, 0);
    while i < n {
        let v = u16::from_le_bytes(two(b, p)?);
        let (y, mut c) = (v >> 5, (v & 31) as usize);
        if c == 31 {
            p += 2;
            c = u16::from_le_bytes(two(b, p)?) as usize;
        }
        if c > n - i {
            return Err(EcfError("y run past the event count"));
        }
        if c <= 8 {
            ys[i..i + 8].fill(y);
        } else {
            ys[i..i + c].fill(y);
        }
        i += c;
        p += 2;
    }
    Ok(p)
}

fn decode_ps(b: &[u8], n: usize, ps: &mut [u8]) -> R<usize> {
    let (mut p, mut i) = (0, 0);
    while i < n {
        let v = u8_at(b, p)?;
        let (pol, mut c) = (v >> 7, (v & 0x7F) as usize);
        if c == 0x7F {
            c = u8_at(b, p + 1)? as usize | (u8_at(b, p + 2)? as usize) << 8;
            p += 2;
        }
        if c > n - i {
            return Err(EcfError("polarity run past the event count"));
        }
        ps[i..i + c].fill(pol);
        i += c;
        p += 1;
    }
    Ok(p)
}

/// For each 5-bit x mask: the offsets after the word's x of the pixels it adds (bit 4 is x + 1, bit 0 is x + 5), in
/// order, and how many there are.
const X_MASK: [([u16; 5], u8); 32] = {
    let mut t = [([0u16; 5], 0u8); 32];
    let mut m = 0;
    while m < 32 {
        let (mut k, mut j) = (0, 0);
        while j < 5 {
            if m & (1 << (4 - j)) != 0 {
                t[m].0[k] = j as u16 + 1;
                k += 1;
            }
            j += 1;
        }
        t[m].1 = k as u8;
        m += 1;
    }
    t
};

/// x masks: each word is an x and a mask of the next five pixels. `xs` holds 5 slots past `n` (the last word may write
/// that far, as the reference codec does).
fn decode_xs_masked(b: &[u8], n: usize, xs: &mut [u16]) -> R<usize> {
    let (mut p, mut i) = (0, 0);
    while i < n {
        let v = u16::from_le_bytes(two(b, p)?);
        let (x, (offs, k)) = (v >> 5, X_MASK[(v & 31) as usize]);
        let dst = &mut xs[i..i + 6];
        dst[0] = x;
        for j in 0..5 {
            dst[1 + j] = x.wrapping_add(offs[j]);
        }
        i += 1 + k as usize;
        p += 2;
    }
    Ok(p)
}

/// x and polarity of 4 events in 6 bytes. The outputs hold slots past `n` up to the last whole group.
fn decode_xs_ps_packed(b: &[u8], n: usize, xs: &mut [u16], ps: &mut [u8]) -> R<usize> {
    let bytes = 6 * n.div_ceil(4);
    let src = b.get(..bytes).ok_or(PAST_END)?;
    for ((g, x4), p4) in src.chunks_exact(6).zip(xs.chunks_exact_mut(4)).zip(ps.chunks_exact_mut(4)) {
        let (a, c, d) = (u16::from_le_bytes([g[0], g[1]]), u16::from_le_bytes([g[2], g[3]]), u16::from_le_bytes([g[4], g[5]]));
        let vs = [a >> 4, (a & 0xF) | ((c >> 8) << 4), (c & 0xFF) | ((d >> 12) << 8), d & 0xFFF];
        for j in 0..4 {
            x4[j] = vs[j] >> 1;
            p4[j] = (vs[j] & 1) as u8;
        }
    }
    Ok(bytes)
}

/// y, x and polarity of 4 events in 12 bytes. The outputs hold slots past `n` up to the last whole group.
fn decode_ys_xs_ps_packed(b: &[u8], n: usize, ys: &mut [u16], xs: &mut [u16], ps: &mut [u8]) -> R<usize> {
    let bytes = 12 * n.div_ceil(4);
    let src = b.get(..bytes).ok_or(PAST_END)?;
    for (((g, y4), x4), p4) in src.chunks_exact(12).zip(ys.chunks_exact_mut(4)).zip(xs.chunks_exact_mut(4)).zip(ps.chunks_exact_mut(4)) {
        let word = |k: usize| u32::from_le_bytes([g[k], g[k + 1], g[k + 2], g[k + 3]]);
        let (a, c, d) = (word(0), word(4), word(8));
        let vs = [a >> 8, (a & 0xFF) | ((c >> 16) << 8), (c & 0xFFFF) | ((d >> 24) << 16), d & 0xFF_FFFF];
        for j in 0..4 {
            y4[j] = ((vs[j] >> 12) & 0x7FF) as u16;
            x4[j] = ((vs[j] >> 1) & 0x7FF) as u16;
            p4[j] = (vs[j] & 1) as u8;
        }
    }
    Ok(bytes)
}
