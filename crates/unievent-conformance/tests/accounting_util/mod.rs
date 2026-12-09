//! Builders of small, exact files for the file-reader accounting tests: a `.dat` CD file, an AEDAT 4.0 file (uncompressed, with or
//! without its data table) and a Prophesee-schema HDF5 file (classic layout, chunks stored with the filter skipped).
//! Each writes only what the readers parse, laid out as the format documents it.
#![allow(dead_code)]

/// A `.dat` CD file (Version 2, 640 x 480) of `(t, x, y, p)` records, as OpenEB writes it.
pub fn dat(events: &[(u32, u16, u16, u8)]) -> Vec<u8> {
    let mut b = b"% Data file containing CD events.\n% Version 2\n% Height 480\n% Width 640\n".to_vec();
    b.extend_from_slice(&[0x0C, 8]);
    for &(t, x, y, p) in events {
        let w = t as u64 | (x as u64) << 32 | (y as u64) << 46 | (p as u64) << 60;
        b.extend_from_slice(&w.to_le_bytes());
    }
    b
}

/// A flatbuffer written front to back: each table follows its vtable, and every reference points forward.
struct Fb(Vec<u8>);

impl Fb {
    /// The root offset (patched by `root`) and the file identifier.
    fn new(ident: &[u8; 4]) -> Self {
        let mut b = vec![0u8; 4];
        b.extend_from_slice(ident);
        Fb(b)
    }
    fn pad4(&mut self) {
        while self.0.len() % 4 != 0 {
            self.0.push(0);
        }
    }
    /// A table of inline fields; returns its position and each field's position.
    fn table(&mut self, fields: &[Vec<u8>]) -> (usize, Vec<usize>) {
        self.pad4();
        let vt = self.0.len();
        let mut off = 4u16;
        let mut offs = Vec::new();
        for f in fields {
            offs.push(off);
            off += f.len() as u16;
        }
        self.0.extend_from_slice(&(4 + 2 * fields.len() as u16).to_le_bytes());
        self.0.extend_from_slice(&off.to_le_bytes());
        for o in &offs {
            self.0.extend_from_slice(&o.to_le_bytes());
        }
        self.pad4();
        let t = self.0.len();
        self.0.extend_from_slice(&((t - vt) as i32).to_le_bytes());
        let mut pos = Vec::new();
        for f in fields {
            pos.push(self.0.len());
            self.0.extend_from_slice(f);
        }
        (t, pos)
    }
    /// Points the uoffset at `at` to the current end, where the caller writes its target next.
    fn here(&mut self, at: usize) {
        self.pad4();
        let rel = (self.0.len() - at) as u32;
        self.0[at..at + 4].copy_from_slice(&rel.to_le_bytes());
    }
    fn root(&mut self, t: usize) {
        self.0[..4].copy_from_slice(&(t as u32).to_le_bytes());
    }
    /// With a 4-byte size prefix.
    fn sized(self) -> Vec<u8> {
        let mut b = (self.0.len() as u32).to_le_bytes().to_vec();
        b.extend(self.0);
        b
    }
}

/// One 16-byte AEDAT4 event: `t: i64`, `x: i16`, `y: i16`, `polarity: u8`, 3 pad.
pub fn ev(t: i64, x: i16, y: i16, p: u8) -> [u8; 16] {
    let mut e = [0u8; 16];
    e[..8].copy_from_slice(&t.to_le_bytes());
    e[8..10].copy_from_slice(&x.to_le_bytes());
    e[10..12].copy_from_slice(&y.to_le_bytes());
    e[12] = p;
    e
}

/// One 16-byte AEDAT4 trigger: `timestamp: i64`, `type: i8` (1: external rising edge), 7 pad.
pub fn trig(t: i64) -> [u8; 16] {
    let mut e = [0u8; 16];
    e[..8].copy_from_slice(&t.to_le_bytes());
    e[8] = 1;
    e
}

/// A packet body: a size-prefixed flatbuffer of type `ident` whose root table holds the element vector.
pub fn body(ident: &[u8; 4], elems: &[[u8; 16]]) -> Vec<u8> {
    let mut f = Fb::new(ident);
    let (t, pos) = f.table(&[vec![0; 4]]);
    f.root(t);
    f.here(pos[0]);
    f.0.extend_from_slice(&(elems.len() as u32).to_le_bytes());
    for e in elems {
        f.0.extend_from_slice(e);
    }
    f.sized()
}

/// One packet of an AEDAT4 file: stream id, body, and the table's element count and first timestamp.
pub struct Pkt {
    pub stream: i32,
    pub body: Vec<u8>,
    pub elements: i64,
    pub ts_start: i64,
}

/// The info XML of streams `(id, name, type)`, each 64 x 48.
pub fn info(streams: &[(i32, &str, &str)]) -> String {
    let mut s = String::from("<dv version=\"2.0\"><node name=\"outInfo\" path=\"/outInfo/\">");
    for (id, name, ty) in streams {
        s += &format!(
            "<node name=\"{id}\" path=\"/outInfo/{id}/\"><attr key=\"originalOutputName\" type=\"string\">{name}</attr>\
             <attr key=\"typeIdentifier\" type=\"string\">{ty}</attr><node name=\"info\" path=\"/outInfo/{id}/info/\">\
             <attr key=\"sizeX\" type=\"int\">64</attr><attr key=\"sizeY\" type=\"int\">48</attr>\
             <attr key=\"source\" type=\"string\">reader_accounting</attr></node></node>"
        );
    }
    s + "</node></dv>"
}

fn io_header(dtp: i64, xml: &str) -> Vec<u8> {
    io_header_of(0, dtp, xml)
}

/// The IOHeader of a file with `compression` (0 none, 1 LZ4, 3 ZSTD).
fn io_header_of(compression: i32, dtp: i64, xml: &str) -> Vec<u8> {
    let mut f = Fb::new(b"IOHE");
    let (t, pos) = f.table(&[compression.to_le_bytes().to_vec(), dtp.to_le_bytes().to_vec(), vec![0; 4]]);
    f.root(t);
    f.here(pos[2]);
    f.0.extend_from_slice(&(xml.len() as u32).to_le_bytes());
    f.0.extend_from_slice(xml.as_bytes());
    f.0.push(0);
    f.0
}

/// An uncompressed AEDAT 4.0 file of `pkts` in file order, with its data table at the end when `table` is set
/// (`dataTablePosition` -1 otherwise, as a recording that was not closed).
pub fn aedat4(xml: &str, pkts: &[Pkt], table: bool) -> Vec<u8> {
    aedat4_of(xml, pkts, table, 0, |b| b.to_vec())
}

/// [`aedat4`] with `compression` in its header, each packet body and the data table stored as `stored` gives them
/// (an LZ4 or ZSTD frame each); the table's sizes are the stored ones.
pub fn aedat4_of(xml: &str, pkts: &[Pkt], table: bool, compression: i32, stored: impl Fn(&[u8]) -> Vec<u8>) -> Vec<u8> {
    let bodies: Vec<Vec<u8>> = pkts.iter().map(|p| stored(&p.body)).collect();
    let hlen = io_header_of(compression, 0, xml).len();
    let first = 14 + 4 + hlen;
    let mut at = first;
    let mut offsets = Vec::new();
    for b in &bodies {
        offsets.push(at + 8);
        at += 8 + b.len();
    }
    let mut out = b"#!AER-DAT4.0\r\n".to_vec();
    out.extend_from_slice(&(hlen as u32).to_le_bytes());
    out.extend(io_header_of(compression, if table { at as i64 } else { -1 }, xml));
    for (p, b) in pkts.iter().zip(&bodies) {
        out.extend_from_slice(&p.stream.to_le_bytes());
        out.extend_from_slice(&(b.len() as i32).to_le_bytes());
        out.extend_from_slice(b);
    }
    if table {
        let mut f = Fb::new(b"FTAB");
        let (t, pos) = f.table(&[vec![0; 4]]);
        f.root(t);
        f.here(pos[0]);
        let v = f.0.len();
        f.0.extend_from_slice(&(pkts.len() as u32).to_le_bytes());
        f.0.extend(std::iter::repeat(0).take(4 * pkts.len()));
        for (k, p) in pkts.iter().enumerate() {
            let mut info = p.stream.to_le_bytes().to_vec();
            info.extend_from_slice(&(bodies[k].len() as i32).to_le_bytes());
            let fields = [
                (offsets[k] as i64).to_le_bytes().to_vec(),
                info,
                p.elements.to_le_bytes().to_vec(),
                p.ts_start.to_le_bytes().to_vec(),
                p.ts_start.max(0).to_le_bytes().to_vec(),
            ];
            let (e, _) = f.table(&fields);
            let ep = v + 4 + 4 * k;
            f.0[ep..ep + 4].copy_from_slice(&((e - ep) as u32).to_le_bytes());
        }
        out.extend(stored(&f.sized()));
    }
    out
}

/// An uncompressed AEDAT 4.0 file of `pkts` in file order whose data table lists the packets `order` names (indices
/// into `pkts`, in any order, repeats allowed).
pub fn aedat4_ordered(xml: &str, pkts: &[Pkt], order: &[usize]) -> Vec<u8> {
    let listed: Vec<Pkt> = order.iter().map(|&k| Pkt { stream: pkts[k].stream, body: Vec::new(), elements: pkts[k].elements, ts_start: pkts[k].ts_start }).collect();
    let file = aedat4(xml, pkts, true);
    let hlen = io_header(0, xml).len();
    let mut offsets = Vec::new();
    let mut at = 14 + 4 + hlen;
    for p in pkts {
        offsets.push(at + 8);
        at += 8 + p.body.len();
    }
    // the same table builder over the listed entries, each pointing at its packet
    let mut f = Fb::new(b"FTAB");
    let (t, pos) = f.table(&[vec![0; 4]]);
    f.root(t);
    f.here(pos[0]);
    let v = f.0.len();
    f.0.extend_from_slice(&(listed.len() as u32).to_le_bytes());
    f.0.extend(std::iter::repeat(0).take(4 * listed.len()));
    for (i, (&k, p)) in order.iter().zip(&listed).enumerate() {
        let mut info = p.stream.to_le_bytes().to_vec();
        info.extend_from_slice(&(pkts[k].body.len() as i32).to_le_bytes());
        let fields = [
            (offsets[k] as i64).to_le_bytes().to_vec(),
            info,
            p.elements.to_le_bytes().to_vec(),
            p.ts_start.to_le_bytes().to_vec(),
            p.ts_start.max(0).to_le_bytes().to_vec(),
        ];
        let (e, _) = f.table(&fields);
        let ep = v + 4 + 4 * i;
        f.0[ep..ep + 4].copy_from_slice(&((e - ep) as u32).to_le_bytes());
    }
    let mut out = file[..at].to_vec();
    out.extend(f.sized());
    out
}

fn put(f: &mut [u8], at: usize, b: &[u8]) {
    f[at..at + b.len()].copy_from_slice(b);
}

/// An object header (version 1) at `at` holding `msgs` (type, data), each padded to 8 bytes.
fn object_header(f: &mut [u8], at: usize, msgs: &[(u16, Vec<u8>)]) {
    let mut body = Vec::new();
    for (t, d) in msgs {
        let mut d = d.clone();
        d.resize(d.len().div_ceil(8) * 8, 0);
        body.extend_from_slice(&t.to_le_bytes());
        body.extend_from_slice(&(d.len() as u16).to_le_bytes());
        body.extend_from_slice(&[0; 4]);
        body.extend(d);
    }
    let mut h = vec![1u8, 0];
    h.extend_from_slice(&(msgs.len() as u16).to_le_bytes());
    h.extend_from_slice(&1u32.to_le_bytes());
    h.extend_from_slice(&(body.len() as u32).to_le_bytes());
    h.extend_from_slice(&[0; 4]);
    h.extend(body);
    put(f, at, &h);
}

/// A symbol-table group at `at`: object header, its B-tree (one leaf) and its symbol node naming one child.
fn group(f: &mut [u8], at: usize, heap: usize, name_off: u64, child: u64) {
    let (tree, snod) = (at + 64, at + 128);
    let mut st = (tree as u64).to_le_bytes().to_vec();
    st.extend_from_slice(&(heap as u64).to_le_bytes());
    object_header(f, at, &[(0x11, st)]);
    let mut t = b"TREE".to_vec();
    t.extend_from_slice(&[0, 0]);
    t.extend_from_slice(&1u16.to_le_bytes());
    t.extend_from_slice(&u64::MAX.to_le_bytes());
    t.extend_from_slice(&u64::MAX.to_le_bytes());
    t.extend_from_slice(&0u64.to_le_bytes());
    t.extend_from_slice(&(snod as u64).to_le_bytes());
    t.extend_from_slice(&name_off.to_le_bytes());
    put(f, tree, &t);
    let mut s = b"SNOD".to_vec();
    s.extend_from_slice(&[1, 0]);
    s.extend_from_slice(&1u16.to_le_bytes());
    s.extend_from_slice(&name_off.to_le_bytes());
    s.extend_from_slice(&child.to_le_bytes());
    s.extend_from_slice(&[0; 24]);
    put(f, snod, &s);
}

/// One raw `/CD/events` record: `x: u16`, `y: u16`, `p: i16`, pad, `t: i64`.
pub fn cd(t: i64, x: u16, y: u16, p: i16) -> [u8; 16] {
    let mut e = [0u8; 16];
    e[..2].copy_from_slice(&x.to_le_bytes());
    e[2..4].copy_from_slice(&y.to_le_bytes());
    e[4..6].copy_from_slice(&p.to_le_bytes());
    e[8..].copy_from_slice(&t.to_le_bytes());
    e
}

/// A Prophesee-schema HDF5 file: `/CD/events` of extent `len`, chunked by `ce` events, one stored chunk per
/// `(first element, records)` entry, each with the ECF filter skipped (raw records).
pub fn hdf5(len: u64, ce: u32, chunks: &[(u64, Vec<[u8; 16]>)]) -> Vec<u8> {
    let (root, cdg, heap, ds, ctree, data) = (256usize, 512usize, 768usize, 1024usize, 1536usize, 2048usize);
    let stored: usize = chunks.iter().map(|c| 16 * c.1.len()).sum();
    let mut f = vec![0u8; data + stored + 64];
    put(&mut f, 0, b"\x89HDF\r\n\x1a\n");
    f[13] = 8;
    f[14] = 8;
    f[16] = 4;
    put(&mut f, 64, &(root as u64).to_le_bytes());
    let names = b"\0CD\0events\0\0";
    let mut h = b"HEAP".to_vec();
    h.extend_from_slice(&[0; 4]);
    h.extend_from_slice(&(names.len() as u64).to_le_bytes());
    h.extend_from_slice(&u64::MAX.to_le_bytes());
    h.extend_from_slice(&(heap as u64 + 32).to_le_bytes());
    h.extend_from_slice(names);
    put(&mut f, heap, &h);
    group(&mut f, root, heap, 1, cdg as u64);
    group(&mut f, cdg, heap, 4, ds as u64);
    let mut space = vec![1u8, 1, 0, 0, 0, 0, 0, 0];
    space.extend_from_slice(&len.to_le_bytes());
    let mut dtype = vec![0x36u8, 4, 0, 0];
    dtype.extend_from_slice(&16u32.to_le_bytes());
    for (name, off, size, signed) in [("x", 0u8, 2u32, false), ("y", 2, 2, false), ("p", 4, 2, true), ("t", 8, 8, true)] {
        dtype.extend_from_slice(name.as_bytes());
        dtype.extend_from_slice(&[0, off, 0x10, if signed { 0x08 } else { 0 }, 0, 0]);
        dtype.extend_from_slice(&size.to_le_bytes());
        dtype.extend_from_slice(&0u16.to_le_bytes());
        dtype.extend_from_slice(&(8 * size as u16).to_le_bytes());
    }
    let mut layout = vec![3u8, 2, 2];
    layout.extend_from_slice(&(ctree as u64).to_le_bytes());
    layout.extend_from_slice(&ce.to_le_bytes());
    layout.extend_from_slice(&16u32.to_le_bytes());
    let mut filters = vec![1u8, 1, 0, 0, 0, 0, 0, 0];
    filters.extend_from_slice(&0x8ECFu16.to_le_bytes());
    filters.extend_from_slice(&[0; 6]);
    object_header(&mut f, ds, &[(0x01, space), (0x03, dtype), (0x08, layout), (0x0B, filters)]);
    let mut t = b"TREE".to_vec();
    t.extend_from_slice(&[1, 0]);
    t.extend_from_slice(&(chunks.len() as u16).to_le_bytes());
    t.extend_from_slice(&u64::MAX.to_le_bytes());
    t.extend_from_slice(&u64::MAX.to_le_bytes());
    let mut at = data;
    for (start, recs) in chunks {
        t.extend_from_slice(&(16 * recs.len() as u32).to_le_bytes());
        t.extend_from_slice(&1u32.to_le_bytes());
        t.extend_from_slice(&start.to_le_bytes());
        t.extend_from_slice(&0u64.to_le_bytes());
        t.extend_from_slice(&(at as u64).to_le_bytes());
        for r in recs {
            put(&mut f, at, r);
            at += 16;
        }
    }
    t.extend_from_slice(&[0; 24]);
    put(&mut f, ctree, &t);
    f
}
