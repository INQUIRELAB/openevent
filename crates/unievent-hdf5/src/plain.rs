//! The plain event-list layout, written without libhdf5: `/events/x`, `/events/y` (u16), `/events/t` (i64),
//! `/events/p` (u8), the scalars `/width` and `/height` (u32) and, when given, `/event_vision_sdk/header` (u8, JSON). The file
//! is classic HDF5 as libhdf5 writes it by default (HDF5 File Format Specification Version 3.0): superblock version 0,
//! symbol-table groups (local heap, version-1 B-tree, one symbol table node), version-1 object headers and contiguous
//! datasets, so libhdf5, h5py and [`crate::h5`] read it.

use std::collections::HashMap;
use std::io::{self, Seek, SeekFrom, Write};

const UNDEF: u64 = u64::MAX;
/// Group B-tree internal node K and symbol table leaf node K the superblock declares (libhdf5's defaults).
const GROUP_K: usize = 16;
const LEAF_K: usize = 4;
const BTREE_NODE: usize = 24 + 2 * GROUP_K * 8 + (2 * GROUP_K + 1) * 8;
const SNOD: usize = 8 + 2 * LEAF_K * 40;
const CHUNK_K: usize = 32;
const CHUNK_KEY: usize = 24;
const CHUNK_NODE: usize = 24 + 2 * CHUNK_K * (CHUNK_KEY + 8) + CHUNK_KEY;
const OPENEB_CHUNK: usize = 16384;
const OPENEB_INDEX_PERIOD_US: u64 = 2000;
const LIST_CHUNK: usize = 1 << 16;

/// A one-dimensional column (`len` is `Some`) or a scalar of little-endian integers.
pub struct Column<'a> {
    pub size: u8,
    pub signed: bool,
    pub len: Option<u64>,
    pub bytes: Box<dyn Fn(&mut dyn Write) -> io::Result<()> + 'a>,
}

enum Storage<'a> {
    Contiguous(Column<'a>),
    Chunked { len: u64, chunk: u64, elem: u64, addrs: Vec<u64> },
}

struct Dataset<'a> {
    dtype: Vec<u8>,
    storage: Storage<'a>,
    attrs: Vec<(String, String)>,
}

enum Node<'a> {
    Group(Vec<(&'static str, Node<'a>)>, Vec<(String, String)>),
    Data(Dataset<'a>),
}

fn fixed(size: u8, signed: bool) -> Vec<u8> {
    let mut dtype = vec![0x10, (signed as u8) << 3, 0, 0];
    dtype.extend_from_slice(&(size as u32).to_le_bytes());
    dtype.extend_from_slice(&0u16.to_le_bytes());
    dtype.extend_from_slice(&(size as u16 * 8).to_le_bytes());
    dtype
}

fn compound(size: u32, members: &[(&str, u32, u8, bool)]) -> Vec<u8> {
    let mut d = vec![0x16, members.len() as u8, 0, 0];
    d.extend_from_slice(&size.to_le_bytes());
    for &(name, offset, msize, signed) in members {
        let mut n = name.as_bytes().to_vec();
        n.push(0);
        n.resize(n.len().next_multiple_of(8), 0);
        d.extend_from_slice(&n);
        d.extend_from_slice(&offset.to_le_bytes());
        d.extend_from_slice(&[0u8; 28]);
        d.extend_from_slice(&fixed(msize, signed));
    }
    d
}

fn vlen_string() -> Vec<u8> {
    let mut d = vec![0x19, 0x01, 0, 0];
    d.extend_from_slice(&16u32.to_le_bytes());
    d.extend_from_slice(&fixed(1, false));
    d
}

fn column<'a>(c: Column<'a>) -> Node<'a> {
    Node::Data(Dataset { dtype: fixed(c.size, c.signed), storage: Storage::Contiguous(c), attrs: Vec::new() })
}

fn le_column<'a, T: Copy + 'a, const N: usize>(v: &'a [T], f: fn(T) -> [u8; N]) -> Box<dyn Fn(&mut dyn Write) -> io::Result<()> + 'a> {
    Box::new(move |w: &mut dyn Write| {
        let mut buf = Vec::with_capacity(N * 8192);
        for part in v.chunks(8192) {
            buf.clear();
            part.iter().for_each(|&x| buf.extend_from_slice(&f(x)));
            w.write_all(&buf)?;
        }
        Ok(())
    })
}

fn invalid(m: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, m.into())
}

/// Writes the plain layout to `w`; returns the bytes written (the file's size).
#[allow(clippy::too_many_arguments)]
pub fn write_event_list(w: &mut dyn Write, x: &[u16], y: &[u16], t: &[i64], p: &[u8], width: u32, height: u32, header: Option<&[u8]>) -> io::Result<u64> {
    if [y.len(), t.len(), p.len()].iter().any(|&n| n != x.len()) {
        return Err(invalid("event columns of unequal length"));
    }
    let n = Some(x.len() as u64);
    let events = vec![
        ("p", column(Column { size: 1, signed: false, len: n, bytes: le_column(p, |v: u8| [v]) })),
        ("t", column(Column { size: 8, signed: true, len: n, bytes: le_column(t, i64::to_le_bytes) })),
        ("x", column(Column { size: 2, signed: false, len: n, bytes: le_column(x, u16::to_le_bytes) })),
        ("y", column(Column { size: 2, signed: false, len: n, bytes: le_column(y, u16::to_le_bytes) })),
    ];
    let root = list_root(events, width, height, header.map(|h| Column { size: 1, signed: false, len: Some(h.len() as u64), bytes: le_column(h, |v: u8| [v]) }));
    let b = build(root, 96);
    w.write_all(&b.sb)?;
    emit(w, &b)?;
    Ok(b.end)
}

fn scalar<'a>(v: u32) -> Node<'a> {
    column(Column { size: 4, signed: false, len: None, bytes: Box::new(move |w: &mut dyn Write| w.write_all(&v.to_le_bytes())) })
}

fn list_root<'a>(events: Vec<(&'static str, Node<'a>)>, width: u32, height: u32, header: Option<Column<'a>>) -> Node<'a> {
    let mut root = vec![("events", Node::Group(events, Vec::new())), ("height", scalar(height))];
    if let Some(col) = header {
        root.push(("event_vision_sdk", Node::Group(vec![("header", column(col))], Vec::new())));
    }
    root.push(("width", scalar(width)));
    Node::Group(root, Vec::new())
}

struct DataFile<W: Write + Seek> {
    w: W,
    pos: u64,
}

impl<W: Write + Seek> DataFile<W> {
    fn new(mut w: W) -> io::Result<Self> {
        w.write_all(&[0u8; 96])?;
        Ok(Self { w, pos: 96 })
    }

    fn finish(mut self, root: Node<'_>) -> io::Result<(u64, W)> {
        let b = build(root, self.pos);
        emit(&mut self.w, &b)?;
        self.w.seek(SeekFrom::Start(0))?;
        self.w.write_all(&b.sb)?;
        self.w.flush()?;
        Ok((b.end, self.w))
    }
}

struct Chunks {
    elem: usize,
    chunk: usize,
    len: u64,
    buf: Vec<u8>,
    addrs: Vec<u64>,
}

impl Chunks {
    fn new(elem: usize, chunk: usize) -> Self {
        Self { elem, chunk, len: 0, buf: Vec::new(), addrs: Vec::new() }
    }

    fn push<W: Write + Seek>(&mut self, f: &mut DataFile<W>, mut rows: &[u8]) -> io::Result<()> {
        self.len += (rows.len() / self.elem) as u64;
        let cap = self.chunk * self.elem;
        while !rows.is_empty() {
            if self.buf.is_empty() && rows.len() >= cap {
                self.addrs.push(f.pos);
                f.w.write_all(&rows[..cap])?;
                f.pos += cap as u64;
                rows = &rows[cap..];
                continue;
            }
            let take = (cap - self.buf.len()).min(rows.len());
            self.buf.extend_from_slice(&rows[..take]);
            rows = &rows[take..];
            if self.buf.len() == cap {
                self.flush(f)?;
            }
        }
        Ok(())
    }

    fn flush<W: Write + Seek>(&mut self, f: &mut DataFile<W>) -> io::Result<()> {
        if self.buf.is_empty() {
            return Ok(());
        }
        self.buf.resize(self.chunk * self.elem, 0);
        self.addrs.push(f.pos);
        f.w.write_all(&self.buf)?;
        f.pos += self.buf.len() as u64;
        self.buf.clear();
        Ok(())
    }

    fn dataset<'a>(self, dtype: Vec<u8>, attrs: Vec<(String, String)>) -> Node<'a> {
        Node::Data(Dataset { dtype, storage: Storage::Chunked { len: self.len, chunk: self.chunk as u64, elem: self.elem as u64, addrs: self.addrs }, attrs })
    }
}

pub struct EventListWriter<W: Write + Seek> {
    f: DataFile<W>,
    cols: [Chunks; 4],
    width: u32,
    height: u32,
    buf: Vec<u8>,
}

impl<W: Write + Seek> EventListWriter<W> {
    pub fn new(w: W, width: u32, height: u32) -> io::Result<Self> {
        Ok(Self { f: DataFile::new(w)?, cols: [1, 8, 2, 2].map(|e| Chunks::new(e, LIST_CHUNK)), width, height, buf: Vec::new() })
    }

    pub fn push(&mut self, x: &[u16], y: &[u16], t: &[i64], p: &[u8]) -> io::Result<()> {
        if [y.len(), t.len(), p.len()].iter().any(|&n| n != x.len()) {
            return Err(invalid("event columns of unequal length"));
        }
        self.cols[0].push(&mut self.f, p)?;
        self.buf.clear();
        t.iter().for_each(|v| self.buf.extend_from_slice(&v.to_le_bytes()));
        self.cols[1].push(&mut self.f, &self.buf)?;
        for (i, c) in [x, y].into_iter().enumerate() {
            self.buf.clear();
            c.iter().for_each(|v| self.buf.extend_from_slice(&v.to_le_bytes()));
            self.cols[2 + i].push(&mut self.f, &self.buf)?;
        }
        Ok(())
    }

    pub fn finish(mut self, header: Option<&[u8]>) -> io::Result<(u64, W)> {
        for c in &mut self.cols {
            c.flush(&mut self.f)?;
        }
        let [p, t, x, y] = self.cols;
        let events = vec![("p", p.dataset(fixed(1, false), Vec::new())), ("t", t.dataset(fixed(8, true), Vec::new())), ("x", x.dataset(fixed(2, false), Vec::new())), ("y", y.dataset(fixed(2, false), Vec::new()))];
        let root = list_root(events, self.width, self.height, header.map(|h| Column { size: 1, signed: false, len: Some(h.len() as u64), bytes: le_column(h, |v: u8| [v]) }));
        self.f.finish(root)
    }
}

struct IndexRule {
    offset: Option<i64>,
    count: u64,
    id: u64,
    ts: i64,
    last_id: u64,
    last_ts: i64,
    ev: u64,
}

impl IndexRule {
    fn new() -> Self {
        Self { offset: None, count: 0, id: 0, ts: -1, last_id: 0, last_ts: -1, ev: 0 }
    }

    fn push(&mut self, t: &[i64], out: &mut Vec<u8>) -> io::Result<()> {
        for &v in t {
            let offset = *self.offset.get_or_insert(v.wrapping_neg());
            let tt = v.checked_add(offset).filter(|&s| s >= 0).ok_or_else(|| invalid(format!("event {} at t={v} is before the first event (t={}); the OpenEB layout needs no time earlier than the first", self.ev, -offset)))?;
            let pos = tt as u64 / OPENEB_INDEX_PERIOD_US + 1;
            while pos > self.count {
                if self.ev != self.id {
                    (self.last_id, self.last_ts) = (self.id, self.ts);
                }
                out.extend_from_slice(&self.last_id.to_le_bytes());
                out.extend_from_slice(&self.last_ts.to_le_bytes());
                self.count += 1;
                (self.id, self.ts) = (self.ev, tt);
            }
            self.ev += 1;
        }
        Ok(())
    }

    fn finish(&mut self, out: &mut Vec<u8>) {
        if self.count > 0 {
            out.extend_from_slice(&self.id.to_le_bytes());
            out.extend_from_slice(&self.ts.to_le_bytes());
        }
    }
}

pub struct OpenebWriter<W: Write + Seek> {
    f: DataFile<W>,
    cd: Chunks,
    ix: Chunks,
    rule: IndexRule,
    attrs: Vec<(String, String)>,
    buf: Vec<u8>,
}

impl<W: Write + Seek> OpenebWriter<W> {
    pub fn new(w: W, width: u32, height: u32, attrs: &[(String, String)]) -> io::Result<Self> {
        let mut all = vec![("geometry".to_string(), format!("{width}x{height}")), ("version".to_string(), "1.0".to_string())];
        for (k, v) in attrs {
            all.retain(|(a, _)| a != k);
            all.push((k.clone(), v.clone()));
        }
        Ok(Self { f: DataFile::new(w)?, cd: Chunks::new(16, OPENEB_CHUNK), ix: Chunks::new(16, OPENEB_CHUNK), rule: IndexRule::new(), attrs: all, buf: Vec::new() })
    }

    pub fn push(&mut self, x: &[u16], y: &[u16], p: &[u8], t: &[i64]) -> io::Result<()> {
        if [y.len(), t.len(), p.len()].iter().any(|&n| n != x.len()) {
            return Err(invalid("event columns of unequal length"));
        }
        self.buf.clear();
        self.rule.push(t, &mut self.buf)?;
        self.ix.push(&mut self.f, &self.buf)?;
        self.buf.clear();
        for i in 0..x.len() {
            self.buf.extend_from_slice(&x[i].to_le_bytes());
            self.buf.extend_from_slice(&y[i].to_le_bytes());
            self.buf.extend_from_slice(&(p[i] as i16).to_le_bytes());
            self.buf.extend_from_slice(&[0, 0]);
            self.buf.extend_from_slice(&t[i].to_le_bytes());
        }
        self.cd.push(&mut self.f, &self.buf)
    }

    pub fn finish(mut self) -> io::Result<(u64, W)> {
        self.buf.clear();
        self.rule.finish(&mut self.buf);
        self.ix.push(&mut self.f, &self.buf)?;
        self.cd.flush(&mut self.f)?;
        self.ix.flush(&mut self.f)?;
        let cd = compound(16, &[("x", 0, 2, false), ("y", 2, 2, false), ("p", 4, 2, true), ("t", 8, 8, true)]);
        let index = || compound(16, &[("id", 0, 8, false), ("ts", 8, 8, true)]);
        let trig = compound(24, &[("p", 0, 2, true), ("t", 8, 8, true), ("id", 16, 2, true)]);
        let offset = self.rule.offset.map(|o| vec![("offset".to_string(), o.to_string())]).unwrap_or_default();
        let cd_group = vec![("events", self.cd.dataset(cd, Vec::new())), ("indexes", self.ix.dataset(index(), offset))];
        let trig_group = vec![("events", Chunks::new(24, OPENEB_CHUNK).dataset(trig, Vec::new())), ("indexes", Chunks::new(16, OPENEB_CHUNK).dataset(index(), Vec::new()))];
        let root = Node::Group(vec![("CD", Node::Group(cd_group, Vec::new())), ("EXT_TRIGGER", Node::Group(trig_group, Vec::new()))], self.attrs);
        self.f.finish(root)
    }
}

struct Layout<'a> {
    base: u64,
    meta: Vec<u8>,
    /// Where each column's address and its data go: (offset in `meta` of the layout message's address, column).
    data: Vec<(usize, Column<'a>)>,
    heap: u64,
    strings: HashMap<String, u32>,
}

impl<'a> Layout<'a> {
    fn addr(&self) -> u64 {
        self.base + self.meta.len() as u64
    }

    fn block(&mut self, len: usize) -> (u64, usize) {
        let (a, at) = (self.addr(), self.meta.len());
        self.meta.resize(at + len, 0);
        (a, at)
    }

    fn put(&mut self, at: usize, b: &[u8]) {
        self.meta[at..at + b.len()].copy_from_slice(b);
    }

    fn global_heap(&mut self, strings: Vec<String>) {
        if strings.is_empty() {
            return;
        }
        let body: usize = strings.iter().map(|s| 16 + s.len().next_multiple_of(8)).sum();
        let size = (16 + body + 16).next_multiple_of(4096);
        let (addr, at) = self.block(size);
        self.put(at, b"GCOL");
        self.meta[at + 4] = 1;
        self.put(at + 8, &(size as u64).to_le_bytes());
        let mut p = at + 16;
        for (i, s) in strings.into_iter().enumerate() {
            let id = i as u32 + 1;
            self.put(p, &(id as u16).to_le_bytes());
            self.put(p + 2, &1u16.to_le_bytes());
            self.put(p + 8, &(s.len() as u64).to_le_bytes());
            self.put(p + 16, s.as_bytes());
            p += 16 + s.len().next_multiple_of(8);
            self.strings.insert(s, id);
        }
        self.put(p + 8, &((at + size - p) as u64).to_le_bytes());
        self.heap = addr;
    }

    fn attribute(&self, name: &str, value: &str) -> Vec<u8> {
        let dtype = vlen_string();
        let mut d = vec![1u8, 0];
        d.extend_from_slice(&(name.len() as u16 + 1).to_le_bytes());
        d.extend_from_slice(&(dtype.len() as u16).to_le_bytes());
        d.extend_from_slice(&8u16.to_le_bytes());
        let mut n = name.as_bytes().to_vec();
        n.push(0);
        n.resize(n.len().next_multiple_of(8), 0);
        d.extend_from_slice(&n);
        d.extend_from_slice(&dtype);
        d.resize(d.len().next_multiple_of(8), 0);
        d.extend_from_slice(&[1, 0, 0, 0, 0, 0, 0, 0]);
        d.extend_from_slice(&(value.len() as u32).to_le_bytes());
        d.extend_from_slice(&self.heap.to_le_bytes());
        d.extend_from_slice(&self.strings[value].to_le_bytes());
        d
    }

    /// A version-1 object header holding `msgs` (type, body); each body is padded to 8 bytes.
    fn object_header(&mut self, msgs: &[(u16, Vec<u8>)]) -> (u64, Vec<usize>) {
        let size: usize = msgs.iter().map(|(_, b)| 8 + b.len().next_multiple_of(8)).sum();
        let (addr, at) = self.block(16 + size);
        self.meta[at] = 1;
        self.put(at + 2, &(msgs.len() as u16).to_le_bytes());
        self.put(at + 4, &1u32.to_le_bytes());
        self.put(at + 8, &(size as u32).to_le_bytes());
        let mut p = at + 16;
        let mut bodies = Vec::new();
        for (typ, body) in msgs {
            let len = body.len().next_multiple_of(8);
            self.put(p, &typ.to_le_bytes());
            self.put(p + 2, &(len as u16).to_le_bytes());
            self.put(p + 8, body);
            bodies.push(p + 8);
            p += 8 + len;
        }
        (addr, bodies)
    }

    fn chunk_tree(&mut self, addrs: &[u64], chunk: u64, elem: u64) -> u64 {
        let nbytes = (chunk * elem) as u32;
        let end = addrs.len() as u64 * chunk;
        let mut level: Vec<(u64, u64)> = addrs.iter().enumerate().map(|(i, &a)| (i as u64 * chunk, a)).collect();
        let mut depth = 0u8;
        loop {
            let groups: Vec<Vec<(u64, u64)>> = level.chunks(2 * CHUNK_K).map(<[_]>::to_vec).collect();
            let nodes: Vec<(u64, usize)> = groups.iter().map(|_| self.block(CHUNK_NODE)).collect();
            for (g, (entries, &(_, at))) in groups.iter().zip(&nodes).enumerate() {
                self.put(at, b"TREE");
                self.meta[at + 4] = 1;
                self.meta[at + 5] = depth;
                self.put(at + 6, &(entries.len() as u16).to_le_bytes());
                self.put(at + 8, &(if g > 0 { nodes[g - 1].0 } else { UNDEF }).to_le_bytes());
                self.put(at + 16, &nodes.get(g + 1).map_or(UNDEF, |n| n.0).to_le_bytes());
                let mut p = at + 24;
                for &(start, child) in entries {
                    self.put(p, &nbytes.to_le_bytes());
                    self.put(p + 8, &start.to_le_bytes());
                    self.put(p + 24, &child.to_le_bytes());
                    p += CHUNK_KEY + 8;
                }
                match groups.get(g + 1) {
                    Some(next) => {
                        self.put(p, &nbytes.to_le_bytes());
                        self.put(p + 8, &next[0].0.to_le_bytes());
                    }
                    None => {
                        self.put(p + 8, &end.to_le_bytes());
                        self.put(p + 16, &elem.to_le_bytes());
                    }
                }
            }
            if nodes.len() == 1 {
                return nodes[0].0;
            }
            level = groups.iter().zip(&nodes).map(|(e, n)| (e[0].0, n.0)).collect();
            depth += 1;
        }
    }

    /// Returns the node's object header address and, for a group, its B-tree and local heap addresses.
    fn node(&mut self, node: Node<'a>) -> (u64, Option<(u64, u64)>) {
        match node {
            Node::Data(Dataset { dtype, storage: Storage::Contiguous(c), attrs }) => {
                let mut space = vec![1u8, c.len.is_some() as u8, 0, 0, 0, 0, 0, 0];
                if let Some(n) = c.len {
                    space.extend_from_slice(&n.to_le_bytes());
                }
                let fill = vec![2u8, 2, 2, 0];
                let layout = vec![3u8, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
                let mut msgs = vec![(0x01, space), (0x03, dtype), (0x05, fill), (0x08, layout)];
                msgs.extend(attrs.iter().map(|(k, v)| (0x0C, self.attribute(k, v))));
                let (addr, bodies) = self.object_header(&msgs);
                self.data.push((bodies[3] + 2, c));
                (addr, None)
            }
            Node::Data(Dataset { dtype, storage: Storage::Chunked { len, chunk, elem, addrs }, attrs }) => {
                let mut space = vec![1u8, 1, 1, 0, 0, 0, 0, 0];
                space.extend_from_slice(&len.to_le_bytes());
                space.extend_from_slice(&UNDEF.to_le_bytes());
                let fill = vec![2u8, 3, 2, 0];
                let tree = if addrs.is_empty() { UNDEF } else { self.chunk_tree(&addrs, chunk, elem) };
                let mut layout = vec![3u8, 2, 2];
                layout.extend_from_slice(&tree.to_le_bytes());
                layout.extend_from_slice(&(chunk as u32).to_le_bytes());
                layout.extend_from_slice(&(elem as u32).to_le_bytes());
                let mut msgs = vec![(0x01, space), (0x03, dtype), (0x05, fill), (0x08, layout)];
                msgs.extend(attrs.iter().map(|(k, v)| (0x0C, self.attribute(k, v))));
                (self.object_header(&msgs).0, None)
            }
            Node::Group(mut children, attrs) => {
                children.sort_by_key(|c| c.0);
                assert!(children.len() <= 2 * LEAF_K, "a plain-layout group holds at most {} links", 2 * LEAF_K);
                let entries: Vec<(&str, u64, Option<(u64, u64)>)> = children.into_iter().map(|(name, n)| {
                    let (a, g) = self.node(n);
                    (name, a, g)
                }).collect();
                let mut heap = vec![0u8; 8];
                let mut offsets = Vec::new();
                for (name, _, _) in &entries {
                    offsets.push(heap.len() as u64);
                    heap.extend_from_slice(name.as_bytes());
                    heap.push(0);
                    heap.resize(heap.len().next_multiple_of(8), 0);
                }
                let free = heap.len() as u64;
                heap.extend_from_slice(&1u64.to_le_bytes());
                heap.extend_from_slice(&16u64.to_le_bytes());
                let (heap_addr, at) = self.block(32 + heap.len());
                self.put(at, b"HEAP");
                self.put(at + 8, &(heap.len() as u64).to_le_bytes());
                self.put(at + 16, &free.to_le_bytes());
                self.put(at + 24, &(heap_addr + 32).to_le_bytes());
                self.put(at + 32, &heap);
                let (snod, at) = self.block(SNOD);
                self.put(at, b"SNOD");
                self.meta[at + 4] = 1;
                self.put(at + 6, &(entries.len() as u16).to_le_bytes());
                for (i, ((_, oh, g), off)) in entries.iter().zip(&offsets).enumerate() {
                    let e = at + 8 + 40 * i;
                    self.put(e, &off.to_le_bytes());
                    self.put(e + 8, &oh.to_le_bytes());
                    if let Some((bt, hp)) = g {
                        self.put(e + 16, &1u32.to_le_bytes());
                        self.put(e + 24, &bt.to_le_bytes());
                        self.put(e + 32, &hp.to_le_bytes());
                    }
                }
                let (btree, at) = self.block(BTREE_NODE);
                self.put(at, b"TREE");
                self.put(at + 6, &1u16.to_le_bytes());
                self.put(at + 8, &UNDEF.to_le_bytes());
                self.put(at + 16, &UNDEF.to_le_bytes());
                self.put(at + 32, &snod.to_le_bytes());
                self.put(at + 40, &offsets.last().copied().unwrap_or(0).to_le_bytes());
                let mut symtab = btree.to_le_bytes().to_vec();
                symtab.extend_from_slice(&heap_addr.to_le_bytes());
                let mut msgs = vec![(0x11, symtab)];
                msgs.extend(attrs.iter().map(|(k, v)| (0x0C, self.attribute(k, v))));
                msgs.push((0x00, vec![0; 8]));
                let (addr, _) = self.object_header(&msgs);
                (addr, Some((btree, heap_addr)))
            }
        }
    }
}

fn attr_strings(node: &Node<'_>, out: &mut Vec<String>) {
    let attrs = match node {
        Node::Group(children, attrs) => {
            children.iter().for_each(|(_, c)| attr_strings(c, out));
            attrs
        }
        Node::Data(d) => &d.attrs,
    };
    for (_, v) in attrs {
        if !out.contains(v) {
            out.push(v.clone());
        }
    }
}

struct Built<'a> {
    sb: [u8; 96],
    l: Layout<'a>,
    sizes: Vec<(u64, u64)>,
    end: u64,
}

fn build(root: Node<'_>, base: u64) -> Built<'_> {
    let mut l = Layout { base, meta: Vec::new(), data: Vec::new(), heap: UNDEF, strings: HashMap::new() };
    let mut strings = Vec::new();
    attr_strings(&root, &mut strings);
    l.global_heap(strings);
    let (root_addr, groups) = l.node(root);
    let (root_btree, root_heap) = groups.expect("the root is a group");
    let mut end = l.addr().next_multiple_of(8);
    let mut sizes = Vec::new();
    for i in 0..l.data.len() {
        let c = &l.data[i].1;
        let size = c.len.unwrap_or(1) * c.size as u64;
        let at = l.data[i].0;
        l.put(at, &(if size == 0 { UNDEF } else { end }).to_le_bytes());
        l.put(at + 8, &size.to_le_bytes());
        sizes.push((end, size));
        end = (end + size).next_multiple_of(8);
    }
    let mut sb = [0u8; 96];
    sb[..8].copy_from_slice(b"\x89HDF\r\n\x1a\n");
    sb[13] = 8;
    sb[14] = 8;
    sb[16..18].copy_from_slice(&(LEAF_K as u16).to_le_bytes());
    sb[18..20].copy_from_slice(&(GROUP_K as u16).to_le_bytes());
    sb[32..40].copy_from_slice(&UNDEF.to_le_bytes());
    sb[40..48].copy_from_slice(&end.to_le_bytes());
    sb[48..56].copy_from_slice(&UNDEF.to_le_bytes());
    sb[64..72].copy_from_slice(&root_addr.to_le_bytes());
    sb[72..76].copy_from_slice(&1u32.to_le_bytes());
    sb[80..88].copy_from_slice(&root_btree.to_le_bytes());
    sb[88..96].copy_from_slice(&root_heap.to_le_bytes());
    Built { sb, l, sizes, end }
}

fn emit(w: &mut dyn Write, b: &Built<'_>) -> io::Result<()> {
    w.write_all(&b.l.meta)?;
    let mut at = b.l.addr();
    for ((start, size), (_, c)) in b.sizes.iter().zip(&b.l.data) {
        if *size == 0 {
            continue;
        }
        w.write_all(&vec![0u8; (start - at) as usize])?;
        (c.bytes)(w)?;
        at = start + size;
    }
    w.write_all(&vec![0u8; (b.end - at) as usize])?;
    Ok(())
}
