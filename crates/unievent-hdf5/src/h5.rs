//! A minimal reader for the classic HDF5 layout that libhdf5 writes by default (and Prophesee's tools use):
//! superblock version 0 or 1, symbol-table groups (local heap + version-1 B-tree), version-1 object headers,
//! chunked datasets (layout version 3) indexed by a version-1 B-tree, global heap for variable-length strings.
//! Format: HDF5 File Format Specification Version 3.0 (The HDF Group, public). Anything else (superblock 2+,
//! new-style groups, layout version 4, fractal heaps) is refused with `Unsupported`, never guessed.
//! Every address and length is range-checked against the file size.

use std::collections::HashSet;
use std::io::{self, Read, Seek, SeekFrom};

#[derive(Debug)]
pub enum H5Error {
    Io(io::Error),
    NotHdf5,
    Unsupported(String),
    Corrupt(String),
    NotFound(String),
}

impl std::fmt::Display for H5Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            H5Error::Io(e) => write!(f, "i/o: {e}"),
            H5Error::NotHdf5 => write!(f, "not an HDF5 file"),
            H5Error::Unsupported(s) => write!(f, "unsupported HDF5 feature: {s}"),
            H5Error::Corrupt(s) => write!(f, "corrupt HDF5: {s}"),
            H5Error::NotFound(s) => write!(f, "not found: {s}"),
        }
    }
}
impl std::error::Error for H5Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            H5Error::Io(e) => Some(e),
            _ => None,
        }
    }
}
pub fn declared_eof(head: &[u8]) -> Option<u64> {
    if head.get(..8)? != b"\x89HDF\r\n\x1a\n" || *head.get(13)? != 8 {
        return None;
    }
    let o = match *head.get(8)? {
        0 => 40,
        1 => 44,
        _ => return None,
    };
    let eof = u64::from_le_bytes(head.get(o..o + 8)?.try_into().ok()?);
    (eof != u64::MAX).then_some(eof)
}

impl From<io::Error> for H5Error {
    fn from(e: io::Error) -> Self {
        H5Error::Io(e)
    }
}

type Res<T> = Result<T, H5Error>;

fn bad<T>(s: impl Into<String>)  -> Res<T> {
    Err(H5Error::Corrupt(s.into()))
}

const UNDEF: u64 = u64::MAX;
/// Largest single metadata read.
const MAX_META: usize = 1 << 26;

/// Byte `p` of a metadata block, or `Corrupt` when the block is shorter.
fn byte(b: &[u8], p: usize) -> Res<u8> {
    b.get(p).copied().ok_or_else(|| H5Error::Corrupt(format!("read of byte {p} outside a {}-byte block", b.len())))
}

/// A length or offset read from the file, as `usize`: refused when the target cannot hold it (32-bit), never truncated.
pub fn to_len(v: u64) -> Res<usize> {
    usize::try_from(v).map_err(|_| H5Error::Corrupt(format!("length {v} past this target's address space")))
}

/// `addr + n`, refused past u64 (a corrupt address near the end of the address space).
fn after(addr: u64, n: u64) -> Res<u64> {
    addr.checked_add(n).ok_or_else(|| H5Error::Corrupt(format!("address {addr:#x} + {n} past u64")))
}

fn le(b: &[u8], p: usize, n: usize)  -> Res<u64> {
    let s = p.checked_add(n).and_then(|e| b.get(p..e)).ok_or_else(|| H5Error::Corrupt(format!("read of {n} bytes at {p} outside a {}-byte block", b.len())))?;
    Ok(s.iter().rev().fold(0u64, |a, &x| a << 8 | x as u64))
}

pub struct Source<R: Read + Seek> {
    r: R,
    pub size: u64,
}

impl<R: Read + Seek> Source<R> {
    pub fn new(mut r: R) -> R2<Self> {
        let size = r.seek(SeekFrom::End(0))?;
        Ok(Self { r, size })
    }
    pub fn at(&mut self, addr: u64, len: usize)  -> Res<Vec<u8>> {
        let mut v = Vec::new();
        self.at_into(addr, len, &mut v)?;
        Ok(v)
    }
    /// Reads into reusable storage, with the same bounds checks as `at`.
    pub fn at_into(&mut self, addr: u64, len: usize, v: &mut Vec<u8>) -> Res<()> {
        if len > MAX_META.max(1 << 30) || addr == UNDEF || addr.checked_add(len as u64).map_or(true, |e| e > self.size) {
            return bad(format!("read of {len} bytes at {addr:#x} outside the {}-byte file", self.size));
        }
        self.r.seek(SeekFrom::Start(addr))?;
        v.resize(len, 0);
        self.r.read_exact(v)?;
        Ok(())
    }
    pub fn meta(&mut self, addr: u64, len: usize)  -> Res<Vec<u8>> {
        if len > MAX_META {
            return bad(format!("metadata block of {len} bytes"));
        }
        self.at(addr, len)
    }
}
type R2<T> = Result<T, io::Error>;

/// Version-1 B-tree walk guards. A well-formed tree references each node once and each child sits one level below
/// its parent, so a second reference (a cycle or a shared subtree), a level mismatch, or more than `cap` nodes is
/// `Corrupt`. The stack only holds nodes not yet seen, so it never exceeds `cap` entries.
fn push_node(seen: &mut HashSet<u64>, stack: &mut Vec<(u64, Option<u8>)>, child: u64, level: u8, cap: usize) -> Res<()> {
    if !seen.insert(child) {
        return bad(format!("B-tree node {child:#x} referenced twice (cycle or shared subtree)"));
    }
    if seen.len() > cap {
        return bad(format!("B-tree has more than {cap} nodes"));
    }
    stack.push((child, Some(level - 1)));
    Ok(())
}

fn check_level(n: u64, level: u8, want: Option<u8>) -> Res<()> {
    match want {
        Some(w) if w != level => bad(format!("B-tree node {n:#x} has level {level}; its parent expects {w}")),
        _ => Ok(()),
    }
}

/// One header message.
pub fn extent(msgs: &[Msg]) -> Res<u64> {
    let ds = msgs.iter().find(|m| m.typ == MSG_DATASPACE).map(|m| &m.data[..]).ok_or_else(|| H5Error::Corrupt("dataset without dataspace".into()))?;
    match (byte(ds, 0)?, byte(ds, 1)?) {
        (1, 1) => le(ds, 8, 8),
        (2, 1) => le(ds, 4, 8),
        (v, r) => Err(H5Error::Unsupported(format!("dataspace version {v} rank {r}"))),
    }
}

pub struct Msg {
    pub typ: u16,
    pub data: Vec<u8>,
}

pub const MSG_DATASPACE: u16 = 0x01;
pub const MSG_DATATYPE: u16 = 0x03;
pub const MSG_LAYOUT: u16 = 0x08;
pub const MSG_FILTERS: u16 = 0x0B;
pub const MSG_ATTRIBUTE: u16 = 0x0C;
pub const MSG_SYMTAB: u16 = 0x11;

pub struct File<R: Read + Seek> {
    pub src: Source<R>,
    pub root: u64,
    pub k_leaf: u16,
    /// The end of file the superblock declares, when the file is shorter (a cut file).
    pub cut: Option<u64>,
    /// Chunk B-tree nodes of a cut file that lie past its end: their chunks are not indexed.
    pub nodes_past_end: u64,
}

impl<R: Read + Seek> File<R> {
    pub fn open(r: R)  -> Res<Self> {
        let mut src = Source::new(r)?;
        if src.size < 100 {
            return Err(H5Error::NotHdf5);
        }
        let sb = src.at(0, 100)?;
        if &sb[0..8] != b"\x89HDF\r\n\x1a\n" {
            return Err(H5Error::NotHdf5);
        }
        let ver = sb[8];
        if ver > 1 {
            return Err(H5Error::Unsupported(format!("superblock version {ver} (only 0 and 1)")));
        }
        if sb[13] != 8 || sb[14] != 8 {
            return Err(H5Error::Unsupported(format!("offset/length sizes {}/{} (only 8/8)", sb[13], sb[14])));
        }
        let k_leaf = le(&sb, 16, 2)? as u16;
        // v0: base(8) freespace(8) eof(8) driver(8) at 24; v1 adds indexed-storage K (4 bytes) after flags
        let o = if ver == 0 { 24 } else { 28 };
        if le(&sb, o, 8)? != 0 {
            return Err(H5Error::Unsupported("nonzero base address".into()));
        }
        // root symbol table entry: name offset(8), object header address(8), ...
        let root = le(&sb, o + 32 + 8, 8)?;
        let cut = declared_eof(&sb).filter(|&eof| eof > src.size);
        Ok(Self { src, root, k_leaf, cut, nodes_past_end: 0 })
    }

    /// All messages of the object header at `addr`, following continuation messages.
    pub fn header(&mut self, addr: u64)  -> Res<Vec<Msg>> {
        let h = self.src.meta(addr, 16)?;
        if h[0] != 1 {
            return Err(H5Error::Unsupported(format!("object header version {}", h[0])));
        }
        let (nmsg, size) = (le(&h, 2, 2)? as usize, le(&h, 8, 4)? as usize);
        let mut blocks = vec![(after(addr, 16)?, size)];
        let mut msgs = Vec::new();
        let mut bi = 0;
        while bi < blocks.len() {
            let (a, len) = blocks[bi];
            bi += 1;
            if blocks.len() > 4096 {
                return bad("too many header continuation blocks");
            }
            let b = self.src.meta(a, len)?;
            let mut p = 0;
            while p + 8 <= b.len() && msgs.len() < nmsg.max(1) * 4 + 64 {
                let (typ, sz) = (le(&b, p, 2)? as u16, le(&b, p + 2, 2)? as usize);
                let end = p + 8 + sz;
                if end > b.len() {
                    return bad("header message runs past its block");
                }
                let data = b[p + 8..end].to_vec();
                if typ == 0x10 {
                    blocks.push((le(&data, 0, 8)?, to_len(le(&data, 8, 8)?)?));
                } else if typ != 0 {
                    msgs.push(Msg { typ, data });
                }
                p = end;
            }
        }
        Ok(msgs)
    }

    /// Looks `name` up in the symbol-table group whose header messages are `group`.
    pub fn child(&mut self, group: &[Msg], name: &str)  -> Res<u64> {
        let st = group.iter().find(|m| m.typ == MSG_SYMTAB).ok_or_else(|| H5Error::Unsupported("group without a symbol table (new-style group?)".into()))?;
        let (btree, heap) = (le(&st.data, 0, 8)?, le(&st.data, 8, 8)?);
        let hh = self.src.meta(heap, 32)?;
        if &hh[0..4] != b"HEAP" {
            return bad("local heap signature");
        }
        let (hsize, haddr) = (to_len(le(&hh, 8, 8)?)?, le(&hh, 24, 8)?);
        let heap_data = self.src.meta(haddr, hsize)?;
        let mut seen = HashSet::from([btree]);
        let mut stack = vec![(btree, None)];
        while let Some((n, want)) = stack.pop() {
            let hd = self.src.meta(n, 24)?;
            if &hd[0..4] != b"TREE" || hd[4] != 0 {
                return bad("group B-tree node signature or type");
            }
            let (level, used) = (hd[5], le(&hd, 6, 2)? as usize);
            check_level(n, level, want)?;
            let body = self.src.meta(after(n, 24)?, 8 + used * 16)?;
            for i in 0..used {
                let child = le(&body, 8 + i * 16, 8)?;
                if level > 0 {
                    push_node(&mut seen, &mut stack, child, level, 1 << 16)?;
                    continue;
                }
                let sn = self.src.meta(child, 8)?;
                if &sn[0..4] != b"SNOD" {
                    return bad("symbol node signature");
                }
                let cnt = le(&sn, 6, 2)? as usize;
                let ents = self.src.meta(after(child, 8)?, cnt * 40)?;
                for e in 0..cnt {
                    let off = le(&ents, e * 40, 8)?;
                    let nm = usize::try_from(off).ok().and_then(|o| heap_data.get(o..)).ok_or_else(|| H5Error::Corrupt("link name offset".into()))?;
                    let nm = &nm[..nm.iter().position(|&c| c == 0).unwrap_or(nm.len())];
                    if nm == name.as_bytes() {
                        return le(&ents, e * 40 + 8, 8);
                    }
                }
            }
        }
        Err(H5Error::NotFound(name.into()))
    }

    /// Object header address of a `/`-separated path.
    pub fn resolve(&mut self, path: &str)  -> Res<u64> {
        let mut addr = self.root;
        for part in path.split('/').filter(|s| !s.is_empty()) {
            let msgs = self.header(addr)?;
            addr = self.child(&msgs, part)?;
        }
        Ok(addr)
    }

    /// Decoded string attributes (fixed-length and variable-length strings) of an object.
    pub fn string_attrs(&mut self, msgs: &[Msg])  -> Res<Vec<(String, String)>> {
        let mut out = Vec::new();
        for m in msgs.iter().filter(|m| m.typ == MSG_ATTRIBUTE) {
            if let Some(kv) = self.string_attr(&m.data)? {
                out.push(kv);
            }
        }
        Ok(out)
    }

    fn string_attr(&mut self, d: &[u8])  -> Res<Option<(String, String)>> {
        let ver = *d.first().ok_or_else(|| H5Error::Corrupt("empty attribute".into()))?;
        let pad = |n: usize| if ver == 1 { (n + 7) & !7 } else { n };
        let (hdr, nsz, tsz, ssz) = match ver {
            1 | 2 => (8, le(d, 2, 2)? as usize, le(d, 4, 2)? as usize, le(d, 6, 2)? as usize),
            3 => (9, le(d, 2, 2)? as usize, le(d, 4, 2)? as usize, le(d, 6, 2)? as usize),
            _ => return Ok(None),
        };
        let name = d.get(hdr..hdr + nsz).ok_or_else(|| H5Error::Corrupt("attribute name".into()))?;
        let name = String::from_utf8_lossy(&name[..name.iter().position(|&c| c == 0).unwrap_or(nsz)]).into_owned();
        let tp = hdr + pad(nsz);
        let dt = d.get(tp..tp + tsz).ok_or_else(|| H5Error::Corrupt("attribute datatype".into()))?;
        let data = tp + pad(tsz) + pad(ssz);
        let (class, size) = (byte(dt, 0)? & 0x0F, le(dt, 4, 4)? as usize);
        let val = d.get(data..).unwrap_or(&[]);
        match class {
            3 => {
                let v = &val[..size.min(val.len())];
                Ok(Some((name, String::from_utf8_lossy(&v[..v.iter().position(|&c| c == 0).unwrap_or(v.len())]).into_owned())))
            }
            9 if val.len() >= 16 => {
                // variable-length: length(4), global heap collection address(8), object index(4)
                let (len, coll, idx) = (le(val, 0, 4)? as usize, le(val, 4, 8)?, le(val, 12, 4)? as u16);
                let s = self.global_heap_object(coll, idx, len)?;
                Ok(Some((name, String::from_utf8_lossy(&s).into_owned())))
            }
            _ => Ok(None),
        }
    }

    fn global_heap_object(&mut self, coll: u64, idx: u16, len: usize)  -> Res<Vec<u8>> {
        let h = self.src.meta(coll, 16)?;
        if &h[0..4] != b"GCOL" {
            return bad("global heap signature");
        }
        let total = to_len(le(&h, 8, 8)?)?;
        let b = self.src.meta(coll, total.max(16))?;
        let mut p = 16usize;
        while p + 16 <= b.len() {
            let (i, sz) = (le(&b, p, 2)? as u16, le(&b, p + 8, 8)?);
            if i == 0 {
                break;
            }
            // an object must fit in its collection; this also keeps the step below from overflowing
            if sz > (b.len() - p - 16) as u64 {
                return bad(format!("global heap object {i} of {sz} bytes overruns its {}-byte collection", b.len()));
            }
            let sz = sz as usize;
            if i == idx {
                return Ok(b[p + 16..p + 16 + len.min(sz)].to_vec());
            }
            p += 16 + ((sz + 7) & !7);
        }
        Err(H5Error::NotFound(format!("global heap object {idx}")))
    }
}

/// What the reader needs to know about a chunked dataset.
pub struct ChunkedDataset {
    /// Current length of dimension 0.
    pub len: u64,
    pub rank: usize,
    /// Chunk shape (elements) of dimension 0 and the element size in bytes.
    pub chunk_elems: u64,
    pub elem_size: u64,
    pub filters: Vec<u16>,
    pub chunks: Vec<ChunkRef>,
    pub compound: bool,
    /// Members of a compound element type, in declaration order (empty otherwise).
    pub members: Vec<Member>,
}

/// One member of a compound datatype; its own type must be a fixed-point integer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Member {
    pub name: String,
    pub offset: u64,
    pub size: u64,
    pub signed: bool,
    pub big_endian: bool,
}

/// Members of a compound datatype message (HDF5 File Format Specification 3.0, datatype message, versions 1 to 3).
/// A member of any class other than fixed-point is `Unsupported`.
pub fn compound_members(dt: &[u8]) -> Res<Vec<Member>> {
    let (class, ver) = (byte(dt, 0)? & 0x0F, byte(dt, 0)? >> 4);
    if class != 6 {
        return bad("not a compound datatype");
    }
    let n = le(dt, 1, 2)? as usize;
    let size = le(dt, 4, 4)?;
    let mut p = 8usize;
    let mut out = Vec::with_capacity(n.min(64));
    for _ in 0..n {
        let rest = dt.get(p..).ok_or_else(|| H5Error::Corrupt("compound member past the message".into()))?;
        let nl = rest.iter().position(|&c| c == 0).ok_or_else(|| H5Error::Corrupt("compound member name not terminated".into()))?;
        let name = String::from_utf8_lossy(&rest[..nl]).into_owned();
        let offset;
        match ver {
            1 | 2 => {
                p += (nl + 1 + 7) & !7;
                offset = le(dt, p, 4)?;
                p += 4;
                if ver == 1 {
                    p += 1 + 3 + 4 + 4 + 16; // dimensionality, reserved, permutation, reserved, dimension sizes
                }
            }
            3 => {
                p += nl + 1;
                let w = (1..4).find(|&w| size < 1u64 << (8 * w)).unwrap_or(4);
                offset = le(dt, p, w)?;
                p += w;
            }
            v => return Err(H5Error::Unsupported(format!("compound datatype version {v}"))),
        }
        // the member's type: an embedded datatype message, fixed-point only (header 8 + bit offset 2 + precision 2)
        let mclass = byte(dt, p)? & 0x0F;
        if mclass != 0 {
            return Err(H5Error::Unsupported(format!("compound member '{name}' of datatype class {mclass}")));
        }
        let bits = byte(dt, p + 1)?;
        let msize = le(dt, p + 4, 4)?;
        out.push(Member { name, offset, size: msize, signed: bits & 0x08 != 0, big_endian: bits & 0x01 != 0 });
        p += 12;
    }
    Ok(out)
}

#[derive(Clone, Copy, Debug)]
pub struct ChunkRef {
    /// First element (dimension 0) covered by the chunk.
    pub start: u64,
    pub addr: u64,
    pub size: u32,
    pub filter_mask: u32,
}

impl<R: Read + Seek> File<R> {
    pub fn chunked_dataset(&mut self, msgs: &[Msg])  -> Res<ChunkedDataset> {
        let find = |t: u16| msgs.iter().find(|m| m.typ == t).map(|m| &m.data[..]);
        let ds = find(MSG_DATASPACE).ok_or_else(|| H5Error::Corrupt("dataset without dataspace".into()))?;
        let (rank, len) = match ds.first() {
            Some(&v @ (1 | 2)) => {
                let rank = byte(ds, 1)? as usize;
                (rank, if rank > 0 { le(ds, if v == 1 { 8 } else { 4 }, 8)? } else { 0 })
            }
            v => return Err(H5Error::Unsupported(format!("dataspace version {v:?}"))),
        };
        if rank != 1 {
            return Err(H5Error::Unsupported(format!("dataset rank {rank} (events are 1-D)")));
        }
        let dt = find(MSG_DATATYPE).ok_or_else(|| H5Error::Corrupt("dataset without datatype".into()))?;
        let (class, elem_size) = (byte(dt, 0)? & 0x0F, le(dt, 4, 4)?);
        let members = if class == 6 { compound_members(dt)? } else { Vec::new() };
        let ly = find(MSG_LAYOUT).ok_or_else(|| H5Error::Corrupt("dataset without layout".into()))?;
        if ly.first() != Some(&3) || ly.get(1) != Some(&2) {
            return Err(H5Error::Unsupported(format!("layout version/class {:?}/{:?} (only version 3, chunked)", ly.first(), ly.get(1))));
        }
        let dim = byte(ly, 2)? as usize; // rank + 1
        let btree = le(ly, 3, 8)?;
        let chunk_elems = le(ly, 11, 4)?;
        if dim != rank + 1 || le(ly, 11 + 4 * rank, 4)? != elem_size || chunk_elems == 0 {
            return bad("layout message disagrees with the dataspace/datatype");
        }
        let mut filters = Vec::new();
        if let Some(f) = find(MSG_FILTERS) {
            let (ver, n) = (byte(f, 0)?, byte(f, 1)? as usize);
            let mut p = if ver == 1 { 8 } else { 2 };
            for _ in 0..n {
                let id = le(f, p, 2)? as u16;
                let (nlen, nclient);
                if ver == 1 {
                    nlen = le(f, p + 2, 2)? as usize;
                    nclient = le(f, p + 6, 2)? as usize;
                    p += 8 + ((nlen + 7) & !7) + nclient * 4 + if nclient % 2 == 1 { 4 } else { 0 };
                } else {
                    let has_name = id >= 256;
                    nlen = if has_name { le(f, p + 2, 2)? as usize } else { 0 };
                    let q = p + 2 + if has_name { 2 } else { 0 };
                    nclient = le(f, q + 2, 2)? as usize;
                    p = q + 4 + nlen + nclient * 4;
                }
                filters.push(id);
            }
        }
        let mut chunks = Vec::new();
        if btree != UNDEF {
            self.collect_chunks(btree, rank + 1, &mut chunks)?;
        }
        chunks.sort_by_key(|c| c.start);
        Ok(ChunkedDataset { len, rank, chunk_elems, elem_size, filters, chunks, compound: class == 6, members })
    }

    fn collect_chunks(&mut self, root: u64, dim: usize, out: &mut Vec<ChunkRef>)  -> Res<()> {
        let key_len = 8 + 8 * dim;
        // every chunk entry of a well-formed tree occupies its own key_len + 8 bytes of the file
        let max_chunks = usize::try_from(self.src.size / (key_len as u64 + 8)).unwrap_or(usize::MAX);
        let mut seen = HashSet::from([root]);
        let mut stack = vec![(root, None)];
        while let Some((n, want)) = stack.pop() {
            if self.cut.is_some() && after(n, 24)? > self.src.size {
                self.nodes_past_end += 1;
                continue;
            }
            let hd = self.src.meta(n, 24)?;
            if &hd[0..4] != b"TREE" || hd[4] != 1 {
                return bad("chunk B-tree node signature or type");
            }
            let (level, used) = (hd[5], le(&hd, 6, 2)? as usize);
            check_level(n, level, want)?;
            let body_len = used * (key_len + 8) + key_len;
            if self.cut.is_some() && after(after(n, 24)?, body_len as u64)? > self.src.size {
                self.nodes_past_end += 1;
                continue;
            }
            let body = self.src.meta(after(n, 24)?, body_len)?;
            for i in 0..used {
                let k = i * (key_len + 8);
                let child = le(&body, k + key_len, 8)?;
                if level > 0 {
                    push_node(&mut seen, &mut stack, child, level, 1 << 20)?;
                } else {
                    if out.len() >= max_chunks {
                        return bad("more chunk entries than the file can hold");
                    }
                    out.push(ChunkRef { start: le(&body, k + 8, 8)?, addr: child, size: le(&body, k, 4)? as u32, filter_mask: le(&body, k + 4, 4)? as u32 });
                }
            }
        }
        Ok(())
    }
}

/// A one-dimensional or scalar dataset of fixed-point integers, read whole.
pub struct Plain {
    /// `None` for a scalar.
    pub len: Option<u64>,
    pub size: u64,
    pub signed: bool,
    pub big_endian: bool,
    pub bytes: Vec<u8>,
}

impl<R: Read + Seek> File<R> {
    /// The links of a symbol-table group, in name order, with their object header addresses.
    pub fn links(&mut self, group: &[Msg]) -> Res<Vec<(String, u64)>> {
        let st = group.iter().find(|m| m.typ == MSG_SYMTAB).ok_or_else(|| H5Error::Unsupported("group without a symbol table (new-style group?)".into()))?;
        let (btree, heap) = (le(&st.data, 0, 8)?, le(&st.data, 8, 8)?);
        let hh = self.src.meta(heap, 32)?;
        if &hh[0..4] != b"HEAP" {
            return bad("local heap signature");
        }
        let heap_data = self.src.meta(le(&hh, 24, 8)?, to_len(le(&hh, 8, 8)?)?)?;
        let mut out = Vec::new();
        let mut seen = HashSet::from([btree]);
        let mut stack = vec![(btree, None)];
        while let Some((n, want)) = stack.pop() {
            let hd = self.src.meta(n, 24)?;
            if &hd[0..4] != b"TREE" || hd[4] != 0 {
                return bad("group B-tree node signature or type");
            }
            let (level, used) = (hd[5], le(&hd, 6, 2)? as usize);
            check_level(n, level, want)?;
            let body = self.src.meta(after(n, 24)?, 8 + used * 16)?;
            for i in 0..used {
                let child = le(&body, 8 + i * 16, 8)?;
                if level > 0 {
                    push_node(&mut seen, &mut stack, child, level, 1 << 16)?;
                    continue;
                }
                let sn = self.src.meta(child, 8)?;
                if &sn[0..4] != b"SNOD" {
                    return bad("symbol node signature");
                }
                let cnt = le(&sn, 6, 2)? as usize;
                let ents = self.src.meta(after(child, 8)?, cnt * 40)?;
                for e in 0..cnt {
                    let nm = usize::try_from(le(&ents, e * 40, 8)?).ok().and_then(|o| heap_data.get(o..)).ok_or_else(|| H5Error::Corrupt("link name offset".into()))?;
                    let nm = &nm[..nm.iter().position(|&c| c == 0).unwrap_or(nm.len())];
                    out.push((String::from_utf8_lossy(nm).into_owned(), le(&ents, e * 40 + 8, 8)?));
                }
            }
        }
        out.sort();
        Ok(out)
    }

    /// Every link under the root, depth first in name order (each group before its links), as libhdf5's
    /// `H5Lvisit` lists them; at most `cap`.
    pub fn visit(&mut self, cap: usize) -> Res<Vec<String>> {
        let mut out = Vec::new();
        let mut stack = vec![(String::new(), self.root)];
        let mut groups = HashSet::new();
        while let Some((path, addr)) = stack.pop() {
            if !groups.insert(addr) {
                return bad(format!("group {path:?} is linked twice (a cycle)"));
            }
            let msgs = self.header(addr)?;
            let mut below = Vec::new();
            for (name, child) in self.links(&msgs)? {
                let p = if path.is_empty() { name } else { format!("{path}/{name}") };
                below.push((p, child));
            }
            for (p, child) in below.into_iter().rev() {
                if self.header(child)?.iter().any(|m| m.typ == MSG_SYMTAB) {
                    stack.push((p.clone(), child));
                }
                out.push(p);
            }
            if out.len() > cap {
                return bad(format!("more than {cap} links"));
            }
        }
        let mut ordered = out;
        ordered.sort_by(|a, b| a.split('/').cmp(b.split('/')));
        Ok(ordered)
    }

    /// A dataset of fixed-point integers with no filter: contiguous, compact or chunked, rank 0 or 1.
    pub fn plain(&mut self, path: &str, max_bytes: u64) -> Res<Plain> {
        let addr = self.resolve(path)?;
        let msgs = self.header(addr)?;
        let find = |t: u16| msgs.iter().find(|m| m.typ == t).map(|m| &m.data[..]);
        let ds = find(MSG_DATASPACE).ok_or_else(|| H5Error::Corrupt(format!("{path}: no dataspace")))?;
        let (ver, rank) = (byte(ds, 0)?, byte(ds, 1)? as usize);
        let len = match (ver, rank) {
            (1 | 2, 0) => None,
            (1, 1) => Some(le(ds, 8, 8)?),
            (2, 1) => Some(le(ds, 4, 8)?),
            _ => return Err(H5Error::Unsupported(format!("{path}: dataspace version {ver} rank {rank}"))),
        };
        let dt = find(MSG_DATATYPE).ok_or_else(|| H5Error::Corrupt(format!("{path}: no datatype")))?;
        if byte(dt, 0)? & 0x0F != 0 {
            return Err(H5Error::Unsupported(format!("{path}: datatype class {} (only fixed-point integers)", byte(dt, 0)? & 0x0F)));
        }
        let (bits, size) = (byte(dt, 1)?, le(dt, 4, 4)?);
        if !matches!(size, 1 | 2 | 4 | 8) || le(dt, 8, 2)? != 0 || le(dt, 10, 2)? != size * 8 {
            return Err(H5Error::Unsupported(format!("{path}: {size}-byte integer with a bit offset or partial precision")));
        }
        let total = len.unwrap_or(1).checked_mul(size).filter(|&n| n <= max_bytes).ok_or_else(|| H5Error::Corrupt(format!("{path}: more than {max_bytes} bytes")))?;
        let ly = find(MSG_LAYOUT).ok_or_else(|| H5Error::Corrupt(format!("{path}: no layout")))?;
        if find(MSG_FILTERS).is_some() {
            return Err(H5Error::Unsupported(format!("{path}: a filtered dataset")));
        }
        let bytes = match (ly.first(), ly.get(1)) {
            (Some(3), Some(1)) => {
                let (at, stored) = (le(ly, 2, 8)?, le(ly, 10, 8)?);
                if at == UNDEF && total == 0 {
                    Vec::new()
                } else if stored != total {
                    return bad(format!("{path}: {stored} bytes stored for {total}"));
                } else {
                    self.src.at(at, to_len(total)?)?
                }
            }
            (Some(3), Some(0)) => {
                let n = le(ly, 2, 2)?;
                if n != total {
                    return bad(format!("{path}: compact data of {n} bytes for {total}"));
                }
                ly.get(4..4 + n as usize).ok_or_else(|| H5Error::Corrupt(format!("{path}: compact data past its message")))?.to_vec()
            }
            (Some(3), Some(2)) if len.is_some() => {
                let c = self.chunked_dataset(&msgs)?;
                let mut v = vec![0u8; to_len(total)?];
                let mut covered = 0u64;
                for ch in &c.chunks {
                    let from = ch.start.checked_mul(size).filter(|&b| b < total).ok_or_else(|| H5Error::Corrupt(format!("{path}: chunk outside the dataset")))?;
                    let n = (c.chunk_elems * size).min(total - from);
                    let data = self.src.at(ch.addr, to_len(n)?)?;
                    v[to_len(from)?..to_len(from + n)?].copy_from_slice(&data);
                    covered += n;
                }
                if covered != total {
                    return bad(format!("{path}: chunks cover {covered} of {total} bytes"));
                }
                v
            }
            (v, c) => return Err(H5Error::Unsupported(format!("{path}: layout version/class {v:?}/{c:?}"))),
        };
        Ok(Plain { len, size, signed: bits & 0x08 != 0, big_endian: bits & 0x01 != 0, bytes })
    }
}
