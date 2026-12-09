//! The MCAP framing the profile uses (MCAP specification v0: magic, then records of opcode u8, length u64, body;
//! integers little-endian, strings and byte arrays prefixed by a u32 length, maps by their u32 byte length).

use std::collections::BTreeMap;

pub const MAGIC: [u8; 8] = [0x89, b'M', b'C', b'A', b'P', 0x30, b'\r', b'\n'];
pub const HEADER: u8 = 0x01;
pub const FOOTER: u8 = 0x02;
pub const SCHEMA: u8 = 0x03;
pub const CHANNEL: u8 = 0x04;
pub const MESSAGE: u8 = 0x05;
pub const CHUNK: u8 = 0x06;
pub const MESSAGE_INDEX: u8 = 0x07;
pub const CHUNK_INDEX: u8 = 0x08;
pub const STATISTICS: u8 = 0x0B;
pub const METADATA: u8 = 0x0C;
pub const METADATA_INDEX: u8 = 0x0D;
pub const SUMMARY_OFFSET: u8 = 0x0E;
pub const DATA_END: u8 = 0x0F;

/// A record body under construction.
#[derive(Default)]
pub struct Body(pub Vec<u8>);

impl Body {
    pub fn u8(&mut self, v: u8) -> &mut Self {
        self.0.push(v);
        self
    }
    pub fn u16(&mut self, v: u16) -> &mut Self {
        self.0.extend_from_slice(&v.to_le_bytes());
        self
    }
    pub fn u32(&mut self, v: u32) -> &mut Self {
        self.0.extend_from_slice(&v.to_le_bytes());
        self
    }
    pub fn u64(&mut self, v: u64) -> &mut Self {
        self.0.extend_from_slice(&v.to_le_bytes());
        self
    }
    pub fn bytes(&mut self, b: &[u8]) -> &mut Self {
        self.u32(b.len() as u32);
        self.0.extend_from_slice(b);
        self
    }
    pub fn str(&mut self, s: &str) -> &mut Self {
        self.bytes(s.as_bytes())
    }
    pub fn raw(&mut self, b: &[u8]) -> &mut Self {
        self.0.extend_from_slice(b);
        self
    }
    pub fn map(&mut self, m: &BTreeMap<String, String>) -> &mut Self {
        let mut e = Body::default();
        m.iter().for_each(|(k, v)| {
            e.str(k).str(v);
        });
        self.bytes(&e.0)
    }
    /// The record: opcode, length, this body.
    pub fn record(&self, op: u8) -> Vec<u8> {
        let mut r = Vec::with_capacity(9 + self.0.len());
        r.push(op);
        r.extend_from_slice(&(self.0.len() as u64).to_le_bytes());
        r.extend_from_slice(&self.0);
        r
    }
}

/// A reader over one record body; every read fails rather than run past it.
pub struct Cur<'a> {
    pub b: &'a [u8],
    pub at: usize,
}

impl<'a> Cur<'a> {
    pub fn new(b: &'a [u8]) -> Self {
        Cur { b, at: 0 }
    }
    pub fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let s = self.b.get(self.at..self.at.checked_add(n)?)?;
        self.at += n;
        Some(s)
    }
    pub fn u8(&mut self) -> Option<u8> {
        Some(self.take(1)?[0])
    }
    pub fn u16(&mut self) -> Option<u16> {
        Some(u16::from_le_bytes(self.take(2)?.try_into().ok()?))
    }
    pub fn u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }
    pub fn u64(&mut self) -> Option<u64> {
        Some(u64::from_le_bytes(self.take(8)?.try_into().ok()?))
    }
    pub fn bytes(&mut self) -> Option<&'a [u8]> {
        let n = self.u32()? as usize;
        self.take(n)
    }
    pub fn str(&mut self) -> Option<&'a str> {
        std::str::from_utf8(self.bytes()?).ok()
    }
    /// A string map, entries in file order (a profile Metadata record refuses a repeated key).
    pub fn map(&mut self) -> Option<Vec<(&'a str, &'a str)>> {
        let mut c = Cur::new(self.bytes()?);
        let mut v = Vec::new();
        while !c.done() {
            v.push((c.str()?, c.str()?));
        }
        Some(v)
    }
    /// What [`Cur::map`] reads, checked the same way without building it: its entry count and key and value bytes.
    pub fn map_size(&mut self) -> Option<(u64, u64)> {
        let mut c = Cur::new(self.bytes()?);
        let (mut n, mut len) = (0u64, 0u64);
        while !c.done() {
            let (k, v) = (c.str()?, c.str()?);
            (n, len) = (n + 1, len + (k.len() + v.len()) as u64);
        }
        Some((n, len))
    }
    pub fn rest(&mut self) -> &'a [u8] {
        let r = &self.b[self.at..];
        self.at = self.b.len();
        r
    }
    pub fn done(&self) -> bool {
        self.at == self.b.len()
    }
}

/// The record at `at` of `b`: opcode, body and the offset after it; `None` when fewer than its 9 + length bytes
/// remain.
pub fn record_at(b: &[u8], at: usize) -> Option<(u8, &[u8], usize)> {
    let op = *b.get(at)?;
    let len = u64::from_le_bytes(b.get(at + 1..at + 9)?.try_into().ok()?);
    let end = (at as u64 + 9).checked_add(len).filter(|&e| e <= b.len() as u64)? as usize;
    Some((op, &b[at + 9..end], end))
}
