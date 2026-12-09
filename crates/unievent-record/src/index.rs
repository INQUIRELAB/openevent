use crate::{mcap, Body, Crc, Recovery};
use std::io::{Read, Seek, SeekFrom};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IndexedChunk {
    pub offset: u64,
    pub length: u64,
    pub uncompressed: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SummaryIndex {
    pub messages: u64,
    pub chunks: Vec<IndexedChunk>,
}

impl SummaryIndex {
    pub fn unread(&self, r: &Recovery) -> (u64, u64) {
        let returned = r.records.iter().filter(|x| !matches!(x.body, Body::Meta { .. })).count() as u64;
        let bytes = self.chunks.iter().filter(|c| c.offset.saturating_add(c.length) > r.end_offset).map(|c| c.uncompressed).fold(0u64, u64::saturating_add);
        (self.messages.saturating_sub(returned), bytes)
    }
}

const TAIL: usize = 29 + mcap::MAGIC.len();

fn u64_at(b: &[u8], at: usize) -> Option<u64> {
    Some(u64::from_le_bytes(b.get(at..at.checked_add(8)?)?.try_into().ok()?))
}

fn u32_at(b: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(b.get(at..at.checked_add(4)?)?.try_into().ok()?))
}

fn chunk(body: &[u8]) -> Option<IndexedChunk> {
    let (offset, length) = (u64_at(body, 16)?, u64_at(body, 24)?);
    let mut at = 36usize.checked_add(u32_at(body, 32)? as usize)?.checked_add(8)?;
    at = at.checked_add(4 + u32_at(body, at)? as usize)?.checked_add(8)?;
    Some(IndexedChunk { offset, length, uncompressed: u64_at(body, at)? })
}

fn summary_start(foot: &[u8], len: u64) -> Option<u64> {
    let ok = foot.len() == TAIL && foot[29..] == mcap::MAGIC && foot[0] == mcap::FOOTER && u64_at(foot, 1)? == 20;
    u64_at(foot, 9).filter(|&s| ok && s >= mcap::MAGIC.len() as u64 && s <= len - TAIL as u64)
}

fn parse(tail: &[u8]) -> Option<SummaryIndex> {
    let footer = tail.len() - TAIL;
    if Crc::z().update(&tail[..footer + 25]).value() != u32_at(tail, footer + 25)? {
        return None;
    }
    let (mut at, mut messages, mut chunks) = (0usize, None, Vec::new());
    while at < footer {
        let end = at.checked_add(9)?.checked_add(usize::try_from(u64_at(tail, at + 1)?).ok()?).filter(|&e| e <= footer)?;
        let body = &tail[at + 9..end];
        match tail[at] {
            mcap::STATISTICS => messages = Some(u64_at(body, 0)?),
            mcap::CHUNK_INDEX => chunks.push(chunk(body)?),
            _ => {}
        }
        at = end;
    }
    Some(SummaryIndex { messages: messages?, chunks })
}

pub fn summary_index(file: &mut (impl Read + Seek)) -> Option<SummaryIndex> {
    let len = file.seek(SeekFrom::End(0)).ok()?;
    let mut foot = vec![0u8; TAIL];
    file.seek(SeekFrom::Start(len.checked_sub(TAIL as u64)?)).ok()?;
    file.read_exact(&mut foot).ok()?;
    let start = summary_start(&foot, len)?;
    let mut tail = vec![0u8; usize::try_from(len - start).ok()?];
    file.seek(SeekFrom::Start(start)).ok()?;
    file.read_exact(&mut tail).ok()?;
    parse(&tail)
}
