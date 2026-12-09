//! Recovery over any byte string (see the archive format reference, Recovery modes): walk the records, keep what every CRC accepts, check across
//! records after the walk, replay admission per (stream, boot) over the records below the first ord hole, and label
//! each boot, the file and its durability history.

use crate::decl::OwnedDecl;
use crate::json::{self, dec};
use crate::mcap::{self, record_at, Cur};
use crate::{unbase64, unhex, Crc, ENVELOPE, PROFILE, PROFILE_VERSION, REFUSED_ENVELOPE};
use serde_json::Value;
use std::borrow::Cow;
use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use unievent_codec::{DecodeBudget, Error as CodecError, Held, Workspace};
use unievent_contract::{Admission, BackendContract, Packet, Progress, Record, StreamTail as Tail, Verdict};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// The whole file or an error at its first defect.
    Strict,
    /// The longest prefix of valid records (the default).
    PointInTime,
    /// That prefix, the cut chunk's valid records, then every later region that parses as valid records.
    Salvage,
}

#[derive(Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ReadError {
    /// Not an MCAP file, or not profile `event-vision-sdk` v1: never guessed.
    Profile,
    /// `strict` found a defect at this offset.
    Strict { offset: u64, what: &'static str },
    /// Reading the record at `offset` needs `need` bytes past the caller's [`DecodeBudget`]: retained (one record's
    /// limit, or what the aggregate has left) or workspace (what the limit has left). Not a defect of the input.
    Budget { offset: u64, need: u64 },
    Version(UnsupportedVersion),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnsupportedVersion {
    pub offset: u64,
    pub found: u8,
    pub supported: u8,
}

impl std::fmt::Display for UnsupportedVersion {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "unsupported archive version {} (this reader supports up to {})", self.found, self.supported)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Body {
    /// A packet: its wire bytes as admission saw them.
    Packet { stream: u32, boot: u64, seq: u64, kind: u8, bytes: Vec<u8> },
    Refused { stream: u32, code: u16, frame: Vec<u8> },
    Json { t: String, value: Value },
    Meta { name: String, map: BTreeMap<String, String> },
}

#[derive(Clone, Debug, PartialEq)]
pub struct Rec {
    pub ord: u64,
    /// The arrival stamp (`log_time`), checked against its CRC-covered copy; for JSON, the time written.
    pub arrival_ns: u64,
    pub topic: String,
    pub body: Body,
    /// A cross-record check needed a record missing below it: kept, but it reaches only the durability label.
    pub unverified: bool,
}

/// Where the walk stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stop {
    /// At DataEnd or the Footer.
    End,
    /// At an incomplete record: the bytes ran out.
    Cut,
    /// At a record that failed a check.
    Invalid,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Cause {
    EndUncertain,
    SourceDied,
    /// A shed episode's admission state says the boot's End was shed.
    EndShed,
    /// `closed`, with its reason, has no End of the boot below it.
    Stopped(String),
    /// Replay failed at this ord, or the boot's declaration is missing, undecodable or differs from the host's.
    AdmissionFailed(u64),
    /// An ord hole below the boot's last returned record.
    RecordsMissing,
    /// End says complete, but the last seq it commits is owned by no returned packet: the last frame was lost.
    CommittedMissing { last_committed: u64, last_owned: u64 },
    Cut,
    InvalidRecord,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct BootLabel {
    pub stream: u32,
    pub boot: u64,
    /// `None`: complete.
    pub uncertain: Option<Cause>,
    pub last_ord: u64,
    /// The last seq a returned packet owns (bare heartbeats own none), per lane.
    pub last_seq: BTreeMap<String, u64>,
    pub end_offset: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DurabilityLabel {
    /// No surviving sync acknowledgement; a closed marker alone does not establish durability.
    None,
    /// Every acknowledged ordinal survives. This does not certify the close record's final sync.
    Covered,
    AcknowledgedMissing { first_absent: u64, sync_index: u64 },
}

#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct Recovery {
    pub recording_id: [u8; 16],
    /// Returned records in `ord` order.
    pub records: Vec<Rec>,
    /// Every ord from 1 to `k` is returned.
    pub k: u64,
    pub boots: Vec<BootLabel>,
    /// The `closed` record has ord `k`.
    pub closed: bool,
    pub durability: DurabilityLabel,
    pub stop: Stop,
    pub end_offset: u64,
    /// Byte ranges salvage skipped.
    pub holes: Vec<(u64, u64)>,
    pub duplicates: Vec<Duplicate>,
    /// Offsets where salvage's scan found a candidate it could not read within the budget, with what it needed:
    /// skipped like a hole, but never taken for damage.
    pub over_budget: Vec<(u64, u64)>,
    /// Bytes charged to the budget's aggregate: what the returned records and the read's tables retain.
    pub retained: u64,
    pub unsupported: Option<UnsupportedVersion>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Duplicate {
    pub offset: u64,
    pub of: u64,
    pub ords: Vec<u64>,
}

type Defect = &'static str;

/// A chunk of the data section, as strict compares its index with it.
struct ChunkInfo {
    at: usize,
    len: usize,
    /// File offset of its records (of their compressed bytes, for a zstd chunk).
    records_at: usize,
    times: (u64, u64),
    compression: String,
    sizes: (u64, u64),
    /// Per channel, `(log_time, offset in the records)` of each message.
    index: BTreeMap<u16, Vec<(u64, u64)>>,
    /// The MessageIndex records after it: offset, length, channel, entries.
    indexes: Vec<(usize, usize, u16, Vec<(u64, u64)>)>,
}

/// What the data section holds, for strict's summary checks.
#[derive(Default)]
struct Layout {
    chunks: Vec<ChunkInfo>,
    /// MessageIndex records follow the last chunk without another record between.
    indexing: bool,
    metadata: Vec<(usize, usize, String)>,
    schemas: BTreeMap<u16, Vec<u8>>,
    channels: BTreeMap<u16, Vec<u8>>,
    per_channel: BTreeMap<u16, u64>,
    messages: u64,
    times: Option<(u64, u64)>,
}

/// One message: its channel, `log_time`, offset inside its chunk's records, and the record.
type Msg = (u16, u64, u64, Rec);

struct Walk<'b> {
    b: &'b [u8],
    rid: Option<[u8; 16]>,
    channels: HashMap<u16, (String, String)>,
    recs: Vec<Rec>,
    ords: BTreeSet<u64>,
    /// File offset of each kept record (a chunk's message: its offset when the chunk is uncompressed, else the chunk's).
    at: HashMap<u64, usize>,
    chunks: HashMap<u64, (usize, usize)>,
    dups: Vec<Duplicate>,
    data_end: Option<(usize, u32)>,
    footer: Option<usize>,
    layout: Option<Layout>,
    budget: DecodeBudget,
    /// Temporary bytes held at once: a chunk's records, XDC1 columns, the zstd decoders.
    ws: &'b Workspace,
    /// Bytes the kept records retain, against `budget.aggregate`; an attempt that fails gives its charges back.
    spent: Cell<u64>,
    /// Bytes the channel table and strict's layout retain: charged once, never given back.
    pinned: Cell<u64>,
    /// What the record that ran past the budget needed.
    over: Cell<Option<u64>>,
    version: Cell<Option<(u8, u8)>>,
}

/// What one returned record costs the aggregate beyond its body: the `Rec` and its slots in the read's tables (the
/// record list, ord set, offset map, and the per-record entries of the cross-record checks), with room for growth.
const REC_OVERHEAD: u64 = 1024;

/// What a returned record retains: its body (checked against the per-record limit), its topic and [`REC_OVERHEAD`].
fn cost_of(r: &Rec) -> (u64, u64) {
    let body = match &r.body {
        Body::Packet { bytes, .. } => bytes.len() as u64,
        Body::Refused { frame, .. } => frame.len() as u64,
        Body::Json { t, value } => t.len() as u64 + json::tree_cost(value),
        Body::Meta { name, map } => name.len() as u64 + map.iter().map(|(k, v)| json::MAP_ENTRY + (k.len() + v.len()) as u64).sum::<u64>(),
    };
    (body, REC_OVERHEAD + r.topic.len() as u64)
}

/// The defect a record past the decode budget gives: recovery turns it into [`ReadError::Budget`].
const OVER_BUDGET: Defect = "decode budget";
const UNSUPPORTED: Defect = "unsupported archive version";

impl<'b> Walk<'b> {
    fn new(b: &'b [u8], layout: bool, budget: DecodeBudget, ws: &'b Workspace) -> Self {
        let layout = layout.then(Layout::default);
        let (spent, pinned, over) = (Cell::new(0), Cell::new(0), Cell::new(None));
        Walk { b, rid: None, channels: HashMap::new(), recs: Vec::new(), ords: BTreeSet::new(), at: HashMap::new(), chunks: HashMap::new(), dups: Vec::new(), data_end: None, footer: None, layout, budget, ws, spent, pinned, over, version: Cell::new(None) }
    }

    /// A walk that shares what this one learned (recording id, channels, budget spent) to try a candidate region;
    /// what it decodes is not charged to this one.
    fn probe(&self) -> Walk<'b> {
        Walk { rid: self.rid, channels: self.channels.clone(), spent: self.spent.clone(), pinned: self.pinned.clone(), ..Walk::new(self.b, false, self.budget, self.ws) }
    }

    fn left(&self) -> u64 {
        self.budget.aggregate.saturating_sub(self.spent.get()).saturating_sub(self.pinned.get())
    }

    fn refuse(&self, need: u64) -> Defect {
        self.over.set(Some(need));
        OVER_BUDGET
    }

    /// Charges one record's retained bytes before they are allocated: `body` at most the per-record limit, and with
    /// `extra` at most what the aggregate has left.
    fn charge(&self, body: u64, extra: u64) -> Result<(), Defect> {
        let need = body.saturating_add(extra);
        if body > self.budget.per_record || need > self.left() {
            return Err(self.refuse(body.max(need)));
        }
        self.spent.set(self.spent.get() + need);
        Ok(())
    }

    /// Charges bytes the read keeps whatever happens to the record that brought them (the channel table, strict's
    /// copies of the data section).
    fn pin(&self, need: u64) -> Result<(), Defect> {
        if need > self.left() {
            return Err(self.refuse(need));
        }
        self.pinned.set(self.pinned.get() + need);
        Ok(())
    }

    /// Runs `f`, giving back what it charged when it fails: a failed attempt costs the read nothing.
    fn attempt<T>(&mut self, f: impl FnOnce(&mut Self) -> Result<T, Defect>) -> Result<T, Defect> {
        let before = self.spent.get();
        let r = f(self);
        if r.is_err() {
            self.spent.set(before);
        }
        r
    }

    /// A codec failure as a defect: past the budget (the workspace's refusal in this decode, or `need`), the budget's.
    fn codec(&self, e: CodecError, need: u64, what: Defect) -> Defect {
        if e == CodecError::Budget {
            let refused = self.ws.take_refused();
            return self.refuse(if refused > 0 { refused } else { need });
        }
        if let CodecError::Version { found, supported } = e {
            self.version.set(Some((found, supported)));
            return UNSUPPORTED;
        }
        what
    }

    /// Walks top-level records from `at` until the end, a cut or a defect; returns where and why it stopped.
    fn run(&mut self, mut at: usize) -> (usize, Stop, Defect) {
        loop {
            let Some((op, body, end)) = record_at(self.b, at) else {
                return (at, if at >= self.b.len() && self.footer.is_some() { Stop::End } else { Stop::Cut }, "cut");
            };
            match self.top(op, body, at) {
                Err(d) => return (at, Stop::Invalid, d),
                Ok(()) if op == mcap::FOOTER => return (end, Stop::End, ""),
                Ok(()) => at = end,
            }
        }
    }

    /// The layout, while the walk is still in the data section.
    fn data(&mut self) -> Option<&mut Layout> {
        if self.data_end.is_some() { None } else { self.layout.as_mut() }
    }

    /// One top-level record.
    fn top(&mut self, op: u8, body: &'b [u8], at: usize) -> Result<(), Defect> {
        let mut c = Cur::new(body);
        let b = self.b;
        let rec = &b[at..at + 9 + body.len()];
        if op != mcap::MESSAGE_INDEX {
            if let Some(l) = self.data() {
                l.indexing = false;
            }
        }
        match op {
            mcap::HEADER => {
                let (profile, _) = (c.str().ok_or("header")?, c.str().ok_or("header")?);
                if profile != PROFILE {
                    return Err("profile");
                }
            }
            mcap::METADATA => {
                self.attempt(|w| w.metadata(body, at))?;
                if self.data().is_some() {
                    // the borrowed name is charged before it is copied
                    let name = Cur::new(body).str().unwrap_or_default();
                    self.pin(name.len() as u64 + 64)?;
                    self.data().map(|l| l.metadata.push((at, rec.len(), name.to_string())));
                }
            }
            mcap::SCHEMA => {
                let id = c.u16().ok_or("schema")?;
                c.str().zip(c.str()).zip(c.bytes()).filter(|_| c.done()).ok_or("schema")?;
                if self.data().is_some() {
                    self.pin(rec.len() as u64 + 64)?;
                    self.data().map(|l| l.schemas.insert(id, rec.to_vec()));
                }
            }
            mcap::CHANNEL => {
                let id = self.channel(&mut c)?;
                if self.data().is_some() {
                    self.pin(rec.len() as u64 + 64)?;
                    self.data().map(|l| l.channels.insert(id, rec.to_vec()));
                }
            }
            mcap::CHUNK => {
                let (info, msgs) = self.attempt(|w| w.chunk(body, at, false))?;
                let first = msgs.first().map(|m| m.3.ord);
                if let Some(&(of, len)) = first.filter(|_| self.layout.is_none()).and_then(|o| self.chunks.get(&o)) {
                    if &b[of..of + len] == rec {
                        let back: u64 = msgs.iter().map(|m| cost_of(&m.3)).map(|(body, extra)| body + extra).sum();
                        self.spent.set(self.spent.get().saturating_sub(back));
                        self.dups.push(Duplicate { offset: at as u64, of: of as u64, ords: msgs.iter().map(|m| m.3.ord).collect() });
                        return Ok(());
                    }
                }
                self.count(&msgs);
                let base = info.compression.is_empty().then_some(info.records_at);
                let mut msgs = msgs.into_iter();
                for (_, _, o, r) in msgs.by_ref() {
                    if let Err(d) = self.keep(r, base.map_or(at, |b| b + o as usize)) {
                        // the records after it were charged and are dropped with the chunk: their charges go back
                        let back: u64 = msgs.map(|m| cost_of(&m.3)).map(|(body, extra)| body + extra).sum();
                        self.spent.set(self.spent.get().saturating_sub(back));
                        return Err(d);
                    }
                }
                if let Some(o) = first {
                    self.chunks.entry(o).or_insert((at, rec.len()));
                }
                if self.data().is_some() {
                    self.pin(32 * info.index.values().map(Vec::len).sum::<usize>() as u64 + 256)?;
                    if let Some(l) = self.data() {
                        l.chunks.push(ChunkInfo { len: rec.len(), indexes: Vec::new(), ..info });
                        l.indexing = true;
                    }
                }
            }
            mcap::MESSAGE_INDEX => {
                let ch = c.u16().ok_or("message index")?;
                let raw = c.bytes().filter(|r| c.done() && r.len() % 16 == 0).ok_or("message index")?;
                // only strict keeps the entries: charged before they are built
                if self.data().is_none() {
                    return Ok(());
                }
                self.pin(2 * raw.len() as u64 + 64)?;
                let (mut e, mut entries) = (Cur::new(raw), Vec::with_capacity(raw.len() / 16));
                while !e.done() {
                    entries.push(e.u64().zip(e.u64()).ok_or("message index")?);
                }
                if let Some(l) = self.data() {
                    match l.chunks.last_mut().filter(|_| l.indexing) {
                        Some(chunk) => chunk.indexes.push((at, rec.len(), ch, entries)),
                        None => return Err("message index without its chunk"),
                    }
                }
            }
            mcap::DATA_END => {
                let crc = c.u32().filter(|_| c.done()).ok_or("data end")?;
                self.data_end.get_or_insert((at, crc));
            }
            mcap::FOOTER => {
                c.u64().zip(c.u64()).zip(c.u32()).filter(|_| c.done()).ok_or("footer")?;
                self.footer = Some(at);
            }
            mcap::MESSAGE => {
                let m = self.attempt(|w| w.message(body))?;
                let msgs = [m];
                self.count(&msgs);
                let [m] = msgs;
                self.keep(m.3, at)?;
            }
            _ => {}
        }
        Ok(())
    }

    fn count(&mut self, msgs: &[Msg]) {
        if let Some(l) = self.data() {
            for (ch, t, _, _) in msgs {
                *l.per_channel.entry(*ch).or_default() += 1;
                l.messages += 1;
                l.times = Some(l.times.map_or((*t, *t), |(a, b)| (a.min(*t), b.max(*t))));
            }
        }
    }

    /// Keeps a record whose bytes were charged; a repeated ord gives its charge back.
    fn keep(&mut self, r: Rec, at: usize) -> Result<(), Defect> {
        if !self.ords.insert(r.ord) {
            let (body, extra) = cost_of(&r);
            self.spent.set(self.spent.get().saturating_sub(body + extra));
            return Err("ord repeated");
        }
        self.at.insert(r.ord, at);
        self.recs.push(r);
        Ok(())
    }

    fn channel(&mut self, c: &mut Cur<'_>) -> Result<u16, Defect> {
        let (id, _schema) = c.u16().zip(c.u16()).ok_or("channel")?;
        let (topic, enc) = c.str().zip(c.str()).ok_or("channel")?;
        c.map_size().filter(|_| c.done()).ok_or("channel")?;
        if !self.channels.get(&id).is_some_and(|(t, e)| t == topic && e == enc) {
            self.pin((topic.len() + enc.len()) as u64 + 64)?;
            self.channels.insert(id, (topic.to_string(), enc.to_string()));
        }
        Ok(id)
    }

    /// A chunk's messages, every record valid, or the first defect; `prefix` returns the valid messages before the
    /// first defect instead, decoding a zstd chunk as a stream as far as its bytes go. A chunk's records are
    /// workspace, held while its messages decode, compressed or not (so compression changes no limit but the
    /// decoder's own): a whole zstd chunk's stated size is taken before anything is allocated (a single frame that
    /// states its own size must state that one); a stream decode takes what it grows to. Its messages' retained
    /// bytes are charged one by one; past the budget is an error, never the end of a prefix.
    fn chunk(&mut self, body: &'b [u8], at: usize, prefix: bool) -> Result<(ChunkInfo, Vec<Msg>), Defect> {
        let mut c = Cur::new(body);
        let times = c.u64().zip(c.u64()).ok_or("chunk")?;
        let (size, crc) = c.u64().zip(c.u32()).ok_or("chunk")?;
        let compression = c.str().ok_or("chunk")?;
        let n = c.u64().ok_or("chunk")?;
        let records_at = at + 9 + c.at;
        let stored = if prefix {
            let r = c.rest();
            &r[..r.len().min(usize::try_from(n).unwrap_or(usize::MAX))]
        } else {
            c.take(usize::try_from(n).map_err(|_| "chunk")?).filter(|_| c.done()).ok_or("chunk")?
        };
        let ws = self.ws;
        let held: Held<'b>;
        let records: Cow<[u8]> = match compression {
            "" if prefix || stored.len() as u64 == size => {
                held = ws.take(stored.len() as u64).map_err(|e| self.codec(e, stored.len() as u64, "chunk"))?;
                Cow::Borrowed(stored)
            }
            "" => return Err("chunk crc"),
            "zstd" if prefix => {
                let len = usize::try_from(size).unwrap_or(usize::MAX);
                let mut h = ws.take(0).map_err(|e| self.codec(e, 0, "chunk zstd"))?;
                let mut out = Vec::new();
                unievent_codec::unzstd_prefix(stored, len, ws, &mut h, &mut out).map_err(|e| self.codec(e, size, "chunk zstd"))?;
                held = h;
                Cow::Owned(out)
            }
            "zstd" => {
                let one = zstd::zstd_safe::find_frame_compressed_size(stored).ok() == Some(stored.len());
                if one && zstd::zstd_safe::get_frame_content_size(stored).is_ok_and(|k| k.is_some_and(|k| k != size)) {
                    return Err("chunk zstd");
                }
                held = ws.take(size).map_err(|e| self.codec(e, size, "chunk zstd"))?;
                let len = usize::try_from(size).map_err(|_| "chunk size")?;
                let mut out = Vec::new();
                unievent_codec::unzstd_into(stored, len, false, ws, &mut out).map_err(|e| self.codec(e, size, "chunk zstd"))?;
                Cow::Owned(out)
            }
            _ => return Err("chunk compression"),
        };
        if !prefix && (records.len() as u64 != size || crate::crc32(&records) != crc) {
            return Err("chunk crc");
        }
        let mut info = ChunkInfo { at, len: 0, records_at, times, compression: compression.to_string(), sizes: (n, size), index: BTreeMap::new(), indexes: Vec::new() };
        let mut out = Vec::new();
        let mut i = 0;
        while i < records.len() {
            let step = (|| {
                let (op, b, end) = record_at(&records, i).ok_or("chunk record cut")?;
                match op {
                    mcap::MESSAGE => out.push(self.attempt(|w| w.message(b)).map(|(ch, t, _, r)| (ch, t, i as u64, r))?),
                    mcap::CHANNEL => _ = self.channel(&mut Cur::new(b))?,
                    mcap::SCHEMA => {}
                    _ => return Err("chunk record"),
                }
                Ok(end)
            })();
            match step {
                Ok(end) => i = end,
                Err(d) if prefix && d != OVER_BUDGET => break,
                Err(d) => return Err(d),
            }
        }
        drop(held);
        for (ch, t, o, _) in &out {
            info.index.entry(*ch).or_default().push((*t, *o));
        }
        Ok((info, out))
    }

    /// Salvage at `at`, where the walk stopped or the scan tries a candidate: the valid records of a chunk there, cut
    /// or invalid, from its records start up to the first invalid one, each with its file offset.
    fn partial(&mut self, at: usize) -> Result<Vec<(usize, Rec)>, Defect> {
        let b = self.b;
        let body = match record_at(b, at) {
            Some((mcap::CHUNK, body, _)) => body,
            None if b.get(at) == Some(&mcap::CHUNK) && b.len() >= at + 9 => &b[at + 9..],
            _ => return Ok(Vec::new()),
        };
        match self.chunk(body, at, true) {
            Ok((info, msgs)) => {
                let base = info.compression.is_empty().then_some(info.records_at);
                Ok(msgs.into_iter().map(|(_, _, o, r)| (base.map_or(at, |b| b + o as usize), r)).collect())
            }
            Err(OVER_BUDGET) => Err(OVER_BUDGET),
            Err(_) => Ok(Vec::new()),
        }
    }

    /// Keeps what [`Walk::partial`] finds at `at`; only the budget stops it.
    fn salvage_at(&mut self, at: usize) -> Result<(), Defect> {
        for (o, r) in self.attempt(|w| w.partial(at))? {
            let _ = self.keep(r, o);
        }
        Ok(())
    }

    fn message(&self, body: &[u8]) -> Result<Msg, Defect> {
        let mut c = Cur::new(body);
        let (ch, (_seq, (log, publish))) = c.u16().zip(c.u32().zip(c.u64().zip(c.u64()))).ok_or("message")?;
        let data = c.rest();
        let (topic, enc) = self.channels.get(&ch).ok_or("unknown channel")?;
        let rid = self.rid.ok_or("message before session")?;
        if log != publish {
            return Err("publish time");
        }
        let lane = topic.strip_prefix("/event_vision_sdk/").and_then(|r| r.split_once('/'));
        let extra = REC_OVERHEAD + topic.len() as u64;
        let (ord, body) = match (enc.as_str(), lane) {
            ("json", _) => {
                let (ord, body) = json_record(self, &rid, data, extra)?;
                // a known type lives on its section 1 topic; Channel records carry no integrity
                let want = match &body {
                    Body::Json { t, .. } if t == "recorder_gap" || t == "session_gap" || t == "termination" => Some("/event_vision_sdk/evidence"),
                    Body::Json { t, .. } if t == "clock_map" => Some("/event_vision_sdk/clock"),
                    Body::Json { t, .. } if json::members(t).is_some() => Some("/event_vision_sdk/recorder"),
                    _ => None,
                };
                if want.is_some_and(|w| w != topic) {
                    return Err("json topic");
                }
                (ord, body)
            }
            ("event_vision_sdk.v1", Some((s, "refused"))) => refused(self, &rid, data, s, extra)?,
            ("event_vision_sdk.v1", Some((s, lane))) => packet(self, &rid, data, s, lane, extra)?,
            _ => return Err("unknown lane"),
        };
        let at = match &body {
            Body::Json { value, .. } => value["time_ns"].as_str().and_then(dec).ok_or("time_ns")?,
            _ => u64::from_le_bytes(data[16..24].try_into().map_err(|_| "envelope")?),
        };
        if at != log {
            return Err("log_time");
        }
        Ok((ch, log, 0, Rec { ord, arrival_ns: log, topic: topic.clone(), body, unverified: false }))
    }

    fn metadata(&mut self, body: &[u8], at: usize) -> Result<(), Defect> {
        let mut c = Cur::new(body);
        let name = c.str().ok_or("metadata")?;
        let from = c.at;
        let (n, kv) = c.map_size().filter(|_| c.done()).ok_or("metadata")?;
        if !name.starts_with("event_vision_sdk.") {
            return Ok(());
        }
        let body = (name.len() as u64).saturating_add(n.saturating_mul(json::MAP_ENTRY)).saturating_add(kv);
        self.charge(body, REC_OVERHEAD)?;
        let entries = Cur { b: c.b, at: from }.map().ok_or("metadata")?;
        let mut map = BTreeMap::new();
        for (k, v) in entries {
            if map.insert(k.to_string(), v.to_string()).is_some() {
                return Err("metadata key repeated");
            }
        }
        let keys: &[&str] = match name {
            "event_vision_sdk.session" => &["ord", "profile", "recording_id", "library", "clock", "realtime_ns", "monotonic_ns", "settings", "storage", "preservation", "config", "crc32c"],
            "event_vision_sdk.source" => &["ord", "stream", "boot", "contract", "walk", "serial", "declaration", "crc32c"],
            _ => return Ok(()),
        };
        if map.len() != keys.len() || keys.iter().any(|k| !map.contains_key(*k)) {
            return Err("metadata keys");
        }
        if name == "event_vision_sdk.session" {
            if map["profile"] != PROFILE_VERSION {
                return Err("profile");
            }
            let id: [u8; 16] = unhex(&map["recording_id"]).and_then(|v| v.try_into().ok()).ok_or("recording_id")?;
            self.rid.get_or_insert(id);
        }
        let rid = self.rid.ok_or("metadata before session")?;
        let mut crc = Crc::c();
        crc.update(&rid);
        for (k, v) in map.iter().filter(|(k, _)| *k != "crc32c") {
            crc.update(&(k.len() as u32).to_le_bytes()).update(k.as_bytes()).update(&(v.len() as u32).to_le_bytes()).update(v.as_bytes());
        }
        if map["crc32c"] != format!("{:08x}", crc.value()) {
            return Err("metadata crc");
        }
        let ord = dec(&map["ord"]).ok_or("ord")?;
        self.keep(Rec { ord, arrival_ns: 0, topic: String::new(), body: Body::Meta { name: name.to_string(), map }, unverified: false }, at)
    }
}

/// A packet record: its wire size (header, payload, CRC) is charged to `w`'s budget, with `extra`, before its
/// payload decodes into it.
fn packet(w: &Walk, rid: &[u8; 16], m: &[u8], stream: &str, lane: &str, extra: u64) -> Result<(u64, Body), Defect> {
    if m.len() < ENVELOPE + 84 || m[0] != 1 || m[2..4] != [0, 0] {
        return Err("envelope");
    }
    let header_len = u16::from_le_bytes([m[ENVELOPE + 6], m[ENVELOPE + 7]]) as usize;
    let payload_len = u32::from_le_bytes([m[ENVELOPE + 8], m[ENVELOPE + 9], m[ENVELOPE + 10], m[ENVELOPE + 11]]) as usize;
    if ENVELOPE + header_len + 4 > m.len() {
        return Err("header_len");
    }
    let body = &m[ENVELOPE + header_len..m.len() - 4];
    if !matches!(m[1], 0..=3) || (m[1] == 0 && body.len() != payload_len) {
        return Err(if m[1] == 0 { "payload length" } else { "codec" });
    }
    let need = (header_len + 4) as u64 + payload_len as u64;
    if m[1] == 2 && !matches!(zstd::zstd_safe::get_frame_content_size(body), Ok(Some(n)) if n == payload_len as u64) {
        return Err("zstd");
    }
    w.charge(need, extra)?;
    let mut wire = Vec::new();
    wire.try_reserve_exact(header_len + payload_len + 4).map_err(|_| w.refuse(need))?;
    wire.extend_from_slice(&m[ENVELOPE..ENVELOPE + header_len]);
    match m[1] {
        0 => wire.extend_from_slice(body),
        1 | 3 => unievent_codec::decode_into(body, payload_len, m[1] == 3, w.ws, &mut wire).map_err(|e| w.codec(e, need, "xdc1"))?,
        _ => unievent_codec::unzstd_into(body, payload_len, true, w.ws, &mut wire).map_err(|e| w.codec(e, need, "zstd"))?,
    }
    let stored = u32::from_le_bytes([m[4], m[5], m[6], m[7]]);
    if Crc::c().update(rid).update(&m[0..4]).update(&m[8..24]).update(&wire).value() != stored {
        return Err("record crc");
    }
    wire.extend_from_slice(&m[m.len() - 4..]);
    let p = Packet::decode(&wire).map_err(|_| "packet")?;
    let kind = wire[5];
    let want = ["raw", "decoded", "trigger", "aux", "control", "control", "control", "control"].get((kind as usize).wrapping_sub(1)).ok_or("kind")?;
    if *want != lane || stream != p.stream.0.to_string() {
        return Err("lane");
    }
    let (s, b, q) = (p.stream.0, p.boot.0, p.seq);
    Ok((u64::from_le_bytes(m[8..16].try_into().map_err(|_| "envelope")?), Body::Packet { stream: s, boot: b, seq: q, kind, bytes: wire }))
}

/// A refused frame, its bytes charged to `w`'s budget, with `extra`, before they are copied.
fn refused(w: &Walk, rid: &[u8; 16], m: &[u8], stream: &str, extra: u64) -> Result<(u64, Body), Defect> {
    if m.len() < REFUSED_ENVELOPE || m[0] != 1 || m[1] != 0 || m[28..32] != [0; 4] {
        return Err("refused envelope");
    }
    let code = u16::from_le_bytes([m[2], m[3]]);
    if code == 0 || Crc::z().update(rid).update(&m[0..4]).update(&m[8..]).value() != u32::from_le_bytes([m[4], m[5], m[6], m[7]]) {
        return Err("refused crc");
    }
    let s = u32::from_le_bytes([m[24], m[25], m[26], m[27]]);
    if stream != s.to_string() {
        return Err("refused stream");
    }
    w.charge((m.len() - REFUSED_ENVELOPE) as u64, extra)?;
    Ok((u64::from_le_bytes(m[8..16].try_into().map_err(|_| "refused envelope")?), Body::Refused { stream: s, code, frame: m[REFUSED_ENVELOPE..].to_vec() }))
}

/// A JSON record: CRC, then no member repeated at any depth, then members and their types (section 6). Its parsed
/// tree is bounded from the text before it is built ([`json::text_cost`]) and charged to `w`'s budget with
/// `extra`. Workspace, taken before each is used: the parser's scratch copy of an escaped string, which grows to at
/// most twice the text, for every pass; and that bound again for the uniqueness pass.
fn json_record(w: &Walk, rid: &[u8; 16], m: &[u8], extra: u64) -> Result<(u64, Body), Defect> {
    let text = std::str::from_utf8(m).map_err(|_| "json utf-8")?;
    let cut = text.len().checked_sub(21).filter(|&c| text.is_char_boundary(c)).ok_or("json suffix")?;
    let (prefix, suffix) = text.split_at(cut);
    let hexcrc = suffix.strip_prefix(",\"crc32c\":\"").and_then(|s| s.strip_suffix("\"}")).ok_or("json suffix")?;
    if hexcrc != format!("{:08x}", Crc::c().update(rid).update(prefix.as_bytes()).value()) {
        return Err("json crc");
    }
    let scratch = 2 * text.len() as u64;
    let _scratch = w.ws.take(scratch).map_err(|e| w.codec(e, scratch, "json"))?;
    let tree = json::text_cost(text).ok_or("json")?;
    {
        let _pass = w.ws.take(tree).map_err(|e| w.codec(e, tree, "json"))?;
        if !json::no_duplicates(text) {
            return Err("json member repeated");
        }
    }
    w.charge(tree, extra)?;
    let value: Value = serde_json::from_str(text).map_err(|_| "json")?;
    let o = value.as_object().ok_or("json object")?;
    let t = o.get("t").and_then(Value::as_str).ok_or("json t")?;
    w.charge(t.len() as u64, 0)?;
    let t = t.to_string();
    let ord = o.get("ord").and_then(Value::as_str).and_then(dec).ok_or("json ord")?;
    o.get("time_ns").and_then(Value::as_str).and_then(dec).ok_or("json time_ns")?;
    if let Some(ms) = json::members(&t) {
        let optional_boundary = usize::from(matches!(t.as_str(), "session_gap" | "termination") && o.contains_key("between_boots"));
        if o.len() != ms.len() + 4 + optional_boundary || ms.iter().any(|k| !o.contains_key(*k)) {
            return Err("json members");
        }
        if !json::typed(&t, o) {
            return Err("json type");
        }
    }
    Ok((ord, Body::Json { t, value }))
}

fn int(v: &Value, k: &str) -> u64 {
    v[k].as_str().and_then(dec).unwrap_or(0)
}

/// The (stream, boot) a JSON record names.
fn boot_of(value: &Value) -> Option<(u32, u64)> {
    Some((u32::try_from(value["stream"].as_str().and_then(dec)?).ok()?, value["boot"].as_str().and_then(dec)?))
}

/// A heartbeat with no counter readings and no extensions: it repeats the last seq published.
fn bare(p: &Packet) -> bool {
    matches!(p.record, Record::Progress(Progress::Heartbeat)) && p.evidence.is_empty() && p.extensions.is_empty()
}

/// Whether a packet owns its seq: everything but a bare heartbeat, which repeats one.
fn owns(bytes: &[u8]) -> Option<u64> {
    let p = Packet::decode_trusted(bytes).ok()?;
    (!bare(&p)).then_some(p.seq)
}

/// A checked source: its ord, digest, declaration (`None`: the walk does not decode) and serial.
struct Source {
    ord: u64,
    digest: u64,
    decl: Option<OwnedDecl>,
    serial: String,
}

thread_local! {
    static LOOKUPS: Cell<u64> = const { Cell::new(0) };
}

/// The ord lookups the cross-record checks of this thread's last [`recover`] took: a few per record. The
/// acknowledgment checks also binary-search the owning histories, so their work is indexed, not strictly linear.
#[doc(hidden)]
pub fn last_lookups() -> u64 {
    LOOKUPS.with(Cell::get)
}

/// The ords returned, every lookup counted.
struct Present {
    set: BTreeSet<u64>,
}

impl Present {
    fn contains(&self, o: u64) -> bool {
        LOOKUPS.with(|n| n.set(n.get() + 1));
        self.set.contains(&o)
    }

    /// The first ord from 1 not returned: every ord below it is.
    fn first_missing(&self) -> u64 {
        (1..).find(|&o| !self.contains(o)).unwrap_or(u64::MAX)
    }
}

/// Recovers what `bytes` hold under `mode`, within [`DecodeBudget::DEFAULT`] ([`recover_within`]).
pub fn recover(bytes: &[u8], mode: Mode, declarations: &[BackendContract], health_acks: &[(u64, u64)]) -> Result<Recovery, ReadError> {
    recover_within(bytes, mode, declarations, health_acks, DecodeBudget::DEFAULT)
}

/// Recovers what `bytes` hold under `mode`. Admission replay runs on the declaration each `event_vision_sdk.source` stores;
/// a host declaration in `declarations` with the same identity is a cross-check: one with another digest makes
/// the boot uncertain. `health_acks` are acknowledgments `(sync_index, ord_through)` health logged outside the file
/// for this recording. Each returned record's bytes, the channel table and strict's layout copies (message index
/// entries included) are charged to `budget`'s retained limits before they are allocated; a chunk's records, XDC1
/// columns, the JSON passes' scratch and zstd's decoders to its workspace; a failed attempt gives its charges back.
/// The aggregate bounds what the read keeps only when the caller sets one ([`DecodeBudget::bounded`]). A record past
/// the budget is [`ReadError::Budget`] in every mode, apart from any defect; a candidate salvage's scan cannot read
/// within it is skipped and listed in [`Recovery::over_budget`]. Not charged: per-read state bounded by the input's own length (salvage's hole lists,
/// the walk's offsets) and each source's declaration, decoded from its charged `walk`.
pub fn recover_within(bytes: &[u8], mode: Mode, declarations: &[BackendContract], health_acks: &[(u64, u64)], budget: DecodeBudget) -> Result<Recovery, ReadError> {
    if bytes.get(..8) != Some(&mcap::MAGIC[..]) {
        return Err(ReadError::Profile);
    }
    LOOKUPS.with(|n| n.set(0));
    let ws = Workspace::new(budget.workspace);
    let mut w = Walk::new(bytes, mode == Mode::Strict, budget, &ws);
    let over = |w: &Walk, at: usize| Err(ReadError::Budget { offset: at as u64, need: w.over.get().unwrap_or(0) });
    let (mut at, mut stop, defect) = w.run(8);
    if matches!(defect, "profile") {
        return Err(ReadError::Profile);
    }
    if defect == OVER_BUDGET {
        return over(&w, at);
    }
    let unsupported = w.version.get().filter(|_| defect == UNSUPPORTED).map(|(found, supported)| UnsupportedVersion { offset: at as u64, found, supported });
    if let (Mode::Strict, Some(u)) = (mode, unsupported) {
        return Err(ReadError::Version(u));
    }
    let strict_err = |offset: usize, what| Err(ReadError::Strict { offset: offset as u64, what });
    if mode == Mode::Strict && stop != Stop::End {
        return strict_err(at, if stop == Stop::Cut { "cut" } else { defect });
    }
    let (mut holes, mut over_budget) = (Vec::new(), Vec::new());
    if mode == Mode::Salvage && stop != Stop::End {
        // a chunk where the walk stops, and every later one, yields its records up to the cut or the defect
        if w.salvage_at(at).is_err() {
            return over(&w, at);
        }
        let mut from = at + 1;
        while from < bytes.len() {
            let found = (from..bytes.len()).find(|&o| match region_at(&w, o) {
                Region::Yes => true,
                Region::No => false,
                Region::Over(need) => {
                    over_budget.push((o as u64, need));
                    false
                }
            });
            let Some(o) = found else { break };
            holes.push((at as u64, o as u64));
            let defect;
            (at, stop, defect) = w.run(o);
            if defect == OVER_BUDGET {
                return over(&w, at);
            }
            if stop == Stop::End {
                break;
            }
            if w.salvage_at(at).is_err() {
                return over(&w, at);
            }
            from = at + 1;
        }
        if stop != Stop::End && at < bytes.len() {
            holes.push((at as u64, bytes.len() as u64));
        }
    }
    let rid = w.rid.unwrap_or_default();
    let retained = w.spent.get() + w.pinned.get();
    let mut recs = std::mem::take(&mut w.recs);
    let duplicates = std::mem::take(&mut w.dups);
    recs.sort_by_key(|r| r.ord);
    let present = Present { set: recs.iter().map(|r| r.ord).collect() };
    let first_missing = present.first_missing();
    let offset_of = |ord: u64| w.at.get(&ord).copied().unwrap_or(at);

    // (1) binding and JSON semantics, in ord order; a check that needs an absent record below is unjudgeable
    let mut j = Judge::default();
    let mut drop = BTreeSet::new();
    for r in recs.iter_mut() {
        if !j.judge(r, first_missing) {
            drop.insert(r.ord);
        }
    }
    recs.retain(|r| !drop.contains(&r.ord));
    if mode == Mode::Strict {
        if let Some(&o) = drop.iter().next() {
            return strict_err(offset_of(o), "cross-record check");
        }
    }

    let (recs, k, labels, closed, durability) = settle(recs, &j, mode, declarations, health_acks, stop, at, &offset_of)?;

    if mode == Mode::Strict {
        let n = recs.last().map_or(0, |r| r.ord);
        let (de, crc) = w.data_end.ok_or(ReadError::Strict { offset: at as u64, what: "no DataEnd" })?;
        if k != n || !closed {
            return strict_err(at, "ords or closed");
        }
        if crate::crc32(&bytes[..de]) != crc {
            return strict_err(de, "data section crc");
        }
        if let Err((o, what)) = summary(bytes, &w, de) {
            return strict_err(o, what);
        }
    }
    Ok(Recovery { recording_id: rid, records: recs, k, boots: labels, closed, durability, stop, end_offset: at as u64, holes, duplicates, over_budget, retained, unsupported })
}

/// The cross-record checks (binding and JSON semantics), one record at a time in ord order. A record above
/// `first_missing` has a hole below it, so a check that needs the missing record cannot be judged; while the walk
/// still runs, `u64::MAX` stands for an ord not yet known to be missing.
#[derive(Default)]
struct Judge {
    sources: BTreeMap<(u32, u64), Source>,
    acks: BTreeMap<u64, (u64, u64)>,
    failed_below: Option<u64>,
    // Per topic, records so far; per (stream, boot), each owning packet's ord with the highest seq owned up to it,
    // and the ord of each boot's first owning packet, in ord order.
    topics: BTreeMap<String, u64>,
    owned: BTreeMap<(u32, u64), Vec<(u64, u64)>>,
    firsts: Vec<u64>,
    packets_of: BTreeMap<(u32, u64), BTreeMap<u64, u64>>,
    // Per (stream, boot), the clock epochs its packets, or its gaps' admission states, opened below the record.
    opened: BTreeMap<(u32, u64), BTreeSet<u64>>,
}

impl Judge {
    /// False: the record fails a check and is dropped.
    fn judge(&mut self, r: &mut Rec, first_missing: u64) -> bool {
        let hole = r.ord > first_missing;
        // `Some(true)` holds, `Some(false)` fails, `None` cannot be judged
        let judged: Option<bool> = match &r.body {
            Body::Meta { name, map } if name == "event_vision_sdk.source" => {
                let walk = unbase64(&map["walk"]);
                let digest = walk.as_deref().map(|w| unievent_contract::fnv1a(0xCBF2_9CE4_8422_2325, w));
                let bound = u64::from_str_radix(&map["contract"], 16).ok().filter(|&c| Some(c) == digest && map["contract"].len() == 16);
                match (dec(&map["stream"]), dec(&map["boot"]), bound) {
                    (Some(s), Some(b), Some(c)) if s <= u32::MAX as u64 => {
                        let decl = walk.as_deref().and_then(OwnedDecl::decode);
                        self.sources.entry((s as u32, b)).or_insert(Source { ord: r.ord, digest: c, decl, serial: map["serial"].clone() });
                        Some(true)
                    }
                    _ => Some(false),
                }
            }
            Body::Packet { stream, boot, bytes, .. } => {
                let contract = u64::from_le_bytes(bytes.get(72..80).and_then(|b| b.try_into().ok()).unwrap_or_default());
                match self.sources.get(&(*stream, *boot)) {
                    Some(s) => Some(s.ord < r.ord && s.digest == contract),
                    None => (!hole).then_some(false),
                }
            }
            Body::Json { t, value } => match t.as_str() {
                "recorder_gap" | "session_gap" | "termination" | "clock_map" => {
                    let key = boot_of(value);
                    let bound = key.is_some_and(|k| self.sources.contains_key(&k)) && (t != "clock_map" || clock_map_holds(value, key, &self.packets_of, &self.opened));
                    if t == "recorder_gap" && !witnesses_ordered(value) {
                        Some(false)
                    } else if bound {
                        Some(true)
                    } else {
                        (!hole).then_some(false)
                    }
                }
                "durable_up_to" => {
                    let (i, through) = (int(value, "sync_index"), int(value, "ord_through"));
                    let chain = self.failed_below.is_none() && i >= 1 && through < r.ord && (i == 1 || self.acks.get(&(i - 1)).is_some_and(|&(o, t0)| o < r.ord && t0 <= through));
                    let below_through = through < first_missing;
                    let streams = below_through.then(|| streams_hold(value, through, &self.owned, &self.firsts));
                    match (chain, streams) {
                        (true, Some(true)) => Some(true),
                        _ if hole => None,
                        _ => Some(false),
                    }
                }
                "durability_failed" => {
                    self.failed_below.get_or_insert(r.ord);
                    Some(true)
                }
                "closed" => match hole {
                    true => None,
                    false => Some(value["counts"].as_object().is_some_and(|c| {
                        c.len() == self.topics.len() && self.topics.iter().all(|(k, v)| c.get(k).and_then(Value::as_str).and_then(dec) == Some(*v))
                    })),
                },
                _ => Some(true),
            },
            _ => Some(true),
        };
        match judged {
            Some(true) => {}
            Some(false) => {}
            None => r.unverified = true,
        }
        if let (Body::Json { t, value }, Some(true) | None) = (&r.body, judged) {
            if t == "durable_up_to" {
                self.acks.insert(int(value, "sync_index"), (r.ord, int(value, "ord_through")));
            }
        }
        if judged == Some(false) {
            return false;
        }
        if !r.topic.is_empty() {
            *self.topics.entry(r.topic.clone()).or_default() += 1;
        }
        if let Body::Packet { stream, boot, bytes, .. } = &r.body {
            if let Some(seq) = owns(bytes) {
                let h = self.owned.entry((*stream, *boot)).or_default();
                if h.is_empty() {
                    self.firsts.push(r.ord);
                }
                let top = h.last().map_or(seq, |&(_, m)| m.max(seq));
                h.push((r.ord, top));
            }
            if let Ok(p) = Packet::decode_trusted(bytes) {
                self.packets_of.entry((*stream, *boot)).or_default().insert(r.ord, p.clock_epoch.0);
                self.opened.entry((*stream, *boot)).or_default().insert(p.clock_epoch.0);
            }
        }
        if let (Body::Json { t, value }, Some(true)) = (&r.body, judged) {
            if let (true, Some(key), Some(s)) = (t == "recorder_gap", boot_of(value), json::admission(&value["admission"])) {
                self.opened.entry(key).or_default().insert(s.epoch);
            }
        }
        true
    }
}

/// (2) K, (3) admission replay and labels per (stream, boot), clock mappings and durability, over the records the
/// cross-record checks kept, in ord order.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn settle(mut recs: Vec<Rec>, j: &Judge, mode: Mode, declarations: &[BackendContract], health_acks: &[(u64, u64)], stop: Stop, at: usize, offset_of: &dyn Fn(u64) -> usize)
    -> Result<(Vec<Rec>, u64, Vec<BootLabel>, bool, DurabilityLabel), ReadError> {
    let strict_err = |offset: usize, what| Err(ReadError::Strict { offset: offset as u64, what });
    // (2) K
    let present = Present { set: recs.iter().map(|r| r.ord).collect() };
    let k = present.first_missing() - 1;

    // (3) admission replay and labels, per (stream, boot)
    let mut boots: BTreeMap<(u32, u64), Vec<&Rec>> = BTreeMap::new();
    for r in &recs {
        match &r.body {
            Body::Packet { stream, boot, .. } => boots.entry((*stream, *boot)).or_default().push(r),
            Body::Json { t, value } if t == "termination" || t == "recorder_gap" || t == "session_gap" => {
                if let Some(key) = boot_of(value) {
                    boots.entry(key).or_default().push(r);
                }
            }
            Body::Meta { name, map } if name == "event_vision_sdk.source" => {
                if let (Some(s), Some(b)) = (dec(&map["stream"]), dec(&map["boot"])) {
                    if let Ok(s) = u32::try_from(s) {
                        boots.entry((s, b)).or_default();
                    }
                }
            }
            _ => {}
        }
    }
    let closed_rec = recs.iter().find(|r| r.ord <= k && matches!(&r.body, Body::Json { t, .. } if t == "closed"));
    let mut labels = Vec::new();
    let mut clocks: BTreeMap<(u32, u64), (BTreeMap<u64, u64>, BTreeMap<u64, u64>)> = BTreeMap::new();
    for ((stream, boot), rs) in &boots {
        let below: Vec<&Rec> = rs.iter().copied().filter(|r| r.ord <= k).collect();
        let src = j.sources.get(&(*stream, *boot));
        let host_differs = src.is_some_and(|s| declarations.iter().any(|d| d.identity.stream.0 == *stream && d.identity.boot.0 == *boot && d.digest() != s.digest));
        let rp = match src {
            Some(s) if !host_differs => s.decl.as_ref().map(|d| d.with(*stream, *boot, Some(&s.serial).filter(|x| !x.is_empty()).map(String::as_str), |d| replay(d, &below))),
            _ => None,
        };
        let r = rp.unwrap_or(Replay { failed: Some(src.map_or(0, |s| s.ord)), ..Replay::default() });
        let beyond = rs.iter().any(|r| r.ord > k);
        let uncertain = match (r.failed, r.end) {
            (Some(o), _) => Some(Cause::AdmissionFailed(o)),
            _ if r.session_gap => Some(Cause::RecordsMissing),
            _ if beyond => Some(Cause::RecordsMissing),
            _ if r.end_shed => Some(Cause::EndShed),
            (None, Some((last, Tail::Complete))) if last == r.frontier => None,
            (None, Some((last, Tail::Complete))) => Some(Cause::CommittedMissing { last_committed: last, last_owned: r.frontier }),
            (None, Some((_, Tail::Uncertain(_)))) => Some(Cause::EndUncertain),
            _ if r.died => Some(Cause::SourceDied),
            _ if closed_rec.is_some() => {
                Some(Cause::Stopped(closed_rec.and_then(|r| if let Body::Json { value, .. } = &r.body { value["reason"].as_str().map(str::to_string) } else { None }).unwrap_or_default()))
            }
            _ if stop == Stop::Invalid => Some(Cause::InvalidRecord),
            _ => Some(Cause::Cut),
        };
        if mode == Mode::Strict {
            if let Some(Cause::AdmissionFailed(o)) = uncertain {
                return strict_err(offset_of(o), "admission replay");
            }
        }
        let last_ord = below.last().map_or(0, |r| r.ord);
        labels.push(BootLabel { stream: *stream, boot: *boot, uncertain, last_ord, last_seq: r.last_seq, end_offset: at as u64 });
        clocks.insert((*stream, *boot), (r.epochs, r.admitted));
    }
    std::mem::drop(boots);
    let closed = closed_rec.is_some_and(|r| r.ord == k);
    // a clock mapping is verified only by what replay admitted below it: its epoch opened, its samples admitted
    // packets of that epoch (or "0", a shed one)
    for r in recs.iter_mut() {
        if let Body::Json { t, value } = &r.body {
            if t == "clock_map" {
                let replayed = boot_of(value).and_then(|k| clocks.get(&k)).is_some_and(|(epochs, admitted)| {
                    let epoch = int(value, "epoch");
                    epochs.get(&epoch).is_some_and(|&o| o < r.ord)
                        && value["samples"].as_array().is_some_and(|ss| ss.iter().all(|x| int(x, "ord") == 0 || admitted.get(&int(x, "ord")) == Some(&epoch)))
                });
                r.unverified |= !replayed;
            }
        }
    }

    let mut all_acks: Vec<(u64, u64)> = j.acks.iter().map(|(i, (_, t))| (*i, *t)).collect();
    all_acks.extend_from_slice(health_acks);
    all_acks.sort();
    let durability = if all_acks.is_empty() {
        DurabilityLabel::None
    } else {
        all_acks
            .iter()
            .find_map(|&(i, t)| (k < t).then_some(DurabilityLabel::AcknowledgedMissing { first_absent: k + 1, sync_index: i }))
            .unwrap_or(DurabilityLabel::Covered)
    };
    Ok((recs, k, labels, closed, durability))
}

/// What a walk has learned, kept between the steps of a [`Streaming`] read.
#[derive(Default)]
struct Parked {
    rid: Option<[u8; 16]>,
    channels: HashMap<u16, (String, String)>,
    ords: BTreeSet<u64>,
    at: HashMap<u64, usize>,
    chunks: HashMap<u64, (usize, usize)>,
    dups: Vec<Duplicate>,
    data_end: Option<(usize, u32)>,
    footer: Option<usize>,
    spent: u64,
    pinned: u64,
    version: Option<(u8, u8)>,
}

impl Parked {
    fn restore(&mut self, w: &mut Walk<'_>) {
        w.rid = self.rid;
        w.channels = std::mem::take(&mut self.channels);
        w.ords = std::mem::take(&mut self.ords);
        w.at = std::mem::take(&mut self.at);
        w.chunks = std::mem::take(&mut self.chunks);
        w.dups = std::mem::take(&mut self.dups);
        w.data_end = self.data_end;
        w.footer = self.footer;
        w.spent.set(self.spent);
        w.pinned.set(self.pinned);
        w.version.set(self.version);
    }

    fn park(w: &mut Walk<'_>) -> Parked {
        let (channels, ords, at) = (std::mem::take(&mut w.channels), std::mem::take(&mut w.ords), std::mem::take(&mut w.at));
        let (chunks, dups) = (std::mem::take(&mut w.chunks), std::mem::take(&mut w.dups));
        Parked { rid: w.rid, channels, ords, at, chunks, dups, data_end: w.data_end, footer: w.footer, spent: w.spent.get(), pinned: w.pinned.get(), version: w.version.get() }
    }
}

/// A point-in-time recovery read in step with its consumer (`verify_streaming`). The walk advances one top-level
/// record at a time; a record is checked across records once every ord below it is present, and records come out in
/// ord order up to that contiguous frontier. Everything above a missing ord is held until the walk ends, then
/// checked as unjudgeable where a check needs the missing record, exactly as [`recover`] does. [`Streaming::finish`]
/// completes K, admission replay and the labels over the records handed out. A record past the decode budget, or
/// an ord 0 found after records were handed out, is an error after those records.
pub struct Streaming {
    bytes: Vec<u8>,
    ws: Workspace,
    budget: DecodeBudget,
    parked: Parked,
    at: usize,
    end: Option<Stop>,
    unsupported: Option<UnsupportedVersion>,
    pending: BTreeMap<u64, Rec>,
    next: u64,
    handed: bool,
    judge: Judge,
}

impl Streaming {
    pub fn new(bytes: Vec<u8>, budget: DecodeBudget) -> Result<Streaming, ReadError> {
        if bytes.get(..8) != Some(&mcap::MAGIC[..]) {
            return Err(ReadError::Profile);
        }
        let ws = Workspace::new(budget.workspace);
        Ok(Streaming { bytes, ws, budget, parked: Parked::default(), at: 8, end: None, unsupported: None, pending: BTreeMap::new(), next: 1, handed: false, judge: Judge::default() })
    }

    pub fn recording_id(&self) -> [u8; 16] {
        self.parked.rid.unwrap_or_default()
    }

    /// Walks one top-level record, as [`Walk::run`] does.
    fn walk(&mut self) -> Result<(), ReadError> {
        let mut w = Walk::new(&self.bytes, false, self.budget, &self.ws);
        self.parked.restore(&mut w);
        let at = self.at;
        let stopped = match record_at(&self.bytes, at) {
            None => Some((at, if at >= self.bytes.len() && w.footer.is_some() { Stop::End } else { Stop::Cut }, "cut")),
            Some((op, body, end)) => match w.top(op, body, at) {
                Err(d) => Some((at, Stop::Invalid, d)),
                Ok(()) if op == mcap::FOOTER => Some((end, Stop::End, "")),
                Ok(()) => {
                    self.at = end;
                    None
                }
            },
        };
        for r in std::mem::take(&mut w.recs) {
            self.pending.insert(r.ord, r);
        }
        let over = w.over.get();
        self.parked = Parked::park(&mut w);
        if let Some((at, stop, defect)) = stopped {
            if defect == "profile" {
                return Err(ReadError::Profile);
            }
            if defect == OVER_BUDGET {
                return Err(ReadError::Budget { offset: at as u64, need: over.unwrap_or(0) });
            }
            self.unsupported = self.parked.version.filter(|_| defect == UNSUPPORTED).map(|(found, supported)| UnsupportedVersion { offset: at as u64, found, supported });
            self.at = at;
            self.end = Some(stop);
        }
        Ok(())
    }

    /// The next record in ord order that passes the cross-record checks, or `None` once the walk has ended and every
    /// held record was handed out.
    pub fn pull(&mut self) -> Result<Option<Rec>, ReadError> {
        loop {
            let first_missing = match self.pending.first_key_value() {
                Some((&o, _)) if o < self.next && self.handed => return Err(ReadError::Strict { offset: self.at as u64, what: "ord 0 after later ords were handed out" }),
                Some((&o, _)) if o <= self.next => u64::MAX,
                Some(_) if self.end.is_some() => self.next,
                None if self.end.is_some() => return Ok(None),
                _ => {
                    self.walk()?;
                    continue;
                }
            };
            let Some((o, mut r)) = self.pending.pop_first() else { continue };
            if o == self.next {
                self.next += 1;
            }
            self.handed = true;
            if self.judge.judge(&mut r, first_missing) {
                return Ok(Some(r));
            }
        }
    }

    /// Completes the read after [`Streaming::pull`] returned `None`; `records` are what it handed out, in order.
    pub fn finish(self, records: Vec<Rec>) -> Result<Recovery, ReadError> {
        let (at, stop) = (self.at, self.end.unwrap_or(Stop::Cut));
        let offset_of = |ord: u64| self.parked.at.get(&ord).copied().unwrap_or(at);
        let (records, k, boots, closed, durability) = settle(records, &self.judge, Mode::PointInTime, &[], &[], stop, at, &offset_of)?;
        let retained = self.parked.spent + self.parked.pinned;
        Ok(Recovery { recording_id: self.recording_id(), records, k, boots, closed, durability, stop, end_offset: at as u64, holes: Vec::new(), duplicates: self.parked.dups.clone(), over_budget: Vec::new(), retained, unsupported: self.unsupported })
    }
}

impl Recovery {
    /// What a [`Streaming`] read claims before it ends: the records so far, nothing closed, no boot labelled.
    pub fn unsettled(records: Vec<Rec>) -> Recovery {
        Recovery { recording_id: [0; 16], records, k: 0, boots: Vec::new(), closed: false, durability: DurabilityLabel::None, stop: Stop::End, end_offset: 0, holes: Vec::new(), duplicates: Vec::new(), over_budget: Vec::new(), retained: 0, unsupported: None }
    }
}

/// What salvage's scan finds at a candidate offset.
enum Region {
    /// Valid records start here.
    Yes,
    No,
    /// A candidate whose read needs this many bytes past the budget.
    Over(u64),
}

/// Whether salvage can resume at `o`: a record there, and for a Channel record the one after it, yields valid
/// records (Chunk, Message and Metadata records stand alone; a Channel carries no content of its own).
fn region_at(w: &Walk, o: usize) -> Region {
    let over = |p: &Walk| Region::Over(p.over.get().unwrap_or(0));
    let partial = |p: &mut Walk| match p.partial(o) {
        Ok(r) if !r.is_empty() => Region::Yes,
        Ok(_) => Region::No,
        Err(_) => over(p),
    };
    let mut p = w.probe();
    let Some((op, body, end)) = record_at(w.b, o) else {
        // a chunk the input cuts: its records up to the cut
        return if w.b.get(o) == Some(&mcap::CHUNK) { partial(&mut p) } else { Region::No };
    };
    if !matches!(op, mcap::CHUNK | mcap::METADATA | mcap::MESSAGE | mcap::CHANNEL) {
        return Region::No;
    }
    match p.top(op, body, o) {
        Err(OVER_BUDGET) => return over(&p),
        // an invalid chunk: its records up to its first defect
        Err(_) if op == mcap::CHUNK => return partial(&mut w.probe()),
        Err(_) => return Region::No,
        Ok(()) => {}
    }
    let found = if op == mcap::CHANNEL {
        match record_at(w.b, end) {
            Some((op @ (mcap::CHUNK | mcap::MESSAGE), b, _)) => match p.top(op, b, end) {
                Err(OVER_BUDGET) => return over(&p),
                r => r.is_ok() && !p.recs.is_empty(),
            },
            _ => false,
        }
    } else {
        !p.recs.is_empty()
    };
    if found { Region::Yes } else { Region::No }
}

/// `witnesses`' own order: seqs strictly increase; each `lost` range is `[first, last]` with `last` the seq before
/// its packet's or its own (a bare heartbeat), above the previous object's seq; each extent non-empty.
fn witnesses_ordered(gap: &Value) -> bool {
    let Some(ws) = gap["witnesses"].as_array() else { return false };
    let mut prev: Option<u64> = None;
    ws.iter().all(|w| {
        let Some(w) = json::witness(w) else { return false };
        let ok = prev.is_none_or(|p| w.seq > p)
            && w.lost.is_none_or(|(a, b)| a <= b && prev.is_none_or(|p| a > p) && (b.checked_add(1) == Some(w.seq) || b == w.seq))
            && w.extent.is_none_or(|e| match e {
                unievent_contract::ByteWitness::Missing { start, end } | unievent_contract::ByteWitness::Overlap { start, end } => start < end,
            });
        prev = Some(w.seq);
        ok
    })
}

/// `clock_map`'s own checks: its epoch opened in that boot below it (by a packet or a gap's admission state),
/// `tick_from ≤ tick_to`, each bracket ordered, each sample a packet of that boot and epoch below it (or "0" for a
/// shed one), and no samples only with unbounded uncertainty.
fn clock_map_holds(v: &Value, key: Option<(u32, u64)>, packets: &BTreeMap<(u32, u64), BTreeMap<u64, u64>>, opened: &BTreeMap<(u32, u64), BTreeSet<u64>>) -> bool {
    let Some(samples) = v["samples"].as_array() else { return false };
    let epoch = int(v, "epoch");
    let of_boot = key.and_then(|k| packets.get(&k));
    key.and_then(|k| opened.get(&k)).is_some_and(|e| e.contains(&epoch))
        && int(v, "tick_from") <= int(v, "tick_to")
        && (!samples.is_empty() || v["uncertainty_ns"].is_null())
        && samples.iter().all(|s| {
            let ord = int(s, "ord");
            int(s, "before_ns") <= int(s, "after_ns") && (ord == 0 || of_boot.and_then(|p| p.get(&ord)) == Some(&epoch))
        })
}

/// `durable_up_to.streams`: exactly the boots owning a seq at `ord ≤ ord_through`, each with its highest. The
/// owning histories hold running maxima in ord order, so each check is a binary search; every probe of a history is
/// counted with the ord lookups.
fn streams_hold(v: &Value, through: u64, owned: &BTreeMap<(u32, u64), Vec<(u64, u64)>>, firsts: &[u64]) -> bool {
    let probe = |o: u64| {
        LOOKUPS.with(|n| n.set(n.get() + 1));
        o <= through
    };
    let Some(got) = v["streams"].as_array() else { return false };
    let mut seen = BTreeSet::new();
    got.len() == firsts.partition_point(|&o| probe(o))
        && got.iter().all(|x| {
            let (Some(key), Some(seq)) = (boot_of(x), x["seq_through"].as_str().and_then(dec)) else { return false };
            let h = owned.get(&key).map_or(&[][..], Vec::as_slice);
            let i = h.partition_point(|&(o, _)| probe(o));
            seen.insert(key) && i > 0 && h[i - 1].1 == seq
        })
}

#[derive(Default)]
struct Replay {
    failed: Option<u64>,
    end: Option<(u64, Tail)>,
    died: bool,
    session_gap: bool,
    end_shed: bool,
    /// The last seq owned or accounted: by a returned packet, or by a gap's admission state.
    frontier: u64,
    /// Accounted supervisor positions after End, separate from the boot's packet sequence frontier.
    boundary_frontier: u64,
    last_seq: BTreeMap<String, u64>,
    /// Each clock epoch an admitted packet or an accepted gap state opened, with the first ord that did.
    epochs: BTreeMap<u64, u64>,
    /// The clock epoch of each admitted packet, by ord.
    admitted: BTreeMap<u64, u64>,
}

/// Admission replay of one boot's records below K, in ord order, on its declaration (section 8).
fn replay(d: &BackendContract, below: &[&Rec]) -> Replay {
    let mut a = Admission::new(d);
    let mut r = Replay::default();
    for x in below {
        let fail = match &x.body {
            Body::Packet { bytes, .. } => match Packet::decode_trusted(bytes) {
                Err(_) => true,
                // A heartbeat owns no seq, but still names the latest publication at its arrival. It may repeat
                // an explicit loss frontier; an owning packet must follow it, and neither may move behind it.
                Ok(p) if p.seq < r.frontier || (!bare(&p) && p.seq == r.frontier) => true,
                Ok(p) if matches!(p.record, Record::End { last_committed_seq, tail: Tail::Complete } if last_committed_seq < r.frontier) => true,
                Ok(p) => {
                    if matches!(a.admit(&p), Verdict::Refused(_)) {
                        true
                    } else {
                        r.epochs.entry(p.clock_epoch.0).or_insert(x.ord);
                        r.admitted.insert(x.ord, p.clock_epoch.0);
                        if let Record::End { last_committed_seq, tail } = p.record {
                            r.end = Some((last_committed_seq, tail));
                        } else if !bare(&p) {
                            r.frontier = r.frontier.max(p.seq);
                            r.last_seq.insert(x.topic.rsplit('/').next().unwrap_or("").to_string(), p.seq);
                        }
                        false
                    }
                }
            },
            Body::Json { t, value } if t == "session_gap" => {
                r.session_gap = true;
                let first = int(value, "first");
                let last = int(value, "last");
                if value["between_boots"] == true {
                    // A declared supervisor boundary follows End; it owns no packet sequence in that boot.
                    let invalid = !a.state().ended || value["by"] != "source"
                        || a.state().seq.max(r.boundary_frontier).checked_add(1) != Some(first) || last < first;
                    if !invalid { r.boundary_frontier = last; }
                    invalid
                } else {
                    let invalid = a.state().ended || first <= r.frontier.max(a.state().seq);
                    r.frontier = r.frontier.max(last);
                    invalid
                }
            },
            Body::Json { t, value } if t == "recorder_gap" => match gap_resume(&a, value) {
                // the episode resumes admission at its stored state, reachable from the replay's
                Some(next) => {
                    a = next;
                    r.epochs.entry(a.state().epoch).or_insert(x.ord);
                    r.frontier = r.frontier.max(a.state().seq);
                    r.end_shed |= a.state().ended;
                    false
                }
                None => true,
            },
            Body::Json { t, value, .. } => {
                r.died = true;
                if value["between_boots"] == true {
                    t != "termination" || !a.state().ended || value["observer"] != "session"
                        || int(value, "last_admitted_seq") != a.state().seq.max(r.boundary_frontier)
                } else {
                    int(value, "last_admitted_seq") != a.state().seq.max(r.frontier) || r.end.is_some()
                }
            }
            _ => false,
        };
        if fail {
            r.failed = Some(x.ord);
            break;
        }
    }
    r
}

/// A `recorder_gap`'s admission state, if it passes the checks against the replay's state `a`: its witnesses inside
/// the episode (seqs above the frontier f, up to the stored seq), at most one per shed record, and the step passing
/// [`Admission::resume`] with the seqs their `lost` ranges name and the shed records they show own no seq (a bare
/// heartbeat's witness: its range ends at its own seq). Each witness falls in one class, so the gap always tells
/// the two apart.
/// Resume admission at a CRC-validated recovered `recorder_gap` JSON record. The caller selects the matching
/// stream/boot declaration. Invalid member types, unordered witnesses, or an unreachable state return `None`.
/// A session-only gap has no admission snapshot and must instead retain its current state and uncertainty.
pub fn resume_gap<'a>(a: &Admission<'a>, v: &Value) -> Option<Admission<'a>> {
    let object = v.as_object()?;
    if v["t"] != "recorder_gap" || !json::members("recorder_gap")?.iter().all(|k| object.contains_key(*k))
        || !json::typed("recorder_gap", object) || !witnesses_ordered(v) {
        return None;
    }
    gap_resume(a, v)
}

fn gap_resume<'a>(a: &Admission<'a>, v: &Value) -> Option<Admission<'a>> {
    let (f, s) = (a.state().seq, json::admission(&v["admission"])?);
    let ws: Vec<json::Witness> = v["witnesses"].as_array()?.iter().map(json::witness).collect::<Option<_>>()?;
    let shed = v["records"].as_str().and_then(dec)?;
    let inside = ws.iter().all(|w| w.seq > f && w.seq <= s.seq && w.lost.is_none_or(|(a, _)| a > f));
    let lost = ws.iter().filter_map(|w| w.lost).try_fold(0u64, |n, (x, y)| n.checked_add(y.checked_sub(x)?.checked_add(1)?))?;
    if !inside || ws.len() as u64 > shed {
        return None;
    }
    let bare = ws.iter().filter(|w| w.lost.is_some_and(|(_, b)| b == w.seq)).count() as u64;
    a.resume(s, shed, lost, bare).ok()
}

/// Strict's summary checks: the Footer's CRC and offsets, then every summary record against the data section
/// (Schema and Channel copies, Statistics, Chunk, Message and Metadata indexes, summary offsets). The error names
/// the offset of the record that disagrees.
fn summary(b: &[u8], w: &Walk, de: usize) -> Result<(), (usize, Defect)> {
    let l = w.layout.as_ref().ok_or((de, "summary"))?;
    // each chunk's time bounds are its messages' (the Chunk Index must repeat them, below)
    for ch in &l.chunks {
        let mut ts = ch.index.values().flatten().map(|(t, _)| *t);
        if let Some(t0) = ts.next() {
            if ts.fold((t0, t0), |(a, z), t| (a.min(t), z.max(t))) != ch.times {
                return Err((ch.at, "chunk times"));
            }
        }
    }
    let f = w.footer.ok_or((de, "no footer"))?;
    let start = de + 13;
    if f + 29 + 8 != b.len() || b[b.len() - 8..] != mcap::MAGIC {
        return Err((f, "footer position"));
    }
    let mut c = Cur::new(&b[f + 9..f + 29]);
    let (ss, (so, crc)) = c.u64().zip(c.u64().zip(c.u32())).ok_or((f, "footer"))?;
    if ss != start as u64 || so < ss || so > f as u64 {
        return Err((f, "footer offsets"));
    }
    if crate::crc32(&b[start..f + 25]) != crc {
        return Err((f, "footer summary crc"));
    }
    // the summary records, grouped by opcode as summary offsets name them
    let (so, mut at) = (so as usize, start);
    let mut groups: Vec<(u8, usize, usize)> = Vec::new();
    let (mut schemas, mut channels, mut stats, mut chunk_ix, mut meta_ix) = (BTreeMap::new(), BTreeMap::new(), Vec::new(), Vec::new(), Vec::new());
    while at < so {
        let (op, body, end) = record_at(&b[..so], at).ok_or((at, "summary record"))?;
        match groups.last_mut() {
            Some(g) if g.0 == op => g.2 = end - g.1,
            _ => groups.push((op, at, end - at)),
        }
        let rec = &b[at..end];
        let mut c = Cur::new(body);
        match op {
            mcap::SCHEMA => _ = schemas.insert(c.u16().ok_or((at, "schema"))?, (at, rec)),
            mcap::CHANNEL => _ = channels.insert(c.u16().ok_or((at, "channel"))?, (at, rec)),
            mcap::STATISTICS => stats.push((at, body)),
            mcap::CHUNK_INDEX => chunk_ix.push((at, body)),
            mcap::METADATA_INDEX => meta_ix.push((at, body)),
            _ => return Err((at, "summary record")),
        }
        at = end;
    }
    let mut offsets = Vec::new();
    while at < f {
        let (op, body, end) = record_at(&b[..f], at).ok_or((at, "summary offset"))?;
        let mut c = Cur::new(body);
        let o = c.u8().zip(c.u64()).zip(c.u64()).filter(|_| op == mcap::SUMMARY_OFFSET && c.done()).ok_or((at, "summary offset"))?;
        offsets.push((at, ((o.0).0, (o.0).1 as usize, o.1 as usize)));
        at = end;
    }
    if offsets.len() != groups.len() {
        return Err((so, "summary offsets"));
    }
    if let Some((o, _)) = offsets.iter().zip(&groups).find(|((_, x), g)| x != *g) {
        return Err((o.0, "summary offset"));
    }
    for (copies, data, what) in [(&schemas, &l.schemas, "summary schema"), (&channels, &l.channels, "summary channel")] {
        if let Some((o, _)) = copies.values().find(|(_, r)| !data.values().any(|d| d == r)) {
            return Err((*o, what));
        }
        if copies.len() != data.len() {
            return Err((start, what));
        }
    }
    let [(sat, s)] = stats[..] else { return Err((start, "statistics")) };
    let mut want = mcap::Body::default();
    want.u64(l.messages).u16(l.schemas.len() as u16).u32(l.channels.len() as u32).u32(0).u32(l.metadata.len() as u32).u32(l.chunks.len() as u32);
    want.u64(l.times.map_or(0, |t| t.0)).u64(l.times.map_or(0, |t| t.1));
    let mut m = mcap::Body::default();
    l.per_channel.iter().for_each(|(ch, n)| _ = m.u16(*ch).u64(*n));
    want.bytes(&m.0);
    if s != want.0 {
        return Err((sat, "statistics"));
    }
    if chunk_ix.len() != l.chunks.len() {
        return Err((start, "chunk index count"));
    }
    for ((cat, ci), ch) in chunk_ix.iter().zip(&l.chunks) {
        let mut offs = mcap::Body::default();
        ch.indexes.iter().for_each(|(o, _, id, _)| _ = offs.u16(*id).u64(*o as u64));
        let mut e = mcap::Body::default();
        e.u64(ch.times.0).u64(ch.times.1).u64(ch.at as u64).u64(ch.len as u64).bytes(&offs.0);
        e.u64(ch.indexes.iter().map(|x| x.1 as u64).sum()).str(&ch.compression).u64(ch.sizes.0).u64(ch.sizes.1);
        if *ci != e.0 {
            return Err((*cat, "chunk index"));
        }
        // the Message Index that disagrees, or the chunk when a channel has none
        let mut seen = BTreeSet::new();
        if let Some(x) = ch.indexes.iter().find(|(_, _, id, v)| !seen.insert(*id) || ch.index.get(id) != Some(v)) {
            return Err((x.0, "message index"));
        }
        if seen.len() != ch.index.len() {
            return Err((ch.at, "message index"));
        }
    }
    if meta_ix.len() != l.metadata.len() {
        return Err((start, "metadata index count"));
    }
    for ((mat, mi), (o, len, name)) in meta_ix.iter().zip(&l.metadata) {
        if *mi != mcap::Body::default().u64(*o as u64).u64(*len as u64).str(name).0 {
            return Err((*mat, "metadata index"));
        }
    }
    Ok(())
}

impl std::fmt::Display for ReadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Profile => f.write_str("not a event-vision-sdk archive"),
            Self::Strict { offset, what } => write!(f, "archive defect at byte {offset}: {what}"),
            Self::Budget { offset, need } => write!(f, "archive record at byte {offset} needs {need} bytes beyond decode budget"),
            Self::Version(u) => write!(f, "{u} at byte {}", u.offset),
        }
    }
}
impl std::error::Error for ReadError {}
