//! Archive test inputs (B3): two declared sources, contract packets built as admission sees them, and a session
//! stand-in that admits each frame and records it, keeping the admission log the archive must reproduce.

use std::collections::BTreeMap;
use std::io;
use unievent_contract::{
    Acquisition, Admission, BackendContract, Boundary, ClockContract, Coverage, Entries, Extension, Extensions, Identity,
    Integrity, Observation, Packet, Preservation, Progress, Record, Resources, StreamTail as Tail, Verdict,
};
use unievent_core::{BootId, ClockEpochId, ConfigEpochId, ConfigRef, StreamId};
use unievent_record::{crc32, mcap, violation_code, wire_code, Crc, Recorder, Settings, StorageDecl};

/// A declaration of `stream` and `boot`; `covered` selects payload CRC coverage of RawPackets.
pub fn declaration(stream: u32, boot: u64, covered: bool) -> BackendContract<'static> {
    BackendContract {
        identity: Identity { stream: StreamId(stream), boot: BootId(boot), sensor: "GenX320", serial: Some("S-1"), versions: &[] },
        acquisition: Acquisition { boundary: Boundary::SensorWords, format: "EVT21", preservation: Preservation::ByteExact, aux: &[] },
        observation: Observation { counters: &[], blind_spots: &[] },
        clock: ClockContract { tick_hz: 0, epochs: &[], lateness: None, host_stamps: None },
        configuration: &[],
        resources: Resources { max_rate: None, scratch: &[], bus: "test", memory: "owned", max_packet: 1 << 20 },
        integrity: Integrity { raw: if covered { Coverage::Packet } else { Coverage::Header }, decoded: Coverage::Packet },
    }
}

/// Legacy v1.0 fixture bytes of a packet of `d` at `seq`, with `extensions` (kind, critical, body).
/// Every kind keeps minor 0 so the immutable archive fixture retains its original packet bytes and CRCs.
pub fn wire(d: &BackendContract, seq: u64, record: Record, extensions: &[(u16, bool, &[u8])]) -> Vec<u8> {
    wire_version(d, seq, record, extensions, false)
}

/// Current v1.1 packet bytes from a source declaring complete CRC coverage. Unlike [`wire`], these exercise
/// current packet encoding and archive preservation without changing the legacy fixture inputs.
pub fn wire_current(d: &BackendContract, seq: u64, record: Record, extensions: &[(u16, bool, &[u8])]) -> Vec<u8> {
    assert!(d.integrity.raw == Coverage::Packet && d.integrity.decoded == Coverage::Packet, "current sources declare payload coverage");
    wire_version(d, seq, record, extensions, true)
}

fn wire_version(d: &BackendContract, seq: u64, record: Record, extensions: &[(u16, bool, &[u8])], current_minor: bool) -> Vec<u8> {
    let ext: Vec<Extension> = extensions.iter().map(|&(kind, critical, body)| Extension { kind, critical, body }).collect();
    let coverage = match record {
        Record::RawPacket(_) => d.integrity.raw,
        _ => Coverage::Packet,
    };
    let p = Packet {
        stream: d.identity.stream,
        boot: d.identity.boot,
        contract: d.digest(),
        seq,
        clock_epoch: ClockEpochId(0),
        tick_hz: 0,
        ticks: None,
        config: ConfigRef::Transition(ConfigEpochId(0)),
        coverage,
        evidence: Entries::from(&[][..]),
        extensions: Extensions::from(&ext[..]),
        record,
    };
    // The production encoder always writes v1.1 with payload coverage; only fixture construction downgrades it.
    let current = Packet { coverage: Coverage::Packet, ..p };
    let mut out = vec![0; current.encode(&mut []).err().map_or(0, |e| match e {
        unievent_contract::WireError::TooShort { needed } => needed,
        _ => 0,
    })];
    let n = current.encode(&mut out).expect("a valid test packet");
    out.truncate(n);
    if !current_minor {
        out[15] = 0;
        if coverage == Coverage::Header { out[12] &= !4; }
        let crc = unievent_contract::Packet::sealing_crc(&out[..n - 4]).unwrap();
        out[n - 4..].copy_from_slice(&crc.to_le_bytes());
    }
    out
}

/// Marks the first extension of a frame (no counter entries) critical, with its CRC trailer recomputed: the frame a
/// producer with a newer critical extension sends.
pub fn make_critical(f: &mut [u8]) {
    f[82] = 1;
    let header_len = u16::from_le_bytes([f[6], f[7]]) as usize;
    let n = f.len();
    let covered = if f[12] & 4 != 0 { n - 4 } else { header_len };
    let crc = unievent_record::Crc::c().update(&f[..covered]).value();
    f[n - 4..].copy_from_slice(&crc.to_le_bytes());
}

/// A RawPacket whose payload starts at source byte `offset`.
pub fn raw_at(d: &BackendContract, seq: u64, payload: &[u8], offset: u64) -> Vec<u8> {
    wire(d, seq, Record::RawPacket(payload), &[(Extension::SOURCE_OFFSET, false, &offset.to_le_bytes())])
}

pub fn end(d: &BackendContract, seq: u64, last: u64, tail: Tail) -> Vec<u8> {
    wire(d, seq, Record::End { last_committed_seq: last, tail }, &[])
}

pub fn heartbeat(d: &BackendContract, seq: u64) -> Vec<u8> {
    wire(d, seq, Record::Progress(Progress::Heartbeat), &[])
}

/// One record as admission handed it to the recorder: the lane, the ord the recorder gave it, its arrival stamp
/// and its bytes (a packet's wire bytes, or a refused frame with its code).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Logged {
    pub ord: u64,
    pub arrival_ns: u64,
    pub refused: Option<u16>,
    pub bytes: Vec<u8>,
}

/// The session stand-in: admission per (stream, boot), then the recorder.
pub struct Session<'d> {
    pub rec: Recorder<Vec<u8>>,
    admissions: Vec<((u32, u64), Admission<'d>)>,
    pub log: Vec<Logged>,
    clock: u64,
}

/// Settings for small test archives: chunks of `chunk` bytes of charge, syncs at every chunk, a 64 KiB probe.
pub fn small(chunk: u64) -> Settings {
    Settings {
        chunk_raw_bytes: chunk,
        level: unievent_record::Level::Chunk,
        storage: StorageDecl { probe_bytes: 64 << 10, ..StorageDecl::default() },
        ..Settings::default()
    }
}

/// A probe target that keeps nothing.
pub struct NullProbe;

impl unievent_record::Probe for NullProbe {
    fn elapsed(&self, _: std::time::Instant) -> std::time::Duration { std::time::Duration::from_nanos(1) }
    fn write_all(&mut self, _: &[u8]) -> io::Result<()> {
        Ok(())
    }
    fn sync_data(&mut self) -> io::Result<()> {
        Ok(())
    }
}

pub const RECORDING_ID: [u8; 16] = *b"event-sdk-test01";

impl<'d> Session<'d> {
    pub fn open(settings: Settings, sources: &'d [BackendContract<'d>]) -> Self {
        let _runtime = unievent_record::seam::deterministic();
        let mut rec = Recorder::open(Vec::new(), settings, &mut NullProbe, RECORDING_ID, 1_700_000_000_000_000_000, 5).expect("open");
        for d in sources {
            rec.source(d, 1000).expect("source");
        }
        let admissions = sources.iter().map(|d| ((d.identity.stream.0, d.identity.boot.0), Admission::new(d))).collect();
        Session { rec, admissions, log: Vec::new(), clock: 1000 }
    }

    /// Delivers one frame from the transport bound to `stream`: decoded, admitted by its source's admission, and
    /// recorded on its packet lane or on `refused`. Returns the verdict, or the wire error.
    pub fn deliver(&mut self, stream: u32, frame: &[u8]) -> Result<Verdict, unievent_contract::WireError> {
        self.clock += 37;
        let t = self.clock;
        let verdict = Packet::decode(frame).map(|p| {
            let a = self.admissions.iter_mut().find(|a| a.0 == (p.stream.0, p.boot.0));
            a.map_or(Verdict::Refused(unievent_contract::Violation::Source), |a| a.1.admit(&p))
        });
        let code = match &verdict {
            Ok(Verdict::Admitted { .. }) => None,
            Ok(Verdict::Refused(v)) => Some(violation_code(v)),
            Err(e) => Some(wire_code(e)),
        };
        let ord = match code {
            None => self.rec.packet(frame, t).map_err(|e| format!("{e:?}")).expect("record"),
            Some(c) => self.rec.refused(stream, c, frame, t).expect("record"),
        };
        self.log.push(Logged { ord, arrival_ns: t, refused: code, bytes: frame.to_vec() });
        verdict
    }

    /// Closes the recording and returns its bytes.
    pub fn close(self) -> Vec<u8> {
        let t = self.clock + 1;
        self.rec.close(unievent_record::CloseReason::Stop, t).expect("close").0
    }
}

// ---- CRC-valid rewrites, to build the damage recovery must judge (a CRC is not a MAC: section 0) ----

/// The top-level records of an MCAP file from offset 8: `(offset, opcode, end)`, up to the first that does not parse.
pub fn records(f: &[u8]) -> Vec<(usize, u8, usize)> {
    let mut out = Vec::new();
    let mut at = 8;
    while let Some((op, _, end)) = mcap::record_at(f, at) {
        out.push((at, op, end));
        at = end;
    }
    out
}

/// The JSON record text for `prefix` (every byte before `,"crc32c"`), signed with [`RECORDING_ID`].
pub fn signed_json(prefix: &str) -> Vec<u8> {
    let crc = Crc::c().update(&RECORDING_ID).update(prefix.as_bytes()).value();
    format!("{prefix},\"crc32c\":\"{crc:08x}\"}}").into_bytes()
}

/// Rewrites message data in every uncompressed chunk: `edit` returns the new data or `None` to keep it. Each chunk
/// is rebuilt with its CRC recomputed, so only the summary (strict) can tell.
pub fn rewrite_messages(f: &[u8], edit: &mut dyn FnMut(&[u8]) -> Option<Vec<u8>>) -> Vec<u8> {
    rewrite_messages_on(f, &mut |_, data| edit(data).map(|d| (None, d)))
}

/// [`rewrite_messages`] where `edit` sees each message's channel and may also move it to another channel.
pub fn rewrite_messages_on(f: &[u8], edit: &mut dyn FnMut(u16, &[u8]) -> Option<(Option<u16>, Vec<u8>)>) -> Vec<u8> {
    let mut out = f[..8].to_vec();
    for (at, op, end) in records(f) {
        let body = &f[at + 9..end];
        if op != mcap::CHUNK {
            out.extend_from_slice(&f[at..end]);
            continue;
        }
        let mut c = mcap::Cur::new(body);
        let (start, stop) = (c.u64().unwrap(), c.u64().unwrap());
        let (_, _, _) = (c.u64(), c.u32(), c.str());
        let n = c.u64().unwrap() as usize;
        let inner = c.take(n).unwrap();
        let mut recs = Vec::new();
        let mut i = 0;
        while let Some((iop, ib, iend)) = mcap::record_at(inner, i) {
            let mut b = mcap::Body::default();
            if iop == mcap::MESSAGE {
                let ch = u16::from_le_bytes([ib[0], ib[1]]);
                let (to, new) = edit(ch, &ib[22..]).map_or((ch, None), |(to, d)| (to.unwrap_or(ch), Some(d)));
                b.u16(to).raw(&ib[2..22]).raw(new.as_deref().unwrap_or(&ib[22..]));
                recs.extend_from_slice(&b.record(iop));
            } else {
                recs.extend_from_slice(&inner[i..iend]);
            }
            i = iend;
        }
        let mut b = mcap::Body::default();
        b.u64(start).u64(stop).u64(recs.len() as u64).u32(crc32(&recs)).str("").u64(recs.len() as u64).raw(&recs);
        out.extend_from_slice(&b.record(mcap::CHUNK));
    }
    out
}

/// The file with a top-level Channel record `id` (`topic`, message encoding `encoding`) before its first chunk.
pub fn add_channel(f: &[u8], id: u16, topic: &str, encoding: &str) -> Vec<u8> {
    let first = records(f).into_iter().find(|r| r.1 == mcap::CHUNK).map_or(f.len(), |r| r.0);
    let ch = mcap::Body::default().u16(id).u16(0).str(topic).str(encoding).map(&BTreeMap::new()).record(mcap::CHANNEL);
    [&f[..first], &ch[..], &f[first..]].concat()
}

/// Rewrites the profile Metadata records `edit` changes (it returns true), re-signed.
pub fn rewrite_metadata(f: &[u8], edit: &mut dyn FnMut(&str, &mut BTreeMap<String, String>) -> bool) -> Vec<u8> {
    let mut out = f[..8].to_vec();
    for (at, op, end) in records(f) {
        let mut c = mcap::Cur::new(&f[at + 9..end]);
        let parsed = (op == mcap::METADATA).then(|| (c.str().unwrap().to_string(), c.map().unwrap()));
        let Some((name, entries)) = parsed else {
            out.extend_from_slice(&f[at..end]);
            continue;
        };
        let mut map: BTreeMap<String, String> = entries.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
        if !edit(&name, &mut map) {
            out.extend_from_slice(&f[at..end]);
            continue;
        }
        let mut crc = Crc::c();
        crc.update(&RECORDING_ID);
        for (k, v) in map.iter().filter(|(k, _)| *k != "crc32c") {
            crc.update(&(k.len() as u32).to_le_bytes()).update(k.as_bytes()).update(&(v.len() as u32).to_le_bytes()).update(v.as_bytes());
        }
        map.insert("crc32c".into(), format!("{:08x}", crc.value()));
        out.extend_from_slice(&mcap::Body::default().str(&name).map(&map).record(mcap::METADATA));
    }
    out
}

/// The file as a tool that unchunks it writes it: each chunk's records at top level, its message indexes dropped.
pub fn unchunk(f: &[u8]) -> Vec<u8> {
    let mut out = f[..8].to_vec();
    for (at, op, end) in records(f) {
        match op {
            mcap::CHUNK => {
                let mut c = mcap::Cur::new(&f[at + 9..end]);
                let _ = (c.u64(), c.u64(), c.u64(), c.u32(), c.str());
                let n = c.u64().unwrap() as usize;
                out.extend_from_slice(c.take(n).unwrap());
            }
            mcap::MESSAGE_INDEX => {}
            _ => out.extend_from_slice(&f[at..end]),
        }
    }
    out
}
