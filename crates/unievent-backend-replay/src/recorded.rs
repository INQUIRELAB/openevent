//! Recorded-delivery mode. Replays CRC-checked archive records with their original packet
//! bytes, ordinals, arrival stamps and gap evidence. It does not synthesize sensor packets.
//!
//! Recovery is bounded to a metadata prefix plus one MCAP record/chunk. Full-file summary,
//! durability and cross-record recovery labels remain the job of `unievent_record::recover`.
//! Marked supervisor boundaries after End retain a separate frontier; they never create packet sequences in the
//! ended boot. Unmarked post-End gaps/observers remain invalid, and marked observers must name that exact frontier.

use std::io;
use std::collections::BTreeMap;
use unievent_contract::{Admission, AdmissionState, Packet, TxState, Verdict};
use unievent_record::{OwnedDeclaration, JsonValue};
use unievent_record::{mcap, recover_within, Body, DecodeBudget, Mode, Rec, Stop};

/// Explicit ceilings, independent of file length. Exceeding one fails the reader.
#[derive(Clone, Copy, Debug)]
pub struct ReplayLimits {
    /// Header/schema/channel/source metadata retained for decoding later chunks.
    pub metadata_bytes: usize,
    /// Largest stored top-level MCAP record, header included.
    pub record_bytes: usize,
    /// Decoded records retained from one chunk, including recovery overhead.
    pub retained_bytes: u64,
    /// Codec and recovery scratch for one chunk.
    pub workspace_bytes: u64,
}
impl Default for ReplayLimits {
    fn default() -> Self {
        Self { metadata_bytes: 1 << 20, record_bytes: 8 << 20, retained_bytes: 32 << 20, workspace_bytes: 128 << 20 }
    }
}

/// A streaming iterator over recorded deliveries. Packet bodies are exactly the wire packets
/// admitted at capture; JSON bodies include recorder/session gaps and termination evidence.
/// An error is terminal and marks every known source uncertain, including a source whose End
/// preceded damage or a cut before DataEnd. The caller owns each returned record and its retention policy.
/// A cut archive returns its valid prefix, then an `UnexpectedEof` error; it never invents End.
pub struct RecordedReplay<'a> {
    bytes: &'a [u8],
    limits: ReplayLimits,
    at: usize,
    prefix: Vec<u8>,
    ready: std::vec::IntoIter<Rec>,
    last_ord: u64,
    done: bool,
    sources: BTreeMap<(u32, u64), Source>,
}
struct Source { declaration: OwnedDeclaration, state: AdmissionState, uncertain: bool, frontier: u64, boundary_frontier: u64 }
impl<'a> RecordedReplay<'a> {
    pub fn open(bytes: &'a [u8], limits: ReplayLimits) -> io::Result<Self> {
        if bytes.get(..8) != Some(&mcap::MAGIC) {
            return Err(invalid("not an MCAP archive"));
        }
        let (op, body, end) = mcap::record_at(bytes, 8).ok_or_else(|| invalid("MCAP header missing"))?;
        let mut c = mcap::Cur::new(body);
        if op != mcap::HEADER || c.str() != Some(unievent_record::PROFILE) || c.str().is_none() || !c.done() {
            return Err(invalid("not the event-vision-sdk MCAP profile"));
        }
        if end > limits.metadata_bytes || end - 8 > limits.record_bytes {
            return Err(invalid("replay metadata budget"));
        }
        Ok(Self { bytes, limits, at: end, prefix: bytes[..end].to_vec(), ready: Vec::new().into_iter(), last_ord: 0, done: false, sources: BTreeMap::new() })
    }
    /// Whether returned evidence leaves this source uncertain. Full archive durability
    /// and summary labels are deliberately outside this streaming reader. `Some(false)`
    /// before DataEnd means no uncertainty observed yet, not a claim that End was read.
    pub fn uncertain(&self, stream: u32, boot: u64) -> Option<bool> {
        self.sources.get(&(stream, boot)).map(|s| s.uncertain)
    }
    fn apply(&mut self, record: &mut Rec) -> io::Result<()> {
        match &record.body {
            Body::Meta { name, map } if name == "event_vision_sdk.source" => {
                let stream = map.get("stream").and_then(|s| s.parse::<u32>().ok()).ok_or_else(|| invalid("source stream"))?;
                let boot = map.get("boot").and_then(|s| s.parse::<u64>().ok()).ok_or_else(|| invalid("source boot"))?;
                let declaration = map.get("walk").and_then(|s| OwnedDeclaration::from_base64(s)).ok_or_else(|| invalid("source declaration walk"))?;
                let digest = map.get("contract").and_then(|s| u64::from_str_radix(s, 16).ok()).ok_or_else(|| invalid("source digest"))?;
                let state = declaration.with(stream, boot, None, |d| {
                    if d.digest() != digest { return Err(invalid("source declaration digest")); }
                    Ok(Admission::new(d).state())
                })?;
                if let Some(previous) = self.sources.get(&(stream, boot)) {
                    let same = previous.declaration.with(stream, boot, None, |d| d.digest() == digest);
                    if !same { return Err(invalid("source declaration changed within boot")); }
                } else {
                    self.sources.insert((stream, boot), Source { declaration, state, uncertain: false, frontier: 0, boundary_frontier: 0 });
                }
            }
            Body::Packet { stream, boot, bytes, .. } => {
                let source = self.sources.get_mut(&(*stream, *boot)).ok_or_else(|| invalid("packet before source"))?;
                let packet = Packet::decode(bytes).map_err(|_| invalid("invalid recorded packet"))?;
                if packet.seq < source.frontier || (!bare(&packet) && packet.seq == source.frontier) {
                    return Err(invalid("recorded packet overlaps explicit loss frontier"));
                }
                if matches!(packet.record, unievent_contract::Record::End { last_committed_seq, tail: unievent_contract::StreamTail::Complete } if last_committed_seq < source.frontier) {
                    return Err(invalid("complete End precedes explicit loss frontier"));
                }
                source.state = source.declaration.with(*stream, *boot, None, |d| {
                    let mut admission = restore(d, source.state)?;
                    if matches!(admission.admit(&packet), Verdict::Refused(_)) { return Err(invalid("recorded packet admission failed")); }
                    Ok(admission.state())
                })?;
                source.frontier = source.frontier.max(source.state.seq);
                source.uncertain |= matches!(packet.record, unievent_contract::Record::End { tail: unievent_contract::StreamTail::Uncertain(_), .. });
                record.unverified |= source.uncertain;
            }
            Body::Json { t, value } if matches!(t.as_str(), "recorder_gap" | "session_gap" | "termination") => {
                let stream = number(value, "stream").and_then(|s| u32::try_from(s).ok()).ok_or_else(|| invalid("evidence stream"))?;
                let boot = number(value, "boot").ok_or_else(|| invalid("evidence boot"))?;
                let source = self.sources.get_mut(&(stream, boot)).ok_or_else(|| invalid("evidence before source"))?;
                match t.as_str() {
                    "recorder_gap" => {
                        source.state = source.declaration.with(stream, boot, None, |d| {
                            let admission = restore(d, source.state)?;
                            unievent_record::resume_gap(&admission, value).map(|a| a.state()).ok_or_else(|| invalid("unreachable recorder gap"))
                        })?;
                        source.frontier = source.frontier.max(source.state.seq);
                        source.uncertain |= source.state.ended;
                    }
                    "session_gap" => {
                        let first = number(value, "first").ok_or_else(|| invalid("session gap first"))?;
                        let last = number(value, "last").ok_or_else(|| invalid("session gap last"))?;
                        if value["between_boots"] == true {
                            if !source.state.ended || value["by"] != "source" || last < first
                                || source.state.seq.max(source.boundary_frontier).checked_add(1) != Some(first) {
                                return Err(invalid("between-boot session gap"));
                            }
                            source.boundary_frontier = last;
                        } else {
                            if source.state.ended { return Err(invalid("session gap after End")); }
                            if first == 0 || first > last || first <= source.frontier { return Err(invalid("session gap order")); }
                            source.frontier = last;
                        }
                        source.uncertain = true;
                    }
                    _ => {
                        if value["between_boots"] == true {
                            if !source.state.ended || value["observer"] != "session"
                                || number(value, "last_admitted_seq") != Some(source.state.seq.max(source.boundary_frontier)) {
                                return Err(invalid("between-boot termination"));
                            }
                        } else {
                            if source.state.ended { return Err(invalid("termination after End")); }
                            if number(value, "last_admitted_seq") != Some(source.frontier) { return Err(invalid("termination frontier")); }
                        }
                        source.uncertain = true;
                    }
                }
                record.unverified |= source.uncertain;
            }
            Body::Json { t, .. } if t == "clock_map" => {
                // Keeping every historical packet ordinal would make memory file-sized.
                record.unverified = true;
            }
            _ => {}
        }
        Ok(())
    }
    fn fail(&mut self) {
        for source in self.sources.values_mut() { source.uncertain = true; }
        self.done = true;
        self.ready = Vec::new().into_iter();
    }
    fn load(&mut self) -> io::Result<()> {
        let at = self.at;
        let (op, body, end) = mcap::record_at(self.bytes, at).ok_or_else(|| io::Error::new(io::ErrorKind::UnexpectedEof, "cut MCAP archive"))?;
        self.at = end;
        if end - at > self.limits.record_bytes { return Err(invalid("replay record budget")); }
        if op == mcap::DATA_END {
            let mut c = mcap::Cur::new(body);
            let crc = c.u32().filter(|_| c.done()).ok_or_else(|| invalid("MCAP DataEnd"))?;
            if crc != 0 && unievent_record::crc32(&self.bytes[..at]) != crc { return Err(invalid("MCAP data CRC")); }
            for source in self.sources.values_mut() { source.uncertain |= !source.state.ended; }
            self.done = true;
            return Ok(());
        }
        let kept = matches!(op, mcap::HEADER | mcap::SCHEMA | mcap::CHANNEL | mcap::METADATA);
        let delivered = op == mcap::METADATA || op == mcap::MESSAGE || op == mcap::CHUNK;
        if kept && self.prefix.len().checked_add(end - at).is_none_or(|n| n > self.limits.metadata_bytes) {
            return Err(invalid("replay metadata budget"));
        }
        if kept && !delivered {
            self.prefix.extend_from_slice(&self.bytes[at..end]);
            return Ok(());
        }
        if !delivered { return Ok(()); }
        let mut region = Vec::with_capacity(self.prefix.len() + end - at);
        region.extend_from_slice(&self.prefix);
        region.extend_from_slice(&self.bytes[at..end]);
        let budget = DecodeBudget { per_record: self.limits.retained_bytes, aggregate: self.limits.retained_bytes, workspace: self.limits.workspace_bytes };
        let recovered = recover_within(&region, Mode::PointInTime, &[], &[], budget).map_err(|e| invalid(&format!("archive record: {e:?}")))?;
        if recovered.stop == Stop::Invalid || recovered.end_offset < region.len() as u64 {
            return Err(invalid("invalid archive record"));
        }
        // Prefix records are metadata only. Every other returned record came from this one region.
        let prefix_last = self.last_ord;
        let records: Vec<_> = recovered.records.into_iter().filter(|r| {
            !matches!(r.body, Body::Meta { .. }) || r.ord > prefix_last
        }).collect();
        if kept { self.prefix.extend_from_slice(&self.bytes[at..end]); }
        self.ready = records.into_iter();
        Ok(())
    }
}
impl Iterator for RecordedReplay<'_> {
    type Item = io::Result<Rec>;
    fn next(&mut self) -> Option<Self::Item> {
        loop {
            if let Some(mut r) = self.ready.next() {
                if self.last_ord.checked_add(1) != Some(r.ord) {
                    self.fail();
                    return Some(Err(invalid("archive ordinal discontinuity")));
                }
                if let Err(e) = self.apply(&mut r) {
                    self.fail();
                    return Some(Err(e));
                }
                self.last_ord = r.ord;
                return Some(Ok(r));
            }
            if self.done { return None; }
            if let Err(e) = self.load() { self.fail(); return Some(Err(e)); }
        }
    }
}
fn invalid(what: &str) -> io::Error { io::Error::new(io::ErrorKind::InvalidData, what.to_string()) }

fn number(value: &JsonValue, key: &str) -> Option<u64> { value[key].as_str()?.parse().ok() }
fn restore<'a>(d: &'a unievent_contract::BackendContract<'a>, state: AdmissionState) -> io::Result<Admission<'a>> {
    // The state was produced by this cursor's successful admission/gap validation. Restore
    // it under the current borrowed view without retaining a self-referential Admission.
    let lost = u64::from(matches!(state.tx, TxState::OpenOrFaulted));
    Admission::new(d).resume(state, state.seq, lost, 0).map_err(|_| invalid("stored replay admission state"))
}

fn bare(packet: &Packet<'_>) -> bool {
    matches!(packet.record, unievent_contract::Record::Progress(unievent_contract::Progress::Heartbeat)) && packet.evidence.is_empty() && packet.extensions.is_empty()
}
