use std::collections::BTreeMap;
use unievent_contract::{Packet, Record};
use unievent_core::{Geometry, Sink, count::{Count, Unit}};
use unievent_evidence::{Cause, LossLedger, Stage};
use unievent_evt::{AnyDecoder, Decoder, EvtFormat, TimeBase, WordOrder};
use unievent_record::{recover, summary_index, Body, Mode, Recovery, Stop, SummaryIndex};

#[derive(Clone)]
pub struct Summary {
    pub ledger: LossLedger,
    pub sources: Vec<serde_json::Value>,
    pub closed: bool,
    pub complete: bool,
    pub records: usize,
    pub unsupported: Option<String>,
}

pub const MEMORY_BUDGET: u64 = 1 << 30;

pub struct Lane {
    pub decoder: AnyDecoder,
    follow: unievent_backend_genx320::Follow,
    last_seq: Option<u64>,
    pub evt3: bool,
}

impl Lane {
    pub fn new(format: EvtFormat, geometry: Geometry, time_base: TimeBase) -> Self {
        Lane { decoder: AnyDecoder::new(format, Some(geometry), WordOrder::Native, time_base), follow: Default::default(), last_seq: None, evt3: format == EvtFormat::Evt3 }
    }

    pub fn admit(&mut self, packet: &Packet) -> u64 {
        let lost = self.last_seq.map_or(0, |last| packet.seq.saturating_sub(last.saturating_add(1)));
        if let AnyDecoder::Evt21(d) = &mut self.decoder {
            if lost > 0 { d.gap(); }
            self.follow.before(packet, d);
        }
        self.last_seq = Some(packet.seq);
        lost
    }
}

pub fn record_sequence_gap(ledger: &mut LossLedger, packets: u64) {
    if packets > 0 {
        ledger.record_packets(Stage::Transport, Cause::SequenceGap, packets, Count::at_least(Unit::Events, 0));
    }
}

pub fn events_per_byte(format: EvtFormat) -> (u64, u64) {
    let (n, d) = match format {
        EvtFormat::Evt2 => (2, 5),
        EvtFormat::Evt21 => (32, 8),
        EvtFormat::Evt3 => (48, 5),
    };
    (n * unievent_record::ZSTD_MAX_RATIO, d)
}

pub fn record_unread(ledger: &mut LossLedger, index: &SummaryIndex, recovered: &Recovery, left: u64, density: (u64, u64)) {
    let (records, bytes) = index.unread(recovered);
    let most = u64::try_from(u128::from(bytes) * u128::from(density.0) / u128::from(density.1)).unwrap_or(u64::MAX);
    ledger.record(Stage::Io, Cause::TruncatedStream, 0, left, Count::between(Unit::Events, 0, most).expect("0 <= n"), Some(recovered.end_offset));
    ledger.anomaly(Stage::Io, "unread_records", records);
}

pub fn decode(path: &str, selected: Option<&str>, time_base: TimeBase, budget: u64, sink: &mut impl Sink) -> Result<Summary, crate::OpenError> {
    let selected = selected.map(str::parse::<u32>).transpose().map_err(|_| "MCAP --stream requires a numeric stream id")?;
    let size = std::fs::metadata(path)?.len();
    if size > budget {
        return Err(format!("MCAP archive is {size} bytes; an archive is read whole into memory and the memory budget is {budget} bytes").into());
    }
    let bytes = std::fs::read(path)?;
    let recovered = recover(&bytes, Mode::PointInTime, &[], &[]).map_err(|e| format!("MCAP recovery: {e:?}"))?;
    let streams: std::collections::BTreeSet<u32> = recovered.records.iter().filter_map(|rec| match &rec.body {
        Body::Meta { name, map } if name == "event_vision_sdk.source" => map.get("stream")?.parse().ok(),
        _ => None,
    }).collect();
    if selected.is_none() && streams.len() > 1 {
        let ids: Vec<String> = streams.iter().map(u32::to_string).collect();
        return Err(format!("MCAP archive holds streams {}, each with its own time origin; choose one with --stream", ids.join(", ")).into());
    }
    let mut decoders = BTreeMap::new();
    let mut sources = Vec::new();
    let mut density = (0u64, 1u64);
    for rec in &recovered.records {
        let Body::Meta { name, map } = &rec.body else { continue };
        if name != "event_vision_sdk.source" { continue; }
        let stream = map.get("stream").ok_or("MCAP source has no stream")?.parse::<u32>()?;
        let boot = map.get("boot").ok_or("MCAP source has no boot")?.parse::<u64>()?;
        if selected.is_some_and(|id| id != stream) { continue; }
        let decl: serde_json::Value = serde_json::from_str(map.get("declaration").ok_or("MCAP source has no declaration")?)?;
        let format = match decl["format"].as_str() {
            Some("EVT2") => EvtFormat::Evt2,
            Some("EVT21") => EvtFormat::Evt21,
            Some("EVT3") => EvtFormat::Evt3,
            other => return Err(format!("MCAP source {stream}/{boot} has unsupported payload {other:?}").into()),
        };
        let geometry = if decl["sensor"].as_str().is_some_and(|s| s.eq_ignore_ascii_case("GenX320")) { Geometry::new(320,320) } else { Geometry::MAX_EVT };
        let d = events_per_byte(format);
        if d.0 * density.1 > density.0 * d.1 { density = d; }
        decoders.insert((stream,boot), Lane::new(format, geometry, time_base));
        sources.push(serde_json::json!({"stream": stream, "boot": boot, "declaration": decl, "metadata": map}));
    }
    if decoders.is_empty() {
        return Err(match recovered.unsupported {
            Some(u) => format!("MCAP {u} at byte {}; no source this reader can read", u.offset),
            None => "MCAP archive has no matching EVT source".into(),
        }.into());
    }
    let metadata = std::fs::metadata(path)?;
    let mut ledger = LossLedger::for_acquisition(unievent_evidence::AcquisitionId::for_file(std::path::Path::new(path), &metadata));
    for rec in &recovered.records {
        match &rec.body {
            Body::Packet { stream, boot, bytes, .. } => {
                let Some(lane) = decoders.get_mut(&(*stream,*boot)) else { continue };
                let packet = Packet::decode(bytes).map_err(|e| format!("MCAP packet {}: {e:?}", rec.ord))?;
                record_sequence_gap(&mut ledger, lane.admit(&packet));
                if let Record::RawPacket(payload) = packet.record { lane.decoder.decode(payload, sink); }
                if let Record::Decoded(events) = packet.record {
                    // Decoded payloads are distinct from wire EVT bytes and must not disappear silently.
                    return Err(format!("MCAP decoded-event source is not an EVT raw source: {events:?}").into());
                }
            }
            Body::Refused { frame, .. } => ledger.record(Stage::Io, Cause::CorruptPacket, 0, frame.len() as u64, Count::at_least(Unit::Events,0), None),
            _ => {}
        }
    }
    for (_, mut lane) in decoders { lane.decoder.finish(sink); ledger.add_decoder(lane.decoder.counters(), lane.evt3); }
    for &(a,b) in &recovered.holes { ledger.record(Stage::Io, Cause::CorruptPacket,0,b-a,Count::at_least(Unit::Events,0),Some(a)); }
    let left = (bytes.len() as u64).saturating_sub(recovered.end_offset);
    let mut tail_indexed = false;
    if let Some(u) = recovered.unsupported {
        ledger.record(Stage::Io, Cause::UnsupportedEventClass, 0, left, Count::at_least(Unit::Events, 0), Some(u.offset));
        ledger.anomaly(Stage::Io, u.to_string(), 1);
    } else if recovered.stop != Stop::End {
        match summary_index(&mut std::io::Cursor::new(&bytes[..])) {
            Some(index) => { record_unread(&mut ledger, &index, &recovered, left, density); tail_indexed = true; }
            None => ledger.record(Stage::Io, Cause::TruncatedStream,0,left,Count::at_least(Unit::Events,0),Some(recovered.end_offset)),
        }
    }
    let certain = recovered.boots.iter().all(|b| b.uncertain.is_none());
    let complete = recovered.closed && recovered.stop == Stop::End && certain;
    if !complete && !(tail_indexed && certain) { ledger.record(Stage::Io,Cause::Unknown,0,0,Count::at_least(Unit::Events,0),None); }
    Ok(Summary { ledger, sources, complete, closed: recovered.closed, records: recovered.records.len(), unsupported: recovered.unsupported.map(|u| format!("{u} at byte {}", u.offset)) })
}
