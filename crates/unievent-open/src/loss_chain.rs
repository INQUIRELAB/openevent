//! `input_loss_ledger`: the loss recorded upstream of a file, one hop per conversion, shared by every writer.

use serde_json::{json, Value};
use unievent_evidence::{Cause, Declaration, IncidentId, LossLedger, LossRecord, Stage};

pub const KEY: &str = "input_loss_ledger";
pub const SCHEMA: &str = "event_vision_sdk.input_loss_chain";
pub const MEANING: &str = "Loss recorded before this file was written, one entry per conversion hop, oldest first. Each hop's ledger is the loss ledger of the source that hop decoded (event_vision_sdk.ledger persistence, version 1); the last entry is the loss persisted when this file was written. It is not this file's own decode ledger, which a reader computes afresh. The events in this file are complete only when every hop and this file's own decode are clean or clean except declared.";

fn id_value(id: IncidentId) -> Value {
    json!([id.acq.get(), id.branch.0, id.n])
}

fn record_value(r: &LossRecord) -> Value {
    json!({"stage": format!("{:?}", r.stage), "cause": format!("{:?}", r.cause),
        "frames": r.frames, "packets": r.packets, "words": r.words, "bytes": r.bytes,
        "events": [r.events.lo(), r.events.hi()], "first_offset": r.first_offset})
}

/// Version 1 persistence of a ledger: acquisition, incident and anomaly identities, witnesses, spans and overlaps.
pub fn persist(l: &LossLedger) -> Value {
    let mut v: Value = serde_json::from_str(&l.to_json()).expect("ledger summary JSON");
    v["schema"] = json!("event_vision_sdk.ledger");
    v["version"] = json!(1);
    v["acquisition"] = json!(l.acquisition().get());
    v["branch"] = json!(l.branch_id().0);
    v["next"] = json!(l.next_number());
    v["incidents"] = json!(l.incidents().iter().map(|i| json!({"id": id_value(i.id),
        "witnesses": i.witnesses.iter().map(|w| json!({"record": record_value(&w.record),
            "seq": w.spans.seq.map(|s| (s.scope.0.0, s.scope.1.0, s.start, s.end)),
            "ticks": w.spans.ticks.map(|s| (s.scope.0, s.start, s.end)),
            "poll": w.spans.poll.map(|s| (s.scope.0, s.start, s.end))})).collect::<Vec<_>>()
        })).collect::<Vec<_>>());
    v["anomaly_records"] = json!(l.anomaly_records().iter().map(|(id,s,n,c)|
        json!({"id": id_value(*id), "stage": format!("{s:?}"), "name": n.as_ref(), "count": c})).collect::<Vec<_>>());
    v["declarations"] = json!(l.declaration_records().iter().map(|(id, declaration)| {
        let mut value = match declaration {
            Declaration::StoppingBytes { max_bytes } => json!({"kind": "stopping_bytes", "max_bytes": max_bytes}),
            Declaration::StartupBoundary => json!({"kind": "startup_boundary"}),
            Declaration::RawEof { payload_bytes } => json!({"kind": "raw_eof", "payload_bytes": payload_bytes}),
            Declaration::SenderScope => json!({"kind": "sender_scope"}),
            Declaration::SensorFilter { pixels } => json!({"kind": "sensor_filter", "pixels": pixels}),
            Declaration::DroppedColumn { name, index, rows, bytes } => json!({"kind": "dropped_column", "name": name.as_ref(), "index": index, "rows": rows, "bytes": bytes}),
        };
        value["id"] = id_value(*id);
        value
    }).collect::<Vec<_>>());
    v["partition"] = json!(l.partition_records().iter().map(|id| id_value(*id)).collect::<Vec<_>>());
    v
}

pub fn hop(n: usize, l: &LossLedger) -> Value {
    let lost = l.events_lost();
    let by_cause: Vec<Value> = l.events_lost_by_cause().iter().map(|(c, e)| json!({"cause": format!("{c:?}"), "lo": e.lo(), "hi": e.hi()})).collect();
    json!({"hop": n, "events_lost": {"lo": lost.lo(), "hi": lost.hi()}, "by_cause": by_cause, "ledger": persist(l)})
}

fn hop_by_cause(h: &Value) -> Vec<(String, u64, Option<u64>)> {
    if let Some(rows) = h["by_cause"].as_array() {
        return rows.iter().map(|r| (r["cause"].as_str().unwrap_or("").to_string(), r["lo"].as_u64().unwrap_or(0), r["hi"].as_u64())).collect();
    }
    let mut out: Vec<(String, u64, Option<u64>)> = Vec::new();
    for r in h["ledger"]["records"].as_array().into_iter().flatten() {
        let cause = r["cause"].as_str().unwrap_or("").to_string();
        let lo = r["events"].as_u64().or_else(|| r["events"][0].as_u64()).unwrap_or(0);
        let hi = if r["events"].is_array() { r["events"][1].as_u64() } else { r["events_hi"].as_u64() };
        match out.iter_mut().find(|e| e.0 == cause) {
            Some(e) => { e.1 = e.1.max(lo); e.2 = e.2.zip(hi).and_then(|(a, b)| a.checked_add(b)); }
            None => out.push((cause, lo, hi)),
        }
    }
    out
}

pub fn compose(hops: &[Value]) -> Value {
    let mut causes: Vec<(String, u64, Option<u64>)> = Vec::new();
    let (mut lo, mut hi) = (0u64, Some(0u64));
    for h in hops {
        lo = lo.saturating_add(h["events_lost"]["lo"].as_u64().unwrap_or(0));
        hi = hi.zip(h["events_lost"]["hi"].as_u64()).and_then(|(a, b)| a.checked_add(b));
        for (c, l, u) in hop_by_cause(h) {
            match causes.iter_mut().find(|e| e.0 == c) {
                Some(e) => { e.1 = e.1.saturating_add(l); e.2 = e.2.zip(u).and_then(|(a, b)| a.checked_add(b)); }
                None => causes.push((c, l, u)),
            }
        }
    }
    json!({"events_lost": {"lo": lo, "hi": hi}, "by_cause": causes.iter().map(|(c, l, u)| json!({"cause": c, "lo": l, "hi": u})).collect::<Vec<_>>()})
}

/// The hops of an `input_loss_ledger` value. A bare ledger written before the chain existed is one hop; its bounds
/// are the sum of its records' event counts.
pub fn hops(text: &str) -> Result<Vec<Value>, String> {
    let v: Value = serde_json::from_str(text).map_err(|e| format!("{KEY}: {e}"))?;
    if v["schema"] == SCHEMA && v["version"] == 1 {
        return v["hops"].as_array().cloned().ok_or_else(|| format!("{KEY}: hops must be a list"));
    }
    let records = v["records"].as_array().ok_or_else(|| format!("{KEY} is neither a {SCHEMA} document nor a ledger"))?;
    let lo: u64 = records.iter().map(|r| r["events"].as_u64().or_else(|| r["events"][0].as_u64()).unwrap_or(0)).sum();
    let hi: Option<u64> = records.iter().map(|r| if r["events"].is_array() { r["events"][1].as_u64() } else { r["events_hi"].as_u64() }).sum();
    Ok(vec![json!({"hop": 1, "events_lost": {"lo": lo, "hi": hi}, "ledger": v})])
}

pub fn own_losses(text: &str) -> Result<Option<Value>, String> {
    Ok(hops(text)?.pop().map(|h| h["ledger"].clone()))
}

fn benign(r: &LossRecord) -> bool {
    r.events.lo() == 0 && matches!((r.stage, r.cause), (Stage::Io, Cause::Unknown) | (Stage::Decode, Cause::TimestampRegression))
}

fn uncertain(r: &LossRecord) -> bool {
    r.events.lo() == 0 && matches!((r.stage, r.cause), (Stage::Capture, Cause::Unknown))
}

pub fn declares_uncertain(l: &LossLedger) -> bool {
    l.records().iter().any(uncertain)
}

pub fn damaged(l: &LossLedger) -> bool {
    l.records().iter().any(|r| !benign(r) && !uncertain(r))
}

/// The value a writer persists: the upstream hops, then `current` as the next hop when it records more than an
/// unproven end or a time regression, or extends a chain. `None` when there is nothing to carry.
pub fn extend(upstream: Option<&str>, current: Option<&LossLedger>) -> Result<Option<String>, String> {
    let mut all = match upstream { Some(t) => hops(t)?, None => Vec::new() };
    if let Some(l) = current.filter(|l| l.records().iter().any(|r| !benign(r)) || !all.is_empty()) {
        all.push(hop(all.len() + 1, l));
    }
    Ok((!all.is_empty()).then(|| json!({"schema": SCHEMA, "version": 1, "meaning": MEANING, "composed": compose(&all), "hops": all}).to_string()))
}

pub fn find(header: &[(String, String)]) -> Option<&str> {
    header.iter().find(|(k, _)| k == KEY).map(|(_, v)| v.as_str())
}
