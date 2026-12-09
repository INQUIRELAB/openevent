//! The JSON records (see the archive format reference): written with a serializer, read back with every member checked for presence,
//! uniqueness (nested objects included) and type before any semantic check.

use crate::Crc;
use serde::de::{Deserialize, DeserializeSeed, Deserializer, Error, MapAccess, SeqAccess, Visitor};
use serde_json::{Map, Value};
use std::cell::Cell;
use std::collections::BTreeSet;
use std::fmt;
use unievent_contract::{AdmissionState, ByteWitness, TxState};

/// A JSON integer: a decimal string, no leading zero, at most `u64::MAX`.
pub(crate) fn dec(s: &str) -> Option<u64> {
    (!s.is_empty() && (s == "0" || !s.starts_with('0')) && s.bytes().all(|c| c.is_ascii_digit())).then(|| s.parse().ok()).flatten()
}

fn int(v: &Value) -> Option<u64> {
    v.as_str().and_then(dec)
}

/// A signed JSON integer: an optional `-` before a decimal string, never `-0`.
fn signed(v: &Value) -> Option<i64> {
    let s = v.as_str()?;
    match s.strip_prefix('-') {
        Some(m) => dec(m).filter(|&n| n != 0 && n <= i64::MAX as u64 + 1).map(|n| (n as i128).wrapping_neg() as i64),
        None => dec(s).filter(|&n| n <= i64::MAX as u64).map(|n| n as i64),
    }
}

/// The record text: `t`, `ord`, `time_ns` and `members`, then the record CRC over every byte before its suffix.
pub(crate) fn text(rid: &[u8; 16], t: &str, ord: u64, time_ns: u64, members: Map<String, Value>) -> String {
    let mut o = Map::new();
    o.insert("t".into(), t.into());
    o.insert("ord".into(), ord.to_string().into());
    o.insert("time_ns".into(), time_ns.to_string().into());
    o.extend(members);
    let mut prefix = Value::Object(o).to_string();
    prefix.pop();
    let crc = Crc::c().update(rid).update(prefix.as_bytes()).value();
    format!("{prefix},\"crc32c\":\"{crc:08x}\"}}")
}

pub(crate) fn n(v: u64) -> Value {
    v.to_string().into()
}

/// Whether no object in `text`, at any depth, repeats a member (a JSON parser keeps the last and hides the rest).
pub(crate) fn no_duplicates(text: &str) -> bool {
    serde_json::from_str::<Unique>(text).is_ok()
}

struct Unique;

impl<'de> Deserialize<'de> for Unique {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        d.deserialize_any(UniqueVisitor)
    }
}

struct UniqueVisitor;

impl<'de> Visitor<'de> for UniqueVisitor {
    type Value = Unique;
    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("JSON")
    }
    fn visit_bool<E>(self, _: bool) -> Result<Unique, E> {
        Ok(Unique)
    }
    fn visit_i64<E>(self, _: i64) -> Result<Unique, E> {
        Ok(Unique)
    }
    fn visit_u64<E>(self, _: u64) -> Result<Unique, E> {
        Ok(Unique)
    }
    fn visit_f64<E>(self, _: f64) -> Result<Unique, E> {
        Ok(Unique)
    }
    fn visit_str<E>(self, _: &str) -> Result<Unique, E> {
        Ok(Unique)
    }
    fn visit_unit<E>(self) -> Result<Unique, E> {
        Ok(Unique)
    }
    fn visit_seq<A: SeqAccess<'de>>(self, mut a: A) -> Result<Unique, A::Error> {
        while a.next_element::<Unique>()?.is_some() {}
        Ok(Unique)
    }
    fn visit_map<A: MapAccess<'de>>(self, mut a: A) -> Result<Unique, A::Error> {
        let mut keys = BTreeSet::new();
        while let Some(k) = a.next_key::<String>()? {
            if !keys.insert(k) {
                return Err(A::Error::custom("repeated member"));
            }
            a.next_value::<Unique>()?;
        }
        Ok(Unique)
    }
}

/// What one object member, or one metadata entry, can cost a parsed tree beyond its strings: a B-tree node holds at
/// least one entry, and a node of `String` keys and `Value`s with its child edges is under 768 bytes.
pub(crate) const MAP_ENTRY: u64 = 768;
/// What one array element can cost: its `Value` slot, twice for the vector's growth.
const ARRAY_SLOT: u64 = 2 * std::mem::size_of::<Value>() as u64;

/// An upper bound on the heap a [`Value`] parsed from `text` holds (every string's bytes, [`ARRAY_SLOT`] per array
/// element, [`MAP_ENTRY`] per member), found without building it; `None` when `text` is not JSON.
pub(crate) fn text_cost(text: &str) -> Option<u64> {
    let n = Cell::new(0u64);
    let mut d = serde_json::Deserializer::from_str(text);
    Cost(&n).deserialize(&mut d).ok()?;
    d.end().ok()?;
    Some(n.get())
}

/// The same bound as [`text_cost`], over a parsed tree.
pub(crate) fn tree_cost(v: &Value) -> u64 {
    match v {
        Value::String(s) => s.len() as u64,
        Value::Array(a) => a.iter().map(|x| ARRAY_SLOT + tree_cost(x)).sum(),
        Value::Object(o) => o.iter().map(|(k, x)| MAP_ENTRY + k.len() as u64 + tree_cost(x)).sum(),
        _ => 0,
    }
}

struct Cost<'a>(&'a Cell<u64>);

impl Cost<'_> {
    fn add(&self, k: u64) {
        self.0.set(self.0.get().saturating_add(k));
    }
}

impl<'de> DeserializeSeed<'de> for Cost<'_> {
    type Value = ();
    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<(), D::Error> {
        d.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for Cost<'_> {
    type Value = ();
    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("JSON")
    }
    fn visit_bool<E>(self, _: bool) -> Result<(), E> {
        Ok(())
    }
    fn visit_i64<E>(self, _: i64) -> Result<(), E> {
        Ok(())
    }
    fn visit_u64<E>(self, _: u64) -> Result<(), E> {
        Ok(())
    }
    fn visit_f64<E>(self, _: f64) -> Result<(), E> {
        Ok(())
    }
    fn visit_unit<E>(self) -> Result<(), E> {
        Ok(())
    }
    fn visit_str<E>(self, s: &str) -> Result<(), E> {
        self.add(s.len() as u64);
        Ok(())
    }
    fn visit_seq<A: SeqAccess<'de>>(self, mut a: A) -> Result<(), A::Error> {
        while a.next_element_seed(Cost(self.0))?.is_some() {
            self.add(ARRAY_SLOT);
        }
        Ok(())
    }
    fn visit_map<A: MapAccess<'de>>(self, mut a: A) -> Result<(), A::Error> {
        while a.next_key_seed(Cost(self.0))?.is_some() {
            a.next_value_seed(Cost(self.0))?;
            self.add(MAP_ENTRY);
        }
        Ok(())
    }
}

/// `v` as an object with exactly `names`.
fn exactly<'v>(v: &'v Value, names: &[&str]) -> Option<&'v Map<String, Value>> {
    v.as_object().filter(|o| o.len() == names.len() && names.iter().all(|k| o.contains_key(*k)))
}

/// The members of each JSON type besides `t`, `ord`, `time_ns` and `crc32c`.
pub(crate) fn members(t: &str) -> Option<&'static [&'static str]> {
    Some(match t {
        "session_gap" => &["stream", "boot", "first", "last", "by"],
        "recorder_gap" => &["stream", "boot", "records", "bytes", "witnesses", "admission", "cause"],
        "termination" => &["stream", "boot", "last_admitted_seq", "observer"],
        "clock_map" => &["stream", "boot", "epoch", "estimator", "tick_ref", "host_ref_ns", "skew_ppb", "uncertainty_ns", "tick_from", "tick_to", "samples"],
        "durable_up_to" => &["sync_index", "ord_through", "streams"],
        "durability_failed" => &["sync_index", "errno"],
        "closed" => &["counts", "last_sync_index", "reason"],
        _ => return None,
    })
}

/// Whether the members of a record of known type `t` have their section 6 types, nested objects included.
pub(crate) fn typed(t: &str, o: &Map<String, Value>) -> bool {
    let d = |k: &str| int(&o[k]).is_some();
    let stream = |v: &Value| int(v).is_some_and(|s| s <= u32::MAX as u64);
    match t {
        "session_gap" => stream(&o["stream"]) && d("boot") && d("first") && d("last")
            && int(&o["first"]) > Some(0) && int(&o["first"]) <= int(&o["last"])
            && matches!(o["by"].as_str(), Some("source" | "lane"))
            && o.get("between_boots").map_or(true, Value::is_boolean),
        "recorder_gap" => {
            stream(&o["stream"])
                && ["boot", "records", "bytes"].iter().all(|k| d(k))
                && o["cause"] == "overflow"
                && o["witnesses"].as_array().is_some_and(|w| w.iter().all(|w| witness(w).is_some()))
                && admission(&o["admission"]).is_some()
        }
        "termination" => stream(&o["stream"]) && d("boot") && d("last_admitted_seq") && o["observer"].is_string()
            && o.get("between_boots").map_or(true, Value::is_boolean),
        "clock_map" => {
            stream(&o["stream"])
                && ["boot", "epoch", "tick_ref", "host_ref_ns", "tick_from", "tick_to"].iter().all(|k| d(k))
                && signed(&o["skew_ppb"]).is_some()
                && (o["uncertainty_ns"].is_null() || d("uncertainty_ns"))
                && exactly(&o["estimator"], &["id", "version", "config_hash"]).is_some_and(|e| e.values().all(Value::is_string))
                && o["samples"].as_array().is_some_and(|s| {
                    s.iter().all(|x| exactly(x, &["ord", "tick", "before_ns", "after_ns"]).is_some_and(|x| x.values().all(|v| int(v).is_some())))
                })
        }
        "durable_up_to" => {
            d("sync_index")
                && d("ord_through")
                && o["streams"].as_array().is_some_and(|s| {
                    s.iter().all(|x| exactly(x, &["stream", "boot", "seq_through"]).is_some_and(|x| stream(&x["stream"]) && int(&x["boot"]).is_some() && int(&x["seq_through"]).is_some()))
                })
        }
        "durability_failed" => d("sync_index") && d("errno"),
        "closed" => {
            o["counts"].as_object().is_some_and(|c| c.values().all(|v| int(v).is_some()))
                && d("last_sync_index")
                && matches!(o["reason"].as_str(), Some("stop" | "source_end" | "evidence_overflow" | "failed"))
        }
        _ => true,
    }
}

/// One loss witness of a shed packet: its seq, `lost` as `[first, last]`, `extent`; never both null.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Witness {
    pub seq: u64,
    pub lost: Option<(u64, u64)>,
    pub extent: Option<ByteWitness>,
}

pub(crate) fn witness_json(w: &Witness) -> Value {
    let lost = w.lost.map_or(Value::Null, |(a, b)| Value::Array(vec![n(a), n(b)]));
    let extent = w.extent.map_or(Value::Null, |e| {
        let (kind, start, end) = match e {
            ByteWitness::Missing { start, end } => ("missing", start, end),
            ByteWitness::Overlap { start, end } => ("overlap", start, end),
        };
        serde_json::json!({ "kind": kind, "start": n(start), "end": n(end) })
    });
    serde_json::json!({ "seq": n(w.seq), "lost": lost, "extent": extent })
}

pub(crate) fn witness(v: &Value) -> Option<Witness> {
    let o = exactly(v, &["seq", "lost", "extent"])?;
    let lost = match &o["lost"] {
        Value::Null => None,
        Value::Array(a) if a.len() == 2 => Some((int(&a[0])?, int(&a[1])?)),
        _ => return None,
    };
    let extent = match &o["extent"] {
        Value::Null => None,
        e => {
            let e = exactly(e, &["kind", "start", "end"])?;
            let (start, end) = (int(&e["start"])?, int(&e["end"])?);
            Some(match e["kind"].as_str()? {
                "missing" => ByteWitness::Missing { start, end },
                "overlap" => ByteWitness::Overlap { start, end },
                _ => return None,
            })
        }
    };
    (lost.is_some() || extent.is_some()).then_some(Witness { seq: int(&o["seq"])?, lost, extent })
}

pub(crate) fn admission_json(s: &AdmissionState) -> Value {
    let tx = match s.tx {
        TxState::Open => "open",
        TxState::OpenOrFaulted => "open_or_faulted",
        TxState::Concluded => "concluded",
    };
    let confirmed = s.confirmed.map_or(Value::Null, Value::Bool);
    serde_json::json!({
        "seq": n(s.seq), "epoch": n(s.epoch), "tick_hz": n(s.tick_hz as u64), "watermark": n(s.watermark),
        "config": n(s.config), "end": n(s.end), "tx": tx, "confirmed": confirmed, "unplaced": s.unplaced, "ended": s.ended,
    })
}

pub(crate) fn admission(v: &Value) -> Option<AdmissionState> {
    let o = exactly(v, &["seq", "epoch", "tick_hz", "watermark", "config", "end", "tx", "confirmed", "unplaced", "ended"])?;
    let tx = match o["tx"].as_str()? {
        "open" => TxState::Open,
        "open_or_faulted" => TxState::OpenOrFaulted,
        "concluded" => TxState::Concluded,
        _ => return None,
    };
    let confirmed = match &o["confirmed"] {
        Value::Null => None,
        Value::Bool(b) => Some(*b),
        _ => return None,
    };
    Some(AdmissionState {
        seq: int(&o["seq"])?,
        epoch: int(&o["epoch"])?,
        tick_hz: u32::try_from(int(&o["tick_hz"])?).ok()?,
        watermark: int(&o["watermark"])?,
        config: int(&o["config"])?,
        tx,
        confirmed,
        end: int(&o["end"])?,
        unplaced: o["unplaced"].as_bool()?,
        ended: o["ended"].as_bool()?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeated_members_found_at_any_depth() {
        assert!(no_duplicates(r#"{"a":"1","b":{"c":"2","d":[{"e":"3"}]}}"#));
        assert!(!no_duplicates(r#"{"a":"1","a":"1"}"#));
        assert!(!no_duplicates(r#"{"a":{"b":"1","b":"2"}}"#));
        assert!(!no_duplicates(r#"{"a":[{"b":"1","b":"2"}]}"#));
    }

    #[test]
    fn signed_integers() {
        let s = |x: &str| signed(&Value::from(x));
        assert_eq!((s("-5"), s("7"), s("-0"), s("-"), s("+1")), (Some(-5), Some(7), None, None, None));
        assert_eq!(s("-9223372036854775808"), Some(i64::MIN));
    }
}


#[cfg(test)]
mod boundary_types {
    use super::*;
    #[test]
    fn between_boots_flag_types_are_boolean() {
        for kind in ["session_gap", "termination"] {
            let mut members = serde_json::json!({ "stream":"1", "boot":"1", "first":"3", "last":"3", "by":"source", "last_admitted_seq":"3", "observer":"session" });
            assert!(typed(kind, members.as_object().unwrap()));
            for flag in [Value::Bool(true), Value::Bool(false)] {
                members["between_boots"] = flag;
                assert!(typed(kind, members.as_object().unwrap()));
            }
            for flag in [Value::Null, Value::String("true".into()), Value::from(1)] {
                members["between_boots"] = flag;
                assert!(!typed(kind, members.as_object().unwrap()), "nonboolean boundary flag accepted for {kind}");
            }
        }
    }
}
