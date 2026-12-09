//! Extra conformance checks for spans and counter truth, independent of the backend's shared harness.
//! This test-only module is included from source_harness.rs; production code is not changed.
use std::collections::BTreeMap;
use std::time::{Duration, Instant};
use unievent_backend::{Backend, Poll};
use unievent_contract::Record;

/// Drain a finite offline run. Every timestamped truth word requires a covering span, and every published
/// counter id must be predicted. Final readings match the complete truth exactly.
pub fn check<'d, B: Backend<'d>>(
    backend: &mut B,
    bytes: &[u8],
    ticks: &[(u64, u64)],
    counters: &[(u16, u64)],
) -> Result<Vec<Option<(u64, u64)>>, String> {
    let mut placed = Vec::new();
    let mut spans = Vec::new();
    let mut last = BTreeMap::new();
    let mut ended = false;
    // A finite packet bound, independent of scheduling.
    for _ in 0..=bytes.len() + 32 {
        match backend.poll(Instant::now() + Duration::from_secs(30)).map_err(|e| e.to_string())? {
            Poll::Ended => break,
            Poll::Pending => return Err("offline source unexpectedly Pending".into()),
            Poll::Packet(p) => {
                for e in p.evidence.iter() {
                    if !counters.iter().any(|(id, _)| *id == e.counter) {
                        return Err(format!("unpredicted counter {}", e.counter));
                    }
                    last.insert(e.counter, e.value);
                }
                match p.record {
                    Record::RawPacket(raw) => {
                        let range = p.source_bytes().ok_or("RawPacket has no extent")?;
                        if range.start != placed.len() as u64 {
                            return Err("RawPacket extent is not contiguous".into());
                        }
                        for &(at, tick) in ticks.iter().filter(|(at, _)| range.contains(at)) {
                            if !p.ticks.is_some_and(|(lo, hi)| (lo..=hi).contains(&tick)) {
                                return Err(format!("word at {at} tick {tick} has no covering span: {:?}", p.ticks));
                            }
                        }
                        spans.push(p.ticks);
                        placed.extend_from_slice(raw);
                    }
                    Record::End { .. } => ended = true,
                    _ => {}
                }
            }
        }
    }
    if !ended || placed != bytes {
        return Err(format!("source did not publish complete truth: End {ended}, bytes {} of {}", placed.len(), bytes.len()));
    }
    let want: BTreeMap<_, _> = counters.iter().map(|&(id, value)| (id, Some(value))).collect();
    if last != want {
        return Err(format!("counter truth differs: {last:?}, expected {want:?}"));
    }
    Ok(spans)
}
