//! Checks a live IMX636 picture against its RAW recording, packet by packet: `imx636_check REC.raw VIEW_DUMP.tsv`.
//! The recording is decoded again in capture order with the picture's decoder, reset where the picture reset it and
//! skipping the packets the picture never received; each packet's emitted events, their ordered hash and the decoder
//! carry are compared with the picture's dump (`STUDIO_IMX636_PACKET_DUMP`), and the ordered hash over the packets the
//! picture drew is computed on both sides. Prints one JSON object.

use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::io::{Read, Seek, SeekFrom};
use unievent_evt::{Decoder, Evt3Decoder, TimeBase};

struct Row {
    kind: char,
    events: u64,
    digest: String,
    carry: (usize, usize),
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|b| format!("{b:02x}")).collect()
}

fn fresh() -> Evt3Decoder {
    Evt3Decoder::new(unievent_backend_imx636::GEOMETRY).with_time_base(TimeBase::Absolute)
}

fn stateless(raw: &[u8]) -> u64 {
    raw.chunks_exact(2).map(|w| {
        let w = u16::from_le_bytes([w[0], w[1]]);
        u64::from(match w >> 12 {
            0x2 => 1,
            0x4 => (w & 0x0fff).count_ones(),
            0x5 => (w & 0x00ff).count_ones(),
            _ => 0,
        })
    }).sum()
}

fn link(chain: &mut [u8; 32], seq: u64, events: u64, digest: &[u8]) {
    let mut h = Sha256::new();
    h.update(*chain);
    h.update(seq.to_le_bytes());
    h.update(events.to_le_bytes());
    h.update(digest);
    *chain = h.finalize().into();
}

fn unhex(s: &str) -> Vec<u8> {
    (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).expect("hex")).collect()
}

struct Outside {
    before: usize,
    after: usize,
    after_declared: usize,
}

fn outside(view: impl Iterator<Item = u64>, first: Option<u64>, last: Option<u64>, lost_from: Option<u64>) -> Outside {
    let mut o = Outside { before: 0, after: 0, after_declared: 0 };
    for s in view {
        if first.is_none_or(|a| s < a) {
            o.before += 1;
        } else if last.is_none_or(|b| s > b) {
            o.after += 1;
            if lost_from.is_some_and(|l| s >= l) {
                o.after_declared += 1;
            }
        }
    }
    o
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (raw, dump) = match &args[..] {
        [_, raw, dump] => (raw.clone(), dump.clone()),
        _ => {
            eprintln!("usage: imx636_check REC.raw VIEW_DUMP.tsv");
            std::process::exit(2)
        }
    };
    let side = raw.trim_end_matches(".raw").to_string() + ".packets.tsv";
    let summary: serde_json::Value = std::fs::read_to_string(raw.trim_end_matches(".raw").to_string() + ".summary.json").ok().and_then(|s| serde_json::from_str(&s).ok()).unwrap_or_default();
    let lost_from = summary["lost_from_seq"].as_u64();
    let packets: Vec<[u64; 5]> = std::fs::read_to_string(&side).expect("packets.tsv").lines().map(|l| {
        let f: Vec<u64> = l.split('\t').take(5).map(|v| v.parse().expect("number")).collect();
        [f[0], f[1], f[2], f[3], f[4]]
    }).collect();
    let mut view: BTreeMap<u64, Row> = BTreeMap::new();
    let mut resets = BTreeSet::new();
    for l in std::fs::read_to_string(&dump).expect("view dump").lines() {
        let f: Vec<&str> = l.split('\t').collect();
        let seq: u64 = f[1].parse().expect("seq");
        match f[0] {
            "R" => {
                resets.insert(seq);
            }
            k => {
                view.insert(seq, Row { kind: k.chars().next().unwrap(), events: f[2].parse().unwrap(), digest: f[3].to_string(), carry: (f[4].parse().unwrap(), f[5].parse().unwrap()) });
            }
        }
    }
    let mut file = std::fs::File::open(&raw).expect("raw");
    let mut d = fresh();
    let (mut last, mut first_mismatch, mut compared) = (None::<u64>, None, 0u64);
    let (mut chain_view, mut chain_ref) = ([0u8; 32], [0u8; 32]);
    let (mut drawn, mut drawn_ref, mut thinned, mut thinned_stateless, mut unseen, mut recorded) = (0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
    let (mut n_drawn, mut n_thinned, mut n_unseen, mut stateless_differs) = (0u64, 0u64, 0u64, 0u64);
    let (mut splits, mut split_events) = (Vec::new(), 0i64);
    let mut buf = Vec::new();
    for &[seq, _arr, at, n, ev] in &packets {
        recorded += ev;
        if resets.range(last.map_or(0, |l| l + 1)..=seq).next().is_some() {
            d = fresh();
        }
        last = Some(seq);
        let Some(v) = view.get(&seq) else {
            unseen += ev;
            n_unseen += 1;
            continue;
        };
        buf.resize(n as usize, 0);
        file.seek(SeekFrom::Start(at)).expect("seek");
        file.read_exact(&mut buf).expect("read");
        let carry_in = d.pending_bytes();
        let c0 = *d.counters();
        let (mut h, mut k) = (Sha256::new(), 0u64);
        d.decode(&buf, &mut unievent_core::Each(|x: u16, y: u16, p: u8, t: i64| {
            k += 1;
            let mut b = [0u8; 13];
            b[..2].copy_from_slice(&x.to_le_bytes());
            b[2..4].copy_from_slice(&y.to_le_bytes());
            b[4] = p;
            b[5..].copy_from_slice(&t.to_le_bytes());
            h.update(b);
        }));
        let digest: [u8; 32] = h.finalize().into();
        let carry = (carry_in, d.pending_bytes());
        let alone = stateless(&buf);
        if alone != k {
            let c1 = *d.counters();
            let why = serde_json::json!({ "seq": seq, "decoded": k, "stateless": alone, "carry": carry,
                "invalid_vector_events": c1.invalid_vector_events - c0.invalid_vector_events, "out_of_range_events": c1.out_of_range_events - c0.out_of_range_events,
                "events_before_base": c1.events_before_base - c0.events_before_base, "unsupported_class_events": c1.unsupported_class_events - c0.unsupported_class_events,
                "x_beyond_width_events": c1.x_beyond_width_events - c0.x_beyond_width_events, "cut_vector_bits": c1.cut_vector_bits - c0.cut_vector_bits });
            stateless_differs += 1;
            if splits.len() < 20 {
                splits.push(why);
            }
            split_events += alone as i64 - k as i64;
        }
        compared += 1;
        let same = v.events == k && carry == v.carry && (v.kind == 'T' || v.digest == hex(&digest));
        if !same && first_mismatch.is_none() {
            first_mismatch = Some(serde_json::json!({ "seq": seq, "view": { "kind": v.kind.to_string(), "events": v.events, "hash": v.digest, "carry": v.carry },
                "recording": { "events": k, "hash": hex(&digest), "carry": carry, "stateless_events": alone } }));
        }
        if v.kind == 'T' {
            thinned += k;
            thinned_stateless += ev;
            n_thinned += 1;
        } else {
            drawn += v.events;
            drawn_ref += k;
            n_drawn += 1;
            link(&mut chain_view, seq, v.events, &unhex(&v.digest));
            link(&mut chain_ref, seq, k, &digest);
        }
    }
    let (s0, s1) = (packets.first().map(|p| p[0]), packets.last().map(|p| p[0]));
    let (a0, a1) = (packets.first().map_or(0, |p| p[1]), packets.last().map_or(0, |p| p[1]));
    let o = outside(view.keys().copied(), s0, s1, lost_from);
    let outside = o.before + o.after - o.after_declared;
    let out = serde_json::json!({
        "population": { "seq_first": s0, "seq_last": s1, "packets_recorded": packets.len(), "arrival_first_us": a0, "arrival_last_us": a1, "seconds": (a1 - a0) as f64 / 1e6 },
        "packets_compared": compared, "packets_drawn": n_drawn, "packets_thinned": n_thinned, "packets_never_received": n_unseen,
        "recorded_events_stateless": recorded, "drawn_events": drawn, "drawn_events_recording": drawn_ref,
        "thinned_events": thinned, "thinned_events_stateless": thinned_stateless, "never_received_events_stateless": unseen,
        "residual_events": recorded as i64 - drawn_ref as i64 - thinned as i64 - unseen as i64,
        "ordered_hash_view": hex(&chain_view), "ordered_hash_recording": hex(&chain_ref), "hash_equal": chain_view == chain_ref && outside == 0, "hash_equal_over_compared": chain_view == chain_ref, "coverage_complete": outside == 0, "counts_equal": drawn == drawn_ref,
        "first_mismatch": first_mismatch, "packets_where_decoded_differs_from_word_count": stateless_differs, "word_count_minus_decoded": split_events, "differing_packets": splits,
        "view_packets_outside_recording": outside, "view_packets_before_recording": o.before, "view_packets_after_recording": o.after,
        "view_packets_after_the_declared_recording_end": o.after_declared, "recording_lost_from_seq": lost_from, "recording_error": summary["error"],
    });
    println!("{out}");
}

#[cfg(test)]
mod tests {
    use super::outside;

    #[test]
    fn picture_packets_after_a_declared_recording_end_are_not_a_coverage_hole() {
        let o = outside([1u64, 2, 3, 10, 11, 12].into_iter(), Some(2), Some(10), Some(11));
        assert_eq!((o.before, o.after), (1, 2));
        assert_eq!(o.before + o.after - o.after_declared, 1, "IMX636_CHECK_COUNTS_DECLARED_RECORDING_LOSS_AS_UNCOVERED");
        let o = outside([2u64, 5, 11].into_iter(), Some(2), Some(10), None);
        assert_eq!(o.before + o.after - o.after_declared, 1, "IMX636_CHECK_MUST_FLAG_UNDECLARED_PACKETS_AFTER_THE_RECORDING");
    }
}
