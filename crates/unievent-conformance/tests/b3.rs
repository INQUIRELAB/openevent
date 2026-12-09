//! B3 acceptance `B3-xdc1-codec`: XDC1 joins the workspace as `unievent-codec` and passes I8 at the decoder
//! boundary. Lossless on any byte string (every lead, every tail, codec 1 and 3), and on EVT 2.1 streams the bytes
//! and every event of every class decoded from them equal the original's.

use unievent_codec::{decode, encode, lead};
use unievent_conformance::archive::rewrite_messages_on;
use unievent_record::JsonValue;
use unievent_conformance::words::{cd, le, others, sensor, th, trigger};
use unievent_core::{Sink, Timestamp};
use unievent_evt::{Decoder, Evt21Decoder, TimeBase};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

/// Every event of every EVT 2.1 class, as the decoder delivers them.
#[derive(Default, Debug, PartialEq)]
struct Classes(Vec<(u8, Timestamp, u64)>);

impl Sink for Classes {
    fn cd_vector(&mut self, x0: u16, y: u16, p: u8, t: Timestamp, mask: u32) {
        self.0.push((p, t, (x0 as u64) << 48 | (y as u64) << 32 | mask as u64));
    }
    fn trigger(&mut self, t: Timestamp, id: u8, v: bool) {
        self.0.push((2, t, (id as u64) << 1 | v as u64));
    }
    fn others(&mut self, t: Timestamp, sub: u16, payload: u32) {
        self.0.push((3, t, (sub as u64) << 32 | payload as u64));
    }
    fn clock_epoch(&mut self, _: unievent_core::ClockEpoch, _: i64) {}
    fn flush(&mut self) {}
}

fn events(b: &[u8]) -> Classes {
    let mut d = Evt21Decoder::new().with_time_base(TimeBase::Absolute);
    let mut c = Classes::default();
    d.decode(b, &mut c);
    d.finish(&mut c);
    c
}

/// Words of every class and edge: single-bit, multi-bit and zero masks, x and y at 0x7FF, y wraps, TIME_HIGH with
/// non-zero low bits, a trigger, an OTHERS word, reserved types, the end-of-frame marker, the all-zero word.
fn edge_words() -> Vec<u64> {
    let mut w = vec![th(64), cd(32, 5, 1, 70, 1 << 3), cd(0x7E0, 0x7FF, 0, 70, 0b1011), cd(64, 0, 1, 71, 0), cd(0x7FF, 3, 0, 72, 1)];
    w.extend([th(128) | 0x55, trigger(130, 1, true), others(131, 0x14, 7), 0x3000_0000_0000_0001, 0xE000_0019_0000_0000, 0, th(192)]);
    w.extend((0..40).map(|i| cd((i * 32) as u16 & 0x7E0, (2047 - i * 97 % 2048) as u16, (i & 1) as u8, 200 + i as u64, 1 << (i % 32))));
    w.extend(sensor(256, 30, 4).0);
    w
}

/// Byte strings of every length from 0 to 40 with every lead, cut from edge words and from noise.
fn inputs() -> Vec<(Vec<u8>, usize)> {
    let words = le(&edge_words());
    let mut x = 0x2545_F491_4F6C_DD1Du64;
    let noise: Vec<u8> = (0..4096)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x as u8
        })
        .collect();
    let mut v = Vec::new();
    for src in [&words, &noise] {
        for len in 0..=40 {
            for l in 0..8 {
                v.push((src[3..3 + len].to_vec(), l));
            }
        }
        for cut in 0..8 {
            v.push((src[cut..src.len() - cut].to_vec(), lead(Some(cut as u64), src.len())));
        }
    }
    v
}

#[test]
fn today_b3_xdc1_lossless_any_bytes() {
    for (p, l) in inputs() {
        for stored in [false, true] {
            let back = decode(&encode(&p, l, stored, 3), p.len(), stored);
            assert_eq!(back.as_deref(), Ok(&p[..]), "{} B, lead {l}, stored {stored}: XDC1 changed the bytes", p.len());
        }
    }
}

#[test]
fn today_b3_xdc1_decoder_boundary() {
    // An EVT 2.1 stream cut into packets at word and non-word boundaries; each packet coded alone.
    let mut stream = le(&edge_words());
    stream.extend_from_slice(&[0xAB, 0xCD, 0xEF]);
    for step in [1, 7, 8, 13, 64, 200, stream.len()] {
        let mut back = Vec::new();
        for (i, p) in stream.chunks(step).enumerate() {
            let body = encode(p, lead(Some((i * step) as u64), p.len()), false, 3);
            back.extend_from_slice(&decode(&body, p.len(), false).unwrap_or_default());
        }
        assert_eq!(back, stream, "packets of {step} B: XDC1 output differs at the decoder boundary");
    }
    // These literal format words have independently specified CD, trigger and OTHERS outputs.
    let literal = le(&[0x8000_0001_0000_0000, 0x1180_0002_0000_000A, 0xA1C0_0101_0000_0000, 0xE200_0014_0000_0007]);
    let coded = encode(&literal, 0, false, 3);
    let restored = decode(&coded, literal.len(), false).unwrap();
    assert_eq!(events(&restored), Classes(vec![(1, 70, 2u64 << 32 | 10), (2, 71, 3), (3, 72, 0x14u64 << 32 | 7)]), "literal XDC1 event classes");
}

// ---- recovery properties (archive recovery modes), checked against damage the walk must stop at ----

mod recovery {
    use unievent_conformance::archive::{declaration, end, raw_at, small, Session};
    use unievent_contract::Tail;
    use unievent_contract::BackendContract;
    use unievent_record::{mcap, recover, Body, DurabilityLabel, Mode};

    fn decls() -> [BackendContract<'static>; 2] {
        [declaration(1, 1, true), declaration(2, 1, false)]
    }

    fn file() -> Vec<u8> {
        let d = decls();
        let mut s = Session::open(small(400), &d);
        for seq in 1..=12u64 {
            let k = (seq % 2) as usize;
            let _ = s.deliver(k as u32 + 1, &raw_at(&d[k], seq.div_ceil(2), &[seq as u8; 70], 0));
        }
        for d in &d {
            let _ = s.deliver(d.identity.stream.0, &end(d, 7, 6, Tail::Complete));
        }
        s.close()
    }

    fn ords(b: &[u8], m: Mode) -> Vec<u64> {
        recover(b, m, &[], &[]).map(|r| r.records.iter().map(|r| r.ord).collect()).unwrap_or_default()
    }

    #[test]
    fn point_in_time_prefixes_grow_with_the_cut() {
        let f = file();
        let whole = recover(&f, Mode::Strict, &decls(), &[]).map(|r| r.records.len());
        assert!(whole.as_ref().is_ok_and(|n| *n > 20), "strict on the whole file: {whole:?}");
        let mut before = Vec::new();
        for cut in 0..=f.len() {
            let now = ords(&f[..cut], Mode::PointInTime);
            assert!(now.starts_with(&before), "cut {cut}: {now:?} does not extend {before:?}");
            assert!(cut == f.len() || recover(&f[..cut], Mode::Strict, &decls(), &[]).is_err(), "strict read a file cut at {cut}");
            before = now;
        }
    }

    #[test]
    fn damage_stops_point_in_time_and_salvage_skips_it() {
        let f = file();
        let all = ords(&f, Mode::PointInTime);
        // one byte flipped in the middle of the second chunk: its CRC refuses it
        let r = recover(&f, Mode::PointInTime, &[], &[]).unwrap();
        let mut chunks = Vec::new();
        let mut o = 8;
        while let Some((op, body, end)) = mcap::record_at(&f, o) {
            if op == mcap::CHUNK {
                chunks.push(o + 9 + body.len() / 2);
            }
            o = end;
        }
        let at = chunks[1];
        let mut g = f.clone();
        g[at] ^= 0x40;
        let pit = ords(&g, Mode::PointInTime);
        let salvage = ords(&g, Mode::Salvage);
        assert!(recover(&g, Mode::Strict, &[], &[]).is_err());
        assert!(pit.len() < all.len() && all.starts_with(&pit), "point_in_time returned past the damage");
        assert!(salvage.len() > pit.len() && salvage.iter().all(|o| all.contains(o)), "salvage {salvage:?}");
        let s = recover(&g, Mode::Salvage, &[], &[]).unwrap();
        assert!(!s.holes.is_empty() && s.k < r.k);
        // a check past the hole cannot be judged, so salvage may mark a record unverified; its content is the same
        assert!(s.records.iter().all(|x| r.records.iter().any(|y| (y.ord, &y.topic, y.arrival_ns, &y.body) == (x.ord, &x.topic, x.arrival_ns, &x.body))), "salvage returned a record that differs");
        // an acknowledgment past the hole covers records salvage could not return
        let past = s.records.iter().any(|x| matches!(&x.body, Body::Json { t, value } if t == "durable_up_to" && value["ord_through"].as_str().and_then(|v| v.parse::<u64>().ok()).is_some_and(|o| o > s.k)));
        assert!(!past || matches!(s.durability, DurabilityLabel::AcknowledgedMissing { .. }), "durability {:?}", s.durability);
    }
}

// ---- no panic on any input (B3 fix 3): mutated archives and codec blocks, and three targeted lengths ----

/// The largest single allocation this thread asked for since it reset `HERE` (tests in this binary run on threads of
/// their own): a damaged length must never become one. Allocations inside the zstd C library are not seen. An
/// allocation above this thread's `FAIL_ABOVE` fails, as the system allocator's would when memory runs out.
struct Largest;
thread_local! {
    static HERE: Cell<usize> = const { Cell::new(0) };
    static REQUESTS: Cell<usize> = const { Cell::new(0) };
    static REQUESTED_BYTES: Cell<usize> = const { Cell::new(0) };
    static FAIL_ABOVE: Cell<usize> = const { Cell::new(usize::MAX) };
}

/// Notes an allocation of `n` bytes; whether it may go ahead.
fn note(n: usize) -> bool {
    let _ = HERE.try_with(|h| h.set(h.get().max(n)));
    let _ = REQUESTS.try_with(|h| h.set(h.get() + 1));
    let _ = REQUESTED_BYTES.try_with(|h| h.set(h.get().saturating_add(n)));
    FAIL_ABOVE.try_with(|f| n <= f.get()).unwrap_or(true)
}

unsafe impl GlobalAlloc for Largest {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        if !note(l.size()) {
            return std::ptr::null_mut();
        }
        unsafe { System.alloc(l) }
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        if !note(l.size()) {
            return std::ptr::null_mut();
        }
        unsafe { System.alloc_zeroed(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        if !note(n) {
            return std::ptr::null_mut();
        }
        unsafe { System.realloc(p, l, n) }
    }
}

#[global_allocator]
static WATCH: Largest = Largest;

#[test]
fn today_b3_no_panic_on_mutation() {
    use std::panic::{catch_unwind, AssertUnwindSafe};
    use unievent_conformance::archive::{declaration, end, raw_at, records, rewrite_metadata, small, Session};
    use unievent_contract::Tail;
    use unievent_record::{mcap, recover, Mode, Rec};

    let d = [declaration(1, 1, true)];
    let words = le(&edge_words());
    let mut s = Session::open(small(900), &d);
    for seq in 1..=8u64 {
        let _ = s.deliver(1, &raw_at(&d[0], seq, &words[..96 + seq as usize], 0));
    }
    let _ = s.deliver(1, &end(&d[0], 9, 8, Tail::Complete));
    let log = s.log.clone();
    let archive = s.close();
    let original = recover(&archive, Mode::PointInTime, &d, &[]).unwrap().records;
    let evidence = evidence_archive();
    let evidence_original = recover(&evidence, Mode::PointInTime, &d, &[]).unwrap().records;
    let same = |r: &Rec, source: &[Rec]| source.iter().any(|a| (a.ord, &a.topic, a.arrival_ns, &a.body) == (r.ord, &r.topic, r.arrival_ns, &r.body));
    // Successful controls make all three recovery modes observable. The recorder's log, rather than another
    // recovery call, pins every admitted/refused frame and makes an empty or shortened read fail.
    for mode in [Mode::Strict, Mode::PointInTime, Mode::Salvage] {
        let recovered = recover(&archive, mode, &d, &[]).unwrap();
        let frames: Vec<_> = recovered.records.iter().filter_map(|record| {
            match &record.body {
                unievent_record::Body::Packet { bytes, .. } => Some((record.ord, record.arrival_ns, None, bytes.as_slice())),
                unievent_record::Body::Refused { code, frame, .. } => Some((record.ord, record.arrival_ns, Some(*code), frame.as_slice())),
                _ => None,
            }
        }).collect();
        let expected: Vec<_> = log.iter().map(|l| (l.ord, l.arrival_ns, l.refused, l.bytes.as_slice())).collect();
        assert_eq!(frames, expected, "complete recovery must reproduce recorder log in {mode:?}");
    }
    let blocks: Vec<(Vec<u8>, usize, bool)> =
        inputs().into_iter().step_by(7).flat_map(|(p, l)| [false, true].map(|st| (encode(&p, l, st, 3), p.len(), st))).collect();

    let mut panics: Vec<String> = Vec::new();
    let mut strict_wrong: Vec<String> = Vec::new();
    let mut read_all = |g: &[u8], what: &str, source: &[Rec], semantic: bool| {
        for mode in [Mode::Strict, Mode::PointInTime, Mode::Salvage] {
            match catch_unwind(AssertUnwindSafe(|| recover(g, mode, &d, &[]))) {
                Err(_) => panics.push(format!("{what}, {mode:?}")),
                Ok(Ok(r)) => {
                    // CRC-valid semantic rewrites are new inputs, not authenticated originals. For those the fuzz
                    // contract is totality. Random bit damage must never invent records; strict must keep all.
                    if !semantic && (!r.records.iter().all(|r| same(r, source)) || (mode == Mode::Strict && r.records.len() != source.len())) {
                        strict_wrong.push(format!("{what}, {mode:?}"));
                    }
                    // Corrupted channel declarations can reclassify a message as foreign. Its valid later
                    // peers may be returned with uncertainty, so arbitrary byte rewrites do not imply a prefix
                    // of the original classification. The targeted chunk-damage test pins prefix/salvage behavior.
                    if !semantic && r.records.windows(2).any(|pair| pair[0].ord >= pair[1].ord) {
                        strict_wrong.push(format!("{what}, records are not an ordered subsequence"));
                    }
                },
                Ok(_) => {}
            }
        }
    };
    HERE.with(|h| h.set(0));
    let mut x = 0x0DDB_1A5E_5BAD_5EEDu64;
    let mut next = move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    for case in 0..3000 {
        let mut g = archive.clone();
        for _ in 0..1 + next() % 4 {
            let at = 8 + (next() % (g.len() as u64 - 8)) as usize;
            g[at] = next() as u8;
        }
        read_all(&g, &format!("archive case {case}"), &original, false);
    }
    let mut codec_panics = 0;
    for case in 0..3000 {
        let (mut b, len, stored) = blocks[(next() % blocks.len() as u64) as usize].clone();
        for _ in 0..1 + next() % 3 {
            let at = (next() % b.len() as u64) as usize;
            b[at] = next() as u8;
        }
        let len = if case % 5 == 0 { (next() % 4096) as usize } else { len };
        codec_panics += catch_unwind(|| decode(&b, len, stored)).is_err() as usize;
    }
    // a zstd chunk claiming u64::MAX bytes, before its CRC can be checked
    let chunk = records(&archive).into_iter().find(|r| r.1 == mcap::CHUNK).unwrap();
    let mut c = mcap::Cur::new(&archive[chunk.0 + 9..chunk.2]);
    let (t0, t1, _, crc, _) = (c.u64().unwrap(), c.u64().unwrap(), c.u64(), c.u32().unwrap(), c.str());
    let n = c.u64().unwrap() as usize;
    let mut body = mcap::Body::default();
    body.u64(t0).u64(t1).u64(u64::MAX).u32(crc).str("zstd").u64(n as u64).raw(c.take(n).unwrap());
    let huge = [&archive[..chunk.0], &body.record(mcap::CHUNK)[..], &archive[chunk.2..]].concat();
    read_all(&huge, "chunk of u64::MAX bytes", &original, false);
    // a CRC-valid source whose walk is all padding
    read_all(&rewrite_metadata(&archive, &mut |name, m| name == "event_vision_sdk.source" && m.insert("walk".into(), "====".into()).is_some()), "walk ====", &original, false);
    // semantic mutations: each integer of each CRC-valid JSON record (acknowledgments, a gap and its witnesses, a
    // termination, a clock mapping, closed) set to a boundary value, the record re-signed
    let mut jsons: Vec<JsonValue> = Vec::new();
    let _ = rewrite_messages_on(&evidence, &mut |_, data| {
        jsons.extend(std::str::from_utf8(data).ok().and_then(|t| t.parse::<JsonValue>().ok()).filter(|v| v["t"].is_string()));
        None
    });
    let boundary = ["0", "1", "4294967295", "4294967296", "18446744073709551614", "18446744073709551615"];
    let mut semantic = 0;
    for (k, v) in jsons.iter().enumerate() {
        for path in integers(v, String::new()) {
            let old = v.pointer(&path).and_then(JsonValue::as_str).and_then(|x| x.parse::<u64>().ok()).unwrap_or(0);
            let near = [old.wrapping_add(1).to_string(), old.wrapping_sub(1).to_string()];
            for val in boundary.iter().map(|b| b.to_string()).chain(near) {
                let mut e = v.clone();
                *e.pointer_mut(&path).unwrap() = JsonValue::from(val.clone());
                read_all(&with_json(&evidence, k, &e), &format!("record {k} {} {path} = {val}", v["t"]), &evidence_original, true);
                semantic += 1;
            }
        }
    }
    // beyond unsigned leaves: every member and element of every record replaced by each value
    // of another type or class (signed, boolean, null, enum strings, arrays, objects), arrays restructured, a witness
    // extent of each kind, and correlated edits that keep related members consistent
    let palette: Vec<JsonValue> = [
        "null", "true", "false", r#""""#, r#""-1""#, r#""-0""#, r#""-9223372036854775808""#, r#""9223372036854775807""#, r#""x""#, "[]", "{}", r#""missing""#,
        r#""overlap""#, r#""open""#, r#""open_or_faulted""#, r#""concluded""#, r#""overflow""#, r#""stop""#, r#""evidence_overflow""#,
        r#"{"kind":"missing","start":"5","end":"5"}"#, r#"{"kind":"overlap","start":"9","end":"2"}"#, r#"["4","4"]"#,
    ]
    .iter()
    .map(|t| t.parse().unwrap())
    .collect();
    for (k, v) in jsons.iter().enumerate() {
        for path in nodes(v, String::new()) {
            let old = v.pointer(&path).unwrap().clone();
            let mut edits: Vec<JsonValue> = palette.clone();
            if let JsonValue::Array(a) = &old {
                let mut drop_first = a.clone();
                drop_first.drain(..a.len().min(1));
                let doubled: Vec<JsonValue> = a.iter().take(1).chain(a.iter()).cloned().collect();
                let reversed: Vec<JsonValue> = a.iter().rev().cloned().collect();
                let longer: Vec<JsonValue> = a.iter().chain(a.last()).cloned().collect();
                edits.extend([drop_first, doubled, reversed, longer].map(JsonValue::Array));
            }
            for e in edits {
                let mut m = v.clone();
                *m.pointer_mut(&path).unwrap() = e.clone();
                read_all(&with_json(&evidence, k, &m), &format!("record {k} {} {path} = {e}", v["t"]), &evidence_original, true);
                semantic += 1;
            }
        }
        // correlated edits
        let mut joint = Vec::new();
        let set = |m: &mut JsonValue, p: &str, x: String| {
            if let Some(n) = m.pointer_mut(p) {
                *n = JsonValue::from(x);
            }
        };
        let num = |p: &str| v.pointer(p).and_then(JsonValue::as_str).and_then(|x| x.parse::<u64>().ok()).unwrap_or(0);
        if v["t"] == "recorder_gap" {
            let (r, s) = (num("/records"), num("/admission/seq"));
            let mut m = v.clone();
            set(&mut m, "/records", (r + 1).to_string());
            set(&mut m, "/admission/seq", (s + 1).to_string());
            joint.push(m);
            let mut m = v.clone();
            set(&mut m, "/witnesses/0/seq", s.to_string());
            m["witnesses"][0]["lost"] = format!(r#"["{s}","{s}"]"#).parse().unwrap();
            joint.push(m);
            let mut m = v.clone();
            set(&mut m, "/admission/epoch", "1".into());
            set(&mut m, "/admission/config", "2".into());
            joint.push(m);
        }
        if v["t"] == "clock_map" {
            let mut m = v.clone();
            set(&mut m, "/tick_from", num("/tick_to").to_string());
            set(&mut m, "/tick_to", num("/tick_from").to_string());
            joint.push(m);
        }
        if v["t"] == "durable_up_to" {
            let mut m = v.clone();
            set(&mut m, "/sync_index", u64::MAX.to_string());
            set(&mut m, "/ord_through", u64::MAX.to_string());
            joint.push(m);
        }
        for m in joint {
            read_all(&with_json(&evidence, k, &m), &format!("record {k} {} correlated", v["t"]), &evidence_original, true);
            semantic += 1;
        }
    }
    // the CRC-valid boundary fixtures: an acknowledgment with sync_index 0, and a witness
    // whose lost range ends at its own seq, u64::MAX
    let ack = jsons.iter().position(|v| v["t"] == "durable_up_to").unwrap();
    let mut zero = jsons[ack].clone();
    zero["sync_index"] = "0".into();
    read_all(&with_json(&evidence, ack, &zero), "sync_index 0", &evidence_original, true);
    let gap = jsons.iter().position(|v| v["t"] == "recorder_gap").unwrap();
    let mut top = jsons[gap].clone();
    let max = u64::MAX.to_string();
    top["witnesses"] = format!(r#"[{{"seq":"{max}","lost":["{max}","{max}"],"extent":null}}]"#).parse().unwrap();
    read_all(&with_json(&evidence, gap, &top), "witness lost.last = seq = u64::MAX", &evidence_original, true);
    // an XDC1 body whose raw column claims 64 MiB for 300 words
    let frame = zstd::bulk::compress(&le(&(0..600).map(|i| (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)).collect::<Vec<_>>()), 1).unwrap();
    let mut x1 = vec![0u8, 0, 0, 0];
    x1.extend_from_slice(&300u32.to_le_bytes());
    x1.extend_from_slice(&[0; 56]);
    x1.extend_from_slice(&(64u32 << 20).to_le_bytes());
    x1.extend_from_slice(&(frame.len() as u32).to_le_bytes());
    x1.extend_from_slice(&frame);
    codec_panics += catch_unwind(|| decode(&x1, 2400, false)).is_err() as usize;
    let largest = HERE.with(Cell::get);
    assert!(
        panics.is_empty() && codec_panics == 0 && strict_wrong.is_empty() && largest < 32 << 20 && semantic > 300,
        "{} archive reads panicked (first {:?}), {codec_panics} codec decodes panicked, recovery returned changed or missing records for {:?}, largest allocation {largest} B, {semantic} semantic mutations",
        panics.len(),
        panics.first(),
        strict_wrong.first()
    );
}

/// An archive of every JSON evidence type: data of boot (1, 1), a `recorder_gap` with a loss witness, a termination,
/// End, then a `clock_map` (on `/event_vision_sdk/clock`, in place of a second termination), acknowledgments and `closed`.
fn evidence_archive() -> Vec<u8> {
    use unievent_conformance::archive::{add_channel, declaration, end, raw_at, signed_json, small, Session};
    use unievent_contract::{AdmissionState, Tail, TxState};
    use unievent_record::{Gap, Witness};
    let d = [declaration(1, 1, true)];
    let mut s = Session::open(small(300), &d);
    for seq in 1..=3u64 {
        let _ = s.deliver(1, &raw_at(&d[0], seq, &[seq as u8; 40], 40 * (seq - 1)));
    }
    let admission = AdmissionState { seq: 6, epoch: 0, tick_hz: 0, watermark: 0, config: 0, tx: TxState::Concluded, confirmed: Some(false), end: 200, unplaced: false, ended: false };
    let gap = Gap { stream: 1, boot: 1, records: 2, bytes: 128, witnesses: vec![Witness { seq: 5, lost: Some((4, 4)), extent: None }], admission };
    s.rec.gap(&gap, 3000).unwrap();
    let _ = s.deliver(1, &raw_at(&d[0], 7, &[7; 40], 240));
    s.rec.termination(1, 1, 7, "supervisor", 4000).unwrap();
    s.rec.termination(1, 1, 7, "clock", 4001).unwrap();
    let _ = s.deliver(1, &end(&d[0], 8, 7, Tail::Complete));
    let f = add_channel(&s.close(), 900, "/event_vision_sdk/clock", "json");
    rewrite_messages_on(&f, &mut |_, data| {
        let v: JsonValue = std::str::from_utf8(data).ok()?.parse().ok()?;
        (v["observer"] == "clock").then(|| {
            let (ord, t) = (v["ord"].as_str().unwrap_or(""), v["time_ns"].as_str().unwrap_or(""));
            let samples = r#"[{"ord":"3","tick":"5","before_ns":"1","after_ns":"2"},{"ord":"0","tick":"9","before_ns":"3","after_ns":"4"}]"#;
            let text = format!(
                r#"{{"t":"clock_map","ord":"{ord}","time_ns":"{t}","stream":"1","boot":"1","epoch":"0","estimator":{{"id":"fit","version":"1","config_hash":"0"}},"tick_ref":"0","host_ref_ns":"0","skew_ppb":"-5","uncertainty_ns":"100","tick_from":"0","tick_to":"10","samples":{samples}"#
            );
            (Some(900), signed_json(&text))
        })
    })
}

/// JSON pointers to every string leaf of `v` that holds a decimal integer.
fn integers(v: &JsonValue, at: String) -> Vec<String> {
    match v {
        JsonValue::String(x) if !x.is_empty() && x.bytes().all(|c| c.is_ascii_digit()) => vec![at],
        JsonValue::Array(a) => a.iter().enumerate().flat_map(|(i, x)| integers(x, format!("{at}/{i}"))).collect(),
        JsonValue::Object(o) => o.iter().filter(|(k, _)| *k != "crc32c").flat_map(|(k, x)| integers(x, format!("{at}/{}", k.replace('~', "~0").replace('/', "~1")))).collect(),
        _ => Vec::new(),
    }
}

/// JSON pointers to every member and element of `v`, at any depth (its root left out).
fn nodes(v: &JsonValue, at: String) -> Vec<String> {
    let kids: Vec<(String, &JsonValue)> = match v {
        JsonValue::Array(a) => a.iter().enumerate().map(|(i, x)| (format!("{at}/{i}"), x)).collect(),
        JsonValue::Object(o) => o.iter().filter(|(k, _)| *k != "crc32c").map(|(k, x)| (format!("{at}/{}", k.replace('~', "~0").replace('/', "~1")), x)).collect(),
        _ => Vec::new(),
    };
    kids.into_iter().flat_map(|(p, x)| std::iter::once(p.clone()).chain(nodes(x, p))).collect()
}

/// `f` with its `k`-th JSON record replaced by `v`, re-signed.
fn with_json(f: &[u8], k: usize, v: &JsonValue) -> Vec<u8> {
    let mut v = v.clone();
    if let Some(o) = v.as_object_mut() {
        o.remove("crc32c");
    }
    let mut text = v.to_string();
    text.pop();
    let mut n = 0;
    rewrite_messages_on(f, &mut |_, data| {
        let json = std::str::from_utf8(data).ok().and_then(|t| t.parse::<JsonValue>().ok()).is_some_and(|v| v["t"].is_string());
        n += json as usize;
        (json && n == k + 1).then(|| (None, unievent_conformance::archive::signed_json(&text)))
    })
}

// ---- decode budgets: archive metadata remains bounded; oversized codec bodies allocate nothing ----

/// A zstd frame of `blocks` RLE blocks of 128 KiB of zeros each, stating its content size, window 128 KiB: 4 bytes
/// expand to 128 KiB, so 1 MiB of frame states 32 GiB.
fn rle_frame(blocks: u64) -> Vec<u8> {
    let mut z = vec![0x28, 0xB5, 0x2F, 0xFD, 0xC0, 7 << 3];
    z.extend_from_slice(&(blocks << 17).to_le_bytes());
    for i in 0..blocks {
        let header = (i + 1 == blocks) as u32 | 1 << 1 | (1 << 17) << 3;
        z.extend_from_slice(&header.to_le_bytes()[..3]);
        z.push(0);
    }
    z
}

#[test]
fn today_b3_decode_budget() {
    use unievent_conformance::archive::{declaration, end, raw_at, records, small, Session};
    use unievent_contract::Tail;
    use unievent_record::{crc32, mcap, recover, recover_within, DecodeBudget, Mode, ReadError};

    let d = [declaration(1, 1, true)];
    let mut s = Session::open(small(900), &d);
    for seq in 1..=8u64 {
        let _ = s.deliver(1, &raw_at(&d[0], seq, &[seq as u8; 200], 0));
    }
    let _ = s.deliver(1, &end(&d[0], 9, 8, Tail::Complete));
    let archive = s.close();
    let chunk = records(&archive).into_iter().find(|r| r.1 == mcap::CHUNK).unwrap();
    let mut c = mcap::Cur::new(&archive[chunk.0 + 9..chunk.2]);
    let (t0, t1) = (c.u64().unwrap(), c.u64().unwrap());
    // the first chunk replaced by a zstd chunk of `frame` stating `size` bytes with CRC `crc`
    let swap = |frame: &[u8], size: u64, crc: u32| {
        let mut b = mcap::Body::default();
        b.u64(t0).u64(t1).u64(size).u32(crc).str("zstd").u64(frame.len() as u64).raw(frame);
        [&archive[..chunk.0], &b.record(mcap::CHUNK)[..], &archive[chunk.2..]].concat()
    };
    let most = DecodeBudget::DEFAULT.per_record as usize;
    let refused = |r: &Result<unievent_record::Recovery, ReadError>, need: u64| matches!(r, Err(ReadError::Budget { offset, need: n }) if *offset == chunk.0 as u64 && *n == need);

    // a chunk's records are workspace: 80 MiB from 2.5 KiB, every CRC right, past a 64 MiB workspace
    let tight = DecodeBudget { workspace: 64 << 20, ..DecodeBudget::DEFAULT };
    let size = 80u64 << 20;
    let crc = crc32(&vec![0u8; size as usize]);
    let over = swap(&rle_frame(size >> 17), size, crc);
    HERE.with(|h| h.set(0));
    let r = recover_within(&over, Mode::PointInTime, &d, &[], tight);
    let here = HERE.with(Cell::get);
    assert!(refused(&r, size) && here <= most, "a chunk of 80 MiB under a 64 MiB budget: {:?}, largest allocation {here} B", r.as_ref().map(|r| r.records.len()));

    // a cut chunk read as a stream by salvage, 120 MiB of its stated 160 MiB decodable: refused at the workspace
    let size = 160u64 << 20;
    let frame = rle_frame(size >> 17);
    let streamed = swap(&frame, size, 0);
    let streamed = &streamed[..chunk.0 + 9 + 44 + 14 + 4 * 960];
    HERE.with(|h| h.set(0));
    let r = recover_within(streamed, Mode::Salvage, &d, &[], tight);
    let here = HERE.with(Cell::get);
    let at_chunk = matches!(r, Err(ReadError::Budget { offset, .. }) if offset == chunk.0 as u64);
    assert!(at_chunk && here <= most, "a cut chunk streaming 120 MiB under a 64 MiB budget: {:?}, largest allocation {here} B", r.as_ref().map(|r| r.records.len()));

    // 32 GiB from 1 MiB, in every mode, and cut inside the frame for salvage
    let size = 32u64 << 30;
    let bomb = swap(&rle_frame(size >> 17), size, 0);
    let cut = &bomb[..chunk.0 + (1 << 19)];
    // a zstd chunk whose frame asks a 1 GiB window for 1 MiB of content it does not state: salvage decodes it as a
    // stream, which would hold that window, past the 256 MiB workspace
    let mut wide = vec![0x28, 0xB5, 0x2F, 0xFD, 0x00, 20 << 3];
    wide.extend_from_slice(&[1, 0, 0]);
    let windowed = swap(&wide, 1 << 20, 0);
    // the aggregate: 1 KiB for the whole read
    let small_total = DecodeBudget { aggregate: 1 << 10, ..DecodeBudget::DEFAULT };
    let starts: Vec<u64> = records(&archive).iter().map(|r| r.0 as u64).collect();
    HERE.with(|h| h.set(0));
    let mut wrong = Vec::new();
    for mode in [Mode::Strict, Mode::PointInTime, Mode::Salvage] {
        let r = recover(&bomb, mode, &d, &[]);
        if !refused(&r, size) {
            wrong.push(format!("32 GiB, {mode:?}: {:?}", r.map(|r| r.records.len())));
        }
        let r = recover_within(&archive, mode, &d, &[], small_total);
        if !matches!(r, Err(ReadError::Budget { offset, .. }) if starts.contains(&offset)) {
            wrong.push(format!("1 KiB aggregate, {mode:?}: {:?}", r.map(|r| r.records.len())));
        }
    }
    // the cut stream grows until the workspace refuses it (need: that growth); the window is refused whole
    for (what, g, need) in [("32 GiB cut", cut, None), ("1 GiB window", &windowed[..], Some(1 << 30))] {
        let r = recover(g, Mode::Salvage, &d, &[]);
        let at_chunk = matches!(r, Err(ReadError::Budget { offset, .. }) if offset == chunk.0 as u64);
        if !need.map_or(at_chunk, |n| refused(&r, n)) {
            wrong.push(format!("{what}, salvage: {:?}", r.map(|r| r.records.len())));
        }
    }
    // a tool's zstd chunk whose stated size (no CRC covers it) is damaged to 32 GiB: a defect, and salvage reads its
    // records as a stream within the budget; the read is not refused
    let mut c2 = mcap::Cur::new(&archive[chunk.0 + 9..chunk.2]);
    let (_, _, _, crc0, _) = (c2.u64(), c2.u64(), c2.u64(), c2.u32().unwrap(), c2.str());
    let n = c2.u64().unwrap() as usize;
    let damaged = swap(&zstd::bulk::compress(c2.take(n).unwrap(), 1).unwrap(), 32 << 30, crc0);
    let all = recover(&archive, Mode::PointInTime, &d, &[]).map(|r| r.records.len());
    let (pit, salvage) = (recover(&damaged, Mode::PointInTime, &d, &[]), recover(&damaged, Mode::Salvage, &d, &[]));
    if pit.is_err() || salvage.as_ref().map(|r| r.records.len()).ok() != all.as_ref().ok().copied() {
        wrong.push(format!("size damaged to 32 GiB: point_in_time {:?}, salvage {:?} of {all:?}", pit.map(|r| r.records.len()), salvage.map(|r| r.records.len())));
    }
    let here = HERE.with(Cell::get);
    // within the default workspace a stream may grow past one record's limit, never past the workspace
    let room = DecodeBudget::DEFAULT.workspace as usize;
    assert!(wrong.is_empty() && here <= room, "decodes past the budget: {wrong:#?}; largest allocation {here} B");
}

#[test]
fn today_b3_codec_budget() {
    use unievent_codec::{decode_within, unzstd_within, Error};
    // 80 MiB of zstd from 2.5 KiB, and an 8 MiB XDC1 body (stored columns), each under a smaller limit
    let frame = rle_frame(640);
    let mut payload = Vec::new();
    while payload.len() < 8 << 20 {
        payload.extend_from_slice(&le(&edge_words()));
    }
    let body = encode(&payload, 0, true, 3);
    let whole = decode(&body, payload.len(), true);
    HERE.with(|h| h.set(0));
    REQUESTS.with(|h| h.set(0));
    REQUESTED_BYTES.with(|h| h.set(0));
    let z = unzstd_within(&frame, 80 << 20, true, 64 << 20).map(|v| v.len());
    let x = decode_within(&body, payload.len(), true, 1 << 20).map(|v| v.len());
    let here = HERE.with(Cell::get);
    let requests = REQUESTS.with(Cell::get);
    let requested = REQUESTED_BYTES.with(Cell::get);
    assert!(
        z == Err(Error::Budget) && x == Err(Error::Budget) && requests == 0 && requested == 0 && whole.as_deref() == Ok(&payload[..]),
        "zstd {z:?}, XDC1 {x:?}, {requests} allocation requests totaling {requested} B (largest {here} B); the default limit decodes the body: {}",
        whole.is_ok()
    );
}

// ---- budgets: every retained class charged, workspace apart, zstd's own
// allocations metered, failed attempts refunded, encodings read alike ----

/// `f` with each chunk's records compressed by `z` (a tool's recompression).
fn recompress(f: &[u8], z: &dyn Fn(&[u8]) -> Vec<u8>) -> Vec<u8> {
    use unievent_conformance::archive::records;
    use unievent_record::mcap;
    let mut out = f[..8].to_vec();
    for (at, op, end) in records(f) {
        if op != mcap::CHUNK {
            out.extend_from_slice(&f[at..end]);
            continue;
        }
        let mut c = mcap::Cur::new(&f[at + 9..end]);
        let (start, stop, size, crc) = (c.u64().unwrap(), c.u64().unwrap(), c.u64().unwrap(), c.u32().unwrap());
        let _ = c.str();
        let n = c.u64().unwrap() as usize;
        let body = z(c.take(n).unwrap());
        let mut b = mcap::Body::default();
        b.u64(start).u64(stop).u64(size).u32(crc).str("zstd").u64(body.len() as u64).raw(&body);
        out.extend_from_slice(&b.record(mcap::CHUNK));
    }
    out
}

/// The least value of the budget field `set` changes at which reading `f` in `mode` is not refused for budget.
fn least(f: &[u8], mode: unievent_record::Mode, d: &[unievent_contract::BackendContract], set: &dyn Fn(u64) -> unievent_record::DecodeBudget) -> u64 {
    use unievent_record::{recover_within, ReadError};
    let ok = |v: u64| !matches!(recover_within(f, mode, d, &[], set(v)), Err(ReadError::Budget { .. }));
    let (mut lo, mut hi) = (0u64, 1u64 << 40);
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if ok(mid) {
            hi = mid
        } else {
            lo = mid + 1
        }
    }
    lo
}

#[test]
fn today_b3_budget_every_class() {
    use unievent_conformance::archive::{declaration, raw_at, rewrite_metadata, small, Session};
    use unievent_contract::{AdmissionState, TxState};
    use unievent_record::{recover, recover_within, DecodeBudget, Gap, Mode, ReadError, Witness};
    let d = [declaration(1, 1, true)];
    let big = 300usize << 10;
    // one archive per class, each with one record of that class above 128 KiB
    let build = |class: &str| -> Vec<u8> {
        let mut s = Session::open(small(4 << 20), &d);
        let _ = s.deliver(1, &raw_at(&d[0], 1, &[1; 40], 0));
        match class {
            "packet" => _ = s.deliver(1, &raw_at(&d[0], 2, &vec![2; big], 40)),
            "refused frame" => _ = s.deliver(1, &vec![0xAB; big]),
            "json" => {
                let witnesses = (0..3000u64).map(|i| Witness { seq: 3 + 2 * i, lost: Some((2 + 2 * i, 2 + 2 * i)), extent: None }).collect();
                let admission = AdmissionState { seq: 6100, epoch: 0, tick_hz: 0, watermark: 0, config: 0, tx: TxState::Concluded, confirmed: Some(false), end: 40, unplaced: false, ended: false };
                s.rec.gap(&Gap { stream: 1, boot: 1, records: 3000, bytes: 64, witnesses, admission }, 3000).unwrap();
            }
            _ => {}
        }
        let f = s.close();
        match class {
            "metadata" => rewrite_metadata(&f, &mut |name, m| name == "event_vision_sdk.source" && m.insert("serial".into(), "S".repeat(big)).is_some()),
            _ => f,
        }
    };
    let per = DecodeBudget { per_record: 128 << 10, ..DecodeBudget::DEFAULT };
    let mut wrong = Vec::new();
    for class in ["packet", "refused frame", "json", "metadata"] {
        let f = build(class);
        let whole = recover(&f, Mode::PointInTime, &d, &[]).map(|r| r.records.len());
        let r = recover_within(&f, Mode::PointInTime, &d, &[], per);
        if whole.is_err() || !matches!(r, Err(ReadError::Budget { need, .. }) if need > 128 << 10) {
            wrong.push(format!("{class}: default {whole:?}, 128 KiB per record {:?}", r.map(|r| r.records.len())));
        }
    }
    assert!(wrong.is_empty(), "records read past the per-record budget: {wrong:#?}");
}

#[test]
fn today_b3_budget_failed_attempt_refunded() {
    use unievent_conformance::archive::{declaration, raw_at, records, small, Session};
    use unievent_record::{crc32, mcap, recover, recover_within, Body, DecodeBudget, Mode, ReadError};
    // a chunk whose CRC holds over 4 valid packets and then an unknown record: the whole-chunk attempt decodes the
    // packets and fails, and salvage reads them again as the chunk's valid prefix
    let d = [declaration(1, 1, true)];
    let mut s = Session::open(small(1 << 20), &d);
    for seq in 1..=4u64 {
        let _ = s.deliver(1, &raw_at(&d[0], seq, &[seq as u8; 200], 200 * (seq - 1)));
    }
    let closed = s.close();
    let chunk = records(&closed).into_iter().find(|r| r.1 == mcap::CHUNK).unwrap();
    // Compare the same candidate's retained records. Later close-ack chunks are separate salvage candidates
    // which may legitimately be skipped under a tighter budget; they do not belong to this refund check.
    let f = closed[..chunk.2].to_vec();
    let mut c = mcap::Cur::new(&f[chunk.0 + 9..chunk.2]);
    let (t0, t1, _, _, _) = (c.u64().unwrap(), c.u64().unwrap(), c.u64(), c.u32(), c.str());
    let n = c.u64().unwrap() as usize;
    let mut recs = c.take(n).unwrap().to_vec();
    recs.extend_from_slice(&mcap::Body::default().record(0x7F));
    let mut b = mcap::Body::default();
    b.u64(t0).u64(t1).u64(recs.len() as u64).u32(crc32(&recs)).str("").u64(recs.len() as u64).raw(&recs);
    let g = [&f[..chunk.0], &b.record(mcap::CHUNK)[..], &f[chunk.2..]].concat();
    let packets = |r: &unievent_record::Recovery| r.records.iter().filter(|x| matches!(x.body, Body::Packet { .. })).count();
    assert_eq!(recover(&g, Mode::Salvage, &d, &[]).unwrap().records, recover(&f, Mode::Salvage, &d, &[]).unwrap().records, "failed-attempt fixture changed recovered records or bytes");
    let all = recover(&g, Mode::Salvage, &d, &[]).map(|r| packets(&r));
    let set = |a: u64| DecodeBudget { aggregate: a, ..DecodeBudget::DEFAULT };
    let a = least(&g, Mode::Salvage, &d, &set);
    let at_least = recover_within(&g, Mode::Salvage, &d, &[], set(a)).map(|r| packets(&r));
    let below = recover_within(&g, Mode::Salvage, &d, &[], set(a.saturating_sub(1)));
    // the failed whole-chunk attempt costs nothing: the damaged file needs what the intact one does
    let intact = least(&f, Mode::Salvage, &d, &set);
    // the same chunk cut inside its unknown record: no whole-chunk attempt, so the prefix read alone meets the budget
    let cut = &g[..chunk.0 + b.record(mcap::CHUNK).len() - 1];
    let a2 = least(cut, Mode::Salvage, &d, &set);
    let cut_least = recover_within(cut, Mode::Salvage, &d, &[], set(a2)).map(|r| packets(&r));
    assert!(
        all == Ok(4) && at_least == Ok(4) && matches!(below, Err(ReadError::Budget { .. })) && a == intact && cut_least == Ok(4),
        "salvage returns {all:?} packets; at the least aggregate {a} B (intact file: {intact} B), {at_least:?}; one byte less: {:?}; the cut chunk at its least aggregate {a2} B: {cut_least:?} (budget exhaustion must be an error, never a shorter prefix)",
        below.map(|r| packets(&r))
    );
}

#[test]
fn today_b3_budget_encodings_equivalent() {
    use unievent_conformance::archive::{declaration, end, raw_at, small, Session};
    use unievent_contract::Tail;
    use unievent_record::{recover_within, DecodeBudget, Mode};
    // the same records in uncompressed and zstd chunks: accepted alike at both retained edges
    let d = [declaration(1, 1, true)];
    let mut s = Session::open(small(2 << 10), &d);
    for seq in 1..=60u64 {
        let _ = s.deliver(1, &raw_at(&d[0], seq, &[seq as u8; 300], 300 * (seq - 1)));
    }
    let _ = s.deliver(1, &end(&d[0], 61, 60, Tail::Complete));
    let f = s.close();
    let z = recompress(&f, &|r| zstd::bulk::compress(r, 3).unwrap());
    let aggregate = |a: u64| DecodeBudget { aggregate: a, ..DecodeBudget::DEFAULT };
    let per_record = |p: u64| DecodeBudget { per_record: p, ..DecodeBudget::DEFAULT };
    let mut wrong = Vec::new();
    for mode in [Mode::PointInTime, Mode::Salvage] {
        for (edge, set) in [("aggregate", &aggregate as &dyn Fn(u64) -> DecodeBudget), ("per record", &per_record)] {
            let (a, b) = (least(&f, mode, &d, set), least(&z, mode, &d, set));
            if a != b {
                wrong.push(format!("{mode:?}, {edge}: uncompressed reads from {a} B, zstd from {b} B"));
            }
        }
        let retained = |g: &[u8]| recover_within(g, mode, &d, &[], DecodeBudget::DEFAULT).map(|r| (r.retained, r.records.len()));
        if retained(&f) != retained(&z) || retained(&f).is_err() {
            wrong.push(format!("{mode:?}: (retained, records) uncompressed {:?}, zstd {:?}", retained(&f), retained(&z)));
        }
    }
    // no valid recording is refused for its length by default: no aggregate limit, per-record and workspace limits kept
    let def = DecodeBudget::DEFAULT;
    assert!(
        wrong.is_empty() && def.aggregate == u64::MAX && def.per_record == 64 << 20 && def.workspace == 256 << 20,
        "encodings judged apart: {wrong:#?}; default budget {def:?}"
    );
}

#[test]
fn today_b3_budget_xdc1_edge() {
    // a valid 60 MiB payload of raw-class words: its columns (raw words and one tag each) take 67.5 MiB of workspace,
    // above the 64 MiB per-record limit, which bounds only the payload
    let word = 0x3000_0000_0000_0001u64.to_le_bytes();
    let payload: Vec<u8> = word.iter().copied().cycle().take(60 << 20).collect();
    let body = encode(&payload, 0, false, 1);
    let back = decode(&body, payload.len(), false);
    assert!(back.as_deref() == Ok(&payload[..]), "a valid 60 MiB all-raw payload under the default budget: {:?}", back.map(|b| b.len()));
}

#[test]
fn today_b3_workspace_meters_zstd() {
    use std::io::Write;
    use unievent_conformance::archive::{declaration, raw_at, records, small, Session};
    use unievent_record::{mcap, recover, recover_within, DecodeBudget, Mode, ReadError};
    // chunks recompressed as zstd streams asking an 8 MiB window, the input cut inside one: salvage decodes it as a
    // stream, whose window and buffers zstd allocates for itself
    let d = [declaration(1, 1, true)];
    let mut s = Session::open(small(512 << 10), &d);
    let mut x = 0x2545_F491_4F6C_DD1Du64;
    for seq in 1..=3000u64 {
        let p: Vec<u8> = (0..500)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                (x % 7) as u8
            })
            .collect();
        let _ = s.deliver(1, &raw_at(&d[0], seq, &p, 500 * (seq - 1)));
    }
    let z = recompress(&s.close(), &|r| {
        let mut e = zstd::stream::Encoder::new(Vec::new(), 1).unwrap();
        e.window_log(23).unwrap();
        e.include_contentsize(false).unwrap();
        e.write_all(r).unwrap();
        e.finish().unwrap()
    });
    let chunks: Vec<(usize, u8, usize)> = records(&z).into_iter().filter(|r| r.1 == mcap::CHUNK).collect();
    let t = chunks[chunks.len() - 2];
    let cut = &z[..t.0 + (t.2 - t.0) * 7 / 10];
    let tight = DecodeBudget { workspace: (8 << 20) + (64 << 10), ..DecodeBudget::DEFAULT };
    let refused = recover_within(cut, Mode::Salvage, &d, &[], tight);
    HERE.with(|h| h.set(0));
    let read = recover(cut, Mode::Salvage, &d, &[]).map(|r| r.records.len());
    let largest = HERE.with(Cell::get);
    let before = recover(&z[..t.0], Mode::PointInTime, &d, &[]).map(|r| r.records.len());
    assert!(
        matches!(refused, Err(ReadError::Budget { offset, .. }) if offset == t.0 as u64)
            && read.as_ref().is_ok_and(|n| before.as_ref().is_ok_and(|b| n > b))
            && largest >= 8 << 20,
        "an 8 MiB window under 8 MiB + 64 KiB of workspace: {:?}; under the default: {read:?} records (before the cut chunk {before:?}), largest allocation seen {largest} B",
        refused.map(|r| r.records.len())
    );
}

// ---- the word loop's checks hoisted out of it: the decoder accepts exactly what a per-word checking decoder does ----

/// XDC1 decode as the per-word checking loop wrote it (ca3f126), columns taken whole: the reference for which
/// bodies are defects.
fn reference_decode(body: &[u8], payload_len: usize, stored: bool) -> Option<Vec<u8>> {
    let u32_at = |at: usize| u32::from_le_bytes(body[at..at + 4].try_into().unwrap()) as usize;
    if body.len() < 72 || !matches!(body[1], 0 | 2) || body[2..4] != [0, 0] {
        return None;
    }
    let (lead, n, v2) = (body[0] as usize, u32_at(4), body[1] == 2);
    let tail = payload_len.checked_sub(lead)?.checked_sub(n.checked_mul(8)?)?;
    if lead > 7 || tail > 7 {
        return None;
    }
    let lens: Vec<(usize, usize)> = (0..8).map(|i| (u32_at(8 + 8 * i), u32_at(12 + 8 * i))).collect();
    if 72 + lead + tail + lens.iter().map(|l| l.1).sum::<usize>() != body.len() || lens[0].0 != n {
        return None;
    }
    let mut at = 72 + lead;
    let mut cols = Vec::new();
    for &(raw, comp) in &lens {
        let frame = &body[at..at + comp];
        at += comp;
        cols.push(match (raw, comp) {
            (0, 0) => Vec::new(),
            _ if stored && raw == comp => frame.to_vec(),
            _ if stored || raw == 0 || comp == 0 || raw > 8 * n + 8 => return None,
            _ => zstd::bulk::decompress(frame, raw).ok().filter(|c| c.len() == raw)?,
        });
    }
    let [tag, xl, xh, yl, yh, mk, th, rw] = <[Vec<u8>; 8]>::try_from(cols).ok()?;
    let mut out = body[72..72 + lead].to_vec();
    let (mut ic, mut im, mut it, mut ir, mut ypred, mut thpred) = (0, 0, 0, 0, 0u16, 0u32);
    let (mut xpred, mut tpred) = (0u16, 0u64);
    let unzigzag = |z: u16| -> u16 { if z & 1 == 0 { z >> 1 } else { 0u16.wrapping_sub((z >> 1) + 1) } };
    let take = |c: &[u8], i: &mut usize, k: usize| -> Option<u64> {
        let b = c.get(*i..*i + k)?;
        *i += k;
        Some(b.iter().rev().fold(0u64, |v, &x| v << 8 | x as u64))
    };
    for &tg in &tag {
        let w = match tg {
            0..=0x7F => {
                let xv = (take(&xl, &mut ic.clone(), 1)? | take(&xh, &mut ic.clone(), 1)? << 8) as u16;
                let dy = (take(&yl, &mut ic.clone(), 1)? | take(&yh, &mut ic.clone(), 1)? << 8) as u16;
                ic += 1;
                if v2 {
                    if xv & 0x7800 != 0 || dy > 0x7FF {
                        return None;
                    }
                    xpred = xpred.wrapping_add(unzigzag(xv & 0x7FF)) & 0x7FF;
                    ypred = ypred.wrapping_add(unzigzag(dy)) & 0x7FF;
                    tpred = (tpred + (tg as u64 & 63)) % 64;
                    let (x0, mask) = if xv & 0x8000 != 0 { (xpred, take(&mk, &mut im, 4)? as u32) } else { (xpred & !31, 1u32 << (xpred & 31)) };
                    out.extend_from_slice(&((tg as u64 >> 6) << 60 | tpred << 54 | (x0 as u64) << 43 | (ypred as u64) << 32 | mask as u64).to_le_bytes());
                    continue;
                }
                ypred = ypred.wrapping_add(dy);
                let (x0, mask) = if xv & 0x8000 != 0 { (xv & 0x7FFF, take(&mk, &mut im, 4)? as u32) } else { (xv & !31, 1u32 << (xv & 31)) };
                if x0 > 0x7FF || ypred > 0x7FF {
                    return None;
                }
                (tg as u64 >> 6) << 60 | (tg as u64 & 63) << 54 | (x0 as u64) << 43 | (ypred as u64) << 32 | mask as u64
            }
            0x80 => {
                let d = take(&th, &mut it, 4)? as u32;
                if d > 0x0FFF_FFFF {
                    return None;
                }
                thpred = thpred.wrapping_add(d) & 0x0FFF_FFFF;
                8u64 << 60 | (thpred as u64) << 32
            }
            0xFF => take(&rw, &mut ir, 8)?,
            _ => return None,
        };
        out.extend_from_slice(&w.to_le_bytes());
    }
    if [xl.len(), xh.len(), yl.len(), yh.len()] != [ic; 4] || im != mk.len() || it != th.len() || ir != rw.len() {
        return None;
    }
    out.extend_from_slice(&body[body.len() - tail..]);
    Some(out)
}

#[test]
fn today_b3_xdc1_checks_hoisted() {
    // stored and compressed bodies of every input, each with up to 3 bytes changed (column lengths and tags among
    // them): the decoder and the per-word reference agree on every body, defect or bytes
    let blocks: Vec<(Vec<u8>, usize, bool)> = inputs().into_iter().flat_map(|(p, l)| [false, true].map(|st| (encode(&p, l, st, 3), p.len(), st)).into_iter().chain([false, true].map(|st| (unievent_codec::encode2(&p, l, st, 3), p.len(), st)))).collect();
    let mut x = 0x5DEE_CE66_D1CE_4E5Bu64;
    let mut next = move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    let (mut differ, mut defects) = (Vec::new(), 0);
    for case in 0..20_000 {
        let (mut b, len, stored) = blocks[(next() % blocks.len() as u64) as usize].clone();
        for _ in 0..case % 4 {
            let at = (next() % b.len() as u64) as usize;
            b[at] = next() as u8;
        }
        let (got, want) = (decode(&b, len, stored).ok(), reference_decode(&b, len, stored));
        defects += want.is_none() as usize;
        if got != want && differ.len() < 5 {
            differ.push(format!("case {case}: decoder {:?}, reference {:?}", got.map(|v| v.len()), want.map(|v| v.len())));
        }
    }
    assert!(differ.is_empty() && defects > 5000, "the decoder and the per-word reference disagree: {differ:#?} ({defects} defects)");
}

// ---- budgets (and a refusal's need): records dropped with a chunk refunded, a
// bounded policy for files from outside, sizes charged before what they size is built ----

/// The time bounds and records (opcode, record bytes) of the uncompressed chunk `ch` of `f`.
fn chunk_records(f: &[u8], ch: (usize, u8, usize)) -> ((u64, u64), Vec<(u8, Vec<u8>)>) {
    use unievent_record::mcap;
    let mut c = mcap::Cur::new(&f[ch.0 + 9..ch.2]);
    let times = (c.u64().unwrap(), c.u64().unwrap());
    let _ = (c.u64(), c.u32(), c.str());
    let n = c.u64().unwrap() as usize;
    let inner = c.take(n).unwrap();
    let (mut out, mut i) = (Vec::new(), 0);
    while let Some((op, _, end)) = mcap::record_at(inner, i) {
        out.push((op, inner[i..end].to_vec()));
        i = end;
    }
    (times, out)
}

/// An uncompressed chunk record holding `recs`, its CRC right.
fn chunk_of(times: (u64, u64), recs: &[u8]) -> Vec<u8> {
    use unievent_record::{crc32, mcap};
    let mut b = mcap::Body::default();
    b.u64(times.0).u64(times.1).u64(recs.len() as u64).u32(crc32(recs)).str("").u64(recs.len() as u64).raw(recs);
    b.record(mcap::CHUNK)
}

#[test]
fn today_b3_budget_duplicate_refunded() {
    use unievent_conformance::archive::{declaration, raw_at, records, small, Session};
    use unievent_record::{mcap, recover, Body, Mode, Recovery};
    // packets 1 to 4 in one chunk, packet 2 repeated after itself (each file ends after that chunk): the read keeps
    // 1 and 2, refuses the repeat and drops the rest of the chunk, so it retains what the chunk of 1 and 2 alone does;
    // salvage then reads 3 and 4 and retains what the intact chunk does
    let d = [declaration(1, 1, true)];
    let mut s = Session::open(small(1 << 20), &d);
    for seq in 1..=4u64 {
        let _ = s.deliver(1, &raw_at(&d[0], seq, &[seq as u8; 200], 200 * (seq - 1)));
    }
    let f = s.close();
    let ch = records(&f).into_iter().find(|r| r.1 == mcap::CHUNK).unwrap();
    let (times, recs) = chunk_records(&f, ch);
    let second = recs.iter().enumerate().filter(|(_, r)| r.0 == mcap::MESSAGE).nth(1).unwrap().0;
    let file = |inner: &[&Vec<u8>]| [&f[..ch.0], &chunk_of(times, &inner.iter().copied().flatten().copied().collect::<Vec<u8>>())[..]].concat();
    let all: Vec<&Vec<u8>> = recs.iter().map(|r| &r.1).collect();
    let mut repeated = all.clone();
    repeated.insert(second + 1, &recs[second].1);
    let (damaged, kept, intact) = (file(&repeated), file(&all[..=second]), file(&all));
    let packets = |r: &Recovery| r.records.iter().filter(|x| matches!(x.body, Body::Packet { .. })).count();
    let used = |g: &[u8], mode| recover(g, mode, &d, &[]).map(|r| (r.retained, packets(&r)));
    let (pit, pit_kept) = (used(&damaged, Mode::PointInTime), used(&kept, Mode::PointInTime));
    let (salvage, salvage_intact) = (used(&damaged, Mode::Salvage), used(&intact, Mode::Salvage));
    assert!(
        pit.as_ref().is_ok_and(|p| p.1 == 2) && pit == pit_kept && salvage.as_ref().is_ok_and(|p| p.1 == 4) && salvage == salvage_intact,
        "(retained B, packets) after the repeat: point_in_time {pit:?}, the chunk of 1 and 2 alone {pit_kept:?}; salvage {salvage:?}, the intact chunk {salvage_intact:?}"
    );
}

#[test]
fn today_b3_budget_bounded_policy() {
    use unievent_conformance::archive::{declaration, raw_at, small, Session};
    use unievent_record::{recover, recover_within, DecodeBudget, Mode, ReadError};
    // 128 packets of 256 KiB of zeros, each chunk recompressed by zstd: a small file whose records expand to 32 MiB
    let bound = 16u64 << 20;
    let d = [declaration(1, 1, true)];
    let mut s = Session::open(small(4 << 20), &d);
    for seq in 1..=128u64 {
        let _ = s.deliver(1, &raw_at(&d[0], seq, &vec![0; 256 << 10], (256 << 10) * (seq - 1)));
    }
    let z = recompress(&s.close(), &|r| zstd::bulk::compress(r, 3).unwrap());
    let open = recover(&z, Mode::PointInTime, &d, &[]).map(|r| (r.retained, r.records.len()));
    let policy = DecodeBudget::bounded(bound);
    let bounded = [Mode::PointInTime, Mode::Salvage].map(|m| recover_within(&z, m, &d, &[], policy).map(|r| r.retained));
    assert!(
        open.as_ref().is_ok_and(|r| r.0 > bound) && (z.len() as u64) < bound / 64 && bounded.iter().all(|r| matches!(r, Err(ReadError::Budget { .. }))) && policy.aggregate == bound,
        "a {} B file: (retained B, records) under the default {open:?}; under the bounded policy of {bound} B {bounded:?} ({policy:?})",
        z.len()
    );
}

#[test]
fn today_b3_budget_preflight() {
    use unievent_conformance::archive::{declaration, end, raw_at, records, rewrite_messages, signed_json, small, unchunk, Session};
    use unievent_contract::Tail;
    use unievent_record::{mcap, recover_within, DecodeBudget, Mode, ReadError};
    // structures whose sizes the input states, 8 MiB of input each: the read charges them before building them, or
    // builds none it does not keep, so no allocation passes 1 MiB
    let d = [declaration(1, 1, true)];
    let mut s = Session::open(small(900), &d);
    for seq in 1..=8u64 {
        let _ = s.deliver(1, &raw_at(&d[0], seq, &[seq as u8; 200], 0));
    }
    let _ = s.deliver(1, &end(&d[0], 9, 8, Tail::Complete));
    let f = s.close();
    let ch = records(&f).into_iter().find(|r| r.1 == mcap::CHUNK).unwrap();
    let after_chunk = |rec: Vec<u8>| [&f[..ch.2], &rec[..], &f[ch.2..]].concat();
    // 512 Ki message index entries; maps of 1 Mi empty entries (32 MiB as a vector of entries)
    let index = after_chunk(mcap::Body::default().u16(1).bytes(&vec![0; 8 << 20]).record(mcap::MESSAGE_INDEX));
    let mut entries = mcap::Body::default();
    for _ in 0..1 << 20 {
        entries.str("").str("");
    }
    let meta = |name: &str| after_chunk(mcap::Body::default().str(name).bytes(&entries.0).record(mcap::METADATA));
    let (profile, other) = (meta("event_vision_sdk.big"), meta("tool.big"));
    let channel = after_chunk(mcap::Body::default().u16(777).u16(0).str("/x").str("json").bytes(&entries.0).record(mcap::CHANNEL));
    // the first JSON record replaced by one holding an 8 MiB escaped string, every record at top level
    let mut first = true;
    let json = unchunk(&rewrite_messages(&f, &mut |data| {
        (data.first() == Some(&b'{') && std::mem::take(&mut first)).then(|| signed_json(&format!(r#"{{"t":"note","s":"\n{}""#, "a".repeat(8 << 20))))
    }));
    let small_total = DecodeBudget { aggregate: 1 << 20, ..DecodeBudget::DEFAULT };
    let small_ws = DecodeBudget { workspace: 1 << 20, ..DecodeBudget::DEFAULT };
    let def = DecodeBudget::DEFAULT;
    // (name, file, mode, budget, refused for budget)
    let cases = [
        ("message index, strict, 1 MiB aggregate", &index, Mode::Strict, small_total, true),
        ("message index, point_in_time (not kept)", &index, Mode::PointInTime, def, false),
        ("event-vision-sdk.* metadata past one record's limit", &profile, Mode::PointInTime, def, true),
        ("other metadata (not kept)", &other, Mode::PointInTime, def, false),
        ("channel map (not kept)", &channel, Mode::PointInTime, def, false),
        ("escaped JSON string, 1 MiB workspace", &json, Mode::PointInTime, small_ws, true),
    ];
    let mut wrong = Vec::new();
    for (name, g, mode, budget, refused) in cases {
        HERE.with(|h| h.set(0));
        let r = recover_within(g, mode, &d, &[], budget);
        let here = HERE.with(Cell::get);
        if matches!(r, Err(ReadError::Budget { .. })) != refused || here > 1 << 20 {
            wrong.push(format!("{name}: {:?}, largest allocation {here} B", r.map(|r| r.records.len())));
        }
    }
    assert!(wrong.is_empty(), "allocated before the budget was charged: {wrong:#?}");
}

#[test]
fn today_b3_budget_strict_metadata_name() {
    use unievent_conformance::archive::{declaration, end, raw_at, records, small, Session};
    use unievent_contract::Tail;
    use unievent_record::{mcap, recover_within, DecodeBudget, Mode, ReadError};
    // Strict keeps a copy of every metadata record's name for the layout check. A name the record states, 8 MiB of it
    // under a 1 MiB aggregate budget, is charged before it is copied: the read is refused for the budget, and no
    // allocation passes 1 MiB. The same name in point-in-time mode, which keeps none, is never copied either.
    let d = [declaration(1, 1, true)];
    let mut s = Session::open(small(900), &d);
    for seq in 1..=8u64 {
        let _ = s.deliver(1, &raw_at(&d[0], seq, &[seq as u8; 200], 0));
    }
    let _ = s.deliver(1, &end(&d[0], 9, 8, Tail::Complete));
    let f = s.close();
    let ch = records(&f).into_iter().find(|r| r.1 == mcap::CHUNK).unwrap();
    let after_chunk = |rec: Vec<u8>| [&f[..ch.2], &rec[..], &f[ch.2..]].concat();
    let named = after_chunk(mcap::Body::default().str(&"n".repeat(8 << 20)).bytes(&[]).record(mcap::METADATA));
    let small_total = DecodeBudget { aggregate: 1 << 20, ..DecodeBudget::DEFAULT };
    // (name, mode, refused for budget)
    let cases = [("strict, 1 MiB aggregate", Mode::Strict, true), ("point_in_time (not kept)", Mode::PointInTime, false)];
    let mut wrong = Vec::new();
    for (name, mode, refused) in cases {
        HERE.with(|h| h.set(0));
        let r = recover_within(&named, mode, &d, &[], small_total);
        let here = HERE.with(Cell::get);
        if matches!(r, Err(ReadError::Budget { .. })) != refused || here > 1 << 20 {
            wrong.push(format!("{name}: {:?}, largest allocation {here} B", r.map(|r| r.records.len())));
        }
    }
    assert!(wrong.is_empty(), "a metadata name copied before it was charged: {wrong:#?}");
}

#[test]
fn today_b3_budget_need_current() {
    use unievent_conformance::archive::{declaration, raw_at, records, small, Session};
    use unievent_record::{mcap, recover_within, DecodeBudget, Mode};
    // after the first chunk, damage, then two zstd chunks salvage's scan cannot read in 1 MiB of workspace: one
    // stating 2 MiB, which the workspace refuses, and one stating 512 KiB, whose output the allocator cannot give
    // (no refusal): each is listed with its own need
    let d = [declaration(1, 1, true)];
    let mut s = Session::open(small(900), &d);
    for seq in 1..=4u64 {
        let _ = s.deliver(1, &raw_at(&d[0], seq, &[seq as u8; 200], 200 * (seq - 1)));
    }
    let f = s.close();
    let ch = records(&f).into_iter().find(|r| r.1 == mcap::CHUNK).unwrap();
    let zstd_chunk = |size: u64| {
        let frame = rle_frame(size >> 17);
        let mut b = mcap::Body::default();
        b.u64(0).u64(0).u64(size).u32(0).str("zstd").u64(frame.len() as u64).raw(&frame);
        b.record(mcap::CHUNK)
    };
    let (big, half) = (zstd_chunk(2 << 20), zstd_chunk(512 << 10));
    let g = [&f[..ch.2], &[0xFF; 32][..], &big, &half].concat();
    let want = vec![((ch.2 + 32) as u64, 2u64 << 20), ((ch.2 + 32 + big.len()) as u64, 512 << 10)];
    let tight = DecodeBudget { workspace: 1 << 20, ..DecodeBudget::DEFAULT };
    FAIL_ABOVE.with(|x| x.set(448 << 10));
    let r = recover_within(&g, Mode::Salvage, &d, &[], tight).map(|r| r.over_budget);
    FAIL_ABOVE.with(|x| x.set(usize::MAX));
    assert!(r.as_ref() == Ok(&want), "salvage's candidates past the budget {r:?}, expected {want:?} (offset, need)");
}

#[test]
fn today_b3_xdc2_lossless_any_bytes() {
    for (p, l) in inputs() {
        for stored in [false, true] {
            let body = unievent_codec::encode2(&p, l, stored, 3);
            assert_eq!(decode(&body, p.len(), stored).as_deref(), Ok(&p[..]), "{} B, lead {l}, stored {stored}: XDC2 changed the bytes", p.len());
        }
    }
}

#[test]
fn today_b3_xdc1_to_xdc2_to_xdc1_is_exact() {
    let fixture = std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/../unievent-backend-genx320/fixtures/hand_wave2_slice.raw")).unwrap();
    let mut cases = inputs();
    cases.extend(fixture.chunks(65536).enumerate().map(|(i, c)| (c.to_vec(), lead(Some((i * 65536) as u64), c.len()))));
    for (p, l) in cases {
        let one = encode(&p, l, false, 3);
        let two = unievent_codec::encode2(&decode(&one, p.len(), false).unwrap(), l, false, 3);
        assert_eq!(two[1], 2, "XDC2_BODY_MUST_NAME_ITS_VERSION");
        let again = encode(&decode(&two, p.len(), false).unwrap(), l, false, 3);
        assert_eq!(again, one, "{} B, lead {l}: XDC1 to XDC2 to XDC1 changed the body", p.len());
    }
}

#[test]
fn today_b3_xdc2_refuses_other_versions_and_wide_values() {
    let p = le(&edge_words());
    let good = unievent_codec::encode2(&p, 0, true, 3);
    let mut b = good.clone();
    b[1] = 1;
    assert_eq!(decode(&b, p.len(), true), Err(unievent_codec::Error::Header), "XDC_VERSION_MUST_BE_0_OR_2: 1");
    for v in [3u8, 0xFF] {
        let mut b = good.clone();
        b[1] = v;
        assert_eq!(decode(&b, p.len(), true), Err(unievent_codec::Error::Version { found: v, supported: 2 }), "XDC_VERSION_ABOVE_THE_READER_MUST_BE_NAMED: {v}");
    }
    let col = |i: usize| u32::from_le_bytes(good[8 + 8 * i..12 + 8 * i].try_into().unwrap()) as usize;
    let mut b = good.clone();
    b[72 + col(0) + col(1)] |= 0x08;
    assert_eq!(decode(&b, p.len(), true), Err(unievent_codec::Error::Range), "XDC2_X_ABOVE_11_BITS_MUST_BE_REFUSED");
}

#[test]
fn today_b3_archive_codes_evt21_words_as_xdc2() {
    use unievent_conformance::archive::{declaration, raw_at, small, Session};
    let d = [declaration(1, 1, true)];
    let words: Vec<u8> = le(&edge_words()).repeat(64);
    let mut s = Session::open(small(1 << 20), &d);
    let _ = s.deliver(1, &raw_at(&d[0], 1, &words, 0));
    let f = s.close();
    let mut versions = Vec::new();
    rewrite_messages_on(&f, &mut |_, m| {
        if m.len() > 32 && m[0] == 1 && m[1] == 1 {
            let header = u16::from_le_bytes([m[30], m[31]]) as usize;
            versions.push(m[24 + header + 1]);
        }
        None
    });
    assert!(!versions.is_empty() && versions.iter().all(|&v| v == 2), "ARCHIVE_MUST_WRITE_XDC2: {versions:?}");
}

#[test]
fn today_b3_an_archive_body_newer_than_the_reader_is_named() {
    use unievent_conformance::archive::{declaration, raw_at, small, Session};
    use unievent_record::{recover, Mode};
    let d = [declaration(1, 1, true)];
    let words: Vec<u8> = le(&edge_words()).repeat(64);
    let mut s = Session::open(small(1 << 20), &d);
    let _ = s.deliver(1, &raw_at(&d[0], 1, &words, 0));
    let f = s.close();
    assert!(recover(&f, Mode::Strict, &[], &[]).is_ok(), "the XDC2 archive must read whole at the current version");
    let was = unievent_codec::set_supported_version(1);
    let strict = recover(&f, Mode::Strict, &[], &[]).map(|_| ()).map_err(|e| e.to_string());
    let point = recover(&f, Mode::PointInTime, &[], &[]).map(|r| format!("{r:?}"));
    unievent_codec::set_supported_version(was);
    let want = "unsupported archive version 2 (this reader supports up to 1)";
    assert!(strict.as_ref().is_err_and(|e| e.contains(want)), "UNSUPPORTED_VERSION_NAMED_IN_STRICT: {strict:?}");
    let kept = point.as_ref().map(|r| r.contains("UnsupportedVersion { offset: ") && r.contains("found: 2, supported: 1"));
    assert_eq!(kept, Ok(true), "UNSUPPORTED_VERSION_KEPT_IN_RECOVERY");
}
