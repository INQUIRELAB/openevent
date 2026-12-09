//! I7, replay equals live in the reference execution. A stage's output does not depend on how its input was cut
//! (transport chunks, capture frames). After a gap, a stage delivers only what it can place exactly: every event
//! after the gap is an event of the uninterrupted stream with its true time, and the count of those it cannot place
//! holds the true number. How a stage resynchronises (for EVT 2.1: CD words before the next TIME_HIGH) is its
//! declared policy; the model accepts any policy that meets this.
//!
//! Checkpoint and restore (or replay from a declared origin) equals the uninterrupted run is `chunk_invariant`
//! with the cut at the checkpoint; replay from a declared origin meets it (B2).

use std::io;
use unievent_capture::replay::{ReplayFaults, ReplaySource, EOF_MARKER};
use unievent_capture::{Capture, Frame, FrameMeta, FrameSource, SourceGuarantees};
use unievent_conformance::gen::{chunks, evt21_words, evt2_words, evt3_words, le16, le32, le64, splits, Rng};
use unievent_conformance::words::{cd, le, sensor, th, Ev, Events};
use unievent_conformance::Rec;
use unievent_core::count::{Certainty, Count, Unit};
use unievent_core::Geometry;
use unievent_evidence::{AcquisitionId, Stage};
use unievent_evt::{AnyDecoder, Decoder, Evt21Decoder, EvtFormat, TimeBase, WordOrder};

/// The model, partitions: the output over every cut of `input` equals the output over the whole.
fn chunk_invariant<O: PartialEq>(input: &[u8], cut_sets: &[Vec<usize>], run: impl Fn(&[&[u8]]) -> O) -> bool {
    let whole = run(&[input]);
    cut_sets.iter().all(|c| run(&chunks(input, c)) == whole)
}

/// The model, after a gap: `got` is a subsequence of `truth` (the events of the data that survived, with true times),
/// and `counted`, the stage's count of the events it could not place, holds the number missing from it.
fn resumes(truth: &[Ev], got: &[Ev], counted: Count) -> bool {
    let mut t = truth.iter();
    got.iter().all(|g| t.any(|e| e == g)) && counted.unit() == Unit::Events && counted.contains((truth.len() - got.len()) as u64)
}

// ---- planted defects ----

#[test]
fn plant_i7_chunk_drops_carry() {
    // A stage that treats every chunk as a self-contained frame loses the word cut by a chunk boundary.
    let (words, _) = sensor(0, 50, 3);
    let input = le(&words);
    let per_frame = |parts: &[&[u8]]| {
        let mut d = Evt21Decoder::new();
        let mut got = Events::default();
        for p in parts {
            d.decode_frame(p, &mut got);
        }
        got.0
    };
    assert!(!chunk_invariant(&input, &[vec![12, input.len()]], per_frame));
}

const AFTER_GAP: [Ev; 2] = [(0, 0, 1, 448), (32, 7, 0, 460)];

#[test]
fn plant_i7_stale_state_after_gap() {
    let e = |n| Count::exact(Unit::Events, n);
    assert!(!resumes(&AFTER_GAP, &[(0, 0, 1, 320), (32, 7, 0, 460)], e(0))); // first event placed with pre-gap time
    assert!(resumes(&AFTER_GAP, &[(32, 7, 0, 460)], e(1)));
}

#[test]
fn plant_i7_uncounted_drop_after_gap() {
    assert!(!resumes(&AFTER_GAP, &[(32, 7, 0, 460)], Count::exact(Unit::Events, 0)));
    assert!(resumes(&AFTER_GAP, &[(32, 7, 0, 460)], Count::at_least(Unit::Events, 0)));
}

// ---- today's code ----

#[test]
fn today_i7_decoder_rechunk_hash_equal() {
    for seed in 0..1000 {
        let mut r = Rng(7_000_000 + seed);
        let n = 1 + r.below(2000) as usize;
        let g = Geometry::new(1 + r.below(2048) as u16, 1 + r.below(2048) as u16);
        for (fmt, mut bytes) in [
            (EvtFormat::Evt2, le32(&evt2_words(&mut r, n))),
            (EvtFormat::Evt21, le64(&evt21_words(&mut r, n))),
            (EvtFormat::Evt3, le16(&evt3_words(&mut r, n))),
        ] {
            bytes.truncate(bytes.len() - r.below(3) as usize);
            let cuts: Vec<Vec<usize>> = (0..4).map(|_| splits(&mut r, bytes.len())).collect();
            let run = |parts: &[&[u8]]| {
                let mut d = AnyDecoder::new(fmt, Some(g), WordOrder::Native, TimeBase::FirstTimeHigh);
                let mut rec = Rec::default();
                for p in parts {
                    d.decode(p, &mut rec);
                }
                d.finish(&mut rec);
                (rec.0, *d.counters())
            };
            assert!(chunk_invariant(&bytes, &cuts, run), "seed {seed} {fmt:?}");
        }
    }
}

/// Capture frames cut at the given whole-word offsets, each closed by the end-of-frame marker, one period apart.
struct Cut<'a> {
    parts: Vec<&'a [u8]>,
    i: usize,
    buf: Vec<u8>,
}

impl FrameSource for Cut<'_> {
    fn next_frame(&mut self) -> io::Result<Option<Frame<'_>>> {
        let Some(p) = self.parts.get(self.i) else { return Ok(None) };
        self.buf.clear();
        self.buf.extend_from_slice(p);
        self.buf.extend_from_slice(&EOF_MARKER.to_le_bytes());
        let meta = FrameMeta { sequence: self.i as u32, timestamp_us: 4000 * self.i as i64, error: false, bytesused: self.buf.len() as u32 };
        self.i += 1;
        Ok(Some(Frame { data: &self.buf, meta }))
    }

    /// Every part is delivered.
    fn guarantees(&self) -> SourceGuarantees {
        SourceGuarantees { startup_continuous: true, ..SourceGuarantees::default() }
    }

    /// One recording, however it is cut: one acquisition.
    fn acquisition(&self) -> Option<AcquisitionId> {
        AcquisitionId::durable(7).ok()
    }
}

#[test]
fn today_i7_capture_reframing_hash_equal() {
    // A sensor stream, and one with a hole in sensor time inside it (data the sensor lost, 100 TIME_HIGH units after
    // word 9000): a frame cut just before the hole, as the first frame boundary or a later one, changes nothing either.
    let (words, truth) = sensor(0, 3000, 5);
    let (mut holed, mut holed_truth) = sensor(0, 1500, 5);
    let (tail, tail_truth) = sensor(64 * 1600, 1500, 5);
    holed.extend(tail);
    holed_truth.extend(tail_truth);
    let mut r = Rng(7_100_000);
    for (words, truth, extra) in [(words, truth, vec![]), (holed, holed_truth, vec![vec![8998], vec![4000, 8998]])] {
        let truth: Vec<Ev> = truth.into_iter().flatten().collect();
        let input = le(&words);
        let mut cuts: Vec<Vec<usize>> = (0..8)
            .map(|_| {
                let mut c: Vec<usize> = splits(&mut r, words.len()).into_iter().map(|w| w * 8).collect();
                c.dedup();
                c
            })
            .collect();
        cuts.extend(extra.into_iter().map(|c: Vec<usize>| c.into_iter().map(|w| w * 8).chain([input.len()]).collect()));
        let run = |parts: &[&[u8]]| {
            let src = Cut { parts: parts.to_vec(), i: 0, buf: Vec::new() };
            let mut cap = Capture::with_decoder(src, Evt21Decoder::new().with_geometry(320, 320).with_time_base(TimeBase::Absolute));
            let mut got = Events::default();
            let mut archive = Vec::new();
            while cap.step(&mut got, &mut |b: &[u8]| archive.extend_from_slice(b)).unwrap().is_some() {}
            // records and overlap pairs, identities included (the source's acquisition is stable); anomalies about the
            // framing itself (`frame_period_unknown`) depend on the cut by design
            let l = cap.ledger().0;
            (got.0, l.records(), l.overlaps(), archive)
        };
        assert!(chunk_invariant(&input, &cuts, run));
        let whole = run(&[&input]);
        assert_eq!(whole.0, truth, "reframing must preserve the known sensor events");
        assert_eq!(whole.3, input, "reframing must archive every sensor byte");
    }
}

#[test]
fn today_i7_gap_resumes_without_stale_time() {
    // Steps of 4 words (TIME_HIGH + 3 CD), frames of 6 words: frame 4 (words 24..30) is lost, and frame 5 opens
    // with two CD words whose TIME_HIGH (word 28) was in the lost frame.
    let (words, evs) = sensor(0, 400, 3);
    let payload = le(&words);
    let mut src = ReplaySource::new(&payload, 7, 6);
    (src.min_words, src.faults) = (6, ReplayFaults { lose_counted: Some(4), ..ReplayFaults::default() });
    let mut cap = Capture::with_decoder(src, Evt21Decoder::new().with_geometry(320, 320).with_time_base(TimeBase::Absolute));
    let mut got = Events::default();
    while cap.step(&mut got, &mut |_: &[u8]| {}).unwrap().is_some() {}
    let before: Vec<Ev> = evs[..24].iter().flatten().copied().collect();
    let truth: Vec<Ev> = evs[30..].iter().flatten().copied().collect();
    assert_eq!(got.0[..before.len()], before[..], "before the gap");
    let after = &got.0[before.len()..];
    // The events after the gap that the decode stage could not place are its records (this stream has no others);
    // the lost frame's own record (Transport, SequenceGap) counts the gap, a different population.
    let decode: Vec<Count> = cap.ledger().0.records().iter().filter(|r| r.stage == Stage::Decode).map(|r| r.events).collect();
    let lo = decode.iter().map(|c| c.lo()).sum();
    let counted = match decode.iter().all(|c| c.certainty() == Certainty::Exact) {
        true => Count::exact(Unit::Events, lo),
        false => Count::at_least(Unit::Events, lo),
    };
    assert!(resumes(&truth, after, counted), "first events after the gap {:?}, truth {:?}, decode stage counted {counted:?}", &after[..3], &truth[..3]);
}

#[test]
fn today_i7_silent_gap_resumes_without_stale_time() {
    // As above, but frame 4 is lost silently: the sequence numbers stay contiguous, so only the sensor clock (frame
    // 5's first TIME_HIGH, word 32, steps past word 20's) shows the gap. Host timestamps alone never decide it.
    let (words, evs) = sensor(0, 400, 3);
    let payload = le(&words);
    let mut src = ReplaySource::new(&payload, 7, 6);
    (src.min_words, src.faults) = (6, ReplayFaults { lose_silent: Some(4), ..ReplayFaults::default() });
    let mut cap = Capture::with_decoder(src, Evt21Decoder::new().with_geometry(320, 320).with_time_base(TimeBase::Absolute));
    let mut got = Events::default();
    while cap.step(&mut got, &mut |_: &[u8]| {}).unwrap().is_some() {}
    let before: Vec<Ev> = evs[..24].iter().flatten().copied().collect();
    let truth: Vec<Ev> = evs[30..].iter().flatten().copied().collect();
    assert_eq!(got.0[..before.len()], before[..], "before the silent gap");
    let after = &got.0[before.len()..];
    let decode: Vec<Count> = cap.ledger().0.records().iter().filter(|r| r.stage == Stage::Decode).map(|r| r.events).collect();
    let lo = decode.iter().map(|c| c.lo()).sum();
    let counted = match decode.iter().all(|c| c.certainty() == Certainty::Exact) {
        true => Count::exact(Unit::Events, lo),
        false => Count::at_least(Unit::Events, lo),
    };
    assert!(resumes(&truth, after, counted), "silent gap: first events after it {:?}, truth {:?}, decode stage counted {counted:?}", &after[..3], &truth[..3]);
}

#[test]
fn today_i7_silent_gap_small_step_resumes_without_stale_time() {
    // Frames of 4 words, the fourth (frame 3) lost silently. In the first stream it held the first TIME_HIGH of unit
    // 192, and frame 4 opens with two CD words of that unit before the sensor repeats it: a step of one unit, no hole.
    // In the second, frame 4 holds no TIME_HIGH, so the sensor clock shows nothing before its events are placed. Only
    // the host timestamps show the gap.
    let unit = |t: u64| vec![th(t), cd(0, 1, 1, t + 1, 1), cd(32, 2, 0, t + 2, 1), cd(64, 3, 1, t + 3, 1)];
    let c = |x0: u16, t: u64| cd(x0, 9, 1, t, 1);
    let ev = |x0: u16, t: i64| (x0, 9, 1, t);
    let next: [Ev; 3] = [(0, 1, 1, 257), (32, 2, 0, 258), (64, 3, 1, 259)];
    let cases = [
        (
            "one-unit step",
            [unit(0), unit(64), unit(128), vec![c(0, 140), th(192), c(32, 193), c(64, 194)], vec![c(96, 200), c(128, 201), th(192), c(160, 202)], unit(256)].concat(),
            [&[ev(96, 200), ev(128, 201), ev(160, 202)][..], &next].concat(),
        ),
        (
            "no TIME_HIGH",
            [unit(0), unit(64), unit(128), unit(192), vec![c(0, 196), c(32, 197), c(64, 198), c(96, 199)], unit(256)].concat(),
            [&[ev(0, 196), ev(32, 197), ev(64, 198), ev(96, 199)][..], &next].concat(),
        ),
    ];
    for (name, words, truth) in cases {
        let payload = le(&words);
        let mut src = ReplaySource::new(&payload, 7, 4);
        (src.min_words, src.faults) = (4, ReplayFaults { lose_silent: Some(3), ..ReplayFaults::default() });
        let mut cap = Capture::with_decoder(src, Evt21Decoder::new().with_geometry(320, 320).with_time_base(TimeBase::Absolute));
        let mut got = Events::default();
        while cap.step(&mut got, &mut |_: &[u8]| {}).unwrap().is_some() {}
        // the three frames before the gap hold 9 events
        let after = got.0.get(9..).unwrap_or_default();
        let decode: Vec<Count> = cap.ledger().0.records().iter().filter(|r| r.stage == Stage::Decode).map(|r| r.events).collect();
        let lo = decode.iter().map(|c| c.lo()).sum();
        let counted = match decode.iter().all(|c| c.certainty() == Certainty::Exact) {
            true => Count::exact(Unit::Events, lo),
            false => Count::at_least(Unit::Events, lo),
        };
        assert!(resumes(&truth, after, counted), "{name}: events after the silent gap {after:?}, truth {truth:?}, decode stage counted {counted:?}");
    }
}

#[test]
fn today_i7_startup_silent_gap_resumes_without_stale_time() {
    // Regression: the first frame sets the time base at TIME_HIGH 0; the second, holding TIME_HIGH 64, is lost
    // silently at the first boundary, where no host step has a period to be compared with; the survivor opens with a
    // CD word of unit 64 before the sensor repeats TIME_HIGH 64. Only the source can vouch for that boundary.
    let unit = |t: u64| vec![th(t), cd(0, 1, 1, t + 1, 1), cd(32, 2, 0, t + 2, 1), cd(64, 3, 1, t + 3, 1)];
    let words = [unit(0), unit(64), vec![cd(96, 9, 1, 80, 1), th(64), cd(128, 9, 0, 96, 1), cd(160, 9, 1, 97, 1)], unit(128)].concat();
    let truth: Vec<Ev> = [(96, 9, 1, 80), (128, 9, 0, 96), (160, 9, 1, 97), (0, 1, 1, 129), (32, 2, 0, 130), (64, 3, 1, 131)].to_vec();
    let payload = le(&words);
    let mut src = ReplaySource::new(&payload, 7, 4);
    (src.min_words, src.faults) = (4, ReplayFaults { lose_silent: Some(1), ..ReplayFaults::default() });
    let mut cap = Capture::with_decoder(src, Evt21Decoder::new().with_geometry(320, 320).with_time_base(TimeBase::Absolute));
    let mut got = Events::default();
    while cap.step(&mut got, &mut |_: &[u8]| {}).unwrap().is_some() {}
    // the first frame holds 3 events
    let after = got.0.get(3..).unwrap_or_default();
    let decode: Vec<Count> = cap.ledger().0.records().iter().filter(|r| r.stage == Stage::Decode).map(|r| r.events).collect();
    let lo = decode.iter().map(|c| c.lo()).sum();
    let counted = match decode.iter().all(|c| c.certainty() == Certainty::Exact) {
        true => Count::exact(Unit::Events, lo),
        false => Count::at_least(Unit::Events, lo),
    };
    assert!(resumes(&truth, after, counted), "events after the startup gap {after:?}, truth {truth:?}, decode stage counted {counted:?}");
}

// ---- I7, replay from a declared origin (phase B2) ----

/// Replay declares origins on a recording that crosses the 2^34 us wrap and on one whose time steps back inside a
/// packet (a later TIME_HIGH below the packet's first); replayed from each origin, the source publishes the packets
/// of the uninterrupted run from that seq on, and a decoder started at the origin's declared tick decodes what the
/// uninterrupted decoder does (`chunk_invariant` with the cut at the origin).
#[test]
fn today_i7_replay_from_origin_equals_run() {
    use unievent_backend::{Backend as _, Poll};
    use unievent_backend_replay as replay;
    let payloads = [le(&sensor((1 << 34) - 64 * 30, 90, 5).0), le(&[sensor(64 * 1000, 40, 5).0, sensor(64 * 990, 40, 5).0].concat())];
    for (i, payload) in payloads.iter().enumerate() {
        let options = replay::Options {
            stream: unievent_core::StreamId(7),
            boot: unievent_core::BootId(70),
            sensor: "GenX320",
            window: 400,
            max_packet: 512,
            mode: replay::Mode::Freewheel,
        };
        let open = || replay::Replay::open(payload, options).ok();
        let drain = |r: &mut replay::Replay| {
            let mut out = Vec::new();
            while let Ok(Poll::Packet(p)) = r.poll(std::time::Instant::now()) {
                out.push((p.seq, p.ticks, format!("{p:?}")));
            }
            out
        };
        let run = open().map(|mut r| drain(&mut r)).unwrap_or_default();
        let origins = open().map(|r| r.origins()).unwrap_or_default();
        // The case each recording is for: origins after the wrap, or an origin whose packet steps back below its tick.
        let wrapped = origins.iter().filter(|o| o.tick >= 1 << 34).count();
        let th = |o: &replay::Origin| (u64::from_le_bytes(payload[o.offset as usize..][..8].try_into().unwrap_or_default()) >> 32 & 0x0FFF_FFFF) << 6;
        let stepped = origins.iter().filter(|o| run.iter().any(|(seq, t, _)| *seq == o.seq && t.is_some_and(|t| t.0 < th(o)))).count();
        let exercised = if i == 0 { wrapped > 1 } else { stepped > 0 };
        assert!(run.len() > 20 && origins.len() > 4 && exercised, "recording {i}: {} packets, origins {origins:?}", run.len());

        // A decoder restored at an origin knows only its declared tick: the TIME_HIGH there, wraps counted. A tick that
        // is not the origin's TIME_HIGH shifts every event by the difference.
        let restored = |parts: &[&[u8]]| {
            let (mut all, mut at) = (Vec::new(), 0u64);
            for part in parts {
                let (mut d, mut shift) = (Evt21Decoder::new().with_time_base(TimeBase::Absolute), 0i64);
                if let Some(o) = origins.iter().find(|o| o.offset == at) {
                    let word = u64::from_le_bytes(part.get(..8).and_then(|w| w.try_into().ok()).unwrap_or_default());
                    shift = o.tick.wrapping_sub((o.tick >> 34 << 34) | ((word >> 32) & 0x0FFF_FFFF) << 6) as i64;
                    d = d.with_origin(o.tick);
                }
                let mut got = Events::default();
                d.decode(part, &mut got);
                all.extend(got.0.into_iter().map(|(x, y, p, t)| (x, y, p, t.wrapping_add(shift))));
                at += part.len() as u64;
            }
            all
        };
        let mut cuts: Vec<Vec<usize>> = origins.iter().map(|o| vec![o.offset as usize, payload.len()]).collect();
        cuts.push(origins.iter().map(|o| o.offset as usize).chain([payload.len()]).collect());
        assert!(chunk_invariant(&payload, &cuts, restored), "decoding from a declared origin differs from the run");

        for o in &origins {
            let from = open().map(|mut r| (r.resume(o), drain(&mut r)));
            let at = run.iter().position(|(seq, ..)| *seq == o.seq).unwrap_or(run.len());
            assert_eq!(from, Some((Ok(()), run[at..].to_vec())), "replay from origin {o:?}");
        }
    }
}

// ---- filter-k: logical windows across transport chunks, and the declared state contracts ----
//
// The adaptive background window of `unievent-filter-k` is `chunk_invariant` with records (gap, reset, configuration)
// between the events. Each part of its state declares what a record does to it (`STATE_CONTRACT`); `honours` states
// what a declaration promises about the output.

use unievent_conformance::filt;
use unievent_filter_k as fk;

/// The model, a declared state contract: across a record, a stage's observable output equals the reference its
/// declaration names: `kept`, the run whose state crossed the record unchanged, for `Keep`; `dropped`, the run
/// without the state the record clears or discards, for `Clear` and `Discard`.
fn honours<O: PartialEq>(declared: fk::OnRecord, observed: &O, kept: &O, dropped: &O) -> bool {
    match declared {
        fk::OnRecord::Keep => observed == kept,
        fk::OnRecord::Clear | fk::OnRecord::Discard => observed == dropped,
    }
}

#[test]
fn plant_i7_contract_clear_kept() {
    // A stage that declares Clear but carries its state over the record.
    let (kept, dropped) = (vec![1, 2], vec![0, 2]);
    assert!(!honours(fk::OnRecord::Clear, &kept, &kept, &dropped));
    assert!(honours(fk::OnRecord::Clear, &dropped, &kept, &dropped));
}

#[test]
fn plant_i7_contract_keep_cleared() {
    // A stage that declares Keep but drops its state at the record.
    let (kept, dropped) = (vec![1, 2], vec![0, 2]);
    assert!(!honours(fk::OnRecord::Keep, &dropped, &kept, &dropped));
    assert!(honours(fk::OnRecord::Keep, &kept, &kept, &dropped));
}

const FROI: fk::Roi = fk::Roi { x: 0, y: 0, width: 48, height: 48 };
/// GenX View's adaptive window (`server.py` DT_MIN, DT_MAX, DT_K, ten 1 s windows).
const VIEWER_WINDOW: fk::Window = fk::Window::Adaptive(fk::Adaptive { period: 1_000_000, history: 10, k: 50_000, dt_min: 5_000, dt_max: 50_000 });

fn fcfg(mask: Option<&[u32]>, min_support: u8, window: fk::Window) -> fk::Config<'_> {
    fk::Config { roi: FROI, mask, baf: Some(fk::Baf { neighbourhood: fk::Neighbourhood::Block, min_support, window }) }
}

/// Every eleventh ROI pixel masked.
fn fmask() -> Vec<u32> {
    let n = FROI.width as usize * FROI.height as usize;
    (0..fk::Filter::<u32>::mask_len(FROI)).map(|w| (0..32).filter(|b| (w * 32 + b) % 11 == 0 && w * 32 + b < n).fold(0, |m, b| m | 1 << b)).collect()
}

#[test]
fn today_i7_filter_windows_chunk_invariant() {
    // Eight seconds of a falling noise floor through the adaptive window, with a gap, a reset and a mask switched on
    // between events: any cut of the events into calls gives the same keep flags, counts, windows and dt.
    let mut r = Rng(7_200_000);
    let ev = filt::events(&mut r, 48, 48, 3_400_000, &[15000, 12000, 9000, 16000, 7000, 6000, 5000, 4000]);
    let mask = fmask();
    let cfgs = [fcfg(None, 1, VIEWER_WINDOW), fcfg(Some(&mask), 2, VIEWER_WINDOW)];
    let mut items: Vec<filt::Item> = ev.iter().map(|e| filt::Item::Ev(*e)).collect();
    let n = items.len();
    items.insert(n * 7 / 8, filt::Item::Config(1));
    items.insert(n * 5 / 8, filt::Item::Reset);
    items.insert(n * 3 / 8, filt::Item::Gap);
    let input = filt::encode(&items);
    let cuts: Vec<Vec<usize>> = (0..12).map(|_| splits(&mut r, items.len()).into_iter().map(|i| i * 16).collect()).collect();
    let len = fk::Filter::<u32>::state_len(FROI).unwrap();
    let run = |parts: &[&[u8]]| filt::run::<u32>(parts, &cfgs, len);
    let whole = run(&[&input]);
    let dts: std::collections::BTreeSet<u32> = (1..=8).map(|k| filt::run::<u32>(&[&input[..items.len() * k / 8 * 16]], &cfgs, len).dt).collect();
    assert!(whole.history.len() >= 4 && dts.len() >= 3 && whole.counts.unsupported_uncertain > 0, "not exercised: {:?}, windows {:?}, dt {dts:?}", whole.counts, whole.history);
    assert!(chunk_invariant(&input, &cuts, run), "the adaptive filter's output depends on the cut");
}

#[test]
fn today_i7_filter_state_contracts() {
    // Each part of the filter's state, across each record placed mid-window: the output matches the reference its
    // declared contract names (the BAF's keep flags after the record; the adaptive estimator's kept windows).
    let mut r = Rng(7_300_000);
    let ev = filt::events(&mut r, 48, 48, 0, &[6000; 6]);
    let k = ev.iter().position(|e| e.t >= 2_500_000).unwrap();
    let mask = fmask();
    let fixed = fk::Window::Fixed { dt: 20_000 };
    let len = fk::Filter::<u32>::state_len(FROI).unwrap();
    let items = |e: &[unievent_core::EventCD]| e.iter().map(|e| filt::Item::Ev(*e)).collect::<Vec<_>>();
    let (pre, post) = (items(&ev[..k]), items(&ev[k..]));
    let go = |cfgs: &[fk::Config], parts: &[&[filt::Item]]| filt::run::<u32>(&[&filt::encode(&parts.concat())], cfgs, len);
    let flat = |h: &[fk::Closed]| h.iter().flat_map(|c| [c.index as u64, c.events, c.active]).collect::<Vec<u64>>();
    let carried = |a: Vec<fk::Closed>, b: Vec<fk::Closed>| {
        let v = [a, b].concat();
        flat(&v[v.len().saturating_sub(10)..])
    };
    let bits = |b: &[bool]| b.iter().map(|&b| b as u64).collect::<Vec<u64>>();
    for c in fk::STATE_CONTRACT {
        for (rec, declared) in [(filt::Item::Gap, c.on_gap), (filt::Item::Reset, c.on_reset), (filt::Item::Config(1), c.on_config)] {
            // a configuration record changes the BAF's support, or masks pixels under the adaptive window
            let cfgs = match (c.state, rec) {
                ("baf.last_tick", filt::Item::Config(_)) => [fcfg(None, 1, fixed), fcfg(None, 2, fixed)],
                ("baf.last_tick", _) => [fcfg(None, 1, fixed); 2],
                (_, filt::Item::Config(_)) => [fcfg(None, 1, VIEWER_WINDOW), fcfg(Some(&mask), 1, VIEWER_WINDOW)],
                _ => [fcfg(None, 1, VIEWER_WINDOW); 2],
            };
            let after = &cfgs[1..];
            let observed = go(&cfgs, &[&pre, &[rec], &post]);
            let (observed, kept, dropped) = match c.state {
                "baf.last_tick" => (bits(&observed.keep[k..]), bits(&go(after, &[&pre, &post]).keep[k..]), bits(&go(after, &[&post]).keep)),
                "adaptive.history" => (flat(&observed.history), carried(go(&cfgs, &[&pre]).history, go(after, &[&post]).history), flat(&go(after, &[&post]).history)),
                _ => (flat(&observed.history), flat(&go(after, &[&pre, &post]).history), carried(go(&cfgs, &[&pre]).history, go(after, &[&post]).history)),
            };
            assert_ne!(kept, dropped, "{} on {rec:?}: the references agree, so the check proves nothing", c.state);
            assert!(honours(declared, &observed, &kept, &dropped), "{} on {rec:?}: declared {declared:?}", c.state);
        }
    }
}

#[test]
fn today_i7_startup_guarantee_follows_cursor() {
    // Regression: the startup guarantee is the source's at the frame the capture starts from. Frame 0 is consumed
    // before the capture (or the fault is set after the capture is made); frame 1 sets the time base at TIME_HIGH 0;
    // frame 2, holding TIME_HIGH 64, is lost silently; the survivor opens with a CD word of unit 64 before TIME_HIGH 64.
    let unit = |t: u64| vec![th(t), cd(0, 1, 1, t + 1, 1), cd(32, 2, 0, t + 2, 1), cd(64, 3, 1, t + 3, 1)];
    let words = [unit(0), unit(0), unit(64), vec![cd(96, 9, 1, 80, 1), th(64), cd(128, 9, 0, 96, 1), cd(160, 9, 1, 97, 1)], unit(128)].concat();
    let truth: Vec<Ev> = [(96, 9, 1, 80), (128, 9, 0, 96), (160, 9, 1, 97), (0, 1, 1, 129), (32, 2, 0, 130), (64, 3, 1, 131)].to_vec();
    let payload = le(&words);
    for late in [false, true] {
        let mut src = ReplaySource::new(&payload, 7, 4);
        src.min_words = 4;
        src.next_frame().unwrap();
        if !late {
            src.faults.lose_silent = Some(2);
        }
        let mut cap = Capture::with_decoder(src, Evt21Decoder::new().with_geometry(320, 320).with_time_base(TimeBase::Absolute));
        cap.source.faults.lose_silent = Some(2);
        let mut got = Events::default();
        while cap.step(&mut got, &mut |_: &[u8]| {}).unwrap().is_some() {}
        let after = got.0.get(3..).unwrap_or_default();
        let decode: Vec<Count> = cap.ledger().0.records().iter().filter(|r| r.stage == Stage::Decode).map(|r| r.events).collect();
        let lo = decode.iter().map(|c| c.lo()).sum();
        let counted = match decode.iter().all(|c| c.certainty() == Certainty::Exact) {
            true => Count::exact(Unit::Events, lo),
            false => Count::at_least(Unit::Events, lo),
        };
        assert!(resumes(&truth, after, counted), "late fault {late}: events after the startup gap {after:?}, truth {truth:?}, decode stage counted {counted:?}");
    }
}

#[test]
fn today_i7_fault_after_first_frame_keeps_guarantee() {
    // Regression: the source vouches for the boundary after frame 0 (TIME_HIGH 0) when the capture takes it; then
    // frame 1, holding TIME_HIGH 64, is set to be lost silently. The survivor opens with a CD word of unit 64 before
    // the sensor repeats TIME_HIGH 64: no event is ever placed at stale time.
    let unit = |t: u64| vec![th(t), cd(0, 1, 1, t + 1, 1), cd(32, 2, 0, t + 2, 1), cd(64, 3, 1, t + 3, 1)];
    let words = [unit(0), unit(64), vec![cd(96, 9, 1, 80, 1), th(64), cd(128, 9, 0, 96, 1), cd(160, 9, 1, 97, 1)], unit(128)].concat();
    let truth: Vec<Ev> = [(0, 1, 1, 65), (32, 2, 0, 66), (64, 3, 1, 67), (96, 9, 1, 80), (128, 9, 0, 96), (160, 9, 1, 97), (0, 1, 1, 129), (32, 2, 0, 130), (64, 3, 1, 131)].to_vec();
    let payload = le(&words);
    let mut src = ReplaySource::new(&payload, 7, 4);
    src.min_words = 4;
    let mut cap = Capture::with_decoder(src, Evt21Decoder::new().with_geometry(320, 320).with_time_base(TimeBase::Absolute));
    let mut got = Events::default();
    cap.step(&mut got, &mut |_: &[u8]| {}).unwrap();
    cap.source.faults.lose_silent = Some(1);
    while cap.step(&mut got, &mut |_: &[u8]| {}).unwrap().is_some() {}
    let after = got.0.get(3..).unwrap_or_default();
    assert_eq!(after, truth.as_slice(), "fault set after the first frame: events after it {after:?}, truth {truth:?}");
}

#[test]
fn today_i7_restart_across_wrap_keeps_cut_window() {
    // Regression: a capture cut at a false marker in TIME_HIGH 2^34 - 64, then restarted (its decoder
    // replaced) at the origin TIME_HIGH 2^34 + 64, past the wrap. The restored decoder knows the origin's tick, wraps
    // counted: its events keep their true times and the open cut closes in sensor time, at 2^34 + 128.
    let w = 1u64 << 34;
    let m = 0xE000_0019_0000_0000;
    let unit = |t: u64| vec![th(t), cd(0, 1, 1, t + 1, 1), cd(32, 2, 0, t + 2, 1), cd(64, 3, 1, t + 3, 1)];
    let words = [unit(w - 128), vec![th(w - 64), cd(0, 1, 1, w - 63, 1), m, cd(32, 2, 1, w - 62, 1)], unit(w + 64), unit(w + 128)].concat();
    let truth: Vec<Ev> = [w + 64, w + 128].iter().flat_map(|&t| [(0, 1, 1, (t + 1) as i64), (32, 2, 0, (t + 2) as i64), (64, 3, 1, (t + 3) as i64)]).collect();
    let payload = le(&words);
    let mut src = ReplaySource::new(&payload, 7, 4);
    src.min_words = 4;
    let mut cap = Capture::with_decoder(src, Evt21Decoder::new().with_geometry(320, 320).with_time_base(TimeBase::Absolute));
    let mut got = Events::default();
    for _ in 0..2 {
        cap.step(&mut got, &mut |_: &[u8]| {}).unwrap();
    }
    let n = got.0.len();
    cap.replace_decoder(Evt21Decoder::new().with_geometry(320, 320).with_time_base(TimeBase::Absolute).with_origin(w + 64));
    while cap.step(&mut got, &mut |_: &[u8]| {}).unwrap().is_some() {}
    let l = cap.ledger().0;
    let cut = l.incidents().iter().flat_map(|i| &i.witnesses).find(|x| x.record.cause == unievent_evidence::Cause::MarkerUnresolved).and_then(|x| x.spans.ticks).map(|s| (s.start, s.end));
    assert_eq!((&got.0[n..], cut), (&truth[..], Some((w - 64, w + 128))), "restarted past the wrap: ledger {}", l.to_json());
}

#[test]
fn today_i7_requery_keeps_guarantee() {
    // Regression: as `today_i7_fault_after_first_frame_keeps_guarantee`, with the source's guarantees read again
    // after the fault is set. The boundary vouched for is still pending, so the new reading keeps it: frame 1 is
    // delivered, and no event is ever placed at stale time.
    let unit = |t: u64| vec![th(t), cd(0, 1, 1, t + 1, 1), cd(32, 2, 0, t + 2, 1), cd(64, 3, 1, t + 3, 1)];
    let words = [unit(0), unit(64), vec![cd(96, 9, 1, 80, 1), th(64), cd(128, 9, 0, 96, 1), cd(160, 9, 1, 97, 1)], unit(128)].concat();
    let truth: Vec<Ev> = [(0, 1, 1, 65), (32, 2, 0, 66), (64, 3, 1, 67), (96, 9, 1, 80), (128, 9, 0, 96), (160, 9, 1, 97), (0, 1, 1, 129), (32, 2, 0, 130), (64, 3, 1, 131)].to_vec();
    let payload = le(&words);
    let mut src = ReplaySource::new(&payload, 7, 4);
    src.min_words = 4;
    let mut cap = Capture::with_decoder(src, Evt21Decoder::new().with_geometry(320, 320).with_time_base(TimeBase::Absolute));
    let mut got = Events::default();
    cap.step(&mut got, &mut |_: &[u8]| {}).unwrap();
    cap.source.faults.lose_silent = Some(1);
    FrameSource::guarantees(&cap.source);
    while cap.step(&mut got, &mut |_: &[u8]| {}).unwrap().is_some() {}
    let after = got.0.get(3..).unwrap_or_default();
    assert_eq!(after, truth.as_slice(), "guarantees read again after the fault: events after it {after:?}, truth {truth:?}");
}

// ---- the decoder and the capture (B5): declared state contracts for gap, reset and configuration change ----
//
// `unievent_capture::STATE_CONTRACT` declares what each record does to the decoder's time base and the capture's frame
// period. genx320 is the stage that meets the records: a lost frame (gap), a restart (reset), a sensor transaction
// (configuration change). Its accounting after each is compared with the two references the declaration chooses
// between, each computed by a capture run directly over the frames.

use unievent_backend::{Backend, Poll};
use unievent_backend_genx320::fake::{cut, FakeDevice, FakeFaults, Recorded};
use unievent_backend_genx320::{tx, Genx320, Options as GenxOptions};
use unievent_capture::{OnRecord, STATE_CONTRACT};

/// The model, a declared capture contract: across a record, the state's observable equals `kept`, the run whose state
/// crossed the record unchanged, for `Keep`, and `dropped`, the run that starts over after it, for `Clear`.
fn holds<O: PartialEq>(declared: OnRecord, observed: &O, kept: &O, dropped: &O) -> bool {
    match declared {
        OnRecord::Keep => observed == kept,
        OnRecord::Clear => observed == dropped,
    }
}

#[test]
fn plant_i7_capture_contract_clear_kept() {
    // A capture that declares Clear but carries its state over the record.
    assert!(!holds(OnRecord::Clear, &4000, &4000, &2000));
    assert!(holds(OnRecord::Clear, &2000, &4000, &2000));
}

#[test]
fn plant_i7_capture_contract_keep_cleared() {
    // A capture that declares Keep but starts over at the record.
    assert!(!holds(OnRecord::Keep, &2000, &4000, &2000));
    assert!(holds(OnRecord::Keep, &4000, &4000, &2000));
}

/// The same observables of genx320's accounting at its last End, `act` run between its first `k` frames and the rest.
fn through_genx(frames: &[Recorded], faults: FakeFaults, k: usize, act: &str) -> (u64, Option<i64>) {
    let dev = FakeDevice::new(frames.to_vec().into(), faults).restart_from(k);
    let mut b = Genx320::new(dev, GenxOptions::default()).expect("options");
    let accounts = b.accounts();
    let (control, mut raw) = (b.control(), 0);
    for boot in 0..1 + (act == "reset") as usize {
        if boot > 0 {
            b.restart().expect("restart");
        }
        while let Ok(Poll::Packet(p)) = b.poll(std::time::Instant::now() + std::time::Duration::from_secs(1)) {
            raw += matches!(p.record, unievent_contract::Record::RawPacket(_)) as usize;
            if act == "config" && raw == k {
                control.configure(tx::STC, b"stc_cut_trail").expect("accepted");
            }
        }
    }
    let a = accounts.lock().unwrap().clone().expect("an End was published");
    let (_, timing) = unievent_capture::build_ledger(&a.decoder, &a.acct);
    (unievent_evt::Decoder::counters(&a.decoder).words_before_base, timing.period_us)
}

#[test]
fn today_i7_capture_state_contracts() {
    // Real GenX320 frames, 4 ms apart for 1500 frames, then 2 ms apart; each record lands on a frame that starts
    // before its first TIME_HIGH, after the period is learned.
    let slice = include_bytes!("../../unievent-backend-genx320/fixtures/hand_wave2_slice.raw");
    let frames = cut(unievent_backend_replay::raw_payload(slice).expect("an EVT 2.1 RAW file"), 9, 8, |i| if i < 1500 { 4000 } else { 2000 });
    let k = (1500..frames.len()).find(|&i| frames[i].0.len() >= 16 && frames[i].0[7] >> 4 != 0x8 && frames[i + 1].0[7] >> 4 != 0x8).expect("a frame that starts before its TIME_HIGH");
    // The fixture has five initial CD words before TIME_HIGH; a gap adds three, reset
    // starts with two, and configuration leaves the time base untouched. The first
    // 1500 host steps are 4000 us; the restarted suffix steps are 2000 us.
    assert_eq!(k, 1500, "state-contract fixture boundary");
    let records = [
        ("gap", through_genx(&frames, FakeFaults { lose: Some(k), ..FakeFaults::default() }, k, "gap"), (5, Some(4000)), (8, Some(2000))),
        ("reset", through_genx(&frames, FakeFaults { vanish_after: Some(k), ..FakeFaults::default() }, k, "reset"), (0, Some(4000)), (2, Some(2000))),
        ("config", through_genx(&frames, FakeFaults::default(), k, "config"), (5, Some(4000)), (7, Some(2000))),
    ];
    for c in STATE_CONTRACT {
        let expected = match c.state {
            "decoder.time_base" => [OnRecord::Clear, OnRecord::Clear, OnRecord::Keep],
            "capture.period" => [OnRecord::Keep, OnRecord::Clear, OnRecord::Keep],
            other => panic!("undeclared capture state {other}"),
        };
        assert_eq!([c.on_gap, c.on_reset, c.on_config], expected, "literal state contract for {}", c.state);
        for (rec, observed, kept, dropped) in &records {
            let declared = match *rec {
                "gap" => c.on_gap,
                "reset" => c.on_reset,
                _ => c.on_config,
            };
            let pick = |o: &(u64, Option<i64>)| if c.state == "decoder.time_base" { (o.0, None) } else { (0, o.1) };
            let (observed, kept, dropped) = (pick(observed), pick(kept), pick(dropped));
            assert_ne!(kept, dropped, "{} on {rec}: the references agree, so the check proves nothing", c.state);
            assert!(holds(declared, &observed, &kept, &dropped), "{} on {rec}: declared {declared:?}, observed {observed:?}, kept {kept:?}, dropped {dropped:?}", c.state);
        }
    }
}

// A generic consumer decodes the GenX320's raw packets as the capture
// decoded them, by the contract's discontinuity causes alone.

const GENX_SLICE: &[u8] = include_bytes!("../../unievent-backend-genx320/fixtures/hand_wave2_slice.raw");

/// The recorded slice cut into frames, with a step of three periods into frame 40 (a doubted boundary) and a
/// marker-like word inside frame 55, then its words (an undecided or cut frame).
fn session_frames() -> Vec<unievent_backend_genx320::fake::Recorded> {
    use unievent_backend_genx320::fake::cut;
    use unievent_conformance::words::MARKER_LIKE;
    let payload = unievent_backend_replay::raw_payload(GENX_SLICE).expect("the fixture is an EVT 2.1 RAW file");
    let mut f = cut(payload, 5, 128, |i| if i == 40 { 12_000 } else { 4000 });
    let (data, meta) = &mut f[55];
    let half = (data.len() - 8) / 16 * 8;
    let mut d = data[..half].to_vec();
    d.extend_from_slice(&MARKER_LIKE.to_le_bytes());
    d.extend_from_slice(&data[half..]);
    meta.bytesused = d.len() as u32;
    *data = d;
    f
}

/// Frames handed across one by one, as the fake device hands them (one lost frame skipped).
struct SessionFrames(Vec<unievent_backend_genx320::fake::Recorded>, usize);

impl FrameSource for SessionFrames {
    fn next_frame(&mut self) -> io::Result<Option<Frame<'_>>> {
        self.1 += 1;
        Ok(self.0.get(self.1 - 1).map(|(data, meta)| Frame { data, meta: *meta }))
    }
}

fn session_columns(b: &unievent_stream::EventBatch) -> Vec<(u16, u16, u8, i64)> {
    (0..b.len()).map(|i| (b.x()[i], b.y()[i], b.p()[i], b.t()[i])).collect()
}

#[test]
fn today_i7_generic_consumer_decodes_genx320() {
    use std::sync::Arc;
    use std::time::Duration;
    use unievent_backend_genx320::fake::{FakeDevice, FakeFaults};
    use unievent_backend_genx320::{Genx320, Options as GenxOptions};
    use unievent_capture::Injection;
    use unievent_session::{Batched, Batcher, Builder, Config, Item, Lane, Limits, Policy};
    use unievent_stream::{EventBatch, SoaSink};
    // Frame 10 lost by the receiver, frame 25 dropped on the host, frame 40 after a long step, frame 55 holding
    // a marker-like word. The capture clears its time base at some of these boundaries and doubts it at others;
    // a session's Batcher decoding the published packets must find exactly the events the capture decoded.
    let frames = session_frames();
    let inject = Injection { drop_frame: Some(24), ..Injection::default() };
    let kept: Vec<unievent_backend_genx320::fake::Recorded> = frames.iter().enumerate().filter(|(i, _)| *i != 10).map(|(_, f)| f.clone()).collect();
    let mut oracle = Capture::with_decoder(
        SessionFrames(kept, 0),
        Evt21Decoder::new().with_geometry(320, 320).with_time_base(TimeBase::Absolute).with_tolerant_wrap(true),
    );
    oracle.inject = inject;
    let mut want = EventBatch::new(Geometry::new(320, 320));
    while oracle.step(&mut SoaSink::new(&mut want), &mut |_: &[u8]| {}).unwrap().is_some() {}
    let c = oracle.decoder().counters();
    let (cleared, doubted) = (oracle.acct.sequence_gap_frames + oracle.acct.injected_frames + c.marker_mid_frame, c.marker_unresolved);

    let device = FakeDevice::new(Arc::from(frames), FakeFaults { lose: Some(10), ..FakeFaults::default() });
    let backend = Genx320::new(device, GenxOptions { inject, ..GenxOptions::default() }).unwrap();
    let mut b = Builder::new(Config::default()).unwrap();
    let now = std::time::Instant::now(); b.clock(std::sync::Arc::new(move || now));
    let sub = b.subscribe("generic", Lane { credits: 600, control: 64, policy: Policy::Required { fail: false } }).unwrap();
    let s = b.start(backend);
    let mut batcher = Batcher::new(sub, Geometry::new(320, 320), Limits::default(), s.copies()).decoding_raw();
    let mut got = Vec::new();
    let mut raw_items = 0;
    while let Ok(x) = batcher.next(Duration::from_secs(10)) {
        match x {
            Batched::Events(b) => got.extend(session_columns(&b.events)),
            Batched::Item(Item::Ended(_)) => break,
            Batched::Item(Item::Packet(d)) => raw_items += matches!(d.packet().record, unievent_contract::Record::RawPacket(_)) as usize,
            Batched::Item(_) => {}
        }
    }
    let _ = s.finish(Duration::from_secs(10));
    let want = session_columns(&want);
    let first = got.iter().zip(&want).position(|(a, b)| a != b);
    assert!(
        cleared > 0 && doubted + oracle.acct.coverage_gaps > 0 && raw_items == 0 && got == want,
        "the capture decoded {} events ({cleared} cleared, {doubted} undecided, {} doubted boundaries); a generic Batcher {} ({raw_items} raw packets left undecoded), first difference at {first:?}",
        want.len(),
        oracle.acct.coverage_gaps,
        got.len()
    );
}

/// A source that omits its `drop`th RawPacket: renumbering the packets after it (`renumber`), so that only the source
/// extents show the bytes missing, or not, so that a seq gap shows them too.
struct Omits<B> {
    inner: B,
    drop: u64,
    renumber: bool,
    raw: u64,
    shift: u64,
}

impl<B: unievent_backend::Backend<'static>> unievent_backend::Backend<'static> for Omits<B> {
    fn contract(&self) -> unievent_contract::BackendContract<'static> {
        self.inner.contract()
    }
    fn poll(&mut self, deadline: std::time::Instant) -> io::Result<unievent_backend::Poll<'_>> {
        let (drop, renumber) = (self.drop, self.renumber);
        let (raw, shift) = (&mut self.raw, &mut self.shift);
        match self.inner.poll(deadline)? {
            unievent_backend::Poll::Packet(p) => {
                let omit = matches!(p.record, unievent_contract::Record::RawPacket(_)) && {
                    *raw += 1;
                    *raw == drop
                };
                if omit {
                    // not published: the next poll goes on, renumbered or one seq on
                    *shift += u64::from(renumber);
                    return Ok(unievent_backend::Poll::Pending);
                }
                let record = match p.record {
                    unievent_contract::Record::End { last_committed_seq, tail } => unievent_contract::Record::End { last_committed_seq: last_committed_seq - *shift, tail },
                    r => r,
                };
                Ok(unievent_backend::Poll::Packet(unievent_contract::Packet { seq: p.seq - *shift, record, ..p }))
            }
            other => Ok(other),
        }
    }
    fn control(&self) -> std::sync::Arc<dyn unievent_backend::Control> {
        self.inner.control()
    }
    fn stop(&mut self) {
        self.inner.stop()
    }
    fn restart(&mut self) -> io::Result<()> {
        self.inner.restart()
    }
}

#[test]
fn today_i7_byte_gap_clears_the_decoder() {
    // Regression: admission's byte witness reached health only, never the lane, so a consumer decoding the raw bytes
    // carried its time base across the missing bytes: here the omitted packet holds frame 2's TIME_HIGH (12800 us),
    // and frame 3's word before its own TIME_HIGH was placed at frame 1's (6464 us). The witness now rides with the
    // delivery after the missing bytes, and the Batcher clears its decoder before it: that word is set aside. With a
    // seq gap as well, the delivery carries both witnesses.
    use std::time::Duration;
    use unievent_backend_genx320::fake::{FakeDevice, FakeFaults};
    use unievent_backend_genx320::{Genx320, Options as GenxOptions};
    use unievent_contract::ByteWitness;
    use unievent_session::{Batched, Batcher, Builder, Config, Item, Lane, Limits, Policy};
    let frames = super_frames();
    let run = |renumber: bool| {
        let backend = Genx320::new(FakeDevice::new(frames.clone(), FakeFaults::default()), GenxOptions::default()).unwrap();
        let mut b = Builder::new(Config::default()).unwrap();
        let now = std::time::Instant::now(); b.clock(std::sync::Arc::new(move || now));
        let sub = b.subscribe("generic", Lane { credits: 600, control: 64, policy: Policy::Required { fail: false } }).unwrap();
        let s = b.start(Omits { inner: backend, drop: 3, renumber, raw: 0, shift: 0 });
        (sub, s)
    };
    let (sub, s) = run(true);
    let mut batcher = Batcher::new(sub, Geometry::new(320, 320), Limits::default(), s.copies()).decoding_raw();
    let mut got: Vec<(u16, i64)> = Vec::new();
    while let Ok(x) = batcher.next(Duration::from_secs(10)) {
        match x {
            Batched::Events(b) => got.extend(b.events.y().iter().copied().zip(b.events.t().iter().copied())),
            Batched::Item(Item::Ended(_)) => break,
            Batched::Item(_) => {}
        }
    }
    let h = s.finish(Duration::from_secs(10)).unwrap_or_else(|e| e.0);
    let at = |y: u16| got.iter().filter(|e| e.0 == y).map(|e| e.1).collect::<Vec<_>>();
    // and with a seq gap beside the missing bytes: the delivery after them carries both
    let (sub, s) = run(false);
    let mut both = None;
    while let Ok(it) = sub.recv(Duration::from_secs(10)) {
        match it {
            Item::Packet(d) if d.bytes_witness().is_some() || d.lost_before().is_some() => both = Some((d.bytes_witness(), d.lost_before())),
            Item::Ended(_) => break,
            _ => {}
        }
    }
    let _ = s.finish(Duration::from_secs(10));
    assert!(
        h.source_lost == 0 && h.bytes_missing > 0 && at(3).is_empty() && at(4) == [19201] && matches!(both, Some((Some(ByteWitness::Missing { .. }), Some(_)))),
        "{} source seqs lost, {} bytes missing; the word before frame 3's TIME_HIGH placed at {:?}, the one after at {:?}; with a seq gap too, the delivery after it carries (bytes, seqs) {both:?}",
        h.source_lost,
        h.bytes_missing,
        at(3),
        at(4)
    );
}

/// Frames 0 to 3 of [`today_i7_byte_gap_clears_the_decoder`], one host period apart (the capture doubts only the step
/// into frame 1, which the subscriber is told of): frame 2 holds a TIME_HIGH, and frame 3 a word before its own (y 3)
/// and one after (y 4).
fn super_frames() -> std::sync::Arc<[unievent_backend_genx320::fake::Recorded]> {
    let marker = unievent_conformance::words::MARKER;
    [
        vec![th(6400), cd(0, 1, 1, 6401, 1), marker],
        vec![th(6464), cd(0, 1, 1, 6465, 1), marker],
        vec![th(12800), cd(0, 2, 1, 12801, 1), marker],
        vec![cd(0, 3, 1, 12805, 1), th(19200), cd(0, 4, 1, 19201, 1), marker],
    ]
        .iter()
        .enumerate()
        .map(|(i, w)| {
            let data = le(w);
            (data.clone(), FrameMeta { sequence: i as u32, timestamp_us: 1_000_000 + 4000 * i as i64, error: false, bytesused: data.len() as u32 })
        })
        .collect()
}

#[test]
#[allow(deprecated)]
fn today_i7_column_constructors_share_order() {
    use unievent_core::Geometry;
    use unievent_stream::{BatchError, EventBatch};
    let g = Geometry::new(32, 32);
    let narrow = EventBatch::from_columns(vec![2, 4], vec![3, 5], vec![19, 20], vec![1, 0], g).unwrap();
    let wide = EventBatch::try_from_wide_columns(&[2, 4], &[3, 5], &[19, 20], &[1, 0], g, true).unwrap();
    assert_eq!(narrow, wide, "preferred constructors use x, y, t, p");
    let old = EventBatch::try_from_wide(&[19, 20], &[2, 4], &[3, 5], &[1, 0], g, true).unwrap();
    assert_eq!(old, wide, "deprecated constructor preserves historical order");
    assert_eq!(EventBatch::try_from_wide_columns(&[65_536], &[0], &[0], &[1], g, true), Err(BatchError::XOutOfRange { index: 0, value: 65_536 }));
}
