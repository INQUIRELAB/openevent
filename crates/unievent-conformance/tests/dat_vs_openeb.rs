//! Prophesee legacy .dat: the event-vision-sdk reader must reproduce OpenEB's `DATEventFileReader` record for record.
//! References are produced by `<data-root>/build/dat_harness` (OpenEB's reader, unmodified source) on
//! (a) Prophesee's published spinner.dat and (b) `_cd.dat` / `_trigger.dat` files written by OpenEB's own
//! `StreamLoggerAlgorithm` from the 6 official RAW samples (`dat_write_harness`). The tests skip, with a message,
//! when those files are not on this machine. Self-contained tests below cover layout, errors and chunking.
//! Falsifies: "unievent-raw dat output is byte-identical to OpenEB's".

use std::io::{BufReader, Cursor, Read};
use std::path::PathBuf;
use unievent_core::{Geometry, Sink};
use unievent_stream::EventBatch;
use unievent_raw::dat::{write_dat, DatKind, DatReader};

/// A whole .dat file's ledger when nothing in it was lost: only its end, an `Io / Unknown` loss of unknown events (a
/// cut on a record boundary leaves no trace), and no anomaly.
fn only_its_end(l: &unievent_evidence::LossLedger) -> bool {
    use unievent_core::count::{Count, Unit};
    use unievent_evidence::{Cause, Stage};
    let r = l.records();
    let end = |r: &unievent_evidence::LossRecord| {
        (r.stage, r.cause, r.frames, r.packets, r.words, r.bytes) == (Stage::Io, Cause::Unknown, 0, 0, 0, 0) && r.events == Count::at_least(Unit::Events, 0)
    };
    l.anomalies().is_empty() && l.overlaps().is_empty() && r.len() == 1 && end(&r[0]) && r[0].first_offset.is_some() && l.state() == unievent_evidence::LedgerState::Unproven
}

fn refdir() -> PathBuf {
    PathBuf::from(std::env::var("EVENT_VISION_SDK_OPENEB_REF").unwrap_or_default())
}

/// Compares the reader's CD events with an OpenEB .evcd file (16-byte records), streaming. Returns the event count.
fn compare_cd(dat: &PathBuf, evcd: &PathBuf, chunk: usize) -> u64 {
    let mut exp = BufReader::with_capacity(1 << 20, std::fs::File::open(evcd).unwrap());
    let mut rd = DatReader::open(dat).unwrap().with_chunk_size(chunk);
    let mut n = 0u64;
    let mut bad: Option<String> = None;
    rd.decode_all(&mut unievent_core::Each(|x: u16, y: u16, p: u8, t: i64| {
        let mut b = [0u8; 16];
        if bad.is_none() {
            let got = unievent_core::EventCD { x, y, p: p as i16, t }.to_le_bytes();
            if exp.read_exact(&mut b).is_err() || b != got {
                bad = Some(format!("event {n}: got {got:?} expected {b:?}"));
            }
        }
        n += 1;
    }))
    .unwrap();
    assert!(bad.is_none(), "{}: {}", dat.display(), bad.unwrap());
    let mut rest = Vec::new();
    exp.read_to_end(&mut rest).unwrap();
    assert!(rest.is_empty(), "{}: reference has {} extra bytes", dat.display(), rest.len());
    assert!(only_its_end(&rd.ledger()), "{}", rd.ledger().to_json());
    n
}

#[test]
fn official_spinner_dat_matches_openeb() {
    let d = refdir();
    let (dat, evcd) = (d.join("data_extra/spinner.dat"), d.join("out_extra/spinner.evcd"));
    if !dat.exists() || !evcd.exists() {
        eprintln!("SKIP: {} not present", dat.display());
        return;
    }
    assert_eq!(compare_cd(&dat, &evcd, 1 << 20), 54_165_303);
}

#[test]
fn openeb_written_dat_from_six_samples_matches_openeb() {
    let d = refdir();
    let mut ran = 0;
    for b in ["200_jets_at_200hz", "80_balls", "hand_spinner", "laser", "pedestrians", "sparklers"] {
        let (dat, evcd) = (d.join(format!("out_extra/dat/{b}_cd.dat")), d.join(format!("out/{b}.evcd")));
        if !dat.exists() || !evcd.exists() {
            eprintln!("SKIP: {} not present", dat.display());
            continue;
        }
        // An awkward chunk size also exercises chunk independence on real data.
        let chunk = if b == "sparklers" { 8 * 1000 + 3 } else { 1 << 20 };
        let n = compare_cd(&dat, &evcd, chunk);
        eprintln!("{b}: {n} events identical");
        ran += 1;
    }
    eprintln!("compared {ran}/6 samples");
}

#[test]
fn openeb_written_trigger_dat_matches_openeb() {
    #[derive(Default)]
    struct T(Vec<[u8; 16]>);
    impl Sink for T {
        fn cd_vector(&mut self, _: u16, _: u16, _: u8, _: i64, _: u32) {
            panic!("CD event in a trigger file");
        }
        fn trigger(&mut self, t: i64, id: u8, value: bool) {
            let mut b = [0u8; 16];
            b[0..2].copy_from_slice(&(value as i16).to_le_bytes());
            b[2..4].copy_from_slice(&(id as i16).to_le_bytes());
            b[8..16].copy_from_slice(&t.to_le_bytes());
            self.0.push(b);
        }
        fn others(&mut self, _: i64, _: u16, _: u32) {}
        fn clock_epoch(&mut self, _: unievent_core::ClockEpoch, _: i64) {}
        fn flush(&mut self) {}
    }
    let d = refdir();
    for b in ["200_jets_at_200hz", "80_balls", "hand_spinner", "laser", "pedestrians", "sparklers"] {
        let (dat, r) = (d.join(format!("out_extra/dat/{b}_trigger.dat")), d.join(format!("out_extra/dat/{b}_trigger.ref")));
        if !dat.exists() || !r.exists() {
            eprintln!("SKIP: {} not present", dat.display());
            continue;
        }
        let mut rd = DatReader::open(&dat).unwrap();
        assert_eq!(rd.kind, DatKind::Trigger);
        let mut t = T::default();
        rd.decode_all(&mut t).unwrap();
        let exp = std::fs::read(&r).unwrap();
        assert_eq!(t.0.len() * 16, exp.len(), "{b}");
        assert!(t.0.concat() == exp, "{b}: trigger records differ");
        eprintln!("{b}: {} triggers identical", t.0.len());
    }
}

fn header(w: u16, h: u16, ty: u8, size: u8) -> Vec<u8> {
    let mut v = format!("% Data file containing CD events.\n% Version 2\n% Date 2020-01-01 00:00:00\n% Height {h}\n% Width {w}\n").into_bytes();
    v.extend_from_slice(&[ty, size]);
    v
}

#[test]
fn layout_polarity_and_anomaly_counting() {
    let mut f = header(100, 50, 0x0C, 8);
    // t=10, x=3, y=4, p=1 | t=5 (regression), x=16383, y=49, p=0 | t=6, x=99, y=50 (outside), p=7 (not binary)
    for (t, x, y, p) in [(10u64, 3u64, 4u64, 1u64), (5, 16383, 49, 0), (6, 99, 50, 7)] {
        f.extend_from_slice(&(t | x << 32 | y << 46 | p << 60).to_le_bytes());
    }
    f.extend_from_slice(&[1, 2, 3]); // partial record
    let mut rd = DatReader::new(Cursor::new(f)).unwrap();
    assert_eq!(rd.geometry, Some(Geometry::new(100, 50)));
    let (b, l) = rd.read_all().unwrap();
    assert_eq!((b.x(), b.y(), b.p(), b.t()), (&[3, 16383, 99][..], &[4, 49, 50][..], &[1, 0, 7][..], &[10, 5, 6][..]));
    let c = rd.counters;
    assert_eq!((c.records, c.polarity_not_binary, c.out_of_geometry, c.time_regressions, c.truncated_bytes), (3, 1, 2, 1, 3));
    assert!(!l.is_clean());
}

#[test]
fn refuses_what_it_does_not_understand() {
    assert!(DatReader::new(Cursor::new(header(10, 10, 0x01, 8))).is_err()); // unknown type
    assert!(DatReader::new(Cursor::new(header(10, 10, 0x0C, 16))).is_err()); // record size
    let v1 = b"% Version 1\n% Height 10\n% Width 10\n\x0c\x08".to_vec();
    assert!(DatReader::new(Cursor::new(v1)).is_err());
    assert!(DatReader::new(Cursor::new(b"% Version 2\n".to_vec())).is_err()); // no type/size bytes
    assert!(DatReader::new(Cursor::new(header(10, 10, 0x00, 8))).is_ok()); // Event2d is read as CD
}

#[test]
fn write_then_read_every_chunk_size() {
    let g = Geometry::new(1280, 720);
    let mut ev = EventBatch::new(g);
    for i in 0..5000u32 {
        ev.push((i * 37 % 1280) as u16, (i * 11 % 720) as u16, (i % 2) as u8, i as i64 * 3);
    }
    let p = std::env::temp_dir().join(format!("event_vision_sdk_dat_test_{}.dat", std::process::id()));
    write_dat(&p, &ev.as_slice(), "2026-10-07 00:00:00").unwrap();
    for chunk in [8usize, 13, 4096, 1 << 20] {
        let mut rd = DatReader::open(&p).unwrap().with_chunk_size(chunk);
        let (got, l) = rd.read_all().unwrap();
        // the batch written, plus the clock epoch the reader announces before the first event and no other mark
        assert_eq!((got.geometry, got.x(), got.y(), got.t(), got.p()), (ev.geometry, ev.x(), ev.y(), ev.t(), ev.p()), "chunk {chunk}");
        let epoch = |m: &unievent_stream::Placed| m.row == 0 && matches!(m.mark, unievent_stream::Mark::Epoch { t, epoch } if t == ev.t()[0] && epoch.tick_hz == 1_000_000);
        assert!(ev.marks().is_empty() && matches!(got.marks(), [m] if epoch(m)), "chunk {chunk}: marks {:?}", got.marks());
        assert!(only_its_end(&l), "{}", l.to_json());
    }
    std::fs::remove_file(&p).unwrap();
}
