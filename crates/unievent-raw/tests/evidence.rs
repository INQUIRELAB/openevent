use std::io::Cursor;
use std::path::PathBuf;
use unievent_evidence::{LedgerState, LossLedger};
use unievent_evt::TimeBase;
use unievent_raw::dat::DatReader;
use unievent_raw::RawReader;

fn load(rel: &str) -> Option<(Vec<u8>, usize)> {
    let root = PathBuf::from(std::env::var("EVENT_VISION_SDK_OPENEB_REF").unwrap_or_default());
    let bytes = std::fs::read(root.join(rel)).ok()?;
    let mut at = 0;
    while bytes[at] == b'%' {
        at += bytes[at..].iter().position(|&b| b == b'\n').unwrap() + 1;
    }
    Some((bytes, at))
}

fn raw(bytes: &[u8]) -> LossLedger {
    RawReader::new(Cursor::new(bytes), TimeBase::Absolute).unwrap().read_all().unwrap().1
}

fn dat(bytes: &[u8]) -> LossLedger {
    DatReader::new(Cursor::new(bytes)).unwrap().read_all().unwrap().1
}

fn evt3(bytes: &[u8], header: usize) -> bool {
    String::from_utf8_lossy(&bytes[..header]).contains("evt 3.0")
}

fn time_high_flip(bytes: &[u8], header: usize) -> Vec<u8> {
    let mut b = bytes.to_vec();
    let mid = header + (b.len() - header) / 2;
    if evt3(bytes, header) {
        let mut i = mid & !1;
        while u16::from_le_bytes([b[i], b[i + 1]]) >> 12 != 0x8 { i += 2; }
        b[i + 1] ^= 0x02;
    } else {
        let mut i = header + ((mid - header) & !3);
        while b[i + 3] >> 4 != 0x8 { i += 4; }
        b[i + 2] ^= 0x01;
    }
    b
}

fn duplicate_block(bytes: &[u8], header: usize) -> Vec<u8> {
    let at = header + (((bytes.len() - header) / 2) & !0xFFFF);
    [&bytes[..at + (1 << 16)], &bytes[at..]].concat()
}

#[test]
fn a_flipped_time_high_or_a_duplicated_block_reads_lossy() {
    for name in ["data/80_balls.raw", "data/pedestrians.raw"] {
        let Some((bytes, header)) = load(name) else {
            eprintln!("NOT RUN: {name} not under EVENT_VISION_SDK_OPENEB_REF");
            continue;
        };
        let intact = raw(&bytes).state();
        assert!(intact != LedgerState::Lossy, "INTACT_{name}_IS_NOT_LOSSY: {intact:?}");
        let flip = raw(&time_high_flip(&bytes, header));
        assert_eq!(flip.state(), LedgerState::Lossy, "TIME_HIGH_FLIP_{name}: {}", flip.to_json());
        let dup = raw(&duplicate_block(&bytes, header));
        assert_eq!(dup.state(), LedgerState::Lossy, "DUPLICATED_BLOCK_{name}: {}", dup.to_json());
    }
}

#[test]
fn an_aligned_mid_stream_evt3_cut_on_an_address_x_reads_lossy() {
    let Some((bytes, header)) = load("data/pedestrians.raw") else {
        eprintln!("NOT RUN: data/pedestrians.raw not under EVENT_VISION_SDK_OPENEB_REF");
        return;
    };
    for start in [1 << 16, 1 << 20, 3 << 20] {
        let mut cut = start;
        while u16::from_le_bytes([bytes[header + cut], bytes[header + cut + 1]]) >> 12 != 0x2 { cut += 2; }
        let l = raw(&[&bytes[..header], &bytes[header + cut..]].concat());
        assert_eq!(l.state(), LedgerState::Lossy, "CUT_AT_{cut}: {}", l.to_json());
    }
}

#[test]
fn a_dat_time_flip_and_a_trigger_type_edit_read_lossy() {
    let Some((bytes, header)) = load("out_extra/dat/80_balls_cd.dat") else {
        eprintln!("NOT RUN: out_extra/dat/80_balls_cd.dat not under EVENT_VISION_SDK_OPENEB_REF");
        return;
    };
    let intact = dat(&bytes).state();
    assert!(intact != LedgerState::Lossy, "INTACT_DAT_IS_NOT_LOSSY: {intact:?}");
    let mut flip = bytes.clone();
    let rec = header + 2 + 8 * ((bytes.len() - header - 2) / 16);
    flip[rec + 2] ^= 0x10;
    let l = dat(&flip);
    assert_eq!(l.state(), LedgerState::Lossy, "DAT_TIME_FLIP: {}", l.to_json());
    let mut fmt = bytes.clone();
    fmt[header] = 0x0E;
    let l = dat(&fmt);
    assert_eq!(l.state(), LedgerState::Lossy, "DAT_TRIGGER_TYPE_EDIT: {}", l.to_json());
}
