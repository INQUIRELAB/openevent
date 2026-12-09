use std::path::PathBuf;
use unievent_evidence::{LedgerState, LossLedger, Site};
use unievent_evt::TimeBase;
use unievent_raw::dat::DatReader;
use unievent_raw::RawReader;

const TIME_KEYS: [&str; 3] = ["time_high_discrepancies", "cd_time_regressions", "time_loops"];

fn load(rel: &str) -> Option<(Vec<u8>, usize)> {
    let root = PathBuf::from(std::env::var("EVENT_VISION_SDK_OPENEB_REF").unwrap_or_default());
    let bytes = std::fs::read(root.join(rel)).ok()?;
    let mut at = 0;
    while bytes[at] == b'%' {
        at += bytes[at..].iter().position(|&b| b == b'\n').unwrap() + 1;
    }
    Some((bytes, at))
}

fn on_disk(tag: &str, bytes: &[u8]) -> PathBuf {
    let p = std::env::temp_dir().join(format!("event-vision-sdk-positions-{}-{tag}", std::process::id()));
    std::fs::write(&p, bytes).unwrap();
    p
}

fn raw(tag: &str, bytes: &[u8]) -> LossLedger {
    let p = on_disk(tag, bytes);
    let l = RawReader::open_with(&p, TimeBase::Absolute).unwrap().read_all().unwrap().1;
    std::fs::remove_file(&p).unwrap();
    l
}

fn dat(tag: &str, bytes: &[u8]) -> LossLedger {
    let p = on_disk(tag, bytes);
    let l = DatReader::open(&p).unwrap().read_all().unwrap().1;
    std::fs::remove_file(&p).unwrap();
    l
}

fn time_sites(l: &LossLedger) -> Vec<Site> {
    l.sites().iter().filter(|s| TIME_KEYS.contains(&&*s.name)).cloned().collect()
}

fn shown(l: &LossLedger) -> String {
    l.sites().iter().map(|s| format!("{}:{:?}:{:?}", s.name, s.bytes, s.events)).collect::<Vec<_>>().join(" ")
}

fn evt3(bytes: &[u8], header: usize) -> bool {
    String::from_utf8_lossy(&bytes[..header]).contains("evt 3.0")
}

#[test]
fn a_flipped_time_high_is_one_end_of_its_window() {
    for name in ["data/80_balls.raw", "data/pedestrians.raw"] {
        let Some((bytes, header)) = load(name) else {
            eprintln!("NOT RUN: {name} not under EVENT_VISION_SDK_OPENEB_REF");
            continue;
        };
        let mut b = bytes.clone();
        let mid = header + (b.len() - header) / 2;
        let (word, w) = if evt3(&bytes, header) {
            let mut i = mid & !1;
            while u16::from_le_bytes([b[i], b[i + 1]]) >> 12 != 0x8 { i += 2; }
            b[i + 1] ^= 0x02;
            (i, 2u64)
        } else {
            let mut i = header + ((mid - header) & !3);
            while b[i + 3] >> 4 != 0x8 { i += 4; }
            b[i + 2] ^= 0x01;
            (i, 4u64)
        };
        let at = (word - header) as u64;
        let l = raw("flip", &b);
        let hit = time_sites(&l).iter().any(|s| s.bytes.0.abs_diff(at) <= w || s.bytes.1.abs_diff(at + w) <= w);
        assert!(hit, "FLIP_{name}_AT_{at}: {}", shown(&l));
    }
}

#[test]
fn a_duplicated_block_start_lies_inside_its_window() {
    for name in ["data/80_balls.raw", "data/pedestrians.raw"] {
        let Some((bytes, header)) = load(name) else {
            eprintln!("NOT RUN: {name} not under EVENT_VISION_SDK_OPENEB_REF");
            continue;
        };
        let at = header + (((bytes.len() - header) / 2) & !0xFFFF);
        let seam = (at - header + (1 << 16)) as u64;
        let l = raw("dup", &[&bytes[..at + (1 << 16)], &bytes[at..]].concat());
        let hit = time_sites(&l).iter().any(|s| s.bytes.0 <= seam && seam <= s.bytes.1);
        assert!(hit, "DUP_{name}_SEAM_{seam}: {}", shown(&l));
    }
}

#[test]
fn a_dat_time_flip_is_placed_at_its_record() {
    let Some((bytes, header)) = load("out_extra/dat/80_balls_cd.dat") else {
        eprintln!("NOT RUN: out_extra/dat/80_balls_cd.dat not under EVENT_VISION_SDK_OPENEB_REF");
        return;
    };
    let mut flip = bytes.clone();
    let rec = header + 2 + 8 * ((bytes.len() - header - 2) / 16);
    flip[rec + 2] ^= 0x10;
    let at = (rec - header - 2) as u64;
    let l = dat("dat", &flip);
    let hit = l.sites().iter().any(|s| &*s.name == "time_regressions" && s.bytes.0.abs_diff(at) <= 8);
    assert!(hit, "DAT_FLIP_AT_{at}: {}", shown(&l));
}

#[test]
fn an_evt2_block_drop_is_a_forward_skip_and_intact_files_have_none() {
    for name in ["data/80_balls.raw", "data/pedestrians.raw"] {
        let Some((bytes, _)) = load(name) else {
            eprintln!("NOT RUN: {name} not under EVENT_VISION_SDK_OPENEB_REF");
            continue;
        };
        let l = raw("intact", &bytes);
        assert!(!l.sites().iter().any(|s| &*s.name == "time_high_forward_skips"), "INTACT_{name}: {}", shown(&l));
    }
    let Some((bytes, header)) = load("data/80_balls.raw") else { return };
    let at = header + (((bytes.len() - header) / 2) & !0xFFFF);
    let gap = (at - header) as u64;
    let l = raw("drop", &[&bytes[..at], &bytes[at + (1 << 16)..]].concat());
    let skip = l.sites().iter().find(|s| &*s.name == "time_high_forward_skips").unwrap_or_else(|| panic!("DROP_AT_{gap}: {}", shown(&l)));
    assert!(skip.bytes.0 <= gap + 4 && gap <= skip.bytes.1 + 4, "DROP_AT_{gap}: {}", shown(&l));
}

fn step_back(bytes: &[u8], header: usize, by: u32) -> Vec<u8> {
    let mut b = bytes.to_vec();
    let mut i = header + (((b.len() - header) / 2) & !3);
    let (mut prev_low, mut seen_high) = (None::<u32>, false);
    loop {
        let w = u32::from_le_bytes(b[i..i + 4].try_into().unwrap());
        match w >> 28 {
            0x8 => { seen_high = true; prev_low = None; }
            0 | 1 if seen_high => {
                let low = (w >> 22) & 0x3F;
                if let Some(p) = prev_low {
                    if p >= by && low >= p {
                        let new = (w & !(0x3F << 22)) | ((p - by) << 22);
                        b[i..i + 4].copy_from_slice(&new.to_le_bytes());
                        return b;
                    }
                }
                prev_low = Some(low);
            }
            _ => {}
        }
        i += 4;
    }
}

#[test]
fn an_evt2_step_back_inside_one_time_high_unit_is_a_note_and_a_longer_one_is_evidence() {
    let Some((bytes, header)) = load("data/80_balls.raw") else {
        eprintln!("NOT RUN: 80_balls.raw not under EVENT_VISION_SDK_OPENEB_REF");
        return;
    };
    let small = raw("subunit", &step_back(&bytes, header, 5));
    assert_ne!(small.state(), LedgerState::Lossy, "A_SUBUNIT_STEP_BACK_IS_NOT_LOSS: {}", shown(&small));
    assert!(small.anomalies().iter().any(|a| a.1 == "cd_subunit_regressions" && a.2 > 0), "A_SUBUNIT_STEP_BACK_IS_COUNTED: {}", shown(&small));
    let mut big = bytes.clone();
    let mut i = header + (((big.len() - header) / 2) & !3);
    while big[i + 3] >> 4 != 0x8 { i += 4; }
    big[i + 2] ^= 0x01;
    let big = raw("unitstep", &big);
    assert_eq!(big.state(), LedgerState::Lossy, "A_STEP_BACK_PAST_ONE_UNIT_IS_EVIDENCE: {}", shown(&big));
}
