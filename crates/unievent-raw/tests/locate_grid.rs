use std::path::PathBuf;
use unievent_core::sink::AosBatch;
use unievent_core::EventCD;
use unievent_evt::TimeBase;
use unievent_raw::RawReader;
use unievent_stream::{EventBatch, SoaSink};

type Sites = Vec<(&'static str, (u64, u64), (u64, u64))>;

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
    let p = std::env::temp_dir().join(format!("event-vision-sdk-locate-grid-{}-{tag}", std::process::id()));
    std::fs::write(&p, bytes).unwrap();
    p
}

fn word(b: &[u8], i: usize) -> u16 {
    u16::from_le_bytes([b[i], b[i + 1]])
}

fn find(b: &[u8], from: usize, ty: u16) -> usize {
    let mut i = from;
    while word(b, i) >> 12 != ty {
        i += 2;
    }
    i
}

fn put(b: &mut [u8], i: usize, w: u16) {
    b[i..i + 2].copy_from_slice(&w.to_le_bytes());
}

fn variants(bytes: &[u8], header: usize, size: usize) -> Vec<(String, Vec<u8>)> {
    let base = &bytes[..header + size];
    let grid = header + (3 << 18);
    let mid = header + (size / 2 & !1);
    let mut out = vec![("intact".to_string(), base.to_vec())];
    out.push(("cut1".into(), base[..base.len() - 1].to_vec()));
    out.push(("cut3".into(), base[..base.len() - 3].to_vec()));
    let v = find(base, header + size - 4096, 0x4);
    out.push(("cut_group".into(), base[..v + 2].to_vec()));
    for (name, at) in [("mid", mid), ("grid", grid), ("grid_before", grid - 2), ("grid_after", grid + 2), ("head", header + 64)] {
        let mut b = base.to_vec();
        put(&mut b, at, 0x9000);
        out.push((format!("reserved_{name}"), b));
        let mut b = base.to_vec();
        let i = find(&b, at, 0x8);
        b[i + 1] ^= 0x02;
        out.push((format!("flip_high_{name}"), b));
        let mut b = base.to_vec();
        let i = find(&b, at, 0x0);
        put(&mut b, i, 0x07FF);
        out.push((format!("bad_row_{name}"), b));
        let mut b = base.to_vec();
        let i = find(&b, at, 0x4);
        put(&mut b, i + 2, 0x2000);
        out.push((format!("cut_vector_{name}"), b));
        let mut b = base.to_vec();
        let i = find(&b, at, 0x6);
        let w = word(&b, i);
        put(&mut b, i, 0x6000 | (w & 0xFFF).wrapping_sub(400) & 0xFFF);
        out.push((format!("low_back_{name}"), b));
    }
    let mut b = base.to_vec();
    b.truncate(header + (4 << 18));
    out.push(("on_grid_end".into(), b));
    out
}

fn soa(path: &PathBuf, workers: usize) -> (Option<Sites>, Option<Sites>, String, usize) {
    let mut r = RawReader::open_with(path, TimeBase::FirstTimeHigh).unwrap().with_workers(workers);
    let mut b = EventBatch::new(r.geometry());
    r.decode_all(&mut SoaSink::new(&mut b)).unwrap();
    (r.loss_sites(true), r.loss_sites(false), r.ledger().to_json(), r.parallel_ranges())
}

fn aos(path: &PathBuf, workers: usize) -> (Option<Sites>, Option<Sites>, String, usize) {
    let mut r = RawReader::open_with(path, TimeBase::FirstTimeHigh).unwrap().with_workers(workers);
    let mut n = 0usize;
    let mut take = |ev: &[EventCD]| n += ev.len();
    let mut sink = AosBatch::new(&mut take as &mut dyn FnMut(&[EventCD]));
    r.decode_all(&mut sink).unwrap();
    drop(sink);
    (r.loss_sites(true), r.loss_sites(false), r.ledger().to_json(), r.parallel_ranges())
}

#[test]
fn grid_sites_equal_full_decode_sites() {
    let mut ran = 0;
    for name in ["data/pedestrians.raw", "data/laser.raw"] {
        let Some((bytes, header)) = load(name) else {
            eprintln!("NOT RUN: {name} not under EVENT_VISION_SDK_OPENEB_REF");
            continue;
        };
        for (tag, b) in variants(&bytes, header, 24 << 20) {
            let p = on_disk(&tag, &b);
            let mut ledgers = Vec::new();
            let mut parallel = 0;
            for workers in [1, 2, 8] {
                for (kind, (grid, full, ledger, ranges)) in [("soa", soa(&p, workers)), ("aos", aos(&p, workers))] {
                    let grid = grid.unwrap_or_else(|| panic!("GRID_UNUSABLE_{name}_{tag}_{kind}_{workers}"));
                    assert_eq!(Some(&grid), full.as_ref(), "SITES_DIFFER_{name}_{tag}_{kind}_{workers}");
                    parallel += (ranges > 0) as usize;
                    ledgers.push(ledger);
                    ran += 1;
                }
            }
            assert!(ledgers.windows(2).all(|w| w[0] == w[1]), "LEDGERS_DIFFER_{name}_{tag}");
            eprintln!("{name} {tag}: {parallel} of 6 reads parallel");
            std::fs::remove_file(&p).unwrap();
        }
    }
    eprintln!("compared {ran} reads");
}

#[test]
fn grid_sites_equal_full_decode_sites_on_whole_files() {
    let files: Vec<String> = std::env::var("EVENT_VISION_SDK_LOCATE_FILES").map(|v| v.split(':').map(String::from).collect()).unwrap_or_default();
    for f in files {
        let p = PathBuf::from(&f);
        for workers in [1, 8] {
            for (kind, (grid, full, _, _)) in [("soa", soa(&p, workers)), ("aos", aos(&p, workers))] {
                let grid = grid.unwrap_or_else(|| panic!("GRID_UNUSABLE_{f}_{kind}_{workers}"));
                assert_eq!(Some(&grid), full.as_ref(), "SITES_DIFFER_{f}_{kind}_{workers}");
                eprintln!("{f} {kind} {workers}: {grid:?}");
            }
        }
    }
}
