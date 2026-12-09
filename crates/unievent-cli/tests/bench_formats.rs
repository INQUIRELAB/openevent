//! `event-vision-sdk bench FILE` runs each format's decode in its own out-of-line function: every event of an
//! EVT 2.0, 2.1 and 3.0 file is counted. Falsifies: "the per-format bench dispatch decodes every file it is given".

use std::process::Command;
use unievent_core::Geometry;
use unievent_evt::{EvtFormat, WordOrder};
use unievent_raw::{write_raw, FormatSpec};
use unievent_stream::EventSlice;

#[test]
fn bench_counts_every_event_of_each_format() {
    let dir = std::env::temp_dir().join(format!("event_vision_sdk_bench_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let g = Geometry::new(320, 320);
    let n = 300;
    let x: Vec<u16> = (0..n).map(|i| (i * 7 % 320) as u16).collect();
    let y: Vec<u16> = (0..n).map(|i| (i * 13 % 320) as u16).collect();
    let t: Vec<i64> = (0..n).map(|i| 100 + 3 * i as i64).collect();
    let p: Vec<u8> = (0..n).map(|i| (i % 2) as u8).collect();
    let ev = EventSlice { x: &x, y: &y, t: &t, p: &p, geometry: g };
    for (name, format) in [("evt2", EvtFormat::Evt2), ("evt21", EvtFormat::Evt21), ("evt3", EvtFormat::Evt3)] {
        let f = dir.join(format!("{name}.raw"));
        write_raw(&f, &FormatSpec { format, geometry: Some(g), word_order: WordOrder::Native }, &ev, &[]).unwrap();
        let o = Command::new(env!("CARGO_BIN_EXE_event-vision-sdk")).arg("bench").arg(&f).args(["--reps", "3"]).output().unwrap();
        let out = String::from_utf8_lossy(&o.stdout);
        assert!(o.status.success(), "{name}: {}", String::from_utf8_lossy(&o.stderr));
        assert!(out.contains(&format!("format={format:?} events={n} reps=3")), "{name}: {out}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}
