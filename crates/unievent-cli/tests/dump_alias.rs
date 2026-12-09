//! Regression: `event-vision-sdk dump-evcd IN OUT` with OUT naming IN (same path, or a hard link) must refuse and leave IN
//! intact. Falsifies: "dump-evcd never destroys its input". On tree 64800a8f the output was created (truncating IN)
//! before IN was opened.

use std::process::Command;
use unievent_core::Geometry;
use unievent_stream::EventSlice;
use unievent_raw::{write_raw, FormatSpec};
use unievent_evt::{EvtFormat, WordOrder};

#[test]
fn dump_evcd_refuses_to_overwrite_its_input() {
    let dir = std::env::temp_dir().join(format!("event_vision_sdk_alias_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let f = dir.join("rec.raw");
    let g = Geometry::new(320, 320);
    let ev = EventSlice { x: &[1, 2, 3], y: &[4, 5, 6], t: &[10, 20, 30], p: &[1, 0, 1], geometry: g };
    let spec = FormatSpec { format: EvtFormat::Evt21, geometry: Some(g), word_order: WordOrder::Native };
    write_raw(&f, &spec, &ev, &[]).unwrap();
    let before = std::fs::read(&f).unwrap();
    let link = dir.join("link.raw");
    let _ = std::fs::remove_file(&link);
    std::fs::hard_link(&f, &link).unwrap();
    for out in [&f, &link] {
        let o = Command::new(env!("CARGO_BIN_EXE_event-vision-sdk")).arg("dump-evcd").arg(&f).arg(out).output().unwrap();
        let after = std::fs::read(&f).unwrap();
        assert!(after == before, "dump-evcd {} {} changed its input ({} -> {} bytes); stderr: {}", f.display(), out.display(), before.len(), after.len(), String::from_utf8_lossy(&o.stderr));
        assert!(!o.status.success(), "aliasing output must be an error");
    }
    // a distinct output still works
    let o = Command::new(env!("CARGO_BIN_EXE_event-vision-sdk")).arg("dump-evcd").arg(&f).arg(dir.join("out.evcd")).output().unwrap();
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    assert_eq!(std::fs::read(dir.join("out.evcd")).unwrap().len(), 3 * 16);
    let _ = std::fs::remove_dir_all(&dir);
}
