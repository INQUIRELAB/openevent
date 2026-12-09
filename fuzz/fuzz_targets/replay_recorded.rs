//! Recorded-delivery replay of an MCAP archive, under several memory ceilings.
#![no_main]
use libfuzzer_sys::fuzz_target;
use unievent_backend_replay::{RecordedReplay, ReplayLimits};
use unievent_fuzz::ctl;
use unievent_record::{recover, Mode};

/// The default limits hold every archive the fuzzer builds; the tight ones refuse by design.
fn limits_are_generous(sel: u8) -> bool {
    sel % 3 == 0
}

fuzz_target!(|data: &[u8]| {
    let Some(([sel], file)) = ctl::<1>(data) else { return };
    let limits = match sel % 3 {
        0 => ReplayLimits::default(),
        1 => ReplayLimits { metadata_bytes: 1 << 14, record_bytes: 1 << 15, retained_bytes: 1 << 18, workspace_bytes: 1 << 20 },
        _ => ReplayLimits { metadata_bytes: 512, record_bytes: 2048, retained_bytes: 4096, workspace_bytes: 1 << 14 },
    };
    let Ok(replay) = RecordedReplay::open(file, limits) else { return };
    let (mut last, mut failed, mut seen) = (0, false, Vec::new());
    for item in replay {
        match item {
            Ok(rec) => {
                assert!(!failed, "a record after an error");
                assert_eq!(rec.ord, last + 1, "ords are consecutive");
                last = rec.ord;
                seen.push(rec);
            }
            Err(_) => {
                failed = true;
            }
        }
    }
    // An archive the whole-file reader accepts strictly replays without an error, and as the same records.
    if let Ok(whole) = recover(file, Mode::Strict, &[], &[]) {
        if limits_are_generous(sel) {
            assert!(!failed, "a strictly valid archive failed to replay");
            let same = |a: &unievent_record::Rec, b: &unievent_record::Rec| (a.ord, a.arrival_ns, &a.topic, &a.body) == (b.ord, b.arrival_ns, &b.topic, &b.body);
            assert!(whole.records.len() == seen.len() && whole.records.iter().zip(&seen).all(|(a, b)| same(a, b)), "replay and recovery return different records");
        }
    }
});
