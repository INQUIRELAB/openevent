//! The CSI-2 receiver's register dump (text read from the kernel's debugfs), and the counters derived from it.
#![no_main]
use libfuzzer_sys::fuzz_target;
use unievent_capture::csi2::Snapshot;

fuzz_target!(|data: &[u8]| {
    let Ok(text) = std::str::from_utf8(data) else { return };
    if let Ok(a) = Snapshot::parse(text) {
        let b = Snapshot::parse(&format!("{text}\nCSI2_DISCARDS_OVERFLOW 0xFFFFFF\n")).unwrap_or(a);
        for i in 0..4 {
            let _ = a.count(i);
            let _ = a.delta(&b, i);
            let _ = b.delta(&a, i);
        }
        let _ = a.to_json();
    }
});
