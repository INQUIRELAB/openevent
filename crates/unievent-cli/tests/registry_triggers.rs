use std::process::Command;

#[test]
fn review_convert_never_drops_a_trigger_silently() {
    let dir = std::env::temp_dir().join(format!("event-vision-sdk-registry-triggers-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let input = dir.join("trigger.raw");
    let mut raw = b"% evt 2.0\n% format EVT2;height=8;width=8\n% end\n".to_vec();
    for w in [0x8000_0000u32, 0x1000_0000 | 10 << 22 | 1 << 11 | 2, 0xA000_0000 | 20 << 22 | 1, 3 << 11 | 30 << 22 | 3] {
        raw.extend_from_slice(&w.to_le_bytes());
    }
    std::fs::write(&input, &raw).unwrap();
    let mut silent = Vec::new();
    for ext in ["csv", "npz", "aedat4", "arrow"] {
        let out = dir.join(format!("out.{ext}"));
        let o = Command::new(env!("CARGO_BIN_EXE_event-vision-sdk")).arg("convert").arg(&input).arg(&out).output().unwrap();
        if o.status.success() && !String::from_utf8_lossy(&o.stdout).to_ascii_lowercase().contains("trigger") {
            silent.push(ext);
        }
    }
    std::fs::remove_dir_all(dir).unwrap();
    assert!(silent.is_empty(), "CONVERT_MUST_NOT_DROP_TRIGGERS_SILENTLY: {silent:?}");
}
