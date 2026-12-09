use std::process::Command;

fn convert(input: &std::path::Path, out: &std::path::Path, extra: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_event-vision-sdk")).arg("convert").arg(input).arg(out).args(["--to", "evt3"]).args(extra).output().unwrap()
}

#[test]
fn today_convert_refuses_a_lossy_input_unless_allowed_and_then_records_the_loss() {
    let dir = std::env::temp_dir().join(format!("event-vision-sdk-convert-loss-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let input = dir.join("early.raw");
    let mut raw = b"% format EVT2;width=16;height=16\n% end\n".to_vec();
    for w in [0x8000_0001u32, 0x1040_1003, 0x1043_2003, 0x1080_2005] {
        raw.extend_from_slice(&w.to_le_bytes());
    }
    std::fs::write(&input, &raw).unwrap();
    let out = dir.join("out.raw");
    let refused = convert(&input, &out, &[]);
    assert!(!refused.status.success() && String::from_utf8_lossy(&refused.stderr).contains("--allow-loss"), "CONVERT_MUST_REFUSE_A_LOSSY_INPUT: {}", String::from_utf8_lossy(&refused.stderr));
    assert!(!out.exists(), "a refused conversion must write nothing");
    let allowed = convert(&input, &out, &["--allow-loss"]);
    assert!(allowed.status.success(), "{}", String::from_utf8_lossy(&allowed.stderr));
    let written = std::fs::read(&out).unwrap();
    let header = unievent_raw::RawHeader::read(&mut &written[..]).unwrap();
    assert!(header.get("input_loss_ledger").is_some_and(|l| l.contains("OutOfGeometry")), "CONVERT_MUST_RECORD_THE_INPUT_LOSS: {:?}", header.fields);
    std::fs::remove_dir_all(dir).unwrap();
}
