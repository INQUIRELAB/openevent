use std::process::Command;

fn receipt(args: &[&std::ffi::OsStr]) -> (bool, serde_json::Value) {
    let out = Command::new(env!("CARGO_BIN_EXE_event-vision-sdk")).args(args).output().unwrap();
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    let parsed = serde_json::from_str::<serde_json::Value>(text.trim());
    assert!(parsed.is_ok(), "STDOUT_MUST_BE_ONE_RECEIPT: {text}");
    (out.status.success(), parsed.unwrap())
}

fn raw(dir: &std::path::Path) -> std::path::PathBuf {
    std::fs::create_dir_all(dir).unwrap();
    let input = dir.join("two.raw");
    let mut bytes = b"% format EVT2;width=16;height=16\n% end\n".to_vec();
    for w in [0x8000_0001u32, 0x1040_1003, 0x1080_2005] {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    std::fs::write(&input, &bytes).unwrap();
    input
}

#[test]
fn today_info_receipt_carries_the_declared_raw_end() {
    let dir = std::env::temp_dir().join(format!("event-vision-sdk-receipt-info-{}", std::process::id()));
    let input = raw(&dir);
    let (ok, r) = receipt(&["info".as_ref(), input.as_os_str(), "--receipt".as_ref()]);
    assert!(ok && r["ok"] == true && r["tool"] == "inspect" && r["schema"] == "event_vision_sdk.receipt", "{r}");
    assert_eq!(r["ledger"]["declarations"][0]["kind"], "raw_eof", "RECEIPT_MUST_CARRY_THE_DECLARATION: {r}");
    assert_eq!(r["ledger"]["state"], "unproven");
    assert!(r["ledger"]["records"].as_array().unwrap().iter().all(|x| x["declared"] == true), "RECEIPT_RECORD_MUST_BE_MARKED_DECLARED: {r}");
    assert_eq!((r["outputs"]["events"].as_u64(), r["outputs"]["geometry"].clone()), (Some(2), serde_json::json!([16, 16])));
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn today_convert_receipt_proves_the_round_trip() {
    let dir = std::env::temp_dir().join(format!("event-vision-sdk-receipt-convert-{}", std::process::id()));
    let input = raw(&dir);
    let out = dir.join("two_evt3.raw");
    let (ok, r) = receipt(&["convert".as_ref(), input.as_os_str(), out.as_os_str(), "--to".as_ref(), "evt3".as_ref(), "--receipt".as_ref()]);
    assert!(ok && r["ok"] == true, "{r}");
    let proof = &r["outputs"]["proof"];
    assert!(proof["equal"] == true && proof["events_in"] == 2 && proof["events_out"] == 2 && proof["sha256_in"] == proof["sha256_out"], "CONVERT_RECEIPT_MUST_PROVE: {r}");
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn today_receipt_error_is_typed() {
    let missing = std::env::temp_dir().join(format!("event-vision-sdk-receipt-missing-{}.raw", std::process::id()));
    let (ok, r) = receipt(&["info".as_ref(), missing.as_os_str(), "--receipt".as_ref()]);
    assert!(!ok && r["ok"] == false, "{r}");
    assert_eq!(r["error"]["type"], "not_found", "RECEIPT_ERROR_MUST_BE_TYPED: {r}");
}

#[test]
fn today_receipt_wraps_parsing() {
    let dir = std::env::temp_dir().join(format!("event-vision-sdk-receipt-parse-{}", std::process::id()));
    let input = raw(&dir);
    let out = dir.join("x.zzz");
    for args in [vec!["info".as_ref(), input.as_os_str(), "--bogus".as_ref(), "--receipt".as_ref()],
                 vec!["convert".as_ref(), input.as_os_str(), out.as_os_str(), "--to".as_ref(), "nonsense".as_ref(), "--receipt".as_ref()]] {
        let (ok, r) = receipt(&args);
        assert!(!ok && r["status"] == "error" && r["error"]["type"] == "bad_argument", "RECEIPT_MUST_WRAP_PARSING: {r}");
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn today_receipt_keeps_evidence_on_failure() {
    let dir = std::env::temp_dir().join(format!("event-vision-sdk-receipt-evidence-{}", std::process::id()));
    let input = raw(&dir);
    let mut bytes = std::fs::read(&input).unwrap();
    bytes.push(0);
    std::fs::write(&input, &bytes).unwrap();
    let out = dir.join("cut_evt3.raw");
    let (ok, r) = receipt(&["convert".as_ref(), input.as_os_str(), out.as_os_str(), "--to".as_ref(), "evt3".as_ref(), "--receipt".as_ref()]);
    assert!(!ok && r["status"] == "error" && r["error"]["type"] == "loss_refused", "{r}");
    assert!(r["ledger"]["state"] != "none" && r["outputs"]["input"]["events"] == 2, "FAILED_RECEIPT_MUST_KEEP_EVIDENCE: {r}");
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn today_receipt_times_the_whole_operation() {
    let dir = std::env::temp_dir().join(format!("event-vision-sdk-receipt-timing-{}", std::process::id()));
    let input = raw(&dir);
    let out = dir.join("two_evt21.raw");
    let (ok, r) = receipt(&["convert".as_ref(), input.as_os_str(), out.as_os_str(), "--to".as_ref(), "evt21".as_ref(), "--receipt".as_ref()]);
    let phases = &r["timings"]["phases"];
    let parts = phases["convert"].as_f64().unwrap_or(-1.0) + phases["verify"].as_f64().unwrap_or(-1.0);
    assert!(ok && phases["convert"].is_number() && phases["verify"].is_number() && r["timings"]["total_s"].as_f64().unwrap() >= parts,
        "RECEIPT_MUST_TIME_THE_WHOLE_OPERATION: {r}");
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn today_receipt_out_of_geometry_is_partial() {
    let dir = std::env::temp_dir().join(format!("event-vision-sdk-receipt-oog-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let input = dir.join("oog.raw");
    let mut bytes = b"% format EVT2;width=16;height=16
% end
".to_vec();
    for w in [0x8000_0001u32, 0x1040_1003, (1 << 28) | (2 << 22) | (20 << 11) | 3] {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    std::fs::write(&input, &bytes).unwrap();
    let (ok, r) = receipt(&["info".as_ref(), input.as_os_str(), "--receipt".as_ref()]);
    let hit = r["coverage"]["omissions"].as_array().unwrap().iter().any(|o| o["cause"] == "OutOfGeometry" && o["requested"] == false);
    assert!(ok && r["status"] == "partial" && r["ok"] == false && hit, "CLI_OUT_OF_GEOMETRY_MUST_NOT_BE_OK: {r}");
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn today_receipt_survives_a_panic() {
    let dir = std::env::temp_dir().join(format!("event-vision-sdk-receipt-panic-{}", std::process::id()));
    let input = raw(&dir);
    let out = dir.join("panic_evt3.raw");
    for (point, args) in [("info", vec!["info".as_ref(), input.as_os_str(), "--receipt".as_ref()]),
                          ("convert", vec!["convert".as_ref(), input.as_os_str(), out.as_os_str(), "--to".as_ref(), "evt3".as_ref(), "--receipt".as_ref()])] {
        let run = Command::new(env!("CARGO_BIN_EXE_event-vision-sdk")).args(&args).env("EVENT_VISION_SDK_RECEIPT_FAULT", point).output().unwrap();
        let text = String::from_utf8_lossy(&run.stdout).into_owned();
        let lines: Vec<&str> = text.lines().filter(|l| !l.trim().is_empty()).collect();
        assert!(lines.len() == 1 && !run.status.success(), "PANIC_MUST_EMIT_ONE_RECEIPT {point}: {text}");
        let r: serde_json::Value = serde_json::from_str(lines[0]).unwrap();
        assert!(r["status"] == "error" && r["ok"] == false && r["error"]["type"] == "internal", "PANIC_RECEIPT_MUST_BE_INTERNAL {point}: {r}");
        assert!(r["ledger"]["state"] == "unproven" && r["error"]["message"].as_str().unwrap().contains("injected fault"), "PANIC_RECEIPT_MUST_KEEP_EVIDENCE {point}: {r}");
    }
    std::fs::remove_dir_all(dir).unwrap();
}

fn chain_line(path: &std::path::Path, prefix: &str) -> Option<serde_json::Value> {
    let text = String::from_utf8_lossy(&std::fs::read(path).unwrap()).into_owned();
    text.lines().find_map(|l| l.strip_prefix(prefix)).map(|v| serde_json::from_str(v).unwrap())
}

#[test]
fn today_cli_convert_keeps_the_loss_chain() {
    let dir = std::env::temp_dir().join(format!("event-vision-sdk-receipt-chain-{}", std::process::id()));
    let input = raw(&dir);
    let mut bytes = std::fs::read(&input).unwrap();
    bytes.push(0);
    std::fs::write(&input, &bytes).unwrap();
    let run = |args: &[&std::ffi::OsStr], uncertain: bool| {
        let o = Command::new(env!("CARGO_BIN_EXE_event-vision-sdk")).args(args).output().unwrap();
        let err = String::from_utf8_lossy(&o.stderr).into_owned();
        if uncertain {
            assert!(o.status.code() == Some(1) && err.contains("Capture/Unknown"), "CLI_DECLARED_UNCERTAIN_CONVERT_MUST_EXIT_1_WITH_THE_WITNESS {args:?}: {err}");
        } else {
            assert!(o.status.success(), "{args:?}: {err}");
        }
    };
    let (hop1, hop2, hop3) = (dir.join("hop1.raw"), dir.join("hop2.raw"), dir.join("hop3.csv"));
    run(&[ "convert".as_ref(), input.as_os_str(), hop1.as_os_str(), "--to".as_ref(), "evt3".as_ref(), "--allow-loss".as_ref()], false);
    run(&[ "convert".as_ref(), hop1.as_os_str(), hop2.as_os_str(), "--to".as_ref(), "evt2".as_ref()], true);
    run(&[ "convert".as_ref(), hop2.as_os_str(), hop3.as_os_str(), "--to".as_ref(), "csv".as_ref()], true);
    for (path, prefix, n) in [(&hop1, "% input_loss_ledger ", 1usize), (&hop2, "% input_loss_ledger ", 2), (&hop3, "# input_loss_ledger: ", 3)] {
        let chain = chain_line(path, prefix);
        assert!(chain.as_ref().is_some_and(|c| c["schema"] == "event_vision_sdk.input_loss_chain" && c["hops"].as_array().map_or(0, Vec::len) == n),
            "CLI_CONVERT_MUST_KEEP_THE_CHAIN {}: {chain:?}", path.display());
        let chain = chain.unwrap();
        let first = &chain["hops"][0]["ledger"];
        assert!(first["schema"] == "event_vision_sdk.ledger" && first["records"].as_array().unwrap().iter().any(|r| r["cause"] == "TruncatedStream"), "CLI_CHAIN_HOP_MUST_BE_PERSISTED: {first}");
        let last = &chain["hops"][n - 1]["ledger"];
        assert!(n == 1 || last["records"].as_array().unwrap().iter().any(|r| r["stage"] == "Capture" && r["cause"] == "Unknown"), "CLI_CHAIN_LAST_HOP_MUST_DECLARE_THE_UNCERTAINTY {}: {last}", path.display());
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn today_receipt_of_a_declared_uncertain_convert_is_partial_with_the_witness() {
    let dir = std::env::temp_dir().join(format!("event-vision-sdk-receipt-uncertain-{}", std::process::id()));
    let input = raw(&dir);
    let mut bytes = std::fs::read(&input).unwrap();
    bytes.push(0);
    std::fs::write(&input, &bytes).unwrap();
    let (hop1, hop2) = (dir.join("hop1.raw"), dir.join("hop2.raw"));
    let first = Command::new(env!("CARGO_BIN_EXE_event-vision-sdk")).arg("convert").args([input.as_os_str(), hop1.as_os_str()]).args(["--to", "evt3", "--allow-loss"]).output().unwrap();
    assert!(first.status.success(), "{}", String::from_utf8_lossy(&first.stderr));
    let run = Command::new(env!("CARGO_BIN_EXE_event-vision-sdk")).arg("convert").args([hop1.as_os_str(), hop2.as_os_str()]).args(["--to", "evt2", "--receipt"]).output().unwrap();
    let text = String::from_utf8_lossy(&run.stdout).into_owned();
    let lines: Vec<&str> = text.lines().filter(|l| !l.trim().is_empty()).collect();
    assert!(lines.len() == 1 && run.status.code() == Some(1), "CLI_DECLARED_UNCERTAIN_RECEIPT_MUST_EXIT_1_WITH_ONE_RECEIPT: {:?} {text}", run.status);
    let r: serde_json::Value = serde_json::from_str(lines[0]).unwrap();
    assert!(r["status"] == "partial" && r["ok"] == false && r["error"].is_null(), "CLI_DECLARED_UNCERTAIN_RECEIPT_MUST_BE_PARTIAL: {r}");
    let witness = r["coverage"]["omissions"].as_array().unwrap().iter().any(|o| o["stage"] == "Capture" && o["cause"] == "Unknown" && o["requested"] == false);
    assert!(witness && r["explain"].as_str().unwrap().contains("Capture/Unknown"), "CLI_PARTIAL_RECEIPT_MUST_NAME_THE_WITNESS: {r}");
    let proof = &r["outputs"]["proof"];
    assert!(proof["equal"] == true && proof["events_in"] == 2 && proof["events_out"] == 2, "CLI_PARTIAL_RECEIPT_MUST_PROVE_THE_WRITTEN_OUTPUT: {r}");
    let chain = chain_line(&hop2, "% input_loss_ledger ").unwrap();
    let last = &chain["hops"][chain["hops"].as_array().unwrap().len() - 1]["ledger"];
    assert!(last["records"].as_array().unwrap().iter().any(|x| x["stage"] == "Capture" && x["cause"] == "Unknown"), "CLI_PARTIAL_OUTPUT_MUST_KEEP_THE_WITNESS: {chain}");
    std::fs::remove_dir_all(dir).unwrap();
}
