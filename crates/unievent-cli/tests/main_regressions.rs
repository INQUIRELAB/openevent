//! Regressions exercise the installed CLI entry point and its actual file/output paths.
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use unievent_core::Geometry;
use unievent_evt::{EvtFormat, WordOrder};
use unievent_raw::{write_raw, FormatSpec};
use unievent_stream::EventSlice;

fn run(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_event-vision-sdk")).args(args).output().unwrap()
}
fn text(bytes: &[u8]) -> String { String::from_utf8_lossy(bytes).into_owned() }
fn fixture(label: &str) -> (PathBuf, PathBuf) {
    let dir = std::env::temp_dir().join(format!("event_vision_sdk_main_{}_{label}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("input.raw");
    let geometry = Geometry::new(320, 320);
    let events = EventSlice { x: &[1, 2, 3], y: &[4, 5, 6], t: &[10, 20, 30], p: &[1, 0, 1], geometry };
    write_raw(&file, &FormatSpec { format: EvtFormat::Evt21, geometry: Some(geometry), word_order: WordOrder::Native }, &events, &[]).unwrap();
    (dir, file)
}
fn path(path: &Path) -> &str { path.to_str().unwrap() }

#[test]
fn today_main_option_values_are_usage_errors() {
    let (dir, file) = fixture("options");
    for (command, flag) in [("bench", "--reps"), ("hash", "--seeds"), ("hash", "--sink")] {
        for value in [None, Some("nonsense"), Some("--other")] {
            let mut args = vec![command, path(&file), flag];
            if let Some(value) = value { args.push(value); }
            let out = run(&args);
            assert_eq!(out.status.code(), Some(2), "invalid option must exit 2: {args:?}: {}", text(&out.stderr));
            assert!(text(&out.stderr).contains(flag), "invalid option must name flag: {args:?}");
        }
    }
    for args in [vec!["info", path(&file), "--stream"], vec!["convert", path(&file), "output.raw", "--to"]] {
        let out = run(&args);
        assert_eq!(out.status.code(), Some(2), "missing stream/format value must exit 2: {}", text(&out.stderr));
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn today_main_zero_bench_repetitions_are_refused() {
    let (dir, file) = fixture("zero");
    let out = run(&["bench", path(&file), "--reps", "0"]);
    assert_eq!(out.status.code(), Some(2), "zero repetitions must be a usage error: {}", text(&out.stderr));
    assert!(text(&out.stderr).contains("--reps") && !text(&out.stderr).contains("panicked"));
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn today_main_bench_routing_is_order_independent() {
    let (dir, file) = fixture("routing");
    let before = run(&["bench", "--reps", "3", path(&file)]);
    let after = run(&["bench", path(&file), "--reps", "3"]);
    assert!(before.status.success() && after.status.success() && text(&before.stdout).contains("events=3 reps=3") && text(&after.stdout).contains("events=3 reps=3"), "file bench option order changed routing: {} / {}", text(&before.stderr), text(&after.stderr));
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn today_main_help_and_version_are_explicit() {
    let help = run(&["--help"]);
    let version = run(&["--version"]);
    assert!(help.status.success() && text(&help.stdout).contains("Every file command reads every format the SDK opens") && version.status.success() && text(&version.stdout).contains(env!("CARGO_PKG_VERSION")), "help/version must explain supported input: {} / {}", text(&help.stderr), text(&version.stderr));
}

#[test]
fn today_main_convert_replaces_output_atomically() {
    let (dir, file) = fixture("atomic");
    let sentinel = dir.join("sentinel");
    let output = dir.join("converted.raw");
    std::fs::write(&sentinel, b"existing recording").unwrap();
    let _ = std::fs::remove_file(&output);
    std::fs::hard_link(&sentinel, &output).unwrap();
    let out = run(&["convert", path(&file), path(&output), "--to", "evt3"]);
    assert!(out.status.success(), "convert failed: {}", text(&out.stderr));
    assert_eq!(std::fs::read(&sentinel).unwrap(), b"existing recording", "conversion must replace output without truncating linked existing data");
    let info = run(&["info", path(&output)]);
    assert!(info.status.success() && text(&info.stdout).contains("events=3"), "converted file must decode all events");
    let blocked = dir.join("directory.raw");
    std::fs::create_dir_all(&blocked).unwrap();
    let failure = run(&["convert", path(&file), path(&blocked), "--to", "evt3"]);
    assert!(!failure.status.success(), "rename onto a directory must fail");
    assert!(std::fs::read_dir(&dir).unwrap().all(|e| !e.unwrap().file_name().to_string_lossy().contains(".partial-")), "failed conversion must remove temporary file");
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn today_main_hash_uses_complete_file_ledger() {
    let (dir, file) = fixture("ledger");
    // A partial final word exercises decoder evidence as well as the file EOF record.
    use std::io::Write;
    std::fs::OpenOptions::new().append(true).open(&file).unwrap().write_all(&[1]).unwrap();
    let info = run(&["info", path(&file)]);
    let hash = run(&["hash", path(&file), "--seeds", "2"]);
    assert!(info.status.success() && hash.status.success());
    let info_text = text(&info.stdout);
    let hash_text = text(&hash.stdout);
    let info_ledger = info_text.lines().find_map(|l| l.strip_prefix("ledger=")).unwrap();
    let hash_ledger = hash_text.lines().find_map(|l| l.split_once(" ledger=").map(|(_, j)| j)).unwrap();
    assert_eq!(hash_ledger, info_ledger, "hash and info must report the same loss records and anomalies");
    std::fs::remove_dir_all(dir).unwrap();
}

#[cfg(unix)]
#[test]
fn today_main_broken_stdout_pipe_exits_quietly() {
    let (dir, file) = fixture("pipe");
    let audit = dir.join("buffers.csv");
    std::fs::write(&audit, String::from("k,frame_start_ns,dq_ns,seq\n") + &(0..10).map(|i| format!("0,{},{},{i}\n", i * 240_000, i * 240_000)).collect::<String>()).unwrap();
    let flagged_audit = dir.join("flagged-buffers.csv");
    let mut flagged = String::from("k,frame_start_ns,dq_ns,seq\n");
    let mut fs = 0;
    for i in 0..2000 {
        fs += if (1000..1010).contains(&i) { 961_000 } else { 240_000 };
        flagged += &format!("0,{fs},{fs},{i}\n");
    }
    std::fs::write(&flagged_audit, flagged).unwrap();
    for args in [vec!["info", path(&file)], vec!["hash", path(&file)], vec!["bench", path(&file)], vec!["latency", "audit-buffers", path(&audit)], vec!["latency", "audit-buffers", path(&flagged_audit)], vec!["--help"], vec!["--version"]] {
        let (reader, writer) = std::os::unix::net::UnixStream::pair().unwrap();
        drop(reader);
        let stdout: std::os::fd::OwnedFd = writer.into();
        let out = Command::new(env!("CARGO_BIN_EXE_event-vision-sdk")).args(&args).stdout(Stdio::from(stdout)).output().unwrap();
        assert_eq!((out.status.code(), out.stderr.as_slice()), (Some(0), &[][..]), "closed stdout must quietly exit 0: {args:?}");
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn today_main_file_errors_include_the_failed_path() {
    let (dir, file) = fixture("paths");
    let missing = dir.join("absent.raw");
    for command in ["info", "hash", "bench"] {
        let out = run(&[command, path(&missing)]);
        assert!(out.status.code() == Some(1) && text(&out.stderr).contains(path(&missing)), "file errors must name missing input: {command}: {}", text(&out.stderr));
    }
    let missing_out = dir.join("absent-directory/output.raw");
    for args in [vec!["convert", path(&file), path(&missing_out), "--to", "evt3"], vec!["dump-evcd", path(&file), path(&missing_out)]] {
        let out = run(&args);
        assert!(out.status.code() == Some(1) && text(&out.stderr).contains(path(&missing_out)), "file errors must name failed output: {}", text(&out.stderr));
    }
    // Invalid content must retain input context, too.
    std::fs::write(&missing, b"not a RAW file").unwrap();
    let malformed = run(&["info", path(&missing)]);
    assert!(text(&malformed.stderr).contains(path(&missing)), "malformed input must name its path");
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn today_main_unparsable_numbers_are_usage_errors() {
    let (dir, file) = fixture("numeric");
    let mut failures = Vec::new();
    for (command, flag) in [("bench", "--reps"), ("hash", "--seeds")] {
        let out = run(&[command, path(&file), flag, "nonsense"]);
        if out.status.code() != Some(2) || !text(&out.stderr).contains(flag) {
            failures.push(format!("{command} {flag} nonsense: exit={:?}; stderr={}", out.status.code(), text(&out.stderr)));
        }
    }
    assert!(failures.is_empty(), "unparsable numeric flags were silently accepted: {failures:?}");
    std::fs::remove_dir_all(dir).unwrap();
}
