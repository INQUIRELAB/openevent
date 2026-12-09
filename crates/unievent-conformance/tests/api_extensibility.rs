use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

fn consumer_scratch_name() -> String {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    format!("event-vision-sdk-api-consumer-{}-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed), std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos())
}

#[test]
fn consumer_scratch_folders_differ_within_one_clock_tick() {
    assert_ne!(consumer_scratch_name(), consumer_scratch_name());
}
fn compile(source: &str) -> std::process::Output {
    struct Scratch(PathBuf);
    impl Drop for Scratch { fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.0); } }
    let scratch = Scratch(std::env::temp_dir().join(consumer_scratch_name()));
    std::fs::create_dir_all(scratch.0.join("src")).unwrap();
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).parent().unwrap().to_owned();
    std::fs::write(scratch.0.join("Cargo.toml"), format!("[package]\nname='api-consumer'\nversion='0.0.0'\nedition='2021'\n[workspace]\n[dependencies]\nunievent-clock={{path={:?}}}\nunievent-evidence={{path={:?}}}\nunievent-raw={{path={:?}}}\n", root.join("unievent-clock"),root.join("unievent-evidence"),root.join("unievent-raw"))).unwrap();
    std::fs::write(scratch.0.join("src/main.rs"),source).unwrap();
    std::process::Command::new(std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into())).args(["check","--offline","--quiet"]).arg("--manifest-path").arg(scratch.0.join("Cargo.toml")).arg("--target-dir").arg(scratch.0.join("target")).output().unwrap()
}
#[test]
fn today_cause_requires_a_future_variant_arm() {
    let output = compile(r#"use unievent_evidence::Cause; fn main() { let cause = Cause::Unknown; match cause { Cause::BeforeTimeBase => (),  Cause::ReservedWord => (),  Cause::OutOfGeometry => (),  Cause::InvalidVectorBase => (),  Cause::UnsupportedEventClass => (),  Cause::TruncatedStream => (),  Cause::ReceiverDiscard => (),  Cause::MissingFrameMarker => (),  Cause::MarkerMidFrame => (),  Cause::MarkerUnresolved => (),  Cause::BufferError => (),  Cause::SequenceGap => (),  Cause::FrameGap => (),  Cause::SensorTimeHole => (),  Cause::QueueOverflow => (),  Cause::CorruptPacket => (),  Cause::IntentionalFilter => (),  Cause::OutsideTimeWindow => (),  Cause::Unknown => (),  Cause::SourceError => (),  Cause::WriteError => (),  Cause::InvalidLength => (),  Cause::CoverageGap => (),  Cause::DeclaredStartupGap => (),  Cause::VerifiedEmptyTail => (),  Cause::TimestampRegression => (),  Cause::DroppedColumn => (),  } }"#);
    let error = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success() && error.contains("E0004"), "Cause still allows an exhaustive downstream match: {error}");
}
#[test]
fn today_mapping_requires_a_constructor() {
    let output=compile(r#"use unievent_clock::*; fn main() { let _ = HostMapping { epoch: ClockEpochId(1), tick_hz: 1, offset_ns: 0, skew_ppb: 0, uncertainty_ns: None, provenance: Provenance { basis: Basis::ArrivalOnly, samples: 0 }, valid: (0,1) }; }"#);
    let error=String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success() && error.contains("E0639"), "HostMapping still allows downstream struct literals: {error}");
    let positive=compile(r#"use unievent_clock::*; fn main() { let epoch = ClockEpoch { id:ClockEpochId(1),tick_hz:1,opening:Opening::Start }; let _ = HostMapping::fit(&epoch, &[Sample {tick:0,after_ns:1,before_ns:None}]).unwrap(); }"#);
    assert!(positive.status.success(), "constructor path failed: {}", String::from_utf8_lossy(&positive.stderr));
}
#[test]
fn today_raw_error_requires_a_future_variant_arm() {
    let output=compile(r#"use unievent_raw::RawError; fn main() { let error = RawError::NoFormat; match error { RawError::NoFormat => (), RawError::Io(_) => (), RawError::BadHeader(_) => (), RawError::UnsupportedFormat(_) => (), RawError::Encode(_) => (), RawError::Breaks(_) => () } }"#);
    let error=String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success() && error.contains("E0004"), "RawError still allows an exhaustive downstream match: {error}");
}

/// Public types the API-evolution policy marks `#[non_exhaustive]`: package directory, source file, kind, name and
/// the public path a downstream crate uses. Every enum is probed with a match that names all its variants and has no
/// wildcard arm, every struct with a pattern that names all its fields and has no `..`: each is accepted only when
/// the type is not marked.
const MARKED: &[(&str, &str, &str, &str, &str)] = &[
    ("unievent-aedat", "src/lib.rs", "enum", "AedatError", "unievent_aedat::AedatError"),
    ("unievent-aedat", "src/lib.rs", "struct", "AedatCounters", "unievent_aedat::AedatCounters"),
    ("unievent-aedat", "src/lib.rs", "struct", "StreamInfo", "unievent_aedat::StreamInfo"),
    ("unievent-backend", "src/lib.rs", "enum", "ConfigError", "unievent_backend::ConfigError"),
    ("unievent-backend", "src/harness/process.rs", "enum", "ProcessError", "unievent_backend::harness::ProcessError"),
    ("unievent-backend-replay", "src/lib.rs", "enum", "OpenError", "unievent_backend_replay::OpenError"),
    ("unievent-backend-synthetic", "src/lib.rs", "enum", "SyntheticError", "unievent_backend_synthetic::SyntheticError"),
    ("unievent-capture", "src/csi2.rs", "enum", "ParseError", "unievent_capture::csi2::ParseError"),
    ("unievent-clock", "src/lib.rs", "struct", "HostMapping", "unievent_clock::HostMapping"),
    ("unievent-codec", "src/lib.rs", "enum", "Error", "unievent_codec::Error"),
    ("unievent-evidence", "src/taxonomy.rs", "struct", "DecodeCounters", "unievent_evidence::DecodeCounters"),
    ("unievent-evidence", "src/ledger.rs", "enum", "RestoreError", "unievent_evidence::RestoreError"),
    ("unievent-evt", "src/encode.rs", "enum", "EncodeError", "unievent_evt::encode::EncodeError"),
    ("unievent-filter-k", "src/lib.rs", "enum", "Error", "unievent_filter_k::Error"),
    ("unievent-filter-k", "src/lib.rs", "struct", "Counts", "unievent_filter_k::Counts"),
    ("unievent-profile", "src/lib.rs", "enum", "Error", "unievent_profile::Error"),
    ("unievent-raw", "src/dat.rs", "struct", "DatCounters", "unievent_raw::dat::DatCounters"),
    ("unievent-record", "src/reader.rs", "enum", "ReadError", "unievent_record::ReadError"),
    ("unievent-record", "src/reader.rs", "enum", "Cause", "unievent_record::Cause"),
    ("unievent-record", "src/reader.rs", "struct", "BootLabel", "unievent_record::BootLabel"),
    ("unievent-record", "src/reader.rs", "struct", "Recovery", "unievent_record::Recovery"),
    ("unievent-record", "src/writer.rs", "enum", "OpenError", "unievent_record::OpenError"),
    ("unievent-record", "src/writer.rs", "enum", "RecordError", "unievent_record::RecordError"),
    ("unievent-repr", "src/lib.rs", "enum", "ReprError", "unievent_repr::ReprError"),
    ("unievent-repr", "src/lib.rs", "struct", "ReprReport", "unievent_repr::ReprReport"),
    ("unievent-session", "src/lib.rs", "enum", "RecvError", "unievent_session::RecvError"),
    ("unievent-session", "src/lib.rs", "enum", "Refused", "unievent_session::Refused"),
    ("unievent-session", "src/lib.rs", "struct", "Health", "unievent_session::Health"),
    ("unievent-session", "src/lib.rs", "struct", "LaneHealth", "unievent_session::LaneHealth"),
    ("unievent-session", "src/lib.rs", "struct", "BranchHealth", "unievent_session::BranchHealth"),
    ("unievent-stream", "src/batch.rs", "enum", "BatchError", "unievent_stream::BatchError"),
];

/// The variant names (enum) or public field names (struct) of `name`, read from its declaration.
fn members(source: &str, kind: &str, name: &str) -> Vec<String> {
    let source = source.replace("\r\n", "\n");
    let head = format!("\npub {kind} {name} {{");
    let at = source.find(&head).unwrap_or_else(|| panic!("no declaration of {kind} {name}")) + head.len();
    let line_end = source[at..].find('\n').map_or(source.len(), |n| at + n);
    let ident = |s: &str| s.chars().take_while(|c| c.is_alphanumeric() || *c == '_').collect::<String>();
    let mut out = Vec::new();
    if source[at..line_end].contains('}') {
        // `pub enum Name { A, B }` on one line.
        let inner = &source[at..at + source[at..].find('}').unwrap()];
        out.extend(inner.split(',').map(|p| ident(p.trim())).filter(|n| !n.is_empty()));
    } else {
        for line in source[line_end + 1..].lines() {
            if line == "}" {
                break;
            }
            let Some(rest) = line.strip_prefix("    ") else { continue };
            if kind == "enum" && rest.starts_with(|c: char| c.is_ascii_uppercase()) {
                out.push(ident(rest));
            } else if kind == "struct" && rest.starts_with("pub ") {
                out.push(ident(&rest[4..]));
            }
        }
    }
    assert!(!out.is_empty(), "no members found for {kind} {name}");
    out
}

fn diagnostics(text: &str) -> Vec<(String, usize)> {
    let mut found = Vec::new();
    let mut code = None;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("error[") {
            code = rest.split(']').next().map(str::to_owned);
        } else if let (Some(c), Some(at)) = (&code, ["--> src/main.rs:", "--> src\\main.rs:"].iter().find_map(|p| line.trim_start().strip_prefix(p))) {
            found.push((c.clone(), at.split(':').next().unwrap().parse::<usize>().unwrap()));
            code = None;
        }
    }
    found
}

#[test]
fn compiler_diagnostics_are_read_with_either_path_separator() {
    let unix = "error[E0004]: non-exhaustive patterns\n  --> src/main.rs:1:51\nerror[E0638]: `..` required\n --> src/main.rs:2:52\n";
    let windows = unix.replace("src/main.rs", "src\\main.rs");
    let want = vec![("E0004".to_owned(), 1), ("E0638".to_owned(), 2)];
    assert_eq!((diagnostics(unix), diagnostics(&windows)), (want.clone(), want));
}

#[test]
fn today_marked_public_types_reject_exhaustive_use() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).parent().unwrap().to_owned();
    let mut deps = std::collections::BTreeSet::new();
    let mut source = String::new();
    let mut probes = Vec::new();
    for (dir, file, kind, name, path) in MARKED {
        deps.insert(*dir);
        let text = std::fs::read_to_string(root.join(dir).join(file)).unwrap();
        let list = members(&text, kind, name);
        let line = if *kind == "enum" {
            let arms: Vec<String> = list.iter().map(|v| format!("{path}::{v} {{ .. }}")).collect();
            format!("fn probe_{}(v: {path}) {{ match v {{ {} => {{}} }} }}\n", probes.len(), arms.join(" | "))
        } else {
            let fields: Vec<String> = list.iter().map(|f| format!("{f}: _")).collect();
            format!("fn probe_{}(v: {path}) {{ let {path} {{ {} }} = v; }}\n", probes.len(), fields.join(", "))
        };
        source.push_str(&line);
        probes.push((*name, *path, if *kind == "enum" { "E0004" } else { "E0638" }, probes.len() + 1));
    }
    source.push_str("fn main() {}\n");
    struct Scratch(PathBuf);
    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let scratch = Scratch(std::env::temp_dir().join(format!("event-vision-sdk-marked-consumer-{}", std::process::id())));
    std::fs::create_dir_all(scratch.0.join("src")).unwrap();
    let mut manifest = String::from("[package]\nname='marked-consumer'\nversion='0.0.0'\nedition='2021'\n[workspace]\n[dependencies]\n");
    for dir in &deps {
        manifest.push_str(&format!("{dir}={{path={:?}}}\n", root.join(dir)));
    }
    std::fs::write(scratch.0.join("Cargo.toml"), manifest).unwrap();
    std::fs::copy(root.parent().unwrap().join("Cargo.lock"), scratch.0.join("Cargo.lock")).unwrap();
    std::fs::write(scratch.0.join("src/main.rs"), &source).unwrap();
    let target = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("marked-consumer");
    let output = std::process::Command::new(std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into()))
        .args(["check", "--offline", "--color", "never"])
        .arg("--manifest-path")
        .arg(scratch.0.join("Cargo.toml"))
        .arg("--target-dir")
        .arg(&target)
        .output()
        .unwrap();
    let text = String::from_utf8_lossy(&output.stderr).into_owned();
    let found = diagnostics(&text);
    for (name, path, want, line) in &probes {
        assert!(
            found.iter().any(|(c, l)| c == want && l == line),
            "{path} ({name}) is not #[non_exhaustive]: a downstream crate can name every member without a wildcard\n{text}"
        );
    }
    assert!(found.len() == probes.len(), "expected exactly {} diagnostics, got {found:?}\n{text}", probes.len());
}
