//! Build the separate book crate and compare its offline examples with the current book.
//! CHECKS.toml classifies every Cargo bin. Expected output is never copied from a binary.

use super::{cargo, run_with_deadline, Step};
use cargo_metadata::{Message, MetadataCommand};
use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Checks { example: Vec<Example> }

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Example {
    name: String,
    /// Hardware probes are compiled but never opened by this gate.
    hardware: Option<String>,
    #[serde(default)]
    case: Vec<Case>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Case {
    id: String,
    args: Vec<String>,
    page: String,
    /// Zero-based indices among fenced `text` blocks in page.
    blocks: Vec<usize>,
    #[serde(default)]
    external: bool,
    /// Only excerpts explicitly identified as such by the book may use this.
    #[serde(default)]
    excerpt: bool,
}

pub(super) fn check(ws: &Path, root: Option<&Path>) -> Step { selected(ws, root, None) }

/// The focused regression probes use this same discovery, build, run and comparison path.
/// The public command passes None and must build every bin, including hardware examples.
pub(super) fn selected(ws: &Path, root: Option<&Path>, only: Option<&str>) -> Step {
    let logs = unique_log_root()?;
    selected_in(ws, root, only, &logs)
}

/// Atomically reserve one invocation's logs, including when a process ID is reused.
pub(super) fn unique_log_root() -> Result<PathBuf, String> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    loop {
        let logs = std::env::temp_dir().join(format!("event-vision-sdk-gate-examples-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
        match std::fs::create_dir(&logs) {
            Ok(()) => return Ok(logs),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(format!("example logs {}: {error}", logs.display())),
        }
    }
}

/// A caller that inspects transcripts owns the same reserved root passed to this real check.
pub(super) fn selected_in(ws: &Path, root: Option<&Path>, only: Option<&str>, logs: &Path) -> Step {
    let manifest = ws.join("docs/examples/Cargo.toml");
    let checks_path = ws.join("docs/examples/CHECKS.toml");
    let checks: Checks = toml::from_str(&std::fs::read_to_string(&checks_path).map_err(|e| e.to_string())?)
        .map_err(|e| format!("{}: {e}", checks_path.display()))?;
    let meta = MetadataCommand::new().manifest_path(&manifest).no_deps().exec().map_err(|e| format!("examples metadata: {e}"))?;
    let package = meta.root_package().ok_or("examples metadata has no root package")?;
    let bins: BTreeSet<_> = package.targets.iter().filter(|t| t.is_bin()).map(|t| t.name.as_str()).collect();
    inventory(&checks, &bins)?;
    if only.is_some_and(|name| !bins.contains(name)) { return Err("unknown focused example".into()); }

    std::fs::create_dir_all(logs).map_err(|e| e.to_string())?;
    let exes = build(ws, &manifest, logs, only)?;
    let mut bad = Vec::new();
    let (mut ran, mut external_skipped, mut hardware_skipped) = (0, 0, 0);
    for e in checks.example.iter().filter(|e| only.is_none_or(|n| e.name == n)) {
        if let Some(reason) = &e.hardware {
            hardware_skipped += 1;
            println!("example {} NOT RUN: {reason}; build checked", e.name);
            continue;
        }
        for c in &e.case {
            if c.external && root.is_none() {
                external_skipped += 1;
                println!("example {} NOT RUN: external recording needs --data-root", c.id);
                continue;
            }
            ran += 1;
            let output = logs.join(&c.id);
            let result = (|| -> Result<(), String> {
                std::fs::create_dir_all(output.join("record")).map_err(|e| e.to_string())?;
                let exe = exes.get(&e.name).ok_or_else(|| format!("no executable built for {}", e.name))?;
                let args = c.args.iter().map(|a| a.replace("{out}", &output.to_string_lossy())
                    .replace("{data-root}", &root.unwrap_or(Path::new("/dev/null")).to_string_lossy())).collect::<Vec<_>>();
                let mut cmd = Command::new(exe);
                cmd.args(&args).current_dir(ws).env("EVENT_VISION_SDK_OPENEB_REF", root.unwrap_or(Path::new("/dev/null")));
                let log = output.join("output.log");
                let (code, actual) = run_with_deadline(cmd, &log, Duration::from_secs(120))?;
                if code != Some(0) { return Err(format!("exit {code:?}; {}", log.display())); }
                let expected = expected(ws, c)?;
                std::fs::write(output.join("book.txt"), &expected).map_err(|e| e.to_string())?;
                compare(&e.name, c, &expected, &actual).map_err(|e| format!("{e}; {}", log.display()))
            })();
            match result {
                Ok(()) => println!("example {} PASS: book {} text {:?}{}", c.id, c.page, c.blocks, if c.excerpt { " (excerpt)" } else { "" }),
                Err(err) => { println!("example {} FAIL: {err}", c.id); bad.push(format!("{}: {err}", c.id)); }
            }
        }
    }
    let summary = format!("{} bins classified and built; {ran} transcript cases run, {} failed; {external_skipped} external cases NOT RUN without --data-root; {hardware_skipped} hardware examples NOT RUN; logs {}",
        if only.is_some() { 1 } else { bins.len() }, bad.len(), logs.display());
    if bad.is_empty() { Ok(summary) } else { Err(format!("{summary}\n{}", bad.join("\n"))) }
}

fn inventory(checks: &Checks, bins: &BTreeSet<&str>) -> Result<(), String> {
    let mut registered = BTreeSet::new();
    let mut ids = BTreeSet::new();
    for e in &checks.example {
        if !registered.insert(e.name.as_str()) { return Err(format!("duplicate example classification: {}", e.name)); }
        if !bins.contains(e.name.as_str()) { return Err(format!("classified example is not a Cargo bin: {}", e.name)); }
        if e.hardware.is_some() == !e.case.is_empty() || e.hardware.as_ref().is_some_and(|r| r.trim().is_empty()) {
            return Err(format!("{}: classify as hardware with a reason, or give runnable cases", e.name));
        }
        for c in &e.case {
            if c.id.is_empty() || !c.id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') || !ids.insert(&c.id) {
                return Err(format!("invalid or duplicate example case id: {}", c.id));
            }
            if c.blocks.is_empty() || !c.page.ends_with(".md") || !relative(Path::new(&c.page)) {
                return Err(format!("{}: book page must be relative and text blocks nonempty", c.id));
            }
            if c.external != c.args.iter().any(|a| a.contains("{data-root}")) {
                return Err(format!("{}: external classification must match data-root arguments", c.id));
            }
        }
    }
    let missing: Vec<_> = bins.difference(&registered).copied().collect();
    if !missing.is_empty() { return Err(format!("unclassified example bins: {}; update docs/examples/CHECKS.toml", missing.join(", "))); }
    Ok(())
}

fn relative(p: &Path) -> bool {
    p.components().all(|c| matches!(c, std::path::Component::Normal(_)))
}

fn build(ws: &Path, manifest: &Path, logs: &Path, only: Option<&str>) -> Result<BTreeMap<String, PathBuf>, String> {
    let mut c = cargo(ws, &["build", "--manifest-path"]);
    c.arg(manifest);
    // Certification examples keep real clocks by default; transcript checks inject observations.
    c.args(["--features", "test-seams"]);
    if let Some(name) = only { c.args(["--bin", name]); } else { c.arg("--bins"); }
    // Match the host gate's debug artifacts instead of rebuilding the entire SDK in release mode.
    c.arg("--target-dir").arg(super::target_dir(ws)).arg("--message-format=json");
    let out = c.stdout(Stdio::piped()).stderr(Stdio::piped()).output().map_err(|e| e.to_string())?;
    let log = logs.join("build.log");
    let mut bytes = out.stdout.clone();
    bytes.extend_from_slice(&out.stderr);
    std::fs::write(&log, &bytes).map_err(|e| e.to_string())?;
    let messages = Message::parse_stream(&out.stdout[..]).collect::<Result<Vec<_>, _>>().map_err(|e| e.to_string())?;
    if !out.status.success() {
        let diagnostics = messages.iter().filter_map(|m| match m {
            Message::CompilerMessage(m) if m.message.level == cargo_metadata::diagnostic::DiagnosticLevel::Error => m.message.rendered.clone(),
            _ => None,
        }).collect::<Vec<_>>().join("\n");
        return Err(format!("examples build failed ({}); {}\n{diagnostics}", out.status, log.display()));
    }
    let mut exes = BTreeMap::new();
    for m in messages {
        if let Message::CompilerArtifact(a) = m {
            if a.manifest_path.as_std_path() == manifest && a.target.is_bin() {
                if let Some(exe) = a.executable { exes.insert(a.target.name, exe.into_std_path_buf()); }
            }
        }
    }
    Ok(exes)
}

fn text_blocks(md: &str) -> Vec<String> {
    let (mut fence, mut text, mut block, mut blocks) = (false, false, String::new(), Vec::new());
    for line in md.lines() {
        if !fence && line.starts_with("```") {
            fence = true;
            text = line.trim_end() == "```text";
        } else if fence && line.trim_end() == "```" {
            if text { blocks.push(std::mem::take(&mut block)); }
            fence = false;
            text = false;
        } else if text { block.push_str(line); block.push('\n'); }
    }
    blocks
}

fn expected(ws: &Path, c: &Case) -> Result<String, String> {
    let page = std::fs::read_to_string(ws.join("docs/src").join(&c.page)).map_err(|e| format!("{}: {e}", c.page))?;
    let blocks = text_blocks(&page);
    let mut expected = c.blocks.iter().map(|&i| blocks.get(i).cloned().ok_or_else(|| format!("{}: no text block {i}", c.page)))
        .collect::<Result<Vec<_>, _>>()?.join("\n");
    if expected.is_empty() { return Err("empty book transcript".into()); }
    // The book says this marker stands for its full table printed immediately above.
    if expected.contains("...the 33 rows above...") {
        let rows = page.lines().skip_while(|l| !l.starts_with("| Key |"))
            .skip(2).take_while(|l| l.starts_with("| ")).collect::<Vec<_>>();
        if rows.len() != 33 { return Err(format!("configuration table: expected 33 book rows, got {}", rows.len())); }
        expected = expected.replace("...the 33 rows above...", &rows.join("\n"));
    }
    Ok(expected)
}

fn compare(bin: &str, c: &Case, expected: &str, actual: &str) -> Result<(), String> {
    let expected = normalize(bin, expected)?;
    let actual = normalize(bin, actual)?;
    if c.excerpt {
        if actual.contains(&expected) { return Ok(()); }
        return Err("book excerpt missing from output".into());
    }
    if actual == expected { return Ok(()); }
    let a = actual.lines().collect::<Vec<_>>();
    let e = expected.lines().collect::<Vec<_>>();
    let i = (0..a.len().max(e.len())).find(|&i| a.get(i) != e.get(i)).unwrap_or(0);
    Err(format!("book transcript mismatch at line {}: expected {:?}, actual {:?}", i + 1, e.get(i), a.get(i)))
}

/// Replace only a named field, retaining its prefix and suffix. Malformed fields fail instead of disappearing.
fn number(line: &mut String, prefix: &str, suffix: &str) -> Result<(), String> {
    let Some(start) = line.find(prefix).map(|p| p + prefix.len()) else { return Ok(()); };
    let end = if suffix.is_empty() { line.len() } else { start + line[start..].find(suffix).ok_or_else(|| format!("missing {suffix:?} after {prefix:?}"))? };
    if start == end || !line[start..end].bytes().all(|b| b.is_ascii_digit()) { return Err(format!("non-numeric variable field: {line}")); }
    line.replace_range(start..end, "<number>");
    Ok(())
}

/// Normalizations are deliberately tied to the fields the book identifies as variable; counts and verdicts
/// remain literal. New variability requires a reviewed code change, never a broad wildcard in the registry.
fn normalize(bin: &str, text: &str) -> Result<String, String> {
    if bin == "live_camera_1" {
        let frames = decimal(text, "boot 2 ledger: ", " frames,")?;
        let tail = decimal(text, "  End:       Uncertain(Count { unit: Bytes, lo: 0, hi: Some(", ") })")?;
        let last = decimal(text, "health:      restarts 1, source lost 1, tail Uncertain { last_committed: ", " }")?;
        if !(1..=30).contains(&frames) || frames.checked_mul(8) != Some(tail) || frames.checked_add(36) != Some(last) {
            return Err("timed second boot: stopping extent or committed sequence disagrees with acquired frames".into());
        }
    }
    if bin == "unattended_1" {
        // Three failed boots contribute 62 packets each; the final boot contributes Clock + frames + End.
        // Its seq starts at 190 after three one-seq restart losses. The stop request follows packet 120,
        // so at least 119 frames arrived, and the finite fixture has only 199 frames.
        let frame_line = text.lines().find(|l| l.starts_with("boot 4:") && l.contains(" frames,")).ok_or("no fourth-boot frame report")?;
        let frames = decimal(frame_line, "boot 4: ", " frames,")?;
        let packets = decimal(text, "ledger lane: ", " packets,")?;
        let last = decimal(text, "health: restarts 3, source lost 3, stalls 0, tail Uncertain { last_committed: ", " }")?;
        let viewers = decimal(text, "viewers: ", " connections;")?;
        if !(119..=199).contains(&frames) || frames.checked_add(188) != Some(packets)
            || frames.checked_add(190) != Some(last) || !(1..=600).contains(&viewers) {
            return Err("timed fourth boot: packet total or committed sequence disagrees with acquired frames, or invalid viewer count".into());
        }
    }
    let mut out = Vec::new();
    let mut origins = 0;
    for raw in text.lines() {
        let mut line = raw.to_owned();
        match bin {
            "completion_3" if line.starts_with("declarations:") => {
                let Some(start) = line.find("source:").map(|p| p + 7) else { return Err("declaration has no acquisition id".into()); };
                let end = start + line[start..].find('/').ok_or("acquisition id has no terminator")?;
                if end - start != 16 || !line[start..end].bytes().all(|b| b.is_ascii_hexdigit()) { return Err("malformed acquisition id".into()); }
                line.replace_range(start..end, "<acquisition>");
            }
            "replay_1" if line.starts_with("Freewheel:") || line.starts_with("SensorTime:") => number(&mut line, ", took ", " ms")?,
            "record_1" => {
                if line.starts_with("  refused: needs ") { number(&mut line, ", the disk took ", " MB/s")?; }
                if line.starts_with("  recovered ") { number(&mut line, " records from ", " bytes:")?; }
            }
            "read_archive_2" => {
                if line.starts_with("archive:") { number(&mut line, "archive: ", " bytes,")?; }
                if line.starts_with("  ReadError::Strict ") { number(&mut line, "offset: ", ", what:")?; }
                if line.starts_with("    ") && line.contains("..") {
                    number(&mut line, "    ", "..")?;
                    number(&mut line, "..", "")?;
                }
                if line.starts_with("  ReadError::Budget ") { number(&mut line, "need: ", " }")?; }
            }
            "rust_api_12" if line.starts_with("archive:") => number(&mut line, "archive: ", " bytes,")?,
            "live_camera_1" => {
                if line.starts_with("  config:    Confirmed(1) from seq ") { number(&mut line, " from seq ", "")?; }
                if line.starts_with("boot 2 ledger:") { number(&mut line, "boot 2 ledger: ", " frames,")?; }
                if line.starts_with("  End:       ") && line.contains("Some(") { number(&mut line, "hi: Some(", ") })")?; }
                if line.starts_with("health:") { number(&mut line, "last_committed: ", " }")?; }
            }
            "unattended_1" => {
                if line.starts_with("ledger lane:") { number(&mut line, "ledger lane: ", " packets,")?; }
                if line.starts_with("viewers:") { number(&mut line, "viewers: ", " connections;")?; }
                if line.starts_with("health:") { number(&mut line, "last_committed: ", " }")?; }
                if line.starts_with("boot 4:") && line.contains(" frames,") { number(&mut line, "boot 4: ", " frames,")?; }
            }
            "configuration_2" => {
                if line == "  | " { line.pop(); }
                // The book explicitly abbreviates 29 provenance-origin lines after the first three.
                // Check the exact omitted count and the origin vocabulary, not an arbitrary span of output.
                if line.starts_with("  | \"sensor.bias_fo\" = ") { origins = 29; out.push("  | ...29 more origin lines...".into()); }
                if origins > 0 {
                    let valid = line.strip_prefix("  | \"").and_then(|l| l.split_once("\" = \""))
                        .is_some_and(|(key, value)| !key.is_empty() && ["profile\"", "preset\"", "default\""].contains(&value));
                    if !valid { return Err(format!("malformed omitted origin: {line}")); }
                    origins -= 1;
                    continue;
                }
            }
            _ => {}
        }
        out.push(line);
    }
    if origins != 0 { return Err("incomplete omitted origins".into()); }
    Ok(out.join("\n") + "\n")
}
/// A single relationship-bearing variable field; duplicate or malformed occurrences cannot be normalized.
fn decimal(text: &str, prefix: &str, suffix: &str) -> Result<u64, String> {
    if text.matches(prefix).count() != 1 { return Err(format!("expected exactly one {prefix:?}")); }
    let rest = text.split_once(prefix).ok_or("missing numeric field")?.1;
    let value = rest.split_once(suffix).ok_or("unterminated numeric field")?.0;
    if value.is_empty() || !value.bytes().all(|b| b.is_ascii_digit()) { return Err("malformed numeric field".into()); }
    value.parse().map_err(|e| format!("numeric field: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timed_output_still_requires_matching_accounting() {
        let ws = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
        let checks: Checks = toml::from_str(&std::fs::read_to_string(ws.join("docs/examples/CHECKS.toml")).unwrap()).unwrap();
        for (bin, prefix, suffix) in [
            ("live_camera_1", "  End:       Uncertain(Count { unit: Bytes, lo: 0, hi: Some(", ") })"),
            ("unattended_1", "ledger lane: ", " packets,"),
        ] {
            let case = &checks.example.iter().find(|e| e.name == bin).unwrap().case[0];
            let book = expected(ws, case).unwrap();
            assert!(normalize(bin, &book).is_ok(), "book's accounting must satisfy its own timing relationships");
            let value = decimal(&book, prefix, suffix).unwrap();
            let wrong = book.replacen(&format!("{prefix}{value}{suffix}"), &format!("{prefix}{}{suffix}", value + 1), 1);
            assert!(normalize(bin, &wrong).is_err(), "timing normalization hid a changed accounting claim in {bin}");
        }
    }
}
