//! Bounded whole-file comparisons. The private workers report through files: library stdout is never JSON.
use std::io::Write;
use std::process::Command;
use std::time::Instant;
use unievent_core::Geometry;
use unievent_stream::{EventBatch, SoaSink};

const HELPER: &str = include_str!("bench_compare.py");

pub(crate) fn run(args: &[String]) -> super::R {
    let (mut file, mut reps, mut python, mut json) = (None, 7usize, None, false);
    let mut seen = std::collections::HashSet::new();
    let mut i = 1;
    while i < args.len() {
        let flag = args[i].as_str();
        if flag.starts_with("--") {
            if !seen.insert(flag) { return Err(super::usage_error(format!("{flag} was supplied more than once"))); }
            match flag {
                "--compare" => {},
                "--json" => json = true,
                "--reps" | "--python" => {
                    i += 1;
                    let value = args.get(i).filter(|s| !s.starts_with("--")).ok_or_else(|| super::usage_error(format!("{flag} needs a value")))?;
                    if flag == "--reps" { reps = value.parse().map_err(|_| super::usage_error("--reps needs a positive integer"))?; }
                    else { python = Some(value.as_str()); }
                }
                _ => return Err(super::usage_error(format!("unknown compare option {flag}"))),
            }
        } else if file.replace(flag).is_some() {
            return Err(super::usage_error("bench --compare needs one file"));
        }
        i += 1;
    }
    if reps == 0 { return Err(super::usage_error("--reps must be greater than zero")); }
    let file = file.ok_or_else(|| super::usage_error("bench --compare needs one file"))?;
    // Validate input before starting any dependency probes or private workers.
    let file = std::fs::canonicalize(file).map_err(|e| format!("{file}: {e}"))?;
    if !file.is_file() { return Err(format!("{}: input is not a file", file.display()).into()); }
    let scratch = tempfile::Builder::new().prefix("event-vision-sdk-compare-").tempdir()?;
    let script = scratch.path().join("compare.py");
    let result = scratch.path().join("report.json");
    std::fs::write(&script, HELPER)?;
    let own = super::own_command()?;
    let interpreter = python.map(std::ffi::OsString::from).unwrap_or_else(|| if super::embedded() { own[0].clone() } else { if cfg!(windows) { "python" } else { "python3" }.into() });
    let output = Command::new(&interpreter).arg("-B").arg(&script).arg("run")
        .arg(&file).arg(reps.to_string()).arg(&result).args(&own)
        .output().map_err(|e| format!("cannot run Python {interpreter:?}: {e}; use --python PATH (no packages are installed)"))?;
    if !output.status.success() {
        return Err(format!("comparison helper failed ({}): {}", output.status, String::from_utf8_lossy(&output.stderr).trim()).into());
    }
    let report: serde_json::Value = serde_json::from_slice(&std::fs::read(&result)?)?;
    if report["schema"] != "event_vision_sdk.bench-compare.v1" || !report["readers"].is_array() {
        return Err("comparison helper returned an invalid report".into());
    }
    if json { println!("{}", serde_json::to_string(&report)?); }
    else {
        println!("file={} reps={reps}; warm whole-file read; imports/startup/digest excluded", file.display());
        println!("{:<16} {:<21} {:>12} {:>11} {:>13} {:>12}  same output", "reader", "status", "events", "median s", "events/s", "peak MiB");
        for row in report["readers"].as_array().unwrap() {
            let time = row["warm_median_s"].as_f64().map(|n| format!("{n:.6}")).unwrap_or_else(|| "-".into());
            let rate = row["events_per_s"].as_f64().map(|n| format!("{n:.0}")).unwrap_or_else(|| "-".into());
            let ram = row["peak_rss_bytes"].as_u64().map(|n| format!("{:.1}", n as f64 / 1048576.0)).unwrap_or_else(|| "unavailable".into());
            let count = row["events"].as_u64().map(|n| n.to_string()).unwrap_or_else(|| "-".into());
            let mut same = row["same_output"].as_str().unwrap_or("-").to_owned();
            if same == "differs" {
                if let Some(index) = row["first_differing_event_index"].as_u64() { same += &format!(" (first differing event index {index})"); }
            }
            println!("{:<16} {:<21} {:>12} {:>11} {:>13} {:>12}  {same}", row["reader"].as_str().unwrap_or("?"), row["status"].as_str().unwrap_or("?"), count, time, rate, ram);
            if let Some(digest) = row["digest"].as_str() { println!("  sha256={digest}"); }
            if row["status"] == "not installed" { println!("  {}", row["pip"].as_str().unwrap_or("")); }
            if let Some(detail) = row["detail"].as_str() { println!("  {detail}"); }
        }
        println!("{}", report["cold"].as_str().unwrap_or(""));
        println!("same output = count + SHA-256 of sorted canonical x,y,p,t records; timestamp origins retained; index is zero-based");
        println!("peak RAM = fresh timing worker high-water RSS including imports and warmup; digest runs separately");
    }
    Ok(())
}

/// Opening the file, decoding every CD event, and materializing the batch all belong in the timed operation.
fn read_whole(path: &str) -> Result<EventBatch, Box<dyn std::error::Error>> {
    match unievent_open::detect(path, None)? {
        unievent_open::Kind::Mcap => {
            let mut batch = EventBatch::new(Geometry::MAX_EVT);
            unievent_open::archive::decode(path, None, unievent_evt::TimeBase::FirstTimeHigh, unievent_open::archive::MEMORY_BUDGET, &mut SoaSink::new(&mut batch))?;
            Ok(batch)
        }
        unievent_open::Kind::Hdf5 => Ok(super::Hdf5Reader::open(path)?.read_all()?.0),
        unievent_open::Kind::Aedat4 => Ok(super::Aedat4Reader::open(path)?.read_all(None)?.0),
        unievent_open::Kind::Dat => Ok(super::DatReader::open(path)?.read_all()?.0),
        unievent_open::Kind::Raw => Ok(super::RawReader::open(path)?.read_all()?.0),
        unievent_open::Kind::Dataset | unievent_open::Kind::Registered => {
            let mut batch = EventBatch::new(Geometry::MAX_EVT);
            unievent_open::decode_all(path, &Default::default(), unievent_evt::TimeBase::FirstTimeHigh, &mut SoaSink::new(&mut batch))?;
            Ok(batch)
        }
    }
}

#[cfg(target_os = "linux")]
fn peak_rss() -> Option<u64> {
    let mut usage = std::mem::MaybeUninit::<libc::rusage>::uninit();
    // getrusage initializes the complete structure on success; Linux reports KiB.
    if unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) } != 0 { return None; }
    Some(unsafe { usage.assume_init() }.ru_maxrss as u64 * 1024)
}
#[cfg(not(target_os = "linux"))]
fn peak_rss() -> Option<u64> { None }

pub(crate) fn worker(args: &[String]) -> super::R {
    if args.len() != 5 { return Err(super::usage_error("private comparison worker needs mode, file, result, export")); }
    let (mode, path, result, export) = (&args[1], &args[2], &args[3], &args[4]);
    if mode != "time" && mode != "verify" { return Err(super::usage_error("invalid private comparison worker mode")); }
    if mode == "time" { drop(read_whole(path)?); }
    let start = Instant::now();
    let batch = read_whole(path)?;
    let elapsed = start.elapsed().as_secs_f64();
    let peak = peak_rss();
    let events = batch.len();
    if mode == "verify" {
        let mut writer = std::io::BufWriter::new(std::fs::OpenOptions::new().write(true).create_new(true).open(export)?);
        for i in 0..events {
            let mut bytes = [0u8; 16];
            bytes[0..2].copy_from_slice(&batch.x()[i].to_le_bytes());
            bytes[2..4].copy_from_slice(&batch.y()[i].to_le_bytes());
            bytes[4..6].copy_from_slice(&(batch.p()[i] as i16).to_le_bytes());
            bytes[8..16].copy_from_slice(&batch.t()[i].to_le_bytes());
            writer.write_all(&bytes)?;
        }
        writer.flush()?;
    }
    std::fs::write(result, serde_json::to_vec(&serde_json::json!({"status": "ok", "events": events, "seconds": elapsed, "peak_rss_bytes": peak}))?)?;
    Ok(())
}
