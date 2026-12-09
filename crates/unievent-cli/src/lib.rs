//! `event-vision-sdk` command line.
//!
//!   event-vision-sdk info FILE                  header, format, event counts, first/last event, loss ledger (JSON)
//!   (FILE is any recording `unievent_open` detects, by content first and extension second: RAW, DAT, AEDAT4, HDF5/ECF,
//!   MCAP archives, and the dataset readers' AEDAT2/3, ATIS, NumPy, dataset HDF5 layouts, ROS1 bags and ROS2 MCAP/db3;
//!   `--stream NAME` picks the AEDAT4 stream, archive stream id, or dataset array/group/topic; `--format`, `--geometry WxH`,
//!   `--columns`, `--chip`, `--convention`, `--time-unit`, `--timestamp-unit` and `--drop-columns A,B` are the Python `open` options)
//!   event-vision-sdk dump-evcd FILE OUT [--stream NAME]   every CD event as a 16-byte OpenEB EventCD record (x,y,p,pad,t; LE)
//!   event-vision-sdk --help | --version       usage and version (invalid arguments exit 2)
//!   every file command accepts every format; options may precede or follow file names.
//!   event-vision-sdk convert IN OUT [--to FMT]  write any format the registry writes (evt2 | evt21 | evt3 | dat | aedat4 | hdf5 | npy
//!                                       | npz | csv | arrow | plug-ins); FMT defaults to OUT's extension; absolute sensor time kept
//!   event-vision-sdk formats                    every registered reader and writer: name, aliases, extensions, magic
//!   event-vision-sdk bench FILE [--reps N]      decode from RAM, median M ev/s (every event counted, t summed)
//!   event-vision-sdk hash FILE [--seeds N] [--sink each|soa]   n, sums of x/y/p/t and the genx_rs order-sensitive hash,
//!                                       whole file and under N random byte-split chunkings; exit 1 if any differ.
//!                                       --sink soa decodes through the live path (BatchSink: SoaSink, NEON on aarch64)
//!   event-vision-sdk capture --source video:PATH --out FILE   simulate events from a video or image folder through the session
//!   event-vision-sdk capture --secs N --out FILE [--archive FILE --archive-byte-ceiling BPS --archive-frame-ceiling PPS] [live options]   record the camera to a RAW file, decode it live, ledger
//!   event-vision-sdk bench --secs N [live options]                live capture into EventBatch: events/s, CPU %, ledger
//!   live options: --dev /dev/video0  --nbuf 32  --csi2-regs PATH|none  --inject-drop K
//!                 --inject-stall-at K --inject-stall-ms MS   --profile FILE (capture heap: its transport.v4l2_heap)
//!   exact archive: --archive FILE --archive-byte-ceiling BPS --archive-frame-ceiling PPS (all wire bytes/packets)
//!   event-vision-sdk latency calibrate|run|audit-buffers ...   ACT-LED light-to-user-code latency through the same capture
//!                                       path, with its loss ledger and a pre-stated gate (exit 3 on failure); see latency.rs

// All CLI modules inherit this macro. Finish the requested work and its cleanup when stdout closes;
// suppress further output, then treat BrokenPipe as a normal end in main.
macro_rules! println {
    ($($arg:tt)*) => { $crate::stdout_line(format_args!($($arg)*)) };
}

static STDOUT_ERROR: std::sync::OnceLock<std::io::Error> = std::sync::OnceLock::new();

fn stdout_line(args: std::fmt::Arguments<'_>) {
    if receipt::active() { return; }
    if STDOUT_ERROR.get().is_none() {
        if let Err(error) = writeln!(std::io::stdout().lock(), "{args}") { let _ = STDOUT_ERROR.set(error); }
    }
}

pub(crate) fn stdout_is_broken() -> bool {
    STDOUT_ERROR.get().is_some_and(|error| error.kind() == std::io::ErrorKind::BrokenPipe)
}

#[derive(Debug)]
struct ReportedStatus(i32);
impl std::fmt::Display for ReportedStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { write!(f, "exit status {}", self.0) }
}
impl std::error::Error for ReportedStatus {}

/// Return an already reported command status through main so command cleanup always runs.
pub(crate) fn reported_status(code: i32) -> R { Err(Box::new(ReportedStatus(code))) }

fn finish_stdout() -> R {
    match STDOUT_ERROR.get() {
        Some(error) if error.kind() != std::io::ErrorKind::BrokenPipe => Err(std::io::Error::new(error.kind(), error.to_string()).into()),
        _ => Ok(()),
    }
}

use std::io::{BufWriter, Read, Write};
use std::time::Instant;
use unievent_capture::{BatchSink, DEFAULT_CHUNK};
use unievent_core::{Each, Sink};
use unievent_stream::{EventBatch, SoaSink};
use unievent_evidence::DecodeCounters;
use unievent_evt::{AnyDecoder, Decoder, EvtFormat, TimeBase};
use unievent_aedat::Aedat4Reader;
use unievent_hdf5::Hdf5Reader;
use unievent_open::{Kind, Request};
use unievent_raw::dat::DatReader;
use unievent_raw::{write_raw, FormatSpec, RawReader};

type R = Result<(), Box<dyn std::error::Error>>;

#[derive(Debug)]
struct UsageError(String);
impl std::fmt::Display for UsageError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { self.0.fmt(f) }
}
impl std::error::Error for UsageError {}

#[derive(Debug)]
pub(crate) struct DeclaredUncertain(String);
impl std::fmt::Display for DeclaredUncertain {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { self.0.fmt(f) }
}
impl std::error::Error for DeclaredUncertain {}

pub(crate) fn usage_error(message: impl Into<String>) -> Box<dyn std::error::Error> {
    Box::new(UsageError(message.into()))
}

const USAGE: &str = "usage: event-vision-sdk diagnose FILE --out JSON_FILE [--stream NAME] | info FILE [--stream NAME] [--receipt] | dump-evcd FILE OUT [--stream NAME] | convert IN OUT [--to FORMAT] [--allow-loss] [--sim K=V,...] [--receipt] | formats | sources | seal FILE [--window-us N] [--out SEAL] | bench FILE [--reps N] | hash FILE [--seeds N] [--sink each|soa] | capture --source video:PATH[?K=V,...] --out FILE [--sim K=V,...] [--secs N] | capture --source imx636[:SERIAL] --out FILE.raw [--secs N --queue TRANSFERS --report FILE] | setup usb [--dry-run] | doctor usb | capture --source udp://|tcp://|aestream://|ros2-dvs://HOST:PORT --out FILE|- [--format evt21|evt2|evt3 --secs N --reorder N --queue N --report JSON --rss-log FILE --plant-stall-at-secs S --plant-stall-ms MS] | send --to udp://|tcp://HOST:PORT (--file RAW | --synthetic EVENTS [--span-us US]) [--rate EV_PER_S --secs N --loop --queue N --report JSON] | capture --secs N --out FILE [--archive FILE --archive-byte-ceiling BPS --archive-frame-ceiling PPS] [live options: --no-clear] | bench --secs N [live options: --no-clear] | latency calibrate|run|audit-buffers ...";
const HELP: &str = "Every file command reads every format the SDK opens: RAW, DAT, AEDAT4, HDF5/ECF, MCAP archives, AEDAT2/3,\nATIS, NumPy, dataset HDF5 (DSEC, MVSEC, M3ED, Gen1) and ROS1/ROS2. File options: --format F --stream NAME\n--geometry WxH --columns xytp --chip C --convention jaer|raw --time-unit U --timestamp-unit U --drop-columns A,B (CSV/text: drop and declare named
non-event columns). hash splits only RAW byte streams.\nOptions may appear before or after file names. --reps must be positive.\nIN and FILE may also name a finite source: synthetic:, or a plug-in source (`event-vision-sdk sources` lists them).
Live options: --source camera:N|genx320:DEV --dev PATH --nbuf N --csi2-regs PATH|none --i2c PATH|none --receiver-helper\n              --profile FILE --inject-drop K --inject-stall-at K --inject-stall-ms MS\nUse --help for usage or --version for the package version.";

type Options<'a> = Vec<(&'a str, &'a str)>;

const SWITCHES: &[&str] = &["--allow-loss"];

fn file_arguments<'a>(args: &'a [String], allowed: &[&str]) -> Result<(Vec<&'a str>, Options<'a>), Box<dyn std::error::Error>> {
    let (mut files, mut options) = (Vec::new(), Vec::new());
    let mut i = 1;
    while i < args.len() {
        let arg = args[i].as_str();
        if arg.starts_with("--") {
            if !allowed.contains(&arg) { return Err(usage_error(format!("unknown option {arg}"))); }
            if SWITCHES.contains(&arg) {
                if options.iter().any(|(flag, _)| *flag == arg) { return Err(usage_error(format!("{arg} was supplied more than once"))); }
                options.push((arg, ""));
                i += 1;
                continue;
            }
            let value = args.get(i + 1).filter(|v| !v.starts_with("--")).ok_or_else(|| usage_error(format!("{arg} needs a value")))?;
            if options.iter().any(|(flag, _)| *flag == arg) { return Err(usage_error(format!("{arg} was supplied more than once"))); }
            options.push((arg, value.as_str()));
            i += 2;
        } else {
            files.push(arg);
            i += 1;
        }
    }
    Ok((files, options))
}

fn option<'a>(options: &Options<'a>, flag: &str) -> Option<&'a str> {
    options.iter().find_map(|(k, v)| (*k == flag).then_some(*v))
}

fn number<T: std::str::FromStr>(options: &Options<'_>, flag: &str, default: T) -> Result<T, Box<dyn std::error::Error>> {
    match option(options, flag) {
        Some(v) => v.parse().map_err(|_| usage_error(format!("{flag} needs a nonnegative integer, got {v}"))),
        None => Ok(default),
    }
}

fn run(args: &[String]) -> R {
    let (with_receipt, kept) = receipt::wanted(args);
    let args = kept.as_slice();
    if with_receipt {
        let tool = if args.first().is_some_and(|a| a == "convert") { "convert" } else { "inspect" };
        return receipt::wrap(tool, args, || {
            if !matches!(args.first().map(String::as_str), Some("info" | "convert")) { return Err(usage_error("--receipt applies to info and convert")); }
            command(args, true)
        });
    }
    command(args, false)
}

fn command(args: &[String], with_receipt: bool) -> R {
    if args.first().is_some_and(|s| s == "__bench-compare-worker") { return bench_compare::worker(args); }
    if args == ["--help"] || (args.len() == 2 && args[1] == "--help") {
        println!("{USAGE}\n{HELP}\nbench --compare FILE [--reps N] [--json] [--python PATH]\n  Whole-file read, installed Python readers, count and order-independent SHA-256 comparison; installs nothing.");
        return Ok(());
    }
    if args == ["--version"] {
        println!("event-vision-sdk {}", env!("CARGO_PKG_VERSION"));
        return Ok(());
    }
    let command = args.first().map(String::as_str).ok_or_else(|| usage_error(USAGE))?;
    if command == "bench" && args.iter().any(|a| a == "--compare") { return bench_compare::run(args); }
    if command == "capture" && args.windows(2).any(|w| w[0] == "--source" && w[1].starts_with("video:")) { return video::capture(args); }
    #[cfg(target_os = "linux")]
    if live_detect::wants(args) { return live_detect::run(args); }
    if imx636::wants(args) { return imx636::capture(args); }
    if usb_setup::wants(args) { return usb_setup::run(args); }
    #[cfg(target_os = "linux")]
    if netcap::wants(args) { return netcap::run(args); }
    if command == "capture" || (command == "bench" && args.iter().any(|a| a == "--secs")) { return live::run(args); }
    if command == "latency" { return latency::run(args); }
    if command == "sources" {
        if args.len() != 1 { return Err(usage_error("sources takes no arguments")); }
        return sources();
    }
    if command == "formats" {
        if args.len() != 1 { return Err(usage_error("formats takes no arguments")); }
        return formats();
    }
    if command == "seal" { return seal(args); }
    let (arity, own): (usize, &[&str]) = match command {
        "info" => (1, &[]),
        "diagnose" => (1, &["--out"]),
        "dump-evcd" => (2, &[]),
        "convert" => (2, &["--to", "--allow-loss", "--sim"]),
        "hash" => (1, &["--seeds", "--sink"]),
        "bench" => (1, &["--reps"]),
        "experiment" => return Err(usage_error("experiment is part of the Python package; run: pip install \"event-vision-sdk[train]\"")),
        _ => return Err(usage_error(USAGE)),
    };
    let allowed: Vec<&str> = own.iter().chain(OPEN_FLAGS).copied().collect();
    let (files, options) = file_arguments(args, &allowed)?;
    if files.len() != arity { return Err(usage_error(format!("{command} needs {arity} file argument(s); {USAGE}"))); }
    let req = request(&options)?;
    let result = match command {
        "info" if with_receipt => receipt::info(files[0], &req),
        "info" => info(files[0], &req),
        "diagnose" => diagnose::run(files[0], option(&options, "--out").ok_or_else(|| usage_error("diagnose needs --out JSON_FILE"))?, &req),
        "dump-evcd" => dump(files[0], files[1], &req),
        "convert" if unievent_backend_video::is_video_input(files[0]) => video::convert(files[0], files[1], option(&options, "--to"), option(&options, "--sim")),
        "convert" => {
            if option(&options, "--sim").is_some() { return Err(usage_error("--sim applies to a video or image-folder input")); }
            let to = option(&options, "--to");
            if !matches!(to, Some("evt2" | "evt21" | "evt3")) {
                unievent_open::registry::writer_for(to, files[1]).map_err(|e| usage_error(format!("--to needs a writer name: {e}")))?;
            }
            let t0 = Instant::now();
            let done = convert(files[0], files[1], to, &req, option(&options, "--allow-loss").is_some());
            if with_receipt { receipt::phase("convert", t0); }
            if with_receipt { receipt::convert(files[0], files[1], to, &req, done) } else { done }
        }
        "hash" => {
            let seeds = number(&options, "--seeds", 8u64)?;
            let soa = match option(&options, "--sink").unwrap_or("each") {
                "each" => false,
                "soa" => true,
                _ => return Err(usage_error("--sink needs each or soa")),
            };
            hash(files[0], seeds, soa, &req)
        }
        "bench" => {
            let reps = number(&options, "--reps", 7usize)?;
            if reps == 0 { return Err(usage_error("--reps must be greater than zero")); }
            bench(files[0], reps, &req)
        }
        _ => unreachable!(),
    };
    file_context(&files, result)
}

const OPEN_FLAGS: &[&str] = &["--stream", "--format", "--geometry", "--columns", "--chip", "--convention", "--time-unit", "--timestamp-unit", "--drop-columns"];

fn request(options: &Options<'_>) -> Result<Request, Box<dyn std::error::Error>> {
    let text = |flag: &str| option(options, flag).map(str::to_string);
    let geometry = option(options, "--geometry").map(|g| g.split_once('x').and_then(|(w, h)| Some((w.parse().ok()?, h.parse().ok()?)))
        .ok_or_else(|| usage_error(format!("--geometry needs WIDTHxHEIGHT, got {g}")))).transpose()?;
    Ok(Request { format: text("--format"), stream: text("--stream"), geometry, columns: text("--columns"), chip: text("--chip"), convention: text("--convention"),
        time_unit: text("--time-unit"), timestamp_unit: text("--timestamp-unit"),
        drop_columns: option(options, "--drop-columns").map(drop_names).transpose()?, ..Request::default() })
}

fn drop_names(list: &str) -> Result<Vec<String>, Box<dyn std::error::Error>> {
    let names: Vec<String> = list.split(',').map(|n| n.trim().to_string()).collect();
    if names.iter().any(String::is_empty) {
        return Err(usage_error(format!("--drop-columns needs comma-separated column names; {list:?} holds an empty one")));
    }
    Ok(names)
}

fn kind(path: &str, req: &Request) -> Result<Kind, Box<dyn std::error::Error>> {
    let kind = unievent_open::detect(path, req.format.as_deref())?;
    if !kind.takes_dataset_options() && req.dataset_only() {
        return Err(usage_error("--geometry, --columns, --chip, --convention, --time-unit and --timestamp-unit apply to dataset readers"));
    }
    if req.stream.is_some() && !kind.has_streams() {
        return Err(usage_error(format!("--stream selects a stream of an AEDAT4, MCAP or dataset file; a {} file holds one", kind.name())));
    }
    Ok(kind)
}

fn native_raw(path: &str, req: &Request) -> Result<bool, Box<dyn std::error::Error>> {
    Ok(kind(path, req)? == Kind::Raw)
}

fn declares_breaks(path: &str) -> Result<bool, Box<dyn std::error::Error>> {
    let header = unievent_raw::RawHeader::read(&mut std::io::BufReader::new(std::fs::File::open(path)?))?;
    Ok(header.get(unievent_raw::BREAKS_KEY).is_some())
}

fn seal(args: &[String]) -> R {
    let (files, options) = file_arguments(args, &["--window-us", "--out"])?;
    if files.len() != 1 { return Err(usage_error("seal needs 1 file argument: seal FILE [--window-us N] [--out SEAL]")); }
    let window_us = number(&options, "--window-us", unievent_open::cert::WINDOW_US)?;
    if window_us == 0 { return Err(usage_error("--window-us must be greater than zero")); }
    let out = option(&options, "--out").map_or_else(|| unievent_open::cert::seal_path(files[0]), str::to_string);
    let s = unievent_open::cert::seal_file(files[0], window_us).map_err(|e| format!("{}: {e}", files[0]))?;
    std::fs::write(&out, format!("{}
", s.to_json()))?;
    let events: u64 = s.windows.iter().map(|w| w.count).sum();
    println!("{}", serde_json::json!({"seal": out, "window_us": window_us, "t0": s.t0, "windows": s.windows.len(), "events": events}));
    Ok(())
}

fn file_context(paths: &[&str], result: R) -> R {
    result.map_err(|e| format!("{}: {e}", paths.join(" -> ")).into())
}

static OWN_COMMAND: std::sync::OnceLock<Vec<std::ffi::OsString>> = std::sync::OnceLock::new();

pub(crate) fn own_command() -> std::io::Result<Vec<std::ffi::OsString>> {
    match OWN_COMMAND.get() {
        Some(command) => Ok(command.clone()),
        None => Ok(vec![std::env::current_exe()?.into_os_string()]),
    }
}

pub(crate) fn embedded() -> bool {
    OWN_COMMAND.get().is_some()
}

pub fn cli_main(args: &[String], own: Option<Vec<std::ffi::OsString>>) -> i32 {
    if let Some(own) = own { let _ = OWN_COMMAND.set(own); }
    if let Err(e) = run(args).and_then(|()| finish_stdout()) {
        if let Some(status) = e.downcast_ref::<ReportedStatus>() {
            return if stdout_is_broken() { 0 } else { status.0 };
        }
        let code = if e.downcast_ref::<UsageError>().is_some() { 2 } else { 1 };
        eprintln!("error: {e}");
        return code;
    }
    0
}

mod archive;
mod bench_compare;
mod imx636;
mod usb_setup;
mod receipt;
mod video;
mod diagnose;

fn info(path: &str, req: &Request) -> R {
    let stream = req.stream.as_deref();
    match kind(path, req)? {
        Kind::Mcap => return archive::info(path, stream),
        Kind::Dat => return info_dat(path),
        Kind::Aedat4 => return info_aedat4(path, stream),
        Kind::Hdf5 => return info_hdf5(path),
        Kind::Dataset | Kind::Registered => return info_dataset(path, req),
        Kind::Raw => {}
    }
    let mut rd = RawReader::open(path)?;
    let (mut n, mut on, mut trig) = (0u64, 0u64, 0u64);
    let (mut first, mut last) = (None, None);
    struct S<'a> {
        n: &'a mut u64,
        on: &'a mut u64,
        trig: &'a mut u64,
        first: &'a mut Option<(i64, u16, u16, u8)>,
        last: &'a mut Option<(i64, u16, u16, u8)>,
    }
    impl unievent_core::Sink for S<'_> {
        fn cd_vector(&mut self, x0: u16, y: u16, p: u8, t: i64, mut m: u32) {
            while m != 0 {
                let x = x0 + m.trailing_zeros() as u16;
                m &= m - 1;
                *self.n += 1;
                *self.on += p as u64;
                if self.first.is_none() {
                    *self.first = Some((t, x, y, p));
                }
                *self.last = Some((t, x, y, p));
            }
        }
        fn trigger(&mut self, _: i64, _: u8, _: bool) {
            *self.trig += 1;
        }
        fn others(&mut self, _: i64, _: u16, _: u32) {}
        fn clock_epoch(&mut self, _: unievent_core::ClockEpoch, _: i64) {}
        fn flush(&mut self) {}
    }
    let t0 = Instant::now();
    rd.decode_all(&mut S { n: &mut n, on: &mut on, trig: &mut trig, first: &mut first, last: &mut last })?;
    let wall = t0.elapsed().as_secs_f64();
    println!("file={path}");
    for (k, v) in &rd.header.fields {
        println!("header.{k}={v}");
    }
    println!("format={:?} geometry={:?} word_order={:?}", rd.spec.format, rd.spec.geometry, rd.spec.word_order);
    println!("header_bytes={} payload_bytes={}", rd.header.header_bytes, rd.payload_bytes_read());
    println!("events={n} on_events={on} triggers={trig} time_shift_us={:?}", rd.decoder.time_shift());
    println!("first_txyp={first:?} last_txyp={last:?}");
    println!("decode_wall_s={wall:.3} ev_per_s={:.0}", n as f64 / wall);
    let (l, end) = (rd.ledger(), "a file cut on a word boundary leaves no trace in its bytes, so its end stands as Io/Unknown");
    let lost = l.events_lost();
    println!("lost_lo={} lost_hi={} ({end})", lost.lo(), lost.hi().map_or("unbounded".into(), |h| h.to_string()));
    println!("ledger={}", l.to_json());
    Ok(())
}

fn same_file(a: &str, b: &str) -> bool {
    unievent_backend::same_file(std::path::Path::new(a), std::path::Path::new(b))
}

/// Refuses an output that is the input; the output is written beside its final name and renamed into place only
/// after a complete write, so a failed run never leaves a truncated file under `out`.
fn guarded_output(input: &str, out: &str) -> Result<String, Box<dyn std::error::Error>> {
    if same_file(input, out) {
        return Err(format!("output {out} is the input file {input}: refusing to overwrite it").into());
    }
    Ok(format!("{out}.partial-{}", std::process::id()))
}

/// Windows FlushFileBuffers requires a write-capable handle; preserve the completed contents when reopening.
fn output_for_sync(path: impl AsRef<std::path::Path>) -> std::io::Result<std::fs::File> {
    std::fs::OpenOptions::new().write(true).open(path)
}

/// Owns a reserved sibling name until its complete contents can replace the destination.
struct TemporaryOutput(String);
impl TemporaryOutput {
    fn new(input: &str, out: &str) -> Result<Self, Box<dyn std::error::Error>> {
        let tmp = guarded_output(input, out)?;
        std::fs::OpenOptions::new().write(true).create_new(true).open(&tmp)?;
        Ok(Self(tmp))
    }
    fn commit(self, out: &str) -> R {
        output_for_sync(&self.0)?.sync_all()?;
        std::fs::rename(&self.0, out)?;
        Ok(())
    }
}
impl Drop for TemporaryOutput {
    fn drop(&mut self) { let _ = std::fs::remove_file(&self.0); }
}

fn dump(path: &str, out: &str, req: &Request) -> R {
    guarded_output(path, out)?;
    let destination = std::path::Path::new(out);
    let parent = destination.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(std::path::Path::new("."));
    let mut tmp = tempfile::Builder::new().prefix(".event-vision-sdk-dump-").tempfile_in(parent)?;
    let r = dump_to(path, tmp.as_file_mut(), req);
    match r {
        Ok(n_ledger) => {
            tmp.as_file().sync_all()?;
            tmp.persist(out).map_err(|e| e.error)?;
            println!("events={} out={out} ledger={}", n_ledger.0, n_ledger.1);
            Ok(())
        }
        Err(e) => {
            Err(e)
        }
    }
}

fn dump_to(path: &str, out: &mut std::fs::File, req: &Request) -> Result<(u64, String), Box<dyn std::error::Error>> {
    let mut w = BufWriter::with_capacity(1 << 20, out);
    let mut err = None;
    let mut n = 0u64;
    let mut sink = Each(|x: u16, y: u16, p: u8, t: i64| {
        let mut b = [0u8; 16];
        b[0..2].copy_from_slice(&x.to_le_bytes());
        b[2..4].copy_from_slice(&y.to_le_bytes());
        b[4..6].copy_from_slice(&(p as i16).to_le_bytes());
        b[8..16].copy_from_slice(&t.to_le_bytes());
        if err.is_none() {
            if let Err(e) = w.write_all(&b) {
                err = Some(e);
            }
        }
        n += 1;
    });
    kind(path, req)?;
    let ledger = unievent_open::decode_all(path, req, TimeBase::FirstTimeHigh, &mut sink)?.ledger;
    drop(sink);
    if let Some(e) = err {
        return Err(e.into());
    }
    w.flush()?;
    Ok((n, ledger.to_json()))
}

fn info_hdf5(path: &str) -> R {
    let mut rd = Hdf5Reader::open(path)?;
    let (mut n, mut on) = (0u64, 0u64);
    let (mut first, mut last) = (None, None);
    let t0 = Instant::now();
    rd.decode_all(&mut Each(|x: u16, y: u16, p: u8, t: i64| {
        n += 1;
        on += (p == 1) as u64;
        if first.is_none() {
            first = Some((t, x, y, p));
        }
        last = Some((t, x, y, p));
    }))?;
    let wall = t0.elapsed().as_secs_f64();
    println!("file={path}");
    for (k, v) in &rd.attrs {
        println!("attr.{k}={v}");
    }
    println!("format=Hdf5/ECF geometry={:?} declared_events={} chunks={} chunk_elems={}", rd.geometry, rd.len(), rd.dataset.chunks.len(), rd.dataset.chunk_elems);
    println!("events={n} on_events={on}");
    println!("first_txyp={first:?} last_txyp={last:?}");
    println!("decode_wall_s={wall:.3} ev_per_s={:.0}", n as f64 / wall);
    println!("ledger={}", rd.ledger().to_json());
    Ok(())
}

fn info_aedat4(path: &str, stream: Option<&str>) -> R {
    let mut rd = Aedat4Reader::open(path)?;
    let (mut n, mut on) = (0u64, 0u64);
    let (mut first, mut last) = (None, None);
    let t0 = Instant::now();
    rd.decode_all(stream, &mut Each(|x: u16, y: u16, p: u8, t: i64| {
        n += 1;
        on += (p == 1) as u64;
        if first.is_none() {
            first = Some((t, x, y, p));
        }
        last = Some((t, x, y, p));
    }))?;
    let wall = t0.elapsed().as_secs_f64();
    println!("file={path}");
    println!("format=Aedat4 compression={:?} data_table_position={} file_bytes={} packets_in_file={}", rd.compression, rd.data_table_position, rd.file_size, rd.packets.len());
    for s in &rd.streams {
        println!("stream {} name={} type={} size={:?} source={}", s.id, s.name, s.type_id, s.size, s.source);
    }
    println!("events={n} on_events={on} packets_decoded={}", rd.counters.packets);
    println!("first_txyp={first:?} last_txyp={last:?}");
    println!("decode_wall_s={wall:.3} ev_per_s={:.0}", n as f64 / wall);
    println!("ledger={}", rd.ledger().to_json());
    Ok(())
}

fn info_dat(path: &str) -> R {
    let mut rd = DatReader::open(path)?;
    let (mut n, mut on) = (0u64, 0u64);
    let (mut first, mut last) = (None, None);
    let t0 = Instant::now();
    rd.decode_all(&mut Each(|x: u16, y: u16, p: u8, t: i64| {
        n += 1;
        on += (p == 1) as u64;
        if first.is_none() {
            first = Some((t, x, y, p));
        }
        last = Some((t, x, y, p));
    }))?;
    let wall = t0.elapsed().as_secs_f64();
    println!("file={path}");
    for (k, v) in &rd.header.fields {
        println!("header.{k}={v}");
    }
    println!("format=Dat kind={:?} geometry={:?}", rd.kind, rd.geometry);
    println!("header_bytes={} payload_bytes={}", rd.header.header_bytes, rd.payload_bytes_read());
    println!("events={n} on_events={on} records={}", rd.counters.records);
    println!("first_txyp={first:?} last_txyp={last:?}");
    println!("decode_wall_s={wall:.3} ev_per_s={:.0}", n as f64 / wall);
    println!("ledger={}", rd.ledger().to_json());
    Ok(())
}

#[derive(Default)]
struct Tally {
    n: u64,
    on: u64,
    first: Option<(i64, u16, u16, u8)>,
    last: Option<(i64, u16, u16, u8)>,
}

impl Sink for Tally {
    fn cd(&mut self, x: u16, y: u16, p: u8, t: i64) {
        self.n += 1;
        self.on += (p == 1) as u64;
        if self.first.is_none() {
            self.first = Some((t, x, y, p));
        }
        self.last = Some((t, x, y, p));
    }
    fn cd_vector(&mut self, x0: u16, y: u16, p: u8, t: i64, mut m: u32) {
        while m != 0 {
            self.cd(x0 + m.trailing_zeros() as u16, y, p, t);
            m &= m - 1;
        }
    }
    fn trigger(&mut self, _: i64, _: u8, _: bool) {}
    fn others(&mut self, _: i64, _: u16, _: u32) {}
    fn clock_epoch(&mut self, _: unievent_core::ClockEpoch, _: i64) {}
    fn flush(&mut self) {}
}

fn info_dataset(path: &str, req: &Request) -> R {
    let mut tally = Tally::default();
    let t0 = Instant::now();
    let opened = unievent_open::decode_all(path, req, TimeBase::FirstTimeHigh, &mut tally)?;
    let wall = t0.elapsed().as_secs_f64();
    println!("file={path}");
    for (k, v) in &opened.header {
        println!("header.{k}={v}");
    }
    println!("format={} geometry={:?} time_unit={}", opened.format, opened.geometry, opened.time_unit);
    println!("events={} on_events={}", tally.n, tally.on);
    println!("first_txyp={:?} last_txyp={:?}", tally.first, tally.last);
    println!("decode_wall_s={wall:.3} ev_per_s={:.0}", tally.n as f64 / wall);
    println!("ledger={}", opened.ledger.to_json());
    Ok(())
}

#[derive(Default)]
struct Columns {
    x: Vec<u16>,
    y: Vec<u16>,
    p: Vec<u8>,
    t: Vec<i64>,
    triggers: u64,
    others: u64,
}

impl Sink for Columns {
    fn cd(&mut self, x: u16, y: u16, p: u8, t: i64) {
        self.x.push(x);
        self.y.push(y);
        self.p.push(p);
        self.t.push(t);
    }
    fn cd_vector(&mut self, x0: u16, y: u16, p: u8, t: i64, mut m: u32) {
        while m != 0 {
            self.cd(x0 + m.trailing_zeros() as u16, y, p, t);
            m &= m - 1;
        }
    }
    fn cd_columns(&mut self, x: &[u16], y: &[u16], p: &[u8], t: &[i64]) {
        self.x.extend_from_slice(x);
        self.y.extend_from_slice(y);
        self.p.extend_from_slice(p);
        self.t.extend_from_slice(t);
    }
    fn trigger(&mut self, _: i64, _: u8, _: bool) { self.triggers += 1; }
    fn others(&mut self, _: i64, _: u16, _: u32) { self.others += 1; }
    fn clock_epoch(&mut self, _: unievent_core::ClockEpoch, _: i64) {}
    fn flush(&mut self) {}
}

fn dropped_records(cols: &Columns, ledger: &mut unievent_evidence::LossLedger, writer: &str, allow_loss: bool) -> R {
    use unievent_core::count::{Count, Unit};
    let n = cols.triggers + cols.others;
    if n == 0 {
        return Ok(());
    }
    if !allow_loss {
        return Err(format!("the input holds {} trigger and {} other non-CD records that a {writer} file cannot hold; pass --allow-loss to convert without them, counted in input_loss_ledger", cols.triggers, cols.others).into());
    }
    ledger.record(unievent_evidence::Stage::Io, unievent_evidence::Cause::UnsupportedEventClass, 0, 0, Count::exact(Unit::Events, n), None);
    println!("dropped_triggers={} dropped_others={}", cols.triggers, cols.others);
    Ok(())
}

/// The `input_loss_ledger` chain the output keeps: the input's own chain, then this conversion's ledger when it
/// records loss or extends a chain. A declared Capture/Unknown is kept, not refused.
fn loss_header(ledger: &unievent_evidence::LossLedger, upstream: Option<&str>, allow_loss: bool) -> Result<Option<String>, Box<dyn std::error::Error>> {
    if unievent_open::loss_chain::damaged(ledger) && !allow_loss {
        return Err(format!("the input's loss ledger records lost or damaged data ({}); a converted file would look whole. Pass --allow-loss to convert it anyway, with that ledger kept in the output header as input_loss_ledger", ledger.to_json()).into());
    }
    Ok(unievent_open::loss_chain::extend(upstream, Some(ledger))?)
}

fn declared_uncertain(ledger: &unievent_evidence::LossLedger) -> R {
    if !unievent_open::loss_chain::declares_uncertain(ledger) {
        return Ok(());
    }
    Err(Box::new(DeclaredUncertain(format!("the input declares that its capture cannot be proven complete (witness: Capture/Unknown); the output was written and keeps that witness as the last entry of input_loss_ledger; ledger={}", ledger.to_json()))))
}

fn convert_events(input: &str, out: &str, format: EvtFormat, req: &Request, allow_loss: bool) -> R {
    let mut cols = Columns::default();
    let mut opened = unievent_open::decode_all(input, req, TimeBase::Absolute, &mut cols)?;
    if opened.time_unit != "us" {
        return Err("EVT files hold microseconds; this recording was opened with nanosecond times".into());
    }
    dropped_records(&cols, &mut opened.ledger, format.header_name(), allow_loss)?;
    let (w, h) = opened.geometry.unwrap_or_else(|| (cols.x.iter().max().map_or(1, |&v| v.saturating_add(1)), cols.y.iter().max().map_or(1, |&v| v.saturating_add(1))));
    let geometry = unievent_core::Geometry::new(w, h);
    let batch = EventBatch::from_columns(cols.x, cols.y, cols.t, cols.p, geometry).map_err(|e| format!("{e:?}"))?;
    let spec = FormatSpec { format, geometry: Some(geometry), word_order: Default::default() };
    let loss = loss_header(&opened.ledger, unievent_open::loss_chain::find(&opened.header), allow_loss)?;
    let tmp = TemporaryOutput::new(input, out)?;
    let events = batch.as_slice();
    let bytes = write_raw(&tmp.0, &spec, &events, &header_fields(input, &loss))?;
    tmp.commit(out)?;
    println!("events={} payload_bytes={bytes} bytes_per_event={:.3} ledger={}", batch.len(), bytes as f64 / batch.len().max(1) as f64, opened.ledger.to_json());
    declared_uncertain(&opened.ledger)
}

fn header_fields<'a>(input: &'a str, loss: &'a Option<String>) -> Vec<(&'a str, &'a str)> {
    std::iter::once(("converted_from", input)).chain(loss.as_deref().map(|l| ("input_loss_ledger", l))).collect()
}

fn sources() -> R {
    for s in unievent_open::sources::sources() {
        let state = match &s.available { Ok(()) => "available".to_string(), Err(why) => format!("unavailable: {why}") };
        println!("{:<10} {:<6} {:<26} {} | {} | e.g. {} | {}", format!("{}:", s.scheme), if s.live { "live" } else { "finite" }, s.origin, s.description, state, s.example, s.aliases.join(","));
    }
    Ok(())
}

fn formats() -> R {
    for e in unievent_open::registry::readers() {
        let f = &e.format;
        let magic: Vec<String> = f.magic.iter().filter(|m| !m.is_empty()).map(|m| m.iter().map(|b| if b.is_ascii_graphic() { (*b as char).to_string() } else { format!("\\x{b:02x}") }).collect()).collect();
        println!("read  {:<12} {:<10} aliases={} extensions={} magic={} {}", f.name, e.kind.name(), f.aliases.join(","), f.extensions.join(","), magic.join(","), f.description);
    }
    for e in unievent_open::registry::writers() {
        let f = &e.format;
        println!("write {:<12} aliases={} extensions={} ledger={} {}", f.name, f.aliases.join(","), f.extensions.join(","), if e.writer.carries_header() { "kept" } else { "no-room" }, f.description);
    }
    Ok(())
}

fn convert_any(input: &str, out: &str, writer: &unievent_open::registry::WriterEntry, req: &Request, allow_loss: bool) -> R {
    let mut cols = Columns::default();
    let mut opened = unievent_open::decode_all(input, req, TimeBase::Absolute, &mut cols)?;
    if opened.time_unit != "us" {
        return Err(format!("{} files are written from microseconds; this recording was opened with nanosecond times", writer.format.name).into());
    }
    dropped_records(&cols, &mut opened.ledger, &writer.format.name, allow_loss)?;
    let (w, h) = opened.geometry.unwrap_or_else(|| (cols.x.iter().max().map_or(1, |&v| v.saturating_add(1)), cols.y.iter().max().map_or(1, |&v| v.saturating_add(1))));
    let geometry = unievent_core::Geometry::new(w, h);
    let loss = loss_header(&opened.ledger, unievent_open::loss_chain::find(&opened.header), allow_loss)?;
    if loss.is_some() && !writer.writer.carries_header() {
        return Err(format!("the input's loss ledger records lost or damaged data and a {} file has no room to keep it; write npz or another format that keeps input_loss_ledger", writer.format.name).into());
    }
    let header: Vec<(String, String)> = header_fields(input, &loss).into_iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
    let tmp = TemporaryOutput::new(input, out)?;
    let events = unievent_stream::EventSlice { x: &cols.x, y: &cols.y, t: &cols.t, p: &cols.p, geometry };
    let bytes = writer.writer.write(&tmp.0, &events, &header)?;
    tmp.commit(out)?;
    let n = cols.t.len();
    println!("events={n} payload_bytes={bytes} bytes_per_event={:.3} ledger={}", bytes as f64 / n.max(1) as f64, opened.ledger.to_json());
    declared_uncertain(&opened.ledger)
}

fn convert(input: &str, out: &str, to: Option<&str>, req: &Request, allow_loss: bool) -> R {
    let format = match to {
        Some("evt2") => EvtFormat::Evt2,
        Some("evt21") => EvtFormat::Evt21,
        Some("evt3") => EvtFormat::Evt3,
        _ => {
            let writer = unievent_open::registry::writer_for(to, out)?;
            return convert_any(input, out, &writer, req, allow_loss);
        }
    };
    if !native_raw(input, req)? {
        return convert_events(input, out, format, req, allow_loss);
    }
    let mut rd = RawReader::open_with(input, TimeBase::Absolute)?;
    let mut batch = EventBatch::new(rd.geometry());
    rd.decode_all(&mut SoaSink::new(&mut batch))?;
    let spec = FormatSpec { format, geometry: Some(rd.geometry()), word_order: Default::default() };
    let loss = loss_header(&rd.ledger(), unievent_open::loss_chain::find(&rd.header.fields), allow_loss)?;
    let tmp = TemporaryOutput::new(input, out)?;
    let bytes = write_raw(&tmp.0, &spec, &batch.as_slice(), &header_fields(input, &loss))?;
    tmp.commit(out)?;
    println!("events={} payload_bytes={bytes} bytes_per_event={:.3} ledger={}", batch.len(), bytes as f64 / batch.len().max(1) as f64, rd.ledger().to_json());
    declared_uncertain(&rd.ledger())
}

fn bench_opened(path: &str, reps: usize, req: &Request) -> R {
    let mut rates = Vec::new();
    let (mut events, mut format) = (0, String::new());
    for _ in 0..reps {
        let mut tally = Tally::default();
        let t0 = Instant::now();
        format = unievent_open::decode_all(path, req, TimeBase::FirstTimeHigh, &mut tally)?.format;
        let dt = t0.elapsed().as_secs_f64();
        events = tally.n;
        rates.push(tally.n as f64 / dt / 1e6);
    }
    rates.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!("file={path} format={format} events={events} reps={reps} median_Mev_s={:.1} min={:.1} max={:.1} (whole-file open and decode)", rates[reps / 2], rates[0], rates[reps - 1]);
    Ok(())
}

fn bench(path: &str, reps: usize, req: &Request) -> R {
    if !native_raw(path, req)? || declares_breaks(path)? {
        return bench_opened(path, reps, req);
    }
    let mut f = std::fs::File::open(path)?;
    let mut all = Vec::new();
    f.read_to_end(&mut all)?;
    let rd = RawReader::new(&all[..], TimeBase::FirstTimeHigh)?;
    let payload = &all[rd.header.header_bytes as usize..];
    let mut rates = Vec::new();
    let mut events = 0;
    for _ in 0..reps {
        let (n, dt) = match AnyDecoder::new(rd.spec.format, rd.spec.geometry, rd.spec.word_order, TimeBase::FirstTimeHigh) {
            AnyDecoder::Evt2(d) => bench_once(d, payload),
            AnyDecoder::Evt21(d) => bench_once(d, payload),
            AnyDecoder::Evt3(d) => bench_once(d, payload),
        };
        events = n;
        rates.push(n as f64 / dt / 1e6);
    }
    rates.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!("file={path} format={:?} events={events} reps={reps} median_Mev_s={:.1} min={:.1} max={:.1}", rd.spec.format, rates[reps / 2], rates[0], rates[reps - 1]);
    Ok(())
}

/// One timed decode of `payload` in 1 MiB slices: events and seconds. Same per-event work as the OpenEB reference
/// harness (count every event, sum its timestamp). Out of line and compiled once per decoder type, so each format's
/// hot loop has its own function and code elsewhere in the CLI cannot move its layout.
#[inline(never)]
fn bench_once<D: Decoder>(mut d: D, payload: &[u8]) -> (u64, f64) {
    let (mut n, mut tsum) = (0u64, 0i64);
    let mut s = Each(|_x: u16, _y: u16, _p: u8, t: i64| {
        n += 1;
        tsum = tsum.wrapping_add(t);
    });
    let t0 = Instant::now();
    for c in payload.chunks(1 << 20) {
        d.decode(c, &mut s);
    }
    d.finish(&mut s);
    let dt = t0.elapsed().as_secs_f64();
    drop(s);
    std::hint::black_box(tsum);
    (n, dt)
}

/// n, wrapping sums of x, y, p, t, and genx_rs_bench's order-sensitive `equiv` hash of every CD event.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
struct Fingerprint {
    n: u64,
    sx: u64,
    sy: u64,
    sp: u64,
    st: u64,
    h: u64,
}

impl Fingerprint {
    #[inline]
    fn add(&mut self, x: u16, y: u16, p: u8, t: i64) {
        self.n += 1;
        self.sx = self.sx.wrapping_add(x as u64);
        self.sy = self.sy.wrapping_add(y as u64);
        self.sp = self.sp.wrapping_add(p as u64);
        self.st = self.st.wrapping_add(t as u64);
        let v = (x as u64) | (y as u64) << 16 | (p as u64) << 32;
        self.h = (self.h ^ v).wrapping_mul(0x100_0000_01B3).rotate_left(5) ^ (t as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
}

impl Sink for Fingerprint {
    #[inline]
    fn cd_vector(&mut self, x0: u16, y: u16, p: u8, t: i64, mut mask: u32) {
        while mask != 0 {
            let x = x0 + mask.trailing_zeros() as u16;
            mask &= mask - 1;
            self.add(x, y, p, t);
        }
    }
    fn trigger(&mut self, _: i64, _: u8, _: bool) {}
    fn others(&mut self, _: i64, _: u16, _: u32) {}
    fn clock_epoch(&mut self, _: unievent_core::ClockEpoch, _: i64) {}
    fn flush(&mut self) {}
}

/// Forwards to the live sink and counts words with more than 4 events (SoaSink's table path, NEON on aarch64).
struct CountDense<S>(S, u64);

impl<S: Sink> Sink for CountDense<S> {
    #[inline(always)]
    fn cd_vector(&mut self, x0: u16, y: u16, p: u8, t: i64, mask: u32) {
        self.1 += (mask.count_ones() > 4) as u64;
        self.0.cd_vector(x0, y, p, t, mask)
    }
    #[inline(always)]
    fn flush(&mut self) {
        self.0.flush()
    }
    fn trigger(&mut self, t: i64, id: u8, value: bool) {
        self.0.trigger(t, id, value)
    }
    fn others(&mut self, t: i64, subtype: u16, payload: u32) {
        self.0.others(t, subtype, payload)
    }
    fn clock_epoch(&mut self, epoch: unievent_core::ClockEpoch, t: i64) {
        self.0.clock_epoch(epoch, t)
    }
}

/// Decodes `chunks` with `d` into a fingerprint. `soa` takes the live capture path (BatchSink in DEFAULT_CHUNK
/// batches, folded column by column) instead of the bit loop. Returns the dense-word count (0 for the bit loop).
fn fingerprint<'a>(mut d: AnyDecoder, chunks: impl Iterator<Item = &'a [u8]>, soa: bool) -> (Fingerprint, DecodeCounters, u64) {
    let mut f = Fingerprint::default();
    let mut dense = 0;
    if soa {
        let mut s = CountDense(
            BatchSink::new(DEFAULT_CHUNK, |b: &EventBatch| {
                for i in 0..b.len() {
                    f.add(b.x()[i], b.y()[i], b.p()[i], b.t()[i]);
                }
            }),
            0,
        );
        for c in chunks {
            d.decode(c, &mut s);
        }
        d.finish(&mut s);
        s.flush();
        dense = s.1;
    } else {
        for c in chunks {
            d.decode(c, &mut f);
        }
        d.finish(&mut f);
    }
    (f, *d.counters(), dense)
}

fn hash_opened(path: &str, req: &Request) -> R {
    let mut whole = Fingerprint::default();
    let opened = unievent_open::decode_all(path, req, TimeBase::FirstTimeHigh, &mut whole)?;
    println!("file={path} format={} arch={}", opened.format, std::env::consts::ARCH);
    println!("sums n={} sum_x={} sum_y={} sum_p={} sum_t={}", whole.n, whole.sx, whole.sy, whole.sp, whole.st);
    println!("whole hash={:016x} ledger={}", whole.h, opened.ledger.to_json());
    println!("split runs=0 (byte-split decoding applies to RAW byte streams)");
    Ok(())
}

fn hash(path: &str, seeds: u64, soa: bool, req: &Request) -> R {
    if !native_raw(path, req)? || declares_breaks(path)? {
        return hash_opened(path, req);
    }
    let all = std::fs::read(path)?;
    let mut rd = RawReader::open_with(path, TimeBase::FirstTimeHigh)?;
    let payload = &all[rd.header.header_bytes as usize..];
    // Decode the whole file through the same reader as info, preserving its EOF and sensor-hole evidence.
    let mut whole = Fingerprint::default();
    let dense = if soa {
        let mut sink = CountDense(BatchSink::new(DEFAULT_CHUNK, |b: &EventBatch| {
            for i in 0..b.len() { whole.add(b.x()[i], b.y()[i], b.p()[i], b.t()[i]); }
        }), 0);
        rd.decode_all(&mut sink)?;
        sink.flush();
        sink.1
    } else {
        rd.decode_all(&mut whole)?;
        0
    };
    let new_dec = || AnyDecoder::new(rd.spec.format, rd.spec.geometry, rd.spec.word_order, TimeBase::FirstTimeHigh);
    let whole_counters = *rd.decoder.counters();
    let ledger = rd.ledger();
    println!("file={path} format={:?} payload_bytes={} sink={} arch={}", rd.spec.format, payload.len(), if soa { "soa" } else { "each" }, std::env::consts::ARCH);
    if soa {
        println!("soa_dense_words={dense} (words with more than 4 events: SoaSink table path, NEON on aarch64)");
    }
    println!("sums n={} sum_x={} sum_y={} sum_p={} sum_t={}", whole.n, whole.sx, whole.sy, whole.sp, whole.st);
    println!("whole hash={:016x} ledger={}", whole.h, ledger.to_json());
    if rd.spec.format == EvtFormat::Evt21 {
        println!("time_high_jumps={} time_high_jump_us={} (TIME_HIGH steps past 64 us: holes in sensor time)", whole_counters.time_high_jumps, whole_counters.time_high_jump_us);
    }
    let mut bad = 0;
    // Seed 0 replays genx_rs_bench's chunk sequence (xorshift from 12345, 1 B .. 2 MiB). Odd seeds: 1..=64 B
    // chunks (splits inside nearly every word); even seeds: 1 B .. 64 KiB.
    for seed in 0..seeds {
        let (mut s, max) = match seed {
            0 => (12345u64, 2usize << 20),
            k if k % 2 == 1 => (0x9E37_79B9_7F4A_7C15 ^ k, 64),
            k => (0xD1B5_4A32_D192_ED03 ^ k, 1 << 16),
        };
        let (mut rest, mut calls) = (payload, 0u64);
        let chunks = std::iter::from_fn(|| {
            if rest.is_empty() {
                return None;
            }
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let (c, r) = rest.split_at((1 + (s % max as u64) as usize).min(rest.len()));
            rest = r;
            calls += 1;
            Some(c)
        });
        let (f, counters, _) = fingerprint(new_dec(), chunks, soa);
        let same = f == whole && counters == whole_counters;
        bad += !same as u32;
        println!("split seed={seed} max_chunk={max} calls={calls} n={} hash={:016x} {}", f.n, f.h, if same { "IDENTICAL" } else { "DIFFERENT" });
    }
    if bad > 0 {
        return Err(format!("{bad} split runs differ from the whole-file decode").into());
    }
    Ok(())
}

mod latency;
mod live;
#[cfg(target_os = "linux")]
mod live_detect;
mod replay;
#[cfg(target_os = "linux")]
mod netcap;

#[cfg(test)]
mod callback_tests {
    #[test]
    fn today_marks_only_live_callback() {
        use unievent_core::Sink;
        use crate::live::{count_batch, finish_sink};
        let (mut n, mut first, mut last) = (0, None, 0);
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut sink = unievent_capture::BatchSink::new(16, |b: &unievent_stream::EventBatch| count_batch(b, &mut n, &mut first, &mut last));
            sink.trigger(25, 1, true);
            sink.flush();
            sink.cd_vector(1, 1, 1, 30, 1);
            sink.flush();
            sink.others(40, 0, 9);
            finish_sink(sink);
        }));
        assert!(outcome.is_ok() && (n, first, last) == (1, Some(30), 30), "marks-only live callback must preserve CD totals and timestamps: {outcome:?}, {n}, {first:?}, {last}");
    }

}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn today_conversion_sync_handle_is_writable() {
        let path = std::env::temp_dir().join(format!("event_vision_sdk_conversion_sync_{}.tmp", std::process::id()));
        std::fs::write(&path, b"payload").unwrap();
        let mut file = output_for_sync(&path).unwrap();
        let write_result = file.write_all(b"P");
        let sync_result = if write_result.is_ok() { file.sync_all() } else { Ok(()) };
        drop(file);
        std::fs::remove_file(&path).unwrap();
        assert!(write_result.is_ok(), "conversion sync handle must permit writes for Windows FlushFileBuffers: {write_result:?}");
        assert!(sync_result.is_ok(), "conversion sync handle must permit sync_all: {sync_result:?}");
    }

    #[test]
    fn hash_and_bench_refuse_a_raw_whose_breaks_sidecar_is_missing() {
        let dir = std::env::temp_dir().join(format!("event_vision_sdk_cli_breaks_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let raw = dir.join("drop.raw");
        let mut file = b"% evt 3.0\n% format EVT3;height=720;width=1280\n% event_vision_sdk_breaks sidecar\n% end\n".to_vec();
        file.extend([0x8001u16, 0x0005, 0x2010, 0x2011, 0x2012, 0x8002, 0x0006, 0x2013].iter().flat_map(|w| w.to_le_bytes()));
        std::fs::write(&raw, &file).unwrap();
        let _ = STDOUT_ERROR.set(std::io::Error::from(std::io::ErrorKind::BrokenPipe));
        let path = raw.to_str().unwrap();
        let (h, b) = (hash(path, 0, false, &Request::default()).is_err(), bench(path, 1, &Request::default()).is_err());
        std::fs::remove_dir_all(dir).unwrap();
        assert!(h, "CLI_HASH_MUST_REFUSE_A_MISSING_BREAKS_SIDECAR");
        assert!(b, "CLI_BENCH_MUST_REFUSE_A_MISSING_BREAKS_SIDECAR");
    }
}

#[cfg(all(test, unix))]
mod temp_security {
    use super::*;
    #[test]
    fn today_dump_does_not_follow_a_planted_temporary_symlink() {
        let dir = std::env::temp_dir().join(format!("event-vision-sdk-temp-security-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let input = dir.join("in.raw");
        let output = dir.join("out.evcd");
        let body = b"% evt 3.0\n% format EVT3;width=4;height=4\n% end\n\x00\x80\x00\x00\x00\x28";
        std::fs::write(&input, body).unwrap();
        let planted = format!("{}.partial-{}", output.display(), std::process::id());
        std::os::unix::fs::symlink(&input, &planted).unwrap();
        // The CLI's direct stdout writer bypasses libtest's capture and splits its status line.
        // Suppress only announcements; the complete dump/write/rename path still runs.
        let _ = STDOUT_ERROR.set(std::io::Error::from(std::io::ErrorKind::BrokenPipe));
        let result = dump(input.to_str().unwrap(), output.to_str().unwrap(), &Request::default());
        assert_eq!(std::fs::read(&input).unwrap(), body, "dump followed the planted symlink and truncated its input");
        assert!(result.is_ok(), "{result:?}");
        assert_eq!(std::fs::read(&output).unwrap().len(), 16);
        assert!(std::fs::symlink_metadata(&planted).unwrap().is_symlink());
        std::fs::remove_dir_all(dir).unwrap();
    }
}
