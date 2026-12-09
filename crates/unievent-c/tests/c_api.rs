use sha2::{Digest, Sha256};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use unievent_evt::TimeBase;
use unievent_stream::EventBatch;

const FIXTURES: [&str; 23] = [
    "data/200_jets_at_200hz.raw", "data/80_balls.raw", "data/hand_spinner.raw", "data/laser.raw", "data/pedestrians.raw", "data/sparklers.raw",
    "data_extra/spinner.dat", "out_extra/dat/sparklers_cd.dat", "out_extra/dat/200_jets_at_200hz_cd.dat", "out_extra/dat/sparklers_trigger.dat",
    "data_extra/aedat4/sample_data.aedat4", "data_extra/aedat4/test-minimal.aedat4", "data_extra/aedat4/py_sample_data.aedat4",
    "data_extra/aedat4/sparklers_LZ4.aedat4", "data_extra/aedat4/sparklers_ZSTD.aedat4", "data_extra/aedat4/sparklers_LZ4_unclosed.aedat4",
    "data_extra/hdf5/sparklers.hdf5", "data_extra/hdf5/200_jets_at_200hz.hdf5", "data_extra/hdf5/80_balls.hdf5", "data_extra/hdf5/hand_spinner.hdf5",
    "data_extra/hdf5_synth/random_100k.hdf5", "data_extra/hdf5_synth/gaps_50k.hdf5", "data_extra/hdf5_synth/tiny_1.hdf5",
];

fn crate_dir() -> &'static Path { Path::new(env!("CARGO_MANIFEST_DIR")) }

fn scratch(name: &str) -> PathBuf {
    let d = Path::new(env!("CARGO_TARGET_TMPDIR")).join("unievent-c").join(name);
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[cfg(unix)]
use std::os::unix::fs::symlink;

#[cfg(not(unix))]
fn symlink(from: &Path, to: &Path) -> std::io::Result<()> {
    std::fs::copy(from, to).map(|_| ())
}

fn lib_dir() -> PathBuf {
    static DIR: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();
    DIR.get_or_init(link_lib_dir).clone()
}

const LIB: &str = if cfg!(windows) { "event_vision_sdk.dll" } else if cfg!(target_os = "macos") { "libevent_vision_sdk.dylib" } else { "libevent_vision_sdk.so" };
const IMPORT_LIB: &str = "libevent_vision_sdk.dll.a";
const MSVC_IMPORT_LIB: &str = "event_vision_sdk.dll.lib";

fn link_lib_dir() -> PathBuf {
    let exe = std::env::current_exe().unwrap();
    let near = |d: &Path| -> Vec<PathBuf> {
        let nested = std::fs::read_dir(d).into_iter().flatten().flatten().map(|e| e.path().join("out").join(LIB));
        [d.join(LIB), d.join("deps").join(LIB)].into_iter().chain(nested).filter(|p| p.exists()).collect()
    };
    let newest = |v: Vec<PathBuf>| v.into_iter().max_by_key(|p| p.metadata().and_then(|m| m.modified()).ok());
    let lib = exe.ancestors().skip(1).take(6).find_map(|d| newest(near(d)))
        .unwrap_or_else(|| panic!("{LIB} not found near {}: cargo test builds the cdylib with the test", exe.display()));
    let dir = scratch("lib");
    if cfg!(target_os = "linux") {
        let soname = dir.join(format!("{LIB}.{}", event_vision_sdk::UE_ABI_VERSION));
        let _ = std::fs::remove_file(&soname);
        symlink(&lib, &soname).unwrap();
    }
    let _ = std::fs::remove_file(dir.join(LIB));
    symlink(&lib, &dir.join(LIB)).unwrap();
    if cfg!(windows) {
        for (found, linked) in [(IMPORT_LIB, IMPORT_LIB), (MSVC_IMPORT_LIB, "event_vision_sdk.lib")] {
            if let Some(import) = lib.parent().map(|p| p.join(found)).filter(|p| p.exists()) {
                let _ = std::fs::remove_file(dir.join(linked));
                std::fs::copy(import, dir.join(linked)).unwrap();
            }
        }
        let path = std::env::var_os("PATH").unwrap_or_default();
        let joined = std::env::join_paths(std::iter::once(dir.clone()).chain(std::env::split_paths(&path))).unwrap();
        #[allow(unused_unsafe)]
        unsafe { std::env::set_var("PATH", joined) };
    }
    dir
}

fn build(compiler: &str, std: &str, sources: &[PathBuf], out: &Path, extra: &[&str]) {
    let lib = lib_dir();
    let mut c = Command::new(compiler);
    c.arg(format!("-std={std}")).args(["-Wall", "-Wextra", "-Werror", "-O1", "-g"]).args(extra).arg("-I").arg(crate_dir().join("include")).args(sources)
        .arg("-L").arg(&lib).arg("-levent_vision_sdk").arg("-o").arg(out);
    if !cfg!(windows) { c.arg(format!("-Wl,-rpath,{}", lib.display())); }
    let o = c.output().unwrap_or_else(|e| panic!("{compiler}: {e}"));
    assert!(o.status.success(), "C_BUILD_MUST_BE_WARNING_FREE: {compiler} -std={std}: {}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr));
}

fn run(exe: &Path, args: &[&Path]) -> Output {
    Command::new(exe).args(args).stdin(Stdio::null()).output().unwrap()
}

fn small_fixture() -> PathBuf { crate_dir().join("../../apps/studio/tests/fixtures/hand_wave2_6chunks.raw") }

fn reference(path: &Path) -> (EventBatch, String) {
    let mut b = EventBatch::new(unievent_core::Geometry::MAX_EVT);
    let opened = unievent_open::read_into(path.to_str().unwrap(), &unievent_open::Request::default(), TimeBase::FirstTimeHigh, &mut b).unwrap();
    (b, opened.ledger.to_json())
}

fn polarity(b: &EventBatch) -> (u64, u64) {
    let on = b.p().iter().filter(|&&p| p != 0).count() as u64;
    (on, b.len() as u64 - on)
}

#[test]
fn header_is_cbindgen_output() {
    let config = cbindgen::Config::from_file(crate_dir().join("cbindgen.toml")).unwrap();
    let mut fresh = Vec::new();
    cbindgen::Builder::new().with_src(crate_dir().join("src/lib.rs")).with_config(config).generate().expect("cbindgen").write(&mut fresh);
    let committed = std::fs::read(crate_dir().join("include/event_vision_sdk.h")).unwrap();
    let copy = scratch("header").join("event_vision_sdk.h");
    std::fs::write(&copy, &fresh).unwrap();
    assert!(fresh == committed, "HEADER_MUST_MATCH_CBINDGEN: include/event_vision_sdk.h differs from cbindgen's output, written to {}", copy.display());
}

#[test]
#[cfg_attr(not(target_os = "linux"), ignore = "the SONAME is an ELF field read with readelf")]
fn soname_carries_the_abi_number() {
    let lib = lib_dir().join(LIB);
    let o = Command::new("readelf").arg("-d").arg(&lib).output().unwrap();
    let text = String::from_utf8_lossy(&o.stdout);
    let want = format!("[libevent_vision_sdk.so.{}]", event_vision_sdk::ue_abi_version());
    assert!(text.lines().any(|l| l.contains("(SONAME)") && l.contains(&want)), "SONAME_MUST_CARRY_ABI: {text}");
    let version = unsafe { std::ffi::CStr::from_ptr(event_vision_sdk::ue_version()) }.to_str().unwrap();
    assert_eq!(version, env!("CARGO_PKG_VERSION"));
}

#[test]
#[cfg_attr(not(target_os = "linux"), ignore = "the installed prefix uses install.sh, pkg-config and ldd on an ELF library")]
fn installed_prefix_builds_and_runs_the_example() {
    let dir = scratch("install");
    let prefix = dir.join("prefix");
    let _ = std::fs::remove_dir_all(&prefix);
    let o = Command::new("sh").arg(crate_dir().join("install.sh")).arg(&prefix).arg(lib_dir().join(LIB)).output().unwrap();
    assert!(o.status.success(), "INSTALL_MUST_SUCCEED: {}", String::from_utf8_lossy(&o.stderr));
    let soname = format!("libevent_vision_sdk.so.{}", event_vision_sdk::ue_abi_version());
    let linked = std::fs::read_link(prefix.join("lib/libevent_vision_sdk.so")).map(|p| p.to_string_lossy().into_owned()).unwrap_or_default();
    let o = Command::new("pkg-config").args(["--cflags", "--libs", "event_vision_sdk"]).env("PKG_CONFIG_PATH", prefix.join("lib/pkgconfig")).output().expect("pkg-config");
    assert!(o.status.success(), "PKG_CONFIG_MUST_RESOLVE: {}", String::from_utf8_lossy(&o.stderr));
    let flags: Vec<String> = String::from_utf8_lossy(&o.stdout).split_whitespace().map(String::from).collect();
    let exe = dir.join("polarity");
    let o = Command::new("gcc").args(["-std=c11", "-Wall", "-Wextra", "-Werror"]).arg(crate_dir().join("examples/polarity.c")).args(&flags).arg("-o").arg(&exe).output().unwrap();
    assert!(o.status.success(), "PKG_CONFIG_MUST_RESOLVE: {flags:?}: {}", String::from_utf8_lossy(&o.stderr));
    let ldd = Command::new("ldd").arg(&exe).env("LD_LIBRARY_PATH", prefix.join("lib")).output().unwrap();
    let ldd = String::from_utf8_lossy(&ldd.stdout).into_owned();
    let out = dir.join("out.npz");
    let run = Command::new(&exe).arg(small_fixture()).arg(&out).env("LD_LIBRARY_PATH", prefix.join("lib")).stdin(Stdio::null()).output().unwrap();
    let text = String::from_utf8_lossy(&run.stdout);
    let from_prefix = ldd.lines().any(|l| l.contains(&soname) && l.contains(prefix.join("lib").join(&soname).to_str().unwrap()));
    assert!(prefix.join("lib").join(&soname).is_file() && linked == soname && prefix.join("include/event_vision_sdk.h").is_file() && from_prefix && run.status.success() && text.contains("open handles: 0
"),
        "INSTALLED_PREFIX_MUST_SERVE_A_CONSUMER: link {linked:?}, ldd {ldd}, run {:?} {text}", run.status);
    println!("{ldd}{text}");
}

#[test]
#[cfg_attr(not(unix), ignore = "abi_roundtrip.c includes sys/mman.h")]
fn round_one_consumer_is_refused_without_overread() {
    let dir = scratch("abi1");
    let exe = dir.join("abi_roundtrip");
    build("gcc", "c11", &[crate_dir().join("tests/c/abi_roundtrip.c")], &exe, &["-I", crate_dir().join("tests/c/abi1").to_str().unwrap()]);
    let fixture = small_fixture();
    let outs: Vec<(Option<i32>, String)> = [vec![fixture.as_path()], vec![fixture.as_path(), Path::new("raw")]].iter().map(|args| {
        let o = Command::new(&exe).args(args).stdin(Stdio::null()).output().unwrap();
        (o.status.code(), String::from_utf8_lossy(&o.stdout).into_owned())
    }).collect();
    let want = format!("header ABI 1, library ABI {}\nue_open -1\n", event_vision_sdk::UE_ABI_VERSION);
    assert!(event_vision_sdk::UE_ABI_VERSION != 1 && outs.iter().all(|(c, t)| *c == Some(0) && *t == want), "ROUND_ONE_OPTIONS_MUST_NOT_BE_OVERREAD: {outs:?}");
}

#[test]
fn examples_build_warning_free_and_agree_with_rust() {
    let (b, _) = reference(&small_fixture());
    let (on, off) = polarity(&b);
    let dir = scratch("examples");
    for (compiler, std, src) in [("gcc", "c11", "polarity.c"), ("clang", "c11", "polarity.c"), ("g++", "c++17", "polarity.cpp"), ("clang++", "c++17", "polarity.cpp")] {
        let exe = dir.join(format!("polarity-{compiler}{}", std::env::consts::EXE_SUFFIX));
        build(compiler, std, &[crate_dir().join("examples").join(src)], &exe, &[]);
        let out = dir.join(format!("out-{compiler}.npz"));
        let o = run(&exe, &[&small_fixture(), &out]);
        let text = String::from_utf8_lossy(&o.stdout).replace("\r\n", "\n");
        assert!(o.status.success(), "C_EXAMPLE_MUST_RUN: {compiler}: {}", String::from_utf8_lossy(&o.stderr));
        assert!(text.contains(&format!("on={on} off={off} events={}", on + off)), "C_EXAMPLE_COUNTS_MUST_MATCH_RUST: {compiler}: {text}");
        assert!(text.contains("open handles: 0\n"), "C_EXAMPLE_MUST_CLOSE_EVERY_HANDLE: {compiler}: {text}");
        let (back, _) = reference(&out);
        assert_eq!((back.t(), back.x(), back.y(), back.p()), (b.t(), b.x(), b.y(), b.p()), "C_EXAMPLE_WRITE_MUST_ROUND_TRIP: {compiler}");
    }
}

#[test]
fn misuse_returns_error_codes() {
    let dir = scratch("misuse");
    let exe = dir.join(format!("misuse{}", std::env::consts::EXE_SUFFIX));
    build("gcc", "c11", &[crate_dir().join("tests/c/misuse.c")], &exe, &[]);
    let o = run(&exe, &[&small_fixture()]);
    let out = format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr));
    assert!(o.status.success(), "C_MISUSE_MUST_RETURN_HANDLE_ERROR: {:?} {out}", o.status);
}

#[test]
fn memory_open_matches_path_open() {
    let bytes = std::fs::read(small_fixture()).unwrap();
    let (b, _) = reference(&small_fixture());
    let mut r = event_vision_sdk::ue_reader::default();
    assert_eq!(unsafe { event_vision_sdk::ue_open_memory(bytes.as_ptr(), bytes.len(), std::ptr::null(), &mut r) }, event_vision_sdk::UE_OK);
    let mut s = event_vision_sdk::ue_stream::default();
    assert_eq!(unsafe { event_vision_sdk::ue_stream_open(r, &mut s) }, event_vision_sdk::UE_OK);
    let mut t = Vec::new();
    let mut v = event_vision_sdk::ue_columns { t: std::ptr::null(), x: std::ptr::null(), y: std::ptr::null(), p: std::ptr::null(), len: 0 };
    while unsafe { event_vision_sdk::ue_stream_next(s, &mut v) } == event_vision_sdk::UE_OK {
        t.extend_from_slice(unsafe { std::slice::from_raw_parts(v.t, v.len) });
    }
    assert_eq!(t, b.t(), "MEMORY_STREAM_MUST_MATCH_PATH");
    assert_eq!(event_vision_sdk::ue_stream_close(s), event_vision_sdk::UE_OK);
    assert_eq!(event_vision_sdk::ue_reader_close(r), event_vision_sdk::UE_OK);
}

fn evt2_after_marks(n: usize) -> (Vec<u8>, Vec<i64>) {
    let t: Vec<i64> = (0..n as i64).map(|i| 100 + 3 * i).collect();
    let x: Vec<u16> = (0..n).map(|i| (i % 64) as u16).collect();
    let y: Vec<u16> = (0..n).map(|i| (i / 64 % 64) as u16).collect();
    let p: Vec<u8> = (0..n).map(|i| (i % 2) as u8).collect();
    let words = unievent_evt::encode::encode_evt2(&unievent_stream::EventSlice { x: &x, y: &y, t: &t, p: &p, geometry: unievent_core::Geometry::new(64, 64) }).unwrap();
    let mut raw = b"% format EVT2;width=64;height=64\n% end\n".to_vec();
    raw.extend_from_slice(&0x8000_0000u32.to_le_bytes());
    for _ in 0..15 {
        raw.extend_from_slice(&0xA000_0001u32.to_le_bytes());
    }
    raw.extend_from_slice(&words);
    (raw, t)
}

fn options(chunk_bytes: u32) -> event_vision_sdk::ue_open_options {
    event_vision_sdk::ue_open_options { size: std::mem::size_of::<event_vision_sdk::ue_open_options>(), format: std::ptr::null(), stream: std::ptr::null(), time_base: event_vision_sdk::UE_TIME_ABSOLUTE, chunk_bytes, protect: event_vision_sdk::UE_PROTECT_BEST_EFFORT }
}

fn stream_times(r: event_vision_sdk::ue_reader) -> (Vec<i64>, i32) {
    let mut s = event_vision_sdk::ue_stream::default();
    assert_eq!(unsafe { event_vision_sdk::ue_stream_open(r, &mut s) }, event_vision_sdk::UE_OK);
    let mut t = Vec::new();
    let mut v = event_vision_sdk::ue_columns { t: std::ptr::null(), x: std::ptr::null(), y: std::ptr::null(), p: std::ptr::null(), len: 0 };
    let status = loop {
        match unsafe { event_vision_sdk::ue_stream_next(s, &mut v) } {
            event_vision_sdk::UE_OK => t.extend_from_slice(unsafe { std::slice::from_raw_parts(v.t, v.len) }),
            other => break other,
        }
    };
    assert_eq!(event_vision_sdk::ue_stream_close(s), event_vision_sdk::UE_OK);
    (t, status)
}

#[test]
fn mark_only_chunk_does_not_end_the_stream() {
    let (raw, want) = evt2_after_marks(1000);
    let mut r = event_vision_sdk::ue_reader::default();
    assert_eq!(unsafe { event_vision_sdk::ue_open_memory(raw.as_ptr(), raw.len(), &options(64), &mut r) }, event_vision_sdk::UE_OK);
    let (t, status) = stream_times(r);
    assert_eq!(event_vision_sdk::ue_reader_close(r), event_vision_sdk::UE_OK);
    assert!(status == event_vision_sdk::UE_END && t == want, "MARK_ONLY_CHUNK_MUST_NOT_END_STREAM: {} of {} events, status {status}", t.len(), want.len());
}

unsafe extern "C" fn close_own_reader(_: *const event_vision_sdk::ue_event, _: usize, ctx: *mut std::ffi::c_void) -> i32 {
    let c = unsafe { &mut *ctx.cast::<(event_vision_sdk::ue_reader, i32)>() };
    c.1 = event_vision_sdk::ue_reader_close(c.0);
    1
}

#[test]
fn reader_close_is_refused_while_a_callback_runs() {
    let bytes = std::fs::read(small_fixture()).unwrap();
    let mut r = event_vision_sdk::ue_reader::default();
    assert_eq!(unsafe { event_vision_sdk::ue_open_memory(bytes.as_ptr(), bytes.len(), std::ptr::null(), &mut r) }, event_vision_sdk::UE_OK);
    let mut ctx = (r, 0i32);
    let status = unsafe { event_vision_sdk::ue_stream_records(r, Some(close_own_reader), (&mut ctx as *mut (event_vision_sdk::ue_reader, i32)).cast(), std::ptr::null_mut()) };
    assert!(status == event_vision_sdk::UE_END && ctx.1 == -8, "READER_CLOSE_MUST_WAIT_FOR_ITS_OPERATIONS: records {status}, close inside the callback {}", ctx.1);
    assert_eq!(event_vision_sdk::ue_reader_close(r), event_vision_sdk::UE_OK);
}

static RACE: std::sync::OnceLock<(std::sync::Barrier, std::sync::Barrier)> = std::sync::OnceLock::new();

fn race_pause() {
    let (looked_up, closed) = RACE.get().unwrap();
    looked_up.wait();
    closed.wait();
}

unsafe extern "C" fn count_calls(_: *const event_vision_sdk::ue_event, _: usize, ctx: *mut std::ffi::c_void) -> i32 {
    unsafe { *ctx.cast::<u64>() += 1 };
    0
}

#[test]
fn close_does_not_race_an_operation_onto_a_closed_reader() {
    let (looked_up, closed) = RACE.get_or_init(|| (std::sync::Barrier::new(2), std::sync::Barrier::new(2)));
    let bytes = std::fs::read(small_fixture()).unwrap();
    let mut r = event_vision_sdk::ue_reader::default();
    assert_eq!(unsafe { event_vision_sdk::ue_open_memory(bytes.as_ptr(), bytes.len(), std::ptr::null(), &mut r) }, event_vision_sdk::UE_OK);
    let (close, status, calls) = std::thread::scope(|sc| {
        let h = sc.spawn(move || {
            event_vision_sdk::pause_after_lookup_for_tests(Some(race_pause));
            let mut calls = 0u64;
            let status = unsafe { event_vision_sdk::ue_stream_records(r, Some(count_calls), (&mut calls as *mut u64).cast(), std::ptr::null_mut()) };
            (status, calls)
        });
        looked_up.wait();
        let close = event_vision_sdk::ue_reader_close(r);
        closed.wait();
        let (status, calls) = h.join().unwrap();
        (close, status, calls)
    });
    assert!(close == event_vision_sdk::UE_OK && status == event_vision_sdk::UE_ERR_HANDLE && calls == 0, "CLOSE_MUST_NOT_RACE_REGISTRATION: close {close}, then the paused ue_stream_records returned {status} after {calls} callbacks");
}

fn writes(dir: &Path, name: &str) -> PathBuf {
    let (t, x, y, p) = ([10i64, 20, 30], [1u16, 2, 3], [4u16, 5, 6], [0u8, 1, 0]);
    let v = event_vision_sdk::ue_columns { t: t.as_ptr(), x: x.as_ptr(), y: y.as_ptr(), p: p.as_ptr(), len: 3 };
    let out = dir.join(name);
    let c = std::ffi::CString::new(out.to_str().unwrap()).unwrap();
    assert_eq!(unsafe { event_vision_sdk::ue_write(&v, 8, 8, c.as_ptr(), std::ptr::null(), std::ptr::null(), std::ptr::null_mut()) }, event_vision_sdk::UE_OK);
    out
}

fn convert_status(input: &Path, output: &Path, format: &std::ffi::CStr, allow_loss: i32) -> (i32, String, String) {
    let (i, o) = (std::ffi::CString::new(input.to_str().unwrap()).unwrap(), std::ffi::CString::new(output.to_str().unwrap()).unwrap());
    let mut l = event_vision_sdk::ue_ledger::default();
    let status = unsafe { event_vision_sdk::ue_convert(i.as_ptr(), o.as_ptr(), format.as_ptr(), allow_loss, &mut l) };
    let name = unsafe { std::ffi::CStr::from_ptr(event_vision_sdk::ue_status_name(status)) }.to_string_lossy().into_owned();
    let message = unsafe { std::ffi::CStr::from_ptr(event_vision_sdk::ue_last_error()) }.to_string_lossy().into_owned();
    let json = if l.id != 0 { ledger_text(l).0 } else { String::new() };
    (status, format!("{name}: {message}"), json)
}

#[test]
fn a_declared_uncertain_input_converts_partial_and_keeps_the_chain() {
    let dir = scratch("uncertain");
    let cut = dir.join("cut.raw");
    let mut bytes = b"% format EVT2;width=16;height=16\n% end\n".to_vec();
    for w in [0x8000_0001u32, 0x1040_1003, 0x1080_2005] {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    bytes.push(0);
    std::fs::write(&cut, &bytes).unwrap();
    let (hop1, hop2, refused) = (dir.join("hop1.raw"), dir.join("hop2.raw"), dir.join("refused.raw"));
    let _ = std::fs::remove_file(&hop2);
    let (refusal, said, _) = convert_status(&cut, &refused, c"evt3", 0);
    assert_eq!(refusal, event_vision_sdk::UE_ERR_LOSS, "C_DAMAGED_INPUT_STILL_NEEDS_ALLOW_LOSS: {said}");
    let (first, said, _) = convert_status(&cut, &hop1, c"evt3", 1);
    assert_eq!(first, event_vision_sdk::UE_OK, "{said}");
    let (status, said, json) = convert_status(&hop1, &hop2, c"evt2", 0);
    assert!(status > 0 && said.starts_with("UE_PARTIAL: ") && said.contains("Capture/Unknown"), "C_DECLARED_UNCERTAIN_CONVERT_MUST_RETURN_PARTIAL_WITH_THE_WITNESS: {status} {said}");
    assert!(json.contains("\"stage\":\"Capture\",\"cause\":\"Unknown\""), "C_PARTIAL_CONVERT_MUST_HAND_BACK_THE_LEDGER: {json}");
    let text = String::from_utf8_lossy(&std::fs::read(&hop2).unwrap()).into_owned();
    let chain = text.lines().find_map(|l| l.strip_prefix("% input_loss_ledger ")).unwrap_or("");
    let witness = chain.split('{').map(|s| s.split('}').next().unwrap_or("")).any(|r| r.contains("\"stage\":\"Capture\"") && r.contains("\"cause\":\"Unknown\""));
    assert!(chain.contains("\"schema\":\"event_vision_sdk.input_loss_chain\"") && chain.matches("\"hop\":").count() == 2 && witness,
        "C_PARTIAL_OUTPUT_MUST_KEEP_THE_CHAIN_WITH_THE_WITNESS: {chain}");
    std::fs::remove_dir_all(dir).unwrap();
}

fn stream_open_status(path: &Path) -> i32 {
    let c = std::ffi::CString::new(path.to_str().unwrap()).unwrap();
    let mut r = event_vision_sdk::ue_reader::default();
    assert_eq!(unsafe { event_vision_sdk::ue_open(c.as_ptr(), std::ptr::null(), &mut r) }, event_vision_sdk::UE_OK);
    let mut s = event_vision_sdk::ue_stream::default();
    let status = unsafe { event_vision_sdk::ue_stream_open(r, &mut s) };
    if status == event_vision_sdk::UE_OK {
        assert_eq!(event_vision_sdk::ue_stream_close(s), event_vision_sdk::UE_OK);
    }
    assert_eq!(event_vision_sdk::ue_reader_close(r), event_vision_sdk::UE_OK);
    status
}

#[test]
fn stream_refuses_formats_without_a_chunked_decoder() {
    let dir = scratch("refused");
    let got: Vec<(&str, i32)> = ["x.npz", "x.csv"].into_iter().map(|n| (n, stream_open_status(&writes(&dir, n)))).collect();
    assert!(got.iter().all(|&(_, s)| s == event_vision_sdk::UE_ERR_UNSUPPORTED), "WHOLE_FILE_DECODE_MUST_NOT_POSE_AS_A_STREAM: {got:?}");
}

#[test]
fn concurrent_writes_to_one_path_each_publish_whole() {
    let dir = scratch("concurrent");
    let out = dir.join("same.dat");
    let target = std::ffi::CString::new(out.to_str().unwrap()).unwrap();
    let n = 50_000usize;
    let sets: Vec<Vec<i64>> = (0..8i64).map(|k| (0..n as i64).map(|i| k * 1_000_000 + i).collect()).collect();
    let (x, y, p) = (vec![1u16; n], vec![2u16; n], vec![1u8; n]);
    let statuses: Vec<i32> = std::thread::scope(|s| {
        let hs: Vec<_> = sets.iter().map(|t| {
            let (x, y, p, target) = (&x, &y, &p, &target);
            s.spawn(move || (0..10).map(|_| {
                let v = event_vision_sdk::ue_columns { t: t.as_ptr(), x: x.as_ptr(), y: y.as_ptr(), p: p.as_ptr(), len: t.len() };
                unsafe { event_vision_sdk::ue_write(&v, 8, 8, target.as_ptr(), std::ptr::null(), std::ptr::null(), std::ptr::null_mut()) }
            }).collect::<Vec<i32>>())
        }).collect();
        hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
    });
    let (b, _) = reference(&out);
    let left: Vec<String> = std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).filter(|f| f != "same.dat").collect();
    let failed = statuses.iter().filter(|&&s| s != event_vision_sdk::UE_OK).count();
    assert!(failed == 0 && sets.iter().any(|t| t[..] == *b.t()) && left.is_empty(), "CONCURRENT_WRITES_MUST_NOT_SHARE_A_PART_FILE: {failed} of {} writes failed, {} events published, left behind {left:?}", statuses.len(), b.len());
}

struct LateUser;

impl Drop for LateUser {
    fn drop(&mut self) {
        let status = event_vision_sdk::ue_reader_close(event_vision_sdk::ue_reader { id: 0 });
        let message = unsafe { std::ffi::CStr::from_ptr(event_vision_sdk::ue_last_error()) }.to_string_lossy().into_owned();
        eprintln!("TLS_TEARDOWN status {status} message {message:?}");
    }
}

thread_local!(static LATE_USER: LateUser = const { LateUser });

#[test]
#[ignore = "child process of error_path_survives_thread_exit; it aborts when the error path unwinds"]
fn error_path_at_thread_exit_child() {
    std::thread::spawn(|| {
        LATE_USER.with(|_| {});
        assert_eq!(event_vision_sdk::ue_reader_close(event_vision_sdk::ue_reader { id: 0 }), event_vision_sdk::UE_ERR_HANDLE);
    }).join().unwrap();
}

#[test]
fn error_path_survives_thread_exit() {
    let o = Command::new(std::env::current_exe().unwrap()).args(["--exact", "error_path_at_thread_exit_child", "--ignored", "--nocapture"]).stdin(Stdio::null()).output().unwrap();
    let err = String::from_utf8_lossy(&o.stderr);
    assert!(o.status.success() && err.contains("TLS_TEARDOWN status -2"), "C_ERROR_PATH_MUST_NOT_UNWIND_AT_THREAD_EXIT: {:?} {err}", o.status);
}

#[test]
fn closed_stream_columns_are_reused_and_trim_frees_them() {
    let o = Command::new(std::env::current_exe().unwrap()).args(["--exact", "closed_stream_columns_child", "--ignored", "--nocapture", "--test-threads=1"]).stdin(Stdio::null()).output().unwrap();
    let out = format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr));
    assert!(!out.contains("STREAM_COLUMNS_MUST_BE_REUSED_AND_TRIMMED"), "STREAM_COLUMN_CACHE_CHILD_MUST_REUSE_AND_TRIM: {out}");
    assert!(o.status.success(), "{out}");
}

#[test]
#[ignore = "child process of closed_stream_columns_are_reused_and_trim_frees_them; the column cache is process-wide, so it runs alone"]
fn closed_stream_columns_child() {
    let path = std::ffi::CString::new(small_fixture().to_str().unwrap()).unwrap();
    let mut r = event_vision_sdk::ue_reader::default();
    assert_eq!(unsafe { event_vision_sdk::ue_open(path.as_ptr(), std::ptr::null(), &mut r) }, event_vision_sdk::UE_OK);
    event_vision_sdk::ue_trim();
    let (first, _) = stream_times(r);
    let kept = event_vision_sdk::ue_trim();
    let (_, _) = stream_times(r);
    let (again, _) = stream_times(r);
    let reused = event_vision_sdk::ue_trim();
    assert_eq!(event_vision_sdk::ue_reader_close(r), event_vision_sdk::UE_OK);
    assert!(kept == 1 && reused == 1 && first == again && event_vision_sdk::ue_trim() == 0, "STREAM_COLUMNS_MUST_BE_REUSED_AND_TRIMMED: kept {kept}, reused {reused}");
}

fn many(n: usize) -> (Vec<i64>, Vec<u16>, Vec<u16>, Vec<u8>) {
    ((0..n as i64).map(|i| 10 + 2 * i).collect(), (0..n).map(|i| (i % 64) as u16).collect(), (0..n).map(|i| (i / 64 % 64) as u16).collect(), (0..n).map(|i| (i % 2) as u8).collect())
}

fn write_many(path: &Path, n: usize) -> Vec<i64> {
    let (t, x, y, p) = many(n);
    let v = event_vision_sdk::ue_columns { t: t.as_ptr(), x: x.as_ptr(), y: y.as_ptr(), p: p.as_ptr(), len: n };
    let c = std::ffi::CString::new(path.to_str().unwrap()).unwrap();
    assert_eq!(unsafe { event_vision_sdk::ue_write(&v, 64, 64, c.as_ptr(), std::ptr::null(), std::ptr::null(), std::ptr::null_mut()) }, event_vision_sdk::UE_OK);
    t
}

fn chunked_times(path: &Path) -> (Vec<i64>, usize, i32) {
    let c = std::ffi::CString::new(path.to_str().unwrap()).unwrap();
    let mut r = event_vision_sdk::ue_reader::default();
    assert_eq!(unsafe { event_vision_sdk::ue_open(c.as_ptr(), std::ptr::null(), &mut r) }, event_vision_sdk::UE_OK);
    let mut s = event_vision_sdk::ue_stream::default();
    assert_eq!(unsafe { event_vision_sdk::ue_stream_open(r, &mut s) }, event_vision_sdk::UE_OK);
    let (mut t, mut chunks) = (Vec::new(), 0);
    let mut v = event_vision_sdk::ue_columns { t: std::ptr::null(), x: std::ptr::null(), y: std::ptr::null(), p: std::ptr::null(), len: 0 };
    let status = loop {
        match unsafe { event_vision_sdk::ue_stream_next(s, &mut v) } {
            event_vision_sdk::UE_OK => {
                t.extend_from_slice(unsafe { std::slice::from_raw_parts(v.t, v.len) });
                chunks += 1;
            }
            other => break other,
        }
    };
    assert_eq!(event_vision_sdk::ue_stream_close(s), event_vision_sdk::UE_OK);
    assert_eq!(event_vision_sdk::ue_reader_close(r), event_vision_sdk::UE_OK);
    (t, chunks, status)
}

#[test]
fn aedat4_and_hdf5_stream_one_packet_or_chunk_at_a_time() {
    let path = scratch("incremental").join("many.aedat4");
    let want = write_many(&path, 100_000);
    let (t, chunks, status) = chunked_times(&path);
    let h5 = crate_dir().join("../unievent-hdf5/fixtures/tiny_1.hdf5");
    let (h5t, h5chunks, h5status) = chunked_times(&h5);
    let (h5want, _) = reference(&h5);
    assert!(status == event_vision_sdk::UE_END && t == want && chunks == 13 && h5status == event_vision_sdk::UE_END && h5t == h5want.t() && h5chunks == 1, "AEDAT4_AND_HDF5_MUST_STREAM_INCREMENTALLY: AEDAT4 {} of {} events in {chunks} views ({status}), HDF5 {} of {} in {h5chunks} ({h5status})", t.len(), want.len(), h5t.len(), h5want.len());
}

unsafe extern "C" fn stop_at_once(_: *const event_vision_sdk::ue_event, _: usize, _: *mut std::ffi::c_void) -> i32 { 1 }

fn ledger_records(l: event_vision_sdk::ue_ledger) -> u64 {
    let mut s = event_vision_sdk::ue_ledger_summary::default();
    assert_eq!(unsafe { event_vision_sdk::ue_ledger_get_summary(l, &mut s) }, event_vision_sdk::UE_OK);
    assert_eq!(event_vision_sdk::ue_ledger_free(l), event_vision_sdk::UE_OK);
    s.records
}

#[test]
fn stopping_a_callback_pass_stops_the_decoder() {
    let dir = scratch("stop");
    let path = dir.join("tail_damaged.aedat4");
    write_many(&path, 100_000);
    let mut bytes = std::fs::read(&path).unwrap();
    let at = bytes.windows(4).rposition(|w| w == b"EVTS").unwrap();
    bytes[at..at + 4].copy_from_slice(b"XXXX");
    std::fs::write(&path, &bytes).unwrap();
    let c = std::ffi::CString::new(path.to_str().unwrap()).unwrap();
    let mut r = event_vision_sdk::ue_reader::default();
    assert_eq!(unsafe { event_vision_sdk::ue_open(c.as_ptr(), std::ptr::null(), &mut r) }, event_vision_sdk::UE_OK);
    let mut e = event_vision_sdk::ue_events::default();
    assert_eq!(unsafe { event_vision_sdk::ue_read(r, &mut e) }, event_vision_sdk::UE_OK);
    let mut whole = event_vision_sdk::ue_ledger::default();
    assert_eq!(unsafe { event_vision_sdk::ue_events_ledger(e, &mut whole) }, event_vision_sdk::UE_OK);
    assert_eq!(event_vision_sdk::ue_events_free(e), event_vision_sdk::UE_OK);
    let mut stopped = event_vision_sdk::ue_ledger::default();
    let status = unsafe { event_vision_sdk::ue_stream_records(r, Some(stop_at_once), std::ptr::null_mut(), &mut stopped) };
    assert_eq!(event_vision_sdk::ue_reader_close(r), event_vision_sdk::UE_OK);
    let (whole, stopped) = (ledger_records(whole), ledger_records(stopped));
    assert!(status == event_vision_sdk::UE_END && whole > 0 && stopped == 0, "STOP_MUST_STOP_THE_DECODER: status {status}, damaged-tail records: whole read {whole}, stopped pass {stopped}");
}

fn ledger_text(l: event_vision_sdk::ue_ledger) -> (String, u64) {
    let (mut p, mut n) = (std::ptr::null(), 0usize);
    assert_eq!(unsafe { event_vision_sdk::ue_ledger_json(l, &mut p, &mut n) }, event_vision_sdk::UE_OK);
    let json = String::from_utf8_lossy(unsafe { std::slice::from_raw_parts(p.cast::<u8>(), n) }).into_owned();
    (json, ledger_records(l))
}

unsafe extern "C" fn keep_going(_: *const event_vision_sdk::ue_event, _: usize, _: *mut std::ffi::c_void) -> i32 { 0 }

fn three_ledgers(path: &Path) -> [(String, u64); 3] {
    let c = std::ffi::CString::new(path.to_str().unwrap()).unwrap();
    let mut r = event_vision_sdk::ue_reader::default();
    assert_eq!(unsafe { event_vision_sdk::ue_open(c.as_ptr(), std::ptr::null(), &mut r) }, event_vision_sdk::UE_OK);
    let mut e = event_vision_sdk::ue_events::default();
    assert_eq!(unsafe { event_vision_sdk::ue_read(r, &mut e) }, event_vision_sdk::UE_OK);
    let mut whole = event_vision_sdk::ue_ledger::default();
    assert_eq!(unsafe { event_vision_sdk::ue_events_ledger(e, &mut whole) }, event_vision_sdk::UE_OK);
    assert_eq!(event_vision_sdk::ue_events_free(e), event_vision_sdk::UE_OK);
    let mut s = event_vision_sdk::ue_stream::default();
    assert_eq!(unsafe { event_vision_sdk::ue_stream_open(r, &mut s) }, event_vision_sdk::UE_OK);
    let mut v = event_vision_sdk::ue_columns { t: std::ptr::null(), x: std::ptr::null(), y: std::ptr::null(), p: std::ptr::null(), len: 0 };
    while unsafe { event_vision_sdk::ue_stream_next(s, &mut v) } == event_vision_sdk::UE_OK {}
    let mut streamed = event_vision_sdk::ue_ledger::default();
    assert_eq!(unsafe { event_vision_sdk::ue_stream_ledger(s, &mut streamed) }, event_vision_sdk::UE_OK);
    assert_eq!(event_vision_sdk::ue_stream_close(s), event_vision_sdk::UE_OK);
    let mut records = event_vision_sdk::ue_ledger::default();
    assert_eq!(unsafe { event_vision_sdk::ue_stream_records(r, Some(keep_going), std::ptr::null_mut(), &mut records) }, event_vision_sdk::UE_OK);
    assert_eq!(event_vision_sdk::ue_reader_close(r), event_vision_sdk::UE_OK);
    [ledger_text(whole), ledger_text(streamed), ledger_text(records)]
}

#[path = "../../unievent-conformance/tests/accounting_util/mod.rs"]
mod accounting_util;

#[test]
fn aedat4_untimed_entries_reach_every_ledger() {
    use accounting_util::{body, ev, info, Pkt};
    let xml = info(&[(0, "events", "EVTS")]);
    let pkts = [Pkt { stream: 0, body: body(b"EVTS", &[ev(120, 1, 1, 1), ev(121, 2, 2, 1), ev(122, 3, 3, 0)]), elements: 3, ts_start: -1 }];
    let path = scratch("untimed").join("untimed.aedat4");
    std::fs::write(&path, accounting_util::aedat4(&xml, &pkts, true)).unwrap();
    let [whole, streamed, records] = three_ledgers(&path);
    assert!(whole.1 > 0 && streamed == whole && records == whole, "AEDAT4_UNTIMED_ENTRIES_MUST_REACH_EVERY_LEDGER: whole {whole:?}, stream {streamed:?}, records {records:?}");
}

fn one_packet_aedat4(name: &str, events: usize, table_count: i64) -> PathBuf {
    use accounting_util::{body, ev, info, Pkt};
    let elems: Vec<[u8; 16]> = (0..events).map(|i| ev(100 + i as i64, (i % 64) as i16, (i / 64 % 48) as i16, (i % 2) as u8)).collect();
    let pkts = [Pkt { stream: 0, body: body(b"EVTS", &elems), elements: table_count, ts_start: 100 }];
    let path = scratch("aedat_packets").join(name);
    std::fs::write(&path, accounting_util::aedat4(&info(&[(0, "events", "EVTS")]), &pkts, true)).unwrap();
    path
}

#[test]
#[cfg_attr(not(target_os = "linux"), ignore = "sealed zero-copy storage and its failure seams exist on Linux only")]
fn a_stream_that_unwound_is_failed_and_still_closes() {
    let path = one_packet_aedat4("unwind.aedat4", 200_000, 10);
    let c = std::ffi::CString::new(path.to_str().unwrap()).unwrap();
    event_vision_sdk::ue_trim();
    let mut r = event_vision_sdk::ue_reader::default();
    assert_eq!(unsafe { event_vision_sdk::ue_open(c.as_ptr(), std::ptr::null(), &mut r) }, event_vision_sdk::UE_OK);
    let mut s = event_vision_sdk::ue_stream::default();
    assert_eq!(unsafe { event_vision_sdk::ue_stream_open(r, &mut s) }, event_vision_sdk::UE_OK);
    let mut v = event_vision_sdk::ue_columns { t: std::ptr::null(), x: std::ptr::null(), y: std::ptr::null(), p: std::ptr::null(), len: 0 };
    event_vision_sdk::fail_growth_above_for_tests(1 << 15);
    let first = unsafe { event_vision_sdk::ue_stream_next(s, &mut v) };
    event_vision_sdk::fail_growth_above_for_tests(usize::MAX);
    let second = unsafe { event_vision_sdk::ue_stream_next(s, &mut v) };
    let mut l = event_vision_sdk::ue_ledger::default();
    let ledger = unsafe { event_vision_sdk::ue_stream_ledger(s, &mut l) };
    let close = event_vision_sdk::ue_stream_close(s);
    assert_eq!(event_vision_sdk::ue_reader_close(r), event_vision_sdk::UE_OK);
    assert!(first == event_vision_sdk::UE_ERR_PANIC && second == event_vision_sdk::UE_ERR_STATE && ledger == event_vision_sdk::UE_ERR_STATE && close == event_vision_sdk::UE_OK, "STREAM_MUST_FAIL_AFTER_UNWIND: next {first}, then next {second} ({} events), ledger {ledger}, close {close}", v.len);
}

fn stop_against_whole(path: &Path, chunk_bytes: u32) -> (i32, u64, u64) {
    let c = std::ffi::CString::new(path.to_str().unwrap()).unwrap();
    let mut r = event_vision_sdk::ue_reader::default();
    assert_eq!(unsafe { event_vision_sdk::ue_open(c.as_ptr(), &options(chunk_bytes), &mut r) }, event_vision_sdk::UE_OK);
    let mut e = event_vision_sdk::ue_events::default();
    assert_eq!(unsafe { event_vision_sdk::ue_read(r, &mut e) }, event_vision_sdk::UE_OK);
    let mut whole = event_vision_sdk::ue_ledger::default();
    assert_eq!(unsafe { event_vision_sdk::ue_events_ledger(e, &mut whole) }, event_vision_sdk::UE_OK);
    assert_eq!(event_vision_sdk::ue_events_free(e), event_vision_sdk::UE_OK);
    let mut stopped = event_vision_sdk::ue_ledger::default();
    let status = unsafe { event_vision_sdk::ue_stream_records(r, Some(stop_at_once), std::ptr::null_mut(), &mut stopped) };
    assert_eq!(event_vision_sdk::ue_reader_close(r), event_vision_sdk::UE_OK);
    let stopped = if status == event_vision_sdk::UE_END || status == event_vision_sdk::UE_OK { ledger_records(stopped) } else { u64::MAX };
    (status, ledger_records(whole), stopped)
}

fn damaged_tail(dir: &Path, name: &str, tail: &[u8]) -> PathBuf {
    let path = dir.join(name);
    write_many(&path, 100_000);
    let mut f = std::fs::OpenOptions::new().append(true).open(&path).unwrap();
    std::io::Write::write_all(&mut f, tail).unwrap();
    path
}

#[test]
fn a_stopped_callback_pass_never_reaches_damaged_trailing_data() {
    let dir = scratch("cancel");
    let aedat = dir.join("tail.aedat4");
    write_many(&aedat, 100_000);
    let mut bytes = std::fs::read(&aedat).unwrap();
    let at = bytes.windows(4).rposition(|w| w == b"EVTS").unwrap();
    bytes[at..at + 4].copy_from_slice(b"XXXX");
    std::fs::write(&aedat, &bytes).unwrap();
    let h5 = dir.join("past_extent.hdf5");
    std::fs::write(&h5, accounting_util::hdf5(2, 2, &[(0, vec![accounting_util::cd(5, 1, 2, 1), accounting_util::cd(6, 3, 4, 0)]), (2, vec![accounting_util::cd(7, 5, 6, 1), accounting_util::cd(8, 7, 8, 1)])])).unwrap();
    let raw = dir.join("tail.raw");
    let (mut bytes, _) = evt2_after_marks(100_000);
    bytes.extend_from_slice(&[0xFF, 0xFF]);
    std::fs::write(&raw, &bytes).unwrap();
    let supported = [(raw, 4096), (damaged_tail(&dir, "tail.dat", &[1, 2, 3]), 4096), (aedat, 0), (h5, 0)];
    let got: Vec<(String, (i32, u64, u64))> = supported.iter().map(|(p, chunk)| (p.file_name().unwrap().to_string_lossy().into_owned(), stop_against_whole(p, *chunk))).collect();
    let npz = writes(&dir, "x.npz");
    let c = std::ffi::CString::new(npz.to_str().unwrap()).unwrap();
    let mut r = event_vision_sdk::ue_reader::default();
    assert_eq!(unsafe { event_vision_sdk::ue_open(c.as_ptr(), std::ptr::null(), &mut r) }, event_vision_sdk::UE_OK);
    let mut l = event_vision_sdk::ue_ledger { id: 0 };
    let refused = unsafe { event_vision_sdk::ue_stream_records(r, Some(stop_at_once), std::ptr::null_mut(), &mut l) };
    assert_eq!(event_vision_sdk::ue_reader_close(r), event_vision_sdk::UE_OK);
    let ok = got.iter().all(|(_, (status, whole, stopped))| *status == event_vision_sdk::UE_END && *whole > 0 && *stopped == 0);
    assert!(ok && refused == event_vision_sdk::UE_ERR_UNSUPPORTED && l.id == 0, "STOP_MUST_NOT_REACH_DAMAGED_TAIL: (status, whole-read records, stopped-pass records) {got:?}; npz stop {refused}");
}

#[test]
fn stream_columns_fit_the_largest_packet_and_the_cache_has_a_byte_budget() {
    let path = one_packet_aedat4("large.aedat4", 100_000, 100_000);
    let c = std::ffi::CString::new(path.to_str().unwrap()).unwrap();
    event_vision_sdk::ue_trim();
    let mut r = event_vision_sdk::ue_reader::default();
    assert_eq!(unsafe { event_vision_sdk::ue_open(c.as_ptr(), std::ptr::null(), &mut r) }, event_vision_sdk::UE_OK);
    let mut s = event_vision_sdk::ue_stream::default();
    assert_eq!(unsafe { event_vision_sdk::ue_stream_open(r, &mut s) }, event_vision_sdk::UE_OK);
    let mut v = event_vision_sdk::ue_columns { t: std::ptr::null(), x: std::ptr::null(), y: std::ptr::null(), p: std::ptr::null(), len: 0 };
    event_vision_sdk::fail_growth_above_for_tests(1 << 15);
    let packet = unsafe { event_vision_sdk::ue_stream_next(s, &mut v) };
    event_vision_sdk::fail_growth_above_for_tests(usize::MAX);
    let len = v.len;
    assert_eq!(event_vision_sdk::ue_stream_close(s), event_vision_sdk::UE_OK);
    assert_eq!(event_vision_sdk::ue_reader_close(r), event_vision_sdk::UE_OK);
    let (raw, _) = evt2_after_marks(1000);
    let mut r = event_vision_sdk::ue_reader::default();
    assert_eq!(unsafe { event_vision_sdk::ue_open_memory(raw.as_ptr(), raw.len(), &options(16 << 20), &mut r) }, event_vision_sdk::UE_OK);
    event_vision_sdk::ue_trim();
    let streams: Vec<event_vision_sdk::ue_stream> = (0..3).map(|_| {
        let mut s = event_vision_sdk::ue_stream::default();
        assert_eq!(unsafe { event_vision_sdk::ue_stream_open(r, &mut s) }, event_vision_sdk::UE_OK);
        s
    }).collect();
    for s in streams {
        assert_eq!(event_vision_sdk::ue_stream_close(s), event_vision_sdk::UE_OK);
    }
    let cached = event_vision_sdk::spare_bytes_for_tests();
    event_vision_sdk::ue_trim();
    assert_eq!(event_vision_sdk::ue_reader_close(r), event_vision_sdk::UE_OK);
    assert!(packet == event_vision_sdk::UE_OK && len == 100_000 && cached > 0 && cached <= 64 << 20, "STREAM_COLUMNS_MUST_FIT_PACKETS_AND_CACHE_BUDGET: 100000-event packet: next {packet}, {len} events; cached after three closed 16 MiB-chunk streams: {cached} bytes");
}

#[test]
fn the_column_cache_budget_counts_grown_columns() {
    let path = one_packet_aedat4("grown.aedat4", 700_000, 10);
    let c = std::ffi::CString::new(path.to_str().unwrap()).unwrap();
    let mut r = event_vision_sdk::ue_reader::default();
    assert_eq!(unsafe { event_vision_sdk::ue_open(c.as_ptr(), std::ptr::null(), &mut r) }, event_vision_sdk::UE_OK);
    event_vision_sdk::ue_trim();
    let streams: Vec<(event_vision_sdk::ue_stream, usize)> = (0..8).map(|_| {
        let mut s = event_vision_sdk::ue_stream::default();
        assert_eq!(unsafe { event_vision_sdk::ue_stream_open(r, &mut s) }, event_vision_sdk::UE_OK);
        let mut v = event_vision_sdk::ue_columns { t: std::ptr::null(), x: std::ptr::null(), y: std::ptr::null(), p: std::ptr::null(), len: 0 };
        assert_eq!(unsafe { event_vision_sdk::ue_stream_next(s, &mut v) }, event_vision_sdk::UE_OK);
        (s, v.len)
    }).collect();
    let lens: Vec<usize> = streams.iter().map(|(_, n)| *n).collect();
    for (s, _) in streams {
        assert_eq!(event_vision_sdk::ue_stream_close(s), event_vision_sdk::UE_OK);
    }
    let cached = event_vision_sdk::spare_bytes_for_tests();
    event_vision_sdk::ue_trim();
    assert_eq!(event_vision_sdk::ue_reader_close(r), event_vision_sdk::UE_OK);
    assert!(lens.iter().all(|&n| n == 700_000) && cached > 0 && cached <= 64 << 20, "COLUMN_CACHE_MUST_BUDGET_HELD_BYTES: eight streams whose 700000-event packet grew columns sized for 10; cached {cached} bytes; lens {lens:?}");
}

#[test]
fn the_column_cache_keeps_the_newest_columns_and_frees_the_oldest_first() {
    let (raw, _) = evt2_after_marks(1000);
    let open = |chunk: u32| {
        let mut r = event_vision_sdk::ue_reader::default();
        assert_eq!(unsafe { event_vision_sdk::ue_open_memory(raw.as_ptr(), raw.len(), &options(chunk), &mut r) }, event_vision_sdk::UE_OK);
        r
    };
    let stream = |r: event_vision_sdk::ue_reader| {
        let mut s = event_vision_sdk::ue_stream::default();
        assert_eq!(unsafe { event_vision_sdk::ue_stream_open(r, &mut s) }, event_vision_sdk::UE_OK);
        s
    };
    event_vision_sdk::ue_trim();
    let readers: Vec<event_vision_sdk::ue_reader> = [4u32 << 20, 2 << 20, 3 << 20, 16 << 20].into_iter().map(open).collect();
    let first: Vec<event_vision_sdk::ue_stream> = readers[..3].iter().map(|&r| stream(r)).collect();
    for s in first {
        assert_eq!(event_vision_sdk::ue_stream_close(s), event_vision_sdk::UE_OK);
    }
    let closed = event_vision_sdk::spare_rows_for_tests();
    let reused = stream(readers[1]);
    let left = event_vision_sdk::spare_rows_for_tests();
    let big = stream(readers[3]);
    let (big_rows, held) = (event_vision_sdk::spare_rows_for_tests(), event_vision_sdk::spare_bytes_for_tests());
    assert_eq!(event_vision_sdk::ue_stream_close(big), event_vision_sdk::UE_OK);
    let after = event_vision_sdk::spare_rows_for_tests();
    let cached = event_vision_sdk::spare_bytes_for_tests();
    assert_eq!(event_vision_sdk::ue_stream_close(reused), event_vision_sdk::UE_OK);
    event_vision_sdk::ue_trim();
    for r in readers {
        assert_eq!(event_vision_sdk::ue_reader_close(r), event_vision_sdk::UE_OK);
    }
    let expect_left: Vec<usize> = closed[1..].to_vec();
    let kept_tail = after.len() >= 2 && left.ends_with(&after[..after.len() - 1]) && after.len() - 1 < left.len();
    assert!(closed.len() == 3 && left == expect_left && big_rows == left && held > 0 && kept_tail && cached <= 64 << 20, "COLUMN_CACHE_MUST_FREE_OLDEST_FIRST: closed {closed:?}, after reuse {left:?}, after the large stream closed {after:?} ({cached} bytes)");
}

#[test]
#[ignore = "child process of required_protection_makes_views_fault_on_write; it is killed by the write"]
fn required_protection_child() {
    let path = std::ffi::CString::new(small_fixture().to_str().unwrap()).unwrap();
    let o = event_vision_sdk::ue_open_options { protect: event_vision_sdk::UE_PROTECT_REQUIRED, ..options(0) };
    let mut r = event_vision_sdk::ue_reader::default();
    assert_eq!(unsafe { event_vision_sdk::ue_open(path.as_ptr(), &o, &mut r) }, event_vision_sdk::UE_OK);
    let mut s = event_vision_sdk::ue_stream::default();
    assert_eq!(unsafe { event_vision_sdk::ue_stream_open(r, &mut s) }, event_vision_sdk::UE_OK);
    let mut v = event_vision_sdk::ue_columns { t: std::ptr::null(), x: std::ptr::null(), y: std::ptr::null(), p: std::ptr::null(), len: 0 };
    let status = unsafe { event_vision_sdk::ue_stream_next(s, &mut v) };
    eprintln!("PROTECTED_VIEW status {status} len {}", v.len);
    if status == event_vision_sdk::UE_OK && std::env::args().any(|a| a == "required_protection_child") {
        unsafe { std::ptr::write_volatile(v.p.cast_mut(), 7) };
    }
    eprintln!("PROTECTED_VIEW_WRITE_RETURNED");
    assert_eq!(event_vision_sdk::ue_stream_close(s), event_vision_sdk::UE_OK);
    assert_eq!(event_vision_sdk::ue_reader_close(r), event_vision_sdk::UE_OK);
}

#[test]
#[ignore = "child process of required_protection_makes_views_fault_on_write; it faults when the write is refused"]
fn required_protection_read_child() {
    let (raw, _) = evt2_after_marks(1_000);
    let o = event_vision_sdk::ue_open_options { protect: event_vision_sdk::UE_PROTECT_REQUIRED, ..options(0) };
    let mut r = event_vision_sdk::ue_reader::default();
    assert_eq!(unsafe { event_vision_sdk::ue_open_memory(raw.as_ptr(), raw.len(), &o, &mut r) }, event_vision_sdk::UE_OK);
    let mut e = event_vision_sdk::ue_events::default();
    let mut v = event_vision_sdk::ue_columns { t: std::ptr::null(), x: std::ptr::null(), y: std::ptr::null(), p: std::ptr::null(), len: 0 };
    let mut status = unsafe { event_vision_sdk::ue_read(r, &mut e) };
    if status == event_vision_sdk::UE_OK {
        status = unsafe { event_vision_sdk::ue_events_columns(e, &mut v) };
    }
    eprintln!("PROTECTED_VIEW status {status} len {}", v.len);
    if status == event_vision_sdk::UE_OK && std::env::args().any(|a| a == "required_protection_read_child") {
        unsafe { std::ptr::write_volatile(v.p.cast_mut(), 7) };
    }
    eprintln!("PROTECTED_VIEW_WRITE_RETURNED");
    let _ = event_vision_sdk::ue_events_free(e);
    assert_eq!(event_vision_sdk::ue_reader_close(r), event_vision_sdk::UE_OK);
}

#[test]
#[cfg(unix)]
fn required_protection_makes_views_fault_on_write() {
    use std::os::unix::process::ExitStatusExt;
    for child in ["required_protection_child", "required_protection_read_child"] {
        let o = Command::new(std::env::current_exe().unwrap()).args(["--exact", child, "--ignored", "--nocapture"]).stdin(Stdio::null()).output().unwrap();
        let err = String::from_utf8_lossy(&o.stderr);
        if cfg!(target_os = "linux") {
            assert!(o.status.signal() == Some(11) && err.contains("PROTECTED_VIEW status 0") && !err.contains("PROTECTED_VIEW_WRITE_RETURNED"), "REQUIRED_PROTECTION_MUST_FAULT_ON_WRITE: {child} {:?} {err}", o.status);
        } else {
            let refused = format!("PROTECTED_VIEW status {} len 0", event_vision_sdk::UE_ERR_UNSUPPORTED);
            assert!(o.status.success() && err.contains(&refused) && err.contains("PROTECTED_VIEW_WRITE_RETURNED"), "REQUIRED_PROTECTION_MUST_BE_REFUSED_WHERE_SEALED_STORAGE_IS_ABSENT: {child} {:?} {err}", o.status);
        }
    }
}

#[test]
#[cfg_attr(not(target_os = "linux"), ignore = "sealed zero-copy storage and its failure seams exist on Linux only")]
fn failed_unseal_keeps_the_handle_and_reports_it() {
    let (raw, want) = evt2_after_marks(200_000);
    let mut r = event_vision_sdk::ue_reader::default();
    assert_eq!(unsafe { event_vision_sdk::ue_open_memory(raw.as_ptr(), raw.len(), &options(0), &mut r) }, event_vision_sdk::UE_OK);
    let mut e = event_vision_sdk::ue_events::default();
    assert_eq!(unsafe { event_vision_sdk::ue_read(r, &mut e) }, event_vision_sdk::UE_OK);
    assert_eq!(event_vision_sdk::ue_reader_close(r), event_vision_sdk::UE_OK);
    let before = event_vision_sdk::ue_handles_open();
    event_vision_sdk::refuse_unseal_for_tests(true);
    let refused = event_vision_sdk::ue_events_free(e);
    let held = event_vision_sdk::ue_handles_open();
    event_vision_sdk::refuse_unseal_for_tests(false);
    let mut v = event_vision_sdk::ue_columns { t: std::ptr::null(), x: std::ptr::null(), y: std::ptr::null(), p: std::ptr::null(), len: 0 };
    let readable = unsafe { event_vision_sdk::ue_events_columns(e, &mut v) } == event_vision_sdk::UE_OK && unsafe { std::slice::from_raw_parts(v.t, v.len) } == &want[..];
    let freed = event_vision_sdk::ue_events_free(e);
    assert!(refused == event_vision_sdk::UE_ERR_IO && held == before && readable && freed == event_vision_sdk::UE_OK && event_vision_sdk::ue_handles_open() == before - 1, "FAILED_UNSEAL_MUST_KEEP_THE_HANDLE: free {refused} with {held} of {before} handles open, events readable {readable}, then {freed}");
}

#[test]
#[cfg_attr(not(target_os = "linux"), ignore = "sealed zero-copy storage and its failure seams exist on Linux only")]
fn trim_reclaims_storage_quarantined_by_a_failed_construction() {
    let (raw, _) = evt2_after_marks(200_000);
    let o = event_vision_sdk::ue_open_options { protect: event_vision_sdk::UE_PROTECT_REQUIRED, ..options(0) };
    let mut r = event_vision_sdk::ue_reader::default();
    assert_eq!(unsafe { event_vision_sdk::ue_open_memory(raw.as_ptr(), raw.len(), &o, &mut r) }, event_vision_sdk::UE_OK);
    let before = event_vision_sdk::quarantined_for_tests();
    event_vision_sdk::refuse_seal_after_for_tests(1);
    event_vision_sdk::refuse_unseal_for_tests(true);
    let mut e = event_vision_sdk::ue_events::default();
    let read = unsafe { event_vision_sdk::ue_read(r, &mut e) };
    event_vision_sdk::refuse_seal_after_for_tests(usize::MAX);
    event_vision_sdk::ue_trim();
    let held = event_vision_sdk::quarantined_for_tests();
    event_vision_sdk::refuse_unseal_for_tests(false);
    let freed = event_vision_sdk::ue_trim();
    let after = event_vision_sdk::quarantined_for_tests();
    assert_eq!(event_vision_sdk::ue_reader_close(r), event_vision_sdk::UE_OK);
    assert!(read == event_vision_sdk::UE_ERR_UNSUPPORTED && held == before + 1 && freed >= 1 && after == before, "QUARANTINE_MUST_BE_RECLAIMED_BY_TRIM: ue_read {read}; quarantined {before} before, {held} while unsealing is refused, {after} after ue_trim freed {freed}");
}

#[test]
#[cfg_attr(not(target_os = "linux"), ignore = "sealed zero-copy storage and its failure seams exist on Linux only")]
fn a_chunk_whose_protection_failed_is_delivered_on_retry() {
    let (raw, want) = evt2_after_marks(200_000);
    let o = event_vision_sdk::ue_open_options { protect: event_vision_sdk::UE_PROTECT_REQUIRED, ..options(0) };
    let mut r = event_vision_sdk::ue_reader::default();
    assert_eq!(unsafe { event_vision_sdk::ue_open_memory(raw.as_ptr(), raw.len(), &o, &mut r) }, event_vision_sdk::UE_OK);
    let mut s = event_vision_sdk::ue_stream::default();
    assert_eq!(unsafe { event_vision_sdk::ue_stream_open(r, &mut s) }, event_vision_sdk::UE_OK);
    let mut v = event_vision_sdk::ue_columns { t: std::ptr::null(), x: std::ptr::null(), y: std::ptr::null(), p: std::ptr::null(), len: 0 };
    event_vision_sdk::refuse_seal_after_for_tests(0);
    let first = unsafe { event_vision_sdk::ue_stream_next(s, &mut v) };
    event_vision_sdk::refuse_seal_after_for_tests(usize::MAX);
    let mut t = Vec::new();
    let status = loop {
        match unsafe { event_vision_sdk::ue_stream_next(s, &mut v) } {
            event_vision_sdk::UE_OK => t.extend_from_slice(unsafe { std::slice::from_raw_parts(v.t, v.len) }),
            other => break other,
        }
    };
    assert_eq!(event_vision_sdk::ue_stream_close(s), event_vision_sdk::UE_OK);
    assert_eq!(event_vision_sdk::ue_reader_close(r), event_vision_sdk::UE_OK);
    assert!(first == event_vision_sdk::UE_ERR_UNSUPPORTED && status == event_vision_sdk::UE_END && t == want, "PROTECTION_FAILURE_MUST_KEEP_THE_CHUNK: refused next {first}, then {} of {} events ({status})", t.len(), want.len());
}

struct Dumped {
    stream_refused: bool,
    stream: [String; 4],
    stream_n: u64,
    chunks: u64,
    stream_ledger: String,
    whole: [String; 4],
    whole_n: u64,
    whole_ledger: String,
    records: [String; 4],
    records_n: u64,
    records_ledger: String,
}

fn hex(h: Sha256) -> String { h.finalize().iter().map(|b| format!("{b:02x}")).collect() }

fn columns(b: &EventBatch) -> [String; 4] {
    let t: Vec<u8> = b.t().iter().flat_map(|v| v.to_le_bytes()).collect();
    let x: Vec<u8> = b.x().iter().flat_map(|v| v.to_le_bytes()).collect();
    let y: Vec<u8> = b.y().iter().flat_map(|v| v.to_le_bytes()).collect();
    [hex(Sha256::new_with_prefix(&t)), hex(Sha256::new_with_prefix(&x)), hex(Sha256::new_with_prefix(&y)), hex(Sha256::new_with_prefix(b.p()))]
}

fn dump(exe: &Path, path: &Path) -> Dumped {
    let mut child = Command::new(exe).arg(path).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
    let mut r = std::io::BufReader::with_capacity(1 << 20, child.stdout.take().unwrap());
    let mut d = Dumped { stream_refused: false, stream: Default::default(), stream_n: 0, chunks: 0, stream_ledger: String::new(), whole: Default::default(), whole_n: 0, whole_ledger: String::new(), records: Default::default(), records_n: 0, records_ledger: String::new() };
    let mut hs: [Sha256; 4] = Default::default();
    let mut hr: [Sha256; 4] = Default::default();
    let mut buf = Vec::new();
    loop {
        let mut tag = [0u8; 1];
        if r.read_exact(&mut tag).is_err() { break; }
        let mut n = [0u8; 8];
        r.read_exact(&mut n).unwrap();
        let n = u64::from_le_bytes(n) as usize;
        match tag[0] {
            b'C' | b'W' => {
                let mut cols: [Sha256; 4] = Default::default();
                for (i, size) in [8usize, 2, 2, 1].into_iter().enumerate() {
                    buf.resize(n * size, 0);
                    r.read_exact(&mut buf).unwrap();
                    if tag[0] == b'C' { hs[i].update(&buf) } else { cols[i].update(&buf) }
                }
                if tag[0] == b'C' {
                    d.stream_n += n as u64;
                    d.chunks += 1;
                } else {
                    d.whole_n = n as u64;
                    d.whole = cols.map(hex);
                }
            }
            b'U' => d.stream_refused = true,
            b'R' => {
                buf.resize(n * 16, 0);
                r.read_exact(&mut buf).unwrap();
                let (mut t, mut x, mut y, mut p) = (Vec::with_capacity(n * 8), Vec::with_capacity(n * 2), Vec::with_capacity(n * 2), Vec::with_capacity(n));
                for e in buf.chunks_exact(16) {
                    x.extend_from_slice(&e[0..2]);
                    y.extend_from_slice(&e[2..4]);
                    p.push(i16::from_le_bytes([e[4], e[5]]) as u8);
                    t.extend_from_slice(&e[8..16]);
                }
                for (h, col) in hr.iter_mut().zip([&t, &x, &y, &p]) {
                    h.update(col);
                }
                d.records_n += n as u64;
            }
            b'L' | b'M' | b'N' => {
                buf.resize(n, 0);
                r.read_exact(&mut buf).unwrap();
                let s = String::from_utf8(buf.clone()).unwrap();
                match tag[0] {
                    b'L' => d.stream_ledger = s,
                    b'M' => d.whole_ledger = s,
                    _ => d.records_ledger = s,
                }
            }
            t => panic!("dump: unknown frame {t}"),
        }
    }
    let mut err = String::new();
    child.stderr.take().unwrap().read_to_string(&mut err).unwrap();
    let status = child.wait().unwrap();
    assert!(status.success(), "C_DUMP_MUST_RUN: {}: {status:?} {err}", path.display());
    d.stream = hs.map(hex);
    d.records = hr.map(hex);
    d
}

const TABLE_HEAD: &str = "| fixture | events (Rust) | C stream | C whole | C records | chunks | t/x/y/p sha256 equal (stream, whole, records) | whole ledger equal | stream ledger equal | records ledger equal |
|---|---|---|---|---|---|---|---|---|---|
";

fn dump_exe() -> PathBuf {
    let exe = scratch("fixtures").join("dump");
    build("gcc", "c11", &[crate_dir().join("tests/c/dump.c")], &exe, &["-O2"]);
    exe
}

fn through_c(exe: &Path, path: &Path, name: &str) -> (String, bool) {
    let (b, ledger) = reference(path);
    let want = columns(&b);
    let n = b.len() as u64;
    drop(b);
    let d = dump(exe, path);
    let chunked = matches!(unievent_open::detect(path.to_str().unwrap(), None).unwrap(), unievent_open::Kind::Raw | unievent_open::Kind::Dat | unievent_open::Kind::Aedat4 | unievent_open::Kind::Hdf5);
    let ok_stream = if chunked { !d.stream_refused && d.stream_n == n && d.stream == want && d.stream_ledger == ledger } else { d.stream_refused };
    let ok_whole = d.whole_n == n && d.whole == want && d.whole_ledger == ledger;
    let ok_records = d.records_n == n && d.records == want && d.records_ledger == ledger;
    let row = format!("| {name} | {n} | {} | {} | {} | {} | {}, {}, {} | {} | {} | {} |
", d.stream_n, d.whole_n, d.records_n, d.chunks, d.stream == want, d.whole == want, d.records == want, d.whole_ledger == ledger, d.stream_ledger == ledger, d.records_ledger == ledger);
    (row, ok_stream && ok_whole && ok_records)
}

#[test]
fn small_recording_through_c_matches_the_rust_reader() {
    let (row, ok) = through_c(&dump_exe(), &small_fixture(), "hand_wave2_6chunks.raw");
    assert!(ok, "C_EVENTS_AND_ALL_THREE_LEDGERS_MUST_MATCH_RUST:
{TABLE_HEAD}{row}");
}

#[test]
#[ignore = "reads the 23 reference recordings; run by the C ABI step of cargo xtask ci in release"]
fn fixtures_through_c_match_the_rust_reader() {
    let root = PathBuf::from(std::env::var("EVENT_VISION_SDK_OPENEB_REF").expect("EVENT_VISION_SDK_OPENEB_REF names the reference data root"));
    let exe = dump_exe();
    let mut table = String::from(TABLE_HEAD);
    let mut bad = Vec::new();
    for f in FIXTURES {
        let (row, ok) = through_c(&exe, &root.join(f), f);
        table.push_str(&row);
        if !ok {
            bad.push(f);
        }
    }
    std::fs::write(scratch("fixtures").join("fixture_table.md"), &table).unwrap();
    println!("{table}");
    assert!(bad.is_empty(), "C_FIXTURES_MUST_MATCH_RUST: {bad:?}
{table}");
}

#[test]
#[ignore = "AddressSanitizer needs an unlimited address space; run by cargo xtask sanitize"]
fn asan_example_is_clean() {
    let dir = scratch("asan");
    let exe = dir.join("polarity-asan");
    build("gcc", "c11", &[crate_dir().join("examples/polarity.c")], &exe, &["-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-fno-omit-frame-pointer"]);
    let out = dir.join("out.npz");
    let o = Command::new(&exe).arg(small_fixture()).arg(&out).env("ASAN_OPTIONS", "detect_leaks=1:halt_on_error=1:exitcode=23").output().unwrap();
    let err = String::from_utf8_lossy(&o.stderr);
    println!("{}{err}", String::from_utf8_lossy(&o.stdout));
    let text = String::from_utf8_lossy(&o.stdout);
    assert!(o.status.success() && !err.contains("ERROR: ") && text.contains("open handles: 0\n"), "ASAN_MUST_REPORT_NOTHING: {:?} {err}", o.status);
}
