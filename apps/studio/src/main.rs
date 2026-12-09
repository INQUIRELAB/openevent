//! Studio: streams the live GenX320 (`event-vision-sdk-studio`) or plays a recording (`event-vision-sdk-studio FILE.raw`) into the browser interface
//! (hello, binary display frames and Representations tiles, meters, events, commands; clips,
//! snapshots, storage and sensor over HTTP).

#![cfg_attr(not(target_os = "linux"), allow(dead_code, unused_imports))]

mod cameras;
mod clips;
mod conns;
mod engine;
mod filecur;
mod files;
mod guard;
mod imx636;
mod live;
mod noise;
mod ownership;
mod player;
mod perf;
mod replay;
mod netsrc;
mod ring;
mod sensor;
mod snap;
mod state;
mod trigger;
mod viewpool;
mod views;

use axum::body::Body;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{DefaultBodyLimit, Path, Query, State};
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use clips::{Clips, Kind};
use engine::{lock, now_utc, Cpu};
use futures_util::{SinkExt, StreamExt};
use player::{Cmd, Src};
use serde_json::{json, Value};
use state::{Shared, HIST};
use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::mpsc::{SyncSender, TrySendError};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use trigger::{TrigCfg, Trigger};

/// The calm page (the default) and the classic layout, both served from `web/`.
const INDEX: &[u8] = include_bytes!("../web/index.html");
const CLASSIC: &[u8] = include_bytes!("../web/classic.html");
/// A bare live view with no mock parts, for checks.
const BASIC: &[u8] = include_bytes!("../web/basic.html");

/// Test scratch follows the host temporary directory, including TMPDIR on shared build hosts.
#[cfg(test)]
fn test_root() -> PathBuf {
    let root = std::env::temp_dir().join("event-vision-sdk-studio-tests");
    std::fs::create_dir_all(&root).unwrap();
    root
}

static MEMORY_LOCK: std::sync::OnceLock<Value> = std::sync::OnceLock::new();

#[cfg(target_os = "linux")]
fn lock_memory() -> Result<(), String> {
    // SAFETY: mlockall takes flags only.
    if unsafe { libc::mlockall(libc::MCL_CURRENT) } != 0 {
        return Err(format!("mlockall(MCL_CURRENT): {}", std::io::Error::last_os_error()));
    }
    // SAFETY: as above.
    if unsafe { libc::mlockall(libc::MCL_CURRENT | libc::MCL_FUTURE | libc::MCL_ONFAULT) } != 0 {
        return Err(format!("mlockall(MCL_FUTURE | MCL_ONFAULT): {}", std::io::Error::last_os_error()));
    }
    Ok(())
}

struct Opts {
    file: Option<PathBuf>,
    port: u16,
    bind: Option<String>,
    data: PathBuf,
    dev: String,
    nbuf: u32,
    mask: Option<PathBuf>,
    web: Option<PathBuf>,
    access_key_file: Option<PathBuf>,
    allow_hosts: Vec<String>,
    max_conns: usize,
    ws_idle_s: u64,
    probe: bool,
    render: Option<(PathBuf, u32, u32, usize)>,
    request: unievent_open::Request,
}

fn usage(status: i32) -> ! {
    eprintln!(
        "usage: event-vision-sdk-studio [FILE | --source URI] [--port 8070] [--bind ADDR] [--data DIR] [--dev /dev/video0|imx636[:SERIAL]|replay:FILE|udp://HOST:PORT|tcp://HOST:PORT|aestream://HOST:PORT|ros2-dvs://HOST:PORT] [--nbuf 32] [--web index.html]\n\
         \x20                      [--mask FILE.csv]   with --source imx636: sensor pixels to mask, one x,y per line (at most 64)\n\
         \x20                      [--access-key-file PATH] [--allow-host NAME]...\n\
         \x20                      [--max-connections 64] [--ws-idle-secs 600]\n\
         \x20                      [--format F] [--stream NAME] [--geometry WxH] [--columns xytp] [--chip C] [--convention jaer|raw] [--time-unit U] [--timestamp-unit U]\n\
         \x20      event-vision-sdk-studio --probe FILE [file options]   open FILE as file mode does; print its event count and sha256\n\
         \x20      event-vision-sdk-studio --render-frames OUT FILE [--fps 30] [--window-us 33000] [--max-frames N]   write the polarity frames Studio draws as raw RGB\n\
         URI is any source event-vision-sdk opens (see `event-vision-sdk sources`): a file, camera:N, genx320:DEV, imx636[:SERIAL] (USB, any OS), replay:FILE, synthetic:, or a plug-in source.\n\
         FILE is any recording the SDK opens (RAW, DAT, AEDAT, HDF5, MCAP, ROS, NumPy, ATIS). Without FILE it opens the live GenX320. Open http://<host>:<port>/ in a browser."
    );
    std::process::exit(status)
}

fn defaults() -> Opts {
    Opts { file: None, port: 8070, bind: None, data: PathBuf::from("studio_data"), dev: "/dev/video0".into(), nbuf: 32, mask: None, web: None, access_key_file: None, allow_hosts: Vec::new(), max_conns: 64, ws_idle_s: 600, probe: false, render: None, request: Default::default() }
}

fn source_arg(o: &mut Opts, uri: &str) -> Result<(), String> {
    let r = unievent_open::sources::resolve(uri).map_err(|e| e.to_string())?;
    match r.scheme.as_str() {
        "camera" | "genx320" => o.dev = r.target,
        "replay" | "video" => o.dev = format!("{}:{}", r.scheme, r.target),
        "file" => o.file = Some(PathBuf::from(r.target)),
        s if netsrc::is_network(&format!("{s}:{}", r.target)) => o.dev = format!("{s}:{}", r.target),
        _ if !r.live => o.file = Some(PathBuf::from(uri)),
        s => return Err(format!("Studio cannot stream the live source '{s}:' in this build")),
    }
    Ok(())
}

fn opts() -> Opts {
    let mut o = defaults();
    let a: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    let val = |i: usize| a.get(i + 1).cloned().unwrap_or_else(|| usage(2));
    while i < a.len() {
        match a[i].as_str() {
            "--port" => o.port = val(i).parse().unwrap_or_else(|_| usage(2)),
            "--bind" => o.bind = Some(val(i)),
            "--data" => o.data = PathBuf::from(val(i)),
            "--dev" => o.dev = val(i),
            "--nbuf" => o.nbuf = val(i).parse().unwrap_or_else(|_| usage(2)),
            "--mask" => o.mask = Some(PathBuf::from(val(i))),
            "--web" => o.web = Some(PathBuf::from(val(i))),
            "--access-key-file" => o.access_key_file = Some(PathBuf::from(val(i))),
            "--allow-host" => o.allow_hosts.push(val(i)),
            "--max-connections" => o.max_conns = val(i).parse().ok().filter(|n| *n >= 1).unwrap_or_else(|| usage(2)),
            "--ws-idle-secs" => o.ws_idle_s = val(i).parse().ok().filter(|n| *n >= 1).unwrap_or_else(|| usage(2)),
            "--probe" => {
                o.probe = true;
                i += 1;
                continue;
            }
            "--source" if a.get(i + 1).is_some_and(|v| live::imx636_serial(v).is_some()) => o.dev = val(i),
            "--source" => {
                if let Err(e) = source_arg(&mut o, &val(i)) {
                    eprintln!("{e}");
                    std::process::exit(2)
                }
            }
            "--render-frames" => o.render = Some((PathBuf::from(val(i)), 30, 33_000, usize::MAX)),
            "--fps" => if let Some(r) = o.render.as_mut() { r.1 = val(i).parse().ok().filter(|n| [5, 10, 15, 20, 30, 60].contains(n)).unwrap_or_else(|| usage(2)) } else { usage(2) },
            "--window-us" => if let Some(r) = o.render.as_mut() { r.2 = val(i).parse().ok().filter(|n| (1_000..=1_000_000).contains(n)).unwrap_or_else(|| usage(2)) } else { usage(2) },
            "--max-frames" => if let Some(r) = o.render.as_mut() { r.3 = val(i).parse().ok().filter(|n| *n > 0).unwrap_or_else(|| usage(2)) } else { usage(2) },
            "--format" => o.request.format = Some(val(i)),
            "--stream" => o.request.stream = Some(val(i)),
            "--geometry" => o.request.geometry = Some(val(i).split_once('x').and_then(|(w, h)| Some((w.parse().ok()?, h.parse().ok()?))).unwrap_or_else(|| usage(2))),
            "--columns" => o.request.columns = Some(val(i)),
            "--chip" => o.request.chip = Some(val(i)),
            "--convention" => o.request.convention = Some(val(i)),
            "--time-unit" => o.request.time_unit = Some(val(i)),
            "--timestamp-unit" => o.request.timestamp_unit = Some(val(i)),
            "-h" | "--help" => usage(0),
            "-V" | "--version" => {
                println!("Studio {}", env!("CARGO_PKG_VERSION"));
                std::process::exit(0);
            }
            f if !f.starts_with("--") && o.file.is_none() => {
                o.file = Some(PathBuf::from(f));
                i += 1;
                continue;
            }
            _ => usage(2),
        }
        i += 2;
    }
    o
}

#[derive(Clone)]
struct App {
    sh: Arc<Shared>,
    clips: Arc<Clips>,
    trig: Arc<Mutex<Trigger>>,
    player: Arc<Mutex<SyncSender<Cmd>>>,
    file: Option<PathBuf>,
    web: Option<PathBuf>,
}

const BUSY: &str = "Studio is busy. Try again in a moment.";
const PLAYER_BUSY: &str = "The player is busy. This change was not accepted; try again in a moment.";
// The owner keeps applying an admitted change after its six-second answer deadline.
const SENSOR_PENDING: &str = "The sensor has not answered yet. Studio goes on applying the change.";

impl App {
    fn play(&self, c: Cmd) -> Result<(), String> {
        let c = match c {
            Cmd::Open(src) => Cmd::AdmittedOpen(src, self.sh.heavy.clone().try_acquire_owned().map_err(|_| BUSY.to_string())?),
            c => c,
        };
        let error = match lock(&self.player).try_send(c) {
            Ok(()) => return Ok(()),
            Err(TrySendError::Full(_)) => ("player_busy", PLAYER_BUSY),
            Err(TrySendError::Disconnected(_)) => ("player_down", "The player stopped working. Restart Studio."),
        };
        self.sh.event("error", error.0, error.1, json!({}));
        Err(error.1.into())
    }
}

fn spawn(name: &str, f: impl FnOnce() + Send + 'static) {
    std::thread::Builder::new().name(name.into()).spawn(f).expect("thread");
}

/// The largest TCP payload one segment of a Studio connection carries. Some overlay and VPN network paths
/// drop full-size IP packets (observed at 1,395 bytes): clamping MSS to 1,200 keeps every WebSocket segment
/// below that threshold in both directions, since the listener's limit governs both its SYN-ACK and sends.
#[cfg(target_os = "linux")]
const MAX_SEGMENT: libc::c_int = 1_200;

#[cfg(target_os = "linux")]
fn clamp_segments(l: &tokio::net::TcpListener) -> std::io::Result<()> {
    use std::os::fd::AsRawFd;
    let v = MAX_SEGMENT;
    let len = std::mem::size_of_val(&v) as libc::socklen_t;
    // SAFETY: a valid socket descriptor and a c_int option value of the stated length
    let r = unsafe { libc::setsockopt(l.as_raw_fd(), libc::IPPROTO_TCP, libc::TCP_MAXSEG, &v as *const libc::c_int as *const libc::c_void, len) };
    if r == 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error())
    }
}

fn main() {
    let helper_args: Vec<String> = std::env::args().skip(1).collect();
    if unievent_usb_host::wants(&helper_args) {
        std::process::exit(unievent_usb_host::main_status(&helper_args));
    }
    // glibc gives each thread that allocates its own 64 MiB arena; packets made on one thread and freed on another left
    // about 480 MB resident on the Pi after a busy hour. Two arenas, and the meters thread trims freed pages back.
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    unsafe {
        libc::mallopt(libc::M_ARENA_MAX, 2);
    }
    let o = opts();
    if let Some(f) = &o.file {
        filecur::set_startup(std::fs::canonicalize(f).unwrap_or_else(|_| f.clone()), o.request.clone());
    }
    if let Some((out, fps, window_us, max)) = &o.render {
        let f = o.file.clone().unwrap_or_else(|| usage(2));
        match render_frames(&f, out, *fps, *window_us, *max) {
            Ok(n) => {
                println!("{n} frames of 320x320 RGB written to {}", out.display());
                std::process::exit(0)
            }
            Err(e) => {
                eprintln!("{}: {e}", f.display());
                std::process::exit(1)
            }
        }
    }
    if o.probe {
        let f = o.file.clone().unwrap_or_else(|| usage(2));
        match filecur::probe(&f) {
            Ok(v) => {
                println!("{v}");
                std::process::exit(0)
            }
            Err(e) => {
                eprintln!("{}: {e}", f.display());
                std::process::exit(1)
            }
        }
    }
    let live = o.file.is_none();
    let network = live && netsrc::is_network(&o.dev);
    let usb = live && live::imx636_serial(&o.dev).is_some();
    let mask = o.mask.as_deref().map(|p| if usb { live::imx636_mask_file(p) } else { Err("--mask is for --source imx636".into()) }).transpose().unwrap_or_else(|e: String| {
        eprintln!("{e}");
        std::process::exit(2)
    });
    let replay = live && (o.dev.starts_with("replay:") || o.dev.starts_with("video:") || network || usb);
    // No camera worker, sensor transaction, or retry can run before both canonical locks are owned.
    let _ownership = if live && !replay {
        Some(ownership::CameraOwnership::acquire().unwrap_or_else(|error| {
            eprintln!("camera ownership denied: {error}");
            std::process::exit(75)
        }))
    } else { None };
    ownership::audit("binary_launch", json!({"live_camera": live && !replay}));
    #[cfg(target_os = "linux")]
    if live && !replay {
        let locked = lock_memory();
        if let Err(e) = &locked {
            eprintln!("{} memory lock failed: {e}; the capture path can wait on the SD card for pages", crate::engine::now_utc());
        }
        let _ = MEMORY_LOCK.set(json!({"locked": locked.is_ok(), "error": locked.err()}));
    }
    let data = o.data.clone();
    let _ = std::fs::create_dir_all(data.join("imports"));
    let sh = Shared::new(data, live);
    lock(&sh.noise).imx636_file = mask.unwrap_or_default();
    if replay { lock(&sh.source).kind = if network { "network" } else if usb { "live" } else if o.dev.starts_with("video:") { "video" } else { "replay" }.into(); }
    sh.ws_idle_ms.store(o.ws_idle_s.saturating_mul(1000), Relaxed);
    let _ = std::fs::create_dir_all(snap::snap_dir(&sh));
    let clips = Clips::new(sh.clone());
    // saved trigger settings pass the same checks as `trigger.set`; a value out of range falls back to the defaults
    let tcfg = TrigCfg::from_saved(lock(&sh.persist).trigger.as_ref());
    let trig = Arc::new(Mutex::new(Trigger::new(tcfg)));
    let (ptx, prx) = std::sync::mpsc::sync_channel(64);
    {
        let sh = sh.clone();
        spawn("player", move || player::run(sh, prx));
    }
    if live && !replay {
        let sh = sh.clone();
        spawn("sensor", move || sensor::owner(sh));
    }
    let live_thread = Arc::new(Mutex::new(None));
    if let Some(f) = &o.file {
        let f = std::fs::canonicalize(f).unwrap_or_else(|_| f.clone());
        lock(&clips.extra_files).push(f.clone());
        let name = f.file_name().map_or_else(|| f.display().to_string(), |n| n.to_string_lossy().into_owned());
        sh.set_source(|s| *s = state::SourceInfo { kind: "file".into(), name, state: "playing".into(), geometry: [320, 320], path: Some(f.display().to_string()), ..Default::default() });
        let _ = ptx.send(Cmd::Open(Src::File(f)));
    } else {
        let (sh, c, t, dev, nbuf) = (sh.clone(), clips.clone(), trig.clone(), o.dev.clone(), o.nbuf);
        *lock(&live_thread) = Some(std::thread::Builder::new().name("live".into())
            .spawn(move || live::run(sh, c, t, dev, nbuf)).expect("live thread"));
    }
    {
        let c = clips.clone();
        spawn("clips", move || c.run());
    }
    {
        let (sh, c, t) = (sh.clone(), clips.clone(), trig.clone());
        spawn("meters", move || meters(sh, c, t));
    }
    if live && lock(&clips.write_rate).is_none() {
        // the medium's sustained write rate, measured once and kept
        let c = clips.clone();
        spawn("calibrate", move || {
            std::thread::sleep(Duration::from_secs(5));
            if let Err(e) = c.calibrate() {
                eprintln!("write-rate probe failed: {e}");
            }
        });
    }
    let app = App { sh, clips, trig, player: Arc::new(Mutex::new(ptx)), file: o.file.clone(), web: o.web.clone() };
    let bind = o.bind.clone().unwrap_or_else(|| "127.0.0.1".into());
    let key = o.access_key_file.as_ref().map(|p| {
        let text = std::fs::read_to_string(p).map_err(|e| format!("cannot read the access key file {}: {e}", p.display()))?;
        guard::clean_key(&text).map_err(|e| format!("{}: {e}", p.display()))
    }).transpose().unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(2)
    });
    let guard = Arc::new(guard::Guard::new(&bind, &o.allow_hosts, key));
    let rt = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().expect("runtime");
    rt.block_on(async move {
        let router = router(app.clone(), guard.clone());
        // SIGTERM (the boot service giving the camera to another job) or Ctrl-C: running recordings end and are
        // saved before Studio exits
        tokio::spawn(async move {
            let fatal = stop_requested(&app.sh).await;
            ownership::audit("binary_stop_intent", json!({"reason": if fatal { "fatal" } else { "signal" }}));
            if fatal {
                // a recording that cannot be saved must not keep the process, and the service restart, waiting
                std::thread::spawn(|| {
                    std::thread::sleep(Duration::from_secs(30));
                    eprintln!("shutdown did not finish in 30 s; exiting");
                    std::process::exit(1)
                });
            }
            app.clips.closing.store(true, Relaxed);
            let c = app.clips.clone();
            let result = tokio::task::spawn_blocking(move || c.shutdown()).await.map_err(|e| e.to_string());
            if let Err(e) = &result { eprintln!("shutdown failed: {e}; unfinished recordings: {}", app.clips.unfinished_ids().join(", ")); }
            // Stop and join acquisition after clips finish, so terminal SDK accounting is retained before exit.
            app.sh.camera_stop.store(true, std::sync::atomic::Ordering::Release);
            // a RAW recording reaches the disk however long that takes; a second stop names what it still lacks
            let again = Arc::new(std::sync::atomic::AtomicBool::new(false));
            let second = again.clone();
            tokio::spawn(async move {
                second_stop().await;
                second.store(true, std::sync::atomic::Ordering::SeqCst);
            });
            let drains = app.sh.raw_drains.clone();
            let drained = tokio::task::spawn_blocking(move || viewpool::drain_recordings(&drains, &again, |n, b| eprintln!("recording: {n} packets ({b} bytes) still to write"))).await;
            if let Ok(Err(declared)) = drained {
                let named: Vec<String> = declared.iter().filter_map(|p| p.as_ref().ok()).map(|p| p.display().to_string()).collect();
                let unwritable: Vec<&String> = declared.iter().filter_map(|p| p.as_ref().err()).collect();
                eprintln!("stopped again before the recording reached the disk; its unwritten packets are named in {}", named.join(", "));
                for why in &unwritable {
                    eprintln!("stopped again before the recording reached the disk; {why}");
                }
                ownership::audit("binary_exit", json!({"status": 1, "unwritten_declared": named, "unwritten_declaration_failed": unwritable}));
                std::process::exit(1);
            }
            let handle = lock(&live_thread).take();
            let live_joined = tokio::task::spawn_blocking(move || join_live(handle, LIVE_JOIN_WAIT)).await.unwrap_or(false);
            if !live_joined { eprintln!("live acquisition did not join cleanly"); }
            // settings still queued for the writer thread reach the disk before the process ends
            let sh = app.sh.clone();
            let flushed = tokio::task::spawn_blocking(move || sh.flush_saves(Duration::from_secs(3))).await.unwrap_or(false);
            if !flushed { eprintln!("the newest settings could not be written before exit"); }
            let status = shutdown_exit_code(&result, fatal || !live_joined);
            ownership::audit("binary_exit", json!({"status": status, "live_joined": live_joined}));
            std::process::exit(status);
        });
        let addr = bind.parse::<std::net::IpAddr>().map(|ip| std::net::SocketAddr::new(ip, o.port).to_string()).unwrap_or_else(|_| format!("{bind}:{}", o.port));
        let listener = match tokio::net::TcpListener::bind(&addr).await {
            Ok(l) => l,
            Err(e) => {
                eprintln!("cannot listen on {addr}: {e}");
                std::process::exit(1);
            }
        };
        #[cfg(target_os = "linux")]
        if let Err(e) = clamp_segments(&listener) {
            eprintln!("cannot limit the TCP segment size: {e}");
        }
        let addr = listener.local_addr().expect("bound listener address");
        if !addr.ip().is_loopback() {
            eprintln!("WARNING: bind address {addr} is not loopback; Studio can be reached from other machines.");
        }
        if guard.has_key() {
            eprintln!("An access key is required: open the page once as /?key=<the key in the key file>.");
        }
        eprintln!("Studio on http://{addr}/ ({})", if live { "live camera".to_string() } else { format!("file {}", o.file.as_ref().map_or(String::new(), |f| f.display().to_string())) });
        let _ = conns::serve(conns::Capped::new(listener, o.max_conns), router).await;
    });
}

fn render_frames(f: &std::path::Path, out: &std::path::Path, fps: u32, window_us: u32, max: usize) -> Result<usize, String> {
    use player::Cursor;
    use std::io::Write;
    let mut c = filecur::FileCursor::open(f)?;
    let (w, h) = c.geometry();
    let fit = player::Fit::new(w, h);
    let mut r = engine::Renderer::new(320, 320);
    let cfg = engine::RenderCfg { window_us, display_hz: fps, ..Default::default() };
    let period = cfg.period_us();
    let theme = snap::Theme::from_json(None);
    if std::fs::canonicalize(out).ok().is_some_and(|o| std::fs::canonicalize(f).ok() == Some(o)) {
        return Err(format!("{}: the output is the input recording; name a new file", out.display()));
    }
    let created = std::fs::OpenOptions::new().write(true).create_new(true).open(out);
    let mut file = std::io::BufWriter::new(created.map_err(|e| format!("{}: {e}; render output is written only to a new file", out.display()))?);
    let (mut t, t1) = c.span();
    let mut n = 0;
    loop {
        t = (t + period).min(t1);
        c.feed(t, &mut |x, y, p, tt| {
            let (x, y) = fit.map(x, y);
            r.acc.push(x, y, p, tt)
        });
        r.advance(t);
        let (plane, _) = r.main_plane_step(&cfg, t, period);
        let (_, _, rgb) = snap::to_rgb(&plane, &theme, 1);
        file.write_all(&rgb).map_err(|e| e.to_string())?;
        n += 1;
        if t >= t1 || n >= max {
            break;
        }
    }
    file.flush().map_err(|e| e.to_string())?;
    Ok(n)
}

async fn sources_http() -> Json<Value> {
    let list: Vec<Value> = unievent_open::sources::sources().into_iter().map(|s| json!({
        "scheme": s.scheme, "aliases": s.aliases, "live": s.live, "description": s.description, "example": s.example,
        "origin": s.origin, "available": s.available.is_ok(), "why_not": s.available.err(),
    })).collect();
    Json(json!({ "sources": list }))
}

/// Every route, behind the access checks of [`guard`].
fn router(app: App, guard: Arc<guard::Guard>) -> Router {
    Router::new()
        .route("/", get(index))
        .route("/index.html", get(index))
        .route("/classic", get(classic))
        .route("/classic/", get(classic))
        .route("/basic", get(|| async { ([(header::CONTENT_TYPE, "text/html; charset=utf-8")], BASIC) }))
        .route("/healthz", get(|| async { "ok" }))
        .route("/readyz", get(ready_http))
        .route("/ws/v1", get(ws))
        .route("/api/v1/state", get(state_http))
        .route("/api/v1/cmd", post(cmd_http))
        .route("/api/v1/snapshots", get(snaps).post(snap_upload).layer(DefaultBodyLimit::max(17 << 20)))
        .route("/api/v1/snapshots/{name}", get(snap_file).delete(snap_delete))
        .route("/api/v1/clips", get(clip_list))
        .route("/api/v1/clips/{id}", get(clip_get).delete(clip_delete))
        .route("/api/v1/clips/{id}/thumb.png", get(clip_thumb))
        .route("/api/v1/clips/{id}/download", get(clip_download))
        .route("/api/v1/clips/{id}/verify", get(clip_verify))
        .route("/api/v1/imports", post(import).layer(DefaultBodyLimit::disable()))
        .route("/api/v1/storage", get(storage))
        .route("/api/v1/sensor", get(sensor_get))
        .route("/api/v1/cameras", get(cameras_get))
        .route("/camera.js", get(|| async { ([(header::CONTENT_TYPE, "text/javascript; charset=utf-8"), (header::CACHE_CONTROL, "no-cache")], cameras::SCRIPT) }))
        .route("/api/v1/sources", get(sources_http))
        .with_state(app)
        .layer(axum::middleware::from_fn_with_state(guard, guard::check))
}

/// Availability of the HTTP listener is separate from fresh camera events in this acquisition generation.
async fn ready_http(State(app): State<App>) -> Response {
    let sh = &app.sh;
    // Live publication holds this mutex while it resets or advances the generation's readiness fields.
    let source = lock(&sh.source);
    let generation = sh.camera_generation.load(Relaxed);
    let started = sh.camera_generation_started_mono_us.load(Relaxed);
    let packets = sh.camera_packets.load(Relaxed);
    let last_packet = sh.camera_last_packet_mono_us.load(Relaxed);
    let events = sh.camera_events.load(Relaxed);
    let last_event = sh.camera_last_event_mono_us.load(Relaxed);
    let now = sh.mono_us();
    let ready = app.file.is_none() && (source.kind == "live" || source.kind == "network")
        && last_packet >= started && last_event >= started
        && ownership::ready(generation, packets, last_packet, events, last_event, now, &source.state);
    let mut value = ownership::identity().value.clone();
    value.as_object_mut().expect("identity object").extend(json!({"ready": ready,
        "camera_generation": generation, "camera_generation_started_mono_us": started,
        "camera_packets": packets, "last_packet_mono_us": last_packet,
        "camera_events": events, "camera_last_event_mono_us": last_event,
        "source_events": sh.source_events.load(Relaxed),
        "mono_us": now, "freshness_ms": ownership::FRESHNESS_MS,
        "source_state": source.state, "source_kind": source.kind}).as_object().unwrap().clone());
    (if ready { StatusCode::OK } else { StatusCode::SERVICE_UNAVAILABLE }, Json(value)).into_response()
}

/// Waits for SIGTERM (the boot service giving the camera to another job), Ctrl-C, or Studio's own request to exit
/// ([`Shared::fatal`]); true for the last.
async fn stop_requested(sh: &Shared) -> bool {
    let signal = async {
        #[cfg(unix)]
        {
            use tokio::signal::unix::{signal, SignalKind};
            match signal(SignalKind::terminate()) {
                Ok(mut term) => {
                    tokio::select! {
                        _ = tokio::signal::ctrl_c() => {}
                        _ = term.recv() => {}
                    }
                }
                Err(_) => {
                    let _ = tokio::signal::ctrl_c().await;
                }
            }
        }
        #[cfg(not(unix))]
        let _ = tokio::signal::ctrl_c().await;
    };
    tokio::select! {
        _ = signal => false,
        _ = sh.fatal_notify.notified() => true,
    }
}

/// A stop signal after the first: Ctrl-C or SIGTERM again.
async fn second_stop() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{signal, SignalKind};
        if let Ok(mut term) = signal(SignalKind::terminate()) {
            tokio::select! {
                _ = tokio::signal::ctrl_c() => {}
                _ = term.recv() => {}
            }
            return;
        }
    }
    let _ = tokio::signal::ctrl_c().await;
}

/// How long shutdown waits for the live thread before saving settings: its session finish is bounded at 3 s, a camera
/// read that blocks is not.
const LIVE_JOIN_WAIT: Duration = Duration::from_secs(6);

/// Joins the live thread within `wait`; false, leaving it running, when it did not finish in time or panicked.
fn join_live(handle: Option<std::thread::JoinHandle<()>>, wait: Duration) -> bool {
    let Some(h) = handle else { return true };
    let end = Instant::now() + wait;
    while !h.is_finished() {
        if Instant::now() >= end { return false; }
        std::thread::sleep(Duration::from_millis(10));
    }
    h.join().is_ok()
}

/// 0 when every recording was saved and Studio did not ask to exit; else 1.
fn shutdown_exit_code(result: &Result<(u64, u64), String>, fatal: bool) -> i32 {
    if !fatal && matches!(result, Ok((_, 0))) { 0 } else { 1 }
}

fn memory_meter(sh: &Shared, recent: &mut VecDeque<u64>) -> Value {
    let ring = {
        let r = lock(&sh.ring);
        json!({ "name": "ring", "region": ring::RING_REGION, "cap_bytes": r.max_bytes, "allocated_bytes": r.bytes, "overflow_policy": "evict_oldest", "overflows": r.evicted_bytes,
            "map_failures": ring::RING_MAP_FAILURES.load(Relaxed) })
    };
    let mut memory = json!({ "capacities": [ring] });
    if let Some((slots, ceiling)) = lock(&sh.slot_meter).clone() {
        recent.push_back(slots.take_recent_largest_packet_bytes());
        while recent.len() > 100 {
            recent.pop_front();
        }
        memory["session_slots"] = json!({
            "slot_written_high_water_bytes": slots.written_high_water_bytes(), "slot_resident_estimate_bytes": slots.resident_estimate_bytes(),
            "slot_ceiling_bytes": ceiling, "slot_page_returns": slots.returns(), "slot_page_return_failures": slots.return_failures(),
            "slot_map_failures": slots.map_failures(),
            "slot_largest_packet_bytes": slots.largest_packet_bytes(), "slot_largest_packet_bytes_10s": recent.iter().max(),
            "slot_mapping_name": "[anon:event-vision-sdk-session-slots]",
        });
    }
    memory
}

/// The meters message at 10 Hz, and the 60 s rate history.
fn meters(sh: Arc<Shared>, clips: Arc<Clips>, trig: Arc<Mutex<Trigger>>) {
    let mut cpu = Cpu::new();
    let mut storage = json!(null);
    let mut storage_at: Option<Instant> = None;
    let (mut seq0, mut fps_t, mut fps) = (sh.seq.load(Relaxed), Instant::now(), 0u32);
    let mut tick = Instant::now();
    let mut recent_packets = VecDeque::new();
    loop {
        tick += Duration::from_millis(100);
        let now = Instant::now();
        if tick > now {
            std::thread::sleep(tick - now);
        } else {
            tick = now;
        }
        let t_s = sh.t0.elapsed().as_secs_f64();
        cpu.sample(t_s);
        #[cfg(all(target_os = "linux", target_env = "gnu"))]
        if fps_t.elapsed() >= Duration::from_secs(1) && (t_s as u64) % 10 == 0 {
            unsafe {
                libc::malloc_trim(0);
            }
        }
        if storage_at.is_none_or(|t| t.elapsed() >= Duration::from_secs(2)) {
            storage = clips.storage_json();
            storage_at = Some(Instant::now());
        }
        if fps_t.elapsed() >= Duration::from_secs(1) {
            let s = sh.seq.load(Relaxed);
            fps = (s.wrapping_sub(seq0) as f64 / fps_t.elapsed().as_secs_f64()).round() as u32;
            seq0 = s;
            fps_t = Instant::now();
        }
        let ls = lock(&sh.live_stats).clone();
        let mut tr = lock(&sh.transport).clone();
        if sh.live && tr.mode == "live" {
            // the live picture's rates are the live lane's: the sensor's before the filter, and what is shown
            (tr.ev_s, tr.on_s, tr.shown_s, tr.bw_mbps) = (ls.ev_s, ls.on_s, ls.shown_s, ls.bw_mbps);
        }
        {
            let mut h = lock(&sh.hist);
            if h.len() >= HIST {
                h.pop_front();
            }
            h.push_back(if sh.live { [ls.ev_s, ls.on_s] } else { [tr.ev_s, tr.on_s] });
        }
        let ring = {
            let r = lock(&sh.ring);
            let span = r.span();
            json!({ "bytes": r.bytes, "max_bytes": r.max_bytes, "max_s": r.max_us as f64 / 1e6, "t0_us": span.map(|s| s.0), "t1_us": span.map(|s| s.1),
                    "seconds": span.map_or(0.0, |s| (s.1 - s.0) as f64 / 1e6), "segments": r.segs.len(), "evicted_bytes": r.evicted_bytes, "lost_seqs": r.lost_seqs, "uncertain": r.uncertain })
        };
        let ledger = lock(&sh.ledger).json(sh.live);
        let sensor_rev = sensor_rev(&sh);
        let m = json!({
            "t": "meters", "mono_us": sh.mono_us(), "utc": now_utc(), "live": sh.live,
            "source": lock(&sh.source).clone(), "stats": ls, "transport": tr, "fps": fps,
            "rec": clips.active(), "building": *lock(&clips.building), "trigger": lock(&trig).status(lock(&sh.live_stats).t_newest_us),
            "storage": storage, "ring": ring, "memory": memory_meter(&sh, &mut recent_packets), "ledger": ledger, "lists_rev": sh.lists_rev.load(Relaxed),
            "views_clients": sh.views_clients.load(Relaxed), "noise": lock(&sh.noise).json(), "sensor_rev": sensor_rev,
            "process": { "cpu_pct_all": cpu.pct_all, "cpu_pct_core": cpu.pct_core, "rss_mb": cpu.rss_mb, "rss_trend": cpu.trend(), "cores": cpu.cores },
        });
        sh.meters.send_replace(Arc::new(m.to_string()));
    }
}

async fn index(State(app): State<App>) -> Response {
    let body = match &app.web {
        Some(p) => tokio::fs::read(p).await.unwrap_or_else(|_| INDEX.to_vec()),
        None => INDEX.to_vec(),
    };
    ([(header::CONTENT_TYPE, "text/html; charset=utf-8"), (header::CACHE_CONTROL, "no-cache")], body).into_response()
}

async fn classic() -> Response {
    ([(header::CONTENT_TYPE, "text/html; charset=utf-8"), (header::CACHE_CONTROL, "no-cache")], CLASSIC).into_response()
}

/// A fingerprint of the sensor state: a page refetches the state when it changes (another page's write, a camera
/// restart), so it never sends a stale control set back.
fn sensor_rev(sh: &Shared) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    serde_json::to_string(&*lock(&sh.sensor)).unwrap_or_default().hash(&mut h);
    h.finish() & ((1 << 52) - 1)
}

fn state_json(app: &App) -> Value {
    let sh = &app.sh;
    let hist = lock(&sh.hist);
    json!({
        "t": "hello", "proto": 1, "server": "studio", "build": env!("CARGO_PKG_VERSION"), "mono_us": sh.mono_us(), "utc": now_utc(),
        "event_notifications_dropped": 0, "display_frames_omitted": 0, "display_tiles_omitted": 0,
        "live": sh.live, "source": lock(&sh.source).clone(), "render": *lock(&sh.cfg), "views": *lock(&sh.views),
        "sensor": lock(&sh.sensor).clone(), "trigger": lock(&app.trig).cfg.clone(), "transport": lock(&sh.transport).clone(),
        "noise": lock(&sh.noise).json(), "sensor_rev": sensor_rev(sh),
        "ring": { "max_mb": lock(&sh.ring).max_bytes as f64 / 1e6, "seconds": lock(&sh.ring).max_us as f64 / 1e6 },
        "history": { "step_ms": 100, "n": HIST, "ev_s": hist.iter().map(|b| b[0]).collect::<Vec<_>>(), "on_s": hist.iter().map(|b| b[1]).collect::<Vec<_>>() },
        "meters": serde_json::from_str::<Value>(&sh.meters.borrow()).unwrap_or(Value::Null),
        "memory_lock": MEMORY_LOCK.get().cloned().unwrap_or(Value::Null),
    })
}

async fn state_http(State(app): State<App>) -> Json<Value> {
    Json(state_json(&app))
}

fn err(code: StatusCode, msg: &str) -> Response {
    (code, Json(json!({ "ok": false, "error": command_error(msg) }))).into_response()
}

async fn cmd_http(State(app): State<App>, Json(v): Json<Value>) -> Response {
    let op = v.get("op").and_then(Value::as_str).unwrap_or("").to_string();
    let args = v.get("args").cloned().unwrap_or(json!({}));
    let result = admitted_cmd(&app, &op, &args).await;
    match result {
        Ok(r) => Json(json!({ "ok": true, "result": r })).into_response(),
        Err(e) => err(if is_busy(&e) { StatusCode::CONFLICT } else { StatusCode::UNPROCESSABLE_ENTITY }, &e),
    }
}

/// Heavy work and the sensor owner refuse at once with their own busy answer.
fn is_busy(message: &str) -> bool {
    message == BUSY || message == sensor::SENSOR_BUSY || message == PLAYER_BUSY || message == SENSOR_PENDING
}

fn command_error(message: &str) -> Value {
    json!({"code": if is_busy(message) { "busy" } else if message == clips::VERIFY_UNSUPPORTED { "unsupported_kind" } else { "bad_request" }, "message": message})
}

async fn blocking<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> Result<T, String> {
    tokio::task::spawn_blocking(f).await.map_err(|e| e.to_string())
}

async fn small_read<T: Send + 'static>(sh: &Shared, f: impl FnOnce() -> T + Send + 'static) -> Result<T, String> {
    small_read_with_deadline(sh, Duration::from_secs(10), f).await
}

async fn small_read_with_deadline<T: Send + 'static>(sh: &Shared, deadline: Duration, f: impl FnOnce() -> T + Send + 'static) -> Result<T, String> {
    let slot = sh.read_slots.clone().try_acquire_owned().map_err(|_| BUSY.to_string())?;
    let task = tokio::task::spawn_blocking(move || { let _slot = slot; f() });
    tokio::time::timeout(deadline, task).await.map_err(|_| BUSY.to_string())?.map_err(|e| e.to_string())
}

async fn heavy(sh: &Shared) -> Result<tokio::sync::OwnedSemaphorePermit, String> {
    sh.heavy.clone().try_acquire_owned().map_err(|_| BUSY.to_string())
}

async fn heavy_blocking<T: Send + 'static>(sh: &Shared, f: impl FnOnce() -> T + Send + 'static) -> Result<T, String> {
    let permit = heavy(sh).await?;
    blocking(move || { let _permit = permit; f() }).await
}

async fn admitted_cmd(app: &App, op: &str, args: &Value) -> Result<Value, String> {
    run_cmd(app, op, args).await
}

/// A sensor time argument in microseconds: a finite number within about 31 years of zero.
fn arg_i64(a: &Value, k: &str) -> Result<i64, String> {
    opt_i64(a, k)?.ok_or(format!("{k} is missing"))
}

fn opt_i64(a: &Value, k: &str) -> Result<Option<i64>, String> {
    match a.get(k) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => match v.as_i64().or_else(|| v.as_f64().filter(|x| x.is_finite() && x.abs() < 1e15).map(|x| x.round() as i64)) {
            Some(x) if x.unsigned_abs() < 1_000_000_000_000_000 => Ok(Some(x)),
            _ => Err(format!("{k} must be a time in microseconds")),
        },
    }
}

async fn run_cmd(app: &App, op: &str, a: &Value) -> Result<Value, String> {
    let sh = &app.sh;
    let mode = lock(&sh.transport).mode;
    match op {
        // Test commands stay admitted until their test explicitly releases them.
        #[cfg(test)]
        "test.slow_disk" | "test.slow_sensor" | "test.slow_view" => {
            regression_tests::gated_command(a).await;
            Ok(json!({ "released": true }))
        }
        "render.set" => {
            let c = {
                let mut c = lock(&sh.cfg);
                *c = c.merged(a)?;
                *c
            };
            sh.save(|p| p.render = Some(c));
            Ok(json!(c))
        }
        "views.set" => {
            let v = {
                let mut v = lock(&sh.views);
                *v = v.merged(a)?;
                *v
            };
            sh.save(|p| p.views = Some(v));
            Ok(json!(v))
        }
        "live.pause" => {
            if !sh.live || mode == "ring" {
                app.play(Cmd::Pause)?;
            } else {
                app.play(Cmd::Open(Src::Ring { behind_us: 0, speed: 1.0, play: false }))?;
            }
            Ok(json!({ "paused": true }))
        }
        "live.play" => {
            if !sh.live || mode == "ring" {
                app.play(Cmd::Play)?;
            }
            Ok(json!({ "paused": false }))
        }
        "live.back" => {
            if sh.live {
                app.play(Cmd::Close)?;
            }
            Ok(json!({ "live": sh.live }))
        }
        "live.replay" => {
            if !sh.live {
                return Err("The replay buffer holds the live camera only.".into());
            }
            let behind = a.get("behind_ms").and_then(Value::as_f64).unwrap_or(10_000.0).clamp(0.0, 600_000.0);
            let speed = a.get("speed").and_then(Value::as_f64).unwrap_or(1.0).clamp(0.001, 100.0);
            app.play(Cmd::Open(Src::Ring { behind_us: (behind * 1000.0) as i64, speed, play: a.get("play").and_then(Value::as_bool).unwrap_or(true) }))?;
            Ok(json!({}))
        }
        "player.open" => {
            let id = a.get("id").and_then(Value::as_str).ok_or("id is missing")?.to_string();
            let c = app.clips.clone();
            let (meta, path) = heavy_blocking(&app.sh, move || (c.get(&id), c.file_path(&id))).await?;
            let meta = meta.ok_or("That recording is not ready or no longer exists.")?;
            if meta["kind"] == "file" {
                app.play(Cmd::Open(Src::File(path.ok_or("That file no longer exists.")?)))?;
            } else {
                if meta["status"] == "recording" {
                    return Err("This clip is still being written.".into());
                }
                let parts = app.clips.parts(&meta);
                app.play(Cmd::Open(Src::Clip { meta: meta.clone(), parts }))?;
            }
            Ok(json!({ "id": meta["id"], "name": meta["name"] }))
        }
        "player.close" => {
            match (&app.file, sh.live) {
                (Some(f), false) => app.play(Cmd::Open(Src::File(std::fs::canonicalize(f).unwrap_or_else(|_| f.clone())))),
                _ => app.play(Cmd::Close),
            }?;
            Ok(json!({}))
        }
        "player.play" => {
            app.play(Cmd::Play)?;
            Ok(json!({}))
        }
        "player.pause" => {
            app.play(Cmd::Pause)?;
            Ok(json!({}))
        }
        "player.seek" => {
            app.play(Cmd::Seek(arg_i64(a, "t_us")?))?;
            Ok(json!({}))
        }
        "player.step" => {
            let n = a.get("n").and_then(Value::as_i64).unwrap_or(1).clamp(-1000, 1000) as i32;
            if sh.live && mode == "live" {
                app.play(Cmd::Open(Src::Ring { behind_us: 0, speed: 1.0, play: false }))?;
            }
            app.play(Cmd::Step(n))?;
            Ok(json!({}))
        }
        "player.speed" => {
            let x = a.get("x").and_then(Value::as_f64).ok_or("x is missing")?;
            if !(0.001..=100.0).contains(&x) {
                return Err("Speed must be between 1/1000x and 100x.".into());
            }
            if sh.live && mode == "live" {
                if x > 1.0 {
                    return Err("Live cannot run faster than the camera. Pause or replay first.".into());
                }
                app.play(Cmd::Open(Src::Ring { behind_us: 0, speed: x, play: true }))?;
            } else {
                app.play(Cmd::Speed(x))?;
            }
            Ok(json!({ "x": x }))
        }
        "player.loop" => {
            let on = a.get("on").and_then(Value::as_bool).unwrap_or(true);
            let ab = match (opt_i64(a, "a_us")?, opt_i64(a, "b_us")?) {
                (Some(x), Some(y)) if y > x => Some((x, y)),
                (None, None) => None,
                _ => return Err("Loop needs a_us before b_us.".into()),
            };
            app.play(Cmd::Loop(ab, on))?;
            Ok(json!({}))
        }
        "record.start" => {
            let t = lock(&sh.live_stats).t_display_us;
            let id = app.clips.start(Kind::Manual, t, None, None)?;
            sh.event("info", "record_start", "Recording.", json!({ "ref": { "clip": id } }));
            Ok(json!({ "clip_id": id }))
        }
        "record.stop" => {
            let t = lock(&sh.live_stats).t_newest_us;
            let id = app.clips.stop(None, t, None, None).ok_or("No recording is running.")?;
            Ok(json!({ "clip_id": id }))
        }
        "clip.save_last" => {
            let s = a.get("seconds").and_then(Value::as_f64).unwrap_or(30.0).clamp(1.0, 60.0);
            let now = lock(&sh.live_stats).t_newest_us;
            let lo = lock(&sh.ring).span().map(|r| r.0).ok_or("The replay buffer is empty: no camera data yet.")?;
            let start = (now - (s * 1e6) as i64).max(lo);
            let id = app.clips.start(Kind::Last, start, Some(now), None)?;
            Ok(json!({ "clip_id": id, "seconds": (now - start) as f64 / 1e6 }))
        }
        "clip.verify" => {
            let id = a.get("id").and_then(Value::as_str).ok_or("id is missing")?.to_string();
            let c = app.clips.clone();
            heavy_blocking(&app.sh, move || c.verify(&id)).await?
        }
        "clip.delete" => {
            let id = a.get("id").and_then(Value::as_str).ok_or("id is missing")?.to_string();
            let c = app.clips.clone();
            blocking(move || c.delete(&id)).await??;
            Ok(json!({}))
        }
        "snapshot" => {
            let sh = sh.clone();
            let seq = a.get("seq").and_then(Value::as_u64).map(|s| s as u32);
            let theme = snap::Theme::from_json(a.get("theme"));
            let scale = a.get("scale").and_then(Value::as_u64).unwrap_or(3) as u32;
            heavy_blocking(&app.sh, move || snap::take(&sh, seq, &theme, scale)).await?
        }
        "trigger.set" => {
            if !sh.live && a.get("enabled").and_then(Value::as_bool) == Some(true) {
                return Err("The motion trigger watches the live camera.".into());
            }
            let c = {
                let mut t = lock(&app.trig);
                let c = t.cfg.merged(a)?;
                t.set(c.clone(), sh, &app.clips);
                c
            };
            let v = serde_json::to_value(&c).unwrap_or(Value::Null);
            sh.save(|p| p.trigger = Some(v.clone()));
            Ok(v)
        }
        "trigger.relearn" => {
            lock(&app.trig).relearn();
            Ok(json!({}))
        }
        "ring.set" => {
            // Validate the complete request before changing the ring or saved settings.
            let (mb, s) = {
                let r = lock(&sh.ring);
                let mb = match a.get("max_mb") {
                    None => r.max_bytes as f64 / 1e6,
                    Some(v) => v.as_f64().filter(|x| x.is_finite() && (16.0..=crate::ring::MAX_RING_MB).contains(x)).ok_or(format!("max_mb must be between 16 and {} MB.", crate::ring::MAX_RING_MB))?,
                };
                let s = match a.get("seconds") {
                    None => r.max_us as f64 / 1e6,
                    Some(v) => v.as_f64().filter(|x| x.is_finite() && (5.0..=60.0).contains(x)).ok_or("seconds must be between 5 and 60 seconds.")?,
                };
                (mb, s)
            };
            lock(&sh.ring).set_limits((mb * 1e6) as u64, s);
            sh.save(|p| p.ring = Some(json!({ "max_mb": mb, "seconds": s })));
            Ok(json!({ "max_mb": mb, "seconds": s }))
        }
        "sensor.set" => {
            if !sh.live {
                return Err("Sensor settings are not available for files.".into());
            }
            if imx636_source(sh) {
                let (sh, a) = (sh.clone(), a.clone());
                return blocking(move || imx636::set(&sh, &a)).await?;
            }
            // every write goes through the sensor owner: busy at once when it cannot take more, else a bounded wait
            let adm = sensor::admit(sh)?;
            let mut tickets = Vec::new();
            if let Some(m) = a.get("controls").and_then(Value::as_object) {
                let vals: std::collections::BTreeMap<String, i64> = m.iter().map(|(k, v)| Ok((k.clone(), v.as_f64().ok_or(format!("{k} must be a number"))?.round() as i64))).collect::<Result<_, String>>()?;
                sensor::want_controls(sh, &vals)?;
                tickets.push(adm.ask(sensor::Job::Controls));
            }
            if a.get("stc").is_some() || a.get("stc_ms").is_some() {
                let mode = a.get("stc").and_then(Value::as_str).map(str::to_string).unwrap_or_else(|| lock(&sh.sensor).stc.clone());
                if !unievent_backend_genx320::tx::MODES.contains(&mode.as_str()) {
                    return Err(format!("stc must be one of {:?}", unievent_backend_genx320::tx::MODES));
                }
                let ms = a.get("stc_ms").and_then(Value::as_u64).map(|m| m as u32).unwrap_or_else(|| lock(&sh.sensor).stc_ms);
                if !(1..=100).contains(&ms) {
                    return Err("stc_ms must be between 1 and 100 ms".into());
                }
                {
                    let mut s = lock(&sh.sensor);
                    s.stc = mode.clone();
                    s.stc_ms = ms;
                }
                let p = lock(&sh.sensor).persist();
                sh.save(|ps| ps.sensor = Some(p));
                tickets.push(adm.ask(sensor::Job::Stc));
            }
            if let Some(v) = a.get("afk") {
                let afk = lock(&sh.noise).afk.merged(v)?;
                lock(&sh.noise).afk = afk;
                noise::save(sh);
                tickets.push(adm.ask(sensor::Job::Afk));
            }
            blocking(move || adm.wait(&tickets)).await??;
            Ok(json!(lock(&sh.sensor).clone()))
        }
        "noise.set" => {
            // a picture choice only: the sensor, its mask and every recording stay as they are
            let m = a.get("mode").and_then(Value::as_str).and_then(noise::Mode::parse).ok_or("mode must be clean, max or all")?;
            lock(&sh.noise).mode = m;
            sh.noise_changed();
            // the clips' history names the picture's choice from the next packet on
            sh.sensor_note();
            noise::save(sh);
            Ok(lock(&sh.noise).json())
        }
        "noise.mute" => {
            if !sh.live {
                return Err("The saved camera mask cannot be changed in file mode. Open the live camera first.".into());
            }
            // "Mute stuck pixels": the saved mask on the sensor or not (recordings change with it)
            let on = a.get("on").and_then(Value::as_bool).ok_or("on must be true or false")?;
            // admitted like every sensor change: busy at once while the sensor owner is stalled
            let adm = sensor::can_take(sh)?;
            {
                let mut n = lock(&sh.noise);
                if n.learn.is_some() {
                    return Err("Learn noise is running: wait for it or cancel it first.".into());
                }
                if n.mute != on {
                    n.mute = on;
                    n.want_changed();
                }
            }
            sh.noise_changed();
            noise::save(sh);
            sensor::want_mask(adm);
            Ok(lock(&sh.noise).json())
        }
        "noise.learn" => {
            if !sh.live {
                return Err("Learn noise needs the live camera.".into());
            }
            if lock(&sh.source).state != "streaming" {
                return Err("Learn noise needs the live picture, and the camera is not streaming.".into());
            }
            let adm = sensor::can_take(sh)?;
            {
                let mut n = lock(&sh.noise);
                if n.learn.is_some() {
                    return Err("Learn noise is already running.".into());
                }
                n.new_learn();
            }
            sh.noise_changed();
            // the sensor worker switches the mask off first; its confirmed write starts the counting (sensor.rs)
            sensor::want_mask(adm);
            Ok(json!({ "seconds": (noise::LEARN_SKIP_US + noise::LEARN_US) / 1_000_000 }))
        }
        "noise.cancel" => {
            let had = {
                let mut n = lock(&sh.noise);
                let had = n.learn.take().is_some();
                if had {
                    n.want_changed();
                    n.result = Some(json!({ "ok": false, "kind": "cancel", "message": "Learn noise cancelled. The mask is as it was." }));
                }
                had
            };
            if had {
                sh.noise_changed();
                noise::save(sh);
                // a cancel is never refused: the owner is asked (requests coalesce), and a camera restart after a
                // stalled sensor writes the mask in force anyway
                sensor::request(sh);
            }
            Ok(lock(&sh.noise).json())
        }
        "noise.undo" | "noise.forget" => {
            if !sh.live {
                return Err("The saved camera mask cannot be changed in file mode. Open the live camera first.".into());
            }
            let adm = sensor::can_take(sh)?;
            {
                let mut n = lock(&sh.noise);
                if n.learn.is_some() {
                    return Err("Learn noise is running: wait for it or cancel it first.".into());
                }
                let msg = if op == "noise.undo" {
                    let prev = n.undo.take().ok_or("There is no earlier mask to go back to.")?;
                    let cur = std::mem::replace(&mut n.mask, prev);
                    n.undo = Some(cur);
                    match &n.mask {
                        Some(m) => format!("Back to the earlier mask: {} noisy pixels muted.", noise::group(m.xy.len() as u64)),
                        None => "Back to no mask: every pixel is shown.".to_string(),
                    }
                } else {
                    let old = n.mask.take().ok_or("No pixels are muted.")?;
                    n.undo = Some(Some(old));
                    "Muted pixels cleared: every pixel is shown again. Undo brings them back.".to_string()
                };
                n.result = Some(json!({ "ok": true, "kind": op.trim_start_matches("noise."), "message": msg, "utc": now_utc() }));
                n.want_changed();
            }
            sh.noise_changed();
            noise::save(sh);
            sensor::want_mask(adm);
            Ok(lock(&sh.noise).json())
        }
        "sensor.reset" => {
            if !sh.live {
                return Err("Sensor settings are not available for files.".into());
            }
            if imx636_source(sh) {
                let sh = sh.clone();
                return blocking(move || imx636::reset(&sh)).await?;
            }
            let adm = sensor::admit(sh)?;
            let defaults: std::collections::BTreeMap<String, i64> = lock(&sh.sensor).controls.iter().filter(|c| c.name.starts_with("bias_")).map(|c| (c.name.clone(), c.default)).collect();
            sensor::want_controls(sh, &defaults)?;
            let t = adm.ask(sensor::Job::Controls);
            blocking(move || adm.wait(&[t])).await??;
            Ok(json!(lock(&sh.sensor).clone()))
        }
        "sensor.refresh" => {
            if !sh.live {
                return Err("Sensor settings are not available for files.".into());
            }
            let adm = sensor::admit(sh)?;
            let t = adm.ask(sensor::Job::Refresh);
            blocking(move || adm.wait(&[t])).await??;
            Ok(json!(lock(&sh.sensor).clone()))
        }
        "storage.calibrate" => {
            let c = app.clips.clone();
            let permit = heavy(&app.sh).await?;
            blocking(move || c.calibrate_admitted(permit)).await?
        }
        _ => Err(format!("unknown command {op}")),
    }
}

async fn snaps(State(app): State<App>, Query(q): Query<HashMap<String, String>>) -> Response {
    let limit = match q.get("limit").map(|v| v.parse::<usize>()).transpose() {
        Ok(n) => n.unwrap_or(200).clamp(1, 500),
        Err(_) => return err(StatusCode::UNPROCESSABLE_ENTITY, "Invalid snapshot limit."),
    };
    let before = q.get("before").cloned();
    if before.as_ref().is_some_and(|id| !engine::valid_id('s', id)) {
        return err(StatusCode::UNPROCESSABLE_ENTITY, "Invalid snapshot cursor.");
    }
    let sh = app.sh.clone();
    match small_read(&app.sh, move || snap::page(&sh, limit, before.as_deref())).await {
        Ok(page) => Json(page).into_response(),
        Err(e) => err(StatusCode::CONFLICT, &e),
    }
}

/// A Views sheet the browser drew: the PNG as the body, its sidecar fields as JSON in `X-Studio-Meta`.
async fn snap_upload(State(app): State<App>, headers: HeaderMap, body: Body) -> Response {
    let slot = match app.sh.snapshot_uploads.clone().try_acquire_owned() { Ok(p) => p, Err(_) => return err(StatusCode::CONFLICT, BUSY) };
    let deadline = Duration::from_millis(app.sh.receive_deadline_ms.load(Relaxed));
    let body = match tokio::time::timeout(deadline, axum::body::to_bytes(body, 16 << 20)).await {
        Ok(Ok(body)) => body,
        Ok(Err(_)) => return err(StatusCode::UNPROCESSABLE_ENTITY, "The snapshot is too large or could not be read."),
        Err(_) => return err(StatusCode::REQUEST_TIMEOUT, "The snapshot upload timed out."),
    };
    let permit = match heavy(&app.sh).await { Ok(p) => p, Err(e) => return err(StatusCode::CONFLICT, &e) };
    let meta = headers.get("x-studio-meta").and_then(|v| v.to_str().ok()).and_then(|s| serde_json::from_str::<Value>(s).ok()).unwrap_or(json!({}));
    let sh = app.sh.clone();
    match blocking(move || { let _slot = slot; let _permit = permit; snap::save_upload(&sh, &body, meta) }).await {
        Ok(Ok(v)) => Json(json!({ "ok": true, "result": v })).into_response(),
        Ok(Err(e)) | Err(e) => err(StatusCode::UNPROCESSABLE_ENTITY, &e),
    }
}

fn file_response(b: Vec<u8>, ct: &str, download: Option<&str>, immutable: bool) -> Response {
    let mut r = ([(header::CONTENT_TYPE, ct.to_string())], b).into_response();
    r.headers_mut().insert(header::CACHE_CONTROL, HeaderValue::from_static(if immutable { "max-age=31536000, immutable" } else { "no-cache" }));
    if let Some(name) = download {
        if let Ok(v) = HeaderValue::from_str(&format!("attachment; filename=\"{name}\"")) {
            r.headers_mut().insert(header::CONTENT_DISPOSITION, v);
        }
    }
    r
}

async fn snap_file(State(app): State<App>, Path(name): Path<String>, Query(q): Query<HashMap<String, String>>) -> Response {
    if engine::valid_id('s', &name) {
        let sh = app.sh.clone();
        return match small_read(&app.sh, move || snap::get(&sh, &name)).await {
            Ok(Some(item)) => Json(item).into_response(),
            Ok(None) => err(StatusCode::NOT_FOUND, "That item no longer exists."),
            Err(e) => err(StatusCode::CONFLICT, &e),
        };
    }
    let Some(p) = snap::file_path(&app.sh, &name) else { return err(StatusCode::NOT_FOUND, "That item no longer exists.") };
    let limit = if name.ends_with(".png") { snap::PNG_MAX } else { snap::SIDECAR_MAX };
    match small_read(&app.sh, move || snap::read_bounded(&p, limit)).await {
        Ok(Ok(b)) => file_response(b, if name.ends_with(".png") { "image/png" } else { "application/json" }, q.contains_key("download").then_some(name.as_str()), true),
        Ok(Err(_)) => err(StatusCode::NOT_FOUND, "That item no longer exists."),
        Err(e) => err(StatusCode::CONFLICT, &e),
    }
}

async fn snap_delete(State(app): State<App>, Path(name): Path<String>) -> StatusCode {
    let id = name.trim_end_matches(".png").trim_end_matches(".json").to_string();
    if snap::delete(&app.sh, &id) {
        StatusCode::NO_CONTENT
    } else {
        StatusCode::NOT_FOUND
    }
}

// The list, one clip's metadata, its thumbnail and the start of a download read small files only: they never take the
// heavy-work permit, which answers busy at once and would break every page that loads several thumbnails.
async fn clip_list(State(app): State<App>) -> Response {
    let c = app.clips.clone();
    match small_read(&app.sh, move || c.list()).await {
        Ok(list) => Json(json!({ "clips": list, "lists_rev": app.sh.lists_rev.load(Relaxed) })).into_response(),
        Err(e) => err(StatusCode::CONFLICT, &e),
    }
}

async fn clip_get(State(app): State<App>, Path(id): Path<String>) -> Response {
    let c = app.clips.clone();
    match small_read(&app.sh, move || c.get(&id)).await {
        Ok(Some(m)) => Json(m).into_response(),
        Ok(None) => err(StatusCode::NOT_FOUND, "That item no longer exists."),
        Err(e) => err(StatusCode::CONFLICT, &e),
    }
}

async fn clip_delete(State(app): State<App>, Path(id): Path<String>) -> Response {
    let c = app.clips.clone();
    match blocking(move || c.delete(&id)).await {
        Ok(Ok(())) => StatusCode::NO_CONTENT.into_response(),
        Ok(Err(e)) if e == clips::DELETE_MISSING => err(StatusCode::NOT_FOUND, &e),
        Ok(Err(e)) if e == clips::DELETE_WRITING || e == clips::DELETE_FILE => err(StatusCode::CONFLICT, &e),
        Ok(Err(e)) | Err(e) => err(StatusCode::INTERNAL_SERVER_ERROR, &e),
    }
}

async fn clip_thumb(State(app): State<App>, Path(id): Path<String>) -> Response {
    let ok = engine::valid_id('c', &id) || (id.len() == 18 && id.starts_with("f_") && id[2..].bytes().all(|c| c.is_ascii_hexdigit()));
    if !ok {
        return err(StatusCode::NOT_FOUND, "That item no longer exists.");
    }
    let c = app.clips.clone();
    match small_read(&app.sh, move || {
        if id.starts_with("f_") && c.get(&id).is_none_or(|m| m["status"] != "complete") {
            return Err(std::io::Error::other("No thumbnail yet."));
        }
        files::read(&c.dir, &c.dir.join(format!("{id}.png")), files::THUMB_MAX)
    }).await {
        Ok(Ok(b)) => file_response(b, "image/png", None, false),
        Ok(Err(_)) => err(StatusCode::NOT_FOUND, "No thumbnail yet."),
        Err(e) => err(StatusCode::CONFLICT, &e),
    }
}

/// A clip's archive part (`?part=N`, default 1), its metadata (`?part=meta`), or a RAW file as it is on disk.
async fn clip_download(State(app): State<App>, Path(id): Path<String>, Query(q): Query<HashMap<String, String>>) -> Response {
    enum Data { Small(Vec<u8>), Stream(std::fs::File, u64) }
    let c = app.clips.clone();
    let result = small_read(&app.sh, move || -> Result<_, String> {
        let m = c.get(&id).ok_or("That item no longer exists.")?;
        let part = q.get("part").map(String::as_str).unwrap_or("1");
        if m["kind"] == "file" {
            let path = c.file_path(&id).ok_or("That file no longer exists.")?;
            let f = c.open_import(&path).map_err(|e| e.to_string())?;
            let len = f.metadata().map_err(|e| e.to_string())?.len();
            return Ok((Data::Stream(f, len), m["name"].as_str().unwrap_or("recording.raw").to_string()));
        }
        if part == "meta" {
            let b = files::read(&c.dir, &c.dir.join(format!("{id}.json")), files::META_MAX).map_err(|e| e.to_string())?;
            return Ok((Data::Small(b), format!("{}.json", m["name"].as_str().unwrap_or(&id))));
        }
        let n: usize = part.parse().unwrap_or(1);
        let p = m["parts"].as_array().and_then(|p| p.iter().find(|p| p["n"].as_u64() == Some(n as u64))).ok_or("That part does not exist.")?;
        let path = c.resolve_part(&m, p)?;
        let f = files::open_regular(&c.dir, &path).map_err(|e| e.to_string())?;
        let len = f.metadata().map_err(|e| e.to_string())?.len();
        Ok((Data::Stream(f, len), format!("{}.p{n:03}.mcap", m["name"].as_str().unwrap_or(&id))))
    }).await;
    let (data, name) = match result {
        Ok(Ok(item)) => item,
        Ok(Err(e)) => return err(StatusCode::NOT_FOUND, &e),
        Err(e) => return err(StatusCode::CONFLICT, &e),
    };
    let (f, len) = match data {
        Data::Small(b) => return file_response(b, "application/json", Some(&name), false),
        Data::Stream(f, len) => (tokio::fs::File::from_std(f), len),
    };
    let mut r = Response::new(Body::from_stream(tokio_util_stream(f)));
    let h = r.headers_mut();
    h.insert(header::CONTENT_TYPE, HeaderValue::from_static("application/octet-stream"));
    h.insert(header::CONTENT_LENGTH, HeaderValue::from(len));
    if let Ok(v) = HeaderValue::from_str(&format!("attachment; filename=\"{}\"", name.replace('"', ""))) {
        h.insert(header::CONTENT_DISPOSITION, v);
    }
    r
}

/// A file read in 256 KiB chunks as a body stream.
fn tokio_util_stream(f: tokio::fs::File) -> impl futures_util::Stream<Item = std::io::Result<Vec<u8>>> + Send {
    futures_util::stream::unfold(f, |mut f| async move {
        use tokio::io::AsyncReadExt;
        let mut buf = vec![0u8; 1 << 18];
        match f.read(&mut buf).await {
            Ok(0) => None,
            Ok(n) => {
                buf.truncate(n);
                Some((Ok(buf), f))
            }
            Err(e) => Some((Err(e), f)),
        }
    })
}

async fn clip_verify(State(app): State<App>, Path(id): Path<String>, Query(q): Query<HashMap<String, String>>) -> Response {
    let permit = match heavy(&app.sh).await { Ok(p) => p, Err(e) => return err(StatusCode::CONFLICT, &e) };
    let c = app.clips.clone();
    let independent = q.get("independent").is_some_and(|v| v == "1");
    match blocking(move || { let _permit = permit; if independent { c.verify_independent(&id) } else { c.verify(&id) } }).await {
        Ok(Ok(v)) => Json(v).into_response(),
        Ok(Err(e)) if e == clips::VERIFY_UNSUPPORTED => err(StatusCode::UNPROCESSABLE_ENTITY, &e),
        Ok(Err(e)) | Err(e) => err(StatusCode::NOT_FOUND, &e),
    }
}

static IMPORT_SPACE: Mutex<()> = Mutex::new(());

struct ImportBudget {
    sh: Arc<Shared>,
    bytes: u64,
}
impl ImportBudget {
    fn reserve(&mut self, bytes: u64, fresh_free: impl FnOnce() -> Option<u64>) -> Result<(), String> {
        let _space = lock(&IMPORT_SPACE);
        let free = fresh_free();
        let current = self.sh.import_bytes.fetch_update(Relaxed, Relaxed, |n| {
            n.checked_add(bytes).filter(|&sum| free.is_none_or(|f| sum.saturating_add(5 << 30) <= f))
        });
        current.map_err(|_| "The file is too large for the free space.".to_string())?;
        self.bytes += bytes;
        Ok(())
    }
    fn committed(&mut self, bytes: u64) {
        let _space = lock(&IMPORT_SPACE);
        self.sh.import_bytes.fetch_sub(bytes, Relaxed);
        self.bytes -= bytes;
    }
}
impl Drop for ImportBudget {
    fn drop(&mut self) { self.sh.import_bytes.fetch_sub(self.bytes, Relaxed); }
}

/// A recording sent from the browser (`?name=x.raw`), streamed into `<data>/imports/` and opened by its content.
async fn import(State(app): State<App>, Query(q): Query<HashMap<String, String>>, body: Body) -> Response {
    let _slot = match app.sh.import_uploads.clone().try_acquire_owned() { Ok(p) => p, Err(_) => return err(StatusCode::CONFLICT, BUSY) };
    // This preflight never owns compute capacity while the network is receiving.
    match heavy(&app.sh).await { Ok(p) => drop(p), Err(e) => return err(StatusCode::CONFLICT, &e) }
    let name: String = q.get("name").map(|n| n.chars().filter(|c| c.is_ascii_alphanumeric() || "._-".contains(*c)).collect()).unwrap_or_default();
    if name.is_empty() || name.starts_with('.') {
        return err(StatusCode::UNPROCESSABLE_ENTITY, "The file needs a name that does not start with a dot.");
    }
    let dir = app.sh.data_dir.join("imports");
    let _ = tokio::fs::create_dir_all(&dir).await;
    let dest = dir.join(&name);
    if dest.exists() {
        return err(StatusCode::CONFLICT, "A file with this name is already in the library.");
    }
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let (tmp, mut upload) = loop {
        let tmp = dir.join(format!(".{name}.{}.{}.part", std::process::id(), N.fetch_add(1, Relaxed)));
        match tokio::fs::OpenOptions::new().write(true).create_new(true).open(&tmp).await {
            Ok(f) => break (tmp, f),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(_) => return err(StatusCode::UNPROCESSABLE_ENTITY, "The upload could not be created."),
        }
    };
    let mut budget = ImportBudget { sh: app.sh.clone(), bytes: 0 };
    let r: Result<u64, String> = async {
        use tokio::io::AsyncWriteExt;
        let mut s = body.into_data_stream();
        let mut n = 0u64;
        let idle = Duration::from_millis(app.sh.receive_deadline_ms.load(Relaxed));
        let mut receive_by = tokio::time::Instant::now() + idle;
        while let Some(c) = tokio::time::timeout_at(receive_by, s.next()).await.map_err(|_| "The import upload timed out.".to_string())? {
            let c = c.map_err(|e| e.to_string())?;
            if c.is_empty() {
                if tokio::time::Instant::now() >= receive_by { return Err("The import upload timed out.".into()); }
                tokio::task::yield_now().await;
                continue;
            }
            receive_by = tokio::time::Instant::now() + idle;
            n += c.len() as u64;
            if n > 8 << 30 {
                return Err("The file is too large for the free space.".into());
            }
            budget.reserve(c.len() as u64, || app.clips.free_bytes(&dir))?;
            upload.write_all(&c).await.map_err(|e| e.to_string())?;
            upload.flush().await.map_err(|e| e.to_string())?;
            budget.committed(c.len() as u64);
        }
        upload.flush().await.map_err(|e| e.to_string())?;
        Ok(n)
    }
    .await;
    drop(upload);
    match r {
        Ok(n) => {
            let t2 = tmp.clone();
            let d2 = dest.clone();
            let c = app.clips.clone();
            let result = heavy_blocking(&app.sh, move || c.publish_import(&t2, &d2)).await;
            let _ = tokio::fs::remove_file(&tmp).await;
            match result {
                Ok(Ok(m)) => {
                    app.sh.lists_changed();
                    Json(json!({ "ok": true, "bytes": n, "clip": m })).into_response()
                }
                Err(e) if e == BUSY => err(StatusCode::CONFLICT, BUSY),
                _ => err(StatusCode::UNPROCESSABLE_ENTITY, "This file cannot be read as an event recording."),
            }
        }
        Err(e) => {
            let _ = tokio::fs::remove_file(&tmp).await;
            err(if e == "The import upload timed out." { StatusCode::REQUEST_TIMEOUT } else { StatusCode::UNPROCESSABLE_ENTITY }, &e)
        }
    }
}

async fn storage(State(app): State<App>) -> Json<Value> {
    let c = app.clips.clone();
    Json(blocking(move || c.storage_json()).await.unwrap_or(Value::Null))
}

fn imx636_source(sh: &Shared) -> bool {
    lock(&sh.source).path.as_deref().is_some_and(|p| live::imx636_serial(p).is_some())
}

fn v4l2_sensor(s: &state::SourceInfo) -> bool {
    !matches!(s.kind.as_str(), "replay" | "network" | "video") && !s.path.as_deref().is_some_and(|p| live::imx636_serial(p).is_some())
}

async fn cameras_get(State(app): State<App>) -> Json<Value> {
    let sh = app.sh.clone();
    Json(blocking(move || cameras::answer(&sh)).await.unwrap_or(Value::Null))
}

async fn sensor_get(State(app): State<App>) -> Json<Value> {
    // driver controls the camera start could not read (a late driver) are looked for again when a page asks
    if app.sh.live && v4l2_sensor(&lock(&app.sh.source)) && lock(&app.sh.sensor).controls.is_empty() {
        if let Ok(adm) = crate::sensor::admit(&app.sh) {
            let t = adm.ask(crate::sensor::Job::Refresh);
            let _ = blocking(move || adm.wait(&[t])).await;
        }
    }
    Json(json!(lock(&app.sh.sensor).clone()))
}

async fn ws(State(app): State<App>, up: WebSocketUpgrade) -> Response {
    up.max_message_size(16 << 10).on_upgrade(move |s| client(app, s))
}

/// Counts a client in a shared counter while it holds the guard.
struct Count<'a>(&'a std::sync::atomic::AtomicU64, bool);
impl Count<'_> {
    fn set(&mut self, on: bool) {
        if on != self.1 {
            if on {
                self.0.fetch_add(1, Relaxed);
            } else {
                self.0.fetch_sub(1, Relaxed);
            }
            self.1 = on;
        }
    }
}
impl Drop for Count<'_> {
    fn drop(&mut self) {
        self.set(false);
    }
}

/// The longest one message may wait to enter the connection. A send still blocked after it means the path to the
/// browser has stopped carrying this connection (live: a lost segment whose retransmissions kept being lost, the
/// kernel's retry timer backed off to over a minute, while new connections worked): the connection is dropped, so
/// the commands behind it are not left unread, and the page reconnects.
const SEND_STALL: Duration = Duration::from_secs(5);

async fn send_within<S: futures_util::Sink<Message> + Unpin>(tx: &mut S, m: Message) -> bool {
    matches!(tokio::time::timeout(SEND_STALL, tx.send(m)).await, Ok(Ok(())))
}

/// Commands one connection queues per ordered lane, and disk commands it runs at once; past either, a command is
/// answered busy at once.
const LANE_WAITING: usize = 16;
const DISK_RUNNING: usize = 2;
/// Replies, pongs and busy answers waiting for the socket. They are never dropped: a connection that lets this many
/// pile up is ended.
const CONTROL_QUEUE: usize = 256;

/// Where a command runs. Commands of one lane keep their order; a slow lane never delays the replies of
/// another, nor pongs or acknowledgements. Player and view commands share one lane, so a play after an open waits for
/// the open. Disk work runs up to DISK_RUNNING at once, each admitted on its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Lane {
    View,
    Sensor,
    Disk,
}

fn lane(op: &str) -> Lane {
    match op {
        "clip.verify" | "clip.delete" | "snapshot" | "storage.calibrate" | "test.slow_disk" => Lane::Disk,
        "test.slow_sensor" => Lane::Sensor,
        _ if op.starts_with("sensor.") || op.starts_with("noise.") => Lane::Sensor,
        _ => Lane::View,
    }
}

fn reply(id: Value, r: Result<Value, String>) -> Message {
    let msg = match r {
        Ok(res) => json!({ "t": "reply", "id": id, "ok": true, "result": res }),
        Err(e) => json!({ "t": "reply", "id": id, "ok": false, "error": command_error(&e) }),
    };
    Message::Text(msg.to_string().into())
}

/// An ordered lane: its commands run one after another, each reply queued for the writer as it is ready.
fn spawn_lane(app: App, ctl: tokio::sync::mpsc::Sender<Message>) -> tokio::sync::mpsc::Sender<(Value, String, Value)> {
    let (tx, mut rx) = tokio::sync::mpsc::channel::<(Value, String, Value)>(LANE_WAITING);
    tokio::spawn(async move {
        while let Some((id, op, args)) = rx.recv().await {
            let r = admitted_cmd(&app, &op, &args).await;
            if ctl.send(reply(id, r)).await.is_err() {
                break;
            }
        }
    });
    tx
}

/// What the intake tells the writer: the page takes deflated frames, it shows the tiles.
#[derive(Default)]
struct Wants {
    zip: std::sync::atomic::AtomicBool,
    /// Low bit: subscribed. Every toggle advances the generation, including while the writer is blocked.
    tiles: std::sync::atomic::AtomicU64,
    /// New pages return a separate tile credit only after decoding (or counting a decode failure).
    tile_ack_capable: std::sync::atomic::AtomicBool,
    tile_ack: std::sync::atomic::AtomicU64,
}

impl Wants {
    fn show_tiles(&self, on: bool) {
        let _ = self.tiles.fetch_update(Relaxed, Relaxed, |v| Some(if (v & 1 != 0) != on { v.wrapping_add(1) } else { v }));
    }
}

/// One browser: hello, then display frames with at most 3 unacknowledged (backpressure credits) and the tiles bundle
/// with each when it shows the Representations page, meters at 10 Hz, events, commands and their replies. Reading,
/// running commands and writing are separate tasks: the intake reads every message as it comes and
/// answers pings and full lanes at once; the lanes run commands; the writer owns the socket, sends replies before any
/// display output, coalesces frames and meters to the newest, and ends the connection when one write passes
/// SEND_STALL.
async fn client(app: App, sock: WebSocket) {
    let (tx, rx) = sock.split();
    serve(app, tx, rx).await;
}

async fn serve<Tx, Rx, E>(app: App, tx: Tx, mut rx: Rx)
where
    Tx: futures_util::Sink<Message> + Unpin + Send + 'static,
    Rx: futures_util::Stream<Item = Result<Message, E>> + Unpin,
{
    let sh = app.sh.clone();
    let idle = Duration::from_millis(sh.ws_idle_ms.load(Relaxed));
    let (ctl, ctl_rx) = tokio::sync::mpsc::channel::<Message>(CONTROL_QUEUE);
    let (acks, acks_rx) = tokio::sync::watch::channel::<Option<u32>>(None);
    let wants = Arc::new(Wants::default());
    let hello = Message::Text(state_json(&app).to_string().into());
    let mut writer = tokio::spawn(write_out(sh.clone(), tx, hello, ctl_rx, acks_rx, wants.clone()));
    let view = spawn_lane(app.clone(), ctl.clone());
    let sensor = spawn_lane(app.clone(), ctl.clone());
    let disk = Arc::new(tokio::sync::Semaphore::new(DISK_RUNNING));
    let mut views = Count(&sh.views_clients, false);
    let mut zip = Count(&sh.deflate_clients, false);
    loop {
        let m = tokio::select! {
            _ = &mut writer => break,
            // any message, a ping included, keeps the session; a client that sends nothing for `idle` is dropped
            m = tokio::time::timeout(idle, rx.next()) => match m {
                Ok(m) => m,
                Err(_) => break,
            },
        };
        let Some(Ok(m)) = m else { break };
        let Message::Text(t) = m else { continue };
        let Ok(v) = serde_json::from_str::<Value>(t.as_str()) else { continue };
        let now = match v.get("t").and_then(Value::as_str) {
            Some("ack") => {
                if let Some(seq) = v.get("tiles_seq").and_then(Value::as_u64).filter(|n| *n <= u32::MAX as u64) {
                    wants.tile_ack.store((1u64 << 32) | seq, Relaxed);
                }
                acks.send_replace(Some(v.get("seq").and_then(Value::as_u64).unwrap_or(0) as u32));
                None
            }
            Some("ping") => Some(Message::Text(json!({ "t": "pong", "id": v.get("id"), "c_us": v.get("c_us"), "s_mono_us": sh.mono_us() }).to_string().into())),
            Some("caps") => {
                zip.set(v.get("deflate").and_then(Value::as_bool).unwrap_or(false));
                wants.zip.store(zip.1, Relaxed);
                wants.tile_ack_capable.store(v.get("tiles_ack").and_then(Value::as_bool).unwrap_or(false), Relaxed);
                None
            }
            Some("cmd") => {
                let op = v.get("op").and_then(Value::as_str).unwrap_or("").to_string();
                let args = v.get("args").cloned().unwrap_or(json!({}));
                let id = v.get("id").cloned().unwrap_or(Value::Null);
                if op == "views.subscribe" {
                    let on = args.get("on").and_then(Value::as_bool).unwrap_or(false);
                    views.set(on);
                    wants.show_tiles(on);
                    if let Some(px) = args.get("px").and_then(Value::as_u64) {
                        sh.views_px.store(px.clamp(40, 640), Relaxed);
                    }
                    Some(reply(id, Ok(json!({ "on": on }))))
                } else {
                    match lane(&op) {
                        Lane::View | Lane::Sensor => {
                            let q = if lane(&op) == Lane::View { &view } else { &sensor };
                            match q.try_send((id, op, args)) {
                                Ok(()) => None,
                                Err(e) => Some(reply(e.into_inner().0, Err(BUSY.into()))),
                            }
                        }
                        Lane::Disk => match disk.clone().try_acquire_owned() {
                            Ok(permit) => {
                                let (app, ctl) = (app.clone(), ctl.clone());
                                tokio::spawn(async move {
                                    let r = admitted_cmd(&app, &op, &args).await;
                                    drop(permit);
                                    let _ = ctl.send(reply(id, r)).await;
                                });
                                None
                            }
                            Err(_) => Some(reply(id, Err(BUSY.into()))),
                        },
                    }
                }
            }
            _ => None,
        };
        // an answer the intake gives itself goes straight to the writer's queue; a queue this full means the
        // connection no longer takes anything
        if let Some(m) = now {
            if ctl.try_send(m).is_err() {
                break;
            }
        }
    }
    writer.abort();
}

/// Sends every control message waiting, before any display output; false when the connection is gone.
async fn flush_control<S: futures_util::Sink<Message> + Unpin>(tx: &mut S, ctl: &mut tokio::sync::mpsc::Receiver<Message>) -> bool {
    while let Ok(m) = ctl.try_recv() {
        if !send_within(tx, m).await {
            return false;
        }
    }
    true
}

/// The connection's writer: the one owner of the socket, every write within SEND_STALL.
async fn write_out<S: futures_util::Sink<Message> + Unpin>(sh: Arc<Shared>, mut tx: S, hello: Message, mut ctl: tokio::sync::mpsc::Receiver<Message>, mut acks: tokio::sync::watch::Receiver<Option<u32>>, wants: Arc<Wants>) {
    if !send_within(&mut tx, hello).await {
        return;
    }
    let mut frames = sh.frames.subscribe();
    let mut meters = sh.meters.subscribe();
    let mut events = sh.events.subscribe();
    let mut event_notifications_dropped = 0u64;
    let mut display_frames_omitted = 0u64;
    let mut display_tiles_omitted = 0u64;
    let mut sent: VecDeque<(u32, tokio::time::Instant)> = VecDeque::new();
    let mut pending = false;
    let mut latest: Option<Arc<engine::Frame>> = None;
    let mut probe = tokio::time::interval(Duration::from_millis(500));
    let mut tile_subscription = wants.tiles.load(Relaxed);
    let mut tiles_sent: Option<(u64, u32)> = None;
    let mut main_sent: Option<u32> = None;
    let mut tile_inflight: VecDeque<u32> = VecDeque::new();
    let mut credit_limit = 3usize;
    let mut ack_ms = 0.0f64;
    let mut fast_acks = 0u8;
    let mut slow_acks = 0u8;
    let mut display_bytes = 0u64;
    loop {
        tokio::select! {
            biased;
            m = ctl.recv() => {
                let Some(m) = m else { break };
                if !send_within(&mut tx, m).await { break; }
            }
            r = acks.changed() => {
                if r.is_err() { break; }
                if let Some(s) = *acks.borrow_and_update() {
                    while sent.front().is_some_and(|(q, _)| q.wrapping_sub(s) as i32 <= 0) {
                        let (_, at) = sent.pop_front().unwrap();
                        ack_ms = at.elapsed().as_secs_f64() * 1000.0;
                        if ack_ms >= 500.0 {
                            (slow_acks, fast_acks) = (slow_acks.saturating_add(1), 0);
                            if slow_acks >= 3 { credit_limit = 1; }
                        } else if ack_ms < 250.0 {
                            (fast_acks, slow_acks) = (fast_acks.saturating_add(1), 0);
                            if fast_acks >= 2 { credit_limit = 3; }
                        } else { (fast_acks, slow_acks) = (0, 0); }
                        perf::observe("ws_ack_roundtrip", (ack_ms * 1000.0) as u64);
                    }
                }
                let tile_ack = wants.tile_ack.load(Relaxed);
                if tile_ack >> 32 != 0 {
                    let seq = tile_ack as u32;
                    while tile_inflight.front().is_some_and(|old| old.wrapping_sub(seq) as i32 <= 0) { tile_inflight.pop_front(); }
                }
            }
            e = events.recv() => {
                match e {
                    Ok(m) => if !send_within(&mut tx, Message::Text(m.as_str().into())).await { break; },
                    Err(tokio::sync::broadcast::error::RecvError::Lagged(n)) => {
                        event_notifications_dropped = event_notifications_dropped.saturating_add(n);
                        // This report goes straight to this socket, never through the overflowing event queue.
                        let gap = json!({"t":"event", "level":"warn", "code":"slow_connection", "utc":now_utc(),
                            "message":format!("This connection missed {event_notifications_dropped} Studio notifications."),
                            "event_notifications_dropped":event_notifications_dropped});
                        if !send_within(&mut tx, Message::Text(gap.to_string().into())).await { break; }
                    }
                    Err(_) => break,
                }
            }
            r = meters.changed() => {
                if r.is_err() { break; }
                let m = meters.borrow_and_update().clone();
                let mut m: Value = serde_json::from_str(m.as_str()).unwrap_or_else(|_| json!({"t":"meters"}));
                m["event_notifications_dropped"] = json!(event_notifications_dropped);
                m["display_frames_omitted"] = json!(display_frames_omitted);
                m["display_tiles_omitted"] = json!(display_tiles_omitted);
                m["display_transport"] = json!({"compact":wants.zip.load(Relaxed),"paced":credit_limit == 1,
                    "credit_limit":credit_limit,"unacknowledged":sent.len(),"ack_ms":ack_ms,
                    "tile_unacknowledged":!tile_inflight.is_empty(),"tile_unacknowledged_count":tile_inflight.len(),"sent_bytes":display_bytes});
                if !send_within(&mut tx, Message::Text(m.to_string().into())).await { break; }
            }
            r = frames.changed() => {
                if r.is_err() { break; }
                latest = frames.borrow_and_update().clone();
                perf::count("ws_frame_notifications", 1);
                pending = true;
            }
            _ = probe.tick() => {
                // Time is not delivery evidence. Never refill credits while bytes may still be in TCP/SSH.
                // A hidden page keeps its bounded outstanding pictures and ACKs when it resumes.
                if sent.front().is_some_and(|(_, t)| t.elapsed() >= Duration::from_millis(500)) {
                    (slow_acks, fast_acks) = (slow_acks.saturating_add(1), 0);
                    if slow_acks >= 3 { credit_limit = 1; }
                }
            }
        }
        let mut main_sent_now = false;
        if pending && latest.is_some() && sent.len() < credit_limit {
            pending = false;
            if !flush_control(&mut tx, &mut ctl).await { break; }
            // A credit can return before frames.changed() wins select, or controls can hold the socket.
            // Refresh after draining controls so this send uses the newest published frame in either case.
            latest = frames.borrow_and_update().clone();
            if let Some(f) = latest.clone() {
                let (t, zip) = (sh.mono_us(), wants.zip.load(Relaxed));
                perf::gauge("ws_unacked", sent.len() as i64);
                perf::observe("ws_arrival_to_send", t.saturating_sub(f.t_arr_us));
                let encoding = perf::start();
                let bytes = f.encode(t, zip);
                perf::finish("ws_encode_main", encoding);
                let main_bytes = bytes.len() as u64;
                let sending = perf::start();
                let success = send_within(&mut tx, Message::Binary(bytes.into())).await;
                perf::finish("ws_send_main", sending);
                if !success {
                    break;
                }
                display_bytes = display_bytes.saturating_add(main_bytes);
                if let Some(previous) = main_sent {
                    let distance = f.seq.wrapping_sub(previous);
                    // A wrap is forward; a duplicate or an older/reset sequence is not billions of omissions.
                    let omitted = if distance < (1 << 31) { distance.saturating_sub(1) as u64 } else { 0 };
                    display_frames_omitted = display_frames_omitted.saturating_add(omitted);
                    perf::count("ws_main_sequences_omitted", omitted);
                }
                main_sent = Some(f.seq);
                perf::count("ws_main_sent", 1);
                sent.push_back((f.seq, tokio::time::Instant::now()));
                main_sent_now = true;
            }
        }
        // Tile credits are independent. Their ACK can release a newer paused view even with no new main frame.
        // Legacy pages keep their original pairing with main pictures.
        if wants.tile_ack_capable.load(Relaxed) || main_sent_now {
            let (t, zip) = (sh.mono_us(), wants.zip.load(Relaxed));
            // the tiles come at 30 per second on the Pi: the newest bundle not sent yet, whichever frame it came with
            let subscription = wants.tiles.load(Relaxed);
            if subscription != tile_subscription {
                tiles_sent = None;
                tile_subscription = subscription;
                // Keep an unread bundle charged across hide/show; toggling must not grow the TCP queue.
            }
            // Two compact bundles cover a normal tunnel RTT without accepting an unbounded stream.
            // Raw images and congested connections keep just one unread bundle.
            let tile_limit = if wants.zip.load(Relaxed) && credit_limit == 3 { 2 } else { 1 };
            let tile_credit = !wants.tile_ack_capable.load(Relaxed) || tile_inflight.len() < tile_limit;
            let tf = if subscription & 1 != 0 && tile_credit {
                let latest = lock(&sh.latest_tiles);
                let published = sh.tiles_published.load(Relaxed);
                latest.clone().map(|tf| (tf, published)).filter(|(_, n)| tiles_sent.is_none_or(|(sent, _)| sent != *n))
            } else { None };
            if let Some((tf, published)) = tf {
                if let Some(i) = &tf.tiles_info {
                    let m = json!({ "t": "tiles_info", "seq": tf.seq, "info": i });
                    if !flush_control(&mut tx, &mut ctl).await || !send_within(&mut tx, Message::Text(m.to_string().into())).await {
                        break;
                    }
                }
                let encoding = perf::start();
                let encoded = tf.encode_tiles(t, zip);
                perf::finish("ws_encode_tiles", encoding);
                if let Some(b) = encoded {
                    let tile_bytes = b.len() as u64;
                    let sending = perf::start();
                    let success = flush_control(&mut tx, &mut ctl).await && send_within(&mut tx, Message::Binary(b.into())).await;
                    perf::finish("ws_send_tiles", sending);
                    if !success {
                        break;
                    }
                    display_bytes = display_bytes.saturating_add(tile_bytes);
                    if wants.tile_ack_capable.load(Relaxed) { tile_inflight.push_back(tf.seq); }
                    if let Some((previous, gen)) = tiles_sent {
                        if gen == tf.gen {
                            let distance = published.wrapping_sub(previous);
                            let omitted = if distance < (1 << 63) { distance.saturating_sub(1) } else { 0 };
                            display_tiles_omitted = display_tiles_omitted.saturating_add(omitted);
                        }
                    }
                    tiles_sent = Some((published, tf.gen));
                }
            }
        }
        perf::maybe_emit();
    }
}

#[cfg(test)]
mod regression_tests {
    /// A live thread stuck in a camera read must not hold back saving the settings at shutdown.
    #[test]
    fn shutdown_live_join_is_bounded() {
        use std::time::{Duration, Instant};
        let (release, blocked) = std::sync::mpsc::channel::<()>();
        let stuck = std::thread::spawn(move || { let _ = blocked.recv(); });
        let (done, joined) = std::sync::mpsc::channel();
        let started = Instant::now();
        std::thread::spawn(move || { let _ = done.send(super::join_live(Some(stuck), Duration::from_millis(200))); });
        let result = joined.recv_timeout(Duration::from_secs(3));
        assert!(result == Ok(false) && started.elapsed() < Duration::from_secs(2), "SHUTDOWN_LIVE_JOIN_MUST_BE_BOUNDED: {result:?} after {:?}", started.elapsed());
        drop(release);
        assert!(super::join_live(Some(std::thread::spawn(|| {})), Duration::from_secs(2)) && super::join_live(None, Duration::ZERO));
    }

    /// Every accepted connection sends and is sent segments of at most MAX_SEGMENT bytes, staying
    /// below path-MTU blackhole thresholds on overlay tunnels.
    #[cfg(target_os = "linux")]
    #[test]
    fn connections_never_carry_a_segment_the_network_path_drops() {
        use std::os::fd::AsRawFd;
        let mss = |fd: i32| {
            let (mut v, mut len): (libc::c_int, libc::socklen_t) = (0, std::mem::size_of::<libc::c_int>() as libc::socklen_t);
            // SAFETY: a valid socket descriptor and a c_int out value of the stated length
            assert_eq!(unsafe { libc::getsockopt(fd, libc::IPPROTO_TCP, libc::TCP_MAXSEG, &mut v as *mut libc::c_int as *mut libc::c_void, &mut len) }, 0);
            v
        };
        tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap().block_on(async {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            super::clamp_segments(&listener).unwrap();
            let client = tokio::net::TcpStream::connect(listener.local_addr().unwrap()).await.unwrap();
            let (server, _) = listener.accept().await.unwrap();
            let (a, b) = (mss(server.as_raw_fd()), mss(client.as_raw_fd()));
            assert!(a > 0 && a <= super::MAX_SEGMENT, "the server sends segments of {a} bytes");
            assert!(b > 0 && b <= super::MAX_SEGMENT, "the client was told {b} bytes");
        });
    }

    use super::*;
    use futures_util::FutureExt;

    /// Keep Tokio's paused clock from auto-advancing while real blocking I/O completes.
    /// Deadline tests advance it explicitly, so CPU and disk contention cannot expire it.
    fn frozen_runtime() -> tokio::runtime::Runtime {
        let rt = tokio::runtime::Builder::new_current_thread().enable_all().start_paused(true).build().unwrap();
        rt.spawn(async { loop { tokio::task::yield_now().await; } });
        rt
    }

    struct CommandGate {
        id: u64,
        started: tokio::sync::Semaphore,
        release: tokio::sync::Semaphore,
    }

    fn command_gates() -> &'static Mutex<HashMap<u64, Arc<CommandGate>>> {
        static GATES: std::sync::OnceLock<Mutex<HashMap<u64, Arc<CommandGate>>>> = std::sync::OnceLock::new();
        GATES.get_or_init(Mutex::default)
    }

    impl CommandGate {
        fn new() -> Arc<Self> {
            static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let gate = Arc::new(Self { id: NEXT.fetch_add(1, Relaxed), started: tokio::sync::Semaphore::new(0), release: tokio::sync::Semaphore::new(0) });
            lock(command_gates()).insert(gate.id, gate.clone());
            gate
        }

        async fn started(&self, count: u32) {
            self.started.acquire_many(count).await.unwrap().forget();
        }

        fn release(&self, count: usize) {
            self.release.add_permits(count);
            lock(command_gates()).remove(&self.id);
        }
    }

    pub(super) async fn gated_command(args: &Value) {
        let gate = lock(command_gates()).get(&args["gate"].as_u64().unwrap()).unwrap().clone();
        gate.started.add_permits(1);
        gate.release.acquire().await.unwrap().forget();
    }

    type Input = tokio::sync::mpsc::UnboundedSender<Result<Message, ()>>;
    type Output = tokio::sync::mpsc::UnboundedReceiver<Message>;

    /// The real connection reader, command lanes and writer with an observable transport.
    fn connection_future(app: App, gate: Option<Arc<tokio::sync::Semaphore>>) -> (Input, Output, impl std::future::Future<Output = ()> + Send) {
        let (input, rx) = tokio::sync::mpsc::unbounded_channel();
        let (tx, output) = tokio::sync::mpsc::unbounded_channel();
        let sink = futures_util::sink::unfold((tx, gate), |(tx, gate), message| async move {
            tx.send(message).unwrap();
            if let Some(g) = &gate { g.acquire().await.unwrap().forget(); }
            Ok::<_, ()>((tx, gate))
        });
        let stream = futures_util::stream::unfold(rx, |mut rx| async { rx.recv().await.map(|m| (m, rx)) });
        (input, output, serve(app, Box::pin(sink), Box::pin(stream)))
    }

    fn connection(app: App, gate: Option<Arc<tokio::sync::Semaphore>>) -> (Input, Output, tokio::task::JoinHandle<()>) {
        let (input, output, future) = connection_future(app, gate);
        (input, output, tokio::spawn(future))
    }

    fn input(input: &Input, value: Value) {
        input.send(Ok(Message::Text(value.to_string().into()))).unwrap();
    }

    async fn output(output: &mut Output) -> Value {
        loop {
            if let Message::Text(text) = output.recv().await.expect("connection output") {
                if let Ok(value) = serde_json::from_str(text.as_str()) { return value; }
            }
        }
    }

    async fn answer(output_rx: &mut Output) -> Value {
        loop {
            let value = output(output_rx).await;
            if value["t"] == "reply" || value["t"] == "pong" { return value; }
        }
    }

    struct Scratch(PathBuf);
    impl Scratch {
        fn new() -> Self {
            static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let p = crate::test_root().join(format!("studio-http-{}-{}", std::process::id(), N.fetch_add(1, Relaxed)));
            std::fs::create_dir_all(&p).unwrap();
            Self(p)
        }
    }
    impl Drop for Scratch {
        fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.0); }
    }
    fn app(dir: &Scratch) -> (App, std::sync::mpsc::Receiver<Cmd>) {
        let sh = Shared::new(dir.0.clone(), true);
        let clips = Clips::new(sh.clone());
        let (tx, rx) = std::sync::mpsc::sync_channel(64);
        (App { sh, clips, trig: Arc::new(Mutex::new(Trigger::new(TrigCfg::default()))), player: Arc::new(Mutex::new(tx)), file: None, web: None }, rx)
    }
    fn runtime() -> tokio::runtime::Runtime {
        frozen_runtime()
    }

    /// M3: a WebSocket that sends nothing is closed at the idle deadline; one that keeps sending is not.
    #[test]
    fn a_silent_websocket_is_closed_at_the_idle_deadline_and_a_busy_one_is_not() {
        let dir = Scratch::new();
        let (app, _rx) = app(&dir);
        app.sh.ws_idle_ms.store(400, Relaxed);
        frozen_runtime().block_on(async move {
            let (_quiet_input, mut quiet_output, quiet) = connection_future(app.clone(), None);
            tokio::pin!(quiet);
            assert!(quiet.as_mut().now_or_never().is_none());
            let (busy_input, mut busy_output, busy) = connection(app, None);
            output(&mut quiet_output).await;
            output(&mut busy_output).await;
            for id in 0..10u64 {
                tokio::time::advance(Duration::from_millis(100)).await;
                input(&busy_input, json!({ "t": "ping", "id": id }));
                assert_eq!(answer(&mut busy_output).await["id"], id);
                if id == 2 { assert!(quiet.as_mut().now_or_never().is_none(), "idle deadline fired early"); }
                if id == 3 { assert!(quiet.as_mut().now_or_never().is_some(), "idle connection did not close"); break; }
            }
            for id in 4..10u64 {
                tokio::time::advance(Duration::from_millis(100)).await;
                input(&busy_input, json!({ "t": "ping", "id": id }));
                assert_eq!(answer(&mut busy_output).await["id"], id);
            }
            assert!(!busy.is_finished(), "messages did not renew the idle deadline");
            busy.abort();
            let _ = busy.await;
        });
    }

    /// A user's change of what the sensor holds is admitted like every sensor command: while the sensor
    /// owner is full it is busy at once, and nothing changes.
    #[test]
    fn a_mute_change_is_busy_at_once_while_the_sensor_owner_is_full() {
        let dir = Scratch::new();
        let (app, _rx) = app(&dir);
        let held: Vec<_> = std::iter::from_fn(|| sensor::admit(&app.sh).ok()).take(64).collect();
        assert!(!held.is_empty() && sensor::admit(&app.sh).is_err());
        let before = lock(&app.sh.noise).mute;
        let r = runtime().block_on(run_cmd(&app, "noise.mute", &json!({ "on": !before })));
        assert_eq!(r.err().as_deref(), Some(sensor::SENSOR_BUSY));
        assert_eq!(lock(&app.sh.noise).mute, before, "nothing changed");
        drop(held);
    }

    /// A slow disk command and a slow sensor command never delay a later quick command's
    /// reply or a pong on the same connection, and the sensor lane does not wait for the disk lane.
    #[test]
    fn a_slow_command_never_delays_a_quick_reply_or_a_pong() {
        let dir = Scratch::new();
        let (app, _rx) = app(&dir);
        frozen_runtime().block_on(async move {
            let (incoming, mut outgoing, server) = connection(app, None);
            let disk = CommandGate::new();
            let sensor = CommandGate::new();
            input(&incoming, json!({"t":"cmd", "id":1, "op":"test.slow_disk", "args":{"gate":disk.id}}));
            disk.started(1).await;
            input(&incoming, json!({"t":"cmd", "id":2, "op":"test.slow_sensor", "args":{"gate":sensor.id}}));
            sensor.started(1).await;
            input(&incoming, json!({"t":"cmd", "id":3, "op":"render.set", "args":{"count_max":77}}));
            input(&incoming, json!({"t":"ping", "id":4, "c_us":0}));
            let mut quick = vec![answer(&mut outgoing).await["id"].as_u64().unwrap(), answer(&mut outgoing).await["id"].as_u64().unwrap()];
            quick.sort_unstable();
            assert_eq!(quick, [3, 4], "quick replies waited for held commands");
            disk.release(1);
            sensor.release(1);
            let mut slow = vec![answer(&mut outgoing).await["id"].as_u64().unwrap(), answer(&mut outgoing).await["id"].as_u64().unwrap()];
            slow.sort_unstable();
            assert_eq!(slow, [1, 2]);
            server.abort();
            let _ = server.await;
        });
    }

    /// Disk commands past the lane's bound are answered busy at once, not queued behind the running ones.
    #[test]
    fn a_disk_command_past_the_lane_bound_is_busy_at_once() {
        let dir = Scratch::new();
        let (app, _rx) = app(&dir);
        frozen_runtime().block_on(async move {
            let (incoming, mut outgoing, server) = connection(app, None);
            let gate = CommandGate::new();
            for id in 1..=DISK_RUNNING as u64 {
                input(&incoming, json!({"t":"cmd", "id":id, "op":"test.slow_disk", "args":{"gate":gate.id}}));
            }
            gate.started(DISK_RUNNING as u32).await;
            input(&incoming, json!({"t":"cmd", "id":DISK_RUNNING + 1, "op":"test.slow_disk", "args":{"gate":gate.id}}));
            let busy = answer(&mut outgoing).await;
            assert_eq!(busy["id"], DISK_RUNNING + 1);
            assert_eq!(busy["error"]["code"], "busy");
            gate.release(DISK_RUNNING);
            for _ in 0..DISK_RUNNING { assert_eq!(answer(&mut outgoing).await["ok"], true); }
            server.abort();
            let _ = server.await;
        });
    }

    /// A page whose socket stopped taking data has its commands still read and run while
    /// the writer is blocked, and the connection ends after SEND_STALL.
    #[test]
    fn a_connection_whose_socket_stopped_still_runs_commands_and_ends_at_the_stall_limit() {
        let dir = Scratch::new();
        let (app, _rx) = app(&dir);
        let sh = app.sh.clone();
        frozen_runtime().block_on(async move {
            let sink_gate = Arc::new(tokio::sync::Semaphore::new(1));
            let (incoming, mut outgoing, server) = connection(app, Some(sink_gate));
            output(&mut outgoing).await;
            while sh.events.receiver_count() == 0 { tokio::task::yield_now().await; }
            sh.events.send(Arc::new(json!({"t":"event", "blocked":true}).to_string())).unwrap();
            assert_eq!(output(&mut outgoing).await["blocked"], true);
            let stalled_at = tokio::time::Instant::now();
            let view = CommandGate::new();
            input(&incoming, json!({"t":"cmd", "id":1, "op":"render.set", "args":{"count_max":77}}));
            input(&incoming, json!({"t":"cmd", "id":2, "op":"test.slow_view", "args":{"gate":view.id}}));
            view.started(1).await;
            assert_eq!(lock(&sh.cfg).count_max, 77, "intake stopped while the writer was blocked");
            view.release(1);
            tokio::time::advance(SEND_STALL - Duration::from_nanos(1)).await;
            assert!(!server.is_finished(), "writer stopped before its deadline");
            tokio::time::advance(Duration::from_nanos(1)).await;
            server.await.unwrap();
            assert_eq!(stalled_at.elapsed(), SEND_STALL);
        });
    }

    async fn websocket_reply(app: App, op: &str) -> Value {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let router = Router::new().route("/ws/v1", get(ws)).with_state(app);
        let server = tokio::spawn(async move { axum::serve(listener, router).await.unwrap(); });
        let mut socket = tokio::net::TcpStream::connect(address).await.unwrap();
        socket.write_all(b"GET /ws/v1 HTTP/1.1\r\nHost: localhost\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n").await.unwrap();
        let mut header = Vec::new();
        while !header.ends_with(b"\r\n\r\n") { header.push(socket.read_u8().await.unwrap()); }
        assert!(header.starts_with(b"HTTP/1.1 101"));
        let text = json!({"t":"cmd","id":1,"op":op,"args":{"id":"missing"}}).to_string().into_bytes();
        assert!(text.len() < 126);
        let mask = [1u8,2,3,4];
        let mut frame = vec![0x81,0x80 | text.len() as u8];
        frame.extend_from_slice(&mask);
        frame.extend(text.iter().enumerate().map(|(i,b)| b ^ mask[i % 4]));
        socket.write_all(&frame).await.unwrap();
        let reply = async {
            loop {
                let _flags = socket.read_u8().await.unwrap();
                let code = socket.read_u8().await.unwrap() & 127;
                let len = match code { 126 => socket.read_u16().await.unwrap() as usize, 127 => socket.read_u64().await.unwrap() as usize, n => n as usize };
                assert!(len < 1 << 20);
                let mut payload = vec![0;len];
                socket.read_exact(&mut payload).await.unwrap();
                if let Ok(value) = serde_json::from_slice::<Value>(&payload) {
                    if value["t"] == "reply" { break value; }
                }
            }
        }.await;
        drop(socket);
        server.abort();
        let _ = server.await;
        reply
    }

    #[test]
    fn websocket_commands_share_heavy_admission_and_report_player_errors() {
        let dir = Scratch::new();
        let (app, rx) = app(&dir);
        runtime().block_on(async {
            let permit = heavy(&app.sh).await.unwrap();
            for op in ["snapshot","clip.verify","player.open"] {
                let reply = websocket_reply(app.clone(), op).await;
                assert_eq!(reply["ok"], false);
                assert_eq!(reply["error"]["code"], "busy");
                assert_eq!(reply["error"]["message"], BUSY);
            }
            drop(permit);
            for _ in 0..64 { lock(&app.player).try_send(Cmd::Pause).unwrap(); }
            let reply = websocket_reply(app.clone(), "player.pause").await;
            assert_eq!(reply["ok"], false);
            assert_eq!(reply["error"]["message"], PLAYER_BUSY);
            drop(rx);
            let reply = websocket_reply(app.clone(), "player.pause").await;
            assert_eq!(reply["ok"], false);
            assert_eq!(reply["error"]["message"], "The player stopped working. Restart Studio.");
            let response = cmd_http(State(app), Json(json!({"op":"player.pause"}))).await;
            assert_eq!(response.status(), StatusCode::UNPROCESSABLE_ENTITY);
        });
    }

    #[test]
    fn full_player_channel_returns_a_plain_error_without_queueing() {
        let dir = Scratch::new();
        let (app, rx) = app(&dir);
        for _ in 0..64 { lock(&app.player).try_send(Cmd::Pause).unwrap(); }
        let mut events = app.sh.events.subscribe();
        runtime().block_on(async {
            let response = cmd_http(State(app), Json(json!({"op":"player.pause"}))).await;
            assert_eq!(response.status(), StatusCode::CONFLICT);
            let bytes = axum::body::to_bytes(response.into_body(), 4096).await.unwrap();
            let value: Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(value["error"]["code"], "busy");
            assert_eq!(value["error"]["message"], PLAYER_BUSY);
        });
        assert_eq!(rx.try_iter().count(), 64);
        assert!(events.try_recv().unwrap().contains(PLAYER_BUSY));
    }

    #[test]
    fn direct_command_returns_queue_errors() {
        let dir = Scratch::new();
        let (app, rx) = app(&dir);
        for _ in 0..64 { lock(&app.player).try_send(Cmd::Pause).unwrap(); }
        runtime().block_on(async {
            assert!(run_cmd(&app, "player.pause", &json!({})).await.is_err(), "WebSocket path falsely acknowledged a full queue");
            drop(rx);
            assert!(run_cmd(&app, "player.pause", &json!({})).await.is_err(), "stopped player was acknowledged");
        });
    }

    #[test]
    fn small_reads_never_wait_for_or_refuse_on_heavy_work() {
        let dir = Scratch::new();
        let (app, _) = app(&dir);
        frozen_runtime().block_on(async {
            let _permit = heavy(&app.sh).await.unwrap();
            let list = clip_list(State(app.clone())).await;
            assert_eq!(list.status(), StatusCode::OK, "the clip list while heavy work runs");
            let thumb = clip_thumb(State(app.clone()), Path("c_000000000001".into())).await;
            assert_ne!(thumb.status(), StatusCode::CONFLICT, "a thumbnail while heavy work runs");
            let meta = clip_get(State(app.clone()), Path("c_000000000001".into())).await;
            assert_ne!(meta.status(), StatusCode::CONFLICT);
        });
    }

    #[test]
    fn heavy_admission_is_immediate() {
        let dir = Scratch::new();
        let (app, _) = app(&dir);
        runtime().block_on(async {
            let _permit = heavy(&app.sh).await.unwrap();
            let result = heavy(&app.sh).now_or_never().expect("busy requests must not suspend");
            assert_eq!(result.unwrap_err(), "Studio is busy. Try again in a moment.");
        });
    }

    /// A picture choice is in the sensor history at once, so a clip names the choice in force at its
    /// packets (without a note it kept naming the earlier choice until some sensor write happened).
    #[test]
    fn a_picture_noise_choice_reaches_the_clip_history() {
        let dir = Scratch::new();
        let (app, _) = app(&dir);
        lock(&app.sh.noise).camera(1, true);
        app.sh.sensor_note();
        runtime().block_on(async { run_cmd(&app, "noise.set", &json!({ "mode": "all" })).await.unwrap() });
        assert_eq!(lock(&app.sh.sensor_log).back().unwrap().state["view_noise"], "all");
    }

    /// A browser connection the path stopped carrying (live: one segment's retransmissions kept being lost and the
    /// kernel's retry timer backed off past a minute) is dropped after `SEND_STALL`, so its commands are not left
    /// unread; a connection that takes its messages keeps going.
    #[test]
    fn a_send_the_connection_never_takes_ends_it_after_the_stall_limit() {
        use std::pin::Pin;
        use std::task::{Context, Poll};
        struct Sink { stuck: bool, sent: usize }
        impl futures_util::Sink<Message> for Sink {
            type Error = ();
            fn poll_ready(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<Result<(), ()>> {
                if self.stuck { Poll::Pending } else { Poll::Ready(Ok(())) }
            }
            fn start_send(mut self: Pin<&mut Self>, _: Message) -> Result<(), ()> {
                self.sent += 1;
                Ok(())
            }
            fn poll_flush(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<Result<(), ()>> {
                if self.stuck { Poll::Pending } else { Poll::Ready(Ok(())) }
            }
            fn poll_close(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<Result<(), ()>> {
                Poll::Ready(Ok(()))
            }
        }
        frozen_runtime().block_on(async {
            let mut ok = Sink { stuck: false, sent: 0 };
            assert!(send_within(&mut ok, Message::Text("m".into())).await);
            assert_eq!(ok.sent, 1);
            let mut stuck = Sink { stuck: true, sent: 0 };
            let send = send_within(&mut stuck, Message::Text("m".into()));
            tokio::pin!(send);
            assert!(send.as_mut().now_or_never().is_none());
            tokio::time::advance(SEND_STALL - Duration::from_nanos(1)).await;
            assert!(send.as_mut().now_or_never().is_none(), "send timed out early");
            tokio::time::advance(Duration::from_nanos(1)).await;
            assert!(!send.await, "a send that never completes ends the connection");
        });
    }

    #[test]
    fn heavy_http_and_upload_requests_return_busy_immediately() {
        let dir = Scratch::new();
        let (app, _) = app(&dir);
        runtime().block_on(async {
            let _permit = heavy(&app.sh).await.unwrap();
            let response = clip_verify(State(app.clone()), Path("missing".into()), Query(HashMap::new())).now_or_never().expect("busy verification must not suspend");
            let bytes = axum::body::to_bytes(response.into_body(), 4096).await.unwrap();
            let value: Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(value["error"], command_error(BUSY));
            assert_eq!(value["error"]["code"], "busy");
            let snapshot = snap_upload(State(app.clone()), HeaderMap::new(), Body::from("bad png")).await;
            let bytes = axum::body::to_bytes(snapshot.into_body(), 4096).await.unwrap();
            let value: Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(value["error"]["message"], BUSY);
            let command = cmd_http(State(app.clone()), Json(json!({"op":"snapshot"}))).await;
            assert_eq!(command.status(), StatusCode::CONFLICT);
        });
    }

    #[test]
    fn cancelled_http_work_keeps_its_permit_until_disk_work_returns() {
        let dir = Scratch::new();
        let (app, _) = app(&dir);
        runtime().block_on(async {
            let (started_tx, started_rx) = tokio::sync::oneshot::channel();
            let (finish_tx, finish_rx) = std::sync::mpsc::channel();
            let sh = app.sh.clone();
            let request = tokio::spawn(async move { heavy_blocking(&sh, move || { started_tx.send(()).unwrap(); finish_rx.recv().unwrap(); }).await });
            started_rx.await.unwrap();
            request.abort();
            let _ = request.await;
            assert_eq!(app.sh.heavy.available_permits(), 0);
            finish_tx.send(()).unwrap();
            let returned = app.sh.heavy.acquire().await.unwrap();
            drop(returned);
            assert_eq!(app.sh.heavy.available_permits(), 1);
        });
    }

    #[test]
    fn concurrent_imports_share_and_release_one_free_space_budget() {
        let dir = Scratch::new();
        let (app, _) = app(&dir);
        let mut one = ImportBudget { sh: app.sh.clone(), bytes: 0 };
        let mut two = ImportBudget { sh: app.sh.clone(), bytes: 0 };
        let free = Some((5 << 30) + 100);
        one.reserve(60, || free).unwrap();
        assert!(two.reserve(60, || free).is_err());
        two.reserve(40, || free).unwrap();
        assert_eq!(app.sh.import_bytes.load(Relaxed), 100);
        drop(one);
        two.reserve(60, || free).unwrap();
        drop(two);
        assert_eq!(app.sh.import_bytes.load(Relaxed), 0);
    }

    #[test]
    fn committed_import_consumption_is_not_released_as_free_space() {
        let dir = Scratch::new();
        let (app, _) = app(&dir);
        let mut slow = ImportBudget { sh: app.sh.clone(), bytes: 0 };
        let mut completed = ImportBudget { sh: app.sh.clone(), bytes: 0 };
        let initial_free = Some((5 << 30) + 100);
        slow.reserve(10, || initial_free).unwrap();
        completed.reserve(60, || initial_free).unwrap();
        completed.committed(60);
        drop(completed);
        assert!(slow.reserve(40, || Some((5 << 30) + 40)).is_err(), "committed upload bytes were reused against a stale snapshot");
    }

    #[test]
    fn download_uses_manifest_part_number_after_a_collision() {
        let dir = Scratch::new();
        let (app, _) = app(&dir);
        let id = "c_20261020T190000Z_0a1f";
        let file = format!("{id}.p002.mcap");
        std::fs::write(app.clips.dir.join(&file), b"part two").unwrap();
        std::fs::write(app.clips.dir.join(format!("{id}.json")), json!({"id": id,"status":"complete","parts":[{"n":2,"file":file}]}).to_string()).unwrap();
        runtime().block_on(async {
            let response = clip_download(State(app), Path(id.into()), Query(HashMap::from([("part".into(),"2".into())]))).await;
            assert_eq!(response.status(), StatusCode::OK);
            assert_eq!(axum::body::to_bytes(response.into_body(), 4096).await.unwrap(), b"part two"[..]);
        });
    }

    #[test]
    fn invalid_import_is_not_published_and_startup_removes_abandoned_parts() {
        let dir = Scratch::new();
        let (app, _) = app(&dir);
        let imports = dir.0.join("imports");
        std::fs::create_dir_all(&imports).unwrap();
        let abandoned = imports.join(".old.raw.1.part");
        std::fs::write(&abandoned, "leftover").unwrap();
        std::fs::write(imports.join("keep.raw"), "keep").unwrap();
        let _ = Clips::new(app.sh.clone());
        assert!(!abandoned.exists());
        assert_eq!(std::fs::read(imports.join("keep.raw")).unwrap(), b"keep");
        let shared = app.sh.clone();
        runtime().block_on(async {
            let response = import(State(app), Query(HashMap::from([("name".into(), "bad.raw".into())])), Body::from("not an event recording")).await;
            assert_eq!(response.status(), StatusCode::UNPROCESSABLE_ENTITY);
        });
        assert!(!imports.join("bad.raw").exists());
        assert!(!std::fs::read_dir(&imports).unwrap().flatten().any(|e| e.file_name().to_string_lossy().ends_with(".part")));
        assert_eq!(shared.import_bytes.load(Relaxed), 0);
    }

    #[test]
    fn player_open_reserves_heavy_work_until_the_player_consumes_it() {
        let dir = Scratch::new();
        let (app, rx) = app(&dir);
        app.play(Cmd::Open(Src::File(PathBuf::from("missing.raw")))).unwrap();
        assert_eq!(app.sh.heavy.available_permits(), 0);
        assert_eq!(app.play(Cmd::Open(Src::File(PathBuf::from("another.raw")))).unwrap_err(), BUSY);
        let command = rx.recv().unwrap();
        assert!(matches!(command, Cmd::AdmittedOpen(..)));
        assert_eq!(app.sh.heavy.available_permits(), 0);
        drop(command);
        assert_eq!(app.sh.heavy.available_permits(), 1);
    }

    #[test]
    fn import_busy_validation_never_publishes_an_unvalidated_file() {
        let dir = Scratch::new();
        let (app, _) = app(&dir);
        *lock(&app.clips.test_space) = Some((100 << 30, 100 << 30));
        runtime().block_on(async {
            let _permit = heavy(&app.sh).await.unwrap();
            let response = import(State(app.clone()), Query(HashMap::from([("name".into(),"bad.raw".into())])), Body::from("bad raw")).await;
            let bytes = axum::body::to_bytes(response.into_body(), 4096).await.unwrap();
            let value: Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(value["error"], command_error(BUSY));
            assert!(!app.sh.data_dir.join("imports/bad.raw").exists());
            assert!(std::fs::read_dir(app.sh.data_dir.join("imports")).map_or(true, |r| r.count() == 0));
        });
    }

    #[test]
    fn shutdown_exit_child() {
        let Ok(case) = std::env::var("STUDIO_SHUTDOWN_EXIT_CASE") else { return };
        let result = match case.as_str() {
            "saved" | "fatal" => Ok((1, 0)),
            "unfinished" => Ok((0, 1)),
            _ => Err("worker failed".to_string()),
        };
        std::process::exit(shutdown_exit_code(&result, case == "fatal"));
    }

    /// M1: when the sensor cannot be served any more, Studio's own request to exit ends the wait for a stop signal.
    #[test]
    fn studios_own_request_to_exit_ends_the_wait_for_a_stop_signal() {
        let dir = Scratch::new();
        let (app, _rx) = app(&dir);
        runtime().block_on(async move {
            let waiting = stop_requested(&app.sh);
            tokio::pin!(waiting);
            assert!(waiting.as_mut().now_or_never().is_none(), "no signal and no request: it keeps waiting");
            app.sh.fatal("The sensor stopped answering");
            let fatal = waiting.now_or_never().expect("the request ends the wait without suspending");
            assert!(fatal, "the wait reports that Studio itself asked to exit");
            assert_eq!(lock(&app.sh.fatal).as_deref(), Some("The sensor stopped answering"));
        });
    }

    #[cfg(target_os = "linux")]
    struct SavingStudio(std::process::Child);

    #[cfg(target_os = "linux")]
    impl Drop for SavingStudio {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }

    #[cfg(target_os = "linux")]
    fn slow_studio(home: &std::path::Path, release_after: Option<u32>) -> SavingStudio {
        use std::io::BufRead;
        let directory = home.join("openevent-studio");
        std::fs::create_dir_all(&directory).unwrap();
        let mut child = std::process::Command::new("python3")
            .args(["-c", r#"import os,pathlib,signal,sys,time
directory=pathlib.Path(os.environ['HOME'])/'openevent-studio'
def stop(*_):
    if sys.argv[1]=='save':
        time.sleep(.3)
        for name in ['studio.wrapper.pid','studio.wrapper.identity.json']:
            (directory/name).unlink(missing_ok=True)
        sys.exit(0)
signal.signal(signal.SIGTERM,stop)
print('ready',flush=True)
while True: time.sleep(.02)
"#, if release_after.is_some() { "save" } else { "wait" }])
            .env("HOME", home)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::null())
            .spawn().unwrap();
        let mut ready = String::new();
        std::io::BufReader::new(child.stdout.take().unwrap()).read_line(&mut ready).unwrap();
        assert_eq!(ready, "ready\n", "stand-in must install its TERM handler first");
        std::fs::write(directory.join("studio.wrapper.pid"), child.id().to_string()).unwrap();
        let stat = std::fs::read_to_string(format!("/proc/{}/stat", child.id())).unwrap();
        let ticks = stat.rsplit_once(") ").unwrap().1.split_whitespace().nth(19).unwrap().parse::<u64>().unwrap();
        let boot = std::fs::read_to_string("/proc/sys/kernel/random/boot_id").unwrap();
        std::fs::write(directory.join("studio.wrapper.identity.json"), json!({"pid": child.id(), "start_ticks": ticks, "boot_id": boot.trim()}).to_string()).unwrap();
        SavingStudio(child)
    }

    #[cfg(target_os = "linux")]
    fn alive(pid: u32) -> bool {
        // a zombie has exited; it only waits to be reaped
        std::fs::read_to_string(format!("/proc/{pid}/status")).is_ok_and(|s| !s.lines().any(|l| l.starts_with("State:") && l.contains('Z')))
    }

    #[cfg(target_os = "linux")]
    fn stop_script(home: &std::path::Path, wait_s: Option<&str>) -> (i32, String) {
        let script = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("pi/stop.sh");
        let mut c = std::process::Command::new("bash");
        c.arg(script).env("HOME", home).env("STUDIO_DIR", home.join("openevent-studio")).env("PATH", "/usr/bin:/bin");
        if let Some(w) = wait_s {
            c.env("STOP_WAIT_S", w);
        }
        let out = c.output().unwrap();
        (out.status.code().unwrap_or(-1), String::from_utf8_lossy(&out.stdout).into_owned())
    }

    /// The stop script waited 5 s, printed "stopped" and deleted the pid file while Studio, which may take 8 s to end its
    /// recordings, was still running with the camera and the data folder.
    #[cfg(target_os = "linux")]
    #[test]
    fn stop_script_says_stopped_only_when_studio_has_exited() {
        let dir = Scratch::new();
        let child = slow_studio(&dir.0, Some(30));
        let pid = child.0.id();
        let began = Instant::now();
        let (code, said) = stop_script(&dir.0, None);
        let running = alive(pid);
        let pid_file = dir.0.join("openevent-studio/studio.wrapper.pid").exists();
        assert!(!running, "stop.sh returned (said {said:?}) while Studio was still ending its recordings");
        assert_eq!(code, 0, "{said}");
        assert!(said.contains("stopped"), "{said}");
        assert!(!pid_file, "the pid file goes once Studio has gone");
        assert!(began.elapsed() >= Duration::from_millis(250), "stop must wait for saving to finish");
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn stop_script_keeps_the_pid_and_fails_when_studio_is_still_saving_at_its_limit() {
        let dir = Scratch::new();
        let child = slow_studio(&dir.0, None);
        let pid = child.0.id();
        let (code, said) = stop_script(&dir.0, Some("1"));
        let pid_file = dir.0.join("openevent-studio/studio.wrapper.pid").exists();
        let running = alive(pid);
        assert!(running, "the stand-in ended before the limit");
        assert_ne!(code, 0, "still running is not success: {said}");
        assert!(!said.contains("stopped "), "{said}");
        assert!(pid_file, "the pid file stays while Studio runs");
    }

    #[test]
    fn shutdown_result_reaches_the_process_exit_status() {
        for (case, code) in [("saved",0),("unfinished",1),("failed",1),("fatal",1)] {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact","regression_tests::shutdown_exit_child"])
                .env("STUDIO_SHUTDOWN_EXIT_CASE", case).output().unwrap().status;
            assert_eq!(status.code(), Some(code), "{case}");
        }
    }

    #[test]
    fn regression_r05_stalled_snapshot_does_not_take_heavy_work() {
        let dir = Scratch::new();
        let (app, _) = app(&dir);
        frozen_runtime().block_on(async {
            let polled = Arc::new(std::sync::atomic::AtomicBool::new(false));
            let seen = polled.clone();
            let body = Body::from_stream(futures_util::stream::poll_fn(move |_| {
                seen.store(true, Relaxed);
                std::task::Poll::Pending::<Option<Result<Vec<u8>, std::io::Error>>>
            }));
            let upload = snap_upload(State(app.clone()), HeaderMap::new(), body);
            tokio::pin!(upload);
            assert!(upload.as_mut().now_or_never().is_none());
            assert!(polled.load(Relaxed));
            let result = heavy_blocking(&app.sh, || "heavy command ran").await;
            assert_eq!(result.unwrap(), "heavy command ran");
        });
    }

    #[test]
    fn regression_r19_busy_import_never_polls_or_creates_a_file() {
        let dir = Scratch::new();
        let (app, _) = app(&dir);
        runtime().block_on(async {
            let _permit = heavy(&app.sh).await.unwrap();
            let polled = Arc::new(std::sync::atomic::AtomicBool::new(false));
            let seen = polled.clone();
            let body = Body::from_stream(futures_util::stream::poll_fn(move |_| {
                seen.store(true, Relaxed);
                std::task::Poll::Ready(Some(Ok::<_, std::io::Error>(vec![0u8; 1])))
            }).take(1));
            let response = import(State(app.clone()), Query(HashMap::from([("name".into(), "busy.raw".into())])), body).await;
            assert_eq!(response.status(), StatusCode::CONFLICT);
            assert!(!polled.load(Relaxed), "busy import consumed the body");
            assert!(!app.sh.data_dir.join("imports").exists(), "busy import created storage");
        });
    }

    fn never_body() -> Body {
        Body::from_stream(futures_util::stream::pending::<Result<Vec<u8>, std::io::Error>>())
    }

    #[test]
    fn regression_r05_snapshot_slots_expire_and_are_reusable() {
        let dir = Scratch::new();
        let (app, _) = app(&dir);
        app.sh.receive_deadline_ms.store(60, Relaxed);
        frozen_runtime().block_on(async {
            let one = snap_upload(State(app.clone()), HeaderMap::new(), never_body());
            let two = snap_upload(State(app.clone()), HeaderMap::new(), never_body());
            tokio::pin!(one, two);
            assert!(one.as_mut().now_or_never().is_none());
            assert!(two.as_mut().now_or_never().is_none());
            assert_eq!(app.sh.snapshot_uploads.available_permits(), 0);
            let polled = Arc::new(std::sync::atomic::AtomicBool::new(false));
            let seen=polled.clone();
            let rejected=Body::from_stream(futures_util::stream::poll_fn(move |_| {
                seen.store(true, Relaxed);
                std::task::Poll::Pending::<Option<Result<Vec<u8>,std::io::Error>>>
            }));
            assert_eq!(snap_upload(State(app.clone()),HeaderMap::new(),rejected).await.status(),StatusCode::CONFLICT);
            assert!(!polled.load(Relaxed));
            assert!(heavy_blocking(&app.sh, || ()).await.is_ok());
            tokio::time::advance(Duration::from_millis(59)).await;
            assert!(one.as_mut().now_or_never().is_none());
            assert!(two.as_mut().now_or_never().is_none());
            tokio::time::advance(Duration::from_millis(1)).await;
            assert_eq!(one.await.status(),StatusCode::REQUEST_TIMEOUT);
            assert_eq!(two.await.status(),StatusCode::REQUEST_TIMEOUT);
            assert_eq!(app.sh.snapshot_uploads.available_permits(), 2);
            assert_eq!(snap_upload(State(app.clone()),HeaderMap::new(),Body::from("bad")).await.status(),StatusCode::UNPROCESSABLE_ENTITY);
            assert_eq!(app.sh.snapshot_uploads.available_permits(), 2);
        });
    }

    #[test]
    fn regression_r19_import_slot_busy_and_idle_deadline_clean_up() {
        let dir = Scratch::new();
        let (app, _) = app(&dir);
        app.sh.receive_deadline_ms.store(50, Relaxed);
        frozen_runtime().block_on(async {
            let slot = app.sh.import_uploads.clone().try_acquire_owned().unwrap();
            let response = import(State(app.clone()), Query(HashMap::from([("name".into(), "slot.raw".into())])), never_body()).now_or_never().expect("busy upload must not suspend");
            assert_eq!(response.status(), StatusCode::CONFLICT);
            assert!(!app.sh.data_dir.join("imports").exists());
            drop(slot);
            let (started_tx, started_rx) = tokio::sync::oneshot::channel();
            let mut started = Some(started_tx);
            let body = Body::from_stream(futures_util::stream::poll_fn(move |_| {
                if let Some(started) = started.take() { started.send(()).unwrap(); }
                std::task::Poll::Pending::<Option<Result<Vec<u8>, std::io::Error>>>
            }));
            let upload = tokio::spawn(import(State(app.clone()), Query(HashMap::from([("name".into(), "idle.raw".into())])), body));
            started_rx.await.unwrap();
            tokio::time::advance(Duration::from_millis(49)).await;
            assert!(!upload.is_finished(), "import deadline fired early");
            tokio::time::advance(Duration::from_millis(1)).await;
            assert_eq!(upload.await.unwrap().status(), StatusCode::REQUEST_TIMEOUT);
            assert_eq!(std::fs::read_dir(app.sh.data_dir.join("imports")).unwrap().count(), 0);
            assert_eq!(app.sh.import_uploads.available_permits(), 1);
            assert_eq!(app.sh.import_bytes.load(Relaxed), 0);
        });
    }

    #[test]
    fn regression_r19_validation_rechecks_heavy_and_removes_temp() {
        let dir=Scratch::new();
        let (app,_)=app(&dir);
        let shared=app.sh.clone();
        *lock(&app.clips.test_space)=Some((100<<30,100<<30));
        runtime().block_on(async {
            let gate=app.sh.heavy.clone();
            let body=Body::from_stream(futures_util::stream::once(async move {
                let permit=gate.try_acquire_owned().unwrap();
                // Keep the competing operation admitted through validation's recheck.
                Ok::<_,std::io::Error>((permit,vec![0u8;1]))
            }).map(|result| result.map(|(permit,bytes)| { permit.forget(); bytes })));
            let response=import(State(app.clone()),Query(HashMap::from([("name".into(),"late.raw".into())])),body).await;
            assert_eq!(response.status(),StatusCode::CONFLICT);
            assert_eq!(std::fs::read_dir(app.sh.data_dir.join("imports")).unwrap().count(),0);
            shared.heavy.add_permits(1);
        });
    }


    #[test]
    fn fix5_d07_calibration_refused_while_heavy_is_held() {
        let dir = Scratch::new();
        let (app, _rx) = app(&dir);
        runtime().block_on(async {
            let _permit = heavy(&app.sh).await.unwrap();
            let answer = run_cmd(&app, "storage.calibrate", &json!({})).now_or_never().expect("busy calibration must not suspend");
            assert!(matches!(answer, Err(ref e) if e == BUSY), "calibration bypassed admission: {answer:?}");
            assert!(!app.clips.dir.join(".write_probe").exists());
        });
    }

    #[test]
    fn fix5_d15_snapshot_by_id_outside_first_page() {
        let dir = Scratch::new();
        let (app, _rx) = app(&dir);
        let folder = snap::snap_dir(&app.sh);
        std::fs::create_dir(&folder).unwrap();
        for n in 0..600 {
            let id = format!("s_20261020T120000Z_{n:04x}");
            std::fs::write(folder.join(format!("{id}.json")), json!({"id":id,"name":"test"}).to_string()).unwrap();
        }
        runtime().block_on(async {
            let r = snap_file(State(app), Path("s_20261020T120000Z_0000".into()), Query(HashMap::new())).await;
            assert_eq!(r.status(), StatusCode::OK);
            let b = axum::body::to_bytes(r.into_body(), 4096).await.unwrap();
            assert_eq!(serde_json::from_slice::<Value>(&b).unwrap()["id"], "s_20261020T120000Z_0000");
        });
    }

    #[test]
    fn fix5_d16_ninth_small_read_is_busy_immediately() {
        let dir = Scratch::new();
        let (app, _rx) = app(&dir);
        frozen_runtime().block_on(async {
            let (started_tx, mut started_rx) = tokio::sync::mpsc::unbounded_channel();
            let mut release = Vec::new();
            let mut tasks = Vec::new();
            for _ in 0..8 {
                let (tx, rx) = std::sync::mpsc::channel();
                release.push(tx);
                let sh = app.sh.clone();
                let started = started_tx.clone();
                tasks.push(tokio::spawn(async move { small_read(&sh, move || { started.send(()).unwrap(); rx.recv().unwrap(); }).await }));
            }
            for _ in 0..8 { started_rx.recv().await.unwrap(); }
            let ninth = clip_list(State(app.clone())).now_or_never();
            for tx in release { tx.send(()).unwrap(); }
            for task in tasks { task.await.unwrap().unwrap(); }
            assert_eq!(ninth.expect("ninth read suspended").status(), StatusCode::CONFLICT);
        });
    }


    #[test]
    fn fix5_d15_http_page_response_and_limits() {
        let dir = Scratch::new();
        let (app, _rx) = app(&dir);
        let folder = snap::snap_dir(&app.sh);
        std::fs::create_dir(&folder).unwrap();
        for n in 0..600 {
            let id = format!("s_20261020T120000Z_{n:04x}");
            std::fs::write(folder.join(format!("{id}.json")), json!({"id":id,"file":format!("{id}.png"),"name":format!("Snapshot {n}")}).to_string()).unwrap();
        }
        runtime().block_on(async {
            let r = snaps(State(app.clone()), Query(HashMap::new())).await;
            assert_eq!(r.status(), StatusCode::OK);
            let b = axum::body::to_bytes(r.into_body(), 1 << 20).await.unwrap();
            let v: Value = serde_json::from_slice(&b).unwrap();
            assert_eq!(v["snapshots"].as_array().unwrap().len(), 200);
            let r = snaps(State(app.clone()), Query(HashMap::from([("limit".into(), "9999".into())]))).await;
            let b = axum::body::to_bytes(r.into_body(), 1 << 20).await.unwrap();
            assert_eq!(serde_json::from_slice::<Value>(&b).unwrap()["snapshots"].as_array().unwrap().len(), 500);
            let r = snaps(State(app.clone()), Query(HashMap::from([("limit".into(), "2".into())]))).await;
            let b = axum::body::to_bytes(r.into_body(), 1 << 20).await.unwrap();
            let v: Value = serde_json::from_slice(&b).unwrap();
            assert_eq!(v, json!({"snapshots":[
                {"id":"s_20261020T120000Z_0257","file":"s_20261020T120000Z_0257.png","name":"Snapshot 599","png_bytes":null},
                {"id":"s_20261020T120000Z_0256","file":"s_20261020T120000Z_0256.png","name":"Snapshot 598","png_bytes":null}
            ],"next":"s_20261020T120000Z_0256"}));
            println!("SNAPSHOT_RESPONSE_JSON={v}");
            let next = snaps(State(app.clone()), Query(HashMap::from([("limit".into(), "2".into()),("before".into(), v["next"].as_str().unwrap().into())]))).await;
            let b = axum::body::to_bytes(next.into_body(), 1 << 20).await.unwrap();
            assert_eq!(serde_json::from_slice::<Value>(&b).unwrap()["snapshots"][0]["id"], "s_20261020T120000Z_0255");
            assert_eq!(snaps(State(app.clone()), Query(HashMap::from([("before".into(), "../bad".into())]))).await.status(), StatusCode::UNPROCESSABLE_ENTITY);
            assert_eq!(snap_file(State(app), Path("s_20261020T120000Z_ffff".into()), Query(HashMap::new())).await.status(), StatusCode::NOT_FOUND);
        });
    }

    #[test]
    fn fix5_d16_small_read_deadline_retains_slot_until_work_finishes() {
        let dir = Scratch::new();
        let (app, _rx) = app(&dir);
        frozen_runtime().block_on(async {
            let (started_tx, started_rx) = tokio::sync::oneshot::channel();
            let (release_tx, release_rx) = std::sync::mpsc::channel();
            let sh = app.sh.clone();
            let task = tokio::spawn(async move {
                small_read_with_deadline(&sh, Duration::from_millis(30), move || {
                    started_tx.send(()).unwrap();
                    release_rx.recv().unwrap();
                }).await
            });
            started_rx.await.unwrap();
            tokio::time::advance(Duration::from_millis(29)).await;
            assert!(!task.is_finished(), "read deadline fired early");
            tokio::time::advance(Duration::from_millis(1)).await;
            assert_eq!(task.await.unwrap().unwrap_err(), BUSY);
            assert_eq!(app.sh.read_slots.available_permits(), 7, "timeout released a still-running read");
            release_tx.send(()).unwrap();
            let all = app.sh.read_slots.acquire_many(8).await.unwrap();
            drop(all);
            assert_eq!(clip_list(State(app)).await.status(), StatusCode::OK);
        });
    }

    #[test]
    fn fix5_d16_every_small_read_handler_uses_admission() {
        let dir = Scratch::new();
        let (app, _rx) = app(&dir);
        runtime().block_on(async {
            let _slots = app.sh.read_slots.clone().try_acquire_many_owned(8).unwrap();
            let sid = "s_20261020T120000Z_0001";
            let cid = "c_20261020T120000Z_0001";
            let responses = [
                snaps(State(app.clone()), Query(HashMap::new())).await,
                snap_file(State(app.clone()), Path(sid.into()), Query(HashMap::new())).await,
                snap_file(State(app.clone()), Path(format!("{sid}.png")), Query(HashMap::new())).await,
                clip_list(State(app.clone())).await,
                clip_get(State(app.clone()), Path(cid.into())).await,
                clip_thumb(State(app.clone()), Path(cid.into())).await,
                clip_download(State(app), Path(cid.into()), Query(HashMap::from([("part".into(),"meta".into())]))).await,
            ];
            for response in responses { assert_eq!(response.status(), StatusCode::CONFLICT); }
        });
    }

    #[cfg(unix)]
    #[test]
    fn fix5_d16_http_rejects_outside_symlinks_and_imports() {
        use std::os::unix::fs::symlink;
        let dir = Scratch::new();
        let (app, _rx) = app(&dir);
        let outside = dir.0.join("outside");
        std::fs::write(&outside, b"secret").unwrap();
        let sid = "s_20261020T120000Z_0001";
        let cid = "c_20261020T120000Z_0001";
        let snaps = snap::snap_dir(&app.sh);
        std::fs::create_dir(&snaps).unwrap();
        symlink(&outside, snaps.join(format!("{sid}.png"))).unwrap();
        symlink(&outside, snaps.join(format!("{sid}.json"))).unwrap();
        symlink(&outside, app.clips.dir.join(format!("{cid}.json"))).unwrap();
        symlink(&outside, app.clips.dir.join(format!("{cid}.png"))).unwrap();
        let imports = dir.0.join("imports");
        std::fs::create_dir(&imports).unwrap();
        let raw = imports.join("escape.raw");
        symlink(&outside, &raw).unwrap();
        assert!(app.clips.open_import(&raw).is_err());
        assert!(app.clips.list().is_empty());
        assert!(app.clips.file_path(&clips::file_id(&raw)).is_none());
        assert_eq!(snap::page(&app.sh, 200, None).snapshots[0]["unreadable"], true);
        runtime().block_on(async {
            assert_eq!(snap_file(State(app.clone()), Path(format!("{sid}.png")), Query(HashMap::new())).await.status(), StatusCode::NOT_FOUND);
            assert_eq!(clip_get(State(app.clone()), Path(cid.into())).await.status(), StatusCode::NOT_FOUND);
            assert_eq!(clip_thumb(State(app.clone()), Path(cid.into())).await.status(), StatusCode::NOT_FOUND);
            assert_eq!(clip_download(State(app), Path(clips::file_id(&raw)), Query(HashMap::new())).await.status(), StatusCode::NOT_FOUND);
        });
    }

    #[test]
    fn fix5_d16_http_caps_sidecar_metadata_thumbnail_and_png() {
        let dir = Scratch::new();
        let (app, _rx) = app(&dir);
        let sid = "s_20261020T120000Z_0001";
        let cid = "c_20261020T120000Z_0001";
        let folder = snap::snap_dir(&app.sh);
        std::fs::create_dir(&folder).unwrap();
        for (p, max) in [
            (folder.join(format!("{sid}.json")), snap::SIDECAR_MAX),
            (folder.join(format!("{sid}.png")), snap::PNG_MAX),
            (app.clips.dir.join(format!("{cid}.json")), files::META_MAX),
            (app.clips.dir.join(format!("{cid}.png")), files::THUMB_MAX),
        ] { std::fs::File::create(p).unwrap().set_len(max + 1).unwrap(); }
        assert_eq!(snap::page(&app.sh, 200, None).snapshots[0]["unreadable"], true);
        assert!(app.clips.get(cid).is_none());
        runtime().block_on(async {
            assert_eq!(snap_file(State(app.clone()), Path(format!("{sid}.png")), Query(HashMap::new())).await.status(), StatusCode::NOT_FOUND);
            assert_eq!(clip_get(State(app.clone()), Path(cid.into())).await.status(), StatusCode::NOT_FOUND);
            assert_eq!(clip_thumb(State(app), Path(cid.into())).await.status(), StatusCode::NOT_FOUND);
        });
    }


    #[test]
    fn full_player_queue_is_busy_and_says_not_accepted() {
        let dir = Scratch::new();
        let (app, rx) = app(&dir);
        for _ in 0..64 { lock(&app.player).try_send(Cmd::Pause).unwrap(); }
        runtime().block_on(async {
            let response = cmd_http(State(app.clone()), Json(json!({"op":"player.pause"}))).await;
            assert_eq!(response.status(), StatusCode::CONFLICT);
            let body = axum::body::to_bytes(response.into_body(), 4096).await.unwrap();
            let value: Value = serde_json::from_slice(&body).unwrap();
            assert_eq!(value["error"]["code"], "busy");
            assert!(value["error"]["message"].as_str().unwrap().contains("not accepted"));
            let reply = websocket_reply(app.clone(), "player.pause").await;
            assert_eq!(reply["error"]["code"], "busy");
            assert!(reply["error"]["message"].as_str().unwrap().contains("not accepted"));
        });
        assert_eq!(rx.try_iter().count(), 64, "refused player work entered the queue");
    }

    #[test]
    fn sensor_answer_timeout_is_busy_and_change_continues() {
        let dir = Scratch::new();
        let (app, _rx) = app(&dir);
        app.sh.sensor_q.set_timing(sensor::Timing { answer: Duration::ZERO, ..sensor::TIMING });
        runtime().block_on(async {
            let response = cmd_http(State(app), Json(json!({"op":"sensor.refresh"}))).await;
            assert_eq!(response.status(), StatusCode::CONFLICT);
            let body = axum::body::to_bytes(response.into_body(), 4096).await.unwrap();
            let value: Value = serde_json::from_slice(&body).unwrap();
            assert_eq!(value["error"]["code"], "busy");
            assert!(value["error"]["message"].as_str().unwrap().contains("goes on applying"));
        });
    }

    #[test]
    fn clip_delete_missing_is_404_and_existing_conflicts_are_409() {
        let dir = Scratch::new();
        let (app, _rx) = app(&dir);
        runtime().block_on(async {
            for id in ["missing", "c_20261021T120000Z_0001", "f_0123456789abcdef"] {
                let response = clip_delete(State(app.clone()), Path(id.into())).await;
                assert_eq!(response.status(), StatusCode::NOT_FOUND, "{id}");
            }
            let id = "c_20261021T120000Z_0002";
            lock(&app.clips.building).push(id.into());
            assert_eq!(clip_delete(State(app.clone()), Path(id.into())).await.status(), StatusCode::CONFLICT);
            let raw = dir.0.join("existing.raw");
            std::fs::write(&raw, b"file bytes").unwrap();
            lock(&app.clips.extra_files).push(raw.clone());
            assert_eq!(clip_delete(State(app), Path(clips::file_id(&raw))).await.status(), StatusCode::CONFLICT);
        });
    }

    fn file_mask_command_is_refused(op: &str, args: Value) {
        let dir = Scratch::new();
        let sh = Shared::new(dir.0.clone(), false);
        let clips = Clips::new(sh.clone());
        let (tx, _rx) = std::sync::mpsc::sync_channel(64);
        let app = App { sh, clips, trig: Arc::new(Mutex::new(Trigger::new(TrigCfg::default()))), player: Arc::new(Mutex::new(tx)), file: Some(dir.0.join("file.raw")), web: None };
        let mask = Arc::new(noise::Mask::new(vec![(3, 4)], "test.npy".into(), json!({})));
        {
            let mut n = lock(&app.sh.noise);
            n.mask = Some(mask);
            n.undo = Some(None);
        }
        let before = lock(&app.sh.noise).persist();
        runtime().block_on(async {
            let result = run_cmd(&app, op, &args).await;
            assert!(result.is_err(), "{op} changed the saved camera mask in file mode");
            let message = result.unwrap_err();
            assert!(message.contains("file mode") && message.contains("camera"), "{message}");
        });
        assert_eq!(lock(&app.sh.noise).persist(), before, "{op} changed persisted mask settings");
    }

    #[test]
    fn noise_mute_is_refused_in_file_mode() {
        file_mask_command_is_refused("noise.mute", json!({"on":false}));
    }

    #[test]
    fn noise_undo_is_refused_in_file_mode() {
        file_mask_command_is_refused("noise.undo", json!({}));
    }

    #[test]
    fn noise_forget_is_refused_in_file_mode() {
        file_mask_command_is_refused("noise.forget", json!({}));
    }

    #[test]
    fn raw_verification_reports_unsupported_kind_for_command_and_http() {
        let dir = Scratch::new();
        let (app, _rx) = app(&dir);
        let raw = dir.0.join("file.raw");
        std::fs::copy(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../crates/unievent-backend-genx320/fixtures/hand_wave2_slice.raw"), &raw).unwrap();
        lock(&app.clips.extra_files).push(raw.clone());
        let id = clips::file_id(&raw);
        runtime().block_on(async {
            let response = cmd_http(State(app.clone()), Json(json!({"op":"clip.verify", "args":{"id":id}}))).await;
            assert_eq!(response.status(), StatusCode::UNPROCESSABLE_ENTITY);
            let body = axum::body::to_bytes(response.into_body(), 4096).await.unwrap();
            let value: Value = serde_json::from_slice(&body).unwrap();
            assert_eq!(value["error"]["code"], "unsupported_kind");
            let message = value["error"]["message"].as_str().unwrap();
            assert!(message.contains("RAW") && message.contains("cannot be verified"), "{message}");
            for query in [HashMap::new(), HashMap::from([("independent".into(), "1".into())])] {
                let response = clip_verify(State(app.clone()), Path(id.clone()), Query(query)).await;
                assert_eq!(response.status(), StatusCode::UNPROCESSABLE_ENTITY);
                let body = axum::body::to_bytes(response.into_body(), 4096).await.unwrap();
                assert_eq!(serde_json::from_slice::<Value>(&body).unwrap()["error"]["code"], "unsupported_kind");
            }
        });
    }

    fn ring_range_is_rejected(key: &str, bounds: [f64; 2], invalid: &[Value], range_text: &str) {
        let dir = Scratch::new();
        let (app, _rx) = app(&dir);
        let before = { let r = lock(&app.sh.ring); (r.max_bytes, r.max_us) };
        runtime().block_on(async {
            for value in invalid {
                let args = json!({key:value});
                let result = run_cmd(&app, "ring.set", &args).await;
                assert!(result.is_err(), "{args} was silently accepted");
                let message = result.unwrap_err();
                assert!(message.contains(key) && message.contains(range_text), "{message}");
                let after = { let r = lock(&app.sh.ring); (r.max_bytes, r.max_us) };
                assert_eq!(after, before, "rejected ring settings changed the buffer");
            }
            for boundary in bounds {
                let result = run_cmd(&app, "ring.set", &json!({key:boundary})).await.unwrap();
                assert_eq!(result[key], boundary);
            }
        });
    }

    #[test]
    fn ring_max_mb_rejects_out_of_range_without_mutation() {
        ring_range_is_rejected("max_mb", [16.0, 256.0], &[json!(15.0), json!(257.0), json!(1024.0), json!("wrong"), Value::Null], "16 and 256");
    }

    #[test]
    fn ring_seconds_rejects_out_of_range_without_mutation() {
        ring_range_is_rejected("seconds", [5.0, 60.0], &[json!(4.0), json!(61.0), json!("wrong"), Value::Null], "5 and 60");
    }

    #[test]
    fn noise_mask_state_preserves_supervisor_not_responding() {
        let dir = Scratch::new();
        let (app, _rx) = app(&dir);
        let mut n = lock(&app.sh.noise);
        n.camera(1, true);
        n.sensor = json!({"state":"not_responding", "rev":n.rev, "cam":n.cam, "message":sensor::NOT_RESPONDING});
        assert_eq!(n.json()["sensor"]["state"], "not_responding");
        assert_eq!(n.clip_meta()["mask_state"], "not_responding");
        assert_eq!(n.clip_meta()["mask_confirmed"], false);
        n.camera(1, false);
        assert_eq!(n.mask_state(), "waiting", "a camera stop resets the supervisor report");
        n.camera(2, true);
        assert_eq!(n.mask_state(), "writing", "a new camera start must not inherit the old failure");
    }

    fn lag_frame(seq: u32, tiles: bool) -> Arc<engine::Frame> {
        let plane = engine::Plane { w: 1, h: 1, data: vec![seq as u8], ..Default::default() };
        Arc::new(engine::Frame { seq, flags: 0, t_us: seq as i64, t_arr_us: 0, cfg: engine::RenderCfg::default(),
            main: plane.clone(), main_z: None, events_in_window: 1, rate: [1, 1, 0], paused: false, source: "live",
            tiles: if tiles { vec![plane] } else { Vec::new() }, tiles_z: Vec::new(), tiles_info: None, gen: 0 })
    }

    async fn lag_message(rx: &mut tokio::sync::mpsc::UnboundedReceiver<Message>) -> Message {
        tokio::time::timeout(Duration::from_secs(1), rx.recv()).await.expect("writer stopped advancing").expect("writer closed")
    }

    fn lag_binary(message: Message, kind: u8) -> u32 {
        let Message::Binary(bytes) = message else { panic!("expected binary display output") };
        assert_eq!(bytes[0], kind, "wrong display output kind");
        u32::from_le_bytes(bytes[4..8].try_into().unwrap())
    }

    async fn lag_pair(rx: &mut tokio::sync::mpsc::UnboundedReceiver<Message>, seq: u32) {
        let (mut main,mut tiles)=(false,false);
        while !main || !tiles {
            if let Message::Binary(b)=lag_message(rx).await {
                assert_eq!(u32::from_le_bytes(b[4..8].try_into().unwrap()),seq);
                match b[0] {1=>main=true,3=>tiles=true,_=>panic!("wrong binary kind")}
            }
        }
    }

    #[test]
    fn main_ack_does_not_release_an_unread_tile_bundle() {
        let dir = Scratch::new();
        let (app, _rx) = app(&dir);
        runtime().block_on(async {
            let (tx, mut messages) = tokio::sync::mpsc::unbounded_channel();
            let sink = futures_util::sink::unfold(tx, |tx, m| async move { let _=tx.send(m); Ok::<_, ()>(tx) });
            let (input, rx) = tokio::sync::mpsc::unbounded_channel::<Result<Message, ()>>();
            let stream = Box::pin(futures_util::stream::unfold(rx, |mut rx| async { rx.recv().await.map(|m| (m, rx)) }));
            let session = tokio::spawn(serve(app.clone(), Box::pin(sink), stream));
            lag_message(&mut messages).await;
            let send = |v: Value| input.send(Ok(Message::Text(v.to_string().into()))).unwrap();
            send(json!({"t":"caps","deflate":false,"tiles_ack":true}));
            send(json!({"t":"cmd","id":1,"op":"views.subscribe","args":{"on":true}}));
            lag_message(&mut messages).await;
            app.sh.publish(lag_frame(1,true),false);
            lag_pair(&mut messages,1).await;
            send(json!({"t":"ack","seq":1}));
            app.sh.publish(lag_frame(2,true),false);
            let mut extra_tile=false;
            loop {
                if let Message::Binary(b)=lag_message(&mut messages).await {
                    let seq=u32::from_le_bytes(b[4..8].try_into().unwrap());
                    if b[0]==3 {extra_tile=true;}
                    if b[0]==1 && seq==2 {break;}
                }
            }
            // An outer-loop ACK and next main frame are a barrier after the complete prior send transaction.
            // A pong is insufficient: control replies can legally be flushed before its tile decision.
            send(json!({"t":"ack","seq":2}));
            app.sh.publish(lag_frame(3,false),false);
            loop {
                if let Message::Binary(b)=lag_message(&mut messages).await {
                    let seq=u32::from_le_bytes(b[4..8].try_into().unwrap());
                    if b[0]==3 { extra_tile=true; }
                    if b[0]==1 && seq==3 { break; }
                }
            }
            assert!(!extra_tile,"a main ACK must not enqueue a second unread tile bundle");
            app.sh.publish(lag_frame(4,true),false);
            assert_eq!(lag_binary(lag_message(&mut messages).await,1),4);
            send(json!({"t":"ack","seq":4,"tiles_seq":1}));
            assert_eq!(lag_binary(lag_message(&mut messages).await,3),4);
            app.sh.meters.send_replace(Arc::new(json!({"t":"meters"}).to_string()));
            let Message::Text(text)=lag_message(&mut messages).await else {panic!("meters required")};
            let m:Value=serde_json::from_str(&text).unwrap();
            assert_eq!(m["display_tiles_omitted"],1);
            session.abort();
        });
    }

    #[test]
    fn compact_tiles_pipeline_without_growing_unread_work() {
        let dir=Scratch::new();
        let (app,_rx)=app(&dir);
        runtime().block_on(async {
            let (tx,mut messages)=tokio::sync::mpsc::unbounded_channel();
            let (observed,mut observations)=tokio::sync::mpsc::unbounded_channel();
            let sink=lag_observed_sink(tx,observed);
            let (input,rx)=tokio::sync::mpsc::unbounded_channel::<Result<Message,()>>();
            let stream=Box::pin(futures_util::stream::unfold(rx,|mut rx|async {rx.recv().await.map(|m|(m,rx))}));
            let session=tokio::spawn(serve(app.clone(),Box::pin(sink),stream));
            lag_message(&mut messages).await;
            let send=|v:Value|input.send(Ok(Message::Text(v.to_string().into()))).unwrap();
            send(json!({"t":"caps","deflate":true,"tiles_ack":true}));
            send(json!({"t":"cmd","id":1,"op":"views.subscribe","args":{"on":true}}));
            lag_message(&mut messages).await;
            for seq in 1..=2 {
                app.sh.publish(lag_frame(seq,true),false);
                lag_pair(&mut messages,seq).await;
                send(json!({"t":"ack","seq":seq}));
            }
            app.sh.publish(lag_frame(3,true),false);
            let mut extra_tile=false;
            loop {
                if let Message::Binary(b)=lag_message(&mut messages).await {
                    let seq=u32::from_le_bytes(b[4..8].try_into().unwrap());
                    if b[0]==3 {extra_tile=true;}
                    if b[0]==1 && seq==3 {break;}
                }
            }
            send(json!({"t":"ack","seq":3}));
            app.sh.publish(lag_frame(4,false),false);
            loop {
                if let Message::Binary(b)=lag_message(&mut messages).await {
                    let seq=u32::from_le_bytes(b[4..8].try_into().unwrap());
                    if b[0]==3 {extra_tile=true;}
                    if b[0]==1 && seq==4 {break;}
                }
            }
            assert!(!extra_tile,"compact tile acknowledgements must bound unread bundles at two");
            app.sh.publish(lag_frame(5,true),false);
            assert_eq!(lag_binary(lag_message(&mut messages).await,1),5);
            send(json!({"t":"ack","seq":5,"tiles_seq":2}));
            // A reduced writer-local credit count follows the completed ACK iteration,
            // including its tile decision; the marker does not wait for an expected tile.
            let observed_count=loop {
                let marker=lag_writer_observed(&app.sh,&mut observations).await;
                let count=marker["display_transport"]["tile_unacknowledged_count"].as_u64().unwrap();
                if count<2 {break count;}
            };
            let next={
                let next=tokio::time::timeout(Duration::from_secs(1),messages.recv());
                tokio::pin!(next);
                let ready=next.as_mut().now_or_never();
                eprintln!("compact_tiles_clock observed_unread={observed_count} initial_ready={}",ready.is_some());
                if let Some(ready)=ready {ready} else {
                    tokio::time::advance(Duration::from_secs(1)).await;
                    next.await
                }
            };
            eprintln!("compact_tiles_clock completed_ok={}",next.is_ok());
            assert!(next.is_ok(),"tile ACK must release the newest paused view without another main picture");
            assert_eq!(lag_binary(next.unwrap().unwrap(),3),5);
            app.sh.meters.send_replace(Arc::new(json!({"t":"meters"}).to_string()));
            let Message::Text(text)=lag_message(&mut messages).await else {panic!("meters required")};
            let m:Value=serde_json::from_str(&text).unwrap();
            assert_eq!(m["display_tiles_omitted"],1);
            session.abort();
        });
    }

    // Observe the real writer without adding meter replies to its display-message queue.
    fn lag_observed_sink(messages: tokio::sync::mpsc::UnboundedSender<Message>, observations: tokio::sync::mpsc::UnboundedSender<Value>) -> impl futures_util::Sink<Message, Error = ()> {
        futures_util::sink::unfold((messages, observations), |(messages, observations), message: Message| async move {
            if let Message::Text(text) = &message {
                if text.contains("\"writer_barrier\":true") {
                    observations.send(serde_json::from_str(text.as_str()).unwrap()).unwrap();
                    return Ok::<_, ()>((messages, observations));
                }
            }
            messages.send(message).unwrap();
            Ok::<_, ()>((messages, observations))
        })
    }

    async fn lag_writer_observed(sh: &Shared, observations: &mut tokio::sync::mpsc::UnboundedReceiver<Value>) -> Value {
        sh.meters.send_replace(Arc::new(json!({"t":"meters", "writer_barrier":true}).to_string()));
        observations.recv().await.unwrap()
    }

    #[test]
    fn a_healthy_tunnel_keeps_its_picture_pipeline() {
        let dir = Scratch::new();
        let (app, _rx) = app(&dir);
        runtime().block_on(async {
            let (tx, mut messages) = tokio::sync::mpsc::unbounded_channel();
            let (observed, mut observations) = tokio::sync::mpsc::unbounded_channel();
            let sink = lag_observed_sink(tx, observed);
            let (_ctl, ctl_rx) = tokio::sync::mpsc::channel(8);
            let (acks, ack_rx) = tokio::sync::watch::channel(None);
            let writer = tokio::spawn(write_out(app.sh.clone(), Box::pin(sink), Message::Text("hello".into()), ctl_rx, ack_rx, Arc::new(Wants::default())));
            lag_message(&mut messages).await;
            while app.sh.frames.receiver_count() == 0 { tokio::task::yield_now().await; }
            for seq in 1..=3 {
                app.sh.publish(lag_frame(seq, false), false);
                assert_eq!(lag_binary(lag_message(&mut messages).await, 1), seq);
            }
            let fourth = lag_frame(4, false);
            app.sh.publish(fourth.clone(), false);
            // local + recent + frame watch + the writer's retained, credit-blocked frame.
            while Arc::strong_count(&fourth) < 4 { tokio::task::yield_now().await; }
            tokio::time::advance(Duration::from_millis(200)).await;
            acks.send_replace(Some(1));
            // ACKs precede meters in write_out's biased select, so its age was already observed.
            lag_writer_observed(&app.sh, &mut observations).await;
            let next = tokio::time::timeout(Duration::from_secs(1), messages.recv());
            tokio::pin!(next);
            let ready = next.as_mut().now_or_never();
            let next = if let Some(ready) = ready { ready } else {
                tokio::time::advance(Duration::from_secs(1)).await;
                next.await
            };
            assert!(next.is_ok(), "a healthy tunnel must retain its three-picture pipeline");
            assert_eq!(lag_binary(next.unwrap().unwrap(), 1), 4);
            writer.abort();
        });
    }

    #[test]
    fn the_imx636_sensor_answer_is_stable_and_never_probes_the_genx320_driver() {
        let dir = Scratch::new();
        let (app, _rx) = app(&dir);
        app.sh.set_source(|s| *s = state::SourceInfo { kind: "live".into(), name: "IMX636".into(), state: "streaming".into(), path: Some("imx636".into()), ..Default::default() });
        live::imx636_sensor(&app.sh);
        let rev = sensor_rev(&app.sh);
        let asked = std::time::Instant::now();
        let answers: Vec<Value> = runtime().block_on(async { vec![sensor_get(State(app.clone())).await.0, sensor_get(State(app.clone())).await.0] });
        assert!(asked.elapsed() < Duration::from_secs(2), "IMX636_SENSOR_ANSWER_MUST_NOT_WAIT_FOR_A_GENX320_REFRESH: {:?}", asked.elapsed());
        assert_eq!(sensor_rev(&app.sh), rev, "IMX636_SENSOR_ANSWER_MUST_NOT_CHANGE_WHEN_ASKED: {answers:?}");
        assert!(answers.iter().all(|a| a["status"] == "supported" && a["controls"] == json!([]) && a["message"] == imx636::HOW && a["imx636"]["table"]["settings"].as_array().is_some_and(|t| t.len() == 24)), "{answers:?}");
        assert!(v4l2_sensor(&state::SourceInfo { kind: "live".into(), path: Some("/dev/video0".into()), ..Default::default() }));
    }

    #[test]
    fn imx636_settings_are_written_read_back_and_declared_in_the_ledger() {
        use unievent_backend_imx636::fake::FakeLink;
        let dir = Scratch::new();
        let (app, _rx) = app(&dir);
        app.sh.set_source(|s| *s = state::SourceInfo { kind: "live".into(), name: "IMX636".into(), state: "streaming".into(), path: Some("imx636".into()), ..Default::default() });
        let link = FakeLink::new(vec![0; 512], 256).hold(0);
        let watch = link.clone();
        let b = live::imx636_open(&app.sh, link).expect("open");
        imx636::started(&app.sh, b.controls());
        let r = imx636::set(&app.sh, &json!({ "bias": { "diff_off": 20 }, "stc": "stc_keep_trail", "stc_ms": 20 })).expect("set");
        assert_eq!(r["applied"].as_array().map(Vec::len), Some(2));
        let l: Vec<Value> = lock(&app.sh.ledger).sensor_settings.iter().filter(|e| e["ok"].is_boolean()).cloned().collect();
        assert_eq!(l.iter().map(|e| e["event"].as_str().unwrap()).collect::<Vec<_>>(), ["camera_start", "set", "set"]);
        assert_eq!((l[1]["setting"].clone(), l[1]["drops_events"].clone(), l[2]["setting"].clone(), l[2]["drops_events"].clone()), (json!("bias_diff_off"), json!(false), json!("stc"), json!(true)), "IMX636_DROPPING_SETTINGS_MUST_BE_DECLARED");
        assert_eq!(lock(&app.sh.ledger).sensor_dropping, ["stc"]);
        let meta = lock(&app.sh.noise).clip_meta()["imx636"].clone();
        assert_eq!((meta["state"].clone(), meta["writing"]["value"]["mode"].clone()), (json!("pending"), json!("stc_keep_trail")), "recordings name the change pending while no packet after it was decoded: {meta}");
        let n = watch.state().writes.len();
        assert!(imx636::set(&app.sh, &json!({ "bias": { "diff_off": 400 } })).is_err());
        assert_eq!(watch.state().writes.len(), n, "a refused value writes nothing");
        watch.state().ignore_writes = Some(0x1010);
        let e = imx636::set(&app.sh, &json!({ "bias": { "diff_on": 10 } })).expect_err("mismatch");
        assert!(e.contains("reads back"), "IMX636_READBACK_FAILURE_MUST_REACH_THE_API: {e}");
        watch.state().ignore_writes = None;
        imx636::reset(&app.sh).expect("reset");
        assert_eq!(*lock(&app.sh.imx636_want), unievent_backend_imx636::control::Settings::factory());
        assert!(lock(&app.sh.ledger).sensor_dropping.is_empty());
    }

    fn imx636_app(dir: &Scratch, mask: &[(u16, u16)]) -> (App, unievent_backend_imx636::fake::FakeLink, unievent_backend_imx636::Imx636<unievent_backend_imx636::fake::FakeLink>) {
        use unievent_backend_imx636::fake::FakeLink;
        let (app, rx) = app(dir);
        std::mem::forget(rx);
        app.sh.set_source(|s| *s = state::SourceInfo { kind: "live".into(), name: "IMX636".into(), state: "streaming".into(), path: Some("imx636".into()), ..Default::default() });
        lock(&app.sh.noise).imx636_file = mask.to_vec();
        let link = FakeLink::new(vec![0; 512], 256).hold(0);
        let watch = link.clone();
        let b = live::imx636_open(&app.sh, link).expect("open");
        imx636::started(&app.sh, b.controls());
        (app, watch, b)
    }

    fn imx636_held(app: &App) -> Value {
        lock(&app.sh.sensor).imx636.clone().expect("the IMX636 block")["settings"].clone()
    }

    #[test]
    fn imx636_a_failed_write_is_unknown_and_reset_writes_every_setting_back() {
        let dir = Scratch::new();
        let (app, watch, _b) = imx636_app(&dir, &[]);
        watch.state().ignore_writes = Some(0x1010);
        imx636::set(&app.sh, &json!({ "bias": { "diff_on": 10 } })).expect_err("mismatch");
        assert_eq!(imx636_held(&app)["unknown"], json!(["bias_diff_on"]), "IMX636_FAILED_WRITE_MUST_BE_UNKNOWN: {}", imx636_held(&app));
        let last = lock(&app.sh.ledger).sensor_settings.back().cloned().unwrap();
        assert_eq!(last["read_back"][0]["register"], "0x1010", "IMX636_FAILED_WRITE_KEEPS_ITS_READ_BACKS: {last}");
        watch.state().ignore_writes = Some(0xD00C);
        imx636::set(&app.sh, &json!({ "stc": "stc_keep_trail", "stc_ms": 20 })).expect_err("STC stops part way");
        assert!(watch.state().writes.iter().any(|w| w.0 == 0xD004), "the STC sequence wrote part of itself first");
        assert!(lock(&app.sh.ledger).sensor_dropping.contains(&"stc".to_string()), "IMX636_PART_WRITTEN_DROPPING_SETTING_MAY_DROP: {:?}", lock(&app.sh.ledger).sensor_dropping);
        watch.state().ignore_writes = None;
        watch.state().writes.clear();
        imx636::reset(&app.sh).expect("reset");
        let written: std::collections::BTreeSet<u32> = watch.state().writes.iter().map(|w| w.0).collect();
        for a in [0x1004, 0x100C, 0x1010, 0x1014, 0x1018, 0x1020, 0xD000, 0xC000, 0x6050, 0x2000, 0x4000, 0xB028] {
            assert!(written.contains(&a), "IMX636_RESET_MUST_WRITE_EVERY_SETTING: register {a:#06x} not written: {written:x?}");
        }
        assert_eq!(imx636_held(&app)["unknown"], json!([]));
        assert!(lock(&app.sh.ledger).sensor_dropping.is_empty());
    }

    #[test]
    fn imx636_commands_run_one_at_a_time_in_hardware_and_ledger_order() {
        let dir = Scratch::new();
        let (app, watch, _b) = imx636_app(&dir, &[]);
        let firmware = unievent_backend_imx636::fake::FIRMWARE_BIASES[3];
        let word = |v: u8| unievent_backend_imx636::protocol::bias_word(firmware + v);
        let held = lock(&app.sh.noise);
        let first = { let sh = app.sh.clone(); std::thread::spawn(move || imx636::set(&sh, &json!({ "bias": { "diff_on": 3 } }))) };
        std::thread::sleep(Duration::from_millis(150));
        let second = { let sh = app.sh.clone(); std::thread::spawn(move || imx636::set(&sh, &json!({ "bias": { "diff_on": 5 } }))) };
        std::thread::sleep(Duration::from_millis(300));
        let early = watch.state().writes.iter().filter(|w| w.0 == 0x1010 && w.1 == word(5)).count();
        drop(held);
        first.join().unwrap().expect("first");
        second.join().unwrap().expect("second");
        assert_eq!(early, 0, "IMX636_ONE_COMMAND_AT_A_TIME: a second command wrote the camera before the first one's declaration");
        watch.state().writes.clear();
        let threads: Vec<_> = [7i64, 9].into_iter().map(|v| {
            let sh = app.sh.clone();
            std::thread::spawn(move || for _ in 0..40 { imx636::set(&sh, &json!({ "bias": { "diff_on": v } })).expect("set"); })
        }).collect();
        threads.into_iter().for_each(|t| t.join().unwrap());
        let hardware: Vec<i64> = watch.state().writes.iter().filter(|w| w.0 == 0x1010).map(|w| i64::from(w.1 & 0xFF) - i64::from(unievent_backend_imx636::protocol::bias_word(firmware) & 0xFF)).collect();
        let declared: Vec<i64> = lock(&app.sh.ledger).sensor_settings.iter().filter(|e| e["ok"] == true && e["setting"] == "bias_diff_on").map(|e| e["value"].as_i64().unwrap()).skip(2).collect();
        assert_eq!(hardware.len(), 80);
        assert_eq!(declared, hardware, "IMX636_LEDGER_MUST_FOLLOW_THE_HARDWARE_ORDER");
        assert_eq!(imx636_held(&app)["bias_offsets"]["diff_on"], json!(*hardware.last().unwrap()), "IMX636_HELD_MUST_BE_THE_LAST_WRITE");
    }

    #[test]
    fn imx636_rate_limit_writes_its_reference_period_and_refuses_rates_it_cannot_hold() {
        let dir = Scratch::new();
        let (app, watch, _b) = imx636_app(&dir, &[]);
        let n = watch.state().writes.len();
        let e = imx636::set(&app.sh, &json!({ "erc": { "on": true, "kev_s": 1 } })).expect_err("1 kev/s is 0.2 events per 200 us");
        assert!(e.contains("steps of 5"), "IMX636_ERC_RATE_MUST_BE_HELD_EXACTLY: {e}");
        assert_eq!(watch.state().writes.len(), n, "a rate the register cannot hold writes nothing");
        let r = imx636::set(&app.sh, &json!({ "erc": { "on": true, "kev_s": 20_000 } })).expect("set");
        let period = watch.state().writes.iter().rev().find(|w| w.0 == 0x6008).map(|w| w.1 & 0x3FF);
        assert_eq!(period, Some(200), "IMX636_ERC_MUST_WRITE_ITS_REFERENCE_PERIOD");
        assert_eq!(watch.state().writes.iter().rev().find(|w| w.0 == 0x600C).map(|w| w.1), Some(4000));
        assert_eq!(r["applied"][0]["effective_kev_s"], 20_000, "{r}");
    }

    #[test]
    fn imx636_factory_is_the_firmware_batching_and_low_latency_is_1_ms() {
        let dir = Scratch::new();
        let (app, watch, _b) = imx636_app(&dir, &[]);
        assert_eq!(imx636_held(&app)["batch_ms"], 4, "IMX636_CAMERA_MUST_START_AT_FACTORY");
        imx636::set(&app.sh, &json!({ "preset": "low_latency" })).expect("low latency");
        assert_eq!(imx636_held(&app)["batch_ms"], 1);
        assert_eq!(imx636_held(&app)["bias_offsets"]["diff_on"], 0, "low latency keeps the factory biases");
        imx636::reset(&app.sh).expect("reset");
        assert_eq!(imx636_held(&app)["batch_ms"], 4, "IMX636_RESET_MUST_BE_FACTORY");
        assert_eq!(watch.state().writes.iter().rev().find(|w| w.0 == 0xB028).map(|w| w.1 & 0xFFF0), Some(0xFA0));
        imx636::set(&app.sh, &json!({ "batch_ms": 2 })).expect("2 ms");
        imx636::set(&app.sh, &json!({ "preset": "factory" })).expect("factory");
        assert_eq!(imx636_held(&app)["batch_ms"], 4, "IMX636_FACTORY_PRESET_MUST_BE_FACTORY");
    }

    #[test]
    fn imx636_the_mask_is_flagged_as_dropping_events() {
        let dir = Scratch::new();
        let (app, _watch, _b) = imx636_app(&dir, &[(5, 5), (6, 7)]);
        let table = lock(&app.sh.sensor).imx636.clone().unwrap()["table"]["settings"].clone();
        let mask = table.as_array().unwrap().iter().find(|r| r["key"] == "sensor.mask").cloned().unwrap();
        assert_eq!(mask["drops_events"], true, "IMX636_MASK_MUST_BE_FLAGGED_DROPPING: {mask}");
        assert_eq!(lock(&app.sh.ledger).sensor_dropping, ["mask"], "IMX636_HELD_MASK_MUST_BE_IN_THE_DROPPING_LIST");
        assert_eq!(imx636_held(&app)["drops_events"], json!(["mask"]));
    }

    #[test]
    fn the_camera_panel_shows_what_the_imx636_holds_and_each_preset_changes_it_with_a_ledger_entry() {
        let dir = Scratch::new();
        let (app, _watch, _b) = imx636_app(&dir, &[(5, 5)]);
        let a = cameras::answer(&app.sh);
        assert_eq!(a["connected"], "imx636", "CAMERA_PANEL_MUST_NAME_THE_CONNECTED_CAMERA: {}", a["connected"]);
        assert_eq!((a["now"]["values"]["sensor.bias_diff_off"].clone(), a["now"]["values"]["transport.batch_ms"].clone(), a["now"]["values"]["sensor.mask"].clone()), (json!(0), json!("4"), json!("1 pixels")));
        let presets = a["cameras"]["imx636"]["presets"].as_array().unwrap().clone();
        for p in presets.iter().filter(|p| p["key"] != "factory").chain(presets.iter().filter(|p| p["key"] == "factory")) {
            let before = lock(&app.sh.ledger).sensor_settings.len();
            imx636::set(&app.sh, &json!({ "preset": p["key"] })).unwrap_or_else(|e| panic!("{}: {e}", p["key"]));
            assert!(lock(&app.sh.ledger).sensor_settings.len() > before, "CAMERA_PRESET_MUST_ADD_A_LEDGER_ENTRY: {}", p["key"]);
            let now = cameras::answer(&app.sh)["now"]["values"].clone();
            for (k, v) in p["values"].as_object().unwrap() {
                assert_eq!(&now[k], v, "CAMERA_PRESET_MUST_CHANGE_THE_SENSOR: {} {k}", p["key"]);
            }
        }
        let now = cameras::answer(&app.sh)["now"].clone();
        assert!(now["values"].as_object().unwrap().iter().filter(|(k, _)| k.starts_with("sensor.bias_")).all(|(_, v)| *v == 0), "{now}");
        assert_eq!((now["values"]["transport.batch_ms"].clone(), now["values"]["sensor.stc"].clone(), now["drops_events"].clone()), (json!("4"), json!("off"), json!(["mask"])));
    }

    #[test]
    fn the_camera_panel_shows_the_genx320_driver_values_and_what_it_can_set() {
        let dir = Scratch::new();
        let (app, _rx) = app(&dir);
        app.sh.set_source(|s| *s = state::SourceInfo { kind: "live".into(), name: "GenX320".into(), state: "streaming".into(), path: Some("/dev/video0".into()), ..Default::default() });
        lock(&app.sh.sensor).controls = vec![sensor::Ctrl { name: "bias_diff_on".into(), id: 1, kind: "int", min: 24, max: 78, step: 1, default: 25, value: Some(30) }];
        let a = cameras::answer(&app.sh);
        assert_eq!(a["connected"], "genx320", "CAMERA_PANEL_MUST_NAME_THE_CONNECTED_CAMERA");
        assert_eq!(a["now"]["values"]["sensor.bias_diff_on"], 30);
        let settable: Vec<&str> = a["now"]["settable"].as_array().unwrap().iter().map(|v| v.as_str().unwrap()).collect();
        assert!(settable.contains(&"sensor.bias_diff_on") && settable.contains(&"sensor.stc") && settable.contains(&"sensor.afk_low_hz"), "{settable:?}");
        assert!(!settable.contains(&"sensor.bias_fo") && !settable.contains(&"sensor.erc"), "a setting the driver does not list is not offered: {settable:?}");
        assert_eq!(a["cameras"]["genx320"]["settings"].as_array().unwrap().len(), unievent_profile::genx320().settings.len());
        app.sh.set_source(|s| *s = state::SourceInfo { kind: "replay".into(), name: "clip".into(), path: Some("/tmp/x.raw".into()), ..Default::default() });
        assert!(cameras::answer(&app.sh)["connected"].is_null());
    }

    fn genx320_app(dir: &Scratch, controls: Vec<sensor::Ctrl>) -> App {
        let (app, rx) = app(dir);
        std::mem::forget(rx);
        app.sh.set_source(|s| *s = state::SourceInfo { kind: "live".into(), name: "GenX320".into(), state: "streaming".into(), path: Some("/dev/video0".into()), ..Default::default() });
        lock(&app.sh.sensor).controls = controls;
        app
    }

    fn ctrl(name: &str, kind: &'static str, max: i64, value: i64) -> sensor::Ctrl {
        sensor::Ctrl { name: name.into(), id: 1, kind, min: 0, max, step: 1, default: value, value: Some(value) }
    }

    #[test]
    fn the_genx320_rate_cap_is_shown_in_kev_s_from_the_drivers_events_per_second() {
        let dir = Scratch::new();
        let app = genx320_app(&dir, vec![ctrl("erc_rate", "int", 200_000_000, 10_000_000)]);
        let now = cameras::answer(&app.sh)["now"].clone();
        assert_eq!(now["values"]["sensor.erc_kev_s"].as_f64(), Some(10_000.0), "GENX320_ERC_MUST_SHOW_KEV_S: {now}");
        assert_eq!(now["scale"]["sensor.erc_kev_s"], 1000, "GENX320_ERC_WRITE_MUST_CONVERT_BACK: {now}");
        assert_eq!(now["driver"]["sensor.erc_kev_s"], "erc_rate");
    }

    #[test]
    fn the_genx320_now_shows_only_confirmed_state_and_otherwise_pending_or_unknown_with_the_reason() {
        let dir = Scratch::new();
        let app = genx320_app(&dir, vec![ctrl("bias_diff_on", "int", 78, 30)]);
        {
            let mut s = lock(&app.sh.sensor);
            s.wanted.insert("bias_diff_on".into(), 40);
            s.stc = "stc_keep_trail".into();
            s.status = "pending".into();
        }
        lock(&app.sh.noise).afk.on = true;
        let now = cameras::answer(&app.sh)["now"].clone();
        for k in ["sensor.bias_diff_on", "sensor.stc", "sensor.afk", "sensor.mask"] {
            assert!(now["values"].get(k).is_none(), "GENX320_NOW_MUST_NOT_SHOW_AN_UNCONFIRMED_VALUE: {k} {now}");
            assert_eq!(now["states"][k]["state"], "pending", "GENX320_UNCONFIRMED_MUST_BE_PENDING: {k} {now}");
        }
        assert!(now["states"]["sensor.bias_diff_on"]["reason"].as_str().unwrap().contains("40 asked, the driver holds 30"), "{now}");
        {
            let mut s = lock(&app.sh.sensor);
            s.status = "failed".into();
            s.message = Some("STC: the sensor did not confirm the change within 3 s".into());
        }
        lock(&app.sh.noise).afk_state = json!({ "state": "failed", "message": "I2C: no device" });
        let now = cameras::answer(&app.sh)["now"].clone();
        assert_eq!(now["states"]["sensor.stc"], json!({ "state": "unknown", "reason": "STC: the sensor did not confirm the change within 3 s" }), "GENX320_FAILED_WRITE_MUST_BE_UNKNOWN_WITH_ITS_REASON: {now}");
        assert_eq!(now["states"]["sensor.afk"], json!({ "state": "unknown", "reason": "I2C: no device" }), "{now}");
        assert!(now["values"].get("sensor.stc").is_none() && now["values"].get("sensor.afk").is_none(), "{now}");
        {
            let mut n = lock(&app.sh.noise);
            let a = n.afk;
            n.afk_state = json!({ "state": "on", "params": a });
        }
        let now = cameras::answer(&app.sh)["now"].clone();
        assert_eq!(now["values"]["sensor.afk"], true, "GENX320_CONFIRMED_ANTI_FLICKER_IS_SHOWN: {now}");
        assert!(now["states"].get("sensor.afk").is_none(), "{now}");
    }

    #[test]
    fn the_genx320_now_forgets_what_the_sensor_confirmed_once_it_stops_responding_or_the_camera_starts_again() {
        let dir = Scratch::new();
        let app = genx320_app(&dir, vec![]);
        let keys = ["sensor.bias_diff_on", "sensor.erc_kev_s", "sensor.stc", "sensor.stc_ms", "sensor.afk"];
        let confirm = |sh: &Shared| {
            {
                let mut s = lock(&sh.sensor);
                s.controls = vec![ctrl("bias_diff_on", "int", 78, 30), ctrl("erc_rate", "int", 200_000_000, 10_000_000)];
                s.wanted.insert("bias_diff_on".into(), 30);
                s.stc = "stc_keep_trail".into();
                s.stc_held = Some(("stc_keep_trail".into(), s.stc_ms));
                s.status = "applied".into();
                s.message = None;
            }
            let mut n = lock(&sh.noise);
            n.afk.on = true;
            let a = n.afk;
            n.afk_state = json!({ "state": "on", "params": a });
            drop(n);
            let now = cameras::answer(sh)["now"].clone();
            for k in keys {
                assert!(now["values"].get(k).is_some(), "the confirmed state is shown first: {k} {now}");
            }
        };
        sensor::camera_changed(&app.sh, 1, true);
        confirm(&app.sh);
        sensor::not_responding(&app.sh, sensor::Job::Afk);
        let now = cameras::answer(&app.sh)["now"].clone();
        for k in keys {
            assert!(now["values"].get(k).is_none(), "GENX320_NOW_MUST_FORGET_CONFIRMATIONS_WHEN_THE_SENSOR_STOPS_RESPONDING: {k} {now}");
            assert_eq!(now["states"][k], json!({ "state": "unknown", "reason": sensor::NOT_RESPONDING }), "GENX320_NOW_MUST_BE_UNKNOWN_WITH_THE_FAILURE: {k} {now}");
        }
        sensor::camera_changed(&app.sh, 2, true);
        confirm(&app.sh);
        sensor::camera_changed(&app.sh, 3, true);
        let now = cameras::answer(&app.sh)["now"].clone();
        for k in keys {
            assert!(now["values"].get(k).is_none(), "GENX320_NOW_MUST_FORGET_CONFIRMATIONS_OF_AN_EARLIER_CAMERA_START: {k} {now}");
            assert!(now["states"][k]["reason"].as_str().is_some_and(|r| !r.is_empty()), "{k} {now}");
        }
        for k in ["sensor.bias_diff_on", "sensor.erc_kev_s"] {
            assert_eq!(now["states"][k]["state"], "unknown", "GENX320_UNREAD_CONTROL_MUST_BE_UNKNOWN: {k} {now}");
        }
    }

    #[test]
    fn the_genx320_panel_shows_its_sensor_change_history() {
        let dir = Scratch::new();
        let app = genx320_app(&dir, vec![]);
        app.sh.sensor_note();
        let now = cameras::answer(&app.sh)["now"].clone();
        let h = now["history"].as_array().unwrap_or_else(|| panic!("GENX320_PANEL_MUST_SHOW_THE_SENSOR_HISTORY: {now}"));
        assert_eq!(h.len(), lock(&app.sh.sensor_log).len(), "{now}");
        assert!(!h.is_empty() && h[0]["mask_state"].is_string() && h[0]["from_packet_seq"].is_u64(), "{now}");
    }

    #[test]
    fn a_genx320_preset_that_needs_a_control_the_driver_does_not_list_is_blocked_by_name() {
        let dir = Scratch::new();
        let biases = ["bias_diff", "bias_diff_on", "bias_diff_off", "bias_hpf", "bias_refr"];
        let app = genx320_app(&dir, biases.iter().map(|b| ctrl(b, "int", 127, 30)).collect());
        let now = cameras::answer(&app.sh)["now"].clone();
        assert_eq!(now["blocked"], json!({ "standard": ["bias_fo"], "far": ["bias_fo"] }), "GENX320_PRESET_MUST_NAME_THE_MISSING_CONTROL: {now}");
        lock(&app.sh.sensor).controls.push(ctrl("bias_fo", "int", 50, 34));
        assert_eq!(cameras::answer(&app.sh)["now"]["blocked"], json!({}));
    }

    #[test]
    fn a_slow_link_still_gets_a_picture_every_second() {
        let dir = Scratch::new();
        let (app, _rx) = app(&dir);
        runtime().block_on(async {
            let (tx, mut messages) = tokio::sync::mpsc::unbounded_channel();
            let (observed, mut observations) = tokio::sync::mpsc::unbounded_channel();
            let sink = lag_observed_sink(tx, observed);
            let (_ctl, ctl_rx) = tokio::sync::mpsc::channel(8);
            let (acks, ack_rx) = tokio::sync::watch::channel(None);
            let writer = tokio::spawn(write_out(app.sh.clone(), Box::pin(sink), Message::Text("hello".into()), ctl_rx, ack_rx, Arc::new(Wants::default())));
            lag_message(&mut messages).await;
            while app.sh.frames.receiver_count() == 0 { tokio::task::yield_now().await; }
            let (mut sent_at, mut owed) = (Vec::new(), std::collections::VecDeque::new());
            for step in 1..=180u32 {
                app.sh.publish(lag_frame(step, false), false);
                for _ in 0..8 { tokio::task::yield_now().await; }
                while let Ok(m) = messages.try_recv() {
                    if matches!(m, Message::Binary(_)) {
                        let seq = lag_binary(m, 1);
                        sent_at.push(step);
                        owed.push_back((step + 21, seq));
                    }
                }
                while let Some((_, seq)) = owed.front().copied().filter(|o| step >= o.0) {
                    acks.send_replace(Some(seq));
                    owed.pop_front();
                }
                tokio::time::advance(Duration::from_millis(33)).await;
            }
            let meter = lag_writer_observed(&app.sh, &mut observations).await;
            assert_eq!(meter["display_transport"]["paced"], true, "acknowledgements 700 ms late pace the display: {meter}");
            for second in 1..6u32 {
                let n = sent_at.iter().filter(|&&s| s > second * 30 && s <= (second + 1) * 30).count();
                assert!(n >= 1, "DISPLAY_MUST_KEEP_ONE_PICTURE_A_SECOND_ON_A_SLOW_LINK: second {second} sent {n} pictures: {sent_at:?}");
            }
            writer.abort();
        });
    }

    #[test]
    fn slow_link_never_recycles_unacknowledged_frames() {
        let dir = Scratch::new();
        let (app, _rx) = app(&dir);
        runtime().block_on(async {
            let (tx, mut messages) = tokio::sync::mpsc::unbounded_channel();
            let (observed, mut observations) = tokio::sync::mpsc::unbounded_channel();
            let sink = lag_observed_sink(tx, observed);
            let (_ctl, ctl_rx) = tokio::sync::mpsc::channel(8);
            let (acks, ack_rx) = tokio::sync::watch::channel(None);
            let writer = tokio::spawn(write_out(app.sh.clone(), Box::pin(sink), Message::Text("hello".into()), ctl_rx, ack_rx, Arc::new(Wants::default())));
            lag_message(&mut messages).await;
            while app.sh.frames.receiver_count() == 0 { tokio::task::yield_now().await; }
            for seq in 1..=3 {
                app.sh.publish(lag_frame(seq, false), false);
                assert_eq!(lag_binary(lag_message(&mut messages).await, 1), seq);
            }
            let fourth = lag_frame(4, false);
            app.sh.publish(fourth.clone(), false);
            // local + recent + frame watch + the writer's retained, credit-blocked frame.
            while Arc::strong_count(&fourth) < 4 { tokio::task::yield_now().await; }
            tokio::time::advance(Duration::from_millis(2700)).await;
            loop {
                let meter = lag_writer_observed(&app.sh, &mut observations).await;
                if meter["display_transport"]["credit_limit"] == 1 || !messages.is_empty() { break; }
            }
            assert!(messages.try_recv().is_err(), "a slow link must never recycle credits and enqueue more unread pictures");
            app.sh.publish(lag_frame(5, false), false);
            acks.send_replace(Some(3));
            assert_eq!(lag_binary(lag_message(&mut messages).await, 1), 5, "the real ACK must send the newest window");
            app.sh.meters.send_replace(Arc::new(json!({"t":"meters"}).to_string()));
            let Message::Text(text) = lag_message(&mut messages).await else { panic!("meters required") };
            let m: Value = serde_json::from_str(&text).unwrap();
            assert_eq!(m["display_transport"]["credit_limit"], 1, "slow ACK pacing must limit the display to one outstanding picture");
            assert_eq!(m["display_frames_omitted"], 1);
            writer.abort();
        });
    }

    #[test]
    fn today_ws_credit_return_sends_newest_and_counts_display_omissions() {
        let dir = Scratch::new();
        let (app, _rx) = app(&dir);
        lock(&app.sh.ledger).rec_written = 17;
        let ledger_before = lock(&app.sh.ledger).json(true);
        runtime().block_on(async {
            let (sent_tx, mut sent_rx) = tokio::sync::mpsc::unbounded_channel();
            let gate = Arc::new(tokio::sync::Semaphore::new(0));
            let sink_gate = gate.clone();
            let sink = futures_util::sink::unfold((sent_tx, sink_gate), |(tx, gate), message: Message| async move {
                tx.send(message).unwrap();
                gate.acquire().await.unwrap().forget();
                Ok::<_, ()>((tx, gate))
            });
            let (ctl, ctl_rx) = tokio::sync::mpsc::channel(8);
            let (acks, acks_rx) = tokio::sync::watch::channel(None);
            let wants = Arc::new(Wants::default());
            wants.show_tiles(true);
            let writer = tokio::spawn(write_out(app.sh.clone(), Box::pin(sink), Message::Text(state_json(&app).to_string().into()), ctl_rx, acks_rx, wants.clone()));
            let hello = lag_message(&mut sent_rx).await;
            gate.add_permits(1);
            tokio::time::timeout(Duration::from_secs(1), async {
                while app.sh.frames.receiver_count() == 0 { tokio::task::yield_now().await; }
            }).await.unwrap();
            for seq in 1..=3 {
                assert!(app.sh.publish(lag_frame(seq, seq == 1), false));
                assert_eq!(lag_binary(lag_message(&mut sent_rx).await, 1), seq);
                gate.add_permits(1);
                if seq == 1 {
                    assert_eq!(lag_binary(lag_message(&mut sent_rx).await, 3), 1);
                    gate.add_permits(1);
                }
            }
            ctl.send(Message::Text("three credits".into())).await.unwrap();
            assert_eq!(lag_message(&mut sent_rx).await, Message::Text("three credits".into()));
            gate.add_permits(1);
            let fourth = lag_frame(4, true);
            assert!(app.sh.publish(fourth.clone(), false));
            // local + recent + latest_tiles + frame watch + writer's pending frame. This barrier proves
            // write_out consumed frame 4 while all three credits were occupied, without relying on sleeps.
            tokio::time::timeout(Duration::from_secs(1), async {
                while Arc::strong_count(&fourth) < 5 { tokio::task::yield_now().await; }
            }).await.expect("writer did not retain the credit-blocked frame");
            assert!(sent_rx.try_recv().is_err(), "a fourth display frame exceeded the three-credit bound");
            ctl.send(Message::Text("barrier".into())).await.unwrap();
            assert_eq!(lag_message(&mut sent_rx).await, Message::Text("barrier".into()));
            // Both inputs become ready while the socket is blocked. The biased ACK branch wins first;
            // its next binary send must refresh the watch, rather than sending the retained frame 4.
            assert!(app.sh.publish(lag_frame(5, true), false));
            acks.send_replace(Some(3));
            gate.add_permits(1);
            assert_eq!(lag_binary(lag_message(&mut sent_rx).await, 1), 5, "returned credits must send the newest published frame");
            gate.add_permits(1);
            assert_eq!(lag_binary(lag_message(&mut sent_rx).await, 3), 5);
            gate.add_permits(1);
            for sample in 1..=2 {
                app.sh.meters.send_replace(Arc::new(json!({"t":"meters", "sample":sample}).to_string()));
                let Message::Text(text) = lag_message(&mut sent_rx).await else { panic!("expected meters") };
                let meter: Value = serde_json::from_str(text.as_str()).unwrap();
                assert_eq!(meter["sample"], sample);
                assert_eq!(meter["display_frames_omitted"], 1, "main omissions must persist on every meter");
                assert_eq!(meter["display_tiles_omitted"], 1, "tile omissions count actual generated bundles, not main sequence gaps");
                gate.add_permits(1);
            }
            ctl.send(Message::Text("subscription barrier".into())).await.unwrap();
            assert_eq!(lag_message(&mut sent_rx).await, Message::Text("subscription barrier".into()));
            wants.show_tiles(false);
            assert!(app.sh.publish(lag_frame(6, true), false));
            assert!(app.sh.publish(lag_frame(7, true), false));
            wants.show_tiles(true);
            assert!(app.sh.publish(lag_frame(8, true), false));
            acks.send_replace(Some(5));
            gate.add_permits(1);
            assert_eq!(lag_binary(lag_message(&mut sent_rx).await, 1), 8);
            gate.add_permits(1);
            assert_eq!(lag_binary(lag_message(&mut sent_rx).await, 3), 8);
            gate.add_permits(1);
            app.sh.meters.send_replace(Arc::new(json!({"t":"meters"}).to_string()));
            let Message::Text(text) = lag_message(&mut sent_rx).await else { panic!("expected resubscribe meters") };
            let meter: Value = serde_json::from_str(text.as_str()).unwrap();
            assert_eq!(meter["display_frames_omitted"], 3, "main watch replacements must count even while tile subscription changes");
            assert_eq!(meter["display_tiles_omitted"], 1, "resubscribe must preserve totals without charging hidden-time bundles");
            gate.add_permits(1);
            let mut previous = 8;
            for (seq, omitted) in [(u32::MAX, 3), (0, 3), (2, 4), (2, 4), (1, 4)] {
                acks.send_replace(Some(previous));
                assert!(app.sh.publish(lag_frame(seq, false), false));
                assert_eq!(lag_binary(lag_message(&mut sent_rx).await, 1), seq);
                gate.add_permits(1);
                app.sh.meters.send_replace(Arc::new(json!({"t":"meters"}).to_string()));
                let Message::Text(text) = lag_message(&mut sent_rx).await else { panic!("expected wrap meters") };
                let meter: Value = serde_json::from_str(text.as_str()).unwrap();
                assert_eq!(meter["display_frames_omitted"], omitted, "wrap, duplicate, or reset sequences must not inflate omissions");
                assert_eq!(meter["display_tiles_omitted"], 1);
                gate.add_permits(1);
                previous = seq;
            }
            let Message::Text(text) = hello else { panic!("missing hello") };
            let hello: Value = serde_json::from_str(text.as_str()).unwrap();
            assert_eq!(hello["display_frames_omitted"], 0);
            assert_eq!(hello["display_tiles_omitted"], 0);
            assert_eq!(lock(&app.sh.ledger).json(true), ledger_before, "display coalescing must never change the recording or sensor loss ledger");
            writer.abort();
            let _ = writer.await;
        });
    }

    #[test]
    fn slow_connection_counts_exact_missed_notifications_in_later_meters() {
        let dir = Scratch::new();
        let (app, _rx) = app(&dir);
        frozen_runtime().block_on(async {
            let (sent_tx, mut sent_rx) = tokio::sync::mpsc::unbounded_channel();
            let gate = Arc::new(tokio::sync::Semaphore::new(1));
            let sink_gate = gate.clone();
            let sink = futures_util::sink::unfold((sent_tx, sink_gate), |(tx, gate), message: Message| async move {
                tx.send(message).unwrap();
                gate.acquire().await.unwrap().forget();
                Ok::<_, ()>((tx, gate))
            });
            let (_ctl, ctl_rx) = tokio::sync::mpsc::channel(8);
            let (_acks, acks_rx) = tokio::sync::watch::channel(None);
            let writer = tokio::spawn(write_out(app.sh.clone(), Box::pin(sink), Message::Text(state_json(&app).to_string().into()), ctl_rx, acks_rx, Arc::new(Wants::default())));
            let hello = sent_rx.recv().await.unwrap();
            while app.sh.events.receiver_count() == 0 { tokio::task::yield_now().await; }
            app.sh.events.send(Arc::new(json!({"t":"event", "n":"blocking"}).to_string())).unwrap();
            sent_rx.recv().await.unwrap();
            // One notification is held at the socket; the queue holds only the last 64 of these 128.
            for n in 0..128 { app.sh.events.send(Arc::new(json!({"t":"event", "n":n}).to_string())).unwrap(); }
            gate.add_permits(256);
            loop {
                let message = sent_rx.recv().await.unwrap();
                if let Message::Text(text) = message {
                    let v: Value = serde_json::from_str(text.as_str()).unwrap();
                    if v["n"] == 127 { break; }
                }
            }
            for n in 1..=2 {
                app.sh.meters.send_replace(Arc::new(json!({"t":"meters", "sample":n}).to_string()));
                loop {
                    let message = sent_rx.recv().await.unwrap();
                    if let Message::Text(text) = message {
                        let v: Value = serde_json::from_str(text.as_str()).unwrap();
                        if v["sample"] == n {
                            assert_eq!(v["event_notifications_dropped"], 64, "lag count must persist on every later meter");
                            break;
                        }
                    }
                }
            }
            if let Message::Text(text) = hello {
                assert_eq!(serde_json::from_str::<Value>(text.as_str()).unwrap()["event_notifications_dropped"], 0);
            } else { panic!("missing hello"); }
            writer.abort();
            let _ = writer.await;
        });
    }

}

#[cfg(test)]
mod sources_tests {
    #[test]
    fn front_door_show_painter_equals_the_studio_renderer() {
        use crate::player::Cursor;
        let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/hand_wave2_6chunks.raw");
        let out = std::env::temp_dir().join(format!("ue-show-eq-{}.rgb", std::process::id()));
        for (fps, window) in [(30u32, 33_000u32), (60, 5_000)] {
            std::fs::remove_file(&out).ok();
            let n = super::render_frames(&fixture, &out, fps, window, usize::MAX).unwrap();
            let studio = std::fs::read(&out).unwrap();
            let mut c = crate::filecur::FileCursor::open(&fixture).unwrap();
            let (w, h) = c.geometry();
            let (mut x, mut y, mut p, mut t) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            c.feed(i64::MAX, &mut |a, b, q, s| {
                x.push(a);
                y.push(b);
                p.push(q);
                t.push(s);
            });
            let theme = unievent_show::Theme::named("okabe").unwrap();
            let mut painter = unievent_show::Painter::new((w as u16, h as u16), &theme, unievent_show::Pol::Both, window as i64, 1_000_000 / fps as i64, true).unwrap();
            let mut frames = Vec::new();
            painter.feed(&x, &y, &p, &t, usize::MAX, &mut frames);
            frames.extend(painter.finish());
            assert_eq!(frames.len(), n);
            let ours: Vec<u8> = frames.into_iter().flat_map(|f| f.1).collect();
            assert!(ours == studio, "SHOW_FRAMES_MUST_EQUAL_STUDIO");
        }
        std::fs::remove_file(&out).ok();
    }

    #[test]
    fn render_output_never_replaces_a_file() {
        let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/hand_wave2_6chunks.raw");
        let dir = std::env::temp_dir().join(format!("ue-render-out-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let input = dir.join("in.raw");
        std::fs::copy(&fixture, &input).unwrap();
        let before = std::fs::read(&input).unwrap();
        let existing = dir.join("old.rgb");
        std::fs::write(&existing, b"keep").unwrap();
        let onto_input = super::render_frames(&input, &input, 30, 33_000, 2);
        let onto_existing = super::render_frames(&input, &existing, 30, 33_000, 2);
        let fresh = super::render_frames(&input, &dir.join("new.rgb"), 30, 33_000, 2);
        let kept = (std::fs::read(&input).unwrap() == before, std::fs::read(&existing).unwrap() == b"keep");
        std::fs::remove_dir_all(&dir).ok();
        assert!(onto_input.is_err() && onto_existing.is_err() && kept == (true, true), "RENDER_OUTPUT_MUST_NOT_REPLACE_A_FILE: {onto_input:?} {onto_existing:?} {kept:?}");
        assert_eq!(fresh, Ok(2));
    }

    #[test]
    fn the_source_menu_comes_from_the_registry() {
        let rt = tokio::runtime::Builder::new_current_thread().build().unwrap();
        let v = rt.block_on(super::sources_http()).0;
        let names: Vec<String> = v["sources"].as_array().unwrap().iter().map(|s| s["scheme"].as_str().unwrap().to_string()).collect();
        let registry: Vec<String> = unievent_open::sources::sources().into_iter().map(|s| s.scheme).collect();
        assert_eq!(names, registry);
        assert!(names.iter().any(|n| n == "synthetic"));
        for page in [include_str!("../web/index.html"), include_str!("../web/classic.html"), include_str!("../web/real.js")] {
            assert!(page.contains("fetch('/api/v1/sources'"), "STUDIO_SOURCE_MENU_MUST_ASK_THE_REGISTRY");
        }
    }

    #[test]
    fn a_video_source_reaches_the_simulator_as_dev_does() {
        let dir = std::env::temp_dir().join(format!("ue-studio-video-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("f000.png"), b"x").unwrap();
        let mut got = Vec::new();
        for uri in ["video:clip.mp4".to_string(), dir.display().to_string()] {
            let mut o = super::defaults();
            let r = super::source_arg(&mut o, &uri);
            got.push((r, o.dev, o.file));
        }
        std::fs::remove_dir_all(&dir).ok();
        let want = vec![(Ok(()), "video:clip.mp4".to_string(), None), (Ok(()), format!("video:{}", dir.display()), None)];
        assert_eq!(got, want, "STUDIO_VIDEO_SOURCE_MUST_REACH_THE_SIMULATOR");
    }

    #[test]
    #[cfg_attr(not(target_os = "linux"), ignore = "network capture needs Linux; the source parser refuses it on other systems")]
    fn source_accepts_every_network_source_dev_accepts() {
        let mut got = Vec::new();
        let mut want = Vec::new();
        for (scheme, _) in crate::netsrc::KINDS {
            let uri = format!("{scheme}127.0.0.1:3333");
            let mut o = super::defaults();
            let r = super::source_arg(&mut o, &uri);
            got.push((r, o.dev, o.file));
            want.push((Ok(()), uri, None));
        }
        assert_eq!(got, want, "STUDIO_SOURCE_MUST_ACCEPT_WHAT_DEV_ACCEPTS");
    }
}
