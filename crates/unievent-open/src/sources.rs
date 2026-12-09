use crate::registry::{Format, FormatReader, ReaderEntry};
use crate::{Kind, OpenError, Opened, Request};
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock, RwLock};
use std::time::Duration;
use unievent_core::Sink;
use unievent_evt::TimeBase;

pub const PATH_VAR: &str = "EVENT_VISION_SDK_SOURCE_PATH";

#[derive(Clone)]
pub struct SourceSpec {
    pub scheme: String,
    pub aliases: Vec<String>,
    pub live: bool,
    pub description: String,
    pub example: String,
    pub reader: Option<Arc<dyn FormatReader>>,
    pub available: Arc<dyn Fn() -> Result<(), String> + Send + Sync>,
}

impl SourceSpec {
    pub fn new(scheme: &str, live: bool, description: &str, example: &str) -> Self {
        SourceSpec { scheme: scheme.to_ascii_lowercase(), aliases: Vec::new(), live, description: description.into(), example: example.into(), reader: None, available: Arc::new(|| Ok(())) }
    }
    pub fn aliases(mut self, a: &[&str]) -> Self { self.aliases = a.iter().map(|s| s.to_ascii_lowercase()).collect(); self }
    pub fn reader(mut self, r: Arc<dyn FormatReader>) -> Self { self.reader = Some(r); self }
    pub fn available(mut self, f: impl Fn() -> Result<(), String> + Send + Sync + 'static) -> Self { self.available = Arc::new(f); self }
    fn answers_to(&self, s: &str) -> bool { self.scheme == s || self.aliases.iter().any(|a| a == s) }
}

#[derive(Clone)]
struct Entry {
    spec: SourceSpec,
    origin: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceInfo {
    pub scheme: String,
    pub aliases: Vec<String>,
    pub live: bool,
    pub description: String,
    pub example: String,
    pub origin: String,
    pub available: Result<(), String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Resolved {
    pub scheme: String,
    pub target: String,
    pub live: bool,
    pub origin: String,
}

#[derive(Default)]
struct Sources {
    entries: Vec<Entry>,
    builtin: usize,
}

fn table() -> &'static RwLock<Sources> {
    static T: OnceLock<RwLock<Sources>> = OnceLock::new();
    T.get_or_init(|| {
        let mut s = Sources { entries: builtin().into_iter().map(|spec| Entry { spec, origin: "built-in".into() }).collect(), builtin: 0 };
        s.builtin = s.entries.len();
        load_manifests(&mut s);
        RwLock::new(s)
    })
}

fn device_ok(dev: &str) -> Result<(), String> {
    if !cfg!(target_os = "linux") {
        return Err(format!("the GenX320 capture path needs Linux V4L2; this is {}", std::env::consts::OS));
    }
    if Path::new(dev).exists() { Ok(()) } else { Err(format!("no capture device {dev} on this machine")) }
}

fn not_built(what: &'static str) -> impl Fn() -> Result<(), String> + Send + Sync {
    move || Err(format!("the {what} backend is not part of this build"))
}

fn builtin() -> Vec<SourceSpec> {
    vec![
        SourceSpec::new("file", false, "any recording the format registry reads (RAW, DAT, AEDAT, HDF5, MCAP, ROS, NumPy, ATIS, plug-in formats)", "recording.raw"),
        SourceSpec::new("camera", true, "the N-th GenX320 camera (V4L2 /dev/videoN)", "camera:0").available(|| device_ok("/dev/video0")),
        SourceSpec::new("genx320", true, "a GenX320 camera by its V4L2 device path", "genx320:/dev/video0").available(|| device_ok("/dev/video0")),
        SourceSpec::new("replay", true, "an EVT 2.1 RAW file served through the live camera session, paced like a camera", "replay:recording.raw"),
        SourceSpec::new("synthetic", false, "seeded generated events from the synthetic backend (windows, window, rate, seed)", "synthetic:?windows=24&rate=40").reader(Arc::new(Synthetic)),
        SourceSpec::new("video", false, "events simulated from a video file or a directory of frames", "video:clip.mp4"),
        SourceSpec::new("udp", true, "a sequenced EVT 2.1 event stream received over UDP", "udp://0.0.0.0:3333").available(network_ok),
        SourceSpec::new("tcp", true, "a sequenced EVT 2.1 event stream received over TCP", "tcp://127.0.0.1:3333").available(network_ok),
        SourceSpec::new("ros2", true, "reserved: a ROS 2 event-array topic through a ROS 2 node; ros2-dvs: receives the same messages over UDP", "ros2:///dvs/events").available(not_built("ROS 2 live")),
        SourceSpec::new("aestream", true, "AEStream's UDP event words", "aestream://0.0.0.0:3333").available(network_ok),
        SourceSpec::new("ros2-dvs", true, "ROS 2 dvs_msgs/msg/EventArray messages, one CDR message per UDP datagram", "ros2-dvs://0.0.0.0:3333").available(network_ok),
    ]
}

fn network_ok() -> Result<(), String> {
    if cfg!(target_os = "linux") { Ok(()) } else { Err(format!("network capture needs Linux; this is {}", std::env::consts::OS)) }
}

pub(crate) fn manifest(path: &Path, bytes: &[u8], dir: &Arc<crate::trust::Dir>) -> Result<SourceSpec, String> {
    let v: Value = serde_json::from_slice(bytes).map_err(|e| e.to_string())?;
    let scheme = v.get("scheme").and_then(Value::as_str).ok_or("a source manifest needs a scheme")?.to_ascii_lowercase();
    if scheme.len() < 2 || !scheme.starts_with(|c: char| c.is_ascii_lowercase()) || !scheme.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, '+' | '-' | '.')) {
        return Err(format!("scheme {scheme:?} must be two or more letters, digits, +, - or ., starting with a letter"));
    }
    let live = match v.get("live") { None => false, Some(b) => b.as_bool().ok_or("live must be true or false")? };
    let description = v.get("description").and_then(Value::as_str).unwrap_or("").to_string();
    let example = v.get("example").and_then(Value::as_str).map_or_else(|| format!("{scheme}:"), str::to_string);
    let read: Option<Vec<String>> = match v.get("read") {
        None => None,
        Some(Value::Array(a)) => Some(a.iter().map(|s| s.as_str().map(str::to_string).ok_or("read must hold strings")).collect::<Result<_, _>>()?),
        Some(_) => return Err("read must be a list of strings".into()),
    };
    if read.as_ref().is_some_and(Vec::is_empty) { return Err("the read command must not be empty".into()); }
    let timeout = match v.get("timeout_s") {
        None => crate::external::DEFAULT_TIMEOUT_S,
        Some(t) => t.as_u64().filter(|&t| t > 0).ok_or("timeout_s must be a whole number of seconds above 0")?,
    };
    let mut spec = SourceSpec::new(&scheme, live, &description, &example);
    match (read, live) {
        (Some(cmd), false) => {
            let base = path.parent().map(Path::to_path_buf).unwrap_or_default();
            spec = spec.reader(crate::external::command_reader(&scheme, cmd, base, dir.clone(), Duration::from_secs(timeout)));
        }
        (Some(_), true) => spec = spec.available(|| Err("live plug-in sources are listed but not opened in this build: a manifest command serves finite sources only".into())),
        (None, _) => return Err("a source manifest needs a read command".into()),
    }
    Ok(spec)
}

fn load_manifests(s: &mut Sources) {
    let Some(dirs) = std::env::var_os("EVENT_VISION_SDK_SOURCE_PATH") else { return };
    for (p, bytes, dir) in crate::trust::manifests(PATH_VAR, &dirs) {
        let spec = match bytes.and_then(|b| manifest(&p, &b, &dir)) {
            Ok(m) => m,
            Err(e) => { eprintln!("event-vision-sdk: source manifest {} ignored: {e}", p.display()); continue }
        };
        if let Some(e) = s.entries.iter().find(|e| std::iter::once(&spec.scheme).chain(&spec.aliases).any(|n| e.spec.answers_to(n))) {
            eprintln!("event-vision-sdk: source manifest {} ignored: scheme '{}' is taken by {} '{}'", p.display(), spec.scheme, e.origin, e.spec.scheme);
            continue;
        }
        s.entries.push(Entry { spec, origin: p.display().to_string() });
    }
}

pub fn register_source(spec: SourceSpec) -> Result<(), OpenError> {
    if spec.scheme.len() < 2 { return Err("a source scheme needs two or more characters".into()); }
    let mut t = table().write().unwrap_or_else(|e| e.into_inner());
    let builtin = t.builtin;
    if let Some(i) = t.entries.iter().position(|e| std::iter::once(&spec.scheme).chain(&spec.aliases).any(|n| e.spec.answers_to(n))) {
        let pending = i < builtin && t.entries[i].spec.reader.is_none() && (t.entries[i].spec.available)().is_err() && t.entries[i].spec.scheme == spec.scheme;
        if !pending { return Err(format!("source scheme '{}' is already registered by {}", spec.scheme, t.entries[i].origin).into()); }
        t.entries[i] = Entry { spec, origin: "registered".into() };
        return Ok(());
    }
    t.entries.push(Entry { spec, origin: "registered".into() });
    Ok(())
}

pub fn sources() -> Vec<SourceInfo> {
    let t = table().read().unwrap_or_else(|e| e.into_inner());
    t.entries.iter().map(|e| SourceInfo {
        scheme: e.spec.scheme.clone(), aliases: e.spec.aliases.clone(), live: e.spec.live, description: e.spec.description.clone(),
        example: e.spec.example.clone(), origin: e.origin.clone(), available: (e.spec.available)(),
    }).collect()
}

fn split(uri: &str) -> Option<(String, &str)> {
    let i = uri.find(':')?;
    let s = &uri[..i];
    let ok = s.len() >= 2 && s.starts_with(|c: char| c.is_ascii_alphabetic()) && s.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.'));
    ok.then(|| (s.to_ascii_lowercase(), &uri[i + 1..]))
}

fn find(scheme: &str) -> Option<Entry> {
    table().read().unwrap_or_else(|e| e.into_inner()).entries.iter().find(|e| e.spec.answers_to(scheme)).cloned()
}

fn known() -> String {
    table().read().unwrap_or_else(|e| e.into_inner()).entries.iter().map(|e| format!("{}:", e.spec.scheme)).collect::<Vec<_>>().join(", ")
}

fn directory(dir: &Path) -> Result<Resolved, OpenError> {
    let files: Vec<PathBuf> = std::fs::read_dir(dir)?.filter_map(Result::ok).map(|e| e.path()).filter(|p| p.is_file()).collect();
    let ext = |p: &PathBuf| p.extension().and_then(|e| e.to_str()).map(str::to_ascii_lowercase).unwrap_or_default();
    if files.iter().any(|p| p.file_name().is_some_and(|n| n == "metadata.yaml")) {
        let bags: Vec<&PathBuf> = files.iter().filter(|p| matches!(ext(p).as_str(), "db3" | "mcap")).collect();
        if let [one] = bags.as_slice() {
            return Ok(Resolved { scheme: "file".into(), target: one.display().to_string(), live: false, origin: "built-in".into() });
        }
        return Err(format!("{} is a ROS 2 bag with {} storage files; open one of them", dir.display(), bags.len()).into());
    }
    if !files.is_empty() && files.iter().all(|p| matches!(ext(p).as_str(), "png" | "jpg" | "jpeg" | "txt")) {
        return resolve(&format!("video:{}", dir.display()));
    }
    Err(format!("{} is a directory that holds neither a ROS 2 bag nor a frame sequence; open a file inside it", dir.display()).into())
}

pub fn resolve(uri: &str) -> Result<Resolved, OpenError> {
    let file = |t: &str| Resolved { scheme: "file".into(), target: t.into(), live: false, origin: "built-in".into() };
    if Path::new(uri).is_dir() { return directory(Path::new(uri)); }
    if Path::new(uri).exists() { return Ok(file(uri)); }
    let Some((scheme, rest)) = split(uri) else { return Ok(file(uri)) };
    let e = find(&scheme).ok_or_else(|| format!("unknown source scheme '{scheme}' in '{uri}'; this install opens {}", known()))?;
    let scheme = e.spec.scheme.clone();
    let target = match scheme.as_str() {
        "file" => rest.strip_prefix("//").unwrap_or(rest).to_string(),
        "camera" => {
            let n: u32 = rest.parse().map_err(|_| format!("camera needs an index, as camera:0, not '{uri}'"))?;
            format!("/dev/video{n}")
        }
        "genx320" if rest.is_empty() => "/dev/video0".into(),
        _ => rest.to_string(),
    };
    if scheme == "file" {
        return if Path::new(&target).is_dir() { directory(Path::new(&target)) } else { Ok(file(&target)) };
    }
    let available = match scheme.as_str() {
        "camera" | "genx320" if e.origin == "built-in" => device_ok(&target),
        _ => (e.spec.available)(),
    };
    available.map_err(|why| format!("source '{scheme}:' cannot open '{uri}' here: {why}"))?;
    Ok(Resolved { scheme, target, live: e.spec.live, origin: e.origin })
}

pub(crate) fn generated(path: &str) -> Option<ReaderEntry> {
    if Path::new(path).exists() { return None; }
    let (scheme, _) = split(path)?;
    let e = find(&scheme)?;
    let reader = e.spec.reader.clone()?;
    Some(ReaderEntry { format: Format::new(&e.spec.scheme).describe(&e.spec.description), kind: Kind::Registered, reader: Some(Arc::new(Strip { scheme: e.spec.scheme.clone(), inner: reader })) })
}

pub(crate) fn refuse_live(path: &str) -> Result<(), OpenError> {
    if Path::new(path).exists() { return Ok(()); }
    let Some((scheme, _)) = split(path) else { return Ok(()) };
    match find(&scheme) {
        Some(e) if e.spec.reader.is_none() && e.spec.scheme != "file" => Err(format!("'{path}' names the {}source '{}:', which is not a file; open it with event_vision_sdk.open or `event-vision-sdk capture --source`", if e.spec.live { "live " } else { "" }, e.spec.scheme).into()),
        None => Err(format!("unknown source scheme '{scheme}' in '{path}'; this install opens {}", known()).into()),
        _ => Ok(()),
    }
}

struct Strip {
    scheme: String,
    inner: Arc<dyn FormatReader>,
}

impl FormatReader for Strip {
    fn decode(&self, path: &str, req: &Request, tb: TimeBase, sink: &mut dyn Sink) -> Result<Opened, OpenError> {
        let rest = split(path).map_or(path, |(_, r)| r);
        let mut opened = self.inner.decode(rest, req, tb, sink)?;
        opened.header.push(("source".into(), format!("{}:{rest}", self.scheme)));
        Ok(opened)
    }
    fn runs_command(&self) -> bool { self.inner.runs_command() }
}

struct Synthetic;

fn query(rest: &str) -> Result<unievent_backend_synthetic::Options, OpenError> {
    let mut o = unievent_backend_synthetic::Options { reset_at: None, ..Default::default() };
    let q = rest.strip_prefix('?').unwrap_or(rest);
    for kv in q.split('&').filter(|s| !s.is_empty()) {
        let (k, v) = kv.split_once('=').ok_or_else(|| format!("synthetic option '{kv}' needs key=value"))?;
        let n: u64 = v.parse().map_err(|_| format!("synthetic option {k} needs a whole number, not '{v}'"))?;
        match k {
            "windows" => o.windows = n,
            "window" => o.window = n,
            "rate" => o.rate = u32::try_from(n).map_err(|_| format!("rate {n} is too large"))?,
            "seed" => o.seed = n,
            _ => return Err(format!("synthetic takes windows, window, rate and seed, not '{k}'").into()),
        }
    }
    Ok(o)
}

impl FormatReader for Synthetic {
    fn decode(&self, path: &str, req: &Request, _: TimeBase, sink: &mut dyn Sink) -> Result<Opened, OpenError> {
        use unievent_backend::{Backend, Poll};
        let o = query(path)?;
        let mut src = unievent_backend_synthetic::Synthetic::new(o).map_err(|e| format!("synthetic: {e:?}"))?;
        let mut ev: Vec<(i64, u16, u16, i16)> = Vec::new();
        loop {
            match src.poll(std::time::Instant::now()).map_err(|e| format!("synthetic: {e}"))? {
                Poll::Packet(p) => {
                    if let unievent_contract::Record::Decoded(d) = p.record {
                        ev.extend(d.iter().map(|e| (e.t, e.x, e.y, e.p)));
                    }
                }
                Poll::Ended => break,
                Poll::Pending => {}
            }
        }
        ev.sort_unstable();
        let size = unievent_backend_synthetic::SIZE;
        let g = crate::common::geometry(Some((size, size)), req.geometry, "synthetic")?;
        let mut cols = crate::common::Columns::with_capacity(ev.len());
        for (i, &(t, x, y, p)) in ev.iter().enumerate() {
            cols.push(i, x as i64, y as i64, p as i64, t, g)?;
        }
        let header = vec![("windows".into(), o.windows.to_string()), ("window_us".into(), o.window.to_string()), ("rate".into(), o.rate.to_string()), ("seed".into(), o.seed.to_string())];
        cols.deliver_with(unievent_evidence::LossLedger::for_acquisition(unievent_evidence::AcquisitionId::mint()), false, "synthetic", g, header, sink)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_builtin_scheme_resolves_to_its_kind() {
        let r = resolve("synthetic:?windows=2").unwrap();
        assert_eq!((r.scheme.as_str(), r.target.as_str(), r.live), ("synthetic", "?windows=2", false));
        assert_eq!(resolve("replay:/x.raw").unwrap().scheme, "replay");
        assert_eq!(resolve("file:///no/such.raw").unwrap(), Resolved { scheme: "file".into(), target: "/no/such.raw".into(), live: false, origin: "built-in".into() });
        assert_eq!(resolve("/no/such.raw").unwrap().scheme, "file");
        assert_eq!(resolve("C:\\data\\x.raw").unwrap().scheme, "file");
        for uri in ["camera:0", "genx320:/dev/video0", "video:clip.mp4", "udp://0.0.0.0:3333", "tcp://127.0.0.1:3333", "ros2:///dvs/events", "aestream://0.0.0.0:3333", "ros2-dvs://0.0.0.0:3333"] {
            match resolve(uri) {
                Ok(r) => assert!(r.live || r.scheme == "video", "{uri}: {r:?}"),
                Err(e) => assert!(e.to_string().contains("cannot open") && e.to_string().contains(uri), "{uri}: {e}"),
            }
        }
        assert!(resolve("camera:x").unwrap_err().to_string().contains("camera needs an index"));
    }

    #[test]
    fn front_door_unknown_scheme_names_every_known_one() {
        let e = resolve("nosuch:abc").unwrap_err().to_string();
        for s in ["file:", "camera:", "genx320:", "replay:", "synthetic:", "video:", "udp:", "tcp:", "ros2:", "aestream:", "ros2-dvs:"] {
            assert!(e.contains(s), "UNKNOWN_SCHEME_MUST_NAME_KNOWN: {e}");
        }
    }

    #[test]
    fn a_file_whose_name_has_a_colon_stays_a_file() {
        let d = std::env::temp_dir().join(format!("ue-src-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let p = d.join("rec:1.raw");
        std::fs::write(&p, b"x").unwrap();
        let r = resolve(p.to_str().unwrap()).unwrap();
        std::fs::remove_dir_all(&d).unwrap();
        assert_eq!(r.scheme, "file");
    }

    #[test]
    fn synthetic_decodes_in_time_order() {
        let mut cols = crate::Columns::default();
        let opened = crate::decode_all("synthetic:?windows=3&rate=50", &Request::default(), TimeBase::FirstTimeHigh, &mut cols).unwrap();
        assert_eq!(opened.geometry, Some((320, 320)));
        assert_eq!(cols.t.len(), 150);
        assert!(cols.t.windows(2).all(|w| w[0] <= w[1]));
        assert!(crate::decode_all("camera:0", &Request::default(), TimeBase::FirstTimeHigh, &mut cols).is_err());
    }
}
