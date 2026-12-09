//! I9, capability by presence. Every event class a decoder emits reaches a handler or an exclusion counter: no
//! silent no-op defaults. (Capability discovery is not modeled.) The `Sink` trait has no default for
//! any word class, so each sink below states what it does with each; the planted ones state a no-op.

use unievent_conformance::words::{cd, le, others, th, trigger};
use unievent_core::{ClockEpoch, CountSink, Geometry, Sink, Timestamp};
use unievent_evt::{Decoder, Evt21Decoder};
use unievent_stream::{EventBatch, Mark, SoaSink};

/// Over one run, per event class: emitted by the decoder, handled by the sink, counted as excluded.
#[derive(Debug)]
struct Class {
    emitted: u64,
    handled: u64,
    excluded: u64,
}

/// The model.
fn accounted(classes: &[Class]) -> bool {
    classes.iter().all(|c| c.handled + c.excluded == c.emitted)
}

fn stream() -> Vec<u8> {
    le(&[th(0), cd(0, 1, 1, 2, 0b11), trigger(3, 0, true), others(4, 0x14, 1), trigger(5, 0, false), th(64), cd(32, 2, 0, 70, 1), trigger(71, 1, true)])
}

/// What the decoder emits per class: CD events, triggers, OTHERS words.
fn emitted(bytes: &[u8]) -> [u64; 3] {
    let mut c = CountSink::default();
    let mut d = Evt21Decoder::new();
    d.decode(bytes, &mut c);
    d.finish(&mut c);
    [c.events, c.triggers, c.others]
}

/// Sinks that handle CD events and count each other class they exclude, per class (clock epochs are not a class
/// here). `NoTriggers` and `NoOthers` give one class a no-op handler: the planted defect.
#[derive(Default)]
struct Counting([u64; 3]);
impl Sink for Counting {
    fn cd_vector(&mut self, _: u16, _: u16, _: u8, _: Timestamp, mask: u32) {
        self.0[0] += mask.count_ones() as u64;
    }
    fn trigger(&mut self, _: Timestamp, _: u8, _: bool) {
        self.0[1] += 1;
    }
    fn others(&mut self, _: Timestamp, _: u16, _: u32) {
        self.0[2] += 1;
    }
    fn clock_epoch(&mut self, _: ClockEpoch, _: Timestamp) {}
    fn flush(&mut self) {}
}

#[derive(Default)]
struct NoTriggers([u64; 3]);
impl Sink for NoTriggers {
    fn cd_vector(&mut self, _: u16, _: u16, _: u8, _: Timestamp, mask: u32) {
        self.0[0] += mask.count_ones() as u64;
    }
    fn trigger(&mut self, _: Timestamp, _: u8, _: bool) {}
    fn others(&mut self, _: Timestamp, _: u16, _: u32) {
        self.0[2] += 1;
    }
    fn clock_epoch(&mut self, _: ClockEpoch, _: Timestamp) {}
    fn flush(&mut self) {}
}

#[derive(Default)]
struct NoOthers([u64; 3]);
impl Sink for NoOthers {
    fn cd_vector(&mut self, _: u16, _: u16, _: u8, _: Timestamp, mask: u32) {
        self.0[0] += mask.count_ones() as u64;
    }
    fn trigger(&mut self, _: Timestamp, _: u8, _: bool) {
        self.0[1] += 1;
    }
    fn others(&mut self, _: Timestamp, _: u16, _: u32) {}
    fn clock_epoch(&mut self, _: ClockEpoch, _: Timestamp) {}
    fn flush(&mut self) {}
}

fn feed<S: Sink>(mut sink: S) -> S {
    Evt21Decoder::new().decode(&stream(), &mut sink);
    sink
}

/// The model's verdict on what a sink counted of `stream()`, per class: CD events handled, the others excluded.
fn verdict(n: [u64; 3]) -> bool {
    let e = emitted(&stream());
    accounted(&[
        Class { emitted: e[0], handled: n[0], excluded: 0 },
        Class { emitted: e[1], handled: 0, excluded: n[1] },
        Class { emitted: e[2], handled: 0, excluded: n[2] },
    ])
}

#[test]
fn plant_i9_noop_trigger_handler() {
    assert!(!verdict(feed(NoTriggers::default()).0));
    assert!(verdict(feed(Counting::default()).0));
}

#[test]
fn plant_i9_noop_others_handler() {
    assert!(!verdict(feed(NoOthers::default()).0));
    assert!(verdict(feed(Counting::default()).0));
}

#[test]
fn today_i9_batch_sink_classes_handled_or_counted() {
    // The batch sink holds every class: CD events as rows, triggers and OTHERS words as marks, none excluded.
    let e = emitted(&stream());
    let mut b = EventBatch::new(Geometry::new(2048, 2048));
    let mut d = Evt21Decoder::new();
    d.decode(&stream(), &mut SoaSink::new(&mut b));
    d.finish(&mut SoaSink::new(&mut b));
    let marks = |f: fn(&Mark) -> bool| b.marks().iter().filter(|m| f(&m.mark)).count() as u64;
    let held = [b.len() as u64, marks(|m| matches!(m, Mark::Trigger { .. })), marks(|m| matches!(m, Mark::Others { .. }))];
    let classes: Vec<Class> = (0..3).map(|i| Class { emitted: e[i], handled: held[i], excluded: 0 }).collect();
    assert!(accounted(&classes), "{classes:?}");
}

// ---- typed errors for absent settings: profile resolution against a device's parameter table ----

use unievent_profile as prof;

/// The model, capability by presence: a request naming a setting the device does not describe is refused with a
/// typed error naming such a setting; a request naming only described settings is never refused as absent.
fn by_presence(described: &[&str], requested: &[&str], absent: Option<&str>) -> bool {
    match absent {
        Some(k) => requested.contains(&k) && !described.contains(&k),
        None => requested.iter().all(|k| described.contains(k)),
    }
}

#[test]
fn plant_i9_absent_setting_ignored() {
    assert!(!by_presence(&["sensor.stc"], &["sensor.stc", "sensor.afk"], None));
    assert!(by_presence(&["sensor.stc"], &["sensor.stc", "sensor.afk"], Some("sensor.afk")));
}

#[test]
fn plant_i9_present_setting_refused() {
    assert!(!by_presence(&["sensor.stc", "sensor.afk"], &["sensor.stc", "sensor.afk"], Some("sensor.afk")));
    assert!(by_presence(&["sensor.stc", "sensor.afk"], &["sensor.stc", "sensor.afk"], None));
}

/// Each setting, stage and stage parameter a table describes: the key a refusal names, and a profile fragment that
/// requests it at its default.
fn requests(dev: &prof::Device) -> Vec<(String, String)> {
    let line = |k: &str, v: &prof::Value| match v {
        prof::Value::Bool(b) => format!("{k} = {b}"),
        prof::Value::Int(i) => format!("{k} = {i}"),
        prof::Value::Text(s) | prof::Value::Mask { name: s, .. } => format!("{k} = {s:?}"),
    };
    let mut out: Vec<(String, String)> = dev
        .settings
        .iter()
        .map(|s| {
            let (sec, k) = s.key.split_once('.').unwrap();
            (s.key.to_string(), format!("[{sec}]\n{}", line(k, &s.default)))
        })
        .collect();
    for st in &dev.stages {
        out.push((format!("pipeline.{}", st.name), format!("[[pipeline]]\nstage = {:?}", st.name)));
        for p in &st.params {
            out.push((format!("pipeline.{}.{}", st.name, p.key), format!("[[pipeline]]\nstage = {:?}\n{}", st.name, line(p.key, &p.default))));
        }
    }
    out
}

/// Resolve directly: callers distinguish success from every typed refusal.
fn resolution(fragment: &str, dev: &prof::Device) -> Result<prof::Resolved, prof::Error> {
    prof::resolve_with(&format!("schema_version = 1\n[device]\nbackend = \"genx320\"\n{fragment}\n"), dev, &|name| (name == "hot_gt50").then(|| vec![1, 2, 4, 8]))
}

#[test]
fn today_i9_profile_absent_settings_typed() {
    // Every setting, stage and stage parameter phase B exposes, requested from the full GenX320 table (never refused
    // as absent) and from the table without it (refused, naming it); names no table describes are refused too.
    let full = prof::genx320();
    let reqs = requests(&full);
    for (key, fragment) in &reqs {
        let mut dev = full.clone();
        dev.settings.retain(|s| s.key != key.as_str());
        dev.stages.retain(|s| format!("pipeline.{}", s.name) != *key);
        for st in &mut dev.stages {
            let name = st.name;
            st.params.retain(|p| format!("pipeline.{name}.{}", p.key) != *key);
        }
        let (with, without) = (resolution(fragment, &full), resolution(fragment, &dev));
        assert!(with.is_ok(), "{key}: the full table must accept its default: {with:?}");
        assert_eq!(without.as_ref().err(), Some(&prof::Error::Absent { key: key.clone() }), "{key}: the table without it gave {without:?}");
    }
    let unknown = [
        ("sensor.bogus", "[sensor]\nbogus = 1"),
        ("record.path", "[record]\npath = \"x.mcap\""),
        ("pipeline.interval_hist", "[[pipeline]]\nstage = \"interval_hist\""),
        ("pipeline.baf.window_ms", "[[pipeline]]\nstage = \"baf\"\nwindow_ms = 50"),
    ];
    for (key, fragment) in unknown {
        assert_eq!(resolution(fragment, &full).err(), Some(prof::Error::Absent { key: key.into() }), "{key}: unknown capability must report the exact absent key");
    }
}

#[test]
fn today_i9_profile_matches_golden_artifact() {
    let request = include_str!("../fixtures/profile_v1.request.toml");
    let resolved = prof::resolve_with(request, &prof::genx320(), &|name| (name == "hot_gt50").then(|| vec![1, 2, 4, 8])).unwrap();
    assert_eq!(resolved.to_toml(), include_str!("../fixtures/profile_v1.canonical.toml"), "golden profile canonical form changed");
    assert_eq!(resolved.hash(), "a803ec1cbc5bead30388df0bea2e400b551e711052b9d9cefc29ae5bc3a87555", "golden profile hash changed");
}

#[test]
fn today_i9_public_errors_are_standard_errors() {
    fn standard<T: std::error::Error>(e: T) -> String { e.to_string() }
    assert_eq!(standard(unievent_session::Refused::Budget), "invalid session or lane resource budget");
    assert_eq!(standard(unievent_session::RecvError::Timeout), "subscription receive timed out");
    assert_eq!(standard(unievent_profile::Error::Missing { key: "backend".into() }), "missing profile field backend");
    assert_eq!(standard(unievent_contract::WireError::BadMagic), "invalid packet magic");
    assert_eq!(standard(unievent_contract::Violation::Source), "packet stream or boot differs from the declaration");
    assert_eq!(standard(unievent_backend::ConfigError::Busy), "a configuration transaction is already in progress");
    assert_eq!(standard(unievent_filter_k::Error::EmptyRoi), "filter ROI is empty");
    assert_eq!(standard(unievent_repr::ReprError::BadParam("bins")), "invalid representation parameter: bins");
    let error = unievent_contract::Violation::Invalid(unievent_contract::WireError::TooShort { needed: 80 });
    assert_eq!(std::error::Error::source(&error).unwrap().to_string(), "packet buffer needs 80 bytes");
}

#[test]
#[allow(deprecated)]
fn today_i9_distinct_api_names_keep_compatibility() {
    use unievent_contract::{StreamTail, Tail};
    fn old_tail(t: Tail) -> StreamTail { t }
    fn old_recorder(r: &dyn unievent_session::Recorder) -> &dyn unievent_session::PacketRecorder { r }
    let _compatible_trait = old_recorder;
    assert_eq!(old_tail(Tail::Complete), StreamTail::Complete);
    assert!(std::any::type_name::<Tail>().ends_with("::StreamTail"), "source tail has its descriptive public name");
    assert!(std::any::type_name::<dyn unievent_session::Recorder>().ends_with("::PacketRecorder"), "packet recorder has its descriptive public name");
    fn to_core(x: unievent_clock::ClockEpochId) -> unievent_core::ClockEpochId { x }
    fn to_clock(x: unievent_core::ClockEpochId) -> unievent_clock::ClockEpochId { x }
    assert_eq!(to_clock(to_core(unievent_clock::ClockEpochId(7))).0, 7, "ClockEpochId already is one shared type");
}


#[test]
fn today_i9_remaining_public_errors_are_standard_errors() {
    fn standard(e: &dyn std::error::Error) -> String { e.to_string() }
    use unievent_contract::Unreachable;
    for (error, message) in [
        (Unreachable::Seq, "stored admission sequence cannot follow the preceding state"),
        (Unreachable::Shed, "stored shed counts contradict the missing packet sequences"),
        (Unreachable::Epoch, "stored clock epoch cannot follow the preceding state"),
        (Unreachable::Transaction, "stored configuration transaction cannot follow the preceding state"),
        (Unreachable::Bytes, "stored source byte position precedes the admitted byte position"),
        (Unreachable::End, "stored completion state cannot follow the preceding state"),
    ] {
        assert_eq!(standard(&error), message, "resume errors explain the violated rule");
    }
    let mut health = unievent_session::Health::default();
    health.beats = 1;
    health.admitted = 17;
    health.last_seq = 17;
    assert_eq!(standard(&unievent_session::StillRunning(health)), "session did not finish before deadline; worker threads remain detached (last admitted sequence 17)");
    assert_eq!(unievent_evidence::ReservedAcquisition(1 << 63).to_string(), "acquisition id 9223372036854775808 lies in the minted range [2^63, 2^64); a durable id lies in [0, 2^63)");
    assert_eq!(unievent_evt::encode::EncodeError::NegativeTime { index: 3 }.to_string(), "event 3: negative time");
    assert_eq!(unievent_stream::BatchError::BadPolarity { index: 4, value: 2 }.to_string(), "event 4: polarity 2, not 0 or 1");
    let id = unievent_evidence::IncidentId { acq: unievent_evidence::AcquisitionId::durable(7).unwrap(), branch: unievent_evidence::BranchId(2), n: 3 };
    assert_eq!(id.to_string(), "source:0000000000000007/branch:2/incident:3", "ledger conflict errors identify the conflicting incident");
}


/// A separate workspace prevents this test's std-enabled dependencies from unifying features into the consumer.
#[test]
fn today_i9_alloc_only_errors_implement_error() {
    struct Scratch(std::path::PathBuf);
    impl Drop for Scratch {
        fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.0); }
    }
    let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    let dir = std::env::temp_dir().join(format!("event-vision-sdk-error-consumer-{}-{nonce}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let scratch = Scratch(dir);
    std::fs::create_dir(scratch.0.join("src")).unwrap();
    let crates = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let mut manifest = String::from("[package]\nname = \"event-vision-sdk-error-consumer\"\nversion = \"0.0.0\"\nedition = \"2021\"\n[workspace]\n[dependencies]\n");
    for name in ["unievent-evidence", "unievent-stream", "unievent-evt"] {
        manifest.push_str(&format!("{name} = {{ path = {:?}, default-features = false, features = [\"alloc\"] }}\n", crates.join(name)));
    }
    std::fs::write(scratch.0.join("Cargo.toml"), manifest).unwrap();
    std::fs::write(scratch.0.join("src/lib.rs"), r#"#![no_std]
fn standard<T: core::error::Error>() {}
pub fn consume_errors() {
    standard::<unievent_evidence::ReservedAcquisition>();
    standard::<unievent_evidence::IncidentId>();
    standard::<unievent_stream::BatchError>();
    standard::<unievent_evt::encode::EncodeError>();
}
"#).unwrap();
    let output = std::process::Command::new(std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into()))
        .args(["check", "--offline", "--quiet", "--manifest-path"])
        .arg(scratch.0.join("Cargo.toml"))
        .arg("--target-dir").arg(scratch.0.join("target"))
        .env("CARGO_BUILD_JOBS", "1")
        .output().expect("run isolated alloc-only error consumer");
    assert!(output.status.success(), "alloc-only public errors implement core::error::Error: {}", String::from_utf8_lossy(&output.stderr));
}
