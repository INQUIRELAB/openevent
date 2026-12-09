//! Typed TOML profiles, canonical configuration hashes, and requested/effective-value records.
//!
//! Use this crate to validate configuration against a [`Device`] table before another component applies it, to
//! preserve explicit values in a profile, or to record observations beside a request. Resolution selects explicit
//! settings over a named preset over defaults; only listed pipeline stages are enabled. It checks selected values,
//! declared integer orderings, stage order (`roi`, `mask`, `baf`, each at most once), sensor bounds, and the
//! [`unievent_filter_k`] BAF constraints at `u32` ticks. It allocates owned strings and vectors and performs no device
//! access. [`resolve_with`] obtains mask bytes only through the supplied callback.
//!
//! [`Resolved::to_toml`] records explicit values, mask digests, provenance, and a SHA-256 hash. Changes to defaults
//! or presets alone need not change those recorded values. Reading the text still validates against the current
//! device table: changed ranges, setting rows/order, stage definitions, or geometry can reject it.
//! Recorder ceilings come from the current table and are outside both the hash and canonical text. The hash
//! identifies values, not the authenticity of a profile or its provenance.
//!
//! [`genx320`] describes accepted profile settings; it does not apply them. `unievent-backend-genx320` declares STC
//! facilities only, and the `unievent-cli` live profile path extracts the capture heap. That path does not apply
//! biases, AFK, ERC, masks, or the software pipeline. [`Session`] records values supplied by the caller; it does not
//! establish hardware confirmation on its own.
//!
//! ```
//! use unievent_profile::{genx320, resolve, Value};
//!
//! let device = genx320();
//! let requested = resolve(r#"
//! schema_version = 1
//! name = "lab"
//! [device]
//! backend = "genx320"
//! [sensor]
//! stc = "trail"
//! stc_ms = 20
//! "#, &device).unwrap();
//! assert_eq!(requested.setting("sensor.stc_ms"), Some(&Value::Int(20)));
//! let recorded = requested.to_toml();
//! let restored = resolve(&recorded, &device).unwrap();
//! assert_eq!(restored, requested);
//! assert_eq!(restored.hash(), requested.hash());
//! ```
#![deny(missing_docs)]
#![warn(rustdoc::broken_intra_doc_links)]

mod genx320;
mod imx636;

use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use toml::{Table, Value as Toml};
use unievent_filter_k::{Adaptive, Baf, Neighbourhood, Roi, Window};

pub use genx320::genx320;
pub use imx636::{imx636, IMX636_DROPS_EVENTS};

/// Supported integer `schema_version` in profile and session TOML: currently `1`. Other values or TOML types return [`Error::Schema`].
pub const SCHEMA_VERSION: i64 = 1;

/// An owned configuration value after conversion by a [`Kind`].
///
/// Constructing a value does not validate it; [`resolve`] and [`resolve_with`] validate values selected from a table.
/// Integers use the associated [`Kind::Int`] unit, and text is case-sensitive. Mask bytes are not retained.
///
/// ```
/// use unievent_profile::Value;
/// let threshold_ms = Value::Int(10);
/// assert_eq!(threshold_ms, Value::Int(10));
/// ```
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Value {
    /// A TOML boolean, with no numeric coercion.
    Bool(bool),
    /// A signed integer in the unit and inclusive range declared by its [`Spec`].
    Int(i64),
    /// Owned UTF-8 text, including validated choices and normalized resource names or paths.
    Text(String),
    /// A mask identifier and optional SHA-256 digest. Resolution produces `None` only for an optional empty mask.
    Mask {
        /// Mask identifier; the empty name represents no mask only for an optional mask.
        name: String,
        /// Digest of the complete supplied file bytes; `None` for an optional empty mask.
        sha256: Option<[u8; 32]>
    },
}

/// Accepted TOML representation and validation rule for a [`Spec`].
///
/// There is no implicit numeric or boolean conversion. Inclusive integer bounds and choices are checked before
/// the [`Spec::verified`] restriction. No kind opens a device or interprets the mask file format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Accept only a TOML boolean.
    Bool,
    /// Accept only a TOML integer in `min..=max`; an empty range accepts no integer.
    Int {
        /// Inclusive minimum in `unit`.
        min: i64,
        /// Inclusive maximum in `unit`.
        max: i64,
        /// Descriptive unit label, such as `ms`, `us`, `Hz`, `%`, or `px`; no conversion is performed.
        unit: &'static str
    },
    /// Accept a case-sensitive TOML string present in this list; an empty list accepts no value.
    Choice(&'static [&'static str]),
    /// Accept any TOML string, including the empty string; no length or content check is imposed.
    Text,
    /// Accept a nonempty resource name or slash-separated path, stored as [`Value::Text`].
    ///
    /// Relative input is joined to `dir`. Repeated/trailing `/` and `.` components are dropped; any `..`
    /// component returns [`Error::Type`]. A single child of `dir` is stored as its name; other paths are
    /// stored as absolute paths. Paths outside `dir` are allowed. Filesystem existence, links, permissions,
    /// and whether the result is a device are not checked; even `.` can normalize to `dir` itself.
    Resource {
        /// Base directory joined to relative input; absolute paths need not lie under this directory.
        dir: &'static str
    },
    /// Accept a nonempty mask name bound by the callback, or exactly `{ name, sha256 }`. The digest must be 64 lowercase hex digits. Recorded digests need no bytes; supplied bytes are checked. An optional empty string means no mask.
    Mask {
        /// Whether the empty TOML string is accepted as no mask; false makes it [`Error::Missing`].
        optional: bool
    },
}

/// Declared time at which a setting can take effect. This metadata does not schedule or perform a change.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Apply {
    /// The table describes a change without restarting a stage or device.
    Live,
    /// The table describes a change requiring a processing-stage restart.
    StageRestart,
    /// The table describes a change requiring a device restart.
    DeviceRestart,
}

/// Declared observation mechanism for a setting. [`Session::new`] calls its reader for either confirmed variant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Confirm {
    /// The table declares a readable effective value; this crate does not perform the read.
    Readback,
    /// The table declares an effect-based observation; the caller supplies the observed value.
    EffectProbe,
    /// No confirmation is declared. [`Session::new`] skips the reader for this setting.
    Unconfirmed,
}

/// One setting or pipeline-parameter rule, including its default and declared provenance.
///
/// Setting keys are `section.key`; stage-parameter keys are local names. Defaults have no global value:
/// each row supplies one in the same unit as its kind. A selected default is validated during resolution.
/// Application and confirmation fields describe intent; they do not invoke hardware or processing.
#[derive(Clone, Debug, PartialEq)]
pub struct Spec {
    /// Canonical key: `section.key` for a device setting, or a local pipeline-parameter name.
    pub key: &'static str,
    /// Accepted TOML type, inclusive integer range and unit, or other validation rule.
    pub kind: Kind,
    /// Value selected when no explicit value or preset override exists; it must satisfy `kind` when selected.
    pub default: Value,
    /// Declared restart requirement; resolution stores no scheduled change.
    pub apply: Apply,
    /// Declared observation mechanism used to decide whether a session reader is called.
    pub confirm: Confirm,
    /// Human-readable provenance for the range, default, and meaning; not opened or verified by this crate.
    pub source: &'static str,
    /// Whether nondefault values are allowed. If false, any value unequal to the converted default returns [`Error::Unverified`].
    pub verified: bool,
}

/// Versioned overrides for some device settings. Explicit profile values take precedence; other settings use defaults.
#[derive(Clone, Debug, PartialEq)]
pub struct Preset {
    /// Case-sensitive name selected by `sensor.preset`.
    pub name: &'static str,
    /// Preset revision in `0..=u32::MAX`; highest matching revision is selected when omitted.
    pub version: u32,
    /// Human-readable provenance copied into [`PresetRef`]; not verified or included in the hash.
    pub source: &'static str,
    /// Overrides as `(section.key, value)` pairs; keys must occur in the device settings, and selected values are validated. The first duplicate key wins.
    pub values: Vec<(&'static str, Value)>,
}

/// Definition of a permitted pipeline stage; parameters are expanded only when that stage appears in the profile.
#[derive(Clone, Debug, PartialEq)]
pub struct StageSpec {
    /// Case-sensitive stage identifier; the implemented names are `roi`, `mask`, and `baf`.
    pub name: &'static str,
    /// Local parameter rows in canonical order; omitted parameters use their defaults.
    pub params: Vec<Spec>,
}

/// One recorder-admission rate ceiling and its provenance.
///
/// This is descriptive metadata. [`Ceilings::require`] checks only whether the numeric value is present;
/// neither it nor resolution verifies the cited measurement or enforces the rate.
#[derive(Clone, Debug, PartialEq)]
pub struct Ceiling {
    /// Rate in `unit`, or `None` for no declared ceiling. Any `u64`, including zero, is accepted.
    pub value: Option<u64>,
    /// Human-readable unit label; standard fields use frames/s, bytes/s, and JSON bytes/s.
    pub unit: &'static str,
    /// Human-readable measurement or limit provenance; not checked by this crate.
    pub source: &'static str,
}

/// Transport and evidence rate ceilings, copied from the current [`Device`] table and excluded from configuration hashes.
#[derive(Clone, Debug, PartialEq)]
pub struct Ceilings {
    /// Maximum delivered transport frames per second, including frames without events.
    pub frame: Ceiling,
    /// Maximum delivered transport bytes per second, across all frames.
    pub byte: Ceiling,
    /// Maximum serialized JSON evidence bytes per second; `None` means no declared ceiling.
    pub evidence: Ceiling,
}

impl Ceilings {
    /// Return `[frames_per_second, bytes_per_second, json_evidence_bytes_per_second]`.
    ///
    /// Zero is accepted, and `source` and `unit` strings are not validated. The receiver remains borrowed.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Unverified`] for the first absent value, checked in frame, byte, evidence order,
    /// with key `ceiling.frame`, `ceiling.byte`, or `ceiling.evidence`.
    ///
    /// ```
    /// use unievent_profile::{genx320, Error};
    /// assert_eq!(genx320().ceilings.require(),
    ///     Err(Error::Unverified { key: "ceiling.evidence".into() }));
    /// ```
    pub fn require(&self) -> Result<[u64; 3], Error> {
        let one = |c: &Ceiling, key: &str| c.value.ok_or(Error::Unverified { key: key.into() });
        Ok([one(&self.frame, "ceiling.frame")?, one(&self.byte, "ceiling.byte")?, one(&self.evidence, "ceiling.evidence")?])
    }
}

/// Owned parameter table used by resolution; constructing one performs no validation.
///
/// Use [`genx320`] for the supplied table. Custom tables should use unique setting keys and stage/parameter
/// names, coherent kinds/defaults, and pixel geometry with nonzero dimensions. For [`Resolved::to_toml`],
/// setting keys must be `section.key` with TOML bare names and each section's rows contiguous; stage and
/// parameter names must also be suitable TOML keys where emitted. These structural requirements are not
/// enforced when constructing this public struct. Only `roi`, `mask`, and `baf` stages can build a filter chain.
///
/// ```
/// use unievent_profile::{genx320, Resolved};
/// let device = genx320();
/// assert_eq!(device.geometry, (320, 320));
/// assert_eq!(Resolved::defaults(&device).unwrap().backend(), device.backend);
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct Device {
    /// Case-sensitive backend identifier required in `[device].backend`.
    pub backend: &'static str,
    /// Sensor `(width, height)` in pixels; resolution rejects empty or out-of-bounds pipeline ROIs.
    pub geometry: (u16, u16),
    /// Caller-maintained defaults revision, initially `1` in [`genx320`]; not checked for monotonicity and excluded from the hash.
    pub defaults_version: u32,
    /// Setting rows in resolved and hash order; profile overrides cannot introduce another key.
    pub settings: Vec<Spec>,
    /// Integer key pairs `(low, high)` requiring `low <= high`; pairs with a missing or noninteger endpoint are skipped.
    pub ordered: Vec<(&'static str, &'static str)>,
    /// Available preset versions; an omitted version selects the largest version for a matching name.
    pub presets: Vec<Preset>,
    /// Permitted stage definitions; profile stages remain optional and must follow `roi`, `mask`, `baf` order.
    pub stages: Vec<StageSpec>,
    /// Recorder rate metadata copied into each result; not validated by resolution or included in canonical TOML.
    pub ceilings: Ceilings,
}

/// Source of a resolved value, or the source label restored from canonical provenance. Labels are not authenticated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Origin {
    /// The setting or stage-parameter default supplied the value.
    Default,
    /// The selected sensor preset supplied the setting value.
    Preset,
    /// The profile supplied an explicit value.
    Profile,
}

/// Owned resolved parameter and its provenance label. Direct construction does not validate the value.
#[derive(Clone, Debug, PartialEq)]
pub struct Param {
    /// Device setting key or local stage-parameter key, copied from its specification.
    pub key: String,
    /// Owned value; integer units and bounds come from the corresponding [`Spec`].
    pub value: Value,
    /// Selection source, or the label restored from canonical provenance.
    pub origin: Origin,
}

/// Recorded preset identity and provenance. Canonical input can restore this without a matching current preset.
#[derive(Clone, Debug, PartialEq)]
pub struct PresetRef {
    /// Owned, case-sensitive preset name.
    pub name: String,
    /// Recorded preset revision, in `0..=u32::MAX`.
    pub version: u32,
    /// Owned provenance text, copied from a table preset or restored canonical input.
    pub source: String,
}

/// Owned pipeline stage, with parameters in its [`StageSpec`] order. Direct construction does not validate it.
#[derive(Clone, Debug, PartialEq)]
pub struct Stage {
    /// Case-sensitive stage identifier.
    pub name: String,
    /// Expanded local parameters in table order, with owned values and provenance.
    pub params: Vec<Param>,
}

/// Validated requested configuration with owned data and borrowed read-only accessors.
///
/// Build it with [`resolve`], [`resolve_with`], or [`Resolved::defaults`]. Selected values pass the supplied
/// table's type/range rules and the pipeline's structural checks; resolution does not apply them. Recorder
/// ceilings and provenance labels are copied metadata, not proof of hardware state.
///
/// ```
/// use unievent_profile::{genx320, Resolved, Value};
/// let requested = Resolved::defaults(&genx320()).unwrap();
/// assert_eq!(requested.setting("sensor.stc_ms"), Some(&Value::Int(10)));
/// assert!(requested.pipeline().is_empty());
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct Resolved {
    name: String,
    backend: String,
    defaults_version: u32,
    preset: Option<PresetRef>,
    settings: Vec<Param>,
    pipeline: Vec<Stage>,
    ceilings: Ceilings,
}

/// Owned filter configuration description built by [`Resolved::filter_chain`].
///
/// The ROI and BAF can configure `unievent-filter-k`; mask bytes and caller-owned filter state must be
/// provided separately. This object neither loads the mask nor runs a filter.
///
/// ```
/// use unievent_profile::{genx320, Resolved};
/// let requested = Resolved::defaults(&genx320()).unwrap();
/// let chain = requested.filter_chain((320, 320)).unwrap();
/// assert_eq!((chain.roi.x, chain.roi.y), (0, 0));
/// assert!(chain.mask.is_none() && chain.baf.is_none());
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct Chain {
    /// Nonempty sensor-coordinate rectangle in pixels; full supplied geometry when the pipeline has no ROI stage.
    pub roi: Roi,
    /// Optional `(name, SHA-256 digest)` from the software mask stage; no mask bytes or format validation are retained.
    pub mask: Option<(String, [u8; 32])>,
    /// Optional background-activity filter parameters, validated for `u32` ticks interpreted as microseconds.
    pub baf: Option<Baf>,
}

/// Profile-resolution or session-evidence failure.
///
/// Setting keys are normally `section.key`; stage keys are `pipeline.<name>[.<parameter>]`, or use a
/// zero-based index when a stage has not yet been named. Errors provide a readable message through `Display`
/// and support standard error chaining.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// TOML parsing or serialization failed; the payload is the parser or serializer message.
    Parse(String),
    /// A required field, stage parameter, or nonoptional mask name is absent.
    Missing {
        /// Missing field or parameter path.
        key: String
    },
    /// The supplied `schema_version` is not the supported integer [`SCHEMA_VERSION`].
    Schema {
        /// Display form of the rejected TOML value, including its type-dependent syntax.
        found: String
    },
    /// The requested backend identifier differs from the device table.
    Backend {
        /// Backend string found in the profile.
        requested: String,
        /// Backend string required by the supplied table.
        device: &'static str
    },
    /// An explicit setting/field is unknown, or a stage is not declared or not implemented by the chain. Empty unknown TOML tables can be ignored.
    Absent {
        /// Unknown setting, field, or stage path.
        key: String
    },
    /// A value has the wrong TOML representation or an invalid resource/mask representation.
    Type {
        /// Path of the rejected value.
        key: String,
        /// Description of the required representation.
        expected: &'static str
    },
    /// An integer falls outside the reported inclusive bounds, in the setting or parameter unit.
    Range {
        /// Path of the rejected integer.
        key: String,
        /// Rejected integer, in the parameter unit.
        value: i64,
        /// Inclusive minimum.
        min: i64,
        /// Inclusive maximum.
        max: i64
    },
    /// A case-sensitive string is not among the accepted choices.
    Choice {
        /// Path of the rejected choice.
        key: String,
        /// Rejected string.
        value: String,
        /// Accepted case-sensitive strings.
        choices: &'static [&'static str]
    },
    /// No preset with the requested name is available.
    Preset {
        /// Requested preset name.
        name: String
    },
    /// A requested preset version is outside `u32` or is unavailable for a known preset name.
    PresetVersion {
        /// Requested preset name.
        name: String,
        /// Requested revision as represented in TOML.
        version: i64
    },
    /// A stage is repeated or does not follow `roi`, `mask`, `baf` order; each is allowed at most once.
    StageOrder {
        /// Later stage in the first invalid adjacent pair.
        stage: String
    },
    /// Canonical provenance records a hash different from the computed configuration hash.
    Hash {
        /// Hash string stored in provenance.
        recorded: String,
        /// Lowercase SHA-256 computed from the resolved values.
        computed: String
    },
    /// A nondefault value is prohibited by [`Spec::verified`], or a requested recorder ceiling has no numeric value.
    Unverified {
        /// Unverified setting path or `ceiling.frame`, `ceiling.byte`, or `ceiling.evidence`.
        key: String
    },
    /// Both named settings are integers and the lower endpoint is greater than the upper endpoint.
    Order {
        /// Key of the lower endpoint.
        low: String,
        /// Key of the upper endpoint.
        high: String
    },
    /// A nonempty mask string has no recorded digest and the callback did not supply its bytes.
    MaskUnbound {
        /// Mask setting or stage-parameter path.
        key: String,
        /// Nonempty mask identifier passed to the callback.
        name: String
    },
    /// Callback-supplied mask bytes have a SHA-256 different from the recorded digest.
    MaskDigest {
        /// Mask setting or stage-parameter path.
        key: String,
        /// Mask identifier whose bytes did not match.
        name: String
    },
    /// A pipeline ROI is empty or extends beyond the supplied sensor geometry.
    RoiOutside {
        /// Rejected rectangle, in sensor pixels.
        roi: Roi,
        /// Supplied sensor `(width, height)`, in pixels.
        geometry: (u16, u16)
    },
    /// The BAF violates support, adaptive-window, or `u32` tick-width constraints; the payload is the filter error.
    Filter(unievent_filter_k::Error),
    /// An effective value names an unknown/unconfirmable setting, or recorded ordered lists differ from the values.
    Evidence {
        /// Offending `effective.values.<key>`, `effective.disagree`, or `effective.unconfirmed` path.
        key: String
    },
}

const STAGE_ORDER: [&str; 3] = ["roi", "mask", "baf"];

/// Resolve UTF-8 TOML against a borrowed device table without obtaining mask bytes.
///
/// This is [`resolve_with`] with a callback that always returns `None`. A nonempty mask string returns
/// [`Error::MaskUnbound`]; a recorded `{ name, sha256 }` is accepted without verifying filesystem bytes.
/// The returned configuration owns its data; neither input is retained. No device or filesystem is accessed.
///
/// # Errors
///
/// Returns the parsing, selection, validation, and provenance errors documented by [`resolve_with`].
///
/// ```
/// use unievent_profile::{genx320, resolve, Value};
/// let profile = "schema_version = 1\n[device]\nbackend = \"genx320\"\n[sensor]\nstc_ms = 15";
/// let requested = resolve(profile, &genx320()).unwrap();
/// assert_eq!(requested.setting("sensor.stc_ms"), Some(&Value::Int(15)));
/// ```
pub fn resolve(text: &str, dev: &Device) -> Result<Resolved, Error> {
    resolve_with(text, dev, &|_| None)
}

/// Resolve a profile, obtaining complete mask-file bytes from `masks` when needed.
///
/// Requires integer `schema_version = 1` and matching `[device].backend`; `name` defaults to empty.
/// Explicit settings override the selected `sensor.preset`, then table defaults. An omitted preset version
/// selects the highest available version. The pipeline defaults to empty; listed stages expand their
/// parameters and must follow `roi`, `mask`, `baf` order without repetition. Unknown explicit leaf settings
/// and stage parameters are errors; empty unknown top-level tables and extra provenance-origin entries
/// are currently ignored. Unused default/preset values are not independently validated.
///
/// For each nonempty mask name, `masks` returns owned bytes or `None`. Bytes bind string-form masks to a
/// SHA-256 or verify recorded digests. Recorded digests are accepted when the callback returns `None`.
/// The callback may be called more than once for a key, so it should return consistent bytes. Bytes are
/// hashed then dropped, without mask-format validation. The returned value owns all retained data.
///
/// # Errors
///
/// Returns [`Error::Parse`], [`Error::Schema`], [`Error::Backend`], or [`Error::Missing`] for malformed or
/// incomplete input; [`Error::Absent`], [`Error::Type`], [`Error::Range`], [`Error::Choice`], or
/// [`Error::Unverified`] for disallowed values; preset, mask, ordering, ROI, and [`Error::Filter`] variants
/// for their corresponding checks. Canonical provenance must supply required metadata and a matching
/// [`Resolved::hash`]; otherwise its missing/type/range/choice checks or [`Error::Hash`] are returned.
///
/// # Panics
///
/// A panic in `masks` propagates to the caller. This function does not catch callback failures.
///
/// ```
/// use unievent_profile::{genx320, resolve, resolve_with};
/// let text = r#"
/// schema_version = 1
/// [device]
/// backend = "genx320"
/// [[pipeline]]
/// stage = "mask"
/// file = "hot-pixels"
/// "#;
/// let requested = resolve_with(text, &genx320(), &|name| {
///     (name == "hot-pixels").then(|| vec![1, 0, 0, 0])
/// }).unwrap();
/// // The recorded digest lets this form resolve without reopening the mask.
/// assert_eq!(resolve(&requested.to_toml(), &genx320()).unwrap(), requested);
/// ```
pub fn resolve_with(text: &str, dev: &Device, masks: &dyn Fn(&str) -> Option<Vec<u8>>) -> Result<Resolved, Error> {
    let mut doc: Table = toml::from_str(text).map_err(|e: toml::de::Error| Error::Parse(e.message().to_string()))?;
    match doc.remove("schema_version") {
        Some(Toml::Integer(SCHEMA_VERSION)) => {}
        Some(v) => return Err(Error::Schema { found: v.to_string() }),
        None => return Err(Error::Missing { key: "schema_version".into() }),
    }
    let name = match doc.remove("name") {
        None => String::new(),
        Some(Toml::String(s)) => s,
        Some(_) => return Err(Error::Type { key: "name".into(), expected: "text" }),
    };
    let mut device = section(&mut doc, "device")?.ok_or(Error::Missing { key: "device.backend".into() })?;
    match device.remove("backend") {
        Some(Toml::String(b)) if b == dev.backend => {}
        Some(Toml::String(b)) => return Err(Error::Backend { requested: b, device: dev.backend }),
        Some(_) => return Err(Error::Type { key: "device.backend".into(), expected: "text" }),
        None => return Err(Error::Missing { key: "device.backend".into() }),
    }
    if let Some(k) = device.keys().next() {
        return Err(Error::Absent { key: format!("device.{k}") });
    }
    let provenance = section(&mut doc, "provenance")?;
    let pipeline = match doc.remove("pipeline") {
        None => Vec::new(),
        Some(Toml::Array(a)) => a,
        Some(_) => return Err(Error::Type { key: "pipeline".into(), expected: "array of tables" }),
    };

    // Explicit settings; the sensor preset by name and optional version.
    let (mut explicit, mut preset) = (BTreeMap::new(), (None, None));
    for (sec, body) in doc {
        let Toml::Table(body) = body else { return Err(Error::Absent { key: sec }) };
        for (k, v) in body {
            let key = format!("{sec}.{k}");
            match (key.as_str(), v) {
                ("sensor.preset", Toml::String(p)) => preset.0 = Some(p),
                ("sensor.preset_version", Toml::Integer(n)) => preset.1 = Some(n),
                ("sensor.preset", _) => return Err(Error::Type { key, expected: "text" }),
                ("sensor.preset_version", _) => return Err(Error::Type { key, expected: "integer" }),
                (_, v) => {
                    let spec = dev.settings.iter().find(|s| s.key == key).ok_or(Error::Absent { key: key.clone() })?;
                    explicit.insert(key.clone(), typed(spec, &key, &v, masks)?);
                }
            }
        }
    }
    let preset = match preset {
        (None, None) => None,
        (None, Some(_)) => return Err(Error::Missing { key: "sensor.preset".into() }),
        (Some(name), Some(v)) if u32::try_from(v).is_err() => return Err(Error::PresetVersion { name, version: v }),
        // A canonical file: every value is explicit and its provenance names the source.
        (Some(name), Some(v)) if provenance.is_some() => Some((PresetRef { name, version: v as u32, source: String::new() }, Vec::new())),
        (Some(name), version) => {
            let mut all = dev.presets.iter().filter(|p| p.name == name);
            let p = match version {
                None => all.max_by_key(|p| p.version),
                Some(v) => all.find(|p| p.version as i64 == v),
            };
            let p = match (p, version) {
                (Some(p), _) => p,
                (None, Some(v)) if dev.presets.iter().any(|p| p.name == name) => return Err(Error::PresetVersion { name, version: v }),
                (None, _) => return Err(Error::Preset { name }),
            };
            if let Some((k, _)) = p.values.iter().find(|(k, _)| !dev.settings.iter().any(|s| s.key == *k)) {
                return Err(Error::Absent { key: k.to_string() });
            }
            Some((PresetRef { name: name.clone(), version: p.version, source: p.source.into() }, p.values.clone()))
        }
    };

    let mut settings = Vec::new();
    for s in &dev.settings {
        let from_preset = preset.as_ref().and_then(|(_, vs)| vs.iter().find(|(k, _)| *k == s.key)).map(|(_, v)| v);
        let (value, origin) = match (explicit.remove(s.key), from_preset) {
            (Some(v), _) => (v, Origin::Profile),
            (None, Some(v)) => (typed(s, s.key, &toml_value(v), masks)?, Origin::Preset),
            (None, None) => (typed(s, s.key, &toml_value(&s.default), masks)?, Origin::Default),
        };
        settings.push(checked(s, s.key, value, origin, masks)?);
    }
    for &(low, high) in &dev.ordered {
        let int = |k: &str| match settings.iter().find(|p| p.key == k).map(|p| &p.value) {
            Some(Value::Int(i)) => Some(*i),
            _ => None,
        };
        if let (Some(l), Some(h)) = (int(low), int(high)) {
            if l > h {
                return Err(Error::Order { low: low.into(), high: high.into() });
            }
        }
    }

    let mut stages = Vec::new();
    for (i, st) in pipeline.into_iter().enumerate() {
        let Toml::Table(mut st) = st else { return Err(Error::Type { key: format!("pipeline.{i}"), expected: "table" }) };
        let name = match st.remove("stage") {
            Some(Toml::String(s)) => s,
            Some(_) => return Err(Error::Type { key: format!("pipeline.{i}.stage"), expected: "text" }),
            None => return Err(Error::Missing { key: format!("pipeline.{i}.stage") }),
        };
        let spec = dev.stages.iter().find(|s| s.name == name).ok_or(Error::Absent { key: format!("pipeline.{name}") })?;
        let mut given = BTreeMap::new();
        for (k, v) in st {
            let key = format!("pipeline.{name}.{k}");
            let p = spec.params.iter().find(|p| p.key == k).ok_or(Error::Absent { key: key.clone() })?;
            given.insert(k, typed(p, &key, &v, masks)?);
        }
        let mut params = Vec::new();
        for p in &spec.params {
            let key = format!("pipeline.{name}.{}", p.key);
            params.push(match given.remove(p.key) {
                Some(value) => checked(p, &key, value, Origin::Profile, masks)?,
                None => checked(p, &key, typed(p, &key, &toml_value(&p.default), masks)?, Origin::Default, masks)?,
            });
        }
        stages.push(Stage { name, params });
    }
    let rank = |s: &Stage| STAGE_ORDER.iter().position(|n| *n == s.name);
    if let Some(w) = stages.windows(2).find(|w| rank(&w[0]) >= rank(&w[1])) {
        return Err(Error::StageOrder { stage: w[1].name.clone() });
    }

    let mut r = Resolved {
        name,
        backend: dev.backend.into(),
        defaults_version: dev.defaults_version,
        preset: preset.map(|(p, _)| p),
        settings,
        pipeline: stages,
        ceilings: dev.ceilings.clone(),
    };
    if let Some(prov) = provenance {
        r.restore(prov)?;
    }
    r.filter_chain(dev.geometry)?;
    Ok(r)
}

fn section(doc: &mut Table, name: &str) -> Result<Option<Table>, Error> {
    match doc.remove(name) {
        None => Ok(None),
        Some(Toml::Table(t)) => Ok(Some(t)),
        Some(_) => Err(Error::Type { key: name.into(), expected: "table" }),
    }
}

/// A typed value as a parameter, refused if its range is unverified and it is not the default.
fn checked(spec: &Spec, key: &str, value: Value, origin: Origin, masks: &dyn Fn(&str) -> Option<Vec<u8>>) -> Result<Param, Error> {
    if !spec.verified && value != typed(spec, key, &toml_value(&spec.default), masks)? {
        return Err(Error::Unverified { key: key.into() });
    }
    Ok(Param { key: spec.key.into(), value, origin })
}

fn typed(spec: &Spec, key: &str, v: &Toml, masks: &dyn Fn(&str) -> Option<Vec<u8>>) -> Result<Value, Error> {
    let ty = |expected| Error::Type { key: key.into(), expected };
    match (spec.kind, v) {
        (Kind::Bool, Toml::Boolean(b)) => Ok(Value::Bool(*b)),
        (Kind::Bool, _) => Err(ty("bool")),
        (Kind::Int { min, max, .. }, Toml::Integer(i)) if (min..=max).contains(i) => Ok(Value::Int(*i)),
        (Kind::Int { min, max, .. }, Toml::Integer(i)) => Err(Error::Range { key: key.into(), value: *i, min, max }),
        (Kind::Int { .. }, _) => Err(ty("integer")),
        (Kind::Choice(c), Toml::String(s)) if c.contains(&s.as_str()) => Ok(Value::Text(s.clone())),
        (Kind::Choice(c), Toml::String(s)) => Err(Error::Choice { key: key.into(), value: s.clone(), choices: c }),
        (Kind::Text, Toml::String(s)) => Ok(Value::Text(s.clone())),
        (Kind::Resource { dir }, Toml::String(s)) => {
            let full = if s.starts_with('/') { s.clone() } else { format!("{dir}/{s}") };
            let parts: Vec<&str> = full.split('/').filter(|c| !c.is_empty() && *c != ".").collect();
            if s.is_empty() || parts.is_empty() || parts.contains(&"..") {
                return Err(ty("a device name or path, without `..`"));
            }
            let path = format!("/{}", parts.join("/"));
            let name = path.strip_prefix(dir).and_then(|n| n.strip_prefix('/')).filter(|n| !n.is_empty() && !n.contains('/'));
            Ok(Value::Text(name.map_or(path.clone(), String::from)))
        }
        (Kind::Mask { optional: true }, Toml::String(name)) if name.is_empty() => Ok(Value::Mask { name: String::new(), sha256: None }),
        (Kind::Mask { .. }, Toml::String(name)) if name.is_empty() => Err(Error::Missing { key: key.into() }),
        (Kind::Mask { .. }, Toml::String(name)) => match masks(name) {
            Some(bytes) => Ok(Value::Mask { name: name.clone(), sha256: Some(Sha256::digest(bytes).into()) }),
            None => Err(Error::MaskUnbound { key: key.into(), name: name.clone() }),
        },
        (Kind::Mask { .. }, Toml::Table(t)) => {
            // A recorded mask names its file: the empty name is only the optional string form.
            let name = t.get("name").filter(|n| n.as_str() != Some(""));
            let (Some(Toml::String(name)), Some(Some(sha256)), 2) = (name, t.get("sha256").and_then(Toml::as_str).map(unhex), t.len()) else {
                return Err(ty("a mask name, or { name, sha256 } with 64 hex digits"));
            };
            match masks(name) {
                Some(bytes) if <[u8; 32]>::from(Sha256::digest(&bytes)) != sha256 => Err(Error::MaskDigest { key: key.into(), name: name.clone() }),
                _ => Ok(Value::Mask { name: name.clone(), sha256: Some(sha256) }),
            }
        }
        (Kind::Mask { .. }, _) => Err(ty("a mask name, or { name, sha256 } with 64 hex digits")),
        (Kind::Choice(_) | Kind::Text | Kind::Resource { .. }, _) => Err(ty("text")),
    }
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|b| format!("{b:02x}")).collect()
}

fn unhex(s: &str) -> Option<[u8; 32]> {
    let b = s.as_bytes();
    if b.len() != 64 || !b.iter().all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(c)) {
        return None;
    }
    let mut out = [0u8; 32];
    for (i, o) in out.iter_mut().enumerate() {
        *o = u8::from_str_radix(&s[2 * i..2 * i + 2], 16).ok()?;
    }
    Some(out)
}

fn toml_value(v: &Value) -> Toml {
    match v {
        Value::Bool(b) => Toml::Boolean(*b),
        Value::Int(i) => Toml::Integer(*i),
        Value::Text(s) => Toml::String(s.clone()),
        Value::Mask { name, sha256: None } => Toml::String(name.clone()),
        Value::Mask { name, sha256: Some(d) } => {
            Toml::Table(Table::from_iter([("name".to_string(), Toml::String(name.clone())), ("sha256".to_string(), Toml::String(hex(d)))]))
        }
    }
}

fn origin_name(o: Origin) -> &'static str {
    match o {
        Origin::Default => "default",
        Origin::Preset => "preset",
        Origin::Profile => "profile",
    }
}

impl Resolved {
    /// Borrow the profile name; empty when no `name` was supplied. Names are excluded from the hash.
    pub fn name(&self) -> &str {
        &self.name
    }
    /// Borrow the case-sensitive backend identifier matched during resolution.
    pub fn backend(&self) -> &str {
        &self.backend
    }
    /// Return the table revision, or the `u32` revision restored from canonical provenance; it is excluded from the hash.
    pub fn defaults_version(&self) -> u32 {
        self.defaults_version
    }
    /// Borrow the selected or restored preset reference, or `None` when no preset was named.
    pub fn preset(&self) -> Option<&PresetRef> {
        self.preset.as_ref()
    }
    /// Borrow every resolved device setting in table order, including values supplied by defaults.
    pub fn settings(&self) -> &[Param] {
        &self.settings
    }
    /// Borrow enabled stages in profile order; an omitted pipeline yields an empty slice.
    pub fn pipeline(&self) -> &[Stage] {
        &self.pipeline
    }
    /// Borrow recorder ceilings copied from the table used for this resolution. They are outside the hash and canonical text.
    pub fn ceilings(&self) -> &Ceilings {
        &self.ceilings
    }

    /// Resolve the table defaults with an empty name, no preset, and no enabled pipeline stages.
    ///
    /// The device table remains borrowed; the result owns its data. This does not restore an existing profile
    /// or apply settings to a device. A nonempty default mask needs a recorded digest, since no bytes are supplied.
    ///
    /// # Errors
    ///
    /// Returns the same validation errors as [`resolve`], including invalid selected defaults, missing mask
    /// bytes, declared integer orderings, and empty device geometry.
    ///
    /// ```
    /// use unievent_profile::{genx320, Resolved};
    /// let defaults = Resolved::defaults(&genx320()).unwrap();
    /// assert_eq!(defaults.v4l2_heap(), "vidbuf_cached");
    /// assert!(defaults.pipeline().is_empty());
    /// ```
    pub fn defaults(dev: &Device) -> Result<Resolved, Error> {
        resolve(&format!("schema_version = {SCHEMA_VERSION}\n[device]\nbackend = {}\n", Toml::String(dev.backend.into())), dev)
    }

    /// Compute a newly allocated 64-character lowercase SHA-256 configuration identifier.
    ///
    /// The input is length-prefixed and domain-separated as `event_vision_sdk.profile.v1`: backend, setting keys and
    /// typed values in table order, then stage count and stage names/parameters in pipeline order. A mask
    /// contributes its digest, not its filename. Profile names, origins, preset metadata, defaults revision,
    /// geometry, and recorder ceilings are excluded. Every stored parameter contributes, including inactive
    /// BAF-window parameters. This hash is not a signature or a check of the physical device.
    ///
    /// ```
    /// use unievent_profile::{genx320, Resolved};
    /// let requested = Resolved::defaults(&genx320()).unwrap();
    /// let hash = requested.hash();
    /// assert_eq!(hash.len(), 64);
    /// assert!(hash.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)));
    /// ```
    pub fn hash(&self) -> String {
        fn put(h: &mut Sha256, b: &[u8]) {
            h.update((b.len() as u64).to_le_bytes());
            h.update(b);
        }
        fn param(h: &mut Sha256, p: &Param) {
            put(h, p.key.as_bytes());
            match &p.value {
                Value::Bool(b) => put(h, &[0, *b as u8]),
                Value::Int(i) => put(h, &[&[1u8][..], &i.to_le_bytes()].concat()),
                Value::Text(s) => put(h, &[&[2u8][..], s.as_bytes()].concat()),
                Value::Mask { sha256, .. } => put(h, &[&[3u8][..], sha256.as_ref().map_or(&[][..], |d| &d[..])].concat()),
            }
        }
        let mut h = Sha256::new();
        put(&mut h, b"event_vision_sdk.profile.v1");
        put(&mut h, self.backend.as_bytes());
        self.settings.iter().for_each(|p| param(&mut h, p));
        put(&mut h, &(self.pipeline.len() as u64).to_le_bytes());
        for s in &self.pipeline {
            put(&mut h, s.name.as_bytes());
            s.params.iter().for_each(|p| param(&mut h, p));
        }
        hex(&h.finalize())
    }

    /// Borrow the first device-setting value with this exact `section.key`, or `None` for an unknown key. Pipeline parameters are not searched.
    pub fn setting(&self, key: &str) -> Option<&Value> {
        self.settings.iter().find(|p| p.key == key).map(|p| &p.value)
    }

    /// Borrow `transport.v4l2_heap` when its value is text; return `""` if absent or another value kind.
    ///
    /// Resource normalization stores a single child of `/dev/dma_heap` by name and other locations as an
    /// absolute path. The GenX320 default is `vidbuf_cached`. This accessor does not open or validate a heap.
    pub fn v4l2_heap(&self) -> &str {
        match self.setting("transport.v4l2_heap") {
            Some(Value::Text(h)) => h,
            _ => "",
        }
    }

    /// Serialize an owned canonical profile with all values, mask digests, origins, and the configuration hash.
    ///
    /// The text includes the profile/backend names, defaults revision, and selected preset identity/source;
    /// recorder ceilings are omitted. Reloading with a compatible table preserves the recorded values and
    /// provenance despite changed defaults or presets. Current type/range/stage/geometry checks still apply,
    /// changed setting/parameter rows or order can invalidate the hash, and current ceilings replace previous ones.
    /// Unverified rows still restrict values to their current
    /// default. Custom [`Device`] key spelling and row grouping must meet that type's serialization requirements;
    /// keys are emitted without additional validation or escaping.
    ///
    /// ```
    /// use unievent_profile::{genx320, resolve, Resolved};
    /// let device = genx320();
    /// let requested = Resolved::defaults(&device).unwrap();
    /// assert_eq!(resolve(&requested.to_toml(), &device).unwrap(), requested);
    /// ```
    pub fn to_toml(&self) -> String {
        let q = |s: &str| Toml::String(s.into()).to_string();
        let mut out = format!("schema_version = {SCHEMA_VERSION}\nname = {}\n\n[device]\nbackend = {}\n", q(&self.name), q(&self.backend));
        let mut sec = "";
        for p in &self.settings {
            let (s, k) = p.key.split_once('.').unwrap_or(("", &p.key));
            if s != sec {
                out += &format!("\n[{s}]\n");
                if let (Some(pr), "sensor") = (&self.preset, s) {
                    out += &format!("preset = {}\npreset_version = {}\n", q(&pr.name), pr.version);
                }
                sec = s;
            }
            out += &format!("{k} = {}\n", toml_value(&p.value));
        }
        for s in &self.pipeline {
            out += &format!("\n[[pipeline]]\nstage = {}\n", q(&s.name));
            for p in &s.params {
                out += &format!("{} = {}\n", p.key, toml_value(&p.value));
            }
        }
        out += &format!("\n[provenance]\ndefaults_version = {}\n", self.defaults_version);
        if let Some(p) = &self.preset {
            out += &format!("preset_source = {}\n", q(&p.source));
        }
        out += &format!("hash = {}\n\n[provenance.origins]\n", q(&self.hash()));
        for p in &self.settings {
            out += &format!("{} = {}\n", q(&p.key), q(origin_name(p.origin)));
        }
        for (i, s) in self.pipeline.iter().enumerate() {
            for p in &s.params {
                out += &format!("{} = {}\n", q(&format!("pipeline.{i}.{}", p.key)), q(origin_name(p.origin)));
            }
        }
        out
    }

    /// Takes the provenance a canonical file records instead of the one this resolution derived, after checking its
    /// hash against the values.
    fn restore(&mut self, mut prov: Table) -> Result<(), Error> {
        let int = |v: Option<Toml>, key: &str| match v {
            Some(Toml::Integer(i)) => Ok(i),
            Some(_) => Err(Error::Type { key: key.into(), expected: "integer" }),
            None => Err(Error::Missing { key: key.into() }),
        };
        let text = |v: Option<Toml>, key: &str| match v {
            Some(Toml::String(s)) => Ok(s),
            Some(_) => Err(Error::Type { key: key.into(), expected: "text" }),
            None => Err(Error::Missing { key: key.into() }),
        };
        let v = int(prov.remove("defaults_version"), "provenance.defaults_version")?;
        let max = u32::MAX as i64;
        self.defaults_version = u32::try_from(v).map_err(|_| Error::Range { key: "provenance.defaults_version".into(), value: v, min: 0, max })?;
        if let Some(p) = &mut self.preset {
            p.source = text(prov.remove("preset_source"), "provenance.preset_source")?;
        }
        let recorded = text(prov.remove("hash"), "provenance.hash")?;
        let origins = match prov.remove("origins") {
            Some(Toml::Table(t)) => t,
            _ => return Err(Error::Missing { key: "provenance.origins".into() }),
        };
        if let Some(k) = prov.keys().next() {
            return Err(Error::Absent { key: format!("provenance.{k}") });
        }
        let pipeline_keys = self.pipeline.iter().enumerate().flat_map(|(i, s)| s.params.iter().map(move |p| format!("pipeline.{i}.{}", p.key)));
        let keys: Vec<String> = self.settings.iter().map(|p| p.key.clone()).chain(pipeline_keys).collect();
        let params = self.settings.iter_mut().chain(self.pipeline.iter_mut().flat_map(|s| s.params.iter_mut()));
        for (key, p) in keys.iter().zip(params) {
            let o = text(origins.get(key).cloned(), &format!("provenance.origins.{key}"))?;
            p.origin = match o.as_str() {
                "default" => Origin::Default,
                "preset" => Origin::Preset,
                "profile" => Origin::Profile,
                _ => return Err(Error::Choice { key: format!("provenance.origins.{key}"), value: o, choices: &["default", "preset", "profile"] }),
            };
        }
        let computed = self.hash();
        if recorded != computed {
            return Err(Error::Hash { recorded, computed });
        }
        Ok(())
    }

    /// Build an owned software-filter description for sensor `(width, height)` in pixels.
    ///
    /// Without a `roi` stage the ROI is the full supplied geometry. Each dimension must be positive and
    /// `x + width <= geometry.0`, `y + height <= geometry.1`. The geometry may differ from the resolution
    /// table; bounds are checked again. Mask names/digests are copied without loading bytes. The BAF is
    /// checked at `u32` ticks with profile time values interpreted as microseconds; fixed `dt = 0` is allowed.
    /// The widest window is `2^30 - 1` microseconds. Cross support is `1..=4`, block support `1..=8`;
    /// adaptive period and `k` must be positive, history `1..=16`, and `dt_min <= dt_max`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Missing`], [`Error::Type`], [`Error::Range`], or [`Error::Choice`] when required
    /// parameters cannot be converted; [`Error::Absent`] for an unsupported stage; [`Error::RoiOutside`]
    /// for an empty/out-of-bounds ROI; and [`Error::Filter`] when BAF validation fails. It does not check
    /// mask-format, mask-buffer length, state-buffer size, or construct a running filter.
    ///
    /// ```
    /// use unievent_profile::{genx320, resolve};
    /// let text = "schema_version = 1\n[device]\nbackend = \"genx320\"\n[[pipeline]]\nstage = \"baf\"";
    /// let requested = resolve(text, &genx320()).unwrap();
    /// let chain = requested.filter_chain((320, 320)).unwrap();
    /// assert_eq!((chain.roi.width, chain.roi.height), (320, 320));
    /// assert!(chain.baf.is_some());
    /// ```
    pub fn filter_chain(&self, geometry: (u16, u16)) -> Result<Chain, Error> {
        let mut roi = Roi { x: 0, y: 0, width: geometry.0, height: geometry.1 };
        let (mut mask, mut baf) = (None, None);
        let (u8_, u16_, u32_) = (u8::MAX as i64, u16::MAX as i64, u32::MAX as i64);
        for s in &self.pipeline {
            let get = |k: &str| (s.params.iter().find(|p| p.key == k).map(|p| &p.value), format!("pipeline.{}.{k}", s.name));
            let int = |k: &str, max: i64| match get(k) {
                (Some(Value::Int(i)), _) if (0..=max).contains(i) => Ok(*i),
                (Some(Value::Int(i)), key) => Err(Error::Range { key, value: *i, min: 0, max }),
                (_, key) => Err(Error::Missing { key }),
            };
            let text = |k: &str, choices: &'static [&'static str]| match get(k) {
                (Some(Value::Text(t)), _) if choices.contains(&t.as_str()) => Ok(t.clone()),
                (Some(Value::Text(t)), key) => Err(Error::Choice { key, value: t.clone(), choices }),
                (_, key) => Err(Error::Missing { key }),
            };
            match s.name.as_str() {
                "roi" => {
                    let (x, y) = (int("x", u16_)? as u16, int("y", u16_)? as u16);
                    roi = Roi { x, y, width: int("width", u16_)? as u16, height: int("height", u16_)? as u16 };
                }
                "mask" => {
                    mask = match get("file") {
                        (Some(Value::Mask { name, sha256: Some(d) }), _) => Some((name.clone(), *d)),
                        // Resolution admits an empty mask only where the table declares it optional.
                        (Some(Value::Mask { name, sha256: None }), _) if name.is_empty() => None,
                        (Some(_), key) => return Err(Error::Type { key, expected: "mask" }),
                        (None, key) => return Err(Error::Missing { key }),
                    }
                }
                "baf" => {
                    let window = match text("window", &["fixed", "adaptive"])?.as_str() {
                        "fixed" => Window::Fixed { dt: int("dt_us", u32_)? as u32 },
                        _ => Window::Adaptive(Adaptive {
                            period: int("period_us", u32_)? as u32,
                            history: int("history", u8_)? as u8,
                            k: int("k_us", u32_)? as u32,
                            dt_min: int("dt_min_us", u32_)? as u32,
                            dt_max: int("dt_max_us", u32_)? as u32,
                        }),
                    };
                    let cross = text("neighbourhood", &["cross", "block"])? == "cross";
                    let neighbourhood = if cross { Neighbourhood::Cross } else { Neighbourhood::Block };
                    baf = Some(Baf { neighbourhood, min_support: int("min_support", u8_)? as u8, window });
                }
                other => return Err(Error::Absent { key: format!("pipeline.{other}") }),
            }
        }
        let inside = |o: u16, n: u16, g: u16| n > 0 && o as u32 + n as u32 <= g as u32;
        if !inside(roi.x, roi.width, geometry.0) || !inside(roi.y, roi.height, geometry.1) {
            return Err(Error::RoiOutside { roi, geometry });
        }
        if let Some(b) = &baf {
            b.check::<u32>().map_err(Error::Filter)?;
        }
        Ok(Chain { roi, mask, baf })
    }
}

/// Caller-supplied effective state for a setting. Observations are not range-checked against the request table.
#[derive(Clone, Debug, PartialEq)]
pub enum Observed {
    /// Owned value reported by the caller; it may differ in type or range from the requested value.
    Value(Value),
    /// No observation: confirmation was not declared, the key was absent from the table, or the reader returned `None`.
    Unconfirmed,
}

/// One requested device setting and its caller-supplied observation; pipeline parameters are not observed.
#[derive(Clone, Debug, PartialEq)]
pub struct Effective {
    /// Device setting key, in the requested configuration order.
    pub key: String,
    /// Owned copy of the requested value, with the original setting unit.
    pub requested: Value,
    /// Observed value without type/range validation, or an explicit unconfirmed state.
    pub observed: Observed,
}

/// A fixed owned request with caller-supplied observations for each device setting.
///
/// Use [`Session::new`] to collect observations and [`Session::parse`] to restore a saved record. No device
/// access or application is built in. The request cannot be replaced through public fields; a different
/// request needs another session. Observations do not cover pipeline parameters and are not authenticated.
///
/// ```
/// use unievent_profile::{genx320, Resolved, Session};
/// let device = genx320();
/// let requested = Resolved::defaults(&device).unwrap();
/// let session = Session::new(requested.clone(), &device, |key| requested.setting(key).cloned());
/// assert_eq!(session.disagreements().count(), 0);
/// assert_eq!(Session::parse(&session.to_toml(), &device).unwrap(), session);
/// ```
///
/// ```compile_fail
/// fn replace(s: &mut unievent_profile::Session, r: unievent_profile::Resolved) {
///     s.requested = r;
/// }
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct Session {
    requested: Resolved,
    effective: Vec<Effective>,
}

impl Session {
    /// Consume a request and collect effective values synchronously in requested-setting order.
    ///
    /// `read` is called once for each key the supplied table declares [`Confirm::Readback`] or
    /// [`Confirm::EffectProbe`]. Missing keys and [`Confirm::Unconfirmed`] skip the callback. A returned
    /// `None` becomes [`Observed::Unconfirmed`]; `Some` is stored without type/range checks. This constructor
    /// does not check that `dev` matches the request's backend or original table. The device table and
    /// callback are not retained; blocking behavior is entirely determined by `read`.
    ///
    /// # Panics
    ///
    /// A panic in `read` propagates to the caller.
    ///
    /// ```
    /// use unievent_profile::{genx320, Resolved, Session, Value};
    /// let device = genx320();
    /// let requested = Resolved::defaults(&device).unwrap();
    /// let session = Session::new(requested, &device, |key| {
    ///     (key == "sensor.stc_ms").then_some(Value::Int(11))
    /// });
    /// assert_eq!(session.disagreements().next().unwrap().key, "sensor.stc_ms");
    /// ```
    pub fn new(requested: Resolved, dev: &Device, read: impl Fn(&str) -> Option<Value>) -> Session {
        let effective = requested
            .settings
            .iter()
            .map(|p| {
                let observed = confirms(dev, &p.key).then(|| read(&p.key)).flatten().map_or(Observed::Unconfirmed, Observed::Value);
                Effective { key: p.key.clone(), requested: p.value.clone(), observed }
            })
            .collect();
        Session { requested, effective }
    }

    /// Borrow the fixed requested configuration owned by this session.
    pub fn requested(&self) -> &Resolved {
        &self.requested
    }

    /// Borrow observations in requested-setting order, including unconfirmed settings; pipeline parameters are absent.
    pub fn effective(&self) -> &[Effective] {
        &self.effective
    }

    /// Iterate borrowed observations unequal to their requests, in requested order. Unconfirmed entries are excluded; no tolerance or unit conversion is applied.
    pub fn disagreements(&self) -> impl Iterator<Item = &Effective> {
        self.effective.iter().filter(|e| matches!(&e.observed, Observed::Value(v) if *v != e.requested))
    }

    fn unconfirmed(&self) -> impl Iterator<Item = &Effective> {
        self.effective.iter().filter(|e| e.observed == Observed::Unconfirmed)
    }

    /// Serialize canonical requested TOML followed by effective observations and ordered key lists.
    ///
    /// `effective.unconfirmed` lists entries without values; `effective.disagree` lists unequal values;
    /// `effective.values` records each observation under its full setting key. Evidence is outside the
    /// request's hash. For a custom confirmable mask, a digest-bearing [`Value::Mask`] serializes as a table,
    /// but [`Session::parse`] accepts only scalar observations and cannot read that table back.
    pub fn to_toml(&self) -> String {
        let q = |s: &str| Toml::String(s.into()).to_string();
        let keys = |it: &mut dyn Iterator<Item = &Effective>| it.map(|e| q(&e.key)).collect::<Vec<_>>().join(", ");
        let mut out = self.requested.to_toml();
        out += &format!(
            "\n[effective]\nunconfirmed = [{}]\ndisagree = [{}]\n\n[effective.values]\n",
            keys(&mut self.unconfirmed()),
            keys(&mut self.disagreements())
        );
        for e in &self.effective {
            if let Observed::Value(v) = &e.observed {
                out += &format!("{} = {}\n", q(&e.key), toml_value(v));
            }
        }
        out
    }

    /// Restore a saved session without reading a device or loading mask files.
    ///
    /// The requested portion is validated by [`resolve`] against the current table. Effective observations
    /// must name settings the table declares confirmable. Boolean, integer, and string observations are
    /// accepted without checking the setting's kind/range; mask tables are not accepted. Missing values
    /// become unconfirmed. The `disagree` and `unconfirmed` arrays must exactly match computed keys in
    /// requested-setting order, including order and multiplicity. The result owns all retained data.
    ///
    /// # Errors
    ///
    /// Returns [`resolve`]'s errors for the request, [`Error::Parse`] for invalid TOML, [`Error::Missing`]
    /// or [`Error::Type`] for missing/malformed effective fields, [`Error::Absent`] for extra effective
    /// fields, and [`Error::Evidence`] for an unknown/unconfirmable value or an inconsistent key list.
    ///
    /// ```
    /// use unievent_profile::{genx320, Observed, Resolved, Session};
    /// let device = genx320();
    /// let original = Session::new(Resolved::defaults(&device).unwrap(), &device, |_| None);
    /// let restored = Session::parse(&original.to_toml(), &device).unwrap();
    /// assert!(restored.effective().iter().all(|e| e.observed == Observed::Unconfirmed));
    /// assert_eq!(restored, original);
    /// ```
    pub fn parse(text: &str, dev: &Device) -> Result<Session, Error> {
        let mut doc: Table = toml::from_str(text).map_err(|e: toml::de::Error| Error::Parse(e.message().to_string()))?;
        let mut eff = section(&mut doc, "effective")?.ok_or(Error::Missing { key: "effective".into() })?;
        let values = match eff.remove("values") {
            Some(Toml::Table(t)) => t,
            _ => return Err(Error::Missing { key: "effective.values".into() }),
        };
        let mut list = |k: &str| match eff.remove(k) {
            Some(Toml::Array(a)) => a.into_iter().map(|v| v.as_str().map(String::from)).collect::<Option<Vec<_>>>().ok_or(Error::Type { key: format!("effective.{k}"), expected: "array of text" }),
            Some(_) => Err(Error::Type { key: format!("effective.{k}"), expected: "array of text" }),
            None => Err(Error::Missing { key: format!("effective.{k}") }),
        };
        let (unconfirmed, disagree) = (list("unconfirmed")?, list("disagree")?);
        if let Some(k) = eff.keys().next() {
            return Err(Error::Absent { key: format!("effective.{k}") });
        }
        let requested = resolve(&toml::to_string(&doc).map_err(|e| Error::Parse(e.to_string()))?, dev)?;
        if let Some(k) = values.keys().find(|k| !requested.settings.iter().any(|p| &p.key == *k) || !confirms(dev, k)) {
            return Err(Error::Evidence { key: format!("effective.values.{k}") });
        }
        let effective = requested
            .settings
            .iter()
            .map(|p| {
                let observed = match values.get(&p.key) {
                    Some(Toml::Boolean(b)) => Observed::Value(Value::Bool(*b)),
                    Some(Toml::Integer(i)) => Observed::Value(Value::Int(*i)),
                    Some(Toml::String(s)) => Observed::Value(Value::Text(s.clone())),
                    Some(_) => return Err(Error::Type { key: format!("effective.values.{}", p.key), expected: "bool, integer or text" }),
                    None => Observed::Unconfirmed,
                };
                Ok(Effective { key: p.key.clone(), requested: p.value.clone(), observed })
            })
            .collect::<Result<_, Error>>()?;
        let s = Session { requested, effective };
        let keys = |it: &mut dyn Iterator<Item = &Effective>| it.map(|e| e.key.clone()).collect::<Vec<_>>();
        if keys(&mut s.disagreements()) != disagree {
            return Err(Error::Evidence { key: "effective.disagree".into() });
        }
        if keys(&mut s.unconfirmed()) != unconfirmed {
            return Err(Error::Evidence { key: "effective.unconfirmed".into() });
        }
        Ok(s)
    }
}

/// Whether the device reads `key` back (its table row does not say [`Confirm::Unconfirmed`]).
fn confirms(dev: &Device, key: &str) -> bool {
    dev.settings.iter().any(|s| s.key == key && s.confirm != Confirm::Unconfirmed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn typed_errors() {
        let dev = genx320();
        let r = |body: &str| resolve(&format!("schema_version = 1\n[device]\nbackend = \"genx320\"\n{body}"), &dev).err();
        let k = |s: &str| s.to_string();
        assert_eq!(r("[sensor]\nstc_ms = 101"), Some(Error::Range { key: k("sensor.stc_ms"), value: 101, min: 1, max: 100 }));
        assert_eq!(r("[sensor]\nafk = 1"), Some(Error::Type { key: k("sensor.afk"), expected: "bool" }));
        assert!(matches!(r("[sensor]\nstc = \"cut\""), Some(Error::Choice { .. })));
        assert_eq!(r("[sensor]\npreset = \"night\""), Some(Error::Preset { name: k("night") }));
        assert_eq!(r("[sensor]\npreset = \"far\"\npreset_version = 9"), Some(Error::PresetVersion { name: k("far"), version: 9 }));
        assert_eq!(r("[[pipeline]]\nstage = \"baf\"\nhistory = 17"), Some(Error::Range { key: k("pipeline.baf.history"), value: 17, min: 1, max: 16 }));
        assert_eq!(resolve("schema_version = 2\n[device]\nbackend = \"genx320\"", &dev).err(), Some(Error::Schema { found: k("2") }));
        assert_eq!(resolve("schema_version = 1\n[device]\nbackend = \"dvxplorer\"", &dev).err(), Some(Error::Backend { requested: k("dvxplorer"), device: "genx320" }));
        assert_eq!(resolve("schema_version = 1\n[device]\nbackend = \"genx320\"\ndriver = \"v2\"", &dev).err(), Some(Error::Absent { key: k("device.driver") }));
    }
}


impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Parse(reason) => write!(f, "profile syntax: {reason}"),
            Self::Missing { key } => write!(f, "missing profile field {key}"),
            Self::Schema { found } => write!(f, "unsupported profile schema version {found}; expected {SCHEMA_VERSION}"),
            Self::Backend { requested, device } => write!(f, "profile backend {requested} differs from device {device}"),
            Self::Absent { key } => write!(f, "unknown profile field or stage {key}"),
            Self::Type { key, expected } => write!(f, "profile field {key} requires {expected}"),
            Self::Range { key, value, min, max } => write!(f, "profile field {key} value {value} is outside {min}..={max}"),
            Self::Choice { key, value, choices } => write!(f, "profile field {key} value {value} is not one of {choices:?}"),
            Self::Preset { name } => write!(f, "unknown profile preset {name}"),
            Self::PresetVersion { name, version } => write!(f, "unsupported profile preset {name} version {version}"),
            Self::StageOrder { stage } => write!(f, "profile stage {stage} is repeated or out of order"),
            Self::Hash { recorded, computed } => write!(f, "profile hash mismatch: recorded {recorded}, computed {computed}"),
            Self::Unverified { key } => write!(f, "profile field {key} has no verified value"),
            Self::Order { low, high } => write!(f, "profile field {low} exceeds {high}"),
            Self::MaskUnbound { key, name } => write!(f, "profile mask {name} at {key} has no bound digest"),
            Self::MaskDigest { key, name } => write!(f, "profile mask {name} at {key} has a different digest"),
            Self::RoiOutside { roi, geometry } => write!(f, "profile ROI {roi:?} is outside geometry {geometry:?}"),
            Self::Filter(e) => write!(f, "profile filter: {e}"),
            Self::Evidence { key } => write!(f, "profile evidence disagrees at {key}"),
        }
    }
}
impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self { Self::Filter(e) => Some(e), _ => None }
    }
}
