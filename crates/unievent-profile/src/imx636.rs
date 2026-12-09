//! IMX636 (IDS uEye EVS over USB) profile-table data: bias offsets from the firmware's own values, the on-sensor
//! blocks, the camera's batching period and the hot-pixel mask. `unievent-backend-imx636` `control` applies them.

use crate::{Apply, Ceiling, Ceilings, Confirm, Device, Kind, Preset, Spec, Value};

const BIAS_SRC: &str = "offset from the bias the camera reports at boot; range: OpenEB 9003b54 hal_psee_plugins/include/devices/imx636/imx636_bias_settings.h, as Prophesee docs Biases list them";
const STC_SRC: &str = "OpenEB 9003b54 src/devices/common/event_trail_filter.cpp (gen41 threshold table, 1-100 ms); drops events on the sensor";
const AFK_SRC: &str = "OpenEB 9003b54 src/devices/common/antiflicker_filter.cpp: 50 <= low <= high <= 520 Hz, duty 1-100 %, start and stop 0-7; drops events on the sensor";
const ERC_SRC: &str = "OpenEB 9003b54 src/devices/gen41/gen41_erc.cpp: target events per 200 us reference period = kev/s / 5; drops events on the sensor";
const ROI_SRC: &str = "OpenEB 9003b54 src/devices/gen41/gen41_roi_command.cpp: inverted column and row line masks; pixels outside the rectangle produce no events (drops events on the sensor)";
const BATCH_SRC: &str = "register 0xB028 bits 4-15 in 16 us units; the IDS start-up writes 4 ms; 1 ms kept every event in a still scene (IMX636 noise and latency characterization)";
const LIMIT_RUN: &str = "IMX636 noise and latency characterization: 40.5-47 MB/s leaving the camera, measured with a decode-only probe";

/// Settings of [`imx636`] that, when on, make the sensor drop events before they leave the camera.
pub const IMX636_DROPS_EVENTS: [&str; 5] = ["sensor.mask", "sensor.stc", "sensor.afk", "sensor.erc", "sensor.roi"];

fn spec(key: &'static str, kind: Kind, default: Value, source: &'static str) -> Spec {
    Spec { key, kind, default, apply: Apply::Live, confirm: Confirm::Readback, source, verified: true }
}
fn int(key: &'static str, min: i64, max: i64, unit: &'static str, default: i64, source: &'static str) -> Spec {
    spec(key, Kind::Int { min, max, unit }, Value::Int(default), source)
}
fn flag(key: &'static str, source: &'static str) -> Spec {
    spec(key, Kind::Bool, Value::Bool(false), source)
}

const BIASES: [(&str, i64, i64); 6] = [
    ("sensor.bias_fo", -35, 55),
    ("sensor.bias_hpf", 0, 120),
    ("sensor.bias_diff_on", -85, 140),
    ("sensor.bias_diff", -25, 23),
    ("sensor.bias_diff_off", -35, 190),
    ("sensor.bias_refr", -20, 235),
];

fn offsets(on: i64, off: i64) -> Vec<(&'static str, Value)> {
    vec![("sensor.bias_diff_on", Value::Int(on)), ("sensor.bias_diff_off", Value::Int(off))]
}

/// Return a newly allocated IMX636 parameter table for the 1280 by 720 pixel sensor behind the IDS uEye EVS.
///
/// Biases are offsets from the values the camera reports at boot (0 is the factory setting). Every sensor
/// setting is live and read back. The defaults are the factory settings, batching included (the firmware's 4 ms;
/// 1 ms is the `low_latency` preset). The hot-pixel mask, the STC/trail filter, anti-flicker, the event rate controller
/// and the region of interest drop events on the sensor when on ([`IMX636_DROPS_EVENTS`]); all are off by default.
/// Presets other than `factory` are candidates from a still-scene test, pending a motion test.
///
/// ```
/// use unievent_profile::{imx636, Resolved, Value};
/// let requested = Resolved::defaults(&imx636()).unwrap();
/// assert_eq!(requested.setting("sensor.bias_diff_off"), Some(&Value::Int(0)));
/// assert_eq!(requested.setting("transport.batch_ms"), Some(&Value::Text("4".into())));
/// ```
pub fn imx636() -> Device {
    let mut settings: Vec<Spec> = BIASES.iter().map(|&(k, lo, hi)| int(k, lo, hi, "offset", 0, BIAS_SRC)).collect();
    settings.extend([
        spec("sensor.mask", Kind::Mask { optional: true }, Value::Mask { name: String::new(), sha256: None }, "the sensor's 64 digital mask slots (0x9100), programmed at each camera start; empty = no mask; drops the masked pixels' events on the sensor"),
        spec("sensor.stc", Kind::Choice(&["off", "stc_cut_trail", "stc_keep_trail", "trail"]), Value::Text("off".into()), STC_SRC),
        int("sensor.stc_ms", 1, 100, "ms", 10, STC_SRC),
        flag("sensor.afk", AFK_SRC),
        int("sensor.afk_low_hz", 50, 520, "Hz", 50, AFK_SRC),
        int("sensor.afk_high_hz", 50, 520, "Hz", 520, AFK_SRC),
        int("sensor.afk_duty_pct", 1, 100, "%", 50, AFK_SRC),
        int("sensor.afk_start", 0, 7, "", 6, AFK_SRC),
        int("sensor.afk_stop", 0, 7, "", 4, AFK_SRC),
        spec("sensor.afk_band_stop", Kind::Bool, Value::Bool(true), AFK_SRC),
        flag("sensor.erc", ERC_SRC),
        int("sensor.erc_kev_s", 0, 100_000, "kev/s", 20_000, ERC_SRC),
        flag("sensor.roi", ROI_SRC),
        int("sensor.roi_x", 0, 1279, "px", 0, ROI_SRC),
        int("sensor.roi_y", 0, 719, "px", 0, ROI_SRC),
        int("sensor.roi_width", 1, 1280, "px", 1280, ROI_SRC),
        int("sensor.roi_height", 1, 720, "px", 720, ROI_SRC),
        spec("transport.batch_ms", Kind::Choice(&["1", "2", "4"]), Value::Text("4".into()), BATCH_SRC),
    ]);
    let cand = "candidate from the still-scene characterization; not yet characterized under motion";
    Device {
        backend: "imx636",
        geometry: (1280, 720),
        defaults_version: 1,
        settings,
        ordered: vec![("sensor.afk_low_hz", "sensor.afk_high_hz")],
        presets: vec![
            Preset { name: "factory", version: 2, source: "the camera's own biases, every on-sensor block off, the firmware's 4 ms batching", values: [offsets(0, 0), vec![("transport.batch_ms", Value::Text("4".into()))]].concat() },
            Preset { name: "low_noise", version: 1, source: cand, values: offsets(15, 15) },
            Preset { name: "balanced", version: 1, source: cand, values: offsets(10, 10) },
            Preset { name: "low_latency", version: 2, source: "factory biases and blocks, 1 ms batching: every event kept in a still scene (BATCH_SRC); the flood ceiling at 1 ms was not rerun", values: [offsets(0, 0), vec![("transport.batch_ms", Value::Text("1".into()))]].concat() },
            Preset { name: "clean_view", version: 1, source: "candidate; drops events on the sensor (STC keep 20 ms lost about 20% of a real light signal)",
                values: [offsets(10, 10), vec![("sensor.stc", Value::Text("stc_keep_trail".into())), ("sensor.stc_ms", Value::Int(20))]].concat() },
        ],
        stages: Vec::new(),
        ceilings: Ceilings {
            frame: Ceiling { value: Some(1000), unit: "frames/s", source: "one USB transfer per 1 ms batching period (0.99 ms measured)" },
            byte: Ceiling { value: Some(47_050_000), unit: "bytes/s", source: LIMIT_RUN },
            evidence: Ceiling { value: None, unit: "JSON bytes/s", source: "unverified: not set by this table" },
        },
    }
}
