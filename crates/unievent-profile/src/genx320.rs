//! GenX320 profile-table data for biases, sensor filters, the capture heap, and optional software stages.
//!
//! This module describes accepted values and historical provenance labels; it does not apply settings or confirm
//! hardware state. `unievent-backend-genx320` declares only STC facilities. The `unievent-cli` live profile path
//! selects the heap and does not apply the biases, AFK, ERC, masks, or software pipeline from this table.
//! Source strings in table rows are provenance records, not additional specifications required to use the API.

use crate::{Apply, Ceiling, Ceilings, Confirm, Device, Kind, Preset, Spec, StageSpec, Value};
use unievent_filter_k::Tick;

const BIAS_SRC: &str = "range: server.py BIAS_RANGES_MEASURED (the values the camera's HAL accepted); default: the standard preset";
const STC_SRC: &str = "pi/genx/noise_chain/genx_hw.py stc_enable, after OpenEB 5.1.1 event_trail_filter.cpp: modes, and \
                       thresholds 1-100 ms (STC_TABLE); 10 ms is its default";
const AFK_SRC: &str = "OpenEB 5.1.1 hal_psee_plugins/src/devices/common/antiflicker_filter.cpp: 50 <= low <= high <= \
                       520 Hz (set_frequency_band), 0 < duty <= 100 % (set_duty_cycle; whole percent here), start and \
                       stop thresholds 0-7; defaults: pi/genx/noise_chain/genx_hw.py afk_enable";
const ERC_SRC: &str = "pi/drivers/v2/src/drivers/genx320/genx320_erc.{h,c}: on and off apart from the rate \
                       (genx320_erc_enable); target count <= ERC_TD_EVENT_COUNT_MAX 20000 per ERC_REF_PERIOD_DEFAULT \
                       100 us, so at most 200,000 kev/s, set as rate x 100 us (10 kev/s steps, truncated); default \
                       count 1000 = 10,000 kev/s";
const LIMITS_RUN: &str = "bench measurement: at most 96.0 MB/s of EVT 2.1 (383,696 bytes per 4 ms \
                          frame, 250 frames/s), measured at the sensor's output cap; the ERC rate cap does not lower it \
                          here (bytes per event under the ERC are not measured)";
const BAF_SRC: &str = "pi/genx/noise_chain/evfilt.c ef_baf; defaults: server.py NOISE[\"clean\"], DT_MIN, DT_MAX, DT_K";

fn spec(key: &'static str, kind: Kind, default: Value, apply: Apply, confirm: Confirm, source: &'static str) -> Spec {
    Spec { key, kind, default, apply, confirm, source, verified: true }
}
fn int(key: &'static str, min: i64, max: i64, unit: &'static str, default: i64, apply: Apply, confirm: Confirm, source: &'static str) -> Spec {
    spec(key, Kind::Int { min, max, unit }, Value::Int(default), apply, confirm, source)
}
fn flag(key: &'static str, default: bool, apply: Apply, confirm: Confirm, source: &'static str) -> Spec {
    spec(key, Kind::Bool, Value::Bool(default), apply, confirm, source)
}
fn choice(key: &'static str, c: &'static [&'static str], default: &str, apply: Apply, confirm: Confirm, source: &'static str) -> Spec {
    spec(key, Kind::Choice(c), Value::Text(default.into()), apply, confirm, source)
}
fn mask(key: &'static str, optional: bool, default: &str, source: &'static str) -> Spec {
    spec(key, Kind::Mask { optional }, Value::Mask { name: default.into(), sha256: None }, Apply::Live, Confirm::Unconfirmed, source)
}

fn biases(v: [i64; 6]) -> Vec<(&'static str, Value)> {
    BIASES.iter().zip(v).map(|(b, v)| (b.0, Value::Int(v))).collect()
}

/// Bias, accepted range, in `server.py` `BIAS_ORDER`.
const BIASES: [(&str, i64, i64); 6] = [
    ("sensor.bias_diff", 41, 51),
    ("sensor.bias_diff_on", 24, 78),
    ("sensor.bias_diff_off", 19, 127),
    ("sensor.bias_fo", 19, 50),
    ("sensor.bias_hpf", 0, 127),
    ("sensor.bias_refr", 0, 127),
];
const STANDARD: [i64; 6] = [51, 25, 28, 34, 40, 10];
const FAR: [i64; 6] = [45, 24, 28, 31, 40, 0];

/// Return a newly allocated GenX320 parameter table for a 320 by 320 pixel sensor.
///
/// The backend identifier is `genx320`, defaults version is `1`, all rows are marked verified, and every
/// sensor setting is declared live. Biases, STC, AFK, and ERC are declared readback-capable metadata;
/// the sensor mask, heap, and software stages are unconfirmed. The heap is declared device-restart;
/// ROI parameters are stage-restart and other software parameters live. These declarations do not
/// apply or confirm a value in `unievent-backend-genx320`.
///
/// Sensor settings use these inclusive ranges and defaults. Bias values and AFK thresholds are
/// dimensionless control codes; `kev/s` means thousands of events per second.
///
/// | Key under `sensor` | Range or choices | Default |
/// | --- | --- | --- |
/// | `bias_diff` | 41..=51 | 51 |
/// | `bias_diff_on` | 24..=78 | 25 |
/// | `bias_diff_off` | 19..=127 | 28 |
/// | `bias_fo` | 19..=50 | 34 |
/// | `bias_hpf` | 0..=127 | 40 |
/// | `bias_refr` | 0..=127 | 10 |
/// | `mask` | mask name/digest, or empty for no mask | empty |
/// | `stc` | `off`, `stc_cut_trail`, `stc_keep_trail`, `trail` | `off` |
/// | `stc_ms` | 1..=100 ms | 10 ms |
/// | `afk` | boolean | false |
/// | `afk_low_hz`, `afk_high_hz` | 50..=520 Hz, low <= high | 50 Hz, 520 Hz |
/// | `afk_duty_pct` | 1..=100 whole percent | 50 |
/// | `afk_start`, `afk_stop` | 0..=7 | 6, 4 |
/// | `afk_band_stop` | boolean | true |
/// | `erc` | boolean | false |
/// | `erc_kev_s` | 0..=200,000 kev/s | 10,000 kev/s |
///
/// The table accepts every integer ERC rate in that range; its historical source describes a device
/// conversion truncated to 10 kev/s steps, which resolution does not perform. Off switches do not skip
/// validation of their associated numeric settings. `transport.v4l2_heap` defaults to `vidbuf_cached`
/// under `/dev/dma_heap`; lexical path rules are [`Kind::Resource`]'s and do not test device existence.
///
/// Presets `standard` and `far`, both version `1`, override the six biases in the order shown above:
/// `[51, 25, 28, 34, 40, 10]` and `[45, 24, 28, 31, 40, 0]`. They do not enable pipeline stages.
/// The pipeline is empty by default. Optional stages must occur in `roi`, `mask`, `baf` order, each at most once:
///
/// | Stage parameter | Inclusive range or choices | Default |
/// | --- | --- | --- |
/// | `roi.x`, `roi.y` | 0..=319 pixels | 0, 0 |
/// | `roi.width`, `roi.height` | 1..=320 pixels; rectangle must fit sensor | 320, 320 |
/// | `mask.file` | nonempty mask name, or recorded name/digest | `hot_gt50` |
/// | `baf.neighbourhood` | `cross`, `block` | `block` |
/// | `baf.min_support` | 1..=4 for cross, 1..=8 for block | 1 |
/// | `baf.window` | `fixed`, `adaptive` | `adaptive` |
/// | `baf.dt_us` | 0..=1,073,741,823 microseconds | 50,000 |
/// | `baf.period_us` | 1..=4,294,967,295 microseconds | 1,000,000 |
/// | `baf.history` | 1..=16 closed windows | 10 |
/// | `baf.k_us` | 1..=4,294,967,295 microseconds | 50,000 |
/// | `baf.dt_min_us`, `baf.dt_max_us` | 0..=1,073,741,823 microseconds; min <= max for adaptive | 5,000, 50,000 |
///
/// All stage parameters are type/range checked even when the selected window does not use them; the
/// adaptive ordering check applies only to an adaptive window. A listed mask stage needs bytes from
/// [`crate::resolve_with`] or a recorded digest even when its default filename is used. No mask format is checked.
/// Recorder ceilings are 250 frames/s and 96,000,000 bytes/s. The JSON evidence ceiling is absent, so
/// [`Ceilings::require`] returns [`crate::Error::Unverified`] for `ceiling.evidence`.
///
/// ```
/// use unievent_profile::{genx320, Resolved, Value};
/// let device = genx320();
/// let requested = Resolved::defaults(&device).unwrap();
/// assert_eq!(requested.setting("sensor.stc"), Some(&Value::Text("off".into())));
/// assert_eq!(requested.v4l2_heap(), "vidbuf_cached");
/// assert!(requested.pipeline().is_empty());
/// ```
pub fn genx320() -> Device {
    use Apply::*;
    use Confirm::*;
    let mut settings: Vec<Spec> =
        BIASES.iter().zip(STANDARD).map(|(&(k, lo, hi), d)| int(k, lo, hi, "", d, Live, Readback, BIAS_SRC)).collect();
    settings.extend([
        mask("sensor.mask", true, "", "pixel mask file, written through the driver's pxl_set control (genx_hw.py set_pixel_mask, write-only); empty = no mask"),
        choice("sensor.stc", &["off", "stc_cut_trail", "stc_keep_trail", "trail"], "off", Live, Readback, STC_SRC),
        int("sensor.stc_ms", 1, 100, "ms", 10, Live, Readback, STC_SRC),
        flag("sensor.afk", false, Live, Readback, "anti-flicker on the sensor; off by default because it removes the flicker GenX View measures"),
        int("sensor.afk_low_hz", 50, 520, "Hz", 50, Live, Readback, AFK_SRC),
        int("sensor.afk_high_hz", 50, 520, "Hz", 520, Live, Readback, AFK_SRC),
        int("sensor.afk_duty_pct", 1, 100, "%", 50, Live, Readback, AFK_SRC),
        int("sensor.afk_start", 0, 7, "", 6, Live, Readback, AFK_SRC),
        int("sensor.afk_stop", 0, 7, "", 4, Live, Readback, AFK_SRC),
        flag("sensor.afk_band_stop", true, Live, Readback, AFK_SRC),
        flag("sensor.erc", false, Live, Readback, ERC_SRC),
        int("sensor.erc_kev_s", 0, 200_000, "kev/s", 10_000, Live, Readback, ERC_SRC),
        spec("transport.v4l2_heap", Kind::Resource { dir: "/dev/dma_heap" }, Value::Text("vidbuf_cached".into()), DeviceRestart, Unconfirmed, "dma-heap behind the capture buffers, by name under /dev/dma_heap or by path; was the V4L2_HEAP environment variable (OpenEB's Raspberry Pi patch)"),
    ]);
    let dt = (0, <u32 as Tick>::LIMIT);
    Device {
        backend: "genx320",
        geometry: (320, 320),
        defaults_version: 1,
        settings,
        ordered: vec![("sensor.afk_low_hz", "sensor.afk_high_hz")],
        presets: vec![
            Preset { name: "standard", version: 1, source: "server.py SENS[\"standard\"]: Prophesee default biases", values: biases(STANDARD) },
            Preset { name: "far", version: 1, source: "server.py SENS[\"far\"]: fan_clear from the limits run (far-fan score 615 vs 340 at default)", values: biases(FAR) },
        ],
        stages: vec![
            StageSpec {
                name: "roi",
                params: vec![
                    int("x", 0, 319, "px", 0, StageRestart, Unconfirmed, "GenX320 geometry 320 x 320"),
                    int("y", 0, 319, "px", 0, StageRestart, Unconfirmed, "GenX320 geometry 320 x 320"),
                    int("width", 1, 320, "px", 320, StageRestart, Unconfirmed, "GenX320 geometry 320 x 320"),
                    int("height", 1, 320, "px", 320, StageRestart, Unconfirmed, "GenX320 geometry 320 x 320"),
                ],
            },
            StageSpec { name: "mask", params: vec![mask("file", false, "hot_gt50", "server.py load_state: the default mask")] },
            StageSpec {
                name: "baf",
                params: vec![
                    choice("neighbourhood", &["cross", "block"], "block", Live, Unconfirmed, BAF_SRC),
                    int("min_support", 1, 8, "", 1, Live, Unconfirmed, BAF_SRC),
                    choice("window", &["fixed", "adaptive"], "adaptive", Live, Unconfirmed, BAF_SRC),
                    int("dt_us", dt.0, dt.1, "us", 50_000, Live, Unconfirmed, BAF_SRC),
                    int("period_us", 1, u32::MAX as i64, "us", 1_000_000, Live, Unconfirmed, BAF_SRC),
                    int("history", 1, unievent_filter_k::MAX_HISTORY as i64, "", 10, Live, Unconfirmed, BAF_SRC),
                    int("k_us", 1, u32::MAX as i64, "us", 50_000, Live, Unconfirmed, BAF_SRC),
                    int("dt_min_us", dt.0, dt.1, "us", 5_000, Live, Unconfirmed, BAF_SRC),
                    int("dt_max_us", dt.0, dt.1, "us", 50_000, Live, Unconfirmed, BAF_SRC),
                ],
            },
        ],
        ceilings: Ceilings {
            frame: Ceiling { value: Some(250), unit: "frames/s", source: LIMITS_RUN },
            byte: Ceiling { value: Some(96_000_000), unit: "bytes/s", source: LIMITS_RUN },
            evidence: Ceiling {
                value: None,
                unit: "JSON bytes/s",
                source: "unverified: set by the clock estimator and the durability level (archive envelope), not by this table",
            },
        },
    }
}
