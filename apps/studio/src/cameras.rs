use crate::engine::lock;
use crate::state::Shared;
use serde_json::{json, Map, Value};
use unievent_profile::{Device, Kind, Spec};

pub const DOC: &str = include_str!("../../../docs/CAMERAS.md");
pub const SCRIPT: &str = include_str!("../web/camera.js");
pub const CAMERAS: [(&str, &str); 2] = [("genx320", "GenX320"), ("imx636", "IMX636")];

fn device(id: &str) -> Device {
    if id == "imx636" { unievent_profile::imx636() } else { unievent_profile::genx320() }
}

fn section(name: &str) -> Option<&'static str> {
    let start = DOC.find(&format!("\n## {name}\n"))? + name.len() + 5;
    let rest = &DOC[start..];
    Some(&rest[..rest.find("\n## ").unwrap_or(rest.len())])
}

pub fn rows(name: &str) -> Vec<Vec<&'static str>> {
    section(name).map_or(Vec::new(), |s| {
        s.lines().filter(|l| l.starts_with('|')).skip(2).map(|l| l.trim().trim_matches('|').split(" | ").map(str::trim).collect()).collect()
    })
}

fn prose(name: &str) -> Vec<&'static str> {
    section(name).map_or(Vec::new(), |s| s.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('|')).map(|l| l.trim_start_matches("- ")).collect())
}

pub fn range(kind: &Kind) -> String {
    match kind {
        Kind::Int { min, max, unit } if unit.is_empty() => format!("{min}..{max}"),
        Kind::Int { min, max, unit } => format!("{min}..{max} {unit}"),
        Kind::Choice(c) => c.join(", "),
        Kind::Bool => "on, off".into(),
        Kind::Mask { .. } => "mask file, or none".into(),
        Kind::Resource { .. } => "set at camera start".into(),
        _ => "text".into(),
    }
}

fn kind_json(kind: &Kind) -> Value {
    match kind {
        Kind::Int { min, max, unit } => json!({ "int": [min, max], "unit": unit }),
        Kind::Choice(c) => json!({ "choice": c }),
        Kind::Bool => json!("bool"),
        Kind::Mask { .. } => json!("mask"),
        _ => json!("fixed"),
    }
}

fn value(v: &unievent_profile::Value) -> Value {
    match v {
        unievent_profile::Value::Int(i) => json!(i),
        unievent_profile::Value::Bool(b) => json!(b),
        unievent_profile::Value::Text(t) => json!(t),
        unievent_profile::Value::Mask { name, .. } => json!(name),
    }
}

pub fn group(key: &str) -> (&'static str, String) {
    let k = key.split_once('.').map_or(key, |p| p.1);
    let (g, arg) = match k {
        _ if k.starts_with("bias_") => ("bias", &k[5..]),
        "stc" => ("stc", "mode"),
        "stc_ms" => ("stc", "ms"),
        "afk" => ("afk", "on"),
        "erc" => ("erc", "on"),
        "roi" => ("roi", "on"),
        _ if k.starts_with("afk_") => ("afk", &k[4..]),
        _ if k.starts_with("erc_") => ("erc", &k[4..]),
        _ if k.starts_with("roi_") => ("roi", &k[4..]),
        "batch_ms" => ("batch", "ms"),
        "mask" => ("mask", "mask"),
        _ => ("none", k),
    };
    (g, arg.to_string())
}

fn setting(id: &str, title: &str, s: &Spec, doc: &[Vec<&'static str>]) -> Result<Value, String> {
    let r = doc.iter().find(|r| r[0] == s.key).ok_or(format!("docs/CAMERAS.md: {title} settings has no row for {}", s.key))?;
    if r.len() != 7 {
        return Err(format!("docs/CAMERAS.md: {title} settings row {} has {} cells, not 7", s.key, r.len()));
    }
    let (g, arg) = group(s.key);
    Ok(json!({
        "key": s.key, "name": r[1], "range": r[2], "effect": r[3], "example": r[4], "cost": r[5], "drops_events": r[6] == "yes",
        "kind": kind_json(&s.kind), "default": value(&s.default), "group": g, "arg": arg, "camera": id,
    }))
}

pub fn panel(id: &str) -> Result<Value, String> {
    let (_, title) = CAMERAS.iter().find(|c| c.0 == id).ok_or(format!("no camera {id}"))?;
    let dev = device(id);
    let doc = rows(&format!("{title} settings"));
    let settings = dev.settings.iter().map(|s| setting(id, title, s, &doc)).collect::<Result<Vec<_>, _>>()?;
    let col = CAMERAS.iter().position(|c| c.0 == id).unwrap() + 1;
    let about: Vec<Value> = rows("Side by side").iter().map(|r| json!({ "label": r[0], "value": r.get(col).copied().unwrap_or("") })).collect();
    let presets: Vec<Value> = rows(&format!("{title} presets")).iter().map(|r| {
        let values: Map<String, Value> = dev.presets.iter().find(|p| p.name == r[0]).map_or(Map::new(), |p| p.values.iter().map(|(k, v)| (k.to_string(), value(v))).collect());
        json!({ "key": r[0], "name": r[1], "sets": r[2], "measured": r[3], "earlier": r[4], "status": r[5],
                "candidate": r[5].contains("experimental"), "drops_events": r[5].contains("drops events"), "values": values })
    }).collect();
    Ok(json!({ "id": id, "name": title, "geometry": dev.geometry, "about": about, "note": prose(&format!("{title} settings")), "settings": settings,
               "presets": presets, "preset_note": prose(&format!("{title} presets")) }))
}

fn compare() -> Value {
    let head = section("Side by side").and_then(|s| s.lines().find(|l| l.starts_with('|'))).unwrap_or("");
    let columns: Vec<&str> = head.trim().trim_matches('|').split(" | ").map(str::trim).collect();
    json!({ "columns": columns, "rows": rows("Side by side") })
}

pub fn connected(sh: &Shared) -> Option<&'static str> {
    if !sh.live {
        return None;
    }
    let s = lock(&sh.source).clone();
    match s.path.as_deref() {
        Some(p) if crate::live::imx636_serial(p).is_some() => Some("imx636"),
        Some(p) if s.kind == "live" && p.starts_with("/dev/") => Some("genx320"),
        _ => None,
    }
}

fn imx636_values(held: &Value) -> Map<String, Value> {
    let mut v = Map::new();
    if let Some(b) = held["bias_offsets"].as_object() {
        for (n, o) in b {
            v.insert(format!("sensor.bias_{n}"), o.clone());
        }
    }
    v.insert("sensor.mask".into(), json!(format!("{} pixels", held["mask_pixels"].as_u64().unwrap_or(0))));
    v.insert("sensor.stc".into(), held["stc"].clone());
    if !held["stc_ms"].is_null() {
        v.insert("sensor.stc_ms".into(), held["stc_ms"].clone());
    }
    v.insert("sensor.afk".into(), json!(!held["afk"].is_null()));
    if let Some(a) = held["afk"].as_object() {
        for (k, x) in a {
            v.insert(format!("sensor.afk_{k}"), x.clone());
        }
    }
    v.insert("sensor.erc".into(), json!(!held["erc_kev_s"].is_null()));
    if !held["erc_kev_s"].is_null() {
        v.insert("sensor.erc_kev_s".into(), held["erc_kev_s"].clone());
    }
    v.insert("sensor.roi".into(), json!(!held["roi"].is_null()));
    if let Some(r) = held["roi"].as_object() {
        for (k, x) in r {
            v.insert(format!("sensor.roi_{k}"), x.clone());
        }
    }
    v.insert("transport.batch_ms".into(), json!(held["batch_ms"].as_u64().map(|b| b.to_string())));
    v
}

fn now(sh: &Shared, id: &str) -> Value {
    let sensor = lock(&sh.sensor).clone();
    if id == "imx636" {
        let block = sensor.imx636.clone().unwrap_or(Value::Null);
        let held = &block["settings"];
        let settable: Vec<&str> = unievent_profile::imx636().settings.iter().map(|s| s.key).filter(|k| *k != "sensor.mask").collect();
        return json!({ "values": imx636_values(held), "settable": settable, "drops_events": held["drops_events"], "unknown": held["unknown"],
                       "connected": block["connected"], "ledger": block["ledger"].as_array().map(|l| l.iter().take(12).cloned().collect::<Vec<_>>()) });
    }
    let mut values = Map::new();
    let mut states = Map::new();
    let mut settable = Vec::new();
    let mut driver = Map::new();
    let mut scale = Map::new();
    let not_held = |s: &str, why: String| json!({ "state": s, "reason": why });
    let failed = matches!(sensor.status.as_str(), "failed" | "not_responding" | "unsupported").then(|| sensor.message.clone().unwrap_or_else(|| format!("the STC write {}", sensor.status)));
    let lost = (sensor.status == "not_responding").then(|| failed.clone()).flatten();
    for c in &sensor.controls {
        let key = if c.name.starts_with("bias_") { format!("sensor.{}", c.name) } else if c.name.contains("erc") && c.kind == "bool" { "sensor.erc".into() } else if c.name.contains("erc") { "sensor.erc_kev_s".into() } else { continue };
        let per = if key == "sensor.erc_kev_s" { 1000 } else { 1 };
        match (c.value, sensor.wanted.get(&c.name)) {
            _ if lost.is_some() => {
                states.insert(key.clone(), not_held("unknown", lost.clone().unwrap_or_default()));
            }
            (None, _) => {
                states.insert(key.clone(), not_held("unknown", "the driver has not reported a value since the camera started".into()));
            }
            (Some(v), Some(&w)) if w != v => {
                let why = format!("{w} asked, the driver holds {v}");
                states.insert(key.clone(), match &sensor.message {
                    Some(m) => not_held("unknown", format!("{why}: {m}")),
                    None => not_held("pending", why),
                });
            }
            (Some(v), _) if per == 1 => {
                values.insert(key.clone(), json!(v));
            }
            (Some(v), _) => {
                values.insert(key.clone(), json!(v as f64 / per as f64));
            }
        }
        if per != 1 {
            scale.insert(key.clone(), json!(per));
        }
        driver.insert(key.clone(), json!(c.name));
        settable.push(key);
    }
    match (sensor.stc_held.as_ref(), failed) {
        (Some((m, ms)), None) if *m == sensor.stc && *ms == sensor.stc_ms => {
            values.insert("sensor.stc".into(), json!(m));
            values.insert("sensor.stc_ms".into(), json!(ms));
        }
        (_, failed) => {
            let s = match (failed, sensor.status.as_str()) {
                (Some(why), _) => not_held("unknown", why),
                (None, "pending") => not_held("pending", "the sensor has not confirmed it yet".into()),
                _ => not_held("pending", "written when the camera starts".into()),
            };
            states.insert("sensor.stc".into(), s.clone());
            states.insert("sensor.stc_ms".into(), s);
        }
    }
    let n = lock(&sh.noise);
    let a = n.afk;
    let afk_state = n.afk_state["state"].as_str().unwrap_or("");
    let confirmed = matches!(afk_state, "on" | "off") && n.afk_state["params"] == json!(a);
    let afk_why = match afk_state {
        "on" | "off" | "writing" => not_held("pending", "the sensor has not confirmed it yet".into()),
        "failed" | "not_responding" => not_held("unknown", n.afk_state["message"].as_str().unwrap_or("the write failed").to_string()),
        _ => not_held("pending", n.afk_state["message"].as_str().unwrap_or("written when the camera starts").to_string()),
    };
    for (k, x) in [("afk", json!(a.on)), ("afk_low_hz", json!(a.low_hz)), ("afk_high_hz", json!(a.high_hz)), ("afk_duty_pct", json!(a.duty_pct.round() as i64)), ("afk_start", json!(a.start)), ("afk_stop", json!(a.stop)), ("afk_band_stop", json!(a.band_stop))] {
        if confirmed {
            values.insert(format!("sensor.{k}"), x);
        } else {
            states.insert(format!("sensor.{k}"), afk_why.clone());
        }
        settable.push(format!("sensor.{k}"));
    }
    settable.extend(["sensor.stc".to_string(), "sensor.stc_ms".to_string()]);
    match n.mask_state() {
        "applied" | "cleared" => {
            values.insert("sensor.mask".into(), json!(format!("{} pixels", n.held_mask().map_or(0, |m| m.xy.len()))));
        }
        "failed" | "not_responding" => {
            states.insert("sensor.mask".into(), not_held("unknown", n.sensor["message"].as_str().unwrap_or("the mask write failed").to_string()));
        }
        s => {
            states.insert("sensor.mask".into(), not_held("pending", format!("the mask is {s}")));
        }
    }
    let cam = n.cam;
    drop(n);
    let history: Vec<Value> = lock(&sh.sensor_log).iter().rev().filter(|h| h.cam == cam).take(12).map(|h| json!({
        "utc": h.utc, "from_packet_seq": h.seq + 1, "mask_state": h.state["mask_state"], "mask_pixels": h.mask.as_ref().map_or(0, |m| m.xy.len()),
        "afk_state": h.state["afk_state"], "afk": h.state["afk"], "learning": h.state["learning"],
    })).collect();
    let blocked: Map<String, Value> = unievent_profile::genx320().presets.iter().filter_map(|p| {
        let missing: Vec<String> = p.values.iter().map(|(k, _)| k.to_string()).filter(|k| !driver.contains_key(k)).map(|k| k.trim_start_matches("sensor.").to_string()).collect();
        (!missing.is_empty()).then(|| (p.name.to_string(), json!(missing)))
    }).collect();
    json!({ "values": values, "states": states, "settable": settable, "driver": driver, "scale": scale, "blocked": blocked, "history": history,
            "status": sensor.status, "message": sensor.message })
}

pub fn answer(sh: &Shared) -> Value {
    let cameras: Map<String, Value> = CAMERAS.iter().map(|(id, _)| (id.to_string(), panel(id).unwrap_or_else(|e| json!({ "error": e })))).collect();
    let id = connected(sh);
    let mut last: Vec<u64> = lock(&sh.hist).iter().rev().take(50).map(|b| b[0]).collect();
    last.sort_unstable();
    json!({
        "connected": id, "source": lock(&sh.source).name.clone(),"cameras": cameras, "compare": compare(), "how": prose("How to use the panel"),
        "now": id.map(|id| now(sh, id)),
        "rate": { "ev_s": lock(&sh.live_stats).ev_s, "median_5s_ev_s": last.get(last.len() / 2) },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn keys(id: &str) -> Vec<&'static str> {
        device(id).settings.iter().map(|s| s.key).collect()
    }

    #[test]
    fn the_panel_lists_every_setting_of_each_cameras_table_with_the_docs_words() {
        for (id, title) in CAMERAS {
            let p = panel(id).unwrap_or_else(|e| panic!("CAMERA_PANEL_MUST_COVER_EVERY_SETTING: {e}"));
            let shown: Vec<&str> = p["settings"].as_array().unwrap().iter().map(|s| s["key"].as_str().unwrap()).collect();
            assert_eq!(shown, keys(id), "{id}");
            let doc: Vec<&str> = rows(&format!("{title} settings")).iter().map(|r| r[0]).collect();
            assert_eq!(doc, keys(id), "CAMERAS_MD_ROWS_MUST_BE_THE_PROFILE_TABLE: {title}");
            for (s, spec) in p["settings"].as_array().unwrap().iter().zip(&device(id).settings) {
                assert_eq!(s["range"], range(&spec.kind), "CAMERAS_MD_RANGE_MUST_MATCH_THE_PROFILE: {title} {}", spec.key);
                for f in ["name", "effect", "example", "cost"] {
                    let t = s[f].as_str().unwrap();
                    assert!(!t.is_empty() && DOC.contains(t), "{title} {} {f}", spec.key);
                }
            }
        }
    }

    #[test]
    fn the_settings_that_drop_events_are_marked_so() {
        let marked = |id: &str| -> Vec<String> { panel(id).unwrap()["settings"].as_array().unwrap().iter().filter(|s| s["drops_events"] == true).map(|s| s["key"].as_str().unwrap().to_string()).collect() };
        assert_eq!(marked("imx636"), unievent_profile::IMX636_DROPS_EVENTS, "CAMERA_PANEL_MUST_MARK_EVERY_DROPPING_SETTING");
        assert_eq!(marked("genx320"), ["sensor.mask", "sensor.stc", "sensor.afk", "sensor.erc"]);
        for (id, title) in CAMERAS {
            for r in rows(&format!("{title} settings")) {
                assert!(matches!(r[6], "yes" | "no"), "{id} {}: {}", r[0], r[6]);
            }
        }
    }

    #[test]
    fn the_presets_are_the_tables_and_every_imx636_preset_but_factory_is_experimental() {
        let p = panel("imx636").unwrap();
        let names: Vec<&str> = p["presets"].as_array().unwrap().iter().map(|p| p["key"].as_str().unwrap()).collect();
        let table: Vec<&str> = unievent_profile::imx636().presets.iter().map(|p| p.name).collect();
        assert_eq!(names, table, "CAMERAS_MD_PRESETS_MUST_BE_THE_PROFILE_PRESETS");
        assert_eq!(names, ["factory", "low_noise", "balanced", "low_latency", "clean_view"]);
        for pr in p["presets"].as_array().unwrap() {
            let factory = pr["key"] == "factory";
            assert_eq!(pr["candidate"], !factory, "IMX636_PRESETS_OTHER_THAN_FACTORY_ARE_EXPERIMENTAL: {pr}");
            if !factory {
                assert!(pr["status"].as_str().unwrap().contains("experimental (still-scene characterized)"), "{pr}");
            }
            assert_eq!(pr["drops_events"], pr["key"] == "clean_view", "CLEAN_VIEW_MUST_BE_MARKED_DROPS_EVENTS: {pr}");
            assert!(pr["values"].as_object().is_some_and(|v| !v.is_empty()), "{pr}");
        }
        let g = panel("genx320").unwrap();
        let names: Vec<&str> = g["presets"].as_array().unwrap().iter().map(|p| p["key"].as_str().unwrap()).collect();
        let table: Vec<&str> = std::iter::once("factory").chain(unievent_profile::genx320().presets.iter().map(|p| p.name)).collect();
        assert_eq!(names, table);
    }

    #[test]
    fn each_cameras_presets_say_what_they_reset() {
        let note = |id: &str| panel(id).unwrap()["preset_note"].as_array().unwrap().iter().map(|l| l.as_str().unwrap().to_string()).collect::<Vec<_>>().join(" ");
        let imx = note("imx636");
        for w in ["starts from Factory", "STC filter, anti-flicker, the rate limiter, the region", "is cleared", "mask stays"] {
            assert!(imx.contains(w), "IMX636_PRESETS_MUST_SAY_THEY_START_FROM_FACTORY: {w:?} in {imx:?}");
        }
        let genx = note("genx320");
        for w in ["Factory restores the driver's default biases only", "stay as they are"] {
            assert!(genx.contains(w), "GENX320_FACTORY_MUST_SAY_IT_RESTORES_BIASES_ONLY: {w:?} in {genx:?}");
        }
        let how = prose("How to use the panel").join(" ");
        assert!(!how.contains("Factory puts everything back"), "NO_SHARED_FACTORY_PROMISE: {how}");
    }

    #[test]
    fn mask_changes_go_through_noise_and_mute_stuck_pixels_never_a_mask_row() {
        let genx = panel("genx320").unwrap()["preset_note"].as_array().unwrap().iter().map(|l| l.as_str().unwrap().to_string()).collect::<Vec<_>>().join(" ");
        assert!(genx.contains("pixel mask stays too: change it with Noise, then Mute stuck pixels"), "GENX320_MASK_CHANGES_GO_THROUGH_NOISE: {genx}");
        for s in DOC.split(['.', '\n']).filter(|s| s.to_lowercase().contains("mask")) {
            assert!(!s.contains(" row"), "NO_TEXT_MAY_POINT_TO_A_MASK_ROW: {s:?}");
        }
    }

    #[test]
    fn measured_preset_rates_are_given_and_the_older_figure_is_labelled_earlier() {
        for pr in panel("imx636").unwrap()["presets"].as_array().unwrap() {
            let (m, e) = (pr["measured"].as_str().unwrap(), pr["earlier"].as_str().unwrap_or(""));
            assert!(m.contains(" events/s"), "PRESET_RATE_MUST_BE_MEASURED: {pr}");
            assert!(!e.is_empty() && (e.contains("(earlier runs)") || e.contains("(noise run)")), "OLDER_PRESET_FIGURE_MUST_BE_LABELLED_EARLIER: {pr}");
        }
        assert!(SCRIPT.contains("'Earlier: '"), "PANEL_MUST_LABEL_THE_OLDER_FIGURE");
    }

    #[test]
    fn the_side_by_side_view_names_both_cameras_and_their_resolutions() {
        let c = compare();
        assert_eq!(c["columns"], json!(["", "GenX320", "IMX636"]));
        let res = c["rows"].as_array().unwrap().iter().find(|r| r[0] == "Resolution").cloned().expect("a resolution row");
        for (i, (id, _)) in CAMERAS.iter().enumerate() {
            let (w, h) = device(id).geometry;
            assert_eq!(res[i + 1], format!("{w} x {h}"), "CAMERAS_MD_RESOLUTION_MUST_MATCH_THE_PROFILE");
        }
        assert!(c["rows"].as_array().unwrap().iter().all(|r| r.as_array().unwrap().len() == 3));
        assert!(!prose("How to use the panel").is_empty());
    }

    #[test]
    fn the_panel_script_takes_its_words_from_the_server() {
        assert!(SCRIPT.contains("fetch('/api/v1/cameras'"), "CAMERA_PANEL_MUST_ASK_THE_SERVER");
        for (_, title) in CAMERAS {
            for r in rows(&format!("{title} settings")) {
                assert!(!SCRIPT.contains(r[3]), "CAMERA_PANEL_TEXT_MUST_COME_FROM_CAMERAS_MD: {}", r[3]);
            }
        }
        for page in [include_str!("../web/index.html"), include_str!("../web/classic.html")] {
            assert!(page.contains("<script src=\"/camera.js\"></script>"), "STUDIO_PAGES_MUST_LOAD_THE_CAMERA_PANEL");
        }
    }
}
