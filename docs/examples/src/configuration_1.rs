//! The GenX320 settings table as the code holds it: every key with its type, range and unit, default, when a change
//! takes effect, how it is confirmed, and whether the GenX320 backend can apply it while running.

use unievent_backend_genx320::FACILITIES;
use unievent_profile::{genx320, Apply, Confirm, Kind, Spec, Value};

fn kind(k: &Kind) -> String {
    match k {
        Kind::Bool => "bool".into(),
        Kind::Int { min, max, unit } => format!("{min}..={max} {unit}").trim_end().to_string(),
        Kind::Choice(c) => c.join(", "),
        Kind::Text => "text".into(),
        Kind::Resource { dir } => format!("name under {dir}, or a path"),
        Kind::Mask { optional } => if *optional { "mask, or \"\" for none".into() } else { "mask".into() },
    }
}

fn value(v: &Value) -> String {
    match v {
        Value::Bool(b) => b.to_string(),
        Value::Int(i) => i.to_string(),
        Value::Text(t) => format!("{t:?}"),
        Value::Mask { name, .. } => format!("{name:?}"),
    }
}

fn apply(a: Apply) -> &'static str {
    match a {
        Apply::Live => "live",
        Apply::StageRestart => "stage restart",
        Apply::DeviceRestart => "device restart",
    }
}

fn confirm(c: Confirm) -> &'static str {
    match c {
        Confirm::Readback => "readback",
        Confirm::EffectProbe => "effect probe",
        Confirm::Unconfirmed => "unconfirmed",
    }
}

fn row(prefix: &str, s: &Spec, live: bool) {
    println!(
        "| `{prefix}{}` | {} | {} | {} | {} | {} |",
        s.key,
        kind(&s.kind),
        value(&s.default),
        apply(s.apply),
        confirm(s.confirm),
        if live { "yes" } else { "no" }
    );
}

fn main() {
    let dev = genx320();
    println!("backend {:?}, geometry {:?}, defaults_version {}", dev.backend, dev.geometry, dev.defaults_version);
    println!();
    println!("| Key | Accepts | Default | Takes effect | Confirmed by | Backend facility |");
    println!("|---|---|---|---|---|---|");
    for s in &dev.settings {
        row("", s, FACILITIES.iter().any(|f| f.name == s.key));
        assert!(s.verified, "{} is marked unverified", s.key);
    }
    for st in &dev.stages {
        for p in &st.params {
            row(&format!("pipeline.{}.", st.name), p, false);
        }
    }
    println!();
    println!("ordered pairs (low <= high): {:?}", dev.ordered);
    for p in &dev.presets {
        println!("preset {:?} version {}: {:?}", p.name, p.version, p.values.iter().map(|(k, v)| format!("{k}={}", value(v))).collect::<Vec<_>>());
    }
    let c = &dev.ceilings;
    println!("ceilings: frame {:?} {}, byte {:?} {}, evidence {:?} {}", c.frame.value, c.frame.unit, c.byte.value, c.byte.unit, c.evidence.value, c.evidence.unit);
    println!("backend facilities: {:?}", FACILITIES.iter().map(|f| (f.name, f.confirm, f.apply)).collect::<Vec<_>>());
}
