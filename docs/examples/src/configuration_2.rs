//! Profiles: a minimal one, a canonical round trip, a requested/effective disagreement, and what resolution
//! refuses. No device is touched: `unievent-profile` validates and records, it does not apply.

use unievent_profile::{genx320, resolve, resolve_with, Observed, Origin, Resolved, Session, Value};

const HEAD: &str = "schema_version = 1\n[device]\nbackend = \"genx320\"\n";

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dev = genx320();
    let e = |x| format!("{x:?}");

    println!("1. The minimal profile:");
    let minimal = resolve(HEAD, &dev).map_err(e)?;
    println!("  name {:?}, preset {:?}, pipeline stages {}", minimal.name(), minimal.preset(), minimal.pipeline().len());
    println!("  sensor.stc = {:?}, sensor.stc_ms = {:?}, heap = {:?}", minimal.setting("sensor.stc"), minimal.setting("sensor.stc_ms"), minimal.v4l2_heap());
    println!("  equal to Resolved::defaults: {}", minimal == Resolved::defaults(&dev).map_err(e)?);
    println!("  hash {}", minimal.hash());

    println!("2. A profile with a preset, an explicit value and two stages:");
    let text = r#"schema_version = 1
name = "lab"

[device]
backend = "genx320"

[sensor]
preset = "far"
bias_fo = 33
stc = "trail"
stc_ms = 20

[[pipeline]]
stage = "roi"
x = 40
width = 200

[[pipeline]]
stage = "baf"
window = "fixed"
dt_us = 2000
"#;
    let lab = resolve(text, &dev).map_err(e)?;
    for k in ["sensor.bias_diff", "sensor.bias_fo", "sensor.stc_ms", "sensor.afk"] {
        let p = lab.settings().iter().find(|p| p.key == k).ok_or(k)?;
        let from = match p.origin {
            Origin::Default => "default",
            Origin::Preset => "preset",
            Origin::Profile => "profile",
        };
        println!("  {k} = {:?} from the {from}", p.value);
    }
    let chain = lab.filter_chain(dev.geometry).map_err(e)?;
    println!("  filter chain: roi {:?}, mask {:?}, baf {:?}", chain.roi, chain.mask, chain.baf);

    println!("3. The canonical text, and reading it back:");
    let canonical = lab.to_toml();
    println!("{}", canonical.lines().map(|l| format!("  | {l}")).collect::<Vec<_>>().join("\n"));
    let back = resolve(&canonical, &dev).map_err(e)?;
    println!("  read back equal: {}, same hash: {}", back == lab, back.hash() == lab.hash());
    let edited = canonical.replace("stc_ms = 20", "stc_ms = 21");
    println!("  one value edited by hand: {:?}", resolve(&edited, &dev).err());

    println!("4. Requested against effective (a caller-supplied reading):");
    let session = Session::new(lab.clone(), &dev, |key| match key {
        "sensor.stc" => Some(Value::Text("trail".into())),
        "sensor.stc_ms" => Some(Value::Int(19)),
        _ => None,
    });
    for x in session.effective().iter().filter(|x| x.observed != Observed::Unconfirmed) {
        println!("  {}: requested {:?}, observed {:?}", x.key, x.requested, x.observed);
    }
    println!("  disagreements: {:?}", session.disagreements().map(|x| x.key.as_str()).collect::<Vec<_>>());
    println!("  unconfirmed: {} of {}", session.effective().iter().filter(|x| x.observed == Observed::Unconfirmed).count(), session.effective().len());
    let saved = session.to_toml();
    let tail = &saved[saved.find("[effective]").ok_or("no [effective]")?..];
    println!("{}", tail.lines().map(|l| format!("  | {l}")).collect::<Vec<_>>().join("\n"));
    println!("  parsed back equal: {}", Session::parse(&saved, &dev).map_err(e)? == session);

    println!("5. What resolution refuses:");
    let bad = [
        ("schema_version = 2", "schema_version = 2\n[device]\nbackend = \"genx320\"\n".to_string()),
        ("no [device]", "schema_version = 1\n".to_string()),
        ("other backend", "schema_version = 1\n[device]\nbackend = \"imx636\"\n".to_string()),
        ("unknown key", format!("{HEAD}[sensor]\ngain = 3\n")),
        ("string for an integer", format!("{HEAD}[sensor]\nstc_ms = \"20\"\n")),
        ("out of range", format!("{HEAD}[sensor]\nstc_ms = 101\n")),
        ("unknown choice", format!("{HEAD}[sensor]\nstc = \"Trail\"\n")),
        ("unknown preset", format!("{HEAD}[sensor]\npreset = \"night\"\n")),
        ("version without preset", format!("{HEAD}[sensor]\npreset_version = 1\n")),
        ("low above high", format!("{HEAD}[sensor]\nafk_low_hz = 300\nafk_high_hz = 200\n")),
        ("stages out of order", format!("{HEAD}[[pipeline]]\nstage = \"baf\"\n[[pipeline]]\nstage = \"roi\"\n")),
        ("unknown stage", format!("{HEAD}[[pipeline]]\nstage = \"median\"\n")),
        ("roi past the edge", format!("{HEAD}[[pipeline]]\nstage = \"roi\"\nx = 300\nwidth = 40\n")),
        ("cross support 5", format!("{HEAD}[[pipeline]]\nstage = \"baf\"\nneighbourhood = \"cross\"\nmin_support = 5\n")),
        ("mask without bytes", format!("{HEAD}[[pipeline]]\nstage = \"mask\"\n")),
        ("heap path with ..", format!("{HEAD}[transport]\nv4l2_heap = \"../x\"\n")),
        ("not TOML", "schema_version = \n".to_string()),
    ];
    for (what, t) in bad {
        println!("  {what:<24} {:?}", resolve(&t, &dev).err());
    }
    let masked = resolve_with(&format!("{HEAD}[[pipeline]]\nstage = \"mask\"\n"), &dev, &|name| (name == "hot_gt50").then(|| vec![0u8; 16]));
    println!("  mask with bytes          Ok: {}", masked.is_ok());
    println!("  ignored: an empty unknown table [extra] -> {:?}", resolve(&format!("{HEAD}[extra]\n"), &dev).map(|r| r.hash() == minimal.hash()));
    Ok(())
}
