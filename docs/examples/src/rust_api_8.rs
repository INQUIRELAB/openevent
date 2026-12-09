//! unievent-profile: a TOML profile resolved against the GenX320 device table, its canonical text and hash, two
//! refusals, and requested values beside observed ones.

use unievent_profile::{genx320, resolve, Session, Value};

const PROFILE: &str = r#"
schema_version = 1
name = "lab"
[device]
backend = "genx320"
[sensor]
stc = "trail"
stc_ms = 20
"#;

fn main() {
    let device = genx320();
    let requested = resolve(PROFILE, &device).expect("a valid profile");
    println!("sensor.stc_ms = {:?}, {} settings resolved", requested.setting("sensor.stc_ms"), requested.settings().len());
    println!("hash {}", requested.hash());

    // The canonical text keeps every resolved value with its origin; read back, it gives the same request and hash.
    let canonical = requested.to_toml();
    println!("--- canonical text\n{canonical}---");
    let again = resolve(&canonical, &device).expect("canonical text resolves");
    println!("read back equal: {}, same hash: {}", again == requested, again.hash() == requested.hash());

    // Values outside the table are refused before anything could apply them.
    println!("stc_ms = 200: {:?}", resolve(&PROFILE.replace("stc_ms = 20", "stc_ms = 200"), &device).err());
    println!("unknown key:  {:?}", resolve(&PROFILE.replace("stc_ms = 20", "stc_sec = 2"), &device).err());

    // A session record keeps what was asked beside what the caller observed. The crate reads no device itself.
    let session = Session::new(requested, &device, |key| match key {
        "sensor.stc" => Some(Value::Text("trail".into())),
        "sensor.stc_ms" => Some(Value::Int(10)),
        _ => None,
    });
    for e in session.effective() {
        println!("{}: requested {:?}, observed {:?}", e.key, e.requested, e.observed);
    }
    println!("disagreements: {:?}", session.disagreements().map(|e| e.key.as_str()).collect::<Vec<_>>());
}
