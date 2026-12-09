//! Read-only support bundle. Device discovery reads sysfs; acquisition is never opened.
use serde_json::{json, Value};
use std::path::Path;
use unievent_core::Each;

fn tool(name: &str, args: &[&str]) -> Value {
    match std::process::Command::new(name).args(args).output() {
        Ok(out) if out.status.success() => json!({"available": true, "version": String::from_utf8_lossy(&out.stdout).trim()}),
        Ok(out) => json!({"available": false, "error": String::from_utf8_lossy(&out.stderr).trim(), "status": out.status.code()}),
        Err(e) => json!({"available": false, "error": e.to_string()}),
    }
}

fn text(path: impl AsRef<Path>) -> Option<String> {
    std::fs::read_to_string(path).ok().map(|s| s.trim().to_owned())
}

fn devices(root: &Path) -> Value {
    if !cfg!(target_os="linux") { return json!({"status": "unsupported platform", "detected": []}); }
    let entries = match std::fs::read_dir(root) {
        Ok(entries) => entries,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return json!({"status": "no video devices", "detected": []}),
        Err(e) => return json!({"status": "unavailable", "error": e.to_string(), "detected": []}),
    };
    let mut found = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().into_owned();
        let device = path.join("device");
        let canonical = std::fs::canonicalize(&device).ok();
        let serial = canonical.as_deref().and_then(|p| p.ancestors().take(5).find_map(|a| text(a.join("serial"))));
        found.push(json!({"node": format!("/dev/{name}"), "name": text(path.join("name")),
            "identity_source": "sysfs", "device_path": canonical,
            "driver": std::fs::canonicalize(device.join("driver")).ok().and_then(|p| p.file_name().map(|s| s.to_string_lossy().into_owned())),
            "serial": serial, "uevent": text(device.join("uevent"))}));
    }
    found.sort_by_key(|v| v["node"].as_str().unwrap_or("").to_owned());
    json!({"status": "read-only sysfs discovery", "detected": found})
}

fn source(path: &str, req: &unievent_open::Request) -> Result<Value, Box<dyn std::error::Error>> {
    let (mut count, mut on, mut first, mut last) = (0u64,0u64,None,None);
    let mut sink = Each(|x,y,p,t| { count += 1; on += (p==1) as u64; if first.is_none() { first=Some((t,x,y,p)); } last=Some((t,x,y,p)); });
    super::kind(path, req)?;
    let opened = unievent_open::decode_all(path, req, unievent_evt::TimeBase::FirstTimeHigh, &mut sink)?;
    let header = json!(opened.header);
    let (format, identity) = match opened.kind {
        unievent_open::Kind::Mcap => ("MCAP".to_string(), json!(opened.archive.map(|s| s.sources))),
        unievent_open::Kind::Hdf5 => ("HDF5/ECF".into(), header),
        unievent_open::Kind::Aedat4 => ("AEDAT4".into(), Value::Null),
        unievent_open::Kind::Dat => ("DAT".into(), header),
        unievent_open::Kind::Raw => ("RAW".into(), header),
        unievent_open::Kind::Dataset | unievent_open::Kind::Registered => (opened.format.clone(), header),
    };
    let ledger = opened.ledger;
    let lost = ledger.events_lost();
    Ok(json!({"path": path, "format": format, "events": count, "on_events": on, "first_txyp": first, "last_txyp": last,
        "identity": identity, "events_lost": {"lo": lost.lo(), "hi": lost.hi()}, "ledger": serde_json::from_str::<Value>(&ledger.to_json())?}))
}

pub(crate) fn run(path: &str, output: &str, req: &unievent_open::Request) -> super::R {
    super::guarded_output(path, output)?;
    let source = source(path, req).unwrap_or_else(|e| json!({"path": path, "error": e.to_string()}));
    let bundle = json!({"schema_version": 1, "sdk": {"name": "event-vision-sdk", "version": env!("CARGO_PKG_VERSION")},
        "toolchain": {"rustc": tool("rustc", &["--version", "--verbose"]), "cargo": tool("cargo", &["--version"])},
        "platform": {"os": std::env::consts::OS, "arch": std::env::consts::ARCH, "family": std::env::consts::FAMILY,
            "kernel": if cfg!(unix) { tool("uname", &["-sr"]) } else { Value::Null }},
        "devices": devices(Path::new("/sys/class/video4linux")), "source": source,
        "environment": {"sdk": {}, "studio": {"HOME": std::env::var_os("HOME").map(|v| v.to_string_lossy().into_owned())},
            "temporary_directory": std::env::temp_dir(), "note": "SDK event-count policy has no runtime environment settings; HOME is Studio's legacy display-mask lookup."}});
    let destination = Path::new(output);
    let parent = destination.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let mut temp = tempfile::Builder::new().prefix(".event-vision-sdk-diagnose-").tempfile_in(parent)?;
    serde_json::to_writer_pretty(temp.as_file_mut(), &bundle)?;
    temp.as_file().sync_all()?;
    temp.persist(output).map_err(|e| e.error)?;
    #[cfg(unix)]
    std::fs::File::open(parent)?.sync_all()?;
    println!("diagnostics={output}");
    Ok(())
}

#[cfg(all(test, target_os="linux"))]
mod tests {
    use super::*;
    #[test]
    fn sysfs_discovery_preserves_device_identity() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("video4linux"); let node = root.join("video7");
        std::fs::create_dir_all(node.join("device")).unwrap();
        std::fs::write(node.join("name"), "GenX320 receiver\n").unwrap();
        std::fs::write(node.join("device/serial"), "sensor-123\n").unwrap();
        let result = devices(&root);
        assert_eq!(result["detected"][0]["node"], "/dev/video7");
        assert_eq!(result["detected"][0]["serial"], "sensor-123");
        assert_eq!(result["detected"][0]["name"], "GenX320 receiver");
    }
}
