use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const FIXTURE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../unievent-backend-genx320/fixtures/hand_wave2_slice.raw");

fn cli(args: &[&str], env: Option<(&str, &Path)>) -> Output {
    let mut c = Command::new(env!("CARGO_BIN_EXE_event-vision-sdk"));
    c.args(args);
    if let Some((k, v)) = env { c.env(k, v); }
    c.output().unwrap()
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("event_vision_sdk_registry_{name}_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
    dir
}

fn text(o: &Output) -> (String, String) { (String::from_utf8_lossy(&o.stdout).into_owned(), String::from_utf8_lossy(&o.stderr).into_owned()) }

fn lossy_fixture(dir: &Path) -> PathBuf {
    let mut raw = std::fs::read(FIXTURE).unwrap();
    raw.extend_from_slice(&((1u64 << 60) | (400 << 43) | (5 << 32) | 1).to_le_bytes());
    let path = dir.join("lossy.raw");
    std::fs::write(&path, raw).unwrap();
    path
}

fn ledger_of(stdout: &str) -> String { stdout.split_whitespace().find_map(|w| w.strip_prefix("ledger=")).unwrap().to_string() }

#[test]
fn registry_convert_carries_the_loss_ledger_into_every_format_with_room() {
    let dir = scratch("ledger");
    let input = lossy_fixture(&dir);
    let input = input.to_str().unwrap();
    for ext in ["csv", "npz", "arrow", "dat"] {
        let out = dir.join(format!("a.{ext}"));
        let refused = cli(&["convert", input, out.to_str().unwrap()], None);
        assert!(!refused.status.success() && text(&refused).1.contains("--allow-loss"), "a lossy input needs --allow-loss: {:?}", text(&refused));
        let done = cli(&["convert", input, out.to_str().unwrap(), "--allow-loss"], None);
        let (stdout, stderr) = text(&done);
        assert!(done.status.success(), "{ext}: {stderr}");
        let info = text(&cli(&["info", out.to_str().unwrap()], None)).0;
        let chain = info.lines().find_map(|l| l.strip_prefix("header.input_loss_ledger="));
        assert!(chain.is_some(), "CONVERT_CARRIES_THE_LOSS_LEDGER: {ext}: no input_loss_ledger: {info}");
        let chain = chain.unwrap();
        let printed: serde_json::Value = serde_json::from_str(&ledger_of(&stdout)).unwrap();
        let own = unievent_open::loss_chain::own_losses(chain).unwrap();
        assert!(unievent_open::loss_chain::hops(chain).unwrap().len() == 1 && own.is_some_and(|l| l["records"] == printed["records"]), "CONVERT_CARRIES_THE_LOSS_LEDGER: {ext}: {info}");
        assert!(info.contains("events=11269 "), "{ext}: {info}");
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn registry_convert_refuses_a_ledger_npy_cannot_keep() {
    let dir = scratch("npy");
    let input = lossy_fixture(&dir);
    let input = input.to_str().unwrap();
    let out = dir.join("a.npy");
    let done = cli(&["convert", input, out.to_str().unwrap(), "--allow-loss"], None);
    let (_, stderr) = text(&done);
    assert!(!done.status.success() && stderr.contains("no room"), "NPY_REFUSES_A_LEDGER_IT_CANNOT_KEEP: {stderr}");
    assert!(!out.exists());
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn registry_convert_names_a_writer_or_takes_it_from_the_extension() {
    let dir = scratch("names");
    let out = dir.join("a.raw");
    let (_, stderr) = text(&cli(&["convert", FIXTURE, out.to_str().unwrap(), "--allow-loss"], None));
    assert!(stderr.contains("--to"), "a .raw output needs --to: {stderr}");
    let (_, stderr) = text(&cli(&["convert", FIXTURE, out.to_str().unwrap(), "--to", "evt4", "--allow-loss"], None));
    assert!(stderr.contains("no writer named 'evt4'"), "{stderr}");
    let listed = text(&cli(&["formats"], None)).0;
    for w in ["write evt3", "write aedat4", "write hdf5", "write npz", "write csv", "write arrow", "read  csv", "read  arrow"] {
        assert!(listed.contains(w), "{w} missing from: {listed}");
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn registry_manifest_cannot_replace_a_builtin() {
    let dir = scratch("manifest");
    std::fs::write(dir.join("evil.json"), r#"{"name": "raw", "extensions": ["raw"], "read": ["false"]}"#).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(dir.join("evil.json"), std::fs::Permissions::from_mode(0o644)).unwrap();
    }
    let (stdout, stderr) = text(&cli(&["formats"], Some(("EVENT_VISION_SDK_FORMAT_PATH", &dir))));
    assert!(stderr.contains("ignored") && stderr.contains("taken"), "A_MANIFEST_NEVER_REPLACES_A_BUILTIN: {stderr}");
    assert_eq!(stdout.lines().filter(|l| l.starts_with("read  raw ")).count(), 1);
    std::fs::remove_dir_all(dir).unwrap();
}
