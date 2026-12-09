use std::process::Command;

fn cli(args: &[&str]) -> (bool, String, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_event-vision-sdk")).args(args).output().unwrap();
    (out.status.success(), String::from_utf8_lossy(&out.stdout).into_owned(), String::from_utf8_lossy(&out.stderr).into_owned())
}

#[test]
#[cfg_attr(not(target_os = "linux"), ignore = "live capture needs Linux (V4L2); the CLI refuses it before checking the source")]
fn sources_lists_every_scheme_and_convert_reads_a_generated_one() {
    let (ok, out, _) = cli(&["sources"]);
    assert!(ok);
    for s in ["file:", "camera:", "genx320:", "replay:", "synthetic:", "video:", "udp:", "tcp:", "ros2:"] {
        assert!(out.lines().any(|l| l.starts_with(s)), "{s} missing: {out}");
    }
    let dir = std::env::temp_dir().join(format!("ue-sources-cli-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let raw = dir.join("syn.raw");
    let (ok, _, err) = cli(&["convert", "synthetic:?windows=3&rate=50", raw.to_str().unwrap(), "--to", "evt3"]);
    let (iok, info, _) = cli(&["info", raw.to_str().unwrap()]);
    let (cok, _, cerr) = cli(&["capture", "--secs", "1", "--source", "synthetic:", "--out", dir.join("x.raw").to_str().unwrap()]);
    let (uok, _, uerr) = cli(&["info", "nosuch:abc"]);
    std::fs::remove_dir_all(&dir).unwrap();
    assert!(ok, "{err}");
    assert!(iok && info.contains("150"), "{info}");
    assert!(!cok && cerr.contains("finite"), "{cerr}");
    assert!(!uok && uerr.contains("synthetic:"), "{uerr}");
}
