use unievent_evt::TimeBase;
use unievent_open::{decode_all, sources, Columns, Request};

const CHILD: &str = "UE_SOURCE_MANIFEST_DIR";

#[test]
fn front_door_source_manifest_is_discovered_and_opened() {
    if let Some(dir) = std::env::var_os("UE_SOURCE_MANIFEST_DIR") {
        return discovered_and_opened(std::path::Path::new(&dir));
    }
    let dir = std::env::temp_dir().join(format!("ue-source-manifest-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
    let mut body = b"{\"events\": 3, \"width\": 64, \"height\": 48}\n".to_vec();
    for (x, y, p, t) in [(1u16, 2u16, 1i16, 10i64), (3, 4, 0, 20), (63, 47, 1, 30)] {
        body.extend_from_slice(&x.to_le_bytes());
        body.extend_from_slice(&y.to_le_bytes());
        body.extend_from_slice(&p.to_le_bytes());
        body.extend_from_slice(&[0, 0]);
        body.extend_from_slice(&t.to_le_bytes());
    }
    std::fs::write(dir.join("events.bin"), &body).unwrap();
    std::fs::write(dir.join("a_demo.json"), br#"{"scheme": "demo", "description": "three planted events", "read": ["cat", "{dir}/events.bin"]}"#).unwrap();
    std::fs::write(dir.join("b_camera.json"), br#"{"scheme": "camera", "read": ["cat", "{dir}/events.bin"]}"#).unwrap();
    std::fs::write(dir.join("c_live.json"), br#"{"scheme": "livedemo", "live": true, "read": ["cat", "{dir}/events.bin"]}"#).unwrap();
    #[cfg(unix)]
    for f in ["a_demo.json", "b_camera.json", "c_live.json"] {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(dir.join(f), std::fs::Permissions::from_mode(0o644)).unwrap();
    }
    let child = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "front_door_source_manifest_is_discovered_and_opened", "--nocapture", "--test-threads=1"])
        .env(CHILD, &dir)
        .output()
        .unwrap();
    let removed = std::fs::remove_dir_all(&dir);
    let said = format!("{}{}", String::from_utf8_lossy(&child.stdout), String::from_utf8_lossy(&child.stderr));
    assert!(child.status.success() && said.contains("1 passed"), "{said}");
    assert!(removed.is_ok() && !dir.exists(), "THE_TEST_DIRECTORY_MUST_BE_REMOVED: {removed:?}");
}

fn discovered_and_opened(dir: &std::path::Path) {
    std::env::set_var(sources::PATH_VAR, dir);

    let all = sources::sources();
    let demo = all.iter().find(|s| s.scheme == "demo");
    let camera: Vec<_> = all.iter().filter(|s| s.scheme == "camera").collect();
    let live = all.iter().find(|s| s.scheme == "livedemo");
    let mut cols = Columns::default();
    let opened = decode_all("demo:anything", &Request::default(), TimeBase::FirstTimeHigh, &mut cols);
    let unknown = sources::resolve("nosuch:x").unwrap_err().to_string();

    assert!(demo.is_some_and(|d| d.origin.ends_with("a_demo.json") && !d.live && d.available.is_ok()), "SOURCE_MANIFEST_MUST_BE_DISCOVERED: {all:?}");
    assert_eq!(camera.len(), 1, "A_SOURCE_MANIFEST_NEVER_TAKES_A_BUILTIN: {camera:?}");
    assert_eq!(camera[0].origin, "built-in", "A_SOURCE_MANIFEST_NEVER_TAKES_A_BUILTIN");
    assert!(live.is_some_and(|l| l.live && l.available.is_err()), "{live:?}");
    assert!(unknown.contains("demo:") && unknown.contains("livedemo:"), "{unknown}");
    let opened = opened.unwrap();
    assert_eq!(opened.geometry, Some((64, 48)));
    assert_eq!((cols.x, cols.y, cols.p, cols.t), (vec![1, 3, 63], vec![2, 4, 47], vec![1, 0, 1], vec![10, 20, 30]));
    assert!(opened.header.iter().any(|(k, v)| k == "source" && v == "demo:anything"), "{:?}", opened.header);
}
