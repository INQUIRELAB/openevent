#![cfg(unix)]

use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::sync::Once;
use std::time::{Duration, Instant};
use unievent_evt::TimeBase;
use unievent_open::registry::registered_reader;
use unievent_open::{decode_all, Request};

const HEAD1: &str = r#"printf '{"width":8,"height":8,"events":1}\n'"#;
const RECORD: &str = r"printf '\001\000\002\000\001\000\000\000\012\000\000\000\000\000\000\000'";

fn base() -> PathBuf {
    static ONCE: Once = Once::new();
    let base = std::env::temp_dir().join(format!("event-vision-sdk-manifest-guards-{}", std::process::id()));
    ONCE.call_once(|| {
        let good = base.join("good");
        let open = base.join("open");
        let rel = base.join("rel");
        std::fs::create_dir_all(good.join("bin")).unwrap();
        std::fs::create_dir_all(&open).unwrap();
        std::fs::create_dir_all(&rel).unwrap();
        for d in [&base, &good, &good.join("bin"), &rel] {
            std::fs::set_permissions(d, std::fs::Permissions::from_mode(0o755)).unwrap();
        }
        std::fs::set_permissions(&open, std::fs::Permissions::from_mode(0o777)).unwrap();
        std::fs::write(open.join("loose.json"), r#"{"name":"loose","extensions":["loose"],"read":["true"]}"#).unwrap();
        std::fs::write(rel.join("relentry.json"), r#"{"name":"relentry","extensions":["relentry"],"read":["true"]}"#).unwrap();
        let tool = good.join("bin/tool.sh");
        std::fs::write(&tool, format!("#!/bin/sh\n{HEAD1}\n{RECORD}\n")).unwrap();
        std::fs::set_permissions(&tool, std::fs::Permissions::from_mode(0o755)).unwrap();
        let sh = |name: &str, script: &str, extra: &str| {
            let cmd = serde_json::json!({"name": name, "extensions": [name], "read": ["sh", "-c", script, "{path}", "{dir}"]});
            let mut v = cmd.as_object().unwrap().clone();
            if !extra.is_empty() {
                v.extend(serde_json::from_str::<serde_json::Map<String, serde_json::Value>>(extra).unwrap());
            }
            std::fs::write(good.join(format!("{name}.json")), serde_json::Value::Object(v).to_string()).unwrap();
        };
        std::fs::write(good.join("flood.json"), r#"{"name":"flood","extensions":["flood"],"write":["sh","-c","head -c 1048576 /dev/zero >&2; cat > \"$0\"","{path}"]}"#).unwrap();
        std::fs::write(good.join("relcmd.json"), r#"{"name":"relcmd","extensions":["relcmd"],"read":["./bin/tool.sh","{path}"]}"#).unwrap();
        sh("extra", &format!("{HEAD1}; {RECORD}; {RECORD}"), "");
        sh("noevents", r#"printf '{"width":8,"height":8}\n'"#, "");
        sh("mark", r#"touch "$0.ran""#, "");
        sh("subst", &format!(r#"printf '%s' "$0" > "$1/seen"; {HEAD1}; {RECORD}"#), "");
        sh("stuck", "sleep 60; true", r#"{"timeout_s": 1}"#);
        std::fs::set_permissions(&good, std::fs::Permissions::from_mode(0o755)).unwrap();
        for d in [&good, &open, &rel] {
            for e in std::fs::read_dir(d).unwrap().flatten().filter(|e| e.path().extension().is_some_and(|x| x == "json")) {
                std::fs::set_permissions(e.path(), std::fs::Permissions::from_mode(0o644)).unwrap();
            }
        }
        std::fs::set_permissions(&rel, std::fs::Permissions::from_mode(0o755)).unwrap();
        let cwd = std::env::current_dir().unwrap();
        let up: PathBuf = cwd.components().skip(1).map(|_| "..").collect();
        let relative = up.join(rel.strip_prefix("/").unwrap());
        let path = std::env::join_paths([good, open, relative]).unwrap();
        #[allow(unused_unsafe)]
        unsafe { std::env::set_var("EVENT_VISION_SDK_FORMAT_PATH", path) };
    });
    base
}

fn file(name: &str) -> String {
    let p = base().join(name);
    std::fs::write(&p, b"x").unwrap();
    p.to_str().unwrap().to_string()
}

fn read(path: &str, req: &Request) -> Result<Vec<(u16, u16, u8, i64)>, String> {
    let mut got = Vec::new();
    decode_all(path, req, TimeBase::Absolute, &mut unievent_core::Each(|x, y, p, t| got.push((x, y, p, t)))).map(|_| got).map_err(|e| e.to_string())
}

#[test]
fn manifest_directories_others_can_change_or_name_relatively_are_ignored() {
    base();
    assert!(registered_reader("relcmd").is_some());
    assert!(registered_reader("loose").is_none(), "MANIFEST_DIR_WRITABLE_BY_OTHERS_MUST_BE_IGNORED");
    assert!(registered_reader("relentry").is_none(), "MANIFEST_PATH_ENTRY_MUST_BE_ABSOLUTE");
}

#[test]
fn a_relative_command_runs_from_its_manifest_directory() {
    let p = file("a.relcmd");
    assert_eq!(read(&p, &Request::default()), Ok(vec![(1, 2, 1, 10)]), "MANIFEST_COMMAND_RESOLVES_AGAINST_ITS_DIR");
}

#[test]
fn a_reader_must_announce_and_keep_its_count() {
    let r = read(&file("a.extra"), &Request::default());
    assert!(r.as_ref().is_err_and(|e| e.contains("more than the 1 records")), "PLUGIN_STDOUT_CAPPED_AT_ITS_COUNT: {r:?}");
    let r = read(&file("a.noevents"), &Request::default());
    assert!(r.as_ref().is_err_and(|e| e.contains("announce")), "PLUGIN_HEADER_MUST_ANNOUNCE_EVENTS: {r:?}");
}

#[test]
fn a_caller_that_refuses_commands_never_runs_one() {
    let p = file("a.mark");
    let ran = format!("{p}.ran");
    let r = read(&p, &Request { refuse_commands: true, ..Request::default() });
    assert!(r.as_ref().is_err_and(|e| e.contains("never run")) && !std::path::Path::new(&ran).exists(), "REFUSED_COMMANDS_MUST_NOT_RUN: {r:?}");
    let _ = read(&p, &Request::default());
    assert!(std::path::Path::new(&ran).exists());
}

#[test]
fn placeholders_are_filled_in_one_pass() {
    let p = file("x{dir}y.subst");
    assert_eq!(read(&p, &Request::default()), Ok(vec![(1, 2, 1, 10)]));
    assert_eq!(std::fs::read_to_string(base().join("good/seen")).unwrap(), p, "PLACEHOLDERS_FILLED_IN_ONE_PASS");
}

#[test]
fn a_grandchild_that_hangs_is_stopped_with_its_group() {
    let p = file("a.stuck");
    let start = Instant::now();
    let r = read(&p, &Request::default());
    assert!(start.elapsed() < Duration::from_secs(15) && r.as_ref().is_err_and(|e| e.contains("no progress")), "PLUGIN_GROUP_MUST_BE_KILLED: {r:?} after {:?}", start.elapsed());
}

#[test]
fn a_plugin_writer_may_talk_on_stderr_while_it_reads() {
    let out = base().join("a.flood").to_str().unwrap().to_string();
    let n = 200_000;
    let (x, y, p) = (vec![1u16; n], vec![1u16; n], vec![1u8; n]);
    let t: Vec<i64> = (0..n as i64).collect();
    let ev = unievent_open::registry::EventSlice { x: &x, y: &y, t: &t, p: &p, geometry: unievent_core::Geometry::new(8, 8) };
    let r = unievent_open::registry::writer_for(None, &out).unwrap().writer.write(&out, &ev, &[]).map_err(|e| e.to_string());
    let size = std::fs::metadata(&out).map(|m| m.len()).unwrap_or(0);
    assert!(r.is_ok() && size > 16 * n as u64, "PLUGIN_STDERR_MUST_BE_DRAINED: {r:?}, {size} bytes");
}
