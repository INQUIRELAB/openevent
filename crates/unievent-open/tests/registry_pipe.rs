use std::sync::{mpsc, Once};
use std::time::Duration;
use unievent_evt::TimeBase;
use unievent_open::registry::{writer_for, EventSlice};
use unievent_open::{decode_all, Request};

fn plugins() -> std::path::PathBuf {
    static ONCE: Once = Once::new();
    let d = std::env::temp_dir().join(format!("event-vision-sdk-registry-pipe-{}", std::process::id()));
    ONCE.call_once(|| {
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join("flood.json"), r#"{"name":"flood","extensions":["flood"],"write":["sh","-c","head -c 1048576 /dev/zero >&2; cat > \"$0\"","{path}"]}"#).unwrap();
        std::fs::write(d.join("hang.json"), r#"{"name":"hang","extensions":["hang"],"read":["sh","-c","sleep 60 & wait","{path}"],"timeout_s":2}"#).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&d, std::fs::Permissions::from_mode(0o755)).unwrap();
            for f in ["flood.json", "hang.json"] { std::fs::set_permissions(d.join(f), std::fs::Permissions::from_mode(0o644)).unwrap() }
        }
        #[allow(unused_unsafe)]
        unsafe { std::env::set_var("EVENT_VISION_SDK_FORMAT_PATH", &d) };
    });
    d
}

fn within<T: Send + 'static>(secs: u64, f: impl FnOnce() -> T + Send + 'static) -> Option<T> {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || { let _ = tx.send(f()); });
    rx.recv_timeout(Duration::from_secs(secs)).ok()
}

#[test]
fn review_a_plugin_writer_that_talks_on_stderr_first_does_not_deadlock() {
    let out = plugins().join("a.flood").to_str().unwrap().to_string();
    let done = within(30, move || {
        let n = 200_000;
        let (x, y, p) = (vec![1u16; n], vec![1u16; n], vec![1u8; n]);
        let t: Vec<i64> = (0..n as i64).collect();
        let ev = EventSlice { x: &x, y: &y, t: &t, p: &p, geometry: unievent_core::Geometry::new(8, 8) };
        writer_for(None, &out).unwrap().writer.write(&out, &ev, &[]).map_err(|e| e.to_string())
    });
    assert!(done.is_some(), "PLUGIN_WRITER_MUST_NOT_DEADLOCK_ON_STDERR");
}

#[test]
fn review_a_hanging_plugin_reader_is_stopped() {
    let p = plugins().join("a.hang");
    std::fs::write(&p, b"x").unwrap();
    let path = p.to_str().unwrap().to_string();
    let start = std::time::Instant::now();
    let done = within(30, move || decode_all(&path, &Request::default(), TimeBase::Absolute, &mut unievent_core::Each(|_, _, _, _| {})).map(|_| ()).map_err(|e| e.to_string()));
    assert!(done.is_some(), "PLUGIN_READER_NEEDS_A_DEADLINE");
    assert!(start.elapsed() < Duration::from_secs(20), "PLUGIN_READER_DEADLINE_MUST_STOP_THE_WHOLE_PROCESS_TREE: returned after {:?}", start.elapsed());
}
