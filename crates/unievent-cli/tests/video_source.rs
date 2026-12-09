use std::process::Command;

fn sequence(name: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!("event-vision-sdk-cli-video-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    for k in 0..8usize {
        let mut f = b"P5\n20 12\n255\n".to_vec();
        f.extend((0..240usize).map(|i| if i % 20 < 4 + k { 50 } else { 200 }));
        std::fs::write(d.join(format!("f{k:03}.pgm")), f).unwrap();
    }
    d
}

fn event_vision_sdk(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_event-vision-sdk")).args(args).output().unwrap()
}

#[test]
fn capture_video_source_runs_through_the_session_with_a_clean_ledger() {
    let d = sequence("capture");
    let out = d.join("cap.raw");
    let src = format!("video:{}?noise=clean,fps=100", d.display());
    let r = event_vision_sdk(&["capture", "--source", &src, "--out", out.to_str().unwrap()]);
    let text = String::from_utf8_lossy(&r.stdout);
    assert!(r.status.success(), "{text}{}", String::from_utf8_lossy(&r.stderr));
    assert!(text.contains("events=504\n"), "{text}");
    assert!(text.contains("off_events=504\n") && text.contains("ledger_clean=true") && text.contains("backward_steps=0"), "{text}");
    let side = std::fs::read_to_string(format!("{}.ledger.txt", out.display())).unwrap();
    assert_eq!(side, text);
    let info = event_vision_sdk(&["info", out.to_str().unwrap()]);
    assert!(String::from_utf8_lossy(&info.stdout).contains("events=504 on_events=0"), "{}", String::from_utf8_lossy(&info.stdout));
    std::fs::remove_dir_all(&d).unwrap();
}

#[test]
fn a_capture_that_fails_keeps_the_earlier_recording_and_its_ledger() {
    let d = sequence("failed");
    std::fs::write(d.join("f008.pgm"), b"P5\n20 12\n255\n\x01").unwrap();
    let out = d.join("cap.raw");
    std::fs::write(&out, b"an earlier recording").unwrap();
    std::fs::write(d.join("cap.raw.ledger.txt"), b"its ledger").unwrap();
    let src = format!("video:{}?noise=clean,fps=100", d.display());
    let r = event_vision_sdk(&["capture", "--source", &src, "--out", out.to_str().unwrap()]);
    assert!(!r.status.success(), "{}", String::from_utf8_lossy(&r.stdout));
    assert_eq!(std::fs::read(&out).unwrap(), b"an earlier recording");
    assert_eq!(std::fs::read(d.join("cap.raw.ledger.txt")).unwrap(), b"its ledger", "the failed capture must not replace the earlier ledger");
    std::fs::remove_dir_all(&d).unwrap();
}

#[test]
fn a_conversion_that_fails_keeps_the_existing_raw_and_its_ledger() {
    let d = sequence("convert-failed");
    std::fs::write(d.join("f008.pgm"), b"P5\n20 12\n255\n\x01").unwrap();
    let out = d.join("out.raw");
    std::fs::write(&out, b"an earlier recording").unwrap();
    std::fs::write(d.join("out.raw.ledger.txt"), b"its ledger").unwrap();
    let r = event_vision_sdk(&["convert", d.to_str().unwrap(), out.to_str().unwrap(), "--sim", "noise=clean,fps=100"]);
    assert!(!r.status.success(), "{}", String::from_utf8_lossy(&r.stdout));
    assert_eq!(std::fs::read(&out).ok().as_deref(), Some(&b"an earlier recording"[..]), "a failed conversion must keep the existing RAW");
    assert_eq!(std::fs::read(d.join("out.raw.ledger.txt")).unwrap(), b"its ledger");
    let left: Vec<String> = std::fs::read_dir(&d).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).filter(|n| n.starts_with('.')).collect();
    assert!(left.is_empty(), "temporaries left beside the output: {left:?}");
    std::fs::remove_dir_all(&d).unwrap();
}

#[test]
fn convert_refuses_to_write_over_its_input_video() {
    let d = sequence("same");
    let clip = d.join("clip.mkv");
    let made = Command::new(unievent_backend_video::frames::ffmpeg())
        .args(["-v", "error", "-nostdin", "-y", "-f", "lavfi", "-i", "testsrc=size=32x24:rate=10", "-frames:v", "4", "-c:v", "ffv1", clip.to_str().unwrap()])
        .output()
        .unwrap_or_else(|e| panic!("the video tests run {}: {e}; install ffmpeg or set EVENT_VISION_SDK_FFMPEG", unievent_backend_video::frames::ffmpeg()));
    assert!(made.status.success(), "{}", String::from_utf8_lossy(&made.stderr));
    let before = std::fs::read(&clip).unwrap();
    let r = event_vision_sdk(&["convert", clip.to_str().unwrap(), clip.to_str().unwrap(), "--to", "npz", "--sim", "noise=clean"]);
    assert!(!r.status.success(), "convert onto its input must fail: {}", String::from_utf8_lossy(&r.stdout));
    assert_eq!(std::fs::read(&clip).unwrap(), before, "convert must not overwrite its input");
    std::fs::remove_dir_all(&d).unwrap();
}

#[test]
fn convert_video_to_raw_and_to_a_registry_format() {
    let d = sequence("convert");
    let raw = d.join("out.raw");
    let r = event_vision_sdk(&["convert", d.to_str().unwrap(), raw.to_str().unwrap(), "--sim", "noise=clean,fps=100"]);
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    assert!(String::from_utf8_lossy(&r.stdout).contains("simulated events=504 on=0 off=504"));
    let npz = d.join("out.npz");
    let r = event_vision_sdk(&["convert", &format!("video:{}?noise=clean,fps=100", d.display()), npz.to_str().unwrap()]);
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    assert!(npz.exists());
    assert!(std::fs::read_dir(&d).unwrap().all(|e| !e.unwrap().file_name().to_string_lossy().ends_with(".sim.raw")));
    let bad = event_vision_sdk(&["capture", "--source", &format!("video:{}", d.display()), "--out", raw.to_str().unwrap(), "--sim", "pos_thres=-1"]);
    assert_eq!(bad.status.code(), Some(2));
    std::fs::remove_dir_all(&d).unwrap();
}
