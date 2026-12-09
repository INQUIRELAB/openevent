use std::path::{Path, PathBuf};
use std::process::Command;
use unievent_backend_video::capture::{capture, Losses};
use unievent_backend_video::{frames, Options, Params};
use unievent_evidence::{Cause, LossLedger, Stage};

fn scratch(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("event-vision-sdk-video-src-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn clean() -> Options {
    Options { params: Params { pos_thres: 0.2, neg_thres: 0.2, ..Params::clean() }, ..Options::default() }
}

fn ffmpeg(args: &[&str]) {
    let out = Command::new(frames::ffmpeg()).args(["-v", "error", "-nostdin", "-y"]).args(args).output()
        .unwrap_or_else(|e| panic!("the video tests run {}: {e}; install ffmpeg or set EVENT_VISION_SDK_FFMPEG", frames::ffmpeg()));
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
}

fn vfr_clip(dir: &Path) -> PathBuf {
    let p = dir.join("vfr.mkv");
    ffmpeg(&["-f", "lavfi", "-i", "testsrc=size=32x24:rate=10", "-frames:v", "6", "-vf", "settb=1/1000,setpts=N*N*5,format=gray", "-fps_mode", "passthrough", "-c:v", "ffv1", "-enc_time_base", "1/1000", p.to_str().unwrap()]);
    p
}

fn causes(l: &LossLedger) -> Vec<(Stage, Cause, u64, u64)> {
    l.records().iter().map(|r| (r.stage, r.cause, r.frames, r.packets)).collect()
}

fn write_frames(dir: &Path, n: usize) {
    for k in 0..n {
        let mut f = b"P5\n16 8\n255\n".to_vec();
        f.extend((0..128usize).map(|i| (40 + (i * 7 + k * 31) % 180) as u8));
        std::fs::write(dir.join(format!("f{k:04}.pgm")), f).unwrap();
    }
}

#[test]
fn a_failed_decode_leaves_the_existing_output_untouched() {
    let dir = scratch("failed");
    let frames_dir = dir.join("frames");
    std::fs::create_dir_all(&frames_dir).unwrap();
    write_frames(&frames_dir, 4);
    std::fs::write(frames_dir.join("f0004.pgm"), b"P5\n16 8\n255\n\x01\x02").unwrap();
    let out = dir.join("out.raw");
    std::fs::write(&out, b"an earlier recording").unwrap();
    let c = capture(&frames_dir, clean(), Some(&out), None, 64).unwrap();
    assert!(!c.clean && !c.published, "{}", c.report());
    assert_eq!(std::fs::read(&out).unwrap(), b"an earlier recording");
    assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 2, "no partial file is left beside the output");
    assert!(causes(&c.ledger).iter().any(|r| (r.0, r.1) == (Stage::Capture, Cause::SourceError)), "{}", c.ledger.to_json());
    assert!(!causes(&c.ledger).iter().any(|r| r.1 == Cause::TruncatedStream), "{}", c.ledger.to_json());
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn the_temporary_is_created_new_and_never_replaces_a_file_at_its_name() {
    let dir = scratch("temporary");
    let frames_dir = dir.join("frames");
    std::fs::create_dir_all(&frames_dir).unwrap();
    write_frames(&frames_dir, 4);
    let out = dir.join("out.raw");
    let taken = [format!(".out.raw.{}.part", std::process::id()), format!(".out.raw.{}.0.part", std::process::id())].map(|n| dir.join(n));
    for t in &taken {
        std::fs::write(t, b"another file").unwrap();
    }
    let c = capture(&frames_dir, clean(), Some(&out), None, 64).unwrap();
    assert!(c.clean && c.published, "{}", c.report());
    for t in &taken {
        assert_eq!(std::fs::read(t).ok().as_deref(), Some(&b"another file"[..]), "the temporary must be created new, never over {}", t.display());
    }
    assert!(std::fs::read(&out).unwrap().starts_with(b"% "), "the capture is published");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn an_output_that_is_the_input_is_refused() {
    let dir = scratch("same");
    let clip = vfr_clip(&dir);
    let before = std::fs::read(&clip).unwrap();
    let r = capture(&clip, clean(), Some(&clip), None, 64);
    assert!(r.as_ref().is_err_and(|e| e.kind() == std::io::ErrorKind::InvalidInput), "output = input must be refused");
    assert_eq!(std::fs::read(&clip).unwrap(), before);
    assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn variable_frame_rate_video_keeps_each_presentation_time() {
    let dir = scratch("vfr");
    let clip = vfr_clip(&dir);
    let mut f = frames::open(&clip, None, None).unwrap();
    let mut times = Vec::new();
    while let Some(fr) = f.next_frame().unwrap() {
        times.push(fr.t);
    }
    assert_eq!(times, [0, 5_000, 20_000, 45_000, 80_000, 125_000]);
    let d = f.decoded();
    assert_eq!((d.frames, d.messages.len()), (6, 0), "{:?}", d.messages);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_decode_short_of_the_declared_frames_is_a_discrepancy() {
    let dir = scratch("short");
    let full = dir.join("full.mp4");
    ffmpeg(&["-f", "lavfi", "-i", "testsrc=size=64x48:rate=30", "-frames:v", "30", "-c:v", "mpeg4", "-g", "1", "-movflags", "+faststart", full.to_str().unwrap()]);
    let bytes = std::fs::read(&full).unwrap();
    let cut = dir.join("cut.mp4");
    std::fs::write(&cut, &bytes[..bytes.len() * 3 / 5]).unwrap();
    let whole = capture(&full, clean(), None, None, 64).unwrap();
    let delivered = whole.ended.as_deref() == Some("SourceEnded") && whole.tail.starts_with("Complete") && (whole.source_lost, whole.storage_lost, whole.lost) == (0, 0, 0)
        && causes(&whole.ledger).iter().all(|r| r.0 == Stage::Decode) && whole.ledger.anomalies().iter().all(|a| a.0 == Stage::Decode || a.2 == 0);
    assert!(delivered, "VIDEO_WHOLE_SESSION_MUST_DELIVER_EVERY_PACKET (transport, not decode): {}", whole.report());
    assert!((whole.declared_frames, whole.decoded_frames, whole.backward_steps) == (Some(30), 30, 0) && whole.ledger.records().is_empty() && whole.ledger.anomalies().iter().all(|a| a.2 == 0),
        "VIDEO_WHOLE_FILE_MUST_DECODE_CLEAN: {}", whole.report());
    assert!(whole.clean, "{}", whole.report());
    let c = capture(&cut, clean(), None, None, 64).unwrap();
    assert!(!c.clean, "{}", c.report());
    assert_eq!(c.declared_frames, Some(30));
    assert!(c.decoded_frames < 30, "{}", c.report());
    let missing = 30 - c.decoded_frames;
    assert!(causes(&c.ledger).contains(&(Stage::Decode, Cause::TruncatedStream, missing, 0)), "{}", c.ledger.to_json());
    assert!(!c.decoder_messages.is_empty(), "{}", c.report());
    assert!(c.ledger.anomalies().iter().any(|a| a.1 == "decode_damage"), "the truncation is decode damage: {}", c.report());
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_diagnostic_warning_on_a_clean_decode_is_reported_and_leaves_the_capture_clean() {
    let dir = scratch("mjpeg");
    let clip = dir.join("clip.avi");
    ffmpeg(&["-f", "lavfi", "-i", "testsrc=size=32x24:rate=10", "-frames:v", "5", "-c:v", "mjpeg", "-pix_fmt", "yuvj420p", clip.to_str().unwrap()]);
    let c = capture(&clip, clean(), None, None, 64).unwrap();
    assert!(c.decoder_messages.iter().any(|m| m.contains("deprecated pixel format")), "the swscale warning is kept in the report: {:?}", c.decoder_messages);
    assert!(c.clean, "a format warning is not decode damage: {}", c.report());
    assert_eq!(c.decoded_frames, 5);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn each_loss_is_counted_once_with_its_origin_in_packets() {
    let mut l = LossLedger::new();
    Losses { source: 3, storage: 2, lane: 2 }.record(&mut l);
    assert_eq!(causes(&l), [(Stage::Capture, Cause::SequenceGap, 0, 3), (Stage::Transport, Cause::QueueOverflow, 0, 2)]);
    let mut l = LossLedger::new();
    Losses { source: 0, storage: 1, lane: 4 }.record(&mut l);
    assert_eq!(causes(&l), [(Stage::Transport, Cause::QueueOverflow, 0, 4)]);
}
