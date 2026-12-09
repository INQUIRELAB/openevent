use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;
use unievent_backend_video::capture::capture;
use unievent_backend_video::{frames, Options, Params};

static ENV: Mutex<()> = Mutex::new(());

fn scratch(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("event-vision-sdk-video-tools-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn clean(fps: Option<f64>) -> Options {
    Options { params: Params { pos_thres: 0.2, neg_thres: 0.2, ..Params::clean() }, fps, ..Options::default() }
}

fn ffmpeg(args: &[&str]) {
    let out = Command::new(frames::ffmpeg()).args(["-v", "error", "-nostdin", "-y"]).args(args).output()
        .unwrap_or_else(|e| panic!("the video tests run {}: {e}; install ffmpeg or set EVENT_VISION_SDK_FFMPEG", frames::ffmpeg()));
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
}

fn clip(dir: &Path) -> PathBuf {
    let p = dir.join("clip.mp4");
    ffmpeg(&["-f", "lavfi", "-i", "testsrc=size=32x24:rate=30", "-frames:v", "10", "-c:v", "mpeg4", "-g", "1", p.to_str().unwrap()]);
    p
}

struct Tools {
    ffmpeg: Option<String>,
    ffprobe: Option<String>,
}

fn lock() -> std::sync::MutexGuard<'static, ()> {
    ENV.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn with_tools<T>(ffmpeg: Option<&Path>, ffprobe: Option<&Path>, f: impl FnOnce() -> T) -> T {
    let saved = Tools { ffmpeg: std::env::var("EVENT_VISION_SDK_FFMPEG").ok(), ffprobe: std::env::var("EVENT_VISION_SDK_FFPROBE").ok() };
    if let Some(p) = ffmpeg {
        std::env::set_var("EVENT_VISION_SDK_FFMPEG", p);
    }
    if let Some(p) = ffprobe {
        std::env::set_var("EVENT_VISION_SDK_FFPROBE", p);
    }
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
    for (k, v) in [("EVENT_VISION_SDK_FFMPEG", saved.ffmpeg), ("EVENT_VISION_SDK_FFPROBE", saved.ffprobe)] {
        match v {
            Some(v) => std::env::set_var(k, v),
            None => std::env::remove_var(k),
        }
    }
    r.unwrap_or_else(|p| std::panic::resume_unwind(p))
}

fn anomalies(c: &unievent_backend_video::capture::Capture) -> Vec<String> {
    c.ledger.anomalies().iter().map(|a| a.1.to_string()).collect()
}

#[test]
fn an_ffprobe_failure_leaves_the_frame_count_unverified_and_the_capture_unclean() {
    let _env = lock();
    let dir = scratch("probe");
    let clip = clip(&dir);
    let c = with_tools(None, Some(&dir.join("no-such-ffprobe")), || capture(&clip, clean(None), None, None, 64).unwrap());
    assert!(anomalies(&c).contains(&"frame_count_verification_unavailable".to_string()), "{}", c.report());
    assert!(!c.clean, "an unverified frame count must not pass as clean: {}", c.report());
    assert!(c.report().contains("\nframe_count_check=frame count verification unavailable: running "), "{}", c.report());
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn non_increasing_presentation_times_fail_with_a_named_error() {
    let _env = lock();
    let dir = scratch("nonmono");
    let p = dir.join("nonmono.nut");
    ffmpeg(&["-f", "lavfi", "-i", "testsrc=size=32x24:rate=10", "-frames:v", "4", "-vf", "settb=1/10000000,setpts=N*3,format=gray", "-fps_mode", "passthrough", "-c:v", "ffv1", "-enc_time_base", "1/10000000", p.to_str().unwrap()]);
    let mut f = frames::open(&p, None, None).unwrap();
    assert_eq!(f.next_frame().unwrap().map(|fr| fr.t), Some(0));
    let e = f.next_frame().err().map(|e| e.to_string()).unwrap_or_default();
    assert!(e.contains("non-increasing presentation time: frame 1 at 0 us does not follow frame 0 at 0 us"), "{e:?}");
    let mut set = frames::open(&p, Some(10.0), None).unwrap();
    let mut times = Vec::new();
    while let Some(fr) = set.next_frame().unwrap() {
        times.push(fr.t);
    }
    assert_eq!(times, [0, 100_000, 200_000, 300_000], "fps= assigns the times");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[cfg(unix)]
fn wrapper(dir: &Path, body: &str) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    let real = which(&frames::ffmpeg());
    let w = dir.join("bin").join("ffmpeg");
    std::fs::create_dir_all(w.parent().unwrap()).unwrap();
    std::fs::write(&w, format!("#!/bin/bash\nREAL={}\n{body}\n", real.display())).unwrap();
    std::fs::set_permissions(&w, std::fs::Permissions::from_mode(0o755)).unwrap();
    w
}

#[cfg(unix)]
fn which(name: &str) -> PathBuf {
    let p = PathBuf::from(name);
    if p.components().count() > 1 {
        return std::fs::canonicalize(p).unwrap();
    }
    let out = Command::new("sh").args(["-c", &format!("command -v {name}")]).output().unwrap();
    PathBuf::from(String::from_utf8_lossy(&out.stdout).trim())
}

#[cfg(unix)]
#[test]
fn without_showinfo_frames_take_the_declared_rate_and_the_capture_is_marked() {
    let _env = lock();
    let dir = scratch("no-filter");
    let clip = clip(&dir);
    let probe = frames::ffprobe();
    let w = wrapper(&dir, "for a in \"$@\"; do case \"$a\" in -filters) \"$REAL\" \"$@\" | grep -v ' showinfo '; exit ${PIPESTATUS[0]};; *showinfo*) echo \"[error] No such filter: 'showinfo'\" >&2; exit 1;; esac; done\nexec \"$REAL\" \"$@\"");
    let (times, c, set) = with_tools(Some(&w), Some(Path::new(&probe)), || {
        let times = (|| -> std::io::Result<Vec<i64>> {
            let mut f = frames::open(&clip, None, None)?;
            let mut times = Vec::new();
            while let Some(fr) = f.next_frame()? {
                times.push(fr.t);
            }
            Ok(times)
        })();
        (times.map_err(|e| e.to_string()), capture(&clip, clean(None), None, None, 64), capture(&clip, clean(Some(30.0)), None, None, 64))
    });
    assert_eq!(times, Ok((0..10).map(|k| (k as f64 * 1e6 / 30.0).round() as i64).collect::<Vec<_>>()), "frames without showinfo");
    let (c, set) = (c.unwrap(), set.unwrap());
    assert!(anomalies(&c).contains(&"presentation_times_unavailable".to_string()), "{}", c.report());
    assert!(!c.clean, "{}", c.report());
    assert!(set.clean, "fps= needs no presentation times: {}", set.report());
    std::fs::remove_dir_all(&dir).unwrap();
}

#[cfg(unix)]
#[test]
fn missing_presentation_times_fail_with_a_named_error() {
    let _env = lock();
    let dir = scratch("nopts");
    let clip = clip(&dir);
    let probe = frames::ffprobe();
    let w = wrapper(&dir, "\"$REAL\" \"$@\" 2> >(sed -u 's/ pts: *[0-9-]* / pts:NOPTS /' >&2)\nrc=$?\nwait\nexit $rc");
    let e = with_tools(Some(&w), Some(Path::new(&probe)), || {
        let mut f = frames::open(&clip, None, None).unwrap();
        f.next_frame().err().map(|e| e.to_string()).unwrap_or_default()
    });
    assert!(e.contains("missing presentation time for frame 0"), "{e:?}");
    std::fs::remove_dir_all(&dir).unwrap();
}
