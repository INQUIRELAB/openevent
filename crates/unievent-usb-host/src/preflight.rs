use super::*;
use std::io;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

pub const RELAUNCHED: &str = "EVENT_VISION_SDK_USB_RELAUNCHED";
pub const SETTLE_POLLS: u32 = 40;
pub const SETTLE_PAUSE: Duration = Duration::from_millis(250);

static DECLINED: AtomicBool = AtomicBool::new(false);

#[derive(Clone, Debug, PartialEq)]
pub enum Ready {
    Absent,
    Ready,
    NeedsSetup(Vec<String>),
    StaleSession,
}

pub fn classify_linux(s: &Linux) -> Ready {
    if s.devices.is_empty() {
        return Ready::Absent;
    }
    let steps = plan_linux(s);
    let usbfs_low = steps.iter().any(|x| matches!(x, Step::RaiseUsbfs(_)));
    if s.devices.iter().all(|d| d.process_can) && !usbfs_low {
        return Ready::Ready;
    }
    if steps.is_empty() {
        return Ready::StaleSession;
    }
    Ready::NeedsSetup(steps.iter().map(|x| format!("{x:?}")).collect())
}

pub fn classify_listed(found: usize) -> Ready {
    if found == 0 { Ready::Absent } else { Ready::Ready }
}

pub fn classify_windows(devs: &[WinDevice], elsewhere: &[String]) -> Ready {
    if devs.is_empty() {
        return Ready::Absent;
    }
    let moved = port_moves(devs, elsewhere);
    let todo: Vec<String> = devs
        .iter()
        .filter(|d| needs_bind(d))
        .map(|d| match moved.iter().find(|(n, _)| *n == d.instance) {
            Some((n, old)) => format!("{n}: a new port for the camera set up on {old}"),
            None => format!("{} on {}", d.instance, d.service.as_deref().unwrap_or("no driver")),
        })
        .collect();
    if todo.is_empty() { Ready::Ready } else { Ready::NeedsSetup(todo) }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Elevation {
    Done,
    Declined,
    Failed(String),
}

#[derive(Clone, Debug, PartialEq)]
pub enum Blocked {
    Absent(String),
    Busy(String),
    Declined(String),
    Stale(String),
    Failed(String),
}

impl std::fmt::Display for Blocked {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Blocked::Absent(s) | Blocked::Busy(s) | Blocked::Declined(s) | Blocked::Stale(s) | Blocked::Failed(s) => f.write_str(s),
        }
    }
}

impl std::error::Error for Blocked {}

impl From<Blocked> for io::Error {
    fn from(b: Blocked) -> io::Error {
        let kind = match b {
            Blocked::Absent(_) => io::ErrorKind::NotFound,
            Blocked::Busy(_) => io::ErrorKind::ResourceBusy,
            Blocked::Declined(_) | Blocked::Stale(_) => io::ErrorKind::PermissionDenied,
            Blocked::Failed(_) => io::ErrorKind::Other,
        };
        io::Error::new(kind, b)
    }
}

pub trait Host {
    fn state(&mut self) -> Result<Ready, String>;
    fn provision(&mut self) -> Elevation;
    fn relaunch(&mut self) -> Result<(), String>;
    fn pause(&mut self, d: Duration);
    fn fix_line(&self) -> String;
}

pub fn declined() -> bool {
    DECLINED.load(Ordering::Acquire)
}

pub fn reset_declined() {
    DECLINED.store(false, Ordering::Release);
}

fn stale(host: &mut dyn Host) -> Blocked {
    let fix = format!("log out and back in, or run `newgrp {GROUP}` and start again");
    if std::env::var_os("EVENT_VISION_SDK_USB_RELAUNCHED").is_some() {
        return Blocked::Stale(format!("the camera is set up, but this process still lacks the {GROUP} group after a relaunch; fix: {fix}"));
    }
    match host.relaunch() {
        Ok(()) => Blocked::Stale(format!("the camera is set up; this process must restart to gain the {GROUP} group; fix: {fix}")),
        Err(e) => Blocked::Stale(format!("the camera is set up, but this login session lacks the {GROUP} group ({e}); fix: {fix}")),
    }
}

fn busy(e: &io::Error) -> Blocked {
    Blocked::Busy(format!("the camera is present and set up, but it cannot be opened: {e}; fix: close the other program using it (Studio, a capture) and try again"))
}

pub fn open_ready<T>(host: &mut dyn Host, mut open: impl FnMut() -> io::Result<T>) -> Result<T, Blocked> {
    let first = match open() {
        Ok(t) => return Ok(t),
        Err(e) => e,
    };
    let fix = host.fix_line();
    let missing = match host.state().map_err(|e| Blocked::Failed(format!("cannot read the USB host state: {e}; open failed with: {first}")))? {
        Ready::Absent => return Err(Blocked::Absent(format!("no camera with USB id {VENDOR:04x}:{PRODUCT:04x} is plugged in; fix: {PLUG}"))),
        Ready::Ready => return Err(busy(&first)),
        Ready::StaleSession => return Err(stale(host)),
        Ready::NeedsSetup(m) => m,
    };
    if declined() {
        return Err(Blocked::Declined(format!("the camera needs the one-time host step ({}), and administrator rights were declined earlier in this process; fix: {fix}", missing.join(", "))));
    }
    eprintln!("the camera needs the one-time host step ({}); asking for administrator rights once", missing.join(", "));
    match host.provision() {
        Elevation::Done => {}
        Elevation::Declined => {
            DECLINED.store(true, Ordering::Release);
            return Err(Blocked::Declined(format!("administrator rights were declined, nothing changed; fix: {fix}")));
        }
        Elevation::Failed(e) => return Err(Blocked::Failed(format!("the host step failed: {e}; fix: {fix}"))),
    }
    let mut last = None;
    for _ in 0..SETTLE_POLLS {
        match host.state() {
            Ok(Ready::Ready) => match open() {
                Ok(t) => return Ok(t),
                Err(e) => last = Some(e),
            },
            Ok(Ready::StaleSession) => return Err(stale(host)),
            Ok(_) | Err(_) => {}
        }
        host.pause(SETTLE_PAUSE);
    }
    Err(match last {
        Some(e) => busy(&e),
        None => Blocked::Failed(format!("the host step ran, but the camera is still not usable ({}); fix: {fix}, then `event-vision-sdk doctor usb`", missing.join(", "))),
    })
}

#[derive(Clone, Debug, PartialEq)]
pub struct Helper {
    pub program: PathBuf,
    pub prefix: Vec<String>,
}

impl Helper {
    pub fn this_exe() -> io::Result<Helper> {
        Ok(Helper { program: std::env::current_exe()?, prefix: Vec::new() })
    }

    pub fn args(&self, rest: &[&str]) -> Vec<String> {
        self.prefix.iter().cloned().chain(rest.iter().map(|s| s.to_string())).collect()
    }
}

pub fn quote_windows(a: &str) -> String {
    if !a.is_empty() && !a.contains([' ', '\t', '"']) {
        return a.to_string();
    }
    format!("\"{}\"", a.replace('"', "\\\""))
}

pub fn quote_sh(a: &str) -> String {
    format!("'{}'", a.replace('\'', "'\\''"))
}

pub fn relaunch_command(group: &str, argv: &[String]) -> Vec<String> {
    let line = std::iter::once("exec".to_string()).chain(argv.iter().map(|a| quote_sh(a))).collect::<Vec<_>>().join(" ");
    vec!["sg".into(), group.into(), "-c".into(), line]
}

fn temp_result() -> PathBuf {
    let n = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
    std::env::temp_dir().join(format!("event-vision-sdk-usb-preflight-{}-{n}.txt", std::process::id()))
}

pub fn read_result(path: &std::path::Path, code: Option<i32>) -> Elevation {
    let text = std::fs::read_to_string(path).ok();
    let _ = std::fs::remove_file(path);
    match (text, code) {
        (None, _) => Elevation::Declined,
        (Some(t), Some(0)) if !t.lines().any(|l| l.starts_with("FAILED")) => Elevation::Done,
        (Some(t), c) => Elevation::Failed(format!("{} (exit {c:?})", t.trim())),
    }
}

pub struct RealHost {
    pub helper: Helper,
    pub relaunch_argv: Option<Vec<String>>,
}

impl RealHost {
    pub fn for_this_exe() -> io::Result<RealHost> {
        let argv: Vec<String> = std::iter::once(std::env::current_exe()?.display().to_string()).chain(std::env::args().skip(1)).collect();
        Ok(RealHost { helper: Helper::this_exe()?, relaunch_argv: Some(argv) })
    }
}

#[cfg(target_os = "linux")]
impl Host for RealHost {
    fn state(&mut self) -> Result<Ready, String> {
        Ok(classify_linux(&linux::probe(None)))
    }

    fn provision(&mut self) -> Elevation {
        let out = temp_result();
        let user = std::env::var("USER").ok().filter(|u| !u.is_empty());
        let mut rest = vec!["setup", "usb", "--as-root", "--result"];
        let out_s = out.display().to_string();
        rest.push(&out_s);
        if let Some(u) = &user {
            rest.extend(["--user", u.as_str()]);
        }
        let mut c = std::process::Command::new("sudo");
        c.arg("--").arg(&self.helper.program).args(self.helper.args(&rest));
        match c.status() {
            Ok(st) => read_result(&out, st.code()),
            Err(e) => Elevation::Failed(format!("sudo: {e}")),
        }
    }

    fn relaunch(&mut self) -> Result<(), String> {
        use std::os::unix::process::CommandExt;
        let argv = self.relaunch_argv.clone().ok_or("this caller cannot be restarted in place")?;
        let cmd = relaunch_command(GROUP, &argv);
        eprintln!("restarting once with the {GROUP} group: {}", argv.join(" "));
        let e = std::process::Command::new(&cmd[0]).args(&cmd[1..]).env(RELAUNCHED, "1").exec();
        Err(format!("sg: {e}"))
    }

    fn pause(&mut self, d: Duration) {
        std::thread::sleep(d);
    }

    fn fix_line(&self) -> String {
        format!("sudo {} setup usb", cmd())
    }
}

#[cfg(windows)]
impl Host for RealHost {
    fn state(&mut self) -> Result<Ready, String> {
        Ok(classify_windows(&windows::probe()?, &windows::elsewhere()?))
    }

    fn provision(&mut self) -> Elevation {
        let out = temp_result();
        let out_s = out.display().to_string();
        let params = self.helper.args(&["setup", "usb", "--elevated", "--result", &out_s]).iter().map(|a| quote_windows(a)).collect::<Vec<_>>().join(" ");
        match windows::elevated_program(&self.helper.program, &params) {
            Ok(None) => {
                let _ = std::fs::remove_file(&out);
                Elevation::Declined
            }
            Ok(Some(code)) => read_result(&out, Some(code as i32)),
            Err(e) => Elevation::Failed(e),
        }
    }

    fn relaunch(&mut self) -> Result<(), String> {
        Err("Windows grants WinUSB access without a group".into())
    }

    fn pause(&mut self, d: Duration) {
        std::thread::sleep(d);
    }

    fn fix_line(&self) -> String {
        format!("{} setup usb   (one administrator prompt)", cmd())
    }
}

#[cfg(not(any(target_os = "linux", windows)))]
impl Host for RealHost {
    fn state(&mut self) -> Result<Ready, String> {
        let found = unievent_backend_imx636::usb::UsbLink::list().map_err(|e| format!("listing USB devices: {e}"))?;
        Ok(classify_listed(found.len()))
    }

    fn provision(&mut self) -> Elevation {
        Elevation::Done
    }

    fn relaunch(&mut self) -> Result<(), String> {
        Err("not needed on this OS".into())
    }

    fn pause(&mut self, d: Duration) {
        std::thread::sleep(d);
    }

    fn fix_line(&self) -> String {
        "replug the camera".into()
    }
}

pub fn open_on_this_host<T>(open: impl FnMut() -> io::Result<T>) -> io::Result<T> {
    let mut host = RealHost::for_this_exe()?;
    open_ready(&mut host, open).map_err(io::Error::from)
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::rc::Rc;

    #[derive(Default)]
    pub struct World {
        pub states: Vec<Ready>,
        pub provision: Vec<Elevation>,
        pub prompts: u32,
        pub relaunches: u32,
        pub opens: u32,
        pub open_ok_after: Option<u32>,
        pub open_kind: Option<io::ErrorKind>,
    }

    pub struct Fake(pub Rc<RefCell<World>>);

    impl Host for Fake {
        fn state(&mut self) -> Result<Ready, String> {
            let mut w = self.0.borrow_mut();
            Ok(if w.states.len() > 1 { w.states.remove(0) } else { w.states[0].clone() })
        }

        fn provision(&mut self) -> Elevation {
            let mut w = self.0.borrow_mut();
            w.prompts += 1;
            if w.provision.is_empty() { Elevation::Done } else { w.provision.remove(0) }
        }

        fn relaunch(&mut self) -> Result<(), String> {
            self.0.borrow_mut().relaunches += 1;
            Err("fake host does not exec".into())
        }

        fn pause(&mut self, _d: Duration) {}

        fn fix_line(&self) -> String {
            "sudo event-vision-sdk setup usb".into()
        }
    }

    pub fn world(states: Vec<Ready>, open_ok_after: Option<u32>) -> (Rc<RefCell<World>>, Fake) {
        let w = Rc::new(RefCell::new(World { states, open_ok_after, ..World::default() }));
        (w.clone(), Fake(w))
    }

    pub fn opener(w: Rc<RefCell<World>>) -> impl FnMut() -> io::Result<&'static str> {
        move || {
            let mut w = w.borrow_mut();
            w.opens += 1;
            match w.open_ok_after {
                Some(n) if w.opens > n => Ok("camera"),
                _ => Err(io::Error::new(w.open_kind.unwrap_or(io::ErrorKind::PermissionDenied), "fake open refused")),
            }
        }
    }

    static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

    pub fn serial() -> std::sync::MutexGuard<'static, ()> {
        let g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        reset_declined();
        g
    }

    fn needs() -> Ready {
        Ready::NeedsSetup(vec!["WriteRule".into()])
    }

    #[test]
    fn a_ready_camera_opens_without_any_prompt() {
        let _g = serial();
        let (w, mut h) = world(vec![Ready::Ready], Some(0));
        assert_eq!(open_ready(&mut h, opener(w.clone())), Ok("camera"));
        assert_eq!((w.borrow().prompts, w.borrow().opens), (0, 1));
    }

    #[test]
    fn first_use_runs_the_helper_once_waits_and_opens_in_the_parent() {
        let _g = serial();
        let (w, mut h) = world(vec![needs(), needs(), Ready::Absent, Ready::Ready], Some(1));
        assert_eq!(open_ready(&mut h, opener(w.clone())), Ok("camera"), "PREFLIGHT_MUST_PROVISION_THEN_OPEN");
        assert_eq!(w.borrow().prompts, 1, "PREFLIGHT_MUST_PROMPT_ONCE");
        assert_eq!(w.borrow().opens, 2, "the parent opens again after the helper");
    }

    #[test]
    fn a_host_with_no_setup_step_reads_absent_when_no_camera_is_listed_and_ready_when_one_is() {
        assert_eq!([0, 1, 2].map(classify_listed), [Ready::Absent, Ready::Ready, Ready::Ready]);
        let _g = serial();
        let (w, mut h) = world(vec![classify_listed(0)], None);
        assert!(matches!(open_ready(&mut h, opener(w.clone())), Err(Blocked::Absent(_))), "PREFLIGHT_MUST_READ_AN_UNLISTED_CAMERA_AS_ABSENT");
        let (w, mut h) = world(vec![classify_listed(1)], None);
        assert!(matches!(open_ready(&mut h, opener(w.clone())), Err(Blocked::Busy(_))), "a listed camera that cannot open is busy");
        assert_eq!(w.borrow().prompts, 0);
    }

    #[test]
    fn an_absent_camera_is_not_missing_setup_and_never_prompts() {
        let _g = serial();
        let (w, mut h) = world(vec![Ready::Absent], None);
        let e = open_ready(&mut h, opener(w.clone())).unwrap_err();
        assert!(matches!(e, Blocked::Absent(_)), "PREFLIGHT_MUST_TELL_ABSENT_FROM_SETUP: {e}");
        assert_eq!(w.borrow().prompts, 0);
        assert_eq!(io::Error::from(e).kind(), io::ErrorKind::NotFound);
    }

    #[test]
    fn a_busy_camera_is_not_missing_setup_and_never_prompts() {
        let _g = serial();
        let (w, mut h) = world(vec![Ready::Ready], None);
        w.borrow_mut().open_kind = Some(io::ErrorKind::ResourceBusy);
        let e = open_ready(&mut h, opener(w.clone())).unwrap_err();
        assert!(matches!(e, Blocked::Busy(_)), "PREFLIGHT_MUST_TELL_BUSY_FROM_SETUP: {e}");
        assert!(e.to_string().contains("close the other program"), "{e}");
        assert_eq!(w.borrow().prompts, 0);
    }

    #[test]
    fn after_a_denial_the_process_never_prompts_again_and_prints_the_fix() {
        let _g = serial();
        let (w, mut h) = world(vec![needs()], None);
        w.borrow_mut().provision = vec![Elevation::Declined];
        let e = open_ready(&mut h, opener(w.clone())).unwrap_err();
        assert!(matches!(e, Blocked::Declined(_)) && e.to_string().contains("fix: sudo event-vision-sdk setup usb"), "{e}");
        for _ in 0..3 {
            let e = open_ready(&mut h, opener(w.clone())).unwrap_err();
            assert!(matches!(e, Blocked::Declined(_)), "PREFLIGHT_MUST_NOT_PROMPT_AFTER_A_DENIAL: {e}");
            assert_eq!(e.to_string().lines().count(), 1, "one line: {e}");
        }
        assert_eq!(w.borrow().prompts, 1, "exactly one prompt in the process");
        reset_declined();
    }

    #[test]
    fn a_failed_helper_reports_its_error_and_the_fix() {
        let _g = serial();
        let (w, mut h) = world(vec![needs()], None);
        w.borrow_mut().provision = vec![Elevation::Failed("udevadm exited with 1".into())];
        let e = open_ready(&mut h, opener(w.clone())).unwrap_err();
        assert!(matches!(e, Blocked::Failed(_)) && e.to_string().contains("udevadm exited with 1") && e.to_string().contains("fix:"), "{e}");
    }

    #[test]
    fn a_stale_login_group_relaunches_instead_of_prompting() {
        let _g = serial();
        let (w, mut h) = world(vec![Ready::StaleSession], None);
        let e = open_ready(&mut h, opener(w.clone())).unwrap_err();
        assert!(matches!(e, Blocked::Stale(_)) && e.to_string().contains("newgrp plugdev"), "{e}");
        assert_eq!((w.borrow().prompts, w.borrow().relaunches), (0, 1), "PREFLIGHT_MUST_RELAUNCH_FOR_NEW_GROUPS");
        let (w, mut h) = world(vec![needs(), Ready::StaleSession], None);
        let e = open_ready(&mut h, opener(w.clone())).unwrap_err();
        assert!(matches!(e, Blocked::Stale(_)), "{e}");
        assert_eq!((w.borrow().prompts, w.borrow().relaunches), (1, 1), "setup that added the group relaunches once");
    }

    #[test]
    fn a_helper_that_changes_nothing_ends_in_a_bounded_failure() {
        let _g = serial();
        let (w, mut h) = world(vec![needs()], None);
        let e = open_ready(&mut h, opener(w.clone())).unwrap_err();
        assert!(matches!(e, Blocked::Failed(_)) && e.to_string().contains("doctor usb"), "{e}");
        assert_eq!(w.borrow().prompts, 1);
    }

    #[test]
    fn linux_states_classify_into_absent_ready_setup_and_stale() {
        let ok = Linux { rule: Some(udev_rule()), usbfs_mb: Some(16), user: Some("pi".into()), group_gid: Some(46), user_in_group: true, devices: vec![Node { path: "/dev/bus/usb/002/003".into(), mode: 0o20660, gid: 46, process_can: true }] };
        assert_eq!(classify_linux(&ok), Ready::Ready);
        assert_eq!(classify_linux(&Linux { devices: vec![], ..ok.clone() }), Ready::Absent);
        let mut stale = ok.clone();
        stale.devices[0].process_can = false;
        assert_eq!(classify_linux(&stale), Ready::StaleSession, "PREFLIGHT_MUST_TELL_A_STALE_SESSION");
        let fresh = Linux { rule: None, user_in_group: false, devices: vec![Node { path: "/dev/bus/usb/001/004".into(), mode: 0o20664, gid: 0, process_can: false }], ..ok.clone() };
        assert!(matches!(classify_linux(&fresh), Ready::NeedsSetup(m) if m.contains(&"WriteRule".to_string())));
        let mut open_but_low = ok.clone();
        open_but_low.usbfs_mb = Some(4);
        assert!(matches!(classify_linux(&open_but_low), Ready::NeedsSetup(_)));
        let mut jetson = fresh.clone();
        jetson.devices[0].process_can = true;
        assert_eq!(classify_linux(&jetson), Ready::Ready, "a node another rule already opens needs no prompt");
    }

    #[test]
    fn windows_states_classify_by_the_bound_driver() {
        let dev = |svc: Option<&str>| WinDevice { instance: "USB\\VID_1409&PID_8E00\\6&2BDE9669&0&6".into(), description: "UE-39B0XCP".into(), service: svc.map(Into::into), problem: None };
        assert_eq!(classify_windows(&[], &[]), Ready::Absent);
        assert_eq!(classify_windows(&[dev(Some("WinUSB"))], &[]), Ready::Ready);
        assert!(matches!(classify_windows(&[dev(Some("ueyeusb"))], &[]), Ready::NeedsSetup(m) if m[0].contains("ueyeusb")));
        assert!(matches!(classify_windows(&[dev(None)], &[]), Ready::NeedsSetup(_)));
    }

    #[test]
    fn the_helper_and_the_relaunch_quote_every_argument() {
        assert_eq!(quote_windows("C:\\Users\\Some User\\a.txt"), "\"C:\\Users\\Some User\\a.txt\"");
        assert_eq!(quote_windows("usb"), "usb");
        let c = relaunch_command("plugdev", &["/opt/x y/event-vision-sdk".into(), "it's".into()]);
        assert_eq!(c[..3], ["sg", "plugdev", "-c"]);
        assert_eq!(c[3], "exec '/opt/x y/event-vision-sdk' 'it'\\''s'");
        let h = Helper { program: "/usr/bin/python3".into(), prefix: vec!["-c".into(), "code".into()] };
        assert_eq!(h.args(&["setup", "usb"]), ["-c", "code", "setup", "usb"]);
    }

    #[test]
    fn the_helper_result_tells_denial_from_failure() {
        let p = std::env::temp_dir().join(format!("event-vision-sdk-usb-result-test-{}", std::process::id()));
        assert_eq!(read_result(&p, Some(1)), Elevation::Declined, "no result file: the helper never ran");
        std::fs::write(&p, "ok").unwrap();
        assert_eq!(read_result(&p, Some(0)), Elevation::Done);
        std::fs::write(&p, "FAILED udevadm").unwrap();
        assert!(matches!(read_result(&p, Some(1)), Elevation::Failed(e) if e.contains("udevadm")));
        assert!(!p.exists());
    }

    #[test]
    fn a_port_move_is_detected_and_bound_by_the_same_first_use_prompt() {
        let _g = serial();
        let old = r"USB\VID_1409&PID_8E00\6&2BDE9669&0&6".to_string();
        let new = WinDevice { instance: r"USB\VID_1409&PID_8E00\6&11AA22BB&0&3".into(), description: "UE-39B0XCP".into(), service: None, problem: None };
        let r = classify_windows(&[new.clone()], &[old.clone()]);
        assert!(matches!(&r, Ready::NeedsSetup(m) if m[0].contains("a new port for the camera set up on") && m[0].contains("6&11AA22BB")), "PORT_MOVE_MUST_BE_NAMED: {r:?}");
        let bound_here = WinDevice { instance: old.clone(), service: Some("WinUSB".into()), ..new.clone() };
        assert_eq!(port_moves(&[bound_here.clone()], &[]), vec![]);
        assert_eq!(port_moves(&[new.clone(), bound_here], &[old.clone()]), vec![(new.instance.clone(), old.clone())], "only the unbound new port is bound");
        let (w, mut h) = world(vec![r, Ready::Ready], Some(1));
        assert_eq!(open_ready(&mut h, opener(w.clone())), Ok("camera"), "PORT_MOVE_MUST_BE_BOUND_ON_FIRST_USE");
        assert_eq!(w.borrow().prompts, 1);
    }

    #[test]
    fn a_port_move_on_linux_needs_nothing_new() {
        let ok = Linux { rule: Some(udev_rule()), usbfs_mb: Some(16), user: Some("pi".into()), group_gid: Some(46), user_in_group: true, devices: vec![Node { path: "/dev/bus/usb/004/009".into(), mode: 0o20660, gid: 46, process_can: true }] };
        assert_eq!(classify_linux(&ok), Ready::Ready, "the rule matches vendor and product on every port");
    }
}
