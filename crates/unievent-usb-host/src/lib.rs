#![allow(dead_code)]

pub mod preflight;

use unievent_backend_imx636::protocol::{PRODUCT, TRANSFER_BYTES, VENDOR};
use unievent_backend_imx636::usb::IN_FLIGHT;

pub type R = Result<(), Box<dyn std::error::Error>>;

#[derive(Debug)]
pub struct Usage(pub String);
impl std::fmt::Display for Usage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for Usage {}

#[derive(Debug)]
pub struct Status(pub i32);
impl std::fmt::Display for Status {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "exit status {}", self.0)
    }
}
impl std::error::Error for Status {}

pub fn main_status(args: &[String]) -> i32 {
    match run(args) {
        Ok(()) => 0,
        Err(e) => match (e.downcast_ref::<Status>(), e.downcast_ref::<Usage>()) {
            (Some(s), _) => s.0,
            (_, Some(u)) => {
                eprintln!("error: {u}");
                2
            }
            _ => {
                eprintln!("error: {e}");
                1
            }
        },
    }
}

fn result_flag<'a>(flags: &[&'a str]) -> Option<&'a str> {
    flags.windows(2).find(|w| w[0] == "--result").map(|w| w[1])
}

pub const CAMERAS: &[(u16, u16, &str)] = &[(VENDOR, PRODUCT, "IDS uEye EVS XCP-E/XLS-E (Sony IMX636)")];
pub const RULE_PATH: &str = "/etc/udev/rules.d/70-event-vision-sdk-usb.rules";
pub const GROUP: &str = "plugdev";
pub const USBFS: &str = "/sys/module/usbcore/parameters/usbfs_memory_mb";
pub const SIZED_FOR: u32 = 4;

pub fn usbfs_need_mb() -> u32 {
    (IN_FLIGHT * TRANSFER_BYTES).div_ceil(1 << 20) as u32 * SIZED_FOR
}

pub fn udev_rule() -> String {
    let need = usbfs_need_mb();
    let mut s = format!("# Written by `event-vision-sdk setup usb`. Undo: sudo rm {RULE_PATH} && sudo udevadm control --reload-rules\n");
    for (v, p, name) in CAMERAS {
        let m = format!("SUBSYSTEM==\"usb\", ENV{{DEVTYPE}}==\"usb_device\", ATTR{{idVendor}}==\"{v:04x}\", ATTR{{idProduct}}==\"{p:04x}\"");
        s += &format!("# {name}\n{m}, MODE=\"0660\", GROUP=\"{GROUP}\", TAG+=\"uaccess\"\n");
        s += &format!("ACTION==\"add\", {m}, RUN+=\"/bin/sh -c 'f={USBFS}; v=$$(cat $$f); [ $$v -eq 0 ] || [ $$v -ge {need} ] || echo {need} > $$f'\"\n");
    }
    s
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Node {
    pub path: String,
    pub mode: u32,
    pub gid: u32,
    pub process_can: bool,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Linux {
    pub rule: Option<String>,
    pub usbfs_mb: Option<u32>,
    pub user: Option<String>,
    pub group_gid: Option<u32>,
    pub user_in_group: bool,
    pub devices: Vec<Node>,
}

impl Linux {
    fn grants(&self, n: &Node) -> bool {
        n.mode & 0o006 == 0o006 || (Some(n.gid) == self.group_gid && n.mode & 0o060 == 0o060)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Step {
    WriteRule,
    ReloadRules,
    CreateGroup,
    AddUser(String),
    RaiseUsbfs(u32),
    Trigger,
}

pub fn plan_linux(s: &Linux) -> Vec<Step> {
    let mut steps = Vec::new();
    let rule_ok = s.rule.as_deref() == Some(udev_rule().as_str());
    if !rule_ok {
        steps.extend([Step::WriteRule, Step::ReloadRules]);
    }
    if s.group_gid.is_none() {
        steps.push(Step::CreateGroup);
    }
    if let Some(u) = s.user.as_ref().filter(|u| u.as_str() != "root" && !s.user_in_group) {
        steps.push(Step::AddUser(u.clone()));
    }
    let need = usbfs_need_mb();
    if s.usbfs_mb.is_some_and(|v| v != 0 && v < need) {
        steps.push(Step::RaiseUsbfs(need));
    }
    if !rule_ok || s.devices.iter().any(|d| !s.grants(d)) {
        steps.push(Step::Trigger);
    }
    steps
}

pub fn group_membership(etc_group: &str, etc_passwd: &str, group: &str, user: &str) -> (Option<u32>, bool) {
    let Some(f) = etc_group.lines().map(|l| l.split(':').collect::<Vec<_>>()).find(|f| f.len() >= 3 && f[0] == group) else {
        return (None, false);
    };
    let gid = f[2].parse().ok();
    let listed = f.get(3).is_some_and(|m| m.split(',').any(|m| m.trim() == user));
    let primary = etc_passwd.lines().map(|l| l.split(':').collect::<Vec<_>>()).any(|p| p.len() >= 4 && p[0] == user && p[3].parse().ok() == gid);
    (gid, listed || primary)
}

#[derive(Clone, Debug, PartialEq)]
pub struct Finding {
    pub ok: bool,
    pub what: String,
    pub fix: Option<String>,
}

fn ok(what: impl Into<String>) -> Finding {
    Finding { ok: true, what: what.into(), fix: None }
}

fn bad(what: impl Into<String>, fix: impl Into<String>) -> Finding {
    Finding { ok: false, what: what.into(), fix: Some(fix.into()) }
}

const PLUG: &str = "plug the camera into a USB 3 port with a USB 3 cable";

pub fn doctor_linux(s: &Linux, cmd: &str) -> Vec<Finding> {
    let setup = format!("sudo {cmd} setup usb");
    let need = usbfs_need_mb();
    let mut f = Vec::new();
    if s.devices.is_empty() {
        f.push(bad(format!("device: no camera with USB id {VENDOR:04x}:{PRODUCT:04x} on the bus"), PLUG));
    }
    f.push(match s.rule.as_deref() {
        Some(r) if r == udev_rule() => ok(format!("udev rule: {RULE_PATH} current")),
        Some(_) => bad(format!("udev rule: {RULE_PATH} is out of date"), setup.clone()),
        None => bad(format!("udev rule: {RULE_PATH} missing"), setup.clone()),
    });
    match (&s.user, s.group_gid) {
        (_, None) => f.push(bad(format!("group: {GROUP} does not exist"), setup.clone())),
        (Some(u), Some(_)) if u != "root" && !s.user_in_group => f.push(bad(format!("group: {u} is not in {GROUP}"), setup.clone())),
        (Some(u), Some(_)) => f.push(ok(format!("group: {u} in {GROUP}"))),
        (None, Some(_)) => {}
    }
    for d in &s.devices {
        let mode = format!("mode {:o}, gid {}", d.mode & 0o777, d.gid);
        f.push(if d.process_can {
            ok(format!("device: {} ({mode}): this process can open it", d.path))
        } else if s.grants(d) {
            bad(format!("device: {} ({mode}): the rule grants it, this login session lacks the group", d.path), format!("log out and back in (or run `newgrp {GROUP}`)"))
        } else if s.rule.as_deref() == Some(udev_rule().as_str()) {
            bad(format!("device: {} ({mode}): the rule has not been applied to it", d.path), "sudo udevadm trigger --subsystem-match=usb --action=add (or replug the camera)")
        } else {
            bad(format!("device: {} ({mode}): no permission", d.path), setup.clone())
        });
    }
    f.push(match s.usbfs_mb {
        None => ok("transfer memory: usbfs_memory_mb not exposed by this kernel"),
        Some(0) => ok("transfer memory: usbfs_memory_mb 0 (no limit)"),
        Some(v) if v >= need => ok(format!("transfer memory: usbfs_memory_mb {v} (>= {need} for {SIZED_FOR} cameras of {IN_FLIGHT} x {} KiB in flight)", TRANSFER_BYTES >> 10)),
        Some(v) => bad(format!("transfer memory: usbfs_memory_mb {v} (< {need} for {SIZED_FOR} cameras of {IN_FLIGHT} x {} KiB in flight)", TRANSFER_BYTES >> 10), setup),
    });
    f
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct WinDevice {
    pub instance: String,
    pub description: String,
    pub service: Option<String>,
    pub problem: Option<u32>,
}

pub fn needs_bind(d: &WinDevice) -> bool {
    !d.service.as_deref().is_some_and(|s| s.eq_ignore_ascii_case("winusb"))
}

pub fn undo_line(cmd: &str) -> String {
    format!("{cmd} setup usb --undo   (restores the recorded drivers; one administrator prompt)")
}

pub const WINUSB_INF: &str = "winusb.inf";
pub const WINUSB_SECTION: &str = "WINUSB";

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Binding {
    pub instance: String,
    pub service: Option<String>,
    pub inf: Option<String>,
    pub section: Option<String>,
    pub provider: Option<String>,
    pub class: Option<String>,
    pub class_guid: Option<String>,
    pub version: Option<String>,
    pub matching_id: Option<String>,
}

impl Binding {
    fn fields(&self) -> [(&'static str, &Option<String>); 8] {
        [("service", &self.service), ("inf", &self.inf), ("section", &self.section), ("provider", &self.provider), ("class", &self.class), ("class_guid", &self.class_guid), ("version", &self.version), ("matching_id", &self.matching_id)]
    }

    pub fn to_text(&self) -> String {
        let mut s = format!("instance={}\n", self.instance);
        for (k, v) in self.fields() {
            if let Some(v) = v {
                s += &format!("{k}={}\n", v.replace(['\n', '\r'], " "));
            }
        }
        s
    }

    pub fn parse(text: &str) -> Option<Binding> {
        let mut b = Binding::default();
        for l in text.lines() {
            let (k, v) = l.split_once('=')?;
            let v = Some(v.to_string());
            match k {
                "instance" => b.instance = v?,
                "service" => b.service = v,
                "inf" => b.inf = v,
                "section" => b.section = v,
                "provider" => b.provider = v,
                "class" => b.class = v,
                "class_guid" => b.class_guid = v,
                "version" => b.version = v,
                "matching_id" => b.matching_id = v,
                _ => {}
            }
        }
        (!b.instance.is_empty()).then_some(b)
    }

    pub fn summary(&self) -> String {
        match (&self.inf, &self.service) {
            (None, None) => "no driver".into(),
            (inf, svc) => format!("{} from {} by {}, class {}", svc.as_deref().unwrap_or("no service"), inf.as_deref().unwrap_or("an unrecorded INF"), self.provider.as_deref().unwrap_or("an unknown provider"), self.class.as_deref().unwrap_or("unknown")),
        }
    }
}

pub fn record_file(instance: &str) -> String {
    let safe: String = instance.chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '_' }).collect();
    format!("{safe}.binding")
}

pub fn same_inf(a: &str, b: &str) -> bool {
    let name = |s: &str| s.rsplit(['\\', '/']).next().unwrap_or(s).to_ascii_lowercase();
    name(a) == name(b)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Route {
    Device = 0,
    Compatible = 1,
    Global = 2,
}

pub trait WinBind {
    fn before(&mut self) -> Binding;
    fn record(&mut self, b: &Binding) -> Result<String, String>;
    fn has_node(&mut self, route: Route) -> Result<bool, String>;
    fn install(&mut self, route: Route) -> Result<bool, u32>;
    fn service_now(&mut self) -> Result<Option<String>, String>;
}

pub fn install_routes(w: &mut dyn WinBind, routes: &[Route]) -> Result<(Route, bool), String> {
    let mut tried = Vec::new();
    for &r in routes {
        if !w.has_node(r)? {
            tried.push(format!("{r:?} list: no matching driver"));
            continue;
        }
        match w.install(r) {
            Ok(reboot) => return Ok((r, reboot)),
            Err(e) => tried.push(format!("{r:?} list: DiInstallDevice error {e}")),
        }
    }
    Err(tried.join("; "))
}

#[derive(Clone, Debug, PartialEq)]
pub enum Restore {
    NullDriver,
    Package { inf: String, section: String },
    Cannot(String),
}

pub fn restore_plan(b: &Binding, present: bool, inf_in_store: bool) -> Restore {
    if !present {
        return Restore::Cannot(format!("{}: not plugged in; plug the camera into the port it used and run undo again (the record is kept)", b.instance));
    }
    match (&b.inf, &b.section, &b.service) {
        (None, _, None) => Restore::NullDriver,
        (Some(inf), Some(section), _) if inf_in_store => Restore::Package { inf: inf.clone(), section: section.clone() },
        (Some(inf), _, _) if !inf_in_store => Restore::Cannot(format!("{}: the previous driver package {inf} ({}) is no longer in the driver store; reinstall it with the vendor's installer", b.instance, b.summary())),
        _ => Restore::Cannot(format!("{}: the previous driver ({}) was recorded without its INF section; reinstall it with the vendor's installer", b.instance, b.summary())),
    }
}

pub fn verify_restore(b: &Binding, now: Option<&str>) -> Result<String, String> {
    let same = match (b.service.as_deref(), now) {
        (None, None) => true,
        (Some(a), Some(n)) => a.eq_ignore_ascii_case(n),
        _ => false,
    };
    if same {
        Ok(format!("{}: restored {}", b.instance, b.summary()))
    } else {
        Err(format!("{}: asked to restore {}, but the device now runs {}", b.instance, b.summary(), now.unwrap_or("no driver")))
    }
}

pub fn bind_with(w: &mut dyn WinBind, instance: &str) -> Result<String, String> {
    let before = w.before();
    let note = w.record(&before)?;
    let (route, reboot) = install_routes(w, &[Route::Device, Route::Global]).map_err(|e| format!("{instance}: WinUSB not installed ({e}); fix: Device Manager > Update driver > Browse > Let me pick > Universal Serial Bus devices > WinUsb Device"))?;
    match w.service_now()? {
        Some(s) if s.eq_ignore_ascii_case("winusb") => Ok(format!("{instance}: WinUSB bound through the {route:?} driver list{}; {note}", if reboot { " (Windows asks for a restart)" } else { "" })),
        other => Err(format!("{instance}: after the install the driver is {other:?}, not WinUSB; {note}")),
    }
}

pub const LINUX_RECORD: &str = "/var/lib/event_vision_sdk/usb-setup.record";

#[derive(Clone, Debug, Default, PartialEq)]
pub struct LinuxRecord {
    pub rule_written: bool,
    pub rule_before: Option<String>,
    pub usbfs_before: Option<u32>,
    pub added_user: Option<String>,
    pub created_group: bool,
}

fn hex(s: &str) -> String {
    s.bytes().map(|b| format!("{b:02x}")).collect()
}

fn unhex(s: &str) -> Option<String> {
    let b: Option<Vec<u8>> = (0..s.len()).step_by(2).map(|i| s.get(i..i + 2).and_then(|x| u8::from_str_radix(x, 16).ok())).collect();
    String::from_utf8(b?).ok()
}

impl LinuxRecord {
    pub fn of(state: &Linux, steps: &[Step]) -> LinuxRecord {
        LinuxRecord {
            rule_written: steps.contains(&Step::WriteRule),
            rule_before: if steps.contains(&Step::WriteRule) { state.rule.clone() } else { None },
            usbfs_before: steps.iter().find(|x| matches!(x, Step::RaiseUsbfs(_))).and(state.usbfs_mb),
            added_user: steps.iter().find_map(|x| if let Step::AddUser(u) = x { Some(u.clone()) } else { None }),
            created_group: steps.contains(&Step::CreateGroup),
        }
    }

    pub fn merge(old: Option<LinuxRecord>, new: LinuxRecord) -> LinuxRecord {
        let Some(o) = old else { return new };
        LinuxRecord {
            rule_written: o.rule_written || new.rule_written,
            rule_before: if o.rule_written { o.rule_before } else { new.rule_before },
            usbfs_before: o.usbfs_before.or(new.usbfs_before),
            added_user: o.added_user.or(new.added_user),
            created_group: o.created_group || new.created_group,
        }
    }

    pub fn to_text(&self) -> String {
        let mut s = format!("rule_written={}\ncreated_group={}\n", self.rule_written, self.created_group);
        if let Some(r) = &self.rule_before {
            s += &format!("rule_before={}\n", hex(r));
        }
        if let Some(v) = self.usbfs_before {
            s += &format!("usbfs_before={v}\n");
        }
        if let Some(u) = &self.added_user {
            s += &format!("added_user={u}\n");
        }
        s
    }

    pub fn parse(text: &str) -> Option<LinuxRecord> {
        let mut r = LinuxRecord::default();
        for l in text.lines() {
            let (k, v) = l.split_once('=')?;
            match k {
                "rule_written" => r.rule_written = v == "true",
                "created_group" => r.created_group = v == "true",
                "rule_before" => r.rule_before = Some(unhex(v)?),
                "usbfs_before" => r.usbfs_before = Some(v.parse().ok()?),
                "added_user" => r.added_user = Some(v.to_string()),
                _ => {}
            }
        }
        Some(r)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Undo {
    RestoreRule(String),
    RemoveRule,
    ReloadRules,
    RemoveUser(String),
    DeleteGroup,
    SetUsbfs(u32),
    Trigger,
}

pub fn undo_plan_linux(r: &LinuxRecord) -> Vec<Undo> {
    let mut u = Vec::new();
    if r.rule_written {
        u.push(r.rule_before.clone().map_or(Undo::RemoveRule, Undo::RestoreRule));
        u.push(Undo::ReloadRules);
    }
    if let Some(user) = &r.added_user {
        u.push(Undo::RemoveUser(user.clone()));
    }
    if r.created_group {
        u.push(Undo::DeleteGroup);
    }
    if let Some(v) = r.usbfs_before {
        u.push(Undo::SetUsbfs(v));
    }
    if r.rule_written {
        u.push(Undo::Trigger);
    }
    u
}

pub fn port_moves(devs: &[WinDevice], elsewhere: &[String]) -> Vec<(String, String)> {
    let Some(old) = elsewhere.first() else { return Vec::new() };
    devs.iter().filter(|d| needs_bind(d) && !elsewhere.iter().any(|e| e.eq_ignore_ascii_case(&d.instance))).map(|d| (d.instance.clone(), old.clone())).collect()
}

pub fn doctor_windows(devs: &[WinDevice], cmd: &str) -> Vec<Finding> {
    let mut f = Vec::new();
    if devs.is_empty() {
        f.push(bad(format!("device: no camera with USB id {VENDOR:04x}:{PRODUCT:04x} present"), PLUG));
    }
    for d in devs {
        let name = format!("{} ({})", d.description, d.instance);
        f.push(match d.service.as_deref() {
            _ if !needs_bind(d) => ok(format!("driver: {name}: WinUSB")),
            None => bad(format!("driver: {name}: none bound"), format!("{cmd} setup usb   (one administrator prompt)")),
            Some(other) => bad(format!("driver: {name}: {other}, not WinUSB"), format!("{cmd} setup usb   (one administrator prompt; replaces {other} until undone)")),
        });
        if let Some(p) = d.problem.filter(|p| *p != 0) {
            f.push(bad(format!("device: {name}: Windows reports problem code {p}"), "replug the camera; if it stays, run setup again"));
        }
    }
    if devs.iter().any(|d| !needs_bind(d)) {
        f.push(ok("permissions: WinUSB lets any user open the camera, one program at a time"));
    }
    f.push(ok("transfer memory: WinUSB sets no host-wide limit (the Linux usbfs limit does not apply)"));
    f
}

fn print(findings: &[Finding]) -> bool {
    for x in findings {
        println!("{} {}", if x.ok { "ok  " } else { "FAIL" }, x.what);
        if let Some(fix) = &x.fix {
            println!("     fix: {fix}");
        }
    }
    findings.iter().all(|x| x.ok)
}

fn open_check() -> Vec<Finding> {
    match unievent_backend_imx636::usb::UsbLink::list() {
        Err(e) => vec![bad(format!("open: cannot list USB devices: {e}"), "run `event-vision-sdk doctor usb` again; if it stays, replug the camera")],
        Ok(found) => found.iter().map(|info| match unievent_backend_imx636::usb::UsbLink::open(info) {
            Ok(_) => ok(format!("open: bus {} address {}: opened and claimed interface 0 ({:?})", info.bus_id(), info.device_address(), info.speed())),
            Err(e) if e.kind() == std::io::ErrorKind::PermissionDenied => bad(format!("open: bus {} address {}: {e}", info.bus_id(), info.device_address()), "event-vision-sdk setup usb"),
            Err(e) => bad(format!("open: bus {} address {}: {e}", info.bus_id(), info.device_address()), "close any other program using the camera (Studio, a capture), or run `event-vision-sdk setup usb`"),
        }).collect(),
    }
}

fn cmd() -> String {
    std::env::current_exe().ok().filter(|p| p.file_stem().is_some_and(|s| s == "event-vision-sdk")).map(|p| p.display().to_string()).unwrap_or_else(|| "event-vision-sdk".into())
}

pub fn wants(args: &[String]) -> bool {
    matches!(args, [c, t, ..] if (c == "setup" || c == "doctor") && t == "usb")
}

pub fn run(args: &[String]) -> R {
    let flags: Vec<&str> = args[2..].iter().map(String::as_str).collect();
    if args[0] == "doctor" {
        if !flags.is_empty() {
            return Err(Box::new(Usage("doctor usb takes no options".into())));
        }
        let mut f = host_doctor(&cmd())?;
        f.extend(open_check());
        if !print(&f) {
            return Err(Box::new(Status(1)));
        }
        return Ok(());
    }
    host_setup(&flags)
}

#[cfg(target_os = "linux")]
pub mod linux {
    use super::*;
    use std::os::unix::fs::MetadataExt;
    use std::process::Command;

    pub fn probe(user: Option<String>) -> Linux {
        let read = |p: &str| std::fs::read_to_string(p).ok();
        let user = user.or_else(|| std::env::var("SUDO_USER").ok()).or_else(|| std::env::var("USER").ok()).filter(|u| !u.is_empty());
        let (group_gid, user_in_group) = group_membership(&read("/etc/group").unwrap_or_default(), &read("/etc/passwd").unwrap_or_default(), GROUP, user.as_deref().unwrap_or(""));
        let mut devices = Vec::new();
        for e in std::fs::read_dir("/sys/bus/usb/devices").into_iter().flatten().flatten() {
            let attr = |n: &str| std::fs::read_to_string(e.path().join(n)).ok().map(|s| s.trim().to_string());
            let id = |n: &str| attr(n).and_then(|s| u16::from_str_radix(&s, 16).ok());
            if !CAMERAS.iter().any(|(v, p, _)| id("idVendor") == Some(*v) && id("idProduct") == Some(*p)) {
                continue;
            }
            let (Some(bus), Some(dev)) = (attr("busnum").and_then(|s| s.parse::<u32>().ok()), attr("devnum").and_then(|s| s.parse::<u32>().ok())) else { continue };
            let path = format!("/dev/bus/usb/{bus:03}/{dev:03}");
            let Ok(m) = std::fs::metadata(&path) else { continue };
            let c = std::ffi::CString::new(path.clone()).expect("no NUL in a device path");
            // SAFETY: a valid NUL-terminated path and access flags only.
            let process_can = unsafe { libc::access(c.as_ptr(), libc::R_OK | libc::W_OK) } == 0;
            devices.push(Node { path, mode: m.mode(), gid: m.gid(), process_can });
        }
        Linux { rule: read(RULE_PATH), usbfs_mb: read(USBFS).and_then(|s| s.trim().parse().ok()), user, group_gid, user_in_group, devices }
    }

    fn sh(c: &mut Command) -> R {
        let st = c.status().map_err(|e| format!("{c:?}: {e}"))?;
        if st.success() { Ok(()) } else { Err(format!("{c:?} exited with {st}").into()) }
    }

    pub fn apply(steps: &[Step]) -> R {
        for s in steps {
            println!("doing: {s:?}");
            match s {
                Step::WriteRule => {
                    let tmp = format!("{RULE_PATH}.tmp");
                    std::fs::write(&tmp, udev_rule()).map_err(|e| format!("{tmp}: {e}"))?;
                    std::fs::rename(&tmp, RULE_PATH).map_err(|e| format!("{RULE_PATH}: {e}"))?;
                }
                Step::ReloadRules => sh(Command::new("udevadm").args(["control", "--reload-rules"]))?,
                Step::CreateGroup => sh(Command::new("groupadd").args(["--system", GROUP]))?,
                Step::AddUser(u) => sh(Command::new("usermod").args(["-aG", GROUP, u]))?,
                Step::RaiseUsbfs(n) => std::fs::write(USBFS, format!("{n}\n")).map_err(|e| format!("{USBFS}: {e}"))?,
                Step::Trigger => trigger()?,
            }
        }
        Ok(())
    }

    fn trigger() -> R {
        for (v, p, _) in CAMERAS {
            sh(Command::new("udevadm").args(["trigger", "--subsystem-match=usb", &format!("--attr-match=idVendor={v:04x}"), &format!("--attr-match=idProduct={p:04x}"), "--action=add"]))?;
        }
        sh(Command::new("udevadm").args(["settle", "--timeout=10"]))
    }

    pub fn load_record() -> Option<LinuxRecord> {
        LinuxRecord::parse(&std::fs::read_to_string(LINUX_RECORD).ok()?)
    }

    pub fn save_record(r: &LinuxRecord) -> R {
        let dir = std::path::Path::new(LINUX_RECORD).parent().expect("a record directory");
        std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        std::fs::write(LINUX_RECORD, r.to_text()).map_err(|e| format!("{LINUX_RECORD}: {e}"))?;
        Ok(())
    }

    pub fn undo(steps: &[Undo]) -> R {
        for s in steps {
            println!("undoing: {}", match s {
                Undo::RestoreRule(_) => format!("RestoreRule {RULE_PATH} (the rule that was there before setup)"),
                other => format!("{other:?}"),
            });
            match s {
                Undo::RestoreRule(text) => std::fs::write(RULE_PATH, text).map_err(|e| format!("{RULE_PATH}: {e}"))?,
                Undo::RemoveRule => match std::fs::remove_file(RULE_PATH) {
                    Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(format!("{RULE_PATH}: {e}").into()),
                    _ => {}
                },
                Undo::ReloadRules => sh(Command::new("udevadm").args(["control", "--reload-rules"]))?,
                Undo::RemoveUser(u) => sh(Command::new("gpasswd").args(["-d", u, GROUP]))?,
                Undo::DeleteGroup => sh(Command::new("groupdel").arg(GROUP))?,
                Undo::SetUsbfs(v) => std::fs::write(USBFS, format!("{v}\n")).map_err(|e| format!("{USBFS}: {e}"))?,
                Undo::Trigger => trigger()?,
            }
        }
        std::fs::remove_file(LINUX_RECORD).map_err(|e| format!("{LINUX_RECORD}: {e}"))?;
        Ok(())
    }
}

#[cfg(target_os = "linux")]
fn host_doctor(cmd: &str) -> Result<Vec<Finding>, Box<dyn std::error::Error>> {
    Ok(doctor_linux(&linux::probe(None), cmd))
}

#[cfg(target_os = "linux")]
fn host_setup(flags: &[&str]) -> R {
    let (dry, as_root) = (flags.contains(&"--dry-run"), flags.contains(&"--as-root"));
    let user = flags.windows(2).find(|w| w[0] == "--user").map(|w| w[1].to_string());
    let result = result_flag(flags);
    if flags.iter().any(|f| !matches!(*f, "--dry-run" | "--as-root" | "--user" | "--result" | "--undo") && Some(*f) != user.as_deref() && Some(*f) != result) {
        return Err(Box::new(Usage("setup usb takes --dry-run or --undo".into())));
    }
    if flags.contains(&"--undo") {
        return linux_undo(dry, as_root);
    }
    if let Some(path) = result.filter(|_| as_root) {
        let r = linux_setup(dry, as_root, user);
        std::fs::write(path, match &r {
            Ok(()) => "ok".to_string(),
            Err(e) => format!("FAILED {e}"),
        })?;
        return r;
    }
    linux_setup(dry, as_root, user)
}

#[cfg(target_os = "linux")]
fn linux_setup(dry: bool, as_root: bool, user: Option<String>) -> R {
    let state = linux::probe(user.clone());
    let steps = plan_linux(&state);
    if steps.is_empty() {
        println!("nothing to do: the udev rule, the {GROUP} group and the usbfs limit are already in place");
        return Ok(());
    }
    for s in &steps {
        println!("{} {s:?}", if dry { "would do:" } else { "plan:" });
    }
    if dry {
        return Ok(());
    }
    // SAFETY: geteuid takes no arguments and cannot fail.
    if unsafe { libc::geteuid() } != 0 {
        if as_root {
            return Err("--as-root given but not running as root".into());
        }
        let exe = std::env::current_exe()?;
        let mut c = std::process::Command::new("sudo");
        c.arg("--").arg(&exe).args(["setup", "usb", "--as-root"]);
        if let Some(u) = &state.user {
            c.args(["--user", u]);
        }
        println!("asking for administrator rights once (sudo) to apply the plan");
        let st = c.status().map_err(|e| format!("sudo: {e}"))?;
        return if st.success() { Ok(()) } else { Err(Box::new(Status(st.code().unwrap_or(1)))) };
    }
    linux::save_record(&LinuxRecord::merge(linux::load_record(), LinuxRecord::of(&state, &steps)))?;
    linux::apply(&steps)?;
    let after = plan_linux(&linux::probe(user));
    println!("undo: sudo {} setup usb --undo   (restores what setup changed, recorded in {LINUX_RECORD})", cmd());
    if steps.iter().any(|s| matches!(s, Step::AddUser(_))) {
        println!("note: the group takes effect at your next login; a desktop seat has access now through uaccess");
    }
    if after.iter().any(|s| !matches!(s, Step::Trigger)) {
        return Err(format!("setup usb left steps undone: {after:?}").into());
    }
    Ok(())
}

#[cfg(target_os = "linux")]
fn linux_undo(dry: bool, as_root: bool) -> R {
    let Some(rec) = linux::load_record() else {
        println!("nothing to undo: no record at {LINUX_RECORD} (setup changed nothing on this host, or undo already ran)");
        return Ok(());
    };
    let steps = undo_plan_linux(&rec);
    for s in &steps {
        println!("{} {}", if dry { "would undo:" } else { "plan:" }, if let Undo::RestoreRule(_) = s { "RestoreRule".to_string() } else { format!("{s:?}") });
    }
    if dry {
        return Ok(());
    }
    // SAFETY: geteuid takes no arguments and cannot fail.
    if unsafe { libc::geteuid() } != 0 {
        if as_root {
            return Err("--as-root given but not running as root".into());
        }
        let st = std::process::Command::new("sudo").arg("--").arg(std::env::current_exe()?).args(["setup", "usb", "--undo", "--as-root"]).status().map_err(|e| format!("sudo: {e}"))?;
        return if st.success() { Ok(()) } else { Err(Box::new(Status(st.code().unwrap_or(1)))) };
    }
    linux::undo(&steps)
}

#[cfg(windows)]
pub mod windows {
    use super::*;
    use std::ptr::{null, null_mut};
    use windows_sys::Win32::Devices::DeviceAndDriverInstallation::*;
    use windows_sys::Win32::Foundation::{CloseHandle, GetLastError, ERROR_CANCELLED};
    use windows_sys::Win32::System::Threading::{GetExitCodeProcess, WaitForSingleObject, INFINITE};
    use windows_sys::Win32::UI::Shell::{IsUserAnAdmin, ShellExecuteExW, SEE_MASK_NOASYNC, SEE_MASK_NOCLOSEPROCESS, SHELLEXECUTEINFOW};

    fn wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain([0]).collect()
    }

    fn text(w: &[u16]) -> String {
        String::from_utf16_lossy(&w[..w.iter().position(|c| *c == 0).unwrap_or(w.len())])
    }

    fn prefix(v: u16, p: u16) -> String {
        format!("USB\\VID_{v:04X}&PID_{p:04X}")
    }

    struct Set(HDEVINFO);
    impl Drop for Set {
        fn drop(&mut self) {
            // SAFETY: a set SetupDiGetClassDevsW returned, destroyed once.
            unsafe { SetupDiDestroyDeviceInfoList(self.0) };
        }
    }

    fn present() -> Result<(Set, Vec<(SP_DEVINFO_DATA, String)>), String> {
        cameras(DIGCF_ALLCLASSES | DIGCF_PRESENT)
    }

    fn cameras(flags: u32) -> Result<(Set, Vec<(SP_DEVINFO_DATA, String)>), String> {
        let usb = wide("USB");
        // SAFETY: a NUL-terminated enumerator and documented flags.
        let h = unsafe { SetupDiGetClassDevsW(null(), usb.as_ptr(), null_mut(), flags) };
        if h == -1 {
            return Err(format!("SetupDiGetClassDevsW failed: error {}", unsafe { GetLastError() }));
        }
        let set = Set(h);
        let mut out = Vec::new();
        for i in 0.. {
            // SAFETY: zero is a valid SP_DEVINFO_DATA before cbSize is set.
            let mut d: SP_DEVINFO_DATA = unsafe { std::mem::zeroed() };
            d.cbSize = std::mem::size_of::<SP_DEVINFO_DATA>() as u32;
            // SAFETY: a live set and a sized SP_DEVINFO_DATA.
            if unsafe { SetupDiEnumDeviceInfo(set.0, i, &mut d) } == 0 {
                break;
            }
            let mut buf = [0u16; 512];
            // SAFETY: the buffer length is passed in characters.
            if unsafe { SetupDiGetDeviceInstanceIdW(set.0, &d, buf.as_mut_ptr(), buf.len() as u32, null_mut()) } == 0 {
                continue;
            }
            let id = text(&buf);
            if CAMERAS.iter().any(|(v, p, _)| id.to_ascii_uppercase().starts_with(&prefix(*v, *p))) {
                out.push((d, id));
            }
        }
        Ok((set, out))
    }

    fn property(set: &Set, d: &SP_DEVINFO_DATA, p: u32) -> Option<String> {
        let mut buf = [0u16; 512];
        // SAFETY: the buffer length is passed in bytes.
        let r = unsafe { SetupDiGetDeviceRegistryPropertyW(set.0, d, p, null_mut(), buf.as_mut_ptr().cast(), (buf.len() * 2) as u32, null_mut()) };
        (r != 0).then(|| text(&buf)).filter(|s| !s.is_empty())
    }

    pub fn elsewhere() -> Result<Vec<String>, String> {
        let here: Vec<String> = present()?.1.into_iter().map(|(_, id)| id.to_ascii_uppercase()).collect();
        let (set, all) = cameras(DIGCF_ALLCLASSES)?;
        let mut out: Vec<String> = all.iter().filter(|(d, id)| !here.contains(&id.to_ascii_uppercase()) && property(&set, d, SPDRP_SERVICE).is_some_and(|s| s.eq_ignore_ascii_case("winusb"))).map(|(_, id)| id.clone()).collect();
        for (_, b) in records() {
            if !here.contains(&b.instance.to_ascii_uppercase()) && !out.iter().any(|o| o.eq_ignore_ascii_case(&b.instance)) {
                out.push(b.instance);
            }
        }
        Ok(out)
    }

    pub fn probe() -> Result<Vec<WinDevice>, String> {
        let (set, found) = present()?;
        Ok(found.iter().map(|(d, id)| {
            let (mut status, mut problem) = (0u32, 0u32);
            // SAFETY: out pointers to two u32 and a devinst SetupAPI returned.
            let cr = unsafe { CM_Get_DevNode_Status(&mut status, &mut problem, d.DevInst, 0) };
            WinDevice {
                instance: id.clone(),
                description: property(&set, d, SPDRP_DEVICEDESC).unwrap_or_default(),
                service: property(&set, d, SPDRP_SERVICE),
                problem: (cr == CR_SUCCESS && status & DN_HAS_PROBLEM != 0).then_some(problem),
            }
        }).collect())
    }

    fn no_class_set() -> Result<Set, String> {
        // SAFETY: no class GUID and no window: an empty set whose global class list spans every class.
        let h = unsafe { SetupDiCreateDeviceInfoList(null(), null_mut()) };
        if h == -1 {
            return Err(format!("SetupDiCreateDeviceInfoList: error {}", unsafe { GetLastError() }));
        }
        Ok(Set(h))
    }

    fn open_in(set: &Set, instance: &str) -> Result<SP_DEVINFO_DATA, String> {
        let id = wide(instance);
        // SAFETY: zero is a valid SP_DEVINFO_DATA before cbSize is set.
        let mut d: SP_DEVINFO_DATA = unsafe { std::mem::zeroed() };
        d.cbSize = std::mem::size_of::<SP_DEVINFO_DATA>() as u32;
        // SAFETY: a live set, a NUL-terminated instance id and a sized SP_DEVINFO_DATA.
        if unsafe { SetupDiOpenDeviceInfoW(set.0, id.as_ptr(), null_mut(), 0, &mut d) } == 0 {
            return Err(format!("{instance}: SetupDiOpenDeviceInfoW: error {}", unsafe { GetLastError() }));
        }
        Ok(d)
    }

    fn driver_value(key: windows_sys::Win32::System::Registry::HKEY, name: &str) -> Option<String> {
        use windows_sys::Win32::System::Registry::RegQueryValueExW;
        let (n, mut buf, mut len) = (wide(name), [0u16; 512], 1024u32);
        // SAFETY: an open key, a NUL-terminated name and a buffer whose size is passed in bytes.
        let r = unsafe { RegQueryValueExW(key, n.as_ptr(), null(), null_mut(), buf.as_mut_ptr().cast(), &mut len) };
        (r == 0).then(|| text(&buf)).filter(|s| !s.is_empty())
    }

    fn binding(set: &Set, d: &SP_DEVINFO_DATA, instance: &str) -> Binding {
        use windows_sys::Win32::System::Registry::{RegCloseKey, KEY_READ};
        let mut b = Binding { instance: instance.to_string(), service: property(set, d, SPDRP_SERVICE), class: property(set, d, SPDRP_CLASS), class_guid: property(set, d, SPDRP_CLASSGUID), ..Binding::default() };
        // SAFETY: a live set and its element; the key is closed below.
        let key = unsafe { SetupDiOpenDevRegKey(set.0, d, DICS_FLAG_GLOBAL, 0, DIREG_DRV, KEY_READ) };
        if key as isize != -1 && !key.is_null() {
            b.inf = driver_value(key, "InfPath");
            b.section = driver_value(key, "InfSection");
            b.provider = driver_value(key, "ProviderName");
            b.version = driver_value(key, "DriverVersion");
            b.matching_id = driver_value(key, "MatchingDeviceId");
            // SAFETY: the key SetupDiOpenDevRegKey returned, closed once.
            unsafe { RegCloseKey(key) };
        }
        b
    }

    fn install_params(set: &Set, d: Option<&mut SP_DEVINFO_DATA>, inf: &str) -> Result<(), String> {
        let d = d.map_or(null_mut(), |d| d as *mut SP_DEVINFO_DATA);
        // SAFETY: zero is a valid SP_DEVINSTALL_PARAMS_W before cbSize is set.
        let mut ip: SP_DEVINSTALL_PARAMS_W = unsafe { std::mem::zeroed() };
        ip.cbSize = std::mem::size_of::<SP_DEVINSTALL_PARAMS_W>() as u32;
        // SAFETY: a live set, its element or null for the set itself, and a sized parameter block.
        if unsafe { SetupDiGetDeviceInstallParamsW(set.0, d, &mut ip) } == 0 {
            return Err(format!("SetupDiGetDeviceInstallParamsW: error {}", unsafe { GetLastError() }));
        }
        let path: Vec<u16> = inf.encode_utf16().collect();
        if path.len() >= ip.DriverPath.len() {
            return Err(format!("{inf}: path too long"));
        }
        ip.DriverPath = [0; 260];
        ip.DriverPath[..path.len()].copy_from_slice(&path);
        ip.Flags |= DI_ENUMSINGLEINF;
        ip.FlagsEx |= DI_FLAGSEX_ALLOWEXCLUDEDDRVS;
        // SAFETY: as above.
        if unsafe { SetupDiSetDeviceInstallParamsW(set.0, d, &ip) } == 0 {
            return Err(format!("SetupDiSetDeviceInstallParamsW: error {}", unsafe { GetLastError() }));
        }
        Ok(())
    }

    fn find_node(set: &Set, mut d: Option<&mut SP_DEVINFO_DATA>, kind: u32, inf: &str, section: &str) -> Result<Option<SP_DRVINFO_DATA_V2_W>, String> {
        install_params(set, d.as_deref_mut(), inf)?;
        let dp = d.map_or(null_mut(), |d| d as *mut SP_DEVINFO_DATA);
        // SAFETY: a live set, its element or null for the global class list; the list is destroyed with the set.
        if unsafe { SetupDiBuildDriverInfoList(set.0, dp, kind) } == 0 {
            return Err(format!("SetupDiBuildDriverInfoList: error {}", unsafe { GetLastError() }));
        }
        for i in 0.. {
            // SAFETY: zero is a valid SP_DRVINFO_DATA_V2_W before cbSize is set.
            let mut drv: SP_DRVINFO_DATA_V2_W = unsafe { std::mem::zeroed() };
            drv.cbSize = std::mem::size_of::<SP_DRVINFO_DATA_V2_W>() as u32;
            // SAFETY: a live set, its element or null, and a sized driver record.
            if unsafe { SetupDiEnumDriverInfoW(set.0, dp, kind, i, &mut drv) } == 0 {
                return Ok(None);
            }
            let mut buf = vec![0u64; 2048];
            let detail = buf.as_mut_ptr().cast::<SP_DRVINFO_DETAIL_DATA_W>();
            // SAFETY: an 8-aligned 16 KiB buffer holds the fixed part; cbSize names the fixed part as SetupAPI requires.
            unsafe { (*detail).cbSize = std::mem::size_of::<SP_DRVINFO_DETAIL_DATA_W>() as u32 };
            // SAFETY: as above, the buffer size passed in bytes.
            if unsafe { SetupDiGetDriverInfoDetailW(set.0, dp, &drv, detail, (buf.len() * 8) as u32, null_mut()) } == 0 {
                continue;
            }
            // SAFETY: SetupAPI filled the fixed part.
            let (sec, file) = unsafe { (text(&(*detail).SectionName), text(&(*detail).InfFileName)) };
            if sec.eq_ignore_ascii_case(section) && same_inf(&file, inf) {
                return Ok(Some(drv));
            }
        }
        Ok(None)
    }

    pub fn inf_path(inf: &str) -> String {
        if inf.contains('\\') {
            return inf.to_string();
        }
        let root = std::env::var("SystemRoot").unwrap_or_else(|_| "C:\\Windows".into());
        format!("{root}\\INF\\{inf}")
    }

    fn install(set: &Set, d: &SP_DEVINFO_DATA, drv: &SP_DRVINFO_DATA_V2_W) -> Result<bool, u32> {
        let mut reboot = 0;
        // SAFETY: a live set, its element and a driver record from a list of the same set.
        if unsafe { DiInstallDevice(null_mut(), set.0, d, drv, 0, &mut reboot) } == 0 {
            return Err(unsafe { GetLastError() });
        }
        Ok(reboot != 0)
    }

    struct Real {
        set: Set,
        d: SP_DEVINFO_DATA,
        instance: String,
        inf: String,
        section: String,
        nodes: [Option<Option<SP_DRVINFO_DATA_V2_W>>; 3],
    }

    impl Real {
        fn open(instance: &str, inf: &str, section: &str) -> Result<Real, String> {
            let set = no_class_set()?;
            let d = open_in(&set, instance)?;
            Ok(Real { set, d, instance: instance.to_string(), inf: inf_path(inf), section: section.to_string(), nodes: [None, None, None] })
        }

        fn node(&mut self, route: Route) -> Result<Option<SP_DRVINFO_DATA_V2_W>, String> {
            let i = route as usize;
            if self.nodes[i].is_none() {
                let n = match route {
                    Route::Device => find_node(&self.set, Some(&mut self.d), SPDIT_CLASSDRIVER, &self.inf, &self.section)?,
                    Route::Compatible => find_node(&self.set, Some(&mut self.d), SPDIT_COMPATDRIVER, &self.inf, &self.section)?,
                    Route::Global => find_node(&self.set, None, SPDIT_CLASSDRIVER, &self.inf, &self.section)?,
                };
                self.nodes[i] = Some(n);
                return Ok(n);
            }
            Ok(self.nodes[i].flatten())
        }
    }

    impl WinBind for Real {
        fn before(&mut self) -> Binding {
            binding(&self.set, &self.d, &self.instance)
        }

        fn record(&mut self, b: &Binding) -> Result<String, String> {
            record_before(b)
        }

        fn has_node(&mut self, route: Route) -> Result<bool, String> {
            Ok(self.node(route)?.is_some())
        }

        fn install(&mut self, route: Route) -> Result<bool, u32> {
            let drv = self.node(route).map_err(|_| 0u32)?.ok_or(0u32)?;
            install(&self.set, &self.d, &drv)
        }

        fn service_now(&mut self) -> Result<Option<String>, String> {
            Ok(probe()?.into_iter().find(|x| x.instance.eq_ignore_ascii_case(&self.instance)).and_then(|x| x.service))
        }
    }

    pub fn bind(instance: &str) -> Result<String, String> {
        bind_with(&mut Real::open(instance, WINUSB_INF, WINUSB_SECTION)?, instance)
    }

    pub fn records() -> Vec<(std::path::PathBuf, Binding)> {
        let mut r: Vec<(std::path::PathBuf, Binding)> = std::fs::read_dir(record_dir())
            .into_iter()
            .flatten()
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|x| x == "binding"))
            .filter_map(|p| Some((p.clone(), Binding::parse(&std::fs::read_to_string(&p).ok()?)?)))
            .collect();
        r.sort_by(|a, b| a.0.cmp(&b.0));
        r
    }

    fn null_driver(instance: &str) -> Result<(), String> {
        let set = no_class_set()?;
        let d = open_in(&set, instance)?;
        let mut reboot = 0;
        // SAFETY: a live set and its element; no driver record with the null-driver flag.
        if unsafe { DiInstallDevice(null_mut(), set.0, &d, null(), DIIDFLAG_INSTALLNULLDRIVER, &mut reboot) } == 0 {
            return Err(format!("{instance}: removing WinUSB (null driver): error {}", unsafe { GetLastError() }));
        }
        Ok(())
    }

    pub fn restore(b: &Binding) -> Result<String, String> {
        let present = probe()?.iter().any(|x| x.instance.eq_ignore_ascii_case(&b.instance));
        let in_store = b.inf.as_deref().is_some_and(|i| std::path::Path::new(&inf_path(i)).exists());
        match restore_plan(b, present, in_store) {
            Restore::Cannot(why) => return Err(why),
            Restore::NullDriver => null_driver(&b.instance)?,
            Restore::Package { inf, section } => {
                let mut r = Real::open(&b.instance, &inf, &section)?;
                install_routes(&mut r, &[Route::Compatible, Route::Device, Route::Global]).map_err(|e| format!("{}: {} not reinstalled ({e})", b.instance, b.summary()))?;
            }
        }
        let now = probe()?.into_iter().find(|x| x.instance.eq_ignore_ascii_case(&b.instance)).and_then(|x| x.service);
        verify_restore(b, now.as_deref())
    }

    pub fn record_dir() -> std::path::PathBuf {
        std::path::PathBuf::from(std::env::var("ProgramData").unwrap_or_else(|_| "C:\\ProgramData".into())).join("event-vision-sdk").join("usb")
    }

    fn record_before(b: &Binding) -> Result<String, String> {
        let dir = record_dir();
        let path = dir.join(record_file(&b.instance));
        if path.exists() {
            return Ok(format!("previous binding already recorded in {}", path.display()));
        }
        std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        std::fs::write(&path, b.to_text()).map_err(|e| format!("{}: {e}", path.display()))?;
        Ok(format!("previous binding ({}) recorded in {}", b.summary(), path.display()))
    }

    pub fn is_admin() -> bool {
        // SAFETY: no arguments.
        unsafe { IsUserAnAdmin() != 0 }
    }

    pub fn elevated(args: &str) -> Result<Option<u32>, String> {
        elevated_program(&std::env::current_exe().map_err(|e| e.to_string())?, args)
    }

    pub fn elevated_program(exe: &std::path::Path, args: &str) -> Result<Option<u32>, String> {
        let (verb, file, params) = (wide("runas"), wide(&exe.display().to_string()), wide(args));
        // SAFETY: zero is a valid SHELLEXECUTEINFOW before cbSize is set.
        let mut info: SHELLEXECUTEINFOW = unsafe { std::mem::zeroed() };
        info.cbSize = std::mem::size_of::<SHELLEXECUTEINFOW>() as u32;
        info.fMask = SEE_MASK_NOCLOSEPROCESS | SEE_MASK_NOASYNC;
        info.lpVerb = verb.as_ptr();
        info.lpFile = file.as_ptr();
        info.lpParameters = params.as_ptr();
        // SAFETY: every string outlives the call.
        if unsafe { ShellExecuteExW(&mut info) } == 0 {
            let e = unsafe { GetLastError() };
            return if e == ERROR_CANCELLED { Ok(None) } else { Err(format!("ShellExecuteExW: error {e}")) };
        }
        let mut code = 1u32;
        // SAFETY: the process handle SEE_MASK_NOCLOSEPROCESS returned, closed once.
        unsafe {
            WaitForSingleObject(info.hProcess, INFINITE);
            GetExitCodeProcess(info.hProcess, &mut code);
            CloseHandle(info.hProcess);
        }
        Ok(Some(code))
    }
}

#[cfg(windows)]
fn host_doctor(cmd: &str) -> Result<Vec<Finding>, Box<dyn std::error::Error>> {
    let devs = windows::probe()?;
    let mut f = doctor_windows(&devs, cmd);
    f.extend(port_moves(&devs, &windows::elsewhere()?).into_iter().map(|(new, old)| bad(format!("port: {new} is a new port for the camera set up on {old} (the camera has no USB serial, so Windows keeps one driver binding per port)"), format!("open the camera once (capture or Studio) or run `{cmd} setup usb`: either binds this port with one administrator prompt"))));
    Ok(f)
}

#[cfg(windows)]
fn host_setup(flags: &[&str]) -> R {
    let result = flags.windows(2).find(|w| w[0] == "--result").map(|w| w[1]);
    if let Some(path) = result.filter(|_| flags.contains(&"--elevated") && flags.contains(&"--undo")) {
        let lines: Vec<String> = windows::records()
            .into_iter()
            .map(|(p, b)| match windows::restore(&b) {
                Ok(m) => {
                    let _ = std::fs::remove_file(&p);
                    m
                }
                Err(e) => format!("CANNOT {e}"),
            })
            .collect();
        std::fs::write(path, lines.join("\n"))?;
        return if lines.iter().any(|l| l.starts_with("CANNOT")) { Err(Box::new(Status(1))) } else { Ok(()) };
    }
    if let Some(path) = result.filter(|_| flags.contains(&"--elevated")) {
        let devs = windows::probe()?;
        let lines: Vec<String> = devs.iter().filter(|d| needs_bind(d)).map(|d| windows::bind(&d.instance).unwrap_or_else(|e| format!("FAILED {e}"))).collect();
        std::fs::write(path, lines.join("\n"))?;
        return if lines.iter().any(|l| l.starts_with("FAILED")) { Err(Box::new(Status(1))) } else { Ok(()) };
    }
    if flags.iter().any(|f| *f != "--dry-run" && *f != "--undo") {
        return Err(Box::new(Usage("setup usb takes --dry-run or --undo".into())));
    }
    if flags.contains(&"--undo") {
        return windows_undo(flags.contains(&"--dry-run"));
    }
    let devs = windows::probe()?;
    if devs.is_empty() {
        return Err(format!("no camera with USB id {VENDOR:04x}:{PRODUCT:04x} is present: {PLUG}, then run setup again").into());
    }
    let todo: Vec<&WinDevice> = devs.iter().filter(|d| needs_bind(d)).collect();
    for d in &devs {
        println!("{} ({}): driver {}", d.description, d.instance, d.service.as_deref().unwrap_or("none"));
    }
    if todo.is_empty() {
        println!("nothing to do: every camera already runs on WinUSB");
        return Ok(());
    }
    for d in &todo {
        println!("{} bind the Microsoft WinUSB driver (inbox winusb.inf, WinUsb Device) to {}", if flags.contains(&"--dry-run") { "would" } else { "will" }, d.instance);
    }
    if flags.contains(&"--dry-run") {
        return Ok(());
    }
    let out = std::env::temp_dir().join(format!("event-vision-sdk-setup-usb-{}.txt", std::process::id()));
    let code = if windows::is_admin() {
        let r = host_setup(&["--elevated", "--result", &out.display().to_string()]);
        Some(u32::from(r.is_err()))
    } else {
        println!("asking for administrator rights once (Windows prompt)");
        windows::elevated(&format!("setup usb --elevated --result \"{}\"", out.display()))?
    };
    let Some(code) = code else {
        return Err("the administrator prompt was declined: nothing changed".into());
    };
    println!("{}", std::fs::read_to_string(&out).unwrap_or_default());
    let _ = std::fs::remove_file(&out);
    println!("undo: {}", undo_line(&cmd()));
    if code != 0 {
        return Err(Box::new(Status(1)));
    }
    Ok(())
}

#[cfg(windows)]
fn windows_undo(dry: bool) -> R {
    let recs = windows::records();
    if recs.is_empty() {
        println!("nothing to undo: no binding recorded in {}", windows::record_dir().display());
        return Ok(());
    }
    for (_, b) in &recs {
        println!("{} {}: back to {}", if dry { "would restore" } else { "will restore" }, b.instance, b.summary());
    }
    if dry {
        return Ok(());
    }
    let out = std::env::temp_dir().join(format!("event-vision-sdk-setup-usb-undo-{}.txt", std::process::id()));
    let args = format!("setup usb --elevated --undo --result \"{}\"", out.display());
    let code = if windows::is_admin() {
        u32::from(host_setup(&["--elevated", "--undo", "--result", &out.display().to_string()]).is_err())
    } else {
        println!("asking for administrator rights once (Windows prompt)");
        windows::elevated(&args)?.ok_or("the administrator prompt was declined: nothing changed")?
    };
    println!("{}", std::fs::read_to_string(&out).unwrap_or_default());
    let _ = std::fs::remove_file(&out);
    if code != 0 {
        return Err(Box::new(Status(1)));
    }
    Ok(())
}

#[cfg(not(any(target_os = "linux", windows)))]
fn host_doctor(_cmd: &str) -> Result<Vec<Finding>, Box<dyn std::error::Error>> {
    Ok(vec![ok("driver: macOS opens USB cameras through IOKit; no driver step and no transfer-memory limit to set")])
}

#[cfg(not(any(target_os = "linux", windows)))]
fn host_setup(_flags: &[&str]) -> R {
    println!("nothing to do: macOS needs no driver or permission step for USB cameras");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn set_up() -> Linux {
        Linux {
            rule: Some(udev_rule()),
            usbfs_mb: Some(16),
            user: Some("pi".into()),
            group_gid: Some(46),
            user_in_group: true,
            devices: vec![Node { path: "/dev/bus/usb/002/003".into(), mode: 0o20660, gid: 46, process_can: true }],
        }
    }

    #[test]
    fn the_udev_rule_names_every_camera_with_group_mode_seat_access_and_the_usbfs_floor() {
        let r = udev_rule();
        let line = r.lines().find(|l| l.contains("MODE=")).expect("a permission line");
        for want in ["ATTR{idVendor}==\"1409\"", "ATTR{idProduct}==\"8e00\"", "MODE=\"0660\"", "GROUP=\"plugdev\"", "TAG+=\"uaccess\"", "ENV{DEVTYPE}==\"usb_device\""] {
            assert!(line.contains(want), "USB_RULE_MUST_GIVE_THE_DESKTOP_SEAT_ACCESS: {want} missing from {line}");
        }
        let run = r.lines().find(|l| l.contains("RUN+=")).expect("a usbfs line");
        assert!(run.starts_with("ACTION==\"add\"") && run.contains(USBFS) && run.contains(&format!("-ge {} ]", usbfs_need_mb())), "{run}");
        assert!(!run.replace("$$", "").contains('$') && run.contains("$$(cat"), "udev substitutes a single $: {run}");
    }

    #[test]
    fn usbfs_need_holds_four_cameras_of_the_backends_transfers_within_the_kernel_default() {
        assert_eq!(IN_FLIGHT * TRANSFER_BYTES, 20 * 128 * 1024);
        assert_eq!(usbfs_need_mb(), 12);
        assert!(usbfs_need_mb() <= 16, "the kernel default (16 MB) must already hold it");
    }

    #[test]
    fn setup_on_a_fresh_host_writes_the_rule_adds_the_user_and_triggers() {
        let fresh = Linux { rule: None, usbfs_mb: Some(16), user: Some("nvidia".into()), group_gid: Some(46), user_in_group: false, devices: vec![Node { path: "/dev/bus/usb/001/004".into(), mode: 0o20664, gid: 0, process_can: false }] };
        assert_eq!(plan_linux(&fresh), vec![Step::WriteRule, Step::ReloadRules, Step::AddUser("nvidia".into()), Step::Trigger], "USB_SETUP_MUST_ADD_THE_USER_TO_THE_GROUP");
    }

    #[test]
    fn setup_is_idempotent_once_everything_is_in_place() {
        assert_eq!(plan_linux(&set_up()), vec![], "USB_SETUP_MUST_BE_IDEMPOTENT");
        let mut unlimited = set_up();
        unlimited.usbfs_mb = Some(0);
        assert_eq!(plan_linux(&unlimited), vec![], "USB_SETUP_MUST_NOT_LIMIT_AN_UNLIMITED_USBFS: 0 means no limit, never lowered");
        let mut no_session_group = set_up();
        no_session_group.devices[0].process_can = false;
        assert_eq!(plan_linux(&no_session_group), vec![], "the node grants the group: only a new login is missing");
    }

    #[test]
    fn setup_rewrites_a_stale_rule_creates_a_missing_group_and_raises_a_low_usbfs_limit() {
        let mut s = set_up();
        s.rule = Some(udev_rule().replace("0660", "0666"));
        s.group_gid = None;
        s.user_in_group = false;
        s.usbfs_mb = Some(4);
        assert_eq!(plan_linux(&s), vec![Step::WriteRule, Step::ReloadRules, Step::CreateGroup, Step::AddUser("pi".into()), Step::RaiseUsbfs(12), Step::Trigger]);
        let mut root = set_up();
        root.user = Some("root".into());
        root.user_in_group = false;
        assert_eq!(plan_linux(&root), vec![], "root needs no group");
    }

    #[test]
    fn group_membership_counts_listed_members_and_the_primary_group() {
        let group = "root:x:0:\nplugdev:x:46:pi,ubuntu\ncam:x:1001:\n";
        let passwd = "pi:x:1000:1000::/home/pi:/bin/bash\nnvidia:x:1001:46::/home/nvidia:/bin/bash\nbob:x:1002:1002::/home/bob:/bin/sh\n";
        assert_eq!(group_membership(group, passwd, "plugdev", "pi"), (Some(46), true));
        assert_eq!(group_membership(group, passwd, "plugdev", "nvidia"), (Some(46), true));
        assert_eq!(group_membership(group, passwd, "plugdev", "bob"), (Some(46), false));
        assert_eq!(group_membership(group, passwd, "plugdev", "pi,ubuntu"), (Some(46), false));
        assert_eq!(group_membership("root:x:0:\n", passwd, "plugdev", "pi"), (None, false));
    }

    #[test]
    fn doctor_names_each_missing_piece_with_its_fix_line() {
        let all_ok = doctor_linux(&set_up(), "event-vision-sdk");
        assert!(all_ok.iter().all(|f| f.ok), "{all_ok:?}");
        let fresh = Linux { rule: None, usbfs_mb: Some(8), user: Some("pi".into()), group_gid: Some(46), user_in_group: false, devices: vec![Node { path: "/dev/bus/usb/001/004".into(), mode: 0o20664, gid: 0, process_can: false }] };
        let f = doctor_linux(&fresh, "event-vision-sdk");
        let fails: Vec<&str> = f.iter().filter(|x| !x.ok).map(|x| x.what.split(':').next().unwrap()).collect();
        assert_eq!(fails, ["udev rule", "group", "device", "transfer memory"]);
        assert!(f.iter().filter(|x| !x.ok).all(|x| x.fix.as_deref() == Some("sudo event-vision-sdk setup usb")), "{f:?}");
        let mut relog = set_up();
        relog.devices[0].process_can = false;
        let f = doctor_linux(&relog, "event-vision-sdk");
        assert!(f.iter().any(|x| !x.ok && x.fix.as_deref().is_some_and(|s| s.contains("newgrp plugdev"))), "USB_DOCTOR_MUST_TELL_A_NEW_LOGIN_FROM_A_MISSING_RULE: {f:?}");
        let none = Linux { devices: vec![], ..set_up() };
        assert!(doctor_linux(&none, "event-vision-sdk").iter().any(|x| !x.ok && x.what.contains("1409:8e00")));
    }

    #[test]
    fn windows_binds_only_cameras_not_on_winusb_and_prints_the_undo() {
        let dev = |svc: Option<&str>| WinDevice { instance: "USB\\VID_1409&PID_8E00\\6&2BDE9669&0&6".into(), description: "UE-39B0XCP".into(), service: svc.map(Into::into), problem: None };
        assert!(needs_bind(&dev(None)));
        assert!(needs_bind(&dev(Some("ueyeusb"))));
        assert!(!needs_bind(&dev(Some("WinUSB"))) && !needs_bind(&dev(Some("WINUSB"))), "WINUSB_SERVICE_MUST_MATCH_ANY_CASE");
        let f = doctor_windows(&[dev(None)], "event-vision-sdk");
        assert!(f.iter().any(|x| !x.ok && x.fix.as_deref().is_some_and(|s| s.starts_with("event-vision-sdk setup usb"))), "{f:?}");
        let f = doctor_windows(&[dev(Some("ueyeusb"))], "event-vision-sdk");
        assert!(f.iter().any(|x| !x.ok && x.what.contains("ueyeusb, not WinUSB") && x.fix.as_deref().is_some_and(|s| s.contains("replaces ueyeusb"))), "{f:?}");
        assert!(doctor_windows(&[dev(Some("WINUSB"))], "event-vision-sdk").iter().all(|x| x.ok));
        assert!(undo_line("event-vision-sdk").starts_with("event-vision-sdk setup usb --undo"));
    }

    #[test]
    fn setup_and_doctor_route_from_the_command_line() {
        let a = |s: &[&str]| s.iter().map(|x| x.to_string()).collect::<Vec<_>>();
        assert!(wants(&a(&["setup", "usb"])) && wants(&a(&["doctor", "usb"])) && wants(&a(&["setup", "usb", "--dry-run"])));
        assert!(!wants(&a(&["setup"])) && !wants(&a(&["doctor", "pi"])) && !wants(&a(&["capture", "usb"])));
    }

    #[derive(Default)]
    struct FakeBind {
        log: Vec<String>,
        device_node: bool,
        global_node: bool,
        fail: Vec<Route>,
        after: Option<String>,
    }

    impl WinBind for FakeBind {
        fn before(&mut self) -> Binding {
            self.log.push("before".into());
            Binding { instance: r"USB\VID_1409&PID_8E00\6&2BDE9669&0&6".into(), service: Some("ueyeusb".into()), inf: Some("oem42.inf".into()), section: Some("UEYE_Inst".into()), provider: Some("IDS".into()), class: Some("uEyeCamera".into()), ..Binding::default() }
        }

        fn record(&mut self, b: &Binding) -> Result<String, String> {
            self.log.push(format!("record {}", b.summary()));
            Ok("recorded".into())
        }

        fn has_node(&mut self, r: Route) -> Result<bool, String> {
            Ok(match r {
                Route::Device => self.device_node,
                Route::Global => self.global_node,
                Route::Compatible => false,
            })
        }

        fn install(&mut self, r: Route) -> Result<bool, u32> {
            self.log.push(format!("install {r:?}"));
            if self.fail.contains(&r) {
                return Err(87);
            }
            self.after = Some("WinUSB".into());
            Ok(false)
        }

        fn service_now(&mut self) -> Result<Option<String>, String> {
            Ok(self.after.clone())
        }
    }

    #[test]
    fn windows_bind_records_the_previous_driver_then_reaches_winusb_through_the_global_class_list() {
        let mut f = FakeBind { global_node: true, ..FakeBind::default() };
        let r = bind_with(&mut f, "cam");
        assert!(r.as_ref().is_ok_and(|m| m.contains("Global")), "WINDOWS_BIND_MUST_REACH_WINUSB_THROUGH_THE_GLOBAL_CLASS_LIST: {r:?}");
        assert_eq!(f.log, ["before", "record ueyeusb from oem42.inf by IDS, class uEyeCamera", "install Global"], "WINDOWS_BIND_MUST_RECORD_BEFORE_CHANGING");
    }

    #[test]
    fn windows_bind_tries_the_global_list_after_the_device_list_fails() {
        let mut f = FakeBind { device_node: true, global_node: true, fail: vec![Route::Device], ..FakeBind::default() };
        let r = bind_with(&mut f, "cam");
        assert!(r.is_ok(), "WINDOWS_BIND_MUST_TRY_THE_NEXT_LIST_AFTER_AN_ERROR: {r:?}");
        assert_eq!(f.log[2..], ["install Device", "install Global"]);
        let mut none = FakeBind::default();
        let e = bind_with(&mut none, "cam").unwrap_err();
        assert!(e.contains("WinUsb Device") && e.contains("no matching driver"), "{e}");
        let mut wrong = FakeBind { global_node: true, ..FakeBind::default() };
        wrong.fail = vec![];
        let r = install_routes(&mut wrong, &[Route::Global]);
        assert_eq!(r, Ok((Route::Global, false)));
    }

    #[test]
    fn no_code_writes_the_reserved_class_property() {
        let src = include_str!("lib.rs");
        assert!(!src.contains(concat!("SetupDiSetDeviceRegistry", "Property")), "WINDOWS_MUST_NOT_WRITE_SPDRP_CLASSGUID");
    }

    #[test]
    fn a_recorded_binding_reads_back_exactly() {
        let b = Binding { instance: r"USB\VID_1409&PID_8E00\6&2BDE9669&0&6".into(), service: Some("ueyeusb".into()), inf: Some("oem42.inf".into()), section: Some("UEYE_Inst".into()), provider: Some("IDS Imaging".into()), class: Some("uEyeCamera".into()), class_guid: Some("{x}".into()), version: Some("1/1/2024,4.0".into()), matching_id: Some(r"usb\vid_1409&pid_8e00".into()) };
        assert_eq!(Binding::parse(&b.to_text()), Some(b.clone()));
        assert_eq!(Binding::parse("instance=only\n").map(|x| x.summary()), Some("no driver".into()));
        assert_eq!(record_file(&b.instance), "USB_VID_1409_PID_8E00_6_2BDE9669_0_6.binding");
        assert!(same_inf(r"C:\Windows\INF\WINUSB.INF", "winusb.inf") && !same_inf("oem4.inf", "oem42.inf"));
    }

    fn ids() -> Binding {
        Binding { instance: "cam".into(), service: Some("ueyeusb".into()), inf: Some("oem42.inf".into()), section: Some("UEYE_Inst".into()), provider: Some("IDS".into()), class: Some("uEyeCamera".into()), ..Binding::default() }
    }

    #[test]
    fn undo_restores_the_recorded_windows_driver_or_says_exactly_what_it_cannot() {
        assert_eq!(restore_plan(&ids(), true, true), Restore::Package { inf: "oem42.inf".into(), section: "UEYE_Inst".into() }, "UNDO_MUST_REINSTALL_THE_RECORDED_PACKAGE");
        let none = Binding { instance: "cam".into(), ..Binding::default() };
        assert_eq!(restore_plan(&none, true, false), Restore::NullDriver, "UNDO_MUST_RETURN_A_DRIVERLESS_CAMERA_TO_NO_DRIVER");
        let gone = restore_plan(&ids(), true, false);
        assert!(matches!(&gone, Restore::Cannot(w) if w.contains("oem42.inf") && w.contains("no longer in the driver store") && w.contains("IDS")), "UNDO_MUST_NAME_WHAT_IT_CANNOT_RESTORE: {gone:?}");
        assert!(matches!(restore_plan(&ids(), false, true), Restore::Cannot(w) if w.contains("not plugged in")));
        let nosection = Binding { section: None, ..ids() };
        assert!(matches!(restore_plan(&nosection, true, true), Restore::Cannot(w) if w.contains("without its INF section")));
        assert!(verify_restore(&ids(), Some("UEYEUSB")).is_ok());
        assert!(verify_restore(&ids(), Some("WinUSB")).is_err_and(|e| e.contains("now runs WinUSB")), "UNDO_MUST_VERIFY_THE_RESTORED_DRIVER");
        assert!(verify_restore(&none, None).is_ok() && verify_restore(&none, Some("WinUSB")).is_err());
    }

    #[test]
    fn linux_undo_puts_back_the_old_rule_group_and_usbfs_limit() {
        let before = Linux { rule: Some("SUBSYSTEM==\"usb\", MODE=\"0666\"\n".into()), usbfs_mb: Some(4), user: Some("nvidia".into()), group_gid: None, user_in_group: false, devices: vec![] };
        let steps = plan_linux(&before);
        let rec = LinuxRecord::of(&before, &steps);
        assert_eq!(LinuxRecord::parse(&rec.to_text()), Some(rec.clone()), "the record reads back exactly");
        assert_eq!(undo_plan_linux(&rec), vec![Undo::RestoreRule(before.rule.clone().unwrap()), Undo::ReloadRules, Undo::RemoveUser("nvidia".into()), Undo::DeleteGroup, Undo::SetUsbfs(4), Undo::Trigger], "UNDO_MUST_RESTORE_THE_PREVIOUS_LINUX_STATE");
        let fresh = Linux { rule: None, usbfs_mb: Some(16), group_gid: Some(46), ..before.clone() };
        let rec = LinuxRecord::of(&fresh, &plan_linux(&fresh));
        assert_eq!(undo_plan_linux(&rec), vec![Undo::RemoveRule, Undo::ReloadRules, Undo::RemoveUser("nvidia".into()), Undo::Trigger]);
        let second = LinuxRecord { rule_written: true, rule_before: Some(udev_rule()), ..LinuxRecord::default() };
        assert_eq!(LinuxRecord::merge(Some(rec.clone()), second).rule_before, None, "UNDO_MUST_KEEP_THE_FIRST_BASELINE");
        assert_eq!(undo_plan_linux(&LinuxRecord::default()), vec![]);
    }
}
