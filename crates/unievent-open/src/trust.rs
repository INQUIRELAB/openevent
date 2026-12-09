use std::ffi::OsStr;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

const MANIFEST_MAX: u64 = 1 << 20;

#[derive(Debug)]
pub(crate) struct Dir {
    pub path: PathBuf,
    #[cfg(unix)]
    fd: File,
    #[cfg(windows)]
    pub long: PathBuf,
    #[cfg(windows)]
    held: File,
}

pub(crate) type Found = (PathBuf, Result<Vec<u8>, String>, std::sync::Arc<Dir>);

#[cfg(test)]
thread_local! {
    pub(crate) static BETWEEN: std::cell::RefCell<Option<Box<dyn FnOnce()>>> = std::cell::RefCell::new(None);
    pub(crate) static BETWEEN_DIR: std::cell::RefCell<Option<Box<dyn FnOnce()>>> = std::cell::RefCell::new(None);
    pub(crate) static NO_FILE_ID: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn between() {
    #[cfg(test)]
    BETWEEN.with(|b| if let Some(f) = b.borrow_mut().take() { f() });
}

#[cfg(windows)]
fn between_dir() {
    #[cfg(test)]
    BETWEEN_DIR.with(|b| if let Some(f) = b.borrow_mut().take() { f() });
}

pub(crate) fn manifests(var: &str, dirs: &OsStr) -> Vec<Found> {
    let mut out = Vec::new();
    for dir in std::env::split_paths(dirs) {
        if !dir.is_absolute() { eprintln!("event-vision-sdk: {var} entry {:?} ignored: plug-in directories must be absolute paths", dir.display().to_string()); continue }
        let d = match open_dir(&dir) {
            Ok(d) => std::sync::Arc::new(d),
            Err(e) => { eprintln!("event-vision-sdk: {var} entry {} ignored: {e}", dir.display()); continue }
        };
        let Ok(list) = std::fs::read_dir(&d.path) else { eprintln!("event-vision-sdk: {var} entry {} is not a readable directory", dir.display()); continue };
        let mut names: Vec<_> = list.filter_map(Result::ok).map(|e| e.file_name()).filter(|n| Path::new(n).extension().is_some_and(|e| e == "json")).collect();
        names.sort();
        for n in names {
            out.push((d.path.join(&n), read(&d, &n), d.clone()));
        }
    }
    out
}

pub(crate) fn read(d: &Dir, name: &OsStr) -> Result<Vec<u8>, String> {
    let f = open_file(d, name)?;
    between();
    let mut bytes = Vec::new();
    f.take(MANIFEST_MAX + 1).read_to_end(&mut bytes).map_err(|e| e.to_string())?;
    if bytes.len() as u64 > MANIFEST_MAX { return Err(format!("a manifest holds at most {MANIFEST_MAX} bytes")); }
    Ok(bytes)
}

#[cfg(unix)]
fn check(p: &Path, m: &std::fs::Metadata, own: bool) -> Result<(), String> {
    use std::os::unix::fs::MetadataExt;
    let uid = unsafe { libc::getuid() };
    if m.uid() != uid && m.uid() != 0 {
        return Err(format!("{} belongs to another user", p.display()));
    }
    let shared = m.mode() & 0o022 != 0;
    let sticky = m.is_dir() && m.mode() & 0o1000 != 0;
    if shared && (own || !sticky) {
        return Err(format!("{} can be changed by other users (group or world write permission)", p.display()));
    }
    Ok(())
}

#[cfg(unix)]
pub(crate) fn open_dir(dir: &Path) -> Result<Dir, String> {
    use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
    let real = std::fs::canonicalize(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    for a in real.ancestors().skip(1) {
        check(a, &std::fs::symlink_metadata(a).map_err(|e| format!("{}: {e}", a.display()))?, false)?;
    }
    let seen = std::fs::symlink_metadata(&real).map_err(|e| e.to_string())?;
    let fd = std::fs::OpenOptions::new().read(true).custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC).open(&real).map_err(|e| format!("{}: {e}", real.display()))?;
    let m = fd.metadata().map_err(|e| e.to_string())?;
    if (m.dev(), m.ino()) != (seen.dev(), seen.ino()) {
        return Err(format!("{} changed while it was checked", dir.display()));
    }
    check(dir, &m, true)?;
    Ok(Dir { path: real, fd })
}

#[cfg(unix)]
fn open_file(d: &Dir, name: &OsStr) -> Result<File, String> {
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::io::{AsRawFd, FromRawFd};
    let p = d.path.join(name);
    let c = std::ffi::CString::new(name.as_bytes()).map_err(|e| e.to_string())?;
    let fd = unsafe { libc::openat(d.fd.as_raw_fd(), c.as_ptr(), libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_CLOEXEC | libc::O_NONBLOCK) };
    if fd < 0 {
        return Err(format!("{}: {}", p.display(), std::io::Error::last_os_error()));
    }
    let f = unsafe { File::from_raw_fd(fd) };
    let m = f.metadata().map_err(|e| e.to_string())?;
    if !m.is_file() { return Err(format!("{} is not a regular file", p.display())); }
    check(&p, &m, true)?;
    Ok(f)
}

#[cfg(windows)]
mod acl {
    use std::path::Path;
    use windows_sys::Win32::Foundation::{CloseHandle, LocalFree, HANDLE};
    use windows_sys::Win32::Security::Authorization::{ConvertSidToStringSidW, GetSecurityInfo, SE_FILE_OBJECT};
    use windows_sys::Win32::Security::{GetAce, GetTokenInformation, TokenUser, ACCESS_ALLOWED_ACE, ACE_HEADER, ACL, DACL_SECURITY_INFORMATION, OWNER_SECURITY_INFORMATION, TOKEN_QUERY, TOKEN_USER};
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, OpenProcessToken};

    const SYSTEM: &str = "S-1-5-18";
    const ADMINISTRATORS: &str = "S-1-5-32-544";
    const TRUSTED_INSTALLER: &str = "S-1-5-80-956008885-3418522649-1831038044-1853292631-2271478464";
    const EVERYONE: &str = "S-1-1-0";
    const OWNER_RIGHTS: &str = "S-1-3-4";
    const GENERIC: [(u32, u32); 4] = [(0x8000_0000, 0x0012_0089), (0x4000_0000, 0x0012_0116), (0x2000_0000, 0x0012_00A0), (0x1000_0000, 0xF01F_01FF)];
    const INHERIT_ONLY: u8 = 0x08;
    const ALLOWED: u8 = 0;
    const DENIED: u8 = 1;
    const REPLACE: u32 = 0x0001_0000 | 0x0004_0000 | 0x0008_0000 | 0x0000_0040 | 0x4000_0000 | 0x1000_0000;
    const ADD: u32 = 0x0000_0002 | 0x0000_0004 | 0x0000_0010;

    unsafe fn sid_string(sid: *mut core::ffi::c_void) -> Option<String> {
        let mut s: *mut u16 = core::ptr::null_mut();
        if ConvertSidToStringSidW(sid, &mut s) == 0 { return None }
        let mut n = 0;
        while *s.add(n) != 0 { n += 1 }
        let out = String::from_utf16_lossy(core::slice::from_raw_parts(s, n));
        LocalFree(s as _);
        Some(out)
    }

    fn rights(mask: u32) -> u32 {
        GENERIC.iter().fold(mask, |m, &(g, s)| if mask & g != 0 { m | s } else { m })
    }

    fn me() -> Option<String> {
        unsafe {
            let mut tok: HANDLE = core::ptr::null_mut();
            if OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &mut tok) == 0 { return None }
            let mut buf = vec![0u64; 128];
            let mut len = 0u32;
            let ok = GetTokenInformation(tok, TokenUser, buf.as_mut_ptr() as _, (buf.len() * 8) as u32, &mut len);
            CloseHandle(tok);
            if ok == 0 { return None }
            sid_string((*(buf.as_ptr() as *const TOKEN_USER)).User.Sid)
        }
    }

    pub(super) fn check(p: &Path, h: HANDLE, own: bool) -> Result<(), String> {
        let me = me().ok_or_else(|| format!("{}: the current user's account cannot be read", p.display()))?;
        let trusted = |s: &str| s == me || s == SYSTEM || s == ADMINISTRATORS || s == TRUSTED_INSTALLER;
        let danger = if own { REPLACE | ADD } else { REPLACE };
        unsafe {
            let (mut owner, mut dacl, mut sd) = (core::ptr::null_mut(), core::ptr::null_mut::<ACL>(), core::ptr::null_mut());
            let e = GetSecurityInfo(h, SE_FILE_OBJECT, OWNER_SECURITY_INFORMATION | DACL_SECURITY_INFORMATION, &mut owner, core::ptr::null_mut(), &mut dacl, core::ptr::null_mut(), &mut sd);
            if e != 0 { return Err(format!("{}: its access control list cannot be read (error {e})", p.display())) }
            let out = (|| {
                let o = sid_string(owner).unwrap_or_default();
                if !trusted(&o) { return Err(format!("{} belongs to another user ({o})", p.display())) }
                if dacl.is_null() { return Err(format!("{} has no access control list, so every user can change it", p.display())) }
                let mut denied: Vec<(String, u32)> = Vec::new();
                for i in 0..(*dacl).AceCount as u32 {
                    let mut ace = core::ptr::null_mut();
                    if GetAce(dacl, i, &mut ace) == 0 { return Err(format!("{}: access entry {i} cannot be read", p.display())) }
                    let hdr = &*(ace as *const ACE_HEADER);
                    if hdr.AceFlags & INHERIT_ONLY != 0 { continue }
                    if hdr.AceType != ALLOWED && hdr.AceType != DENIED { return Err(format!("{} carries an access entry of type {} that this check does not read", p.display(), hdr.AceType)) }
                    let a = &*(ace as *const ACCESS_ALLOWED_ACE);
                    let sid = sid_string(&a.SidStart as *const u32 as *mut _).unwrap_or_default();
                    let mask = rights(a.Mask);
                    if hdr.AceType == DENIED { denied.push((sid, mask)); continue }
                    if trusted(&sid) || sid == OWNER_RIGHTS { continue }
                    let blocked = denied.iter().filter(|(d, _)| *d == sid || d == EVERYONE).fold(0, |m, (_, b)| m | b);
                    if mask & danger & !blocked != 0 {
                        let group = if denied.iter().any(|(d, _)| *d != sid && d != EVERYONE) { "; a deny entry for a group is not counted" } else { "" };
                        return Err(format!("{} can be changed by other users ({sid} holds write access{group})", p.display()));
                    }
                }
                Ok(())
            })();
            LocalFree(sd as _);
            out
        }
    }
}

#[cfg(windows)]
fn win_open(p: &Path, dir: bool) -> Result<File, String> {
    use std::os::windows::fs::OpenOptionsExt;
    const GENERIC_READ: u32 = 0x8000_0000;
    const READ_CONTROL: u32 = 0x0002_0000;
    const BACKUP_SEMANTICS: u32 = 0x0200_0000;
    const OPEN_REPARSE_POINT: u32 = 0x0020_0000;
    let access = if dir { READ_CONTROL | 0x0080 } else { GENERIC_READ | READ_CONTROL };
    let flags = if dir { BACKUP_SEMANTICS } else { OPEN_REPARSE_POINT };
    std::fs::OpenOptions::new().access_mode(access).share_mode(7).custom_flags(flags).open(p).map_err(|e| format!("{}: {e}", p.display()))
}

#[cfg(windows)]
fn hold(p: &Path) -> Result<File, String> {
    use std::os::windows::fs::OpenOptionsExt;
    std::fs::OpenOptions::new().access_mode(0x0002_0000 | 0x0080 | 0x0001).share_mode(3).custom_flags(0x0200_0000).open(p).map_err(|e| format!("{}: {e}", p.display()))
}

#[cfg(windows)]
fn file_id(p: &Path, f: &File) -> Result<(u64, [u8; 16]), String> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Storage::FileSystem::{FileIdInfo, GetFileInformationByHandleEx, FILE_ID_INFO};
    let mut i: FILE_ID_INFO = unsafe { core::mem::zeroed() };
    let ok = unsafe { GetFileInformationByHandleEx(f.as_raw_handle() as _, FileIdInfo, &mut i as *mut FILE_ID_INFO as _, core::mem::size_of::<FILE_ID_INFO>() as u32) } != 0;
    #[cfg(test)]
    let ok = ok && !NO_FILE_ID.with(|n| n.get());
    if !ok || i.FileId.Identifier == [0; 16] {
        return Err(format!("{}: its file system does not report a 128-bit file id, so it cannot be told apart from a replacement ({})", p.display(), std::io::Error::last_os_error()));
    }
    Ok((i.VolumeSerialNumber, i.FileId.Identifier))
}

#[cfg(windows)]
pub(crate) fn open_dir(dir: &Path) -> Result<Dir, String> {
    use std::os::windows::io::AsRawHandle;
    let real = std::fs::canonicalize(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    for a in real.ancestors().skip(1) {
        let h = win_open(a, true)?;
        acl::check(a, h.as_raw_handle() as _, false)?;
    }
    let h = hold(&real)?;
    if !h.metadata().map_err(|e| e.to_string())?.is_dir() { return Err(format!("{} is not a directory", dir.display())) }
    acl::check(dir, h.as_raw_handle() as _, true)?;
    between_dir();
    let path = plain(real.clone());
    if file_id(&path, &win_open(&path, true)?)? != file_id(dir, &h)? { return Err(format!("{} changed while it was checked", dir.display())) }
    Ok(Dir { path, long: real, held: h })
}

#[cfg(windows)]
fn plain(real: PathBuf) -> PathBuf {
    let Some(s) = real.to_str() else { return real };
    let p = PathBuf::from(match (s.strip_prefix(r"\\?\UNC\"), s.strip_prefix(r"\\?\")) {
        (Some(unc), _) => format!(r"\\{unc}"),
        (None, Some(local)) => local.to_string(),
        (None, None) => return real,
    });
    if p.has_root() && std::fs::canonicalize(&p).is_ok_and(|c| c == real) { p } else { real }
}

#[cfg(windows)]
pub(crate) fn pin(checked: &Dir, dir: &Path) -> Result<Dir, String> {
    let d = open_dir(dir)?;
    if file_id(dir, &d.held)? != file_id(&checked.path, &checked.held)? { return Err(format!("{} is no longer the plug-in directory that was checked", dir.display())) }
    Ok(d)
}

#[cfg(windows)]
pub(crate) fn inside(checked: &Dir, target: &Path) -> Result<(), String> {
    use std::os::windows::fs::{MetadataExt, OpenOptionsExt};
    use std::os::windows::io::AsRawHandle;
    let base = std::path::absolute(&checked.path).map_err(|e| format!("{}: {e}", checked.path.display()))?;
    let outside = || format!("{} is outside the plug-in directory {}", target.display(), base.display());
    let rest = target.strip_prefix(&base).map_err(|_| outside())?;
    let volume = file_id(&checked.path, &checked.held)?.0;
    let mut p = checked.long.clone();
    for c in rest.components() {
        let std::path::Component::Normal(n) = c else { return Err(outside()) };
        p.push(n);
        let f = match std::fs::OpenOptions::new().access_mode(0x0002_0000 | 0x0080).share_mode(7).custom_flags(0x0200_0000 | 0x0020_0000).open(&p) {
            Ok(f) => f,
            Err(e) if matches!(e.kind(), std::io::ErrorKind::NotFound | std::io::ErrorKind::InvalidFilename) => return Ok(()),
            Err(e) => return Err(format!("{}: {e}", p.display())),
        };
        if f.metadata().map_err(|e| e.to_string())?.file_attributes() & 0x400 != 0 { return Err(format!("{} is a link or mount point inside the plug-in directory", p.display())) }
        if file_id(&p, &f)?.0 != volume { return Err(format!("{} is on another volume than the plug-in directory", p.display())) }
        acl::check(&p, f.as_raw_handle() as _, true)?;
    }
    Ok(())
}

#[cfg(windows)]
fn open_file(d: &Dir, name: &OsStr) -> Result<File, String> {
    use std::os::windows::io::AsRawHandle;
    let p = d.path.join(name);
    let f = win_open(&p, false)?;
    if !f.metadata().map_err(|e| e.to_string())?.is_file() { return Err(format!("{} is not a regular file", p.display())) }
    acl::check(&p, f.as_raw_handle() as _, true)?;
    Ok(f)
}

#[cfg(not(any(unix, windows)))]
pub(crate) fn open_dir(dir: &Path) -> Result<Dir, String> {
    Err(format!("{}: plug-in manifests are read only on Unix and Windows", dir.display()))
}

#[cfg(not(any(unix, windows)))]
fn open_file(_: &Dir, _: &OsStr) -> Result<File, String> {
    Err("plug-in manifests are read only on Unix and Windows".into())
}
