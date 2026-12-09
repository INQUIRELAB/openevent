//! Contained regular-file opens and bounded reads for browser-visible disk data.

use std::fs::{File, OpenOptions};
use std::io::{self, Read};
use std::path::{Path, PathBuf};

pub const META_MAX: u64 = 256 << 10;
pub const THUMB_MAX: u64 = 4 << 20;

pub fn open_regular(root: &Path, path: &Path) -> io::Result<File> {
    let reject = || io::Error::other("Not a contained regular file.");
    let root = root.canonicalize()?;
    let before = std::fs::symlink_metadata(path)?;
    if before.file_type().is_symlink() || !before.is_file() { return Err(reject()); }
    if !path.canonicalize()?.starts_with(&root) { return Err(reject()); }
    let mut opts = OpenOptions::new();
    opts.read(true);
    #[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        use std::os::unix::fs::OpenOptionsExt;
        #[cfg(target_arch = "x86_64")]
        const NOFOLLOW: i32 = 0o400000;
        #[cfg(target_arch = "aarch64")]
        const NOFOLLOW: i32 = 0o100000;
        opts.custom_flags(NOFOLLOW | 0o4000);
    }
    let f = opts.open(path)?;
    if !f.metadata()?.is_file() { return Err(reject()); }
    #[cfg(target_os = "linux")]
    {
        // Check the actual opened object as well, including a changed parent directory.
        let opened = pinned_path(&f, path).canonicalize()?;
        if !opened.starts_with(&root) { return Err(reject()); }
    }
    Ok(f)
}

/// Keep `file` alive while a path-based decoder uses this name, including its seeks.
pub fn pinned_path(_file: &File, _original: &Path) -> PathBuf {
    #[cfg(target_os = "linux")]
    {
        use std::os::fd::AsRawFd;
        PathBuf::from(format!("/proc/self/fd/{}", _file.as_raw_fd()))
    }
    #[cfg(not(target_os = "linux"))]
    { _original.to_path_buf() }
}

pub fn read(root: &Path, path: &Path, limit: u64) -> io::Result<Vec<u8>> {
    let f = open_regular(root, path)?;
    if f.metadata()?.len() > limit { return Err(io::Error::other("File is too large.")); }
    let mut bytes = Vec::new();
    f.take(limit + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > limit { return Err(io::Error::other("File is too large.")); }
    Ok(bytes)
}
