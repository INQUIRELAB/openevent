//! Same-directory create-new output, committed only after the finished file is synced.
use std::fs::{self, File, OpenOptions};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

static NONCE: AtomicU64 = AtomicU64::new(0);

fn create_new_file(path: &Path) -> io::Result<File> {
    OpenOptions::new().write(true).create_new(true).open(path)
}

pub struct AtomicOutput {
    destination: PathBuf,
    temporary: PathBuf,
    committed: bool,
}

impl AtomicOutput {
    pub fn new(path: impl AsRef<Path>) -> io::Result<(Self, File)> {
        let destination = path.as_ref().to_path_buf();
        let parent = destination.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
        let name = destination.file_name().ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "output path has no filename"))?;
        for _ in 0..128 {
            let nonce = NONCE.fetch_add(1, Ordering::Relaxed);
            let time = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_nanos();
            let mut temp_name = std::ffi::OsString::from(".");
            temp_name.push(name);
            temp_name.push(format!(".partial-{}-{time:x}-{nonce:x}", std::process::id()));
            let temporary = parent.join(temp_name);
            match create_new_file(&temporary) {
                Ok(file) => return Ok((Self { destination, temporary, committed: false }, file)),
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(error) => return Err(error),
            }
        }
        Err(io::Error::new(io::ErrorKind::AlreadyExists, "cannot create a unique temporary output"))
    }

    pub fn temporary(&self) -> &Path { &self.temporary }

    pub fn commit(mut self, file: File) -> io::Result<()> {
        file.sync_all()?;
        drop(file);
        fs::rename(&self.temporary, &self.destination)?;
        self.committed = true;
        Ok(())
    }
}

impl Drop for AtomicOutput {
    fn drop(&mut self) {
        if !self.committed { let _ = fs::remove_file(&self.temporary); }
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::os::unix::fs::symlink;

    fn directory() -> PathBuf {
        let path = std::env::temp_dir().join(format!("event-vision-sdk-atomic-{}-{}", std::process::id(), NONCE.fetch_add(1, Ordering::Relaxed)));
        fs::create_dir(&path).unwrap();
        path
    }

    #[test]
    fn today_atomic_output_refuses_preplanted_symlinks() {
        let directory = directory();
        let victim = directory.join("victim");
        let temporary = directory.join("temporary");
        fs::write(&victim, b"keep me").unwrap();
        symlink(&victim, &temporary).unwrap();
        let result = create_new_file(&temporary);
        assert!(result.is_err() && fs::read(&victim).unwrap() == b"keep me", "ATOMIC_TEMP_MUST_USE_CREATE_NEW");
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn today_atomic_output_sync_precedes_replacement() {
        let directory = directory();
        let destination = directory.join("saved");
        fs::write(&destination, b"keep me").unwrap();
        let (output, file) = AtomicOutput::new(&destination).unwrap();
        drop(file);
        let result = output.commit(File::open("/dev/null").unwrap());
        assert!(result.is_err(), "ATOMIC_OUTPUT_MUST_SYNC_BEFORE_REPLACE");
        assert_eq!(fs::read(&destination).unwrap(), b"keep me");
        assert_eq!(fs::read_dir(&directory).unwrap().count(), 1);
        fs::remove_dir_all(directory).unwrap();
    }
}
