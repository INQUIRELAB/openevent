//! Compile an ordinary consumer with no test seam feature, even when this workspace enables it elsewhere.
#[test]
fn today_genx320_test_seam_is_private_without_feature() {
    let path = std::env::temp_dir().join(format!("event-vision-sdk-seam-consumer-{}-{}", std::process::id(), std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
    struct Scratch(std::path::PathBuf);
    impl Drop for Scratch { fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.0); } }
    let scratch = Scratch(path);
    std::fs::create_dir_all(scratch.0.join("src")).unwrap();
    std::fs::write(scratch.0.join("Cargo.toml"), format!("[package]\nname='seam-consumer'\nversion='0.0.0'\nedition='2021'\n[workspace]\n[dependencies]\nunievent-backend-genx320={{path={:?},default-features=false}}\n", env!("CARGO_MANIFEST_DIR"))).unwrap();
    std::fs::write(scratch.0.join("src/main.rs"), "fn main() { let _ = unievent_backend_genx320::seam::At::Taken; }\n").unwrap();
    let out = std::process::Command::new(std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into())).args(["check", "--offline", "--quiet"]).arg("--manifest-path").arg(scratch.0.join("Cargo.toml")).arg("--target-dir").arg(scratch.0.join("target")).output().unwrap();
    let error = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success() && error.contains("module `seam` is private"), "default consumer could use the seam, or failed for another reason: {error}");
}
