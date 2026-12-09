fn main() {
    println!("cargo:rustc-check-cfg=cfg(workspace_tests)");
    println!("cargo:rerun-if-changed=src/whole_tests.rs");
    if std::path::Path::new("src/whole_tests.rs").exists() {
        println!("cargo:rustc-cfg=workspace_tests");
    }
}
