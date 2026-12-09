//! Compiles the crate's copy of LZ4 1.10's block decoder (`csrc/`) into a static library, optimized whatever the
//! profile (the C decoder is many times slower unoptimized).
fn main() {
    println!("cargo:rerun-if-changed=csrc");
    println!("cargo::rustc-check-cfg=cfg(ue_aedat_fast)");
    cc::Build::new().file("csrc/unievent_lz4.c").include("csrc").opt_level(3).warnings(false).compile("unievent_lz4");
    let arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if arch == "x86_64" && os == "linux" {
        let mut b = cc::Build::new();
        b.file("csrc/ue_aedat_fast.c").opt_level(3).warnings(false);
        for f in ["-mavx512f", "-mavx512bw", "-mavx512vl", "-mbmi2", "-mavx2", "-pthread"] { b.flag(f); }
        b.compile("unievent_aedat_fast");
        println!("cargo:rustc-cfg=ue_aedat_fast");
    }
}
