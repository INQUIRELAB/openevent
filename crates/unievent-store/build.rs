fn main() {
    println!("cargo:rerun-if-changed=csrc");
    let feats = std::env::var("CARGO_CFG_TARGET_FEATURE").unwrap_or_default();
    let mut b = cc::Build::new();
    b.file("csrc/oes2.c").file("csrc/oes5.c").file("csrc/oes6.c").include("csrc").opt_level(3).flag_if_supported("-std=gnu11").warnings(false);
    for f in ["avx512f", "avx512bw", "avx512vl", "avx512vbmi2", "bmi2"] {
        if feats.split(',').any(|x| x == f) {
            b.flag(&format!("-m{f}"));
        }
    }
    b.compile("oes2");
    println!("cargo:rustc-link-lib=m");
}
