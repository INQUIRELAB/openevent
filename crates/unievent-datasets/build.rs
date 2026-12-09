fn main() {
    let dir = "third_party/lzf";
    for f in ["lzf_filter.c", "lzf_c.c", "lzf_d.c", "lzf.h", "lzfP.h"] {
        println!("cargo:rerun-if-changed={dir}/{f}");
    }
    println!("cargo:rerun-if-changed=build.rs");
    let mut build = cc::Build::new();
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") && std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("gnu") {
        build.define("_int64", "__int64");
    }
    build
        .include(dir)
        .file(format!("{dir}/lzf_filter.c"))
        .file(format!("{dir}/lzf_c.c"))
        .file(format!("{dir}/lzf_d.c"))
        .define("lzf_filter", "event_vision_sdk_lzf_filter")
        .define("lzf_compress", "event_vision_sdk_lzf_compress")
        .define("lzf_decompress", "event_vision_sdk_lzf_decompress")
        .warnings(false)
        .opt_level(2)
        .compile("event_vision_sdk_lzf");
}
