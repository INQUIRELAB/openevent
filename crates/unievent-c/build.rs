fn main() {
    println!("cargo:rerun-if-changed=src/lib.rs");
    let src = std::fs::read_to_string("src/lib.rs").expect("src/lib.rs");
    let abi = src.lines().find_map(|l| l.strip_prefix("pub const UE_ABI_VERSION: u32 = ")?.strip_suffix(';')).expect("UE_ABI_VERSION in src/lib.rs");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux") {
        println!("cargo:rustc-cdylib-link-arg=-Wl,-soname,libevent_vision_sdk.so.{abi}");
    }
}
