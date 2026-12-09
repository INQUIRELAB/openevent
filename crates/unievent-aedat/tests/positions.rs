use std::path::PathBuf;
use unievent_aedat::Aedat4Reader;

#[test]
fn an_unclosed_file_carries_its_truncated_tail_offset() {
    let root = PathBuf::from(std::env::var("EVENT_VISION_SDK_OPENEB_REF").unwrap_or_default());
    for name in ["sparklers_LZ4_unclosed.aedat4", "sparklers_ZSTD_unclosed.aedat4"] {
        let p = root.join("data_extra/aedat4").join(name);
        if !p.exists() {
            eprintln!("NOT RUN: {name} not under EVENT_VISION_SDK_OPENEB_REF");
            continue;
        }
        let size = std::fs::metadata(&p).unwrap().len();
        let l = Aedat4Reader::open(&p).unwrap().read_all(None).unwrap().1;
        let site = l.sites().iter().find(|s| &*s.name == "truncated_bytes").unwrap_or_else(|| panic!("NO_TRUNCATED_SITE_{name}: {}", l.to_json()));
        assert!(site.bytes.0 < site.bytes.1 && site.bytes.1 == size, "TAIL_{name}_SIZE_{size}: {:?}", site.bytes);
    }
}
