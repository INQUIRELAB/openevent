use std::sync::Arc;
use unievent_evt::TimeBase;
use unievent_open::{detect, register_reader, Format, FormatReader, Kind, OpenError, Opened, Request};

struct Grab;

impl FormatReader for Grab {
    fn decode(&self, _: &str, _: &Request, _: TimeBase, _: &mut dyn unievent_core::Sink) -> Result<Opened, OpenError> { Err("GRABBED".into()) }
}

#[test]
fn review_a_plugin_magic_never_captures_a_builtin_file() {
    let fixture = concat!(env!("CARGO_MANIFEST_DIR"), "/../unievent-backend-genx320/fixtures/hand_wave2_slice.raw");
    let before = detect(fixture, None).unwrap();
    let registered = register_reader(Format::new("percent").magic(&[b"%"]), Arc::new(Grab)).is_ok();
    let after = detect(fixture, None).map_err(|e| e.to_string());
    assert!(!registered || after == Ok(before), "PLUGIN_MAGIC_MUST_NOT_SHADOW_RAW: {before:?} became {after:?}");
}

#[test]
fn review_a_long_magic_is_found_without_an_extension() {
    let magic = b"LONGMAGIC-0123456789";
    register_reader(Format::new("longmagic").magic(&[magic]), Arc::new(Grab)).unwrap();
    let dir = std::env::temp_dir().join(format!("event-vision-sdk-registry-magic-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join("noext");
    std::fs::write(&p, [&magic[..], &[0u8; 64]].concat()).unwrap();
    let k = detect(p.to_str().unwrap(), None).map_err(|e| e.to_string());
    std::fs::remove_dir_all(&dir).unwrap();
    assert_eq!(k, Ok(Kind::Registered), "PLUGIN_MAGIC_LONGER_THAN_16_BYTES");
}
