//! Profile files (TOML) a user hands to the CLI or the live session: resolution, canonical round trip, session text.
#![no_main]
use libfuzzer_sys::fuzz_target;
use unievent_profile::{genx320, resolve, resolve_with, Session};

fuzz_target!(|data: &[u8]| {
    let Ok(text) = std::str::from_utf8(data) else { return };
    let dev = genx320();
    // A mask file the caller can supply: the bytes are the name itself, so a name picks its own content.
    let masks = |name: &str| Some(name.as_bytes().repeat(2));
    for r in [resolve(text, &dev), resolve_with(text, &dev, &masks)] {
        let Ok(r) = r else { continue };
        let again = resolve(&r.to_toml(), &dev).expect("a resolved profile's canonical text must resolve again");
        assert_eq!(again, r, "canonical round trip changed the profile");
        assert_eq!(again.hash(), r.hash());
        let _ = r.filter_chain(dev.geometry);
        let _ = r.filter_chain((1, 1));
        let _ = r.filter_chain((u16::MAX, u16::MAX));
    }
    let _ = Session::parse(text, &dev);
});
