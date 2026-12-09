//! Error consumers work with alloc and without the crate's std feature.
#![no_std]
#![cfg(feature = "alloc")]
extern crate alloc;

#[test]
fn error_trait_without_std() {
    fn describe(error: &dyn core::error::Error) -> alloc::string::String { alloc::format!("{error}") }
    let error = unievent_evidence::ReservedAcquisition(1 << 63);
    assert_eq!(describe(&error), "acquisition id 9223372036854775808 lies in the minted range [2^63, 2^64); a durable id lies in [0, 2^63)");
    assert!(core::error::Error::source(&error).is_none());
}
