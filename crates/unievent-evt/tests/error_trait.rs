//! Error consumers work with alloc and without the crate's std feature.
#![no_std]
#![cfg(feature = "alloc")]
extern crate alloc;

#[test]
fn error_trait_without_std() {
    fn describe(error: &dyn core::error::Error) -> alloc::string::String { alloc::format!("{error}") }
    let error = unievent_evt::encode::EncodeError::NegativeTime { index: 3 };
    assert_eq!(describe(&error), "event 3: negative time");
    assert!(core::error::Error::source(&error).is_none());
}
