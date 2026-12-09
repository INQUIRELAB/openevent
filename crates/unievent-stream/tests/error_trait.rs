//! Error consumers work with alloc and without the crate's std feature.
#![no_std]
#![cfg(feature = "alloc")]
extern crate alloc;

#[test]
fn error_trait_without_std() {
    fn describe(error: &dyn core::error::Error) -> alloc::string::String { alloc::format!("{error}") }
    let error = unievent_stream::BatchError::BadPolarity { index: 4, value: 2 };
    assert_eq!(describe(&error), "event 4: polarity 2, not 0 or 1");
    assert!(core::error::Error::source(&error).is_none());
}
