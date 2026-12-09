use std::error::Error;
use unievent_capture::csi2::Snapshot;
fn message(error: &impl Error) -> String { error.to_string() }
#[test]
fn receiver_parse_errors_implement_error() {
    let error = Snapshot::parse("CSI2_DISCARDS_OVERFLOW 0xzz\n").unwrap_err();
    assert!(message(&error).contains("bad value"));
}
