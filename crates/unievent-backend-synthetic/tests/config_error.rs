use std::error::Error;
use unievent_backend_synthetic::{Options, Synthetic};
fn message(error: &impl Error) -> String { error.to_string() }
#[test]
fn synthetic_configuration_errors_implement_error() {
    let error = Synthetic::new(Options { window: 0, ..Default::default() }).err().unwrap();
    assert!(message(&error).contains("window"));
}
