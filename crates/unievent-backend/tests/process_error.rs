use std::error::Error;
use unievent_backend::harness::{certify_process, Plan, ProcessJob};
fn io_source(error: &impl Error) -> Option<&std::io::Error> {
    error.source()?.downcast_ref::<std::io::Error>()
}
#[test]
fn today_certification_preserves_spawn_io_error() {
    let command = std::process::Command::new("/event-vision-sdk-definitely-absent-worker");
    let error = certify_process(Plan::default(), ProcessJob::new(command, vec![])).unwrap_err();
    assert!(io_source(&error).is_some_and(|e| e.kind() == std::io::ErrorKind::NotFound), "spawn I/O source was erased: {error}");
}
