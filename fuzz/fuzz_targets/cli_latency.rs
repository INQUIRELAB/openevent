//! `event-vision-sdk latency audit-buffers`: a buffers.csv a user hands to the CLI. The CLI is a binary crate, so its module is
//! compiled into the target from source.
#![no_main]
use libfuzzer_sys::fuzz_target;

type R = Result<(), Box<dyn std::error::Error>>;

#[allow(dead_code)]
pub(crate) fn reported_status(code: i32) -> R {
    Err(format!("status {code}").into())
}

// What the capture-only code of the module reaches in the rest of the binary; none of it is on the audit path.
#[allow(dead_code)]
mod live {
    pub struct ReceiverReader;
    impl ReceiverReader {
        pub fn open(_: &std::path::Path, _: bool) -> Self {
            Self
        }
        pub fn read(&mut self) -> Result<unievent_capture::csi2::Snapshot, String> {
            Err("stub".into())
        }
        pub fn is_direct(&self) -> bool {
            false
        }
        pub fn request(&mut self) {}
        pub fn collect(&mut self) -> Result<unievent_capture::csi2::Snapshot, String> {
            Err("stub".into())
        }
    }
    pub fn profile_heap(_: Option<&str>) -> Result<String, String> {
        Ok("vidbuf_cached".into())
    }
}

#[allow(dead_code)]
pub(crate) fn usage_error(message: impl Into<String>) -> Box<dyn std::error::Error> {
    message.into().into()
}

#[allow(dead_code)]
pub(crate) fn stdout_is_broken() -> bool {
    false
}

#[allow(dead_code)]
#[path = "../../crates/unievent-cli/src/latency.rs"]
mod latency;

fuzz_target!(|data: &[u8]| {
    let Ok(text) = std::str::from_utf8(data) else { return };
    let _ = latency::audit_buffers(text);
});
