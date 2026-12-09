//! Preserve OS errors across the existing string-based worker protocol.
use pyo3::prelude::*;
use std::{error::Error, fmt::Display, io};

const OS_ERROR_TRAILER: &str = "\n\u{1e}event_vision_sdk.io:";
const MEMORY_ERROR_PREFIX: &str = "\u{1e}event_vision_sdk.memory:";
/// The last line of a read or write error that is not an OS error: where an agent gets a receipt with candidates.
pub const AGENT_HINT: &str = "for a receipt with candidates: ue.agent.open_plan(path)";

pub fn with_hint(message: String) -> String {
    if message.ends_with(AGENT_HINT) { message } else { format!("{message}\n{AGENT_HINT}") }
}

pub fn memory_message(error: impl Display) -> String {
    format!("{MEMORY_ERROR_PREFIX}{error}")
}

/// Retains the original raw OS code and caller-visible path before formatting an error.
/// The private trailer survives contextual prefixes and cross-thread string channels.
pub fn io_message(error: impl Error + 'static, path: impl Into<String>) -> String {
    let path = path.into();
    let text = format!("{path}: {error}");
    let mut source: Option<&(dyn Error + 'static)> = Some(&error);
    while let Some(cause) = source {
        if let Some(errno) = cause.downcast_ref::<io::Error>().and_then(io::Error::raw_os_error) {
            return format!("{text}{OS_ERROR_TRAILER}{}", serde_json::json!({"errno": errno, "filename": path}));
        }
        source = cause.source();
    }
    text
}

fn details(error: impl Display) -> (String, Option<(i32, String)>) {
    let text = error.to_string();
    if let Some((message, payload)) = text.rsplit_once(OS_ERROR_TRAILER) {
        if let Ok(value) = serde_json::from_str::<serde_json::Value>(payload) {
            if let (Some(errno), Some(filename)) = (value["errno"].as_i64().and_then(|n| i32::try_from(n).ok()), value["filename"].as_str()) {
                return (message.to_string(), Some((errno, filename.to_string())));
            }
        }
    }
    (text, None)
}

/// Add the source path once an error leaves a decoder that only owns a reader.
pub fn with_filename(error: String, path: &str) -> String {
    let (message, info) = details(&error);
    match info {
        Some((errno, filename)) if filename.is_empty() => format!("{path}: {}{OS_ERROR_TRAILER}{}", message.trim_start_matches(": "), serde_json::json!({"errno": errno, "filename": path})),
        _ => error,
    }
}

#[cfg(not(windows))]
fn os_args(errno: i32, message: String, filename: String) -> (i32, String, String) {
    (errno, message, filename)
}

#[cfg(windows)]
fn os_args(code: i32, message: String, filename: String) -> (i32, String, String, i32) {
    (code, message, filename, code)
}

pub fn read_error(error: impl Display) -> PyErr {
    match details(error) {
        (message, Some((errno, filename))) => crate::ReadError::new_err(os_args(errno, message, filename)),
        (message, None) => crate::ReadError::new_err(with_hint(message)),
    }
}

pub fn write_error(error: impl Display) -> PyErr {
    let error = error.to_string();
    if let Some(message) = error.strip_prefix(MEMORY_ERROR_PREFIX) {
        return pyo3::exceptions::PyMemoryError::new_err(message.to_string());
    }
    match details(error) {
        (message, Some((errno, filename))) => crate::WriteError::new_err(os_args(errno, message, filename)),
        (message, None) => crate::WriteError::new_err(with_hint(message)),
    }
}

pub fn read_io_error(error: io::Error, path: impl Into<String>) -> PyErr {
    read_error(io_message(error, path))
}

pub fn write_io_error(error: io::Error, path: impl Into<String>) -> PyErr {
    if error.kind() == io::ErrorKind::OutOfMemory {
        return pyo3::exceptions::PyMemoryError::new_err(error.to_string());
    }
    write_error(io_message(error, path))
}
