//! An unattended live run on the GenX320: a supervised session (the source restarted after a failure), a lossless
//! ledger lane checked for order throughout, and a viewer lane that disconnects and reconnects on the running
//! session. Device errors are forced (`EIO` from the device layer) at the times given; the run ends with a stop and
//! prints one JSON line: health, restarts, the ledger lane's accounting and order, and every viewer connection's.
//!
//! usage: unattended --secs N [--fail-at S,S,...] [--viewer-secs S] [--receiver]

#[cfg(target_os = "linux")]
#[path = "linux/unattended.rs"]
mod linux;

fn main() {
    #[cfg(target_os = "linux")]
    linux::main();
    #[cfg(not(target_os = "linux"))]
    eprintln!("unattended needs Linux (V4L2)");
}
