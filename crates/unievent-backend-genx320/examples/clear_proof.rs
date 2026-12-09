//! The host-clearing proof on the GenX320 (I2): streams with each buffer
//! cleared on the host before it is queued again, under cache pressure on every core and delayed CPU access, through
//! quiet and busy phases (the STC filter on and off), and checks every frame's whole buffer:
//! - no all-zero word before the frame's first word that passes the end-of-frame test (the marker);
//! - nothing but zeros from the first zero word on (no marker-like word, no earlier frame's word);
//! - every word before the marker of a type EVT 2.1 defines.
//! It also counts the frames whose marker is followed by non-zero words before the first zero (written by this
//! frame's DMA, since the buffer was zero when queued), which is no violation.
//!
//! `--mode on` is the proof, `omit-end` and `omit-start` the negative controls (each skips one sync), `off` the
//! uncleared stream. `-touch` reads every cache line of each buffer right after it is queued, as a speculative fetch
//! may: `omit-start-touch` is the begin-access control with those lines cached, `on-touch` the proof under the same.
//! One JSON line per phase and a last one for the run.
//!
//! usage: clear_proof --frames N [--mode on|on-touch|omit-end|omit-start|omit-start-touch|off] [--pressure THREADS]
//!        [--delay-us MAX]
//!        [--phase-frames N] [--dev /dev/video0] [--nbuf 32]

#[cfg(target_os = "linux")]
#[path = "linux/clear_proof.rs"]
mod linux;

fn main() {
    #[cfg(target_os = "linux")]
    linux::main();
    #[cfg(not(target_os = "linux"))]
    eprintln!("clear_proof needs Linux (V4L2)");
}
