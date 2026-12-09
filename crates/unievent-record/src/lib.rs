//! The exact archive (B3a_ARCHIVE_FORMAT.md, MCAP profile `event-vision-sdk` v1): one MCAP file per recording, written by
//! [`Recorder`] and read back by [`recover`] from any byte string. Every record carries an ordinal `ord`, consecutive
//! from 1 over every lane, and a CRC of its own that binds the recording id, so a cut, a flipped byte or a stale
//! block is detected and not returned as data, except with the probability a 32-bit CRC lets random damage through
//! (at most 2^-32 per record position tried; see the archive format reference). A packet message keeps the header bytes as they arrived and a payload
//! that decodes alone (XDC1 for EVT 2.1, zstd or raw otherwise), so packet identity, boundaries, unknown extensions
//! and partial tails survive byte for byte.
//!
//! The archive `closed.reason` is `source_end`, `stop` (a requested stop),
//! `evidence_overflow`, or `failed` (a source/session/lane failure). The latter
//! is an additive profile-v1 value: older strict readers reject it instead of
//! misreporting it as a requested stop. It does not change the packet wire version.
//!
//! The MCAP framing is written here, not taken from the `mcap` crate: the profile needs control of every chunk
//! boundary and of each record's bytes, and a reader that walks a damaged byte string record by record.

mod decl;
mod index;
pub use index::{summary_index, IndexedChunk, SummaryIndex};
pub use decl::OwnedDecl as OwnedDeclaration;
mod json;
pub mod mcap;
mod probe;
mod reader;
mod writer;
mod session;
#[cfg(feature = "seam")]
#[doc(hidden)]
pub mod seam;
pub use session::{SessionRecorder, MAX_RECORDER_WORKERS};
/// The exact archive writer; [`Recorder`] remains its compatibility name.
pub type ArchiveRecorder<S> = Recorder<S>;
/// Archive writer settings; [`Settings`] remains available.
pub type ArchiveSettings = Settings;

pub use probe::{need, probe_rate, FileProbe, Probe, SourceRates, StorageDecl};
pub use reader::{resume_gap, last_lookups, recover, recover_within, Body, BootLabel, Cause, DurabilityLabel, Mode, ReadError, Rec, Recovery, Stop, Streaming, UnsupportedVersion};
pub use unievent_codec::{DecodeBudget, ZSTD_MAX_RATIO};
pub use serde_json::Value as JsonValue;
pub use json::Witness;
pub use writer::{CloseReason, CloseState, Durability, Gap, Level, OpenError, OpenFailure, RecordError, Recorder, Settings, Storage, MAX_SOURCES};

use unievent_contract::{Preservation, Violation, WireError};

/// The MCAP profile name, and the `event_vision_sdk.session` profile version this crate reads and writes.
pub const PROFILE: &str = "event-vision-sdk";
pub const PROFILE_VERSION: &str = "1";
/// What the recorder's archive keeps (I8): the packets as admission saw them and every refused frame, byte for byte.
pub const PRESERVATION: Preservation = Preservation::ByteExact;
/// Envelope bytes before the packet's header region (section 2).
pub const ENVELOPE: usize = 24;
/// Refused-frame envelope bytes before the frame (section 5).
pub const REFUSED_ENVELOPE: usize = 32;
/// The transport's code for a frame longer than the declared `max_packet` (section 5).
pub const REFUSED_OVERSIZE: u16 = 0x0301;

/// The section 5 refusal code of a wire decoder error.
pub fn wire_code(e: &WireError) -> u16 {
    0x0100
        + match e {
            WireError::TooShort { .. } => 1,
            WireError::BadMagic => 2,
            WireError::UnknownVersion(_) => 3,
            WireError::HeaderLen => 4,
            WireError::PayloadLen => 5,
            WireError::CounterCount => 6,
            WireError::Crc { .. } => 7,
            WireError::UnknownCritical(_) => 8,
            WireError::BadField(_) => 9,
        }
}

/// The section 5 refusal code of an admission violation; a packet that breaks the single-packet rules keeps its
/// wire code.
pub fn violation_code(v: &Violation) -> u16 {
    0x0200
        + match v {
            Violation::Invalid(e) => return wire_code(e),
            Violation::Source => 1,
            Violation::Contract => 2,
            Violation::CrcCoverage => 3,
            Violation::Behind => 4,
            Violation::ClockEpoch => 5,
            Violation::Transaction => 6,
            Violation::Watermark => 7,
            Violation::End => 8,
        }
}

// Incremental slice-by-8 Castagnoli. The contract's equivalent one-shot helper is private.
const CASTAGNOLI: [[u32; 256]; 8] = {
    let mut t = [[0u32; 256]; 8];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 != 0 { (c >> 1) ^ 0x82F6_3B78 } else { c >> 1 };
            k += 1;
        }
        t[0][i] = c;
        i += 1;
    }
    let mut s = 1;
    while s < 8 {
        let mut i = 0;
        while i < 256 {
            let c = t[s - 1][i];
            t[s][i] = (c >> 8) ^ t[0][(c & 255) as usize];
            i += 1;
        }
        s += 1;
    }
    t
};

/// Incremental CRC-32C for record integrity, or accelerated CRC-32/ISO-HDLC for MCAP.
#[derive(Clone)]
pub struct Crc(CrcState);
#[derive(Clone)]
enum CrcState {
    Castagnoli(u32),
    Iso(crc32fast::Hasher),
}
impl Crc {
    pub fn c() -> Self { Self(CrcState::Castagnoli(!0)) }
    pub fn z() -> Self { Self(CrcState::Iso(crc32fast::Hasher::new())) }
    pub fn update(&mut self, bytes: &[u8]) -> &mut Self {
        match &mut self.0 {
            CrcState::Iso(h) => h.update(bytes),
            CrcState::Castagnoli(c) => {
                let t = &CASTAGNOLI;
                let mut words = bytes.chunks_exact(8);
                for w in &mut words {
                    let lo = *c ^ u32::from_le_bytes([w[0], w[1], w[2], w[3]]);
                    *c = t[7][(lo & 255) as usize] ^ t[6][((lo >> 8) & 255) as usize]
                        ^ t[5][((lo >> 16) & 255) as usize] ^ t[4][(lo >> 24) as usize]
                        ^ t[3][w[4] as usize] ^ t[2][w[5] as usize]
                        ^ t[1][w[6] as usize] ^ t[0][w[7] as usize];
                }
                for &b in words.remainder() {
                    *c = t[0][((*c ^ b as u32) & 255) as usize] ^ (*c >> 8);
                }
            }
        }
        self
    }
    pub fn value(&self) -> u32 {
        match &self.0 {
            CrcState::Castagnoli(c) => !c,
            CrcState::Iso(h) => h.clone().finalize(),
        }
    }
}

/// CRC-32/ISO-HDLC of `bytes`.
pub fn crc32(bytes: &[u8]) -> u32 {
    Crc::z().update(bytes).value()
}

pub(crate) fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

pub(crate) fn unhex(s: &str) -> Option<Vec<u8>> {
    if s.len() % 2 != 0 || s.bytes().any(|c| !matches!(c, b'0'..=b'9' | b'a'..=b'f')) {
        return None;
    }
    (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).ok()).collect()
}

const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

pub(crate) fn base64(b: &[u8]) -> String {
    let mut s = String::with_capacity(b.len().div_ceil(3) * 4);
    for c in b.chunks(3) {
        let n = (c[0] as u32) << 16 | (*c.get(1).unwrap_or(&0) as u32) << 8 | *c.get(2).unwrap_or(&0) as u32;
        for i in 0..4 {
            s.push(if i <= c.len() { B64[(n >> (18 - 6 * i) & 63) as usize] as char } else { '=' });
        }
    }
    s
}

pub(crate) fn unbase64(s: &str) -> Option<Vec<u8>> {
    let b = s.as_bytes();
    let pad = b.iter().rev().take_while(|&&c| c == b'=').count();
    // Padding is at most two `=`, only at the end; anything else would slice past a quantum.
    if b.len() % 4 != 0 || pad > 2 || b[..b.len() - pad].contains(&b'=') {
        return None;
    }
    let mut out = Vec::with_capacity(b.len() / 4 * 3);
    for (i, q) in b.chunks(4).enumerate() {
        let p = if (i + 1) * 4 == b.len() { pad } else { 0 };
        let mut n = 0u32;
        for (j, &c) in q.iter().enumerate() {
            let v = if j >= 4 - p { 0 } else { B64.iter().position(|&x| x == c)? as u32 };
            n = n << 6 | v;
        }
        out.extend_from_slice(&n.to_be_bytes()[1..4 - p]);
    }
    (base64(&out) == s).then_some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn incremental_crc_matches_independent_bitwise_definition() {
        fn reference(bytes: &[u8], poly: u32) -> u32 {
            let mut c = !0u32;
            for &b in bytes {
                c ^= b as u32;
                for _ in 0..8 { c = if c & 1 == 1 { (c >> 1) ^ poly } else { c >> 1 }; }
            }
            !c
        }
        let data: Vec<u8> = (0..300).map(|i| (i as u32).wrapping_mul(2654435761).rotate_left(7) as u8).collect();
        for start in 0..9 {
            for end in start..data.len() {
                let bytes = &data[start..end];
                for step in [1, 7, 8, 9, 31] {
                    let (mut c, mut z) = (Crc::c(), Crc::z());
                    for b in bytes.chunks(step) { c.update(b); z.update(b); }
                    assert_eq!(c.value(), reference(bytes, 0x82F6_3B78), "CRC32C {start}..{end} step {step}");
                    assert_eq!(z.value(), reference(bytes, 0xEDB8_8320), "CRC32 {start}..{end} step {step}");
                }
            }
        }
    }

    #[test]
    fn crc_catalogue_and_base64() {
        assert_eq!(Crc::c().update(b"123456789").value(), 0xE306_9283);
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
        for b in [&b""[..], b"a", b"ab", b"abc", b"abcd"] {
            assert_eq!(unbase64(&base64(b)).as_deref(), Some(b));
        }
        assert_eq!(base64(b"ab"), "YWI=");
        for bad in ["====", "A===", "=AAA", "AA=A", "AA==AAAA"] {
            assert_eq!(unbase64(bad), None, "{bad}");
        }
    }
}


#[cfg(test)]
mod spool_tests {
    use super::*;
    use std::{fs::File, io};
    struct Fast;
    impl Probe for Fast {
        fn elapsed(&self, _: std::time::Instant) -> std::time::Duration { std::time::Duration::from_nanos(1) }
        fn write_all(&mut self, _: &[u8]) -> io::Result<()> { Ok(()) }
        fn sync_data(&mut self) -> io::Result<()> { Ok(()) }
    }
    #[test]
    fn today_file_index_spools_are_beside_archive() {
        #[cfg(feature = "seam")]
        let _runtime = crate::seam::deterministic();
        let directory = tempfile::tempdir().unwrap();
        let archive = directory.path().join("capture.mcap");
        let output = File::create(&archive).unwrap();
        let mut s = Settings::default(); s.storage.probe_bytes = 4096;
        s.storage.frame_ceiling = 1; s.storage.byte_ceiling = 1; s.storage.evidence_ceiling = 0;
        let r = Recorder::open(output, s, &mut Fast, [9; 16], 0, 0).unwrap();
        for path in writer::index_spool_paths(&r).unwrap() {
            assert_eq!(path.parent().map(|p| std::fs::canonicalize(p).unwrap()), Some(std::fs::canonicalize(directory.path()).unwrap()), "archive index spool used another filesystem");
        }
    }
}
