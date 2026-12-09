//! The storage envelope (see the archive format reference, Envelope): at open the recorder measures the synced write rate
//! of the storage it records to, and refuses to open when the rates the profile declares cannot fit, naming both.

use std::fs::File;
use std::io::{self, Write};
use std::path::Path;
use std::time::{Duration, Instant};

/// Bytes between two `sync_data` calls of the probe: each sync forces them past the page cache.
pub const PROBE_SYNC: u64 = 4 << 20;

/// Total wire-frame workload declared for a source, including data, controls and refused frames.
///
/// These are source-owner guarantees, not measured averages or rates inferred from a sensor name. Include full
/// packet headers and CRCs in `byte_ceiling`. For multiple simultaneous sources, declare their aggregate rates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SourceRates {
    pub frame_ceiling: u64,
    pub byte_ceiling: u64,
}

/// What the profile declares for the open check, and the probe size. Persisted as the session's `storage` member.
/// `StorageDecl::default()` retains the legacy explicit budget; recorder defaults require a source instead.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StorageDecl {
    /// Incompressible bytes the probe writes (default 64 MiB).
    pub probe_bytes: u64,
    /// Frames per second at the acquisition boundary, admitted or refused.
    pub frame_ceiling: u64,
    /// Bytes per second of every delivered frame.
    pub byte_ceiling: u64,
    /// JSON charge per second the clock estimator and durability level write.
    pub evidence_ceiling: u64,
    /// The session's stated file-to-raw ratio; only 1 holds for every scene.
    pub ratio: f64,
}

impl Default for StorageDecl {
    fn default() -> Self {
        StorageDecl { probe_bytes: 64 << 20, frame_ceiling: 65_536, byte_ceiling: 256 << 20, evidence_ceiling: 1 << 20, ratio: 1.0 }
    }
}

impl StorageDecl {
    /// Mandatory ceilings and the probe must be positive; evidence may be explicitly zero.
    pub fn validate(&self) -> io::Result<()> {
        if self.probe_bytes == 0 || self.frame_ceiling == 0 || self.byte_ceiling == 0 || !self.ratio.is_finite() || self.ratio <= 0.0 {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "declare total source SourceRates.frame_ceiling and SourceRates.byte_ceiling with Settings::for_source_rates, or explicitly set positive storage frame_ceiling and byte_ceiling and an evidence_ceiling (may be zero); probe_bytes and a finite positive ratio are also required"));
        }
        Ok(())
    }
}

/// Where the probe writes: a temporary file beside the recording, or a test's throttled layer.
pub trait Probe {
    fn write_all(&mut self, b: &[u8]) -> io::Result<()>;
    fn sync_data(&mut self) -> io::Result<()>;
    /// Elapsed time of this probe's writes and syncs. Real storage uses the monotonic clock;
    /// virtual storage may report its modeled duration so admission tests do not measure host speed.
    fn elapsed(&self, start: Instant) -> Duration {
        #[cfg(feature = "seam")]
        { crate::seam::elapsed(start) }
        #[cfg(not(feature = "seam"))]
        { start.elapsed() }
    }
}

/// A probe file beside the recording, removed when dropped.
pub struct FileProbe {
    file: File,
}

impl FileProbe {
    pub fn beside(recording: &Path) -> io::Result<Self> {
        let parent = recording.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or_else(|| Path::new("."));
        Ok(FileProbe { file: tempfile::tempfile_in(parent)? })
    }
}

impl Probe for FileProbe {
    fn write_all(&mut self, b: &[u8]) -> io::Result<()> {
        self.file.write_all(b)
    }
    fn sync_data(&mut self) -> io::Result<()> {
        self.file.sync_data()
    }
}

/// Writes `bytes` of incompressible data with a `sync_data` every 4 MiB (`PROBE_SYNC`) and at the end, and returns the
/// achieved rate in bytes per second.
pub fn probe_rate(p: &mut dyn Probe, bytes: u64) -> io::Result<u64> {
    // One random block, made before the clock starts, each 4 KiB page stamped with its offset: no page repeats and
    // none compresses, so the file system cannot shrink the probe, and generating it costs the clock nothing.
    let mut block = vec![0u8; 1 << 20];
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    for c in block.chunks_exact_mut(8) {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        c.copy_from_slice(&x.to_le_bytes());
    }
    let time = crate::session::Time::capture();
    let _runtime = time.enter();
    let t = time.now();
    let (mut done, mut since) = (0u64, 0u64);
    while done < bytes {
        for (k, c) in block.chunks_exact_mut(4096).enumerate() {
            c[..8].copy_from_slice(&(done + 4096 * k as u64).to_le_bytes());
        }
        let n = (bytes - done).min(block.len() as u64);
        p.write_all(&block[..n as usize])?;
        done += n;
        since += n;
        if since >= PROBE_SYNC || done == bytes {
            p.sync_data()?;
            since = 0;
        }
    }
    let s = p.elapsed(t).as_secs_f64().max(1e-9);
    Ok((bytes as f64 / s) as u64)
}

/// File bytes per second the declared ceilings can need: the stated ratio of the frame bytes, the refused-frame
/// framing paid per frame (79 B, the larger of the two record charges), the evidence, and the framing of the chunks
/// these rates close each second (one per 4 MiB of charge, one by age, each at most 130 + 25k bytes for `k` channels).
pub fn need(d: &StorageDecl, channels: u64) -> u64 {
    let framing = 79u64.saturating_mul(d.frame_ceiling);
    let charge = d.byte_ceiling.saturating_add(framing).saturating_add(d.evidence_ceiling);
    let chunks = charge.div_ceil(4 << 20) + 1;
    ((d.ratio * d.byte_ceiling as f64).ceil() as u64).saturating_add(framing).saturating_add(d.evidence_ceiling)
        .saturating_add(chunks.saturating_mul(130u64.saturating_add(25u64.saturating_mul(channels))))
}

#[cfg(all(test, feature = "seam"))]
mod tests {
    use super::*;
    use std::sync::{Arc, atomic::{AtomicU64, Ordering}};
    struct ChargedProbe { elapsed: Arc<AtomicU64>, writes: u64, syncs: u64 }
    impl Probe for ChargedProbe {
        fn write_all(&mut self, _: &[u8]) -> io::Result<()> { self.writes += 1; self.elapsed.fetch_add(1, Ordering::SeqCst); Ok(()) }
        fn sync_data(&mut self) -> io::Result<()> { self.syncs += 1; self.elapsed.fetch_add(1, Ordering::SeqCst); Ok(()) }
    }
    #[test]
    fn default_probe_measurement_uses_logical_elapsed() {
        let base = Instant::now() + Duration::from_secs(3600);
        let elapsed = Arc::new(AtomicU64::new(0)); let clock = elapsed.clone();
        let _runtime = crate::seam::install(Arc::new(move || base + Duration::from_nanos(clock.load(Ordering::SeqCst))),
            Arc::new(|_| crate::seam::Receive::Reply));
        let mut probe = ChargedProbe { elapsed, writes: 0, syncs: 0 };
        let rate = probe_rate(&mut probe, 4096).unwrap();
        assert!((2_047_999_999_999..=2_048_000_000_000).contains(&rate) && probe.elapsed(base) == Duration::from_nanos(2) && probe.writes == 1 && probe.syncs == 1, "probe did not charge its logical write and sync: {rate}, writes={}, syncs={}", probe.writes, probe.syncs);
    }
}
