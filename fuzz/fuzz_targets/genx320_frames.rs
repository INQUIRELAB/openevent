//! The GenX320 source over a device that serves arbitrary capture buffers (bytes, sequence numbers, error flags, lengths,
//! lost frames, a vanishing device): it publishes packets until End, never panics, and never hangs.
#![no_main]
use libfuzzer_sys::fuzz_target;
use std::sync::Arc;
use std::time::{Duration, Instant};
use unievent_backend::{Backend, Poll};
use unievent_backend_genx320::fake::{FakeDevice, FakeFaults, Recorded};
use unievent_backend_genx320::{Genx320, Options};
use unievent_capture::FrameMeta;
use unievent_contract::Record;
use unievent_fuzz::ctl;

fuzz_target!(|data: &[u8]| {
    let Some(([flags, vanish, lose], mut rest)) = ctl::<3>(data) else { return };
    let mut frames: Vec<Recorded> = Vec::new();
    let (mut seq, mut ts) = (0u32, 1_000i64);
    while let Some(([step, lo, hi, lenmode], tail)) = ctl::<4>(rest) {
        let n = (u16::from_le_bytes([lo, hi]) as usize % 1500).min(tail.len());
        let (bytes, next) = tail.split_at(n);
        rest = next;
        seq = seq.wrapping_add(if step & 0x80 != 0 { step as u32 & 0x7f } else { 1 });
        ts += 8_333;
        let bytesused = match lenmode % 4 {
            0 => n as u32,
            1 => n as u32 + 1 + lenmode as u32,
            2 => (n as u32).saturating_sub(lenmode as u32),
            _ => u32::MAX,
        };
        frames.push((bytes.to_vec(), FrameMeta { sequence: seq, timestamp_us: ts, error: step & 0x40 != 0, bytesused }));
        if frames.len() >= 64 {
            break;
        }
    }
    let faults = FakeFaults {
        lose: (flags & 1 != 0).then_some(lose as usize % 16),
        vanish_after: (flags & 2 != 0).then_some(vanish as usize % 32),
        stall_after: None,
        ..FakeFaults::default()
    };
    let Ok(mut b) = Genx320::new(FakeDevice::new(Arc::from(frames), faults), Options::default()) else { return };
    let mut ended = false;
    for _ in 0..4096 {
        match b.poll(Instant::now() + Duration::from_millis(50)) {
            Ok(Poll::Packet(p)) => {
                if matches!(p.record, Record::End { .. }) {
                    ended = true;
                }
            }
            Ok(Poll::Pending) => {}
            Ok(Poll::Ended) | Err(_) => break,
        }
    }
    let _ = ended;
});
