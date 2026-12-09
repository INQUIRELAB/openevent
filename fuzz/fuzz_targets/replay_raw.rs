//! RAW replay (a file as a contract source): every byte of the recording comes back in order in the raw packets.
#![no_main]
use libfuzzer_sys::fuzz_target;
use std::time::{Duration, Instant};
use unievent_backend::{Backend, Poll};
use unievent_backend_replay::{Mode, Options, Replay};
use unievent_contract::{Extension, Record};
use unievent_core::{BootId, StreamId};
use unievent_fuzz::ctl;
use unievent_raw::RawHeader;

fuzz_target!(|data: &[u8]| {
    let Some(([flags, wl, wh, ml, mh], file)) = ctl::<5>(data) else { return };
    let window = u16::from_le_bytes([wl, wh]) as u64 * if flags & 1 != 0 { 64 } else { 1 };
    let max_packet = 100 + u16::from_le_bytes([ml, mh]) as u32 % 4000;
    let o = Options { stream: StreamId(1), boot: BootId(1), sensor: "fuzz", window, max_packet, mode: Mode::Freewheel };
    let Ok(mut r) = Replay::open_raw(file, o) else { return };
    let mut header = file;
    let h = RawHeader::read(&mut header).unwrap();
    let payload = &file[h.header_bytes as usize..];

    let deadline = Instant::now() + Duration::from_secs(3600);
    let mut got = Vec::new();
    let mut ended = false;
    for _ in 0..payload.len() + 16 {
        match r.poll(deadline) {
            Ok(Poll::Packet(p)) => {
                if let Record::RawPacket(b) = p.record {
                    let at = p.extensions.iter().find(|e| e.kind == Extension::SOURCE_OFFSET).and_then(|e| e.body.try_into().ok()).map(u64::from_le_bytes);
                    assert_eq!(at, Some(got.len() as u64), "raw packet offset is not where the previous one ended");
                    got.extend_from_slice(b);
                }
            }
            Ok(Poll::Ended) => {
                ended = true;
                break;
            }
            Ok(Poll::Pending) | Err(_) => break,
        }
    }
    if ended {
        assert_eq!(got, payload, "replayed raw bytes differ from the recording");
        assert!(r.finished());
    }
    // Declared origins resume without a panic.
    for origin in r.origins_iter().take(4).collect::<Vec<_>>() {
        if r.resume(&origin).is_ok() {
            for _ in 0..4 {
                if !matches!(r.poll(deadline), Ok(Poll::Packet(_))) {
                    break;
                }
            }
        }
    }
    let _ = r.restart();
    let _ = r.poll(deadline);
});
