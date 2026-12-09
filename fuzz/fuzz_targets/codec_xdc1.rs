//! The archive codec: XDC1 bodies and zstd frames, with the caller's limits and workspace.
#![no_main]
use libfuzzer_sys::fuzz_target;
use unievent_codec::{decode_into, decode_within, unzstd_into, unzstd_prefix, unzstd_within, zstd_window, Workspace};
use unievent_fuzz::ctl;

fuzz_target!(|data: &[u8]| {
    let Some(([flags, ll, lh, wl, wh], body)) = ctl::<5>(data) else { return };
    let len = u16::from_le_bytes([ll, lh]) as usize * if flags & 1 != 0 { 64 } else { 1 };
    let stored = flags & 2 != 0;
    let one = flags & 4 != 0;
    let limit = 1u64 << (10 + (flags >> 3) % 16);
    let ws_limit = (u16::from_le_bytes([wl, wh]) as u64) << 8;
    let _ = zstd_window(body);

    if let Ok(out) = decode_within(body, len, stored, limit) {
        assert_eq!(out.len(), len);
        assert!(out.len() as u64 <= limit);
        // A payload that decodes encodes again to a body that decodes to it.
        let again = unievent_codec::encode(&out, body[0] as usize, stored, 1);
        assert_eq!(decode_within(&again, len, stored, limit).as_deref(), Ok(&out[..]), "re-encoded payload does not decode to itself");
    }
    if let Ok(out) = unzstd_within(body, len, one, limit) {
        assert_eq!(out.len(), len);
        assert!(out.len() as u64 <= limit);
    }
    let ws = Workspace::new(ws_limit);
    let mut out = Vec::new();
    let _ = decode_into(body, len, stored, &ws, &mut out);
    assert!(ws.peak() <= ws_limit, "workspace peak {} over its limit {ws_limit}", ws.peak());
    let mut out2 = Vec::new();
    let _ = unzstd_into(body, len, one, &ws, &mut out2);
    assert!(ws.peak() <= ws_limit, "workspace peak {} over its limit {ws_limit}", ws.peak());
    let mut out3 = Vec::new();
    if let Ok(mut held) = ws.take(0) {
        let _ = unzstd_prefix(body, len, &ws, &mut held, &mut out3);
        assert!(out3.len() <= len);
    }
    assert!(ws.peak() <= ws_limit, "workspace peak {} over its limit {ws_limit}", ws.peak());
});
