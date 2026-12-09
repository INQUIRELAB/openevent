// Public API regressions for the archive decoder's retained workspace and append contract.
use unievent_codec::{decode_into, encode, Error, Workspace};

#[test]
fn today_codec_reuses_decoder() {
    const LIMIT: u64 = 2 << 20;
    let payload: Vec<u8> = [0x8000_0001_0000_0000u64, 0x0000_0001_0000_0001, 0xe000_0000_0000_0001]
        .into_iter().cycle().take(1024).flat_map(u64::to_le_bytes).collect();
    let body = encode(&payload, 0, false, 1);
    let ws = Workspace::new(LIMIT);
    let mut out = Vec::with_capacity(payload.len());
    decode_into(&body, payload.len(), false, &ws, &mut out).unwrap();
    assert_eq!(out, payload);
    assert!(matches!(ws.take(LIMIT), Err(Error::Budget)), "decoder context was discarded between XDC1 bodies");
    let peak = ws.peak();
    // Moving the workspace must not invalidate zstd's custom allocator pointer.
    let ws = Box::new(ws);
    for _ in 0..32 {
        out.clear();
        decode_into(&body, payload.len(), false, &ws, &mut out).unwrap();
        assert_eq!(out, payload);
    }
    assert_eq!(ws.peak(), peak, "decoder allocations grow with the number of bodies");
}

// This body has one valid CD followed by a y outside XDC1's 11-bit range.
fn bad_y_body() -> Vec<u8> {
    let columns: [&[u8]; 8] = [&[0, 0], &[0, 0], &[0, 0], &[1, 0], &[0, 8], &[], &[], &[]];
    let mut body = vec![3, 0, 0, 0];
    body.extend_from_slice(&2u32.to_le_bytes());
    for col in columns {
        body.extend_from_slice(&(col.len() as u32).to_le_bytes());
        body.extend_from_slice(&(col.len() as u32).to_le_bytes());
    }
    body.extend_from_slice(&[0xa1, 0xa2, 0xa3]);
    for col in columns {
        body.extend_from_slice(col);
    }
    body.extend_from_slice(&[0xb1, 0xb2]);
    body
}

#[test]
fn today_codec_failed_words_preserve_output() {
    let body = bad_y_body();
    let prefix = vec![0xc1, 0xc2, 0xc3, 0xc4];
    let mut out = prefix.clone();
    let result = decode_into(&body, 21, true, &Workspace::new(0), &mut out);
    assert!(result == Err(Error::Range) && out == prefix, "failed word reconstruction published partial or uninitialized output: {result:?}, {out:?}");
}

#[test]
fn every_spare_word_is_initialized_before_commit() {
    let mut body = bad_y_body();
    body[72 + 3 + 9] = 0;
    let prefix = [0xc1, 0xc2, 0xc3, 0xc4];
    let mut out = prefix.to_vec();
    decode_into(&body, 21, true, &Workspace::new(0), &mut out).unwrap();
    let mut expected = prefix.to_vec();
    expected.extend_from_slice(&[0xa1, 0xa2, 0xa3]);
    expected.extend_from_slice(&0x0000_0001_0000_0001u64.to_le_bytes());
    expected.extend_from_slice(&0x0000_0001_0000_0001u64.to_le_bytes());
    expected.extend_from_slice(&[0xb1, 0xb2]);
    assert_eq!(out, expected, "spare-capacity writes must initialize every successful payload byte");
}

#[test]
fn workspace_is_send_after_decoder_creation() {
    let payload = b"reuse after moving the workspace to another thread";
    let frame = zstd::bulk::compress(payload, 1).unwrap();
    let ws = Workspace::new(2 << 20);
    let mut out = Vec::new();
    unievent_codec::unzstd_into(&frame, payload.len(), true, &ws, &mut out).unwrap();
    let again = std::thread::spawn(move || {
        let mut out = Vec::new();
        unievent_codec::unzstd_into(&frame, payload.len(), true, &ws, &mut out).unwrap();
        out
    }).join().unwrap();
    assert_eq!(again, payload);
}

#[test]
fn reusable_context_recovers_after_truncated_stream_and_bad_bulk_frame() {
    use unievent_codec::{unzstd_into, unzstd_prefix};
    let payload: Vec<u8> = (0..200_000).map(|x| (x % 251) as u8).collect();
    let frame = zstd::bulk::compress(&payload, 1).unwrap();
    let ws = Workspace::new(4 << 20);
    let mut held = ws.take(0).unwrap();
    let mut prefix = Vec::new();
    unzstd_prefix(&frame[..frame.len() - 1], payload.len(), &ws, &mut held, &mut prefix).unwrap();
    assert!(payload.starts_with(&prefix) && prefix.len() < payload.len());
    for _ in 0..4 {
        let mut good = vec![7, 8, 9];
        assert_eq!(unzstd_into(b"not zstd", 5, true, &ws, &mut good), Err(Error::Column));
        assert_eq!(good, [7, 8, 9]);
        unzstd_into(&frame, payload.len(), true, &ws, &mut good).unwrap();
        assert_eq!(&good[3..], payload);
        let mut prefix = Vec::new();
        let mut held = ws.take(0).unwrap();
        unzstd_prefix(&frame, payload.len(), &ws, &mut held, &mut prefix).unwrap();
        assert_eq!(prefix, payload);
    }
}
