//! EVT 2.1 framed decoding (V4L2 capture buffers): frames, gaps and possible gaps in any order.
#![no_main]
use libfuzzer_sys::fuzz_target;
use unievent_core::CountSink;
use unievent_evt::{valid_len_evt21, Decoder, Evt21Decoder, WordOrder};
use unievent_fuzz::ctl;

fuzz_target!(|data: &[u8]| {
    let Some(([flags, w, h], mut rest)) = ctl::<3>(data) else { return };
    let mut d = Evt21Decoder::new().with_word_order(if flags & 1 == 0 { WordOrder::Native } else { WordOrder::Legacy }).with_tolerant_wrap(flags & 2 != 0).with_unwritten_zero(flags & 4 != 0);
    if flags & 8 != 0 {
        d = d.with_geometry(w as u16 * 8, h as u16 * 8);
    }
    let mut sink = CountSink::default();
    let mut total = 0u64;
    // Each frame: one op byte (kind in the low 2 bits, odd byte count in bits 4..7), a length byte in words.
    while let Some(([op, words], tail)) = ctl::<2>(rest) {
        let len = (words as usize * 8 + (op as usize >> 4 & 7)).min(tail.len());
        let (frame, next) = tail.split_at(len);
        rest = next;
        total += len as u64;
        match op & 3 {
            0 => {}
            1 => d.possible_gap(),
            2 => d.gap(),
            _ => {
                d.decode(frame, &mut sink);
                continue;
            }
        }
        let (valid, marker) = valid_len_evt21(frame);
        assert!(valid <= frame.len() && valid % 8 == 0);
        assert!(marker || valid == frame.len() & !7);
        let end = d.decode_frame(frame, &mut sink);
        assert!(end.valid_len <= frame.len() && end.valid_len % 8 == 0);
        assert_eq!(end.valid_len, valid);
        assert_eq!(end.marker, marker);
        assert!(d.frame_own_len() <= frame.len(), "frame_own_len {} past the frame's {} bytes", d.frame_own_len(), frame.len());
        let _ = d.take_regained();
        let holes = d.take_holes();
        for _ in holes.iter() {}
        for _ in holes.iter_epochs() {}
    }
    d.finish(&mut sink);
    assert_eq!(d.counters().bytes_in, total);
    assert_eq!(d.pending_bytes(), 0);
    let _ = d.last_time_high_us();
    let _ = d.first_reserved_offset();
});
