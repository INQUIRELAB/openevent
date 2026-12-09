//! EVT 2.0, 2.1 and 3.0 push decoders: whole buffer against any chunking, counters against the bytes.
#![no_main]
use libfuzzer_sys::fuzz_target;
use unievent_core::Geometry;
use unievent_evidence::{DecodeCounters, LossLedger};
use unievent_evt::{AnyDecoder, Decoder, EvtFormat, TimeBase, WordOrder};
use unievent_fuzz::{chunk_size, ctl, geometry};
use unievent_stream::{EventBatch, SoaSink};

struct Out {
    batch: EventBatch,
    counters: DecodeCounters,
    pending: usize,
    shift: Option<u64>,
}

fn run(format: EvtFormat, g: Option<Geometry>, order: WordOrder, tb: TimeBase, payload: &[u8], chunk: usize) -> Out {
    let mut d = AnyDecoder::new(format, g, order, tb);
    let mut batch = EventBatch::new(g.unwrap_or(Geometry::MAX_EVT));
    {
        let mut sink = SoaSink::new(&mut batch);
        for part in payload.chunks(chunk.max(1)) {
            d.decode(part, &mut sink);
        }
        d.finish(&mut sink);
    }
    let mut ledger = LossLedger::new();
    ledger.add_decoder(d.counters(), format == EvtFormat::Evt3);
    let _ = ledger.to_json();
    let _ = ledger.events_lost();
    Out { batch, counters: *d.counters(), pending: d.pending_bytes(), shift: d.time_shift() }
}

fuzz_target!(|data: &[u8]| {
    let Some(([f, flags, wl, wh, hl, hh, cl, ch], payload)) = ctl::<8>(data) else { return };
    let format = [EvtFormat::Evt2, EvtFormat::Evt21, EvtFormat::Evt3][f as usize % 3];
    let order = if flags & 1 == 0 { WordOrder::Native } else { WordOrder::Legacy };
    let tb = if flags & 2 == 0 { TimeBase::FirstTimeHigh } else { TimeBase::Absolute };
    let g = geometry(flags >> 2, u16::from_le_bytes([wl, wh]), u16::from_le_bytes([hl, hh]));
    let chunk = chunk_size(cl, ch, flags & 0x80 != 0);

    let whole = run(format, g, order, tb, payload, usize::MAX);
    let split = run(format, g, order, tb, payload, chunk);

    // 1. Output does not depend on how the stream was chunked (documented in the crate header).
    assert_eq!(whole.batch, split.batch, "events or marks differ between whole buffer and chunks of {chunk}");
    assert_eq!(whole.counters, split.counters, "counters differ between whole buffer and chunks of {chunk}");
    assert_eq!(whole.shift, split.shift);

    // 2. Counters account for the bytes handed in.
    let c = &whole.counters;
    assert_eq!(c.bytes_in, payload.len() as u64);
    assert_eq!(whole.pending, 0, "bytes still held after finish");
    assert!(c.truncated_bytes <= c.bytes_in);

    // 3. Output length is bounded by input length times the format's maximum events per byte.
    let words = payload.len() as u64 / format.word_bytes() as u64;
    let per_word: u64 = match format {
        EvtFormat::Evt2 => 1,
        EvtFormat::Evt21 => 32,
        EvtFormat::Evt3 => 12,
    };
    assert!(whole.batch.len() as u64 <= (words + 1) * per_word, "{} events from {} bytes", whole.batch.len(), payload.len());

    // 4. EVT 2.0 and 2.1 account for every CD event exactly: delivered, or counted lost before the time base, or
    //    counted out of range.
    if format != EvtFormat::Evt3 {
        let mut cd_events = 0u64;
        for w in payload.chunks_exact(format.word_bytes()) {
            match format {
                EvtFormat::Evt2 => {
                    let w = u32::from_le_bytes(w.try_into().unwrap());
                    if (w >> 28) <= 1 {
                        cd_events += 1;
                    }
                }
                _ => {
                    let raw = u64::from_le_bytes(w.try_into().unwrap());
                    let w = if order == WordOrder::Legacy { raw.rotate_left(32) } else { raw };
                    if (w >> 60) <= 1 {
                        cd_events += (w as u32).count_ones() as u64;
                    }
                }
            }
        }
        let accounted = whole.batch.len() as u64 + c.events_before_base + c.out_of_range_events;
        assert_eq!(accounted, cd_events, "delivered {} + before base {} + out of range {} != CD events {}", whole.batch.len(), c.events_before_base, c.out_of_range_events, cd_events);
    }
});
