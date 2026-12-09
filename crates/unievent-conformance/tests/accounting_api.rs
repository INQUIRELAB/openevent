//! Interfaces the file-reader accounting relies on: each test here fails to build without them.

mod accounting_util;

use accounting_util::{aedat4, body, cd, dat, ev, hdf5, info, Pkt};
use std::io::Cursor;
use unievent_aedat::Aedat4Reader;
use unievent_conformance::gen::{evt21_words, le64, Rng};
use unievent_core::{AosBatch, CountSink, Each, EventCD, Excluded};
use unievent_evidence::AcquisitionId;
use unievent_evt::{Decoder, Evt21Decoder, Evt2Decoder};
use unievent_hdf5::Hdf5Reader;
use unievent_raw::dat::DatReader;

/// EVT 2.0: TIME_HIGH, a CD event, an external trigger, an OTHERS word with its CONTINUED payload.
fn evt2_mixed() -> Vec<u8> {
    let words: [u32; 5] = [0x8 << 28 | 1, 0x1 << 28 | 3 << 22 | 5 << 11 | 7, 0xA << 28 | 4 << 22 | 2 << 8 | 1, 0xE << 28 | 5 << 22 | 1 << 16 | 0x14, 0xF << 28 | 9];
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// `Each` dropped triggers, OTHERS words and clock epochs without counting them.
#[test]
fn today_each_counts_exclusions() {
    let mut want = CountSink::default();
    Evt2Decoder::new().decode(&evt2_mixed(), &mut want);
    let mut n = 0;
    let mut each = Each(|_, _, _, _| n += 1);
    Evt2Decoder::new().decode(&evt2_mixed(), &mut each);
    let got = each.excluded();
    assert_eq!(got, Excluded { triggers: want.triggers, others: want.others, epochs: want.epochs }, "Each exclusions");
    assert_eq!((got.triggers, got.others, got.epochs, n), (1, 1, 1, 1));
}

/// `AosBatch` dropped triggers, OTHERS words and clock epochs without counting them.
#[test]
fn today_aos_batch_counts_exclusions() {
    let mut aos = AosBatch::new(|_: &[EventCD]| {});
    Evt2Decoder::new().decode(&evt2_mixed(), &mut aos);
    assert_eq!(aos.excluded(), Excluded { triggers: 1, others: 1, epochs: 1 }, "AosBatch exclusions");
}

/// `AosBatch` held a 33 KB inline buffer, too big for an MCU stack: a caller-supplied buffer of any
/// size from 33 events must deliver exactly the events of the inline one, in batches it can hold.
#[test]
fn today_aos_batch_caller_buffer() {
    let mut r = Rng(17);
    let bytes = le64(&evt21_words(&mut r, 40_000));
    let mut inline = Vec::new();
    let mut d = Evt21Decoder::new();
    d.decode(&bytes, &mut AosBatch::new(|ev: &[EventCD]| inline.extend_from_slice(ev)));
    for len in [33usize, 64, 100] {
        let mut store = vec![EventCD::default(); len];
        let (mut got, mut largest) = (Vec::new(), 0);
        let mut sink = AosBatch::with_buffer(
            |ev: &[EventCD]| {
                largest = largest.max(ev.len());
                got.extend_from_slice(ev);
            },
            &mut store[..],
        );
        Evt21Decoder::new().decode(&bytes, &mut sink);
        drop(sink);
        assert!(got == inline, "buffer of {len}: {} events delivered, {} by the inline buffer", got.len(), inline.len());
        assert!(largest <= len - 1, "buffer of {len} delivered a batch of {largest}");
    }
    assert!(std::mem::size_of::<AosBatch<fn(&[EventCD]), &mut [EventCD]>>() <= 128, "a slice-backed AosBatch is small");
}

/// The file readers without an EVT stream could not take a recording's durable identity.
#[test]
fn today_readers_take_their_acquisition() {
    let id = AcquisitionId::durable(7).unwrap();
    let rd = DatReader::new(Cursor::new(dat(&[(10, 1, 2, 1)]))).unwrap().with_acquisition(id).unwrap();
    assert_eq!(rd.ledger().acquisition(), id, "dat");
    let xml = info(&[(0, "events", "EVTS")]);
    let pkts = [Pkt { stream: 0, body: body(b"EVTS", &[ev(100, 1, 2, 1)]), elements: 1, ts_start: 100 }];
    let rd = Aedat4Reader::new(Cursor::new(aedat4(&xml, &pkts, true))).unwrap().with_acquisition(id).unwrap();
    assert_eq!(rd.ledger().acquisition(), id, "aedat4");
    let rd = Hdf5Reader::new(Cursor::new(hdf5(1, 1, &[(0, vec![cd(5, 1, 2, 1)])]))).unwrap().with_acquisition(id).unwrap();
    assert_eq!(rd.ledger().acquisition(), id, "hdf5");
    let minted = AcquisitionId::mint();
    assert!(DatReader::new(Cursor::new(dat(&[]))).unwrap().with_acquisition(minted).is_err(), "a minted id taken as durable");
}

fn described<E: std::error::Error>(e: E) -> String {
    e.to_string()
}

/// Error types without `Error` or `Display`.
#[test]
fn today_error_types_describe_themselves() {
    let texts = [
        described(unievent_hdf5::ecf::EcfError("read past end of chunk")),
        described(unievent_evt::encode::EncodeError::NotSorted { index: 3 }),
        described(unievent_stream::BatchError::TimeNotSorted { index: 4 }),
        described(unievent_evidence::ReservedAcquisition(1 << 63)),
        described(unievent_raw::RawError::Encode(unievent_evt::encode::EncodeError::NegativeTime { index: 5 })),
    ];
    for (t, want) in texts.iter().zip(["read past end of chunk", "event 3", "event 4", "minted range", "event 5"]) {
        assert!(t.contains(want), "{t:?} does not say {want:?}");
    }
}

/// The former names still resolve (deprecated, never removed).
#[test]
#[allow(deprecated)]
fn former_names_resolve() {
    assert_eq!(unievent_aedat::MAGIC, unievent_aedat::AEDAT4_MAGIC);
    assert_eq!(unievent_raw::SENSOR.0, 0);
    let mut n = 0;
    let mut s = Each(|_, _, _, _| n += 1);
    Evt2Decoder::new().decode(&evt2_mixed(), &mut s);
    drop(s);
    assert_eq!(n, 1);
}

/// Regression: the caller's buffer bounds every vector at every fill level (no slot past its end), and a
/// buffer too short for one vector is refused.
#[test]
fn today_aos_batch_buffer_bounds() {
    use unievent_core::Sink;
    // single bits fill the buffer one event at a time, a full mask every seventh vector 32 at once
    let mask = |i: u32| if i % 7 == 6 { u32::MAX } else { 1 << (i % 32) };
    let want: usize = (0..400).map(|i| mask(i).count_ones() as usize).sum();
    for len in [33usize, 34, 40, 64] {
        let mut store = vec![EventCD::default(); len];
        let (mut got, mut largest) = (0usize, 0usize);
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut sink = AosBatch::with_buffer(
                |ev: &[EventCD]| {
                    largest = largest.max(ev.len());
                    got += ev.len();
                },
                &mut store[..],
            );
            for i in 0..400u32 {
                sink.cd_vector(0, 1, 1, i as i64, mask(i));
            }
            sink.flush();
        }));
        assert!(r.is_ok(), "buffer of {len}: a vector ran past its end");
        assert_eq!((got, largest < len), (want, true), "buffer of {len}: largest batch {largest}");
    }
    let short = std::panic::catch_unwind(|| AosBatch::with_buffer(|_: &[EventCD]| {}, [EventCD::default(); 32]).excluded());
    assert!(short.is_err(), "a 32-slot buffer was taken");
}
