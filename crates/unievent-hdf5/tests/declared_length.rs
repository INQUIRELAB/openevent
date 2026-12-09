use std::io::Cursor;
use unievent_core::count::Count;
use unievent_hdf5::Hdf5Reader;
use unievent_stream::{EventBatch, SoaSink};

const CE: usize = 8;

fn recording(chunks: &[&[i64]], len: usize) -> Vec<u8> {
    recording_with(chunks, len, CE)
}

fn recording_with(chunks: &[&[i64]], len: usize, ce: usize) -> Vec<u8> {
    let mut b = include_bytes!("../fixtures/tiny_1.hdf5").to_vec();
    assert_eq!(&b[6168..6176], &[1,1,1,0,0,0,0,0]);
    assert_eq!(&b[6536..6539], &[3,2,2]);
    b[6176..6184].copy_from_slice(&(len as u64).to_le_bytes());
    b[6547..6551].copy_from_slice(&(ce as u32).to_le_bytes());
    let tree = b.len();
    b[6539..6547].copy_from_slice(&(tree as u64).to_le_bytes());
    b.extend_from_slice(b"TREE\x01\x00");
    b.extend_from_slice(&(chunks.len() as u16).to_le_bytes());
    b.extend_from_slice(&[255;16]);
    b.resize(b.len() + chunks.len()*32 + 24, 0);
    for (i,ts) in chunks.iter().enumerate() {
        let mut payload = Vec::new();
        payload.extend_from_slice(&((ts.len() as u32)<<2).to_le_bytes());
        payload.extend_from_slice(&ts[0].to_le_bytes());
        let mut previous = ts[0];
        for &t in *ts {
            let mut delta = t.wrapping_sub(previous) as u64;
            while delta != 0 { payload.push(0xf0 | (delta & 15) as u8); delta >>= 4; }
            payload.push(1);
            previous=t;
        }
        payload.extend_from_slice(&((2u16<<5)|ts.len() as u16).to_le_bytes());
        for _ in *ts { payload.extend_from_slice(&(1u16<<5).to_le_bytes()); }
        payload.push(128 | ts.len() as u8);
        let key = tree+24+i*32;
        let addr = b.len() as u64;
        b[key..key+4].copy_from_slice(&(payload.len() as u32).to_le_bytes());
        b[key+8..key+16].copy_from_slice(&((i*ce) as u64).to_le_bytes());
        b[key+24..key+32].copy_from_slice(&addr.to_le_bytes());
        b.extend_from_slice(&payload);
    }
    b
}

const FULL: [i64; CE] = [10, 11, 12, 13, 14, 15, 16, 17];
const SHORT: [i64; 5] = [20, 21, 22, 23, 24];
const STORED: u64 = (CE + 5) as u64;

fn read(len: u64, workers: usize) -> (u64, Count, u64) {
    let file = recording(&[&FULL, &SHORT], len as usize);
    let bytes = file.len() as u64;
    let mut rd = Hdf5Reader::new(Cursor::new(file)).unwrap();
    let mut batch = EventBatch::new(rd.geometry());
    rd.decode_all_parallel(&mut SoaSink::new(&mut batch), workers).unwrap();
    (batch.len() as u64, rd.ledger().events_lost(), bytes)
}

#[test]
fn declared_length_one_past_the_stored_events_keeps_every_decoded_chunk() {
    assert_eq!(read(STORED, 1).0, STORED, "the unpadded file reads whole at its true length");
    for workers in [1, 4] {
        let (got, lost, _) = read(STORED + 1, workers);
        assert_eq!(got, STORED, "workers {workers}: a chunk that decodes was dropped because the declared length is one too high");
        assert_eq!((lost.lo(), lost.hi()), (0, Some(1)), "workers {workers}: the one declared event that is not stored must be recorded as a possible loss");
    }
}

#[test]
fn declared_length_far_past_the_file_caps_the_loss_count_at_what_the_bytes_hold() {
    for workers in [1, 4] {
        let (got, lost, bytes) = read(1 << 40, workers);
        assert_eq!(got, STORED, "workers {workers}: every stored event must be delivered");
        let most = bytes / 4 * CE as u64;
        assert!(lost.hi().is_some_and(|hi| hi <= most), "workers {workers}: a {bytes}-byte file cannot have lost {lost:?} events (at most {most})");
    }
}

fn ledger_of(file: Vec<u8>, workers: usize) -> (u64, Count) {
    let mut rd = Hdf5Reader::new(Cursor::new(file)).unwrap();
    let mut batch = EventBatch::new(rd.geometry());
    rd.decode_all_parallel(&mut SoaSink::new(&mut batch), workers).unwrap();
    (batch.len() as u64, rd.ledger().events_lost())
}

#[test]
fn a_short_chunk_before_the_last_stays_an_exact_corrupt_packet_loss() {
    const LAST: [i64; CE] = [30, 31, 32, 33, 34, 35, 36, 37];
    for workers in [1, 4] {
        let (got, lost) = ledger_of(recording(&[&FULL, &SHORT, &LAST], 3 * CE), workers);
        assert_eq!((got, lost.lo(), lost.hi()), (2 * CE as u64, CE as u64, Some(CE as u64)), "workers {workers}: a short chunk in the middle must be an exact loss of its {CE} events, not a possible one");
    }
}

#[test]
fn the_capacity_cap_uses_what_one_ecf_byte_can_hold() {
    let ce = 65535;
    let file = recording_with(&[&FULL], 1 << 40, ce);
    let bytes = file.len() as u64;
    for workers in [1, 4] {
        let (got, lost) = ledger_of(file.clone(), workers);
        assert_eq!(got, CE as u64);
        assert!(lost.hi().is_some_and(|hi| hi <= 3 * bytes), "workers {workers}: ECF stores at most 3 events per byte, so a {bytes}-byte file has no room for {lost:?} lost events");
    }
}
