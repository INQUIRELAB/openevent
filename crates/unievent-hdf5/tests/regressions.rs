//! Regression reproductions for the HDF5 reader. Each test names the finding it falsifies.
//! Synthetic metadata tests run anywhere; the chunk and schema tests mutate a Prophesee sample from the reference
//! directory, preserved as the committed one-event fixture.

use std::io::Cursor;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::mpsc;
use std::time::Duration;
use unievent_core::CountSink;
use unievent_hdf5::h5::{File, Msg, MSG_ATTRIBUTE, MSG_DATASPACE, MSG_DATATYPE, MSG_FILTERS, MSG_LAYOUT};
use unievent_hdf5::Hdf5Reader;

/// Superblock version 0 with 8-byte offsets and lengths, padded to `len` bytes.
fn file_with(len: usize) -> Vec<u8> {
    let mut f = vec![0u8; len.max(128)];
    f[..8].copy_from_slice(b"\x89HDF\r\n\x1a\n");
    f[13] = 8;
    f[14] = 8;
    f[16] = 4;
    f
}

fn msg(typ: u16, data: &[u8]) -> Msg {
    Msg { typ, data: data.to_vec() }
}

fn dataspace() -> Vec<u8> {
    let mut d = vec![1u8, 1, 0, 0, 0, 0, 0, 0];
    d.extend_from_slice(&100u64.to_le_bytes());
    d
}
fn datatype() -> Vec<u8> {
    let mut d = vec![0x16u8, 4, 0, 0];
    d.extend_from_slice(&16u32.to_le_bytes());
    d
}
fn layout() -> Vec<u8> {
    let mut d = vec![3u8, 2, 2];
    d.extend_from_slice(&u64::MAX.to_le_bytes());
    d.extend_from_slice(&64u32.to_le_bytes());
    d.extend_from_slice(&16u32.to_le_bytes());
    d
}

/// Regression: short dataspace, datatype, layout and filter messages must give an error, not a panic.
#[test]
fn short_metadata_messages_do_not_panic() {
    let cases: Vec<(&str, Vec<Msg>)> = vec![
        ("dataspace [1]", vec![msg(MSG_DATASPACE, &[1])]),
        ("empty datatype", vec![msg(MSG_DATASPACE, &dataspace()), msg(MSG_DATATYPE, &[])]),
        ("layout [3, 2]", vec![msg(MSG_DATASPACE, &dataspace()), msg(MSG_DATATYPE, &datatype()), msg(MSG_LAYOUT, &[3, 2])]),
        ("filters [1]", vec![msg(MSG_DATASPACE, &dataspace()), msg(MSG_DATATYPE, &datatype()), msg(MSG_LAYOUT, &layout()), msg(MSG_FILTERS, &[1])]),
        ("filters []", vec![msg(MSG_DATASPACE, &dataspace()), msg(MSG_DATATYPE, &datatype()), msg(MSG_LAYOUT, &layout()), msg(MSG_FILTERS, &[])]),
    ];
    for (name, msgs) in cases {
        let mut f = File::open(Cursor::new(file_with(256))).unwrap();
        match catch_unwind(AssertUnwindSafe(|| f.chunked_dataset(&msgs).map(|_| ()))) {
            Ok(Err(e)) => eprintln!("{name}: {e}"),
            Ok(Ok(())) => panic!("{name}: accepted"),
            Err(_) => panic!("{name}: panicked"),
        }
    }
    // attribute (version 1) whose datatype has zero length
    let mut a = vec![1u8, 0];
    a.extend_from_slice(&2u16.to_le_bytes()); // name size
    a.extend_from_slice(&0u16.to_le_bytes()); // datatype size
    a.extend_from_slice(&0u16.to_le_bytes()); // dataspace size
    a.extend_from_slice(b"a\0\0\0\0\0\0\0");
    let mut f = File::open(Cursor::new(file_with(256))).unwrap();
    let r = catch_unwind(AssertUnwindSafe(|| f.string_attrs(&[msg(MSG_ATTRIBUTE, &a)]).map(|_| ())));
    assert!(r.is_ok(), "zero-length attribute datatype panicked");
}

/// Regression: a global-heap object of size 2^64 - 16 made the walk's step overflow: a panic in debug builds, an
/// endless loop in release builds. It must return within the time limit, without a panic.
#[test]
fn global_heap_object_size_overflow_terminates() {
    let mut f = file_with(256);
    // GCOL collection at 128, 64 bytes; first object index 2 with size 2^64 - 16
    f[128..132].copy_from_slice(b"GCOL");
    f[132] = 1;
    f[136..144].copy_from_slice(&64u64.to_le_bytes());
    f[144..146].copy_from_slice(&2u16.to_le_bytes());
    f[152..160].copy_from_slice(&(u64::MAX - 15).to_le_bytes());
    // attribute v1: name "s", datatype class 9 (variable-length string, 16 bytes), dataspace 0, value -> object 1
    let mut a = vec![1u8, 0];
    a.extend_from_slice(&2u16.to_le_bytes());
    a.extend_from_slice(&8u16.to_le_bytes());
    a.extend_from_slice(&0u16.to_le_bytes());
    a.extend_from_slice(b"s\0\0\0\0\0\0\0");
    a.extend_from_slice(&[0x19, 0, 0, 0, 16, 0, 0, 0]);
    a.extend_from_slice(&5u32.to_le_bytes());
    a.extend_from_slice(&128u64.to_le_bytes());
    a.extend_from_slice(&1u32.to_le_bytes());
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let mut file = File::open(Cursor::new(f)).unwrap();
        let r = catch_unwind(AssertUnwindSafe(|| file.string_attrs(&[msg(MSG_ATTRIBUTE, &a)]).map(|_| ())));
        let _ = tx.send(r.is_ok());
    });
    match rx.recv_timeout(Duration::from_secs(10)) {
        Ok(true) => {}
        Ok(false) => panic!("global heap walk panicked"),
        Err(_) => panic!("global heap walk did not return within 10 s"),
    }
}

fn sample() -> Vec<u8> {
    include_bytes!("../fixtures/tiny_1.hdf5").to_vec()
}

/// Regression: a duplicated chunk reference must not deliver its events twice under a clean ledger.
#[test]
fn today_duplicated_chunk_is_not_delivered_twice() {
    let b = sample();
    let mut rd = Hdf5Reader::new(Cursor::new(b.clone())).unwrap();
    let n = rd.len();
    let c0 = rd.dataset.chunks[0];
    rd.dataset.chunks.insert(1, c0);
    let mut cs = CountSink::default();
    rd.decode_all(&mut cs).unwrap();
    assert!(!rd.ledger().is_clean(), "duplicate chunk accepted silently: {}", rd.ledger().to_json());
    assert_eq!(cs.events, n, "events delivered vs dataset length");
}

/// Regression: a compound type with the right total size but other member offsets must be refused (the reader
/// decodes fixed offsets).
#[test]
fn today_reordered_compound_members_are_refused() {
    let mut b = sample();
    let x = b.windows(12).position(|w| w == b"x\0\0\0\0\0\0\0\0\0\0\0").expect("x member");
    let y = x + b[x..x + 128].windows(12).position(|w| w == b"y\0\0\0\0\0\0\0\x02\0\0\0").expect("y member");
    b[x + 8] = 2; // x at offset 2
    b[y + 8] = 0; // y at offset 0
    assert!(matches!(Hdf5Reader::new(Cursor::new(b)), Err(unievent_hdf5::h5::H5Error::Unsupported(ref s)) if s.starts_with("CD/events compound members ")), "swapped x/y offsets must be refused as an unsupported compound schema");
}
