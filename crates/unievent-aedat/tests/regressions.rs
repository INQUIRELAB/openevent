//! Regression reproductions for the AEDAT4 reader, on dv-processing's own uncompressed file of
//! the Prophesee sparklers sample,
//! replaced here by the committed three-event slice.

use std::io::Cursor;
use unievent_aedat::Aedat4Reader;
use unievent_evidence::Cause;

fn sample() -> Vec<u8> {
    include_bytes!("../fixtures/sample_small.aedat4").to_vec()
}

/// Regression: a data-table element count of -1 on a packet that fails to read must not become "exactly 0 lost".
#[test]
fn today_negative_table_count_on_a_bad_packet_is_not_exact_zero() {
    let mut b = sample();
    let mut rd = Aedat4Reader::new(Cursor::new(b.clone())).unwrap();
    let (events, clean) = rd.read_all(None).unwrap();
    assert_eq!(events.len(), 3, "the intact fixture decodes all three event structs");
    assert!(clean.is_clean(), "the intact fixture has no losses: {}", clean.to_json());
    // The committed slice has one reachable FTAB entry. Its i64 element count is at byte 3726;
    // the fixture README describes its independent source and the adjusted fields.
    assert_eq!(rd.packets.len(), 1, "one packet in the committed fixture");
    assert_eq!(rd.packets[0].elements, Some(3), "three source event structs");
    let p = rd.packets[0];
    assert_eq!(&b[3726..3734], &3i64.to_le_bytes(), "fixture element-count field");
    b[3726..3734].copy_from_slice(&(-1i64).to_le_bytes());
    // break the packet: its flatbuffer identifier (bytes 4..8 after the size prefix) is no longer EVTS
    b[p.offset as usize + 8..p.offset as usize + 12].copy_from_slice(b"XXXX");
    let mut rd = Aedat4Reader::new(Cursor::new(b)).unwrap();
    let (_, l) = rd.read_all(None).unwrap();
    let r = l.records().into_iter().find(|r| r.cause == Cause::CorruptPacket).unwrap_or_else(|| panic!("bad packet not recorded: {}", l.to_json()));
    assert!(r.events.hi().is_none(),"invalid count metadata became an exact loss: {}", l.to_json());
}
