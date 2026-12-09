use std::io::Cursor;
use unievent_core::Geometry;
use unievent_stream::{EventBatch, Mark, Placed};
use unievent_evt::{EvtFormat, TimeBase, WordOrder};
use unievent_evidence::{Cause, Stage};
use unievent_raw::{write_raw, FormatSpec, RawHeader, RawReader};

fn header(text: &str) -> RawHeader {
    RawHeader::read(&mut Cursor::new(text.as_bytes())).unwrap()
}

#[test]
fn format_lines() {
    let h = header("% camera_integrator_name Prophesee\n% evt 3.0\n% format EVT3;height=720;width=1280\n% end\n");
    assert_eq!(h.format_spec().unwrap(), FormatSpec { format: EvtFormat::Evt3, geometry: Some(Geometry::new(1280, 720)), word_order: WordOrder::Native });
    let h = header("% format EVT21;height=320;width=320;endianness=legacy\n% end\n");
    assert_eq!(h.format_spec().unwrap().word_order, WordOrder::Legacy);
    assert_eq!(header("% format EVT21;height=320;width=320\n% end\n").format_spec().unwrap().word_order, WordOrder::Native);
    // Legacy header: `evt` + `geometry`, no `format`.
    let h = header("% evt 2.0\n% geometry 640x480\n% end\n");
    assert_eq!(h.format_spec().unwrap().geometry, Some(Geometry::new(640, 480)));
    // Legacy header with only system_ID (Prophesee sample recordings): OpenEB's table.
    let h = header("% evt 3.0\n% integrator_name Prophesee\n% system_ID 48\n% end\n");
    assert_eq!(h.format_spec().unwrap().geometry, Some(Geometry::new(1280, 720)));
    let h = header("% evt 2.0\n% system_ID 28\n% end\n");
    assert_eq!(h.format_spec().unwrap().geometry, Some(Geometry::new(640, 480)));
    // Refused, never guessed.
    for bad in ["% format EVT4;height=720;width=1280\n% end\n", "% format EVT21ME\n% end\n", "% evt 4.0\n% end\n", "% date x\n% end\n"] {
        assert!(header(bad).format_spec().is_err(), "{bad}");
    }
    assert!(FormatSpec::parse("EVT3;endianness=legacy").is_err());
}

#[test]
fn header_bytes_and_payload_offset() {
    let text = "% a 1\r\n% format EVT2;height=10;width=10\n% end\n";
    let mut bytes = text.as_bytes().to_vec();
    bytes.extend_from_slice(&[0x01, 0x00, 0x00, 0x80]); // TIME_HIGH 1
    let rd = RawReader::new(Cursor::new(bytes), TimeBase::Absolute).unwrap();
    assert_eq!(rd.header.header_bytes as usize, text.len());
    assert_eq!(rd.header.get("a"), Some("1"));
}

#[test]
fn today_write_then_read_every_format_and_chunk_size() {
    let g = Geometry::new(320, 240);
    let mut ev = EventBatch::new(g);
    for i in 0..20_000u32 {
        let t = (i as i64 / 3) * 7;
        ev.push((i * 37 % 320) as u16, (i * 11 % 240) as u16, (i % 2) as u8, t);
    }
    let dir = std::env::temp_dir().join(format!("event_vision_sdk_raw_test_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    literal_writer_payloads(&dir);
    for (fmt, order) in [(EvtFormat::Evt2, WordOrder::Native), (EvtFormat::Evt21, WordOrder::Native), (EvtFormat::Evt21, WordOrder::Legacy), (EvtFormat::Evt3, WordOrder::Native)] {
        let path = dir.join(format!("{fmt:?}_{order:?}.raw"));
        let spec = FormatSpec { format: fmt, geometry: Some(g), word_order: order };
        write_raw(&path, &spec, &ev.as_slice(), &[("integrator_name", "INQUIRE Lab")]).unwrap();
        for chunk in [1usize, 3, 7, 4096, 1 << 20] {
            let mut rd = RawReader::open_with(&path, TimeBase::Absolute).unwrap().with_chunk_size(chunk);
            assert_eq!(rd.spec, spec);
            let (got, ledger) = rd.read_all().unwrap();
            // CD columns as written; the reader adds only the decoder's first clock epoch, before any event.
            assert_eq!((got.x(), got.y(), got.t(), got.p()), (ev.x(), ev.y(), ev.t(), ev.p()), "{fmt:?} {order:?} chunk {chunk}");
            assert!(matches!(got.marks(), [Placed { row: 0, mark: Mark::Epoch { .. } }]), "{:?}", got.marks());
            // Nothing lost; only the file's end, which no file can vouch for, stands as unknown.
            let r = ledger.records();
            assert!(r.len() == 1 && (r[0].stage, r[0].cause, r[0].events.lo(), r[0].events.hi()) == (Stage::Io, Cause::Unknown, 0, None), "{fmt:?}: {}", ledger.to_json());
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}


/// Frozen bytes from the EVT field tables. No SDK decoder participates in this writer oracle.
fn literal_writer_payloads(dir: &std::path::Path) {
    let geometry = Geometry::new(320, 240);
    let mut events = EventBatch::new(geometry);
    for (x, y, p, t) in [(1, 2, 1, 70), (3, 2, 1, 70), (40, 5, 0, 135)] {
        events.push(x, y, p, t);
    }
    let evt2: Vec<u8> = [0x8000_0000u32, 0x8000_0001, 0x1180_0802, 0x1180_1802, 0x8000_0002, 0x01C1_4005].into_iter().flat_map(u32::to_le_bytes).collect();
    let evt21 = [0x8000_0000_0000_0000u64, 0x8000_0001_0000_0000, 0x1180_0002_0000_000A, 0x8000_0002_0000_0000, 0x01C1_0005_0000_0100];
    let native: Vec<u8> = evt21.into_iter().flat_map(u64::to_le_bytes).collect();
    let legacy: Vec<u8> = evt21.into_iter().flat_map(|w| w.rotate_left(32).to_le_bytes()).collect();
    let evt3: Vec<u8> = [0x8000u16, 0x6046, 0x0002, 0x3801, 0x4005, 0x4000, 0x5000, 0x6087, 0x0005, 0x2028].into_iter().flat_map(u16::to_le_bytes).collect();
    for (format, word_order, expected) in [
        (EvtFormat::Evt2, WordOrder::Native, evt2),
        (EvtFormat::Evt21, WordOrder::Native, native),
        (EvtFormat::Evt21, WordOrder::Legacy, legacy),
        (EvtFormat::Evt3, WordOrder::Native, evt3),
    ] {
        let path = dir.join(format!("literal_{format:?}_{word_order:?}.raw"));
        let spec = FormatSpec { format, geometry: Some(geometry), word_order };
        write_raw(&path, &spec, &events.as_slice(), &[]).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        let end = bytes.windows(6).position(|s| s == b"% end
").expect("literal RAW end marker") + 6;
        assert_eq!(&bytes[end..], expected.as_slice(), "literal writer payload {format:?} {word_order:?}");
    }
}
