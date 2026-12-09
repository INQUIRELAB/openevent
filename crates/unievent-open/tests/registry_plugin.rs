use std::sync::Arc;
use unievent_evt::TimeBase;
use unievent_open::registry::{deliver, writer_for, EventSlice, Format, FormatReader, FormatWriter};
use unievent_open::{decode_all, detect, Kind, OpenError, Opened, Request};

struct Toy;

impl FormatReader for Toy {
    fn decode(&self, path: &str, _: &Request, _: TimeBase, sink: &mut dyn unievent_core::Sink) -> Result<Opened, OpenError> {
        let b = std::fs::read(path)?;
        let rows: Vec<&[u8]> = b[8..].chunks_exact(12).collect();
        let col = |o: usize, w: usize| rows.iter().map(|r| { let mut a = [0u8; 8]; a[..w].copy_from_slice(&r[o..o + w]); i64::from_le_bytes(a) }).collect::<Vec<_>>();
        let g = (u16::from_le_bytes([b[4], b[5]]), u16::from_le_bytes([b[6], b[7]]));
        deliver(path, "TOY", g, vec![("toy".into(), "yes".into())], &col(0, 2), &col(2, 2), &col(4, 1), &col(5, 7), sink)
    }
}

impl FormatWriter for Toy {
    fn write(&self, path: &str, ev: &EventSlice<'_>, _: &[(String, String)]) -> Result<u64, OpenError> {
        let mut b = b"TOY1".to_vec();
        b.extend_from_slice(&ev.geometry.width.to_le_bytes());
        b.extend_from_slice(&ev.geometry.height.to_le_bytes());
        for i in 0..ev.t.len() {
            b.extend_from_slice(&ev.x[i].to_le_bytes());
            b.extend_from_slice(&ev.y[i].to_le_bytes());
            b.push(ev.p[i]);
            b.extend_from_slice(&ev.t[i].to_le_bytes()[..7]);
        }
        std::fs::write(path, &b)?;
        Ok(b.len() as u64 - 8)
    }
}

#[test]
fn registry_a_third_party_crate_plugs_in_a_format() {
    let format = Format::new("toy").extensions(&["toy"]).magic(&[b"TOY1"]);
    unievent_open::register_reader(format.clone(), Arc::new(Toy)).unwrap();
    unievent_open::register_writer(format, Arc::new(Toy)).unwrap();
    let dir = std::env::temp_dir().join(format!("event-vision-sdk-registry-plugin-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("a.toy").to_str().unwrap().to_string();
    let (x, y, p, t) = ([1u16, 7, 3], [2u16, 0, 6], [1u8, 0, 1], [10i64, 20, 1 << 40]);
    let ev = EventSlice { x: &x, y: &y, t: &t, p: &p, geometry: unievent_core::Geometry::new(8, 8) };
    writer_for(None, &path).unwrap().writer.write(&path, &ev, &[]).unwrap();
    let renamed = dir.join("a.bin").to_str().unwrap().to_string();
    std::fs::copy(&path, &renamed).unwrap();
    for f in [&path, &renamed] {
        assert_eq!(detect(f, None).unwrap(), Kind::Registered, "PLUGIN_FOUND_BY_EXTENSION_AND_MAGIC");
        let mut got = Vec::new();
        let opened = decode_all(f, &Request::default(), TimeBase::Absolute, &mut unievent_core::Each(|a, b, c, d| got.push((a, b, c, d)))).unwrap();
        assert_eq!(got, vec![(1, 2, 1, 10), (7, 0, 0, 20), (3, 6, 1, 1 << 40)], "PLUGIN_ROUND_TRIPS_THROUGH_THE_OPENER");
        assert_eq!((opened.format.as_str(), opened.geometry), ("TOY", Some((8, 8))));
    }
    let csv = dir.join("a.csv").to_str().unwrap().to_string();
    let mut cols = unievent_open::Columns::default();
    let opened = decode_all(&path, &Request::default(), TimeBase::Absolute, &mut cols).unwrap();
    let ev = EventSlice { x: &cols.x, y: &cols.y, t: &cols.t, p: &cols.p, geometry: unievent_core::Geometry::new(8, 8) };
    writer_for(None, &csv).unwrap().writer.write(&csv, &ev, &opened.header).unwrap();
    let mut n = 0;
    decode_all(&csv, &Request::default(), TimeBase::Absolute, &mut unievent_core::Each(|_, _, _, _| n += 1)).unwrap();
    assert_eq!(n, 3);
    std::fs::remove_dir_all(dir).unwrap();
}
