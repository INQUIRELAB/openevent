use std::io::Write;
use unievent_core::EventCD;
use unievent_lz4::{aedat_fast_available, aedat_fast_run, FastMeta, FastPacket};

fn body(events: &[(i64, i16, i16, u8)]) -> Vec<u8> {
    let mut fb = Vec::new();
    fb.extend_from_slice(&16u32.to_le_bytes());
    fb.extend_from_slice(b"EVTS");
    fb.extend_from_slice(&6u16.to_le_bytes());
    fb.extend_from_slice(&8u16.to_le_bytes());
    fb.extend_from_slice(&4u16.to_le_bytes());
    fb.extend_from_slice(&[0, 0]);
    fb.extend_from_slice(&8i32.to_le_bytes());
    fb.extend_from_slice(&4u32.to_le_bytes());
    fb.extend_from_slice(&(events.len() as u32).to_le_bytes());
    for &(t, x, y, p) in events {
        fb.extend_from_slice(&t.to_le_bytes());
        fb.extend_from_slice(&x.to_le_bytes());
        fb.extend_from_slice(&y.to_le_bytes());
        fb.extend_from_slice(&[p, 0, 0, 0]);
    }
    let mut b = (fb.len() as u32).to_le_bytes().to_vec();
    b.extend_from_slice(&fb);
    b
}

fn frame(raw: &[u8]) -> Vec<u8> {
    use lz4_flex::frame::{BlockMode, BlockSize, FrameEncoder, FrameInfo};
    let info = FrameInfo::new().block_size(BlockSize::Max64KB).block_mode(BlockMode::Linked);
    let mut e = FrameEncoder::with_frame_info(info, Vec::new());
    e.write_all(raw).unwrap();
    e.finish().unwrap()
}

fn kk(w: u32, h: u32) -> u32 {
    (0x8000 - w) | (0x8000 - h) << 16
}

#[test]
fn fast_aedat_packets_match_their_records_on_one_and_four_threads() {
    if !aedat_fast_available() {
        return;
    }
    let packets: Vec<Vec<(i64, i16, i16, u8)>> = (0..9u64)
        .map(|k| (0..(3000 + 1700 * k as usize)).map(|i| (1_000_000 + (k as i64) * 100_000 + i as i64 / 3, (i % 640) as i16, ((i / 7) % 480) as i16, (i % 3 == 0) as u8)).collect())
        .collect();
    let mut file = Vec::new();
    let (mut pks, mut rows) = (Vec::new(), vec![0usize]);
    for ev in &packets {
        file.extend_from_slice(&[0u8; 8]);
        let f = frame(&body(ev));
        pks.push(FastPacket { offset: file.len() as u64, size: f.len() as u32, elements: ev.len() as i64 });
        file.extend_from_slice(&f);
        rows.push(rows.last().unwrap() + ev.len());
    }
    let path = std::env::temp_dir().join(format!("ue_aedat_fast_{}.bin", std::process::id()));
    std::fs::write(&path, &file).unwrap();
    let fd = std::fs::File::open(&path).unwrap();
    let want: Vec<EventCD> = packets.iter().flatten().map(|&(t, x, y, p)| EventCD { x: x as u16, y: y as u16, p: (p != 0) as i16, t }).collect();
    for threads in [1, 4] {
        let mut out = vec![EventCD::default(); want.len()];
        let mut meta = vec![FastMeta::default(); pks.len()];
        use std::os::fd::AsRawFd;
        assert!(aedat_fast_run(fd.as_raw_fd(), file.len() as u64, &pks, &rows, &mut out, &mut meta, kk(640, 480), false, threads));
        assert_eq!(out, want, "threads {threads}");
        for (m, ev) in meta.iter().zip(&packets) {
            assert_eq!((m.status, m.flags, m.events, m.zeros), (0, 0, ev.len() as u64, 0));
            assert_eq!((m.first_t, m.last_t), (ev[0].0, ev[ev.len() - 1].0));
        }
    }
    let mut out = vec![EventCD::default(); want.len()];
    let mut meta = vec![FastMeta::default(); pks.len()];
    use std::os::fd::AsRawFd;
    assert!(aedat_fast_run(fd.as_raw_fd(), file.len() as u64, &pks, &rows, &mut out, &mut meta, kk(100, 100), false, 2));
    assert!(meta.iter().all(|m| m.status == 1 && m.flags & 2 != 0), "events outside 100 x 100 are flagged");
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn fast_aedat_refuses_a_packet_that_is_not_an_lz4_frame() {
    if !aedat_fast_available() {
        return;
    }
    let file = vec![7u8; 4096];
    let path = std::env::temp_dir().join(format!("ue_aedat_fast_bad_{}.bin", std::process::id()));
    std::fs::write(&path, &file).unwrap();
    let fd = std::fs::File::open(&path).unwrap();
    let pks = [FastPacket { offset: 8, size: 1000, elements: 4 }];
    let mut out = vec![EventCD::default(); 4];
    let mut meta = [FastMeta::default()];
    use std::os::fd::AsRawFd;
    assert!(aedat_fast_run(fd.as_raw_fd(), file.len() as u64, &pks, &[0, 4], &mut out, &mut meta, kk(640, 480), false, 1));
    assert_eq!(meta[0].status, 2);
    std::fs::remove_file(&path).unwrap();
}
