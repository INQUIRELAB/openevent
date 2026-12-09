use super::*;

mod wire {
    include!("persistent_wire.rs");
}

type Ev = (u16, u16, u8, i64);

fn events(rd: &mut Aedat4Reader<File>) -> (Vec<Ev>, AedatCounters) {
    let mut out = Vec::new();
    rd.decode_all(Some("events0"), &mut unievent_core::Each(|x, y, p, t| out.push((x, y, p, t)))).unwrap();
    (out, rd.counters)
}

#[cfg(unix)]
fn overwrite_keeping_mtime(path: &Path, at: u64, bytes: &[u8]) {
    let file = std::fs::OpenOptions::new().write(true).open(path).unwrap();
    let modified = file.metadata().unwrap().modified().unwrap();
    std::os::unix::fs::FileExt::write_all_at(&file, bytes, at).unwrap();
    file.set_modified(modified).unwrap();
}

#[cfg(unix)]
#[test]
fn today_reopen_refuses_the_index_of_a_file_changed_in_place() {
    let dir = std::env::temp_dir().join(format!("event_vision_sdk_aedat_reopen_changed_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("recording.aedat4");
    let packets: Vec<(i32, Vec<i64>)> = (0..8).map(|k| (0, (0..64).map(|i| k * 64 + i).collect())).collect();
    std::fs::write(&path, wire::file(&packets, false)).unwrap();
    let opened = Aedat4Reader::open(&path).unwrap();
    let index = opened.index().unwrap();
    let last = opened.packets.last().unwrap().offset - 8;
    let garbage = vec![0xA5u8; (opened.file_size - last) as usize];
    overwrite_keeping_mtime(&path, last, &garbage);
    assert!(Aedat4Reader::open(&path).is_err(), "a full parse reads the damaged packet and table");
    assert!(Aedat4Reader::reopen(&path, &index).is_err(), "REOPEN_MUST_NOT_REUSE_A_FILE_CHANGED_IN_PLACE");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[cfg(unix)]
#[test]
fn today_reopen_takes_the_parsed_index_only_of_an_unchanged_file() {
    let dir = std::env::temp_dir().join(format!("event_vision_sdk_aedat_reopen_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("recording.aedat4");
    let packets: Vec<(i32, Vec<i64>)> = (0..8).map(|k| (0, (0..64).map(|i| k * 64 + i).collect())).collect();
    std::fs::write(&path, wire::file(&packets, false)).unwrap();
    let opened = Aedat4Reader::open(&path).unwrap();
    assert!(!opened.reused_index());
    let index = opened.index().unwrap();
    let want = events(&mut Aedat4Reader::open(&path).unwrap());
    assert_eq!(want.0.len(), 512);
    let mut again = Aedat4Reader::reopen(&path, &index).unwrap();
    assert!(again.reused_index(), "REOPEN_MUST_TAKE_THE_PARSED_INDEX");
    assert_eq!(events(&mut again), want, "the reused index must read what a full parse reads");

    let first = opened.packets[0].offset;
    let mut byte = [0u8; 1];
    std::os::unix::fs::FileExt::read_exact_at(&File::open(&path).unwrap(), &mut byte, first).unwrap();
    overwrite_keeping_mtime(&path, first, &[byte[0] ^ 0xFF]);
    let changed = Aedat4Reader::reopen(&path, &index);
    assert!(changed.as_ref().map_or(true, |r| !r.reused_index()), "REOPEN_MUST_CHECK_THE_FIRST_PACKET");

    std::fs::write(&path, wire::file(&packets[..4], false)).unwrap();
    assert_eq!(events(&mut Aedat4Reader::reopen(&path, &index).unwrap()).0.len(), 256, "REOPEN_MUST_PARSE_A_CHANGED_FILE");
    std::fs::remove_file(&path).unwrap();
    assert!(Aedat4Reader::reopen(&path, &index).is_err(), "REOPEN_MUST_OPEN_THE_PATH");
    let _ = std::fs::remove_dir(&dir);
}

#[cfg(unix)]
#[test]
fn today_reopen_refuses_the_index_when_only_the_data_table_changed() {
    let dir = std::env::temp_dir().join(format!("event_vision_sdk_aedat_reopen_table_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("recording.aedat4");
    let packets: Vec<(i32, Vec<i64>)> = (0..8).map(|k| (0, (0..64).map(|i| k * 64 + i).collect())).collect();
    std::fs::write(&path, wire::file(&packets, false)).unwrap();
    let opened = Aedat4Reader::open(&path).unwrap();
    let index = opened.index().unwrap();
    let table = opened.data_table_position as u64;
    let last = opened.packets.last().unwrap();
    assert!(table >= last.offset + last.size as u64 && table < opened.file_size, "the fixture's table follows its last packet");
    let at = table + (opened.file_size - table) / 2;
    let mut byte = [0u8; 1];
    std::os::unix::fs::FileExt::read_exact_at(&File::open(&path).unwrap(), &mut byte, at).unwrap();
    overwrite_keeping_mtime(&path, at, &[byte[0] ^ 0xFF]);
    let changed = Aedat4Reader::reopen(&path, &index);
    assert!(changed.as_ref().map_or(true, |r| !r.reused_index()), "REOPEN_MUST_HASH_THE_DATA_TABLE");
    std::fs::remove_dir_all(&dir).unwrap();
}
