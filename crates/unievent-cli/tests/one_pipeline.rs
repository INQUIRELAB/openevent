use std::process::Command;

fn npy() -> Vec<u8> {
    let header = "{'descr': [('x','<u2'),('y','<u2'),('t','<i8'),('p','|u1')], 'fortran_order': False, 'shape': (3,),}";
    let mut b = b"\x93NUMPY\x01\x00".to_vec();
    b.extend_from_slice(&(header.len() as u16).to_le_bytes());
    b.extend_from_slice(header.as_bytes());
    for (x, y, t, p) in [(2u16, 3u16, 7i64, 1u8), (4, 5, 8, 0), (1, 1, 9, 1)] {
        b.extend_from_slice(&x.to_le_bytes());
        b.extend_from_slice(&y.to_le_bytes());
        b.extend_from_slice(&t.to_le_bytes());
        b.push(p);
    }
    b
}

#[test]
fn today_cli_dumps_a_dataset_file_as_its_reader_decodes_it() {
    let dir = std::env::temp_dir().join(format!("event_vision_sdk_one_pipeline_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (input, output) = (dir.join("events.npy"), dir.join("events.evcd"));
    std::fs::write(&input, npy()).unwrap();
    let rd = unievent_datasets::open(&input, unievent_datasets::Options { geometry: Some((8, 8)), ..Default::default() }).unwrap();
    let mut want = Vec::new();
    for i in 0..rd.events.len() {
        want.extend_from_slice(&rd.events.x()[i].to_le_bytes());
        want.extend_from_slice(&rd.events.y()[i].to_le_bytes());
        want.extend_from_slice(&(rd.events.p()[i] as i16).to_le_bytes());
        want.extend_from_slice(&[0, 0]);
        want.extend_from_slice(&rd.events.t()[i].to_le_bytes());
    }
    let out = Command::new(env!("CARGO_BIN_EXE_event-vision-sdk")).arg("dump-evcd").arg(&input).arg(&output).args(["--geometry", "8x8"]).output().unwrap();
    let got = std::fs::read(&output).unwrap_or_default();
    std::fs::remove_dir_all(&dir).unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    assert_eq!(got, want, "CLI_DATASET_DUMP_MUST_EQUAL_ITS_READER");
}
