use std::process::Command;

#[test]
fn an_empty_drop_column_name_is_a_usage_error_before_reading() {
    let dir = std::env::temp_dir().join(format!("event-vision-sdk-drop-empty-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("labelled.txt");
    std::fs::write(&path, "timestamp x y polarity label\n1000 0 0 1 1\n1004 3 2 0 0\n").unwrap();
    for list in ["label,", ",label", "label,,"] {
        let o = Command::new(env!("CARGO_BIN_EXE_event-vision-sdk")).arg("info").arg(&path).args(["--geometry", "8x8", "--drop-columns", list]).output().unwrap();
        let err = String::from_utf8_lossy(&o.stderr).into_owned();
        assert!(o.status.code() == Some(2) && err.contains("holds an empty one"), "CLI_EMPTY_DROP_NAME_IS_A_USAGE_ERROR {list:?}: {:?} {err}", o.status);
    }
    let ok = Command::new(env!("CARGO_BIN_EXE_event-vision-sdk")).arg("info").arg(&path).args(["--geometry", "8x8", "--drop-columns", " label "]).output().unwrap();
    assert!(ok.status.success(), "{}", String::from_utf8_lossy(&ok.stderr));
    std::fs::remove_dir_all(dir).unwrap();
}
