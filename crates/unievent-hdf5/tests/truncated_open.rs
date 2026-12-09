use unievent_hdf5::Hdf5Reader;

#[test]
fn a_cut_file_reports_truncation() {
    let tiny = std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/fixtures/tiny_1.hdf5")).unwrap();
    for keep in [48, 200, 1000] {
        let path = std::env::temp_dir().join(format!("event-vision-sdk-cut-{}-{keep}.hdf5", std::process::id()));
        std::fs::write(&path, &tiny[..keep]).unwrap();
        let error = Hdf5Reader::open(&path).err().map(|e| e.to_string());
        std::fs::remove_file(&path).unwrap();
        assert!(error.as_deref().is_some_and(|e| e.contains("truncated")), "keep {keep}: a cut file must say it is truncated: {error:?}");
    }
}
