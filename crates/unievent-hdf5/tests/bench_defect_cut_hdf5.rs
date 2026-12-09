use unievent_evidence::{Cause, Stage};
use unievent_hdf5::Hdf5Reader;

#[test]
fn bench_defect_cut_hdf5_returns_its_whole_chunks_and_declares_the_cut() {
    let root = std::env::var_os("EVENT_VISION_SDK_REF_DIR").map(std::path::PathBuf::from).or_else(|| std::env::var_os("HOME").map(|h| std::path::Path::new(&h).join("openeb_ref")));
    let Some(src) = root.map(|r| r.join("data_extra/hdf5/80_balls.hdf5")).filter(|p| p.exists()) else {
        eprintln!("80_balls.hdf5 absent: skipped");
        return;
    };
    let whole = std::fs::read(&src).unwrap();
    let dir = std::env::temp_dir().join(format!("ue-cut-hdf5-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join("cut.hdf5");
    let cut = whole.len() * 55 / 100 + 3;
    std::fs::write(&p, &whole[..cut]).unwrap();
    let (want, clean) = Hdf5Reader::open(&src).unwrap().read_all().unwrap();
    let opened = Hdf5Reader::open(&p);
    assert!(opened.is_ok(), "CUT_HDF5_MUST_OPEN: {:?}", opened.as_ref().err());
    let mut rd = opened.unwrap();
    assert_eq!(rd.cut(), Some((cut as u64, whole.len() as u64)), "CUT_HDF5_MUST_NAME_THE_CUT");
    let (got, ledger) = rd.read_all().unwrap();
    let n = got.len();
    assert!(n > 0 && n < want.len() && (got.t(), got.x(), got.y(), got.p()) == (&want.t()[..n], &want.x()[..n], &want.y()[..n], &want.p()[..n]), "CUT_HDF5_MUST_RETURN_THE_EXACT_PREFIX");
    let r = ledger.records().iter().find(|r| r.stage == Stage::Io && r.cause == Cause::TruncatedStream).cloned();
    assert_eq!(r.map(|r| (r.bytes, r.first_offset, r.events.lo(), r.events.hi())), Some(((whole.len() - cut) as u64, Some(cut as u64), (want.len() - n) as u64, Some((want.len() - n) as u64))), "CUT_MUST_BE_DECLARED_WITH_ITS_OFFSET: {}", ledger.to_json());
    assert!(!ledger.records().iter().any(|r| r.cause == Cause::CorruptPacket), "A_CUT_IS_NOT_CORRUPTION: {}", ledger.to_json());
    assert!(clean.records().is_empty() && Hdf5Reader::open(&src).unwrap().cut().is_none());
    std::fs::remove_dir_all(&dir).unwrap();
}
