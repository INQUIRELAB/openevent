use std::io::Cursor;
use std::path::PathBuf;
use unievent_evidence::{LedgerState, LossLedger};
use unievent_evt::TimeBase;
use unievent_raw::RawReader;

fn prefix(name: &str, payload: usize) -> Option<(Vec<u8>, usize)> {
    let root = PathBuf::from(std::env::var("EVENT_VISION_SDK_OPENEB_REF").unwrap_or_default());
    let bytes = std::fs::read(root.join("data").join(name)).ok()?;
    let mut at = 0;
    while bytes[at] == b'%' {
        at += bytes[at..].iter().position(|&b| b == b'\n').unwrap() + 1;
    }
    Some((bytes[..at + payload].to_vec(), at))
}

fn read(bytes: &[u8]) -> (usize, LossLedger) {
    let (batch, ledger) = RawReader::new(Cursor::new(bytes), TimeBase::Absolute).unwrap().read_all().unwrap();
    (batch.t().len(), ledger)
}

#[test]
fn a_word_aligned_evt3_cut_is_not_clean() {
    let Some((bytes, header)) = prefix("pedestrians.raw", 1 << 20) else {
        eprintln!("NOT RUN: data/pedestrians.raw not under EVENT_VISION_SDK_OPENEB_REF");
        return;
    };
    for payload in [1 << 16, 1 << 20] {
        let (_, ledger) = read(&bytes[..header + payload]);
        let state = ledger.state();
        assert!(!matches!(state, LedgerState::Clean | LedgerState::CleanExceptDeclared), "a cut at {payload} reads {state:?}: {}", ledger.to_json());
        assert!(!ledger.is_clean() && !ledger.is_clean_except_declared());
    }
}
