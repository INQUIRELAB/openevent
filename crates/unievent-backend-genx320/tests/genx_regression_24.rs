use std::sync::Arc;
use std::time::{Duration, Instant};
use unievent_backend::{Backend, ConfigError, Poll};
use unievent_backend_genx320::{fake::{FakeDevice, FakeFaults, Recorded}, tx, Genx320, Options};
use unievent_capture::FrameMeta;
use unievent_contract::Record;

fn source() -> Genx320<FakeDevice> { source_with(FakeFaults::default()) }

fn source_with(faults: FakeFaults) -> Genx320<FakeDevice> {
    let frames: Arc<[Recorded]> = (0..4096).map(|i| ([0x8000_0001_0000_0000u64.to_le_bytes(), 0xE7C0_0019_0000_0000u64.to_le_bytes()].concat(), FrameMeta { sequence: i, timestamp_us: i as i64 * 4000, bytesused: 16, error: false })).collect();
    Genx320::new(FakeDevice::new(frames, faults), Options::default()).unwrap()
}

fn config(b: &mut Genx320<FakeDevice>) -> Option<Vec<u8>> {
    for _ in 0..16_384 {
        match b.poll(Instant::now() + Duration::from_millis(10)).unwrap() {
            Poll::Packet(p) => if let Record::Config(c) = p.record { return Some(c.requested.to_vec()); },
            Poll::Ended => return None,
            Poll::Pending => {}
        }
    }
    None
}

#[test]
fn today_restart_replays_every_accepted_request_in_order() {
    let mut b = source();
    let c = b.control();
    let requests: [(&str, &[u8]); 3] = [(tx::STC, b"stc_cut_trail"), (tx::STC_MS, &[5,0,0,0]), (tx::STC, b"off")];
    for &(facility, value) in &requests[..2] {
        c.configure(facility, value).unwrap();
        assert_eq!(config(&mut b).as_deref(), Some(value));
    }
    // Accepted but not yet taken by poll also belongs to history.
    c.configure(requests[2].0, requests[2].1).unwrap();
    b.restart().unwrap();
    assert_eq!(c.configure(tx::STC, b"off"), Err(ConfigError::Busy), "new requests must wait for restart replay");
    let got: Vec<_> = (0..3).map(|_| config(&mut b)).collect();
    assert_eq!(got, requests.map(|r| Some(r.1.to_vec())), "every accepted request must reappear in Config ledger order");
    c.configure(tx::STC, b"off").expect("new requests resume after replay conclusions");
}

#[test]
fn today_accepted_history_refuses_before_forgetting() {
    let mut b = source();
    let c = b.control();
    for _ in 0..1024 {
        c.configure(tx::STC, b"off").unwrap();
        assert_eq!(config(&mut b).as_deref(), Some(b"off".as_slice()));
    }
    assert_eq!(c.configure(tx::STC, b"off"), Err(ConfigError::HistoryFull), "full history must refuse before accepting a request it cannot retain");
    b.restart().unwrap();
    for _ in 0..1024 { assert_eq!(config(&mut b).as_deref(), Some(b"off".as_slice()), "no accepted request may be forgotten"); }
}

#[test]
fn accepted_failed_attempts_remain_in_restart_history() {
    let mut b = source_with(FakeFaults { refuse_writes: Some(0xD000), ..FakeFaults::default() });
    let c = b.control();
    c.configure(tx::STC, b"stc_cut_trail").unwrap();
    let mut failed = false;
    for _ in 0..100 {
        if let Poll::Packet(p) = b.poll(Instant::now()).unwrap() {
            if let Record::Config(c) = p.record { failed = c.outcome == unievent_contract::ConfigOutcome::Failed; break; }
        }
    }
    assert!(failed, "fixture must fail the accepted transaction");
    b.restart().unwrap();
    assert_eq!(config(&mut b).as_deref(), Some(b"stc_cut_trail".as_slice()), "failed accepted request must still replay as a Config transaction");
}
