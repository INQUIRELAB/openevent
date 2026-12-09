#[path="support/checked.rs"]
mod checked;
// The capture ledger of a live source: the GenX320 backend over its fake device, buffers cleared, with frame 10 lost
// by the receiver (its sequence number skipped). The stream announces the loss in its counters; the backend's
// accounting builds the ledger at End.
use std::sync::Arc;
use std::time::{Duration, Instant};
use unievent_backend::{Backend, Poll};
use unievent_backend_genx320::fake::{cut, FakeDevice, FakeFaults, Recorded};
use unievent_backend_genx320::{Genx320, Options, COUNTERS};
use unievent_capture::build_ledger;
use unievent_contract::Record;
use unievent_raw::RawHeader;

const FIXTURE: &[u8] = include_bytes!("../../../crates/unievent-backend-genx320/fixtures/hand_wave2_slice.raw");

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut r: &[u8] = FIXTURE;
    let header = RawHeader::read(&mut r)?;
    let frames: Arc<[Recorded]> = cut(&FIXTURE[header.header_bytes as usize..], 5, 128, |_| 4000).into();
    let device = FakeDevice::new(frames, FakeFaults { lose: Some(10), ..FakeFaults::default() }).clearing();
    let mut backend = Genx320::new(device, Options::default())?;
    #[cfg(feature="test-seams")]
    let mut backend = backend.with_clock(checked::Clock::default().reader());
    let accounts = backend.accounts();
    let mut last = [None; COUNTERS.len()];
    loop {
        match backend.poll(Instant::now() + Duration::from_secs(1))? {
            Poll::Packet(p) => {
                for e in p.evidence.iter() {
                    if let Some(i) = COUNTERS.iter().position(|c| c.id == e.counter) {
                        last[i] = e.value;
                    }
                }
                if let Record::End { tail, .. } = p.record {
                    println!("End tail: {tail:?}");
                }
            }
            Poll::Ended => break,
            Poll::Pending => {}
        }
    }
    for (c, v) in COUNTERS.iter().zip(last) {
        println!("counter {} ({:?}): {:?}", c.id, c.unit, v);
    }
    let acc = accounts.lock().unwrap().clone().ok_or("no accounts at End")?;
    let (ledger, _) = build_ledger(&acc.decoder, &acc.acct);
    println!("events lost: {:?}", ledger.events_lost());
    println!("clean: {}", ledger.is_clean());
    println!("{}", ledger.to_json());
    Ok(())
}
