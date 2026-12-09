#[path="support/checked.rs"]
mod checked;
// Completion labels on the GenX320 backend, run offline over its fake device: the fixture's EVT 2.1 words cut into
// receiver frames, buffers declared cleared (the default on a real device). The stream is whole, yet the source cannot
// say Complete, and its capture ledger is not clean.
use std::sync::Arc;
use std::thread;
use std::time::Duration;
use unievent_backend_genx320::fake::{cut, FakeDevice, FakeFaults, Recorded};
use unievent_backend_genx320::{Genx320, Options};
use unievent_capture::build_ledger;
use unievent_contract::{Record, Tail};
use unievent_raw::RawHeader;
use unievent_session::{Builder, Config, Item, Lane, Policy};

const FIXTURE: &[u8] = include_bytes!("../../../crates/unievent-backend-genx320/fixtures/hand_wave2_slice.raw");

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut r: &[u8] = FIXTURE;
    let header = RawHeader::read(&mut r)?;
    // frames of at most 128 words, one every 4 ms of host time
    let frames: Arc<[Recorded]> = cut(&FIXTURE[header.header_bytes as usize..], 5, 128, |_| 4000).into();
    let device = FakeDevice::new(frames.clone(), FakeFaults::default()).clearing();
    let backend = Genx320::new(device, Options::default())?;
    #[cfg(feature="test-seams")]
    let backend = backend.with_clock(checked::Clock::default().reader());
    let accounts = backend.accounts();

    let mut b = Builder::new(Config::default()).map_err(|e| format!("{e:?}"))?;

    checked::freeze(&mut b);
    let lane = b.subscribe("keep", Lane { credits: 256, control: 16, policy: Policy::Required { fail: false } }).map_err(|e| format!("{e:?}"))?;
    let session = b.start(backend);
    let reader = thread::spawn(move || {
        let (mut raw, mut end) = (0u64, None::<Tail>);
        while let Ok(item) = lane.recv(Duration::from_secs(5)) {
            match item {
                Item::Packet(d) => d.with(|p| match p.record {
                    Record::RawPacket(_) => raw += 1,
                    Record::End { tail, .. } => end = Some(tail),
                    _ => {}
                }),
                Item::Ended(_) => break,
                _ => {}
            }
        }
        (raw, end)
    });
    let (raw, end) = reader.join().unwrap();
    let h = session.finish(Duration::from_secs(5)).map_err(|e| format!("{e:?}"))?;

    println!("frames served: {}, RawPackets received: {raw}", frames.len());
    println!("source tail: {:?}", h.tail);
    println!("stored tail: {:?}", h.stored);
    let l = &h.lanes[0];
    println!("lane {:?}: lost={} tail={:?}", l.name, l.lost, l.tail);
    println!("End record tail: {end:?}");
    let acc = accounts.lock().unwrap().clone().ok_or("no accounts at End")?;
    let (ledger, _) = build_ledger(&acc.decoder, &acc.acct);
    println!("capture ledger clean: {}", ledger.is_clean());
    println!("capture ledger clean except declared: {}", ledger.is_clean_except_declared());
    println!("capture ledger declarations: {:?}", ledger.declaration_records());
    println!("capture ledger events lost: {:?}", ledger.events_lost());
    println!("{}", ledger.to_json());
    Ok(())
}
