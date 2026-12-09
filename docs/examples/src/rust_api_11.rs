//! unievent-backend-genx320: the GenX320 backend over its fake device (recorded frames and an emulated register
//! file), three configuration requests, and the packets it publishes. No camera is touched.
//!
//! usage: rust_api_11 <file.raw>   (an EVT 2.1 RAW file, for example the GenX320 fixture)

#[path="support/checked.rs"]
mod checked;
use std::sync::Arc;
use std::time::{Duration, Instant};
use unievent_backend::{Backend, Poll};
use unievent_backend_genx320::fake::{cut, FakeDevice, FakeFaults};
use unievent_backend_genx320::{tx, Genx320, Options};
use unievent_capture::build_ledger;
use unievent_contract::Record;
use unievent_raw::RawHeader;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args().nth(1).ok_or("usage: rust_api_11 <file.raw>")?;
    let file = std::fs::read(&path)?;
    let header = RawHeader::read(&mut &file[..])?;
    let payload = &file[header.header_bytes as usize..];

    // Frames of at most 512 words, 4 ms apart. `clearing` declares that the host clears each buffer before reuse,
    // as the V4L2 openers now do by default.
    let frames: Arc<[_]> = cut(payload, 1, 512, |_| 4_000).into();
    let device = FakeDevice::new(frames.clone(), FakeFaults::default()).clearing();
    let mut backend = Genx320::new(device, Options::default())?;
    #[cfg(feature="test-seams")]
    let mut backend = backend.with_clock(checked::Clock::default().reader());
    let contract = backend.contract();
    let names: Vec<&str> = contract.configuration.iter().map(|f| f.name).collect();
    println!("{} frames; facilities {names:?}; {} counters declared", frames.len(), contract.observation.counters.len());

    let control = backend.control();
    println!("request sensor.bias_fo:     {:?}", control.configure("sensor.bias_fo", &[0]));
    println!("request stc_ms = 500:       {:?}", control.configure(tx::STC_MS, &500u32.to_le_bytes()));
    println!("request stc = stc_cut_trail: {:?}", control.configure(tx::STC, b"stc_cut_trail"));
    println!("request stc_ms = 20 now:    {:?}", control.configure(tx::STC_MS, &20u32.to_le_bytes()));

    let (mut raw, mut bytes) = (0u64, 0usize);
    loop {
        let p = match backend.poll(Instant::now() + Duration::from_millis(50))? {
            Poll::Packet(p) => p,
            Poll::Pending => continue,
            Poll::Ended => break,
        };
        match p.record {
            Record::RawPacket(b) => {
                raw += 1;
                bytes += b.len();
            }
            Record::Config(c) => println!("Config at seq {}: {:?}, confidence {:?}, header {:?}", p.seq, c.outcome, c.confidence, p.config),
            Record::End { last_committed_seq, tail } => println!("End at seq {}: last committed {last_committed_seq}, tail {tail:?}", p.seq),
            Record::Clock { .. } => println!("Clock at seq {}: epoch {}", p.seq, p.clock_epoch.0),
            _ => {}
        }
    }
    println!("{raw} RawPackets, {bytes} of {} payload bytes published", payload.len());

    // The decoder and the accounting of the boot are handed out at End, for the loss ledger.
    let accounts = backend.accounts();
    let accounts = accounts.lock().unwrap();
    if let Some(a) = accounts.as_ref() {
        let (ledger, _) = build_ledger(&a.decoder, &a.acct);
        println!("ledger: {} records, events lost {:?}", ledger.records().len(), ledger.events_lost());
    }
    Ok(())
}
