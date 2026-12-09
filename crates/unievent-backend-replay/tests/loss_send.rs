use std::{sync::{Arc, Mutex}, time::{Duration, Instant}};
use unievent_backend_replay::{Mode, Options, Pacer, Replay};
use unievent_contract::Record;
use unievent_core::{BootId, StreamId};
use unievent_session::{Builder, Config, Item, Lane, Policy};
#[derive(Clone)]
struct Virtual(Arc<Mutex<(Instant, usize)>>);
impl Pacer for Virtual {
    fn now(&self) -> Instant { self.0.lock().unwrap().0 }
    fn sleep_until(&mut self, t: Instant) { let mut s = self.0.lock().unwrap(); s.0 = s.0.max(t); s.1 += 1; }
}
// A rejected supplied pacer must reach the semantic assertion even when the fallback host clock is past
// the session's virtual deadline. Pending without consulting the supplied pacer ends this finite fixture.
struct ObservedReplay { inner: Replay<'static>, clock: Virtual }
impl unievent_backend::Backend<'static> for ObservedReplay {
    fn contract(&self) -> unievent_contract::BackendContract<'static> { self.inner.contract() }
    fn control(&self) -> Arc<dyn unievent_backend::Control> { self.inner.control() }
    fn stop(&mut self) { self.inner.stop(); }
    fn finished(&self) -> bool { self.inner.finished() }
    fn restart(&mut self) -> std::io::Result<()> { self.inner.restart() }
    fn poll(&mut self, deadline: Instant) -> std::io::Result<unievent_backend::Poll<'_>> {
        let result = self.inner.poll(deadline)?;
        let paced = match &result {
            unievent_backend::Poll::Pending => true,
            unievent_backend::Poll::Packet(packet) => matches!(packet.record, Record::RawPacket(_)),
            _ => false,
        };
        if paced && self.clock.0.lock().unwrap().1 == 0 {
            return Err(std::io::Error::other("replay bypassed its supplied pacer"));
        }
        Ok(result)
    }
}
#[test]
fn today_replay_runs_in_session_with_supplied_pacer() {
    let words = (0..8u64).flat_map(|h| (0x8000000000000000 | (h << 32)).to_le_bytes()).collect::<Vec<_>>();
    let bytes: &'static [u8] = Box::leak(words.clone().into_boxed_slice());
    let clock = Virtual(Arc::new(Mutex::new((Instant::now(), 0))));
    let replay = Replay::open(bytes, Options { stream: StreamId(4), boot: BootId(40), sensor: "test", window: 64, max_packet: 124, mode: Mode::SensorTime }).unwrap().with_pacer(Box::new(clock.clone()));
    let replay = ObservedReplay { inner: replay, clock: clock.clone() };
    let mut builder = Builder::new(Config::default()).unwrap();
    let session_clock = clock.clone();
    builder.clock(Arc::new(move || session_clock.now()));
    let sub = builder.subscribe("replay", Lane { credits: 32, control: 32, policy: Policy::Required { fail: true } }).unwrap();
    let session = builder.start(replay);
    let mut got = Vec::new();
    loop {
        match sub.recv(Duration::from_secs(2)).unwrap() {
            Item::Packet(d) => if let Record::RawPacket(raw) = d.packet().record { got.extend_from_slice(raw); },
            Item::Ended(_) => break,
            Item::Uncertain { .. } => (),
            other => panic!("unexpected replay loss: {other:?}"),
        }
    }
    assert!(clock.0.lock().unwrap().1 >= 8, "Session ignored the supplied Send pacer");
    assert_eq!(got, words, "Session failed to receive replay bytes");
    assert!(session.finish(Duration::from_secs(2)).is_ok());
}
