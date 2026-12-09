use std::sync::Arc;
use std::time::Instant;
use unievent_backend::{Backend, Poll};
use unievent_backend_genx320::{fake::{FakeDevice, FakeFaults, Recorded}, Genx320, Options};
use unievent_capture::FrameMeta;

fn source(faults: FakeFaults) -> Genx320<FakeDevice> {
    let frames: Arc<[Recorded]> = vec![(0x8000_0001_0000_0000u64.to_le_bytes().to_vec(), FrameMeta { sequence: 0, timestamp_us: 1, bytesused: 8, error: false })].into();
    Genx320::new(FakeDevice::new(frames, faults).clearing(), Options { startup: std::time::Duration::ZERO, silence: std::time::Duration::ZERO, ..Options::default() }).unwrap()
}
fn drain(b: &mut Genx320<FakeDevice>) {
    for _ in 0..50 { if matches!(b.poll(Instant::now()).unwrap(), Poll::Ended) { return; } }
    panic!("finite fixture did not end");
}
#[test]
fn today_natural_exhaustion_finished_even_with_uncertain_tail() {
    let mut b = source(FakeFaults::default());
    assert!(!b.finished());
    drain(&mut b);
    assert!(b.finished(), "natural Delivered::Finished must be terminal even after an uncertain markerless frame");
    b.restart().unwrap();
    assert!(!b.finished(), "restart resets natural terminal state");
    for faults in [FakeFaults { vanish_after: Some(0), ..FakeFaults::default() }, FakeFaults { stall_after: Some(0), ..FakeFaults::default() }] {
        let mut b = source(faults);
        drain(&mut b);
        assert!(!b.finished(), "loss and silence permit supervised restart");
    }
    let mut b = source(FakeFaults::default());
    b.stop();
    drain(&mut b);
    assert!(!b.finished(), "requested stop is not natural exhaustion");
}
#[test]
fn today_loss_and_silence_say_why_the_source_ended() {
    let mut b = source(FakeFaults::default());
    drain(&mut b);
    assert!(b.ended_early().is_none(), "a natural end is no early end");
    let mut b = source(FakeFaults::default());
    b.stop();
    drain(&mut b);
    assert!(b.ended_early().is_none(), "a requested stop is no early end");
    for (faults, why) in [(FakeFaults { vanish_after: Some(0), ..FakeFaults::default() }, "the device was lost"), (FakeFaults { stall_after: Some(0), ..FakeFaults::default() }, "the device went silent: no first frame")] {
        let mut b = source(faults);
        drain(&mut b);
        let early = b.ended_early();
        assert!(early.as_deref().is_some_and(|e| e.starts_with(why)), "GENX_EARLY_END_MUST_SAY_WHY: {early:?}, want {why}");
        b.restart().unwrap();
        assert!(b.ended_early().is_none(), "restart clears the early end");
    }
}
