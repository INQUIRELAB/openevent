// Compile the real live command, replacing only the hardware boundary and the latency of its first callback.
// Genx320, session capture/dispatch/termination, recording, report and sidecar publication remain production code.
pub use real_genx320::{device, heap_path, Options, WITHHELD_BYTES};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};
use std::time::Instant;
use unievent_backend::harness::{Delivered, Stimulus};
use unievent_capture::{FrameMeta, SourceGuarantees};
const FRAMES: usize = 34;
const BURST_FRAMES: usize = 64;
static FINITE_BURST: AtomicBool = AtomicBool::new(false);
// The consumer keeps pace; only the recording's storage stalls, for longer than the lane's credit lasts.
static STORAGE_STALL: AtomicBool = AtomicBool::new(false);
static STALL_ENTERED: AtomicBool = AtomicBool::new(false);
static SOURCE_DRAINED: AtomicBool = AtomicBool::new(false);
static PACED_RECEIVER: AtomicBool = AtomicBool::new(false);
static PAUSE_HELD: AtomicBool = AtomicBool::new(false);
static PAUSE_FINISHED: AtomicBool = AtomicBool::new(false);
static POLLS_DURING_PAUSE: AtomicUsize = AtomicUsize::new(0);
static PROGRESS: std::sync::Mutex<()> = std::sync::Mutex::new(());
static CHANGED: std::sync::Condvar = std::sync::Condvar::new();
static POLLER: std::sync::Mutex<Option<live::ReceiverTestPoller>> = std::sync::Mutex::new(None);
fn await_progress(ready: impl Fn() -> bool) {
    let mut guard = PROGRESS.lock().unwrap();
    while !ready() { guard = CHANGED.wait(guard).unwrap(); }
}
fn announce(update: impl FnOnce()) {
    let _guard = PROGRESS.lock().unwrap();
    update();
    CHANGED.notify_all();
}
// The command still reads the real counter file on its own worker. Logical read instants and
// explicit Mid requests let the fixture prove independence without depending on OS scheduling.
struct FixtureReceiver { origin: std::sync::Mutex<Option<Instant>>, next: AtomicUsize }
impl FixtureReceiver {
    fn new() -> std::sync::Arc<Self> { std::sync::Arc::new(Self { origin: std::sync::Mutex::new(None), next: AtomicUsize::new(1) }) }
}
impl live::ReceiverTestControl for FixtureReceiver {
    fn opened(&self, poller: live::ReceiverTestPoller, interval: std::time::Duration) {
        assert!(interval.as_secs_f64() < unievent_capture::MIN_WRAP_S, "receiver poll cadence must exclude a counter wrap");
        *POLLER.lock().unwrap() = Some(poller);
    }
    fn times(&self, _point: live::ReceiverPoint, _began: Instant, _completed: Instant) -> (Instant, Instant) {
        let origin = *self.origin.lock().unwrap().get_or_insert(_began);
        let began = origin + std::time::Duration::from_millis(self.next.fetch_add(1, SeqCst) as u64);
        (began, began + std::time::Duration::from_micros(1))
    }
    fn after_read(&self, point: live::ReceiverPoint) {
        if point == live::ReceiverPoint::Mid && PAUSE_HELD.load(SeqCst) {
            announce(|| { POLLS_DURING_PAUSE.fetch_add(1, SeqCst); });
        }
    }
}
static PAUSE_RELEASED_AT: AtomicUsize = AtomicUsize::new(0);
// Derive capacity from storage so this same fixture compiles against the original live.rs.
fn cli_credits() -> usize {
    live::live_config(32, Options::default().max_packet as usize).slots
        - unievent_session::Config::default().reserve - 8
}
fn fixture_frames() -> usize {
    if CLEAR_ACCOUNTING.load(SeqCst) { FRAMES }
    else if FINITE_BURST.load(SeqCst) { BURST_FRAMES }
    else { cli_credits() + 2 }
}
static ACQUIRED: AtomicUsize = AtomicUsize::new(0);
static CUTOFF: AtomicBool = AtomicBool::new(false);
static DROPPED: AtomicBool = AtomicBool::new(false);
// Only a test which has observed a missing stop may end the otherwise unbounded quiet tail.
static END_LIVE_TAIL: AtomicBool = AtomicBool::new(false);
// Optional post-join accounting failure; default mode retains the Full-lane fixture's exact behavior.
static CLEAR_ACCOUNTING: AtomicBool = AtomicBool::new(false);
static REMOVED_FRAMES: AtomicUsize = AtomicUsize::new(0);
type AccountsHandle = std::sync::Arc<real_genx320::LedgerMutex<Option<real_genx320::Accounts>>>;
static ACCOUNTS: std::sync::Mutex<Option<AccountsHandle>> = std::sync::Mutex::new(None);

pub struct Genx320;
impl Genx320 {
    pub fn new(device: v4l2::V4l2Device, options: Options) -> std::io::Result<real_genx320::Genx320<v4l2::V4l2Device>> {
        let backend = real_genx320::Genx320::new(device, options)?;
        if CLEAR_ACCOUNTING.load(SeqCst) { *ACCOUNTS.lock().unwrap() = Some(backend.accounts()); }
        Ok(backend)
    }
}

#[derive(Default)]
pub struct Follow { inner: real_genx320::Follow, waited: bool }
impl Follow {
    pub fn before(&mut self, packet: &unievent_contract::Packet<'_>, decoder: &mut unievent_evt::Evt21Decoder) {
        if !CLEAR_ACCOUNTING.load(SeqCst) && !STORAGE_STALL.load(SeqCst) && !self.waited && matches!(packet.record, unievent_contract::Record::RawPacket(_)) {
            self.waited = true;
            if PACED_RECEIVER.load(SeqCst) {
                announce(|| { PAUSE_HELD.store(true, SeqCst); });
                await_progress(|| ACQUIRED.load(SeqCst) >= BURST_FRAMES / 2);
                let sampled = POLLER.lock().unwrap().as_ref().expect("receiver must open before capture").sample();
                // An inactive sampler is a semantic result for the calling test. Release acquisition
                // after its reply, instead of panicking here or waiting on a Mid that cannot arrive.
                if sampled { await_progress(|| POLLS_DURING_PAUSE.load(SeqCst) > 0); }
                announce(|| {
                    PAUSE_RELEASED_AT.store(ACQUIRED.load(SeqCst), SeqCst);
                    PAUSE_HELD.store(false, SeqCst);
                    PAUSE_FINISHED.store(true, SeqCst);
                });
                self.inner.before(packet, decoder);
                return;
            }
            // Keep the first delivery's credit until acquisition has crossed the whole burst.
            // In Full mode, acquiring capacity + 2 proves the overflow attempt completed.
            await_progress(|| ACQUIRED.load(SeqCst) >= fixture_frames());
            PAUSE_RELEASED_AT.store(ACQUIRED.load(SeqCst), SeqCst);
        }
        self.inner.before(packet, decoder);
    }
}

pub mod v4l2 {
    use super::*;
    use std::io;
    pub use real_genx320::v4l2::{Clearing, I2c, I2C_BUS};
    pub struct Stream { pub buffer_bytes: usize }
    pub struct V4l2Device { inner: real_genx320::fake::FakeDevice, tail: Option<(Vec<u8>, FrameMeta)> }
    impl V4l2Device {
        pub fn open_clearing(_dev: &str, nbuf: u32, _heap: &str, _i2c: Option<I2c>, _clear: Clearing) -> io::Result<Self> {
            assert_eq!(nbuf, 32, "regression must exercise the default CLI DMA buffer count");
            let frames = (0..fixture_frames()).map(|i| {
                let words = [0x8000_0000_0000_0000u64 | ((i + 1) as u64) << 32,
                    0x0000_0001_0000_0001, 0xE7C0_0019_0000_0000, 0];
                let data: Vec<u8> = words.into_iter().flat_map(u64::to_le_bytes).collect();
                let meta = FrameMeta { sequence: i as u32, timestamp_us: 1000 + i as i64 * 240,
                    bytesused: data.len() as u32, error: false };
                (data, meta)
            }).collect::<Vec<_>>().into();
            Ok(Self { inner: real_genx320::fake::FakeDevice::new(frames,
                real_genx320::fake::FakeFaults::default())
                .clearing().declaring(SourceGuarantees { startup_continuous: false, unwritten_zero: true }), tail: None })
        }
        pub fn stream(&self) -> Option<Stream> { Some(Stream { buffer_bytes: 32 }) }
    }
    impl Stimulus for V4l2Device {
        type Meta = FrameMeta;
        fn advance(&mut self, deadline: Instant) -> io::Result<Delivered> {
            if PACED_RECEIVER.load(SeqCst) && ACQUIRED.load(SeqCst) == BURST_FRAMES / 2 {
                await_progress(|| PAUSE_FINISHED.load(SeqCst));
            }
            if STORAGE_STALL.load(SeqCst) && ACQUIRED.load(SeqCst) == 1 {
                await_progress(|| STALL_ENTERED.load(SeqCst));
            }
            if ACQUIRED.load(SeqCst) >= fixture_frames() {
                if STORAGE_STALL.load(SeqCst) { announce(|| SOURCE_DRAINED.store(true, SeqCst)); }
                if FINITE_BURST.load(SeqCst) || CLEAR_ACCOUNTING.load(SeqCst) || END_LIVE_TAIL.load(SeqCst) || STORAGE_STALL.load(SeqCst) { return Ok(Delivered::Finished); }
                // Continue producing event-free frames, as a live camera does in a quiet scene. This keeps the
                // real backend alive until stop; its next timestamp then proves the ordinary stop drain complete.
                std::thread::yield_now();
                let index = ACQUIRED.fetch_add(1, SeqCst);
                let data = [0xE7C0_0019_0000_0000u64, 0].into_iter().flat_map(u64::to_le_bytes).collect();
                self.tail = Some((data, FrameMeta { sequence: index as u32,
                    timestamp_us: 1000 + index as i64 * 240, bytesused: 16, error: false }));
                return Ok(Delivered::Unit);
            }
            let delivered = self.inner.advance(deadline)?;
            if matches!(delivered, Delivered::Unit) { announce(|| { ACQUIRED.fetch_add(1, SeqCst); }); }
            Ok(delivered)
        }
        fn held(&self) -> Option<(&[u8], FrameMeta)> {
            self.tail.as_ref().map(|(data, meta)| (data.as_slice(), *meta)).or_else(|| self.inner.held())
        }
    }
    impl device::Ops for V4l2Device {
        fn restart(&mut self) -> io::Result<()> { self.inner.restart() }
        fn halt(&mut self) { self.inner.halt(); }
        fn cutoff(&mut self, deadline: Instant) -> io::Result<()> {
            let result = self.inner.cutoff(deadline);
            CUTOFF.store(true, SeqCst);
            result
        }
        fn now_us(&mut self) -> i64 { 1000 + ACQUIRED.load(SeqCst).saturating_sub(1) as i64 * 240 }
        fn read(&mut self, reg: u16) -> io::Result<u32> { self.inner.read(reg) }
        fn write(&mut self, reg: u16, value: u32) -> io::Result<()> { self.inner.write(reg, value) }
        fn guarantees(&mut self) -> SourceGuarantees { self.inner.guarantees() }
        fn cleared(&mut self) -> bool { self.inner.cleared() }
    }
    impl Drop for V4l2Device {
        fn drop(&mut self) {
            // Device destruction occurs after the real backend has published its final accounts.
            // The fixture discards those accounts to exercise live::run's post-start error path.
            if let Some(handle) = ACCOUNTS.lock().unwrap().take() {
                let accounts = handle.lock().unwrap().take().expect("backend must publish accounts before device drop");
                REMOVED_FRAMES.store(accounts.acct.frames as usize, SeqCst);
            }
            DROPPED.store(true, SeqCst);
        }
    }
}
