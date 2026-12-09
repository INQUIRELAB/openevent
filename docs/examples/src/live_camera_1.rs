use std::io;
use std::time::{Duration, Instant};
use unievent_backend::harness::{Delivered, Stimulus};
use unievent_backend::Backend;
use unievent_backend_genx320::device::{Bus, DeviceIdentity, Ops};
use unievent_backend_genx320::fake::{cut, FakeDevice, FakeFaults};
use unievent_backend_genx320::{tx, Genx320, Options};
use unievent_capture::{build_ledger, FrameMeta, SourceGuarantees};
use unievent_contract::Record;
use unievent_core::ConfigRef;
use unievent_raw::RawHeader;
use unievent_session::{Builder, Config, Item, Lane, Policy, RecvError, Supervise};

#[path = "support/checked.rs"] mod checked;
#[cfg(feature = "test-seams")]
#[path = "support/frame_steps.rs"] mod frame_steps;

/// The fake device, handing over one frame every `period`, as the sensor does.
struct Paced {
    inner: FakeDevice,
    next: Option<Instant>,
    #[cfg(not(feature = "test-seams"))]
    period: Duration,
    #[cfg(feature = "test-seams")]
    steps: frame_steps::Steps,
    #[cfg(feature = "test-seams")]
    bus_clock: std::sync::Arc<std::sync::atomic::AtomicI64>,
}

impl Stimulus for Paced {
    type Meta = FrameMeta;
    fn advance(&mut self, deadline: Instant) -> io::Result<Delivered> {
        #[cfg(feature = "test-seams")]
        {
            self.steps.next();
            let got = self.inner.advance(deadline)?;
            if let Some((_, meta)) = self.inner.held() { self.bus_clock.store(meta.timestamp_us, std::sync::atomic::Ordering::SeqCst); }
            Ok(got)
        }
        #[cfg(not(feature = "test-seams"))]
        {
        let due = *self.next.get_or_insert_with(Instant::now);
        if due > deadline {
            std::thread::sleep(deadline.saturating_duration_since(Instant::now()));
            return Ok(Delivered::Pending);
        }
        std::thread::sleep(due.saturating_duration_since(Instant::now()));
        let got = self.inner.advance(deadline)?;
        if got == Delivered::Unit {
            self.next = Some(due + self.period);
        }
        Ok(got)
        }
    }
    fn held(&self) -> Option<(&[u8], FrameMeta)> {
        self.inner.held()
    }
}

/// Everything that is not a frame goes straight to the fake device.
impl Ops for Paced {
    fn restart(&mut self) -> io::Result<()> {
        self.next = None;
        #[cfg(feature = "test-seams")]
        {
            self.bus_clock.store(0, std::sync::atomic::Ordering::SeqCst);
            self.steps.pass();
        }
        self.inner.restart()
    }
    fn halt(&mut self) {
        self.inner.halt()
    }
    fn cutoff(&mut self, deadline: Instant) -> io::Result<()> {
        self.inner.cutoff(deadline)
    }
    fn now_us(&mut self) -> i64 {
        self.inner.now_us()
    }
    fn read(&mut self, reg: u16) -> io::Result<u32> {
        self.inner.read(reg)
    }
    fn write(&mut self, reg: u16, value: u32) -> io::Result<()> {
        self.inner.write(reg, value)
    }
    fn guarantees(&mut self) -> SourceGuarantees {
        self.inner.guarantees()
    }
    fn cleared(&mut self) -> bool {
        self.inner.cleared()
    }
    fn identity(&mut self) -> DeviceIdentity {
        self.inner.identity()
    }
    fn bus(&mut self) -> Option<Box<dyn Bus>> {
        #[cfg(feature = "test-seams")]
        { self.inner.bus().map(|bus| Box::new(frame_steps::BusClock::new(bus, self.bus_clock.clone())) as Box<dyn Bus>) }
        #[cfg(not(feature = "test-seams"))]
        { self.inner.bus() }
    }
    fn has_bus(&mut self) -> bool {
        self.inner.has_bus()
    }
}

fn name(r: ConfigRef) -> String {
    match r {
        ConfigRef::Confirmed(t) => format!("Confirmed({})", t.0),
        ConfigRef::Transition(t) => format!("Transition({})", t.0),
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args().nth(1).unwrap_or_else(|| {
        eprintln!("usage: live_camera_1 <genx320.raw>");
        std::process::exit(1);
    });

    // The camera: the file's EVT 2.1 words cut into frames, one every 2 ms. The device leaves after 30 frames
    // (every read then fails ENODEV, as an unplugged camera does) and comes back at the restart.
    let file = std::fs::read(&path)?;
    let header = RawHeader::read(&mut &file[..])?;
    let frames = cut(&file[header.header_bytes as usize..], 5, 128, |_| 4000);
    let device = FakeDevice::new(frames.into(), FakeFaults { vanish_after: Some(30), ..FakeFaults::default() })
        .clearing()
        .declaring(SourceGuarantees { startup_continuous: false, unwritten_zero: true })
        .on_control_thread();
    #[cfg(feature = "test-seams")]
    let steps = frame_steps::Steps::new(true);
    let backend = Genx320::new(Paced { inner: device, next: None,
        #[cfg(not(feature = "test-seams"))] period: Duration::from_millis(2),
        #[cfg(feature = "test-seams")] steps: steps.clone(),
        #[cfg(feature = "test-seams")] bus_clock: std::sync::Arc::new(std::sync::atomic::AtomicI64::new(0)),
    }, Options::default())?;

    // 1. Preflight: what the backend declares is what you can rely on.
    let decl = backend.contract();
    let a = &decl.acquisition;
    println!("sensor:      {}, format {}, {:?}, {:?}", decl.identity.sensor, a.format, a.boundary, a.preservation);
    println!("facilities:  {:?}", decl.configuration.iter().map(|f| f.name).collect::<Vec<_>>());
    println!("counters:    {:?}", decl.observation.counters.iter().map(|c| c.id).collect::<Vec<_>>());
    println!("blind spots: {}", decl.observation.blind_spots.len());

    // 2. Requests. A facility the backend does not declare, or a value it cannot take, is refused before
    // anything is written. An accepted request runs as one transaction when frames flow.
    let control = backend.control();
    println!("request sensor.bias_diff:        {:?}", control.configure("sensor.bias_diff", &[0]));
    println!("request sensor.stc = median:     {:?}", control.configure(tx::STC, b"median"));
    println!("request sensor.stc = stc_cut_trail: {:?}", control.configure(tx::STC, b"stc_cut_trail"));
    println!("request sensor.stc_ms = 20:      {:?}", control.configure(tx::STC_MS, &20u32.to_le_bytes()));

    // 3. A supervised session: a source that fails, goes silent or ends uncertain is restarted.
    let boots = backend.boot_accounts();
    let mut builder = Builder::new(Config::default()).map_err(|e| format!("session: {e:?}"))?;
    checked::freeze(&mut builder);
    #[cfg(feature = "test-seams")]
    let backend = frame_steps::Checked::new(backend, Instant::now(), true);
    let mut supervise = Supervise { backoff: Duration::from_millis(50), max_backoff: Duration::from_millis(400), ..Supervise::default() };
    #[cfg(feature = "test-seams")]
    { supervise.backoff = Duration::ZERO; supervise.max_backoff = Duration::ZERO; }
    builder.supervise(supervise);
    let lane = Lane { credits: 512, control: 64, policy: Policy::Required { fail: false } };
    let sub = builder.subscribe("operator", lane).map_err(|e| format!("lane: {e:?}"))?;
    let session = builder.start(backend);

    let (mut boot, mut last_ref, mut asked_again, mut stopped) = (0u64, String::new(), false, false);
    let ended = loop {
        let d = match sub.recv(Duration::from_millis(100)) {
            Ok(Item::Packet(d)) => d,
            Ok(Item::Lost { first, last, by }) => {
                println!("lost:        seqs {first} to {last}, by {by:?}");
                continue;
            }
            Ok(Item::Skipped { first, last, lost }) => {
                println!("skipped:     seqs {first} to {last}, {lost} of them lost");
                continue;
            }
            Ok(Item::Uncertain { after }) => {
                println!("uncertain:   after seq {after}");
                continue;
            }
            Ok(Item::Ended(why)) => break why,
            Err(RecvError::Timeout) => continue,
            Err(_) => return Err("the lane was closed".into()),
        };
        if d.boot.0 != boot {
            boot = d.boot.0;
            println!("boot {boot}:      first seq {}", d.seq);
        }
        let r = name(d.config);
        if r != last_ref {
            println!("  config:    {r} from seq {}", d.seq);
            last_ref = r;
        }
        match d.packet().record {
            Record::Config(c) => println!("  Config:    {:?}, {:?}, {} effective bytes", c.outcome, c.confidence, c.effective.len()),
            Record::End { tail, .. } => println!("  End:       {tail:?}"),
            // The sensor forgets its registers at a restart: ask again.
            Record::RawPacket(_) if boot == 2 && !asked_again => {
                println!("  request sensor.stc = stc_cut_trail: {:?}", control.configure(tx::STC, b"stc_cut_trail"));
                asked_again = true;
            }
            _ => {}
        }
        #[cfg(feature = "test-seams")]
        if matches!(d.packet().record, Record::RawPacket(_)) { steps.pass(); }
        if boot == 2 && !stopped && matches!(d.config, ConfigRef::Confirmed(_)) {
            session.stop(); // orderly: the source publishes what it acquired, then End
            #[cfg(feature = "test-seams")]
            steps.finish();
            stopped = true;
        }
    };
    println!("lane ended:  {ended:?}");

    let health = session.finish(Duration::from_secs(5)).map_err(|s| format!("session still running: {:?}", s.0))?;
    println!("health:      restarts {}, source lost {}, tail {:?}", health.restarts, health.source_lost, health.tail);
    let boots = boots.lock().map_err(|_| "boot ledgers lock poisoned")?;
    for (id, acc) in &boots.boots {
        let (ledger, _) = build_ledger(&acc.decoder, &acc.acct);
        let lost = ledger.events_lost();
        let source_error = acc.acct.source_error.as_deref().unwrap_or("none");
        println!("boot {} ledger: {} frames, events lost at least {}, upper bound {:?}, source error: {source_error}", id.0, acc.acct.frames, lost.lo(), lost.hi());
    }
    Ok(())
}
