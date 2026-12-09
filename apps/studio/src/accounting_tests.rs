//! Live accounting regressions exercise the real backend -> Session -> live -> JSON path.
use super::*;
use std::io;
use unievent_backend::{Backend, Control, NoControl, Poll};
use unievent_contract::*;
use unievent_core::{BootId, ClockEpochId, ConfigEpochId, ConfigRef, StreamId};

struct Script { seq: u64, raw: Vec<u8>, start: Instant, gap: bool, uncertain: bool, ended: bool, acquisition: unievent_capture::CaptureAccounting, block: Option<Arc<(Mutex<bool>,std::sync::Condvar)>> }
impl Script {
    fn new(gap: bool, uncertain: bool) -> Self {
        // A CD before the first TIME_HIGH is a display decoder anomaly, not source packet loss.
        let words = [1u64, 0x8000_0000_0000_0000, (64u64 << 43) | (64u64 << 32) | 1];
        Self { seq: 0, raw: words.into_iter().flat_map(u64::to_le_bytes).collect(), start: Instant::now(), gap, uncertain, ended: false, acquisition: unievent_capture::CaptureAccounting::default(), block:None }
    }
    fn packet<'a>(&self, record: Record<'a>) -> Packet<'a> {
        Packet { stream: StreamId(1), boot: BootId(1), contract: self.contract().digest(), seq: self.seq,
            clock_epoch: ClockEpochId(1), tick_hz: 1_000_000, ticks: Some((0,0)),
            config: ConfigRef::Transition(ConfigEpochId(0)), coverage: Coverage::Packet,
            evidence: (&[][..]).into(), extensions: Extensions::NONE, record }
    }
}
impl Backend<'static> for Script {
    fn contract(&self) -> BackendContract<'static> {
        BackendContract {
            identity: Identity { stream: StreamId(1), boot: BootId(1), sensor: "accounting fixture", serial: None, versions: &[] },
            acquisition: Acquisition { boundary: Boundary::SensorWords, format: "EVT21", preservation: Preservation::ByteExact, aux: &[] },
            observation: Observation { counters: &[], blind_spots: &["source accounting not supplied"] },
            clock: ClockContract { tick_hz: 1_000_000, epochs: &["start"], lateness: None, host_stamps: None },
            configuration: &[], resources: Resources { max_rate: None, scratch: &[], bus: "test", memory: "bounded", max_packet: 1 << 16 },
            integrity: Integrity { raw: Coverage::Packet, decoded: Coverage::Packet },
        }
    }
    fn control(&self) -> Arc<dyn Control> { Arc::new(NoControl) }
    fn stop(&mut self) {}
    fn restart(&mut self) -> io::Result<()> { Ok(()) }
    fn finished(&self) -> bool { self.ended }
    fn poll(&mut self, deadline: Instant) -> io::Result<Poll<'_>> {
        if self.ended { return Ok(Poll::Ended); }
        if self.seq == 0 { self.seq = 1; return Ok(Poll::Packet(self.packet(Record::Clock { wrap_bits: 34, reason: ClockReason::Declared }))); }
        if self.seq == 1 { self.seq = if self.gap { 3 } else { 2 }; return Ok(Poll::Packet(self.packet(Record::RawPacket(&self.raw)))); }
        if let Some(wait)=&self.block {
            let (released,wake)=&**wait;
            let mut released=lock(released);
            while !*released { released=wake.wait(released).unwrap(); }
        }
        if self.start.elapsed() < Duration::from_millis(650) {
            std::thread::sleep(deadline.saturating_duration_since(Instant::now()).min(Duration::from_millis(2)));
            return Ok(Poll::Pending);
        }
        self.seq += 1; self.ended = true;
        let tail = if self.uncertain { StreamTail::Uncertain(unievent_core::count::Count::at_least(unievent_core::Unit::Events, 0)) } else { StreamTail::Complete };
        Ok(Poll::Packet(self.packet(Record::End { last_committed_seq: self.seq - 1, tail })))
    }
}
fn run_script(name: &str, gap: bool, uncertain: bool) -> Arc<Shared> {
    let dir = crate::test_root().join(format!("studio-accounting-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let sh = Shared::new(dir, true);
    sh.set_source(|s| { s.kind = "live".into(); s.state = "starting".into(); });
    let clips = Clips::new(sh.clone());
    let trig = Arc::new(Mutex::new(crate::trigger::Trigger::new(crate::trigger::TrigCfg::default())));
    let mut backend=Script::new(gap,uncertain);
    if name=="display" {
        for w in [0x8000_0002_0000_0000u64,0x8000_0001_0000_0000,0x2000_0000_0000_0000,(400u64<<43)|1] {backend.raw.extend_from_slice(&w.to_le_bytes());}
    }
    once_backend(&sh, &clips, &trig, &mut Renderer::new(320,320), &mut noise::Bufs::default(), backend, 0, false).unwrap();
    sh
}
#[test]
fn live_unknown_never_claims_nothing_lost() {
    let sh = run_script("unknown", false, false);
    lock(&sh.ledger).replay_label="Clean".into();
    let v = lock(&sh.ledger).json(true);
    let path=sh.data_dir.join("unknown-publication.json");
    std::fs::write(&path, serde_json::to_vec(&v).unwrap()).unwrap();
    assert!(!v.to_string().contains("recordings keep every event the sensor sent") && !v.to_string().contains("The file on disk keeps every event"), "LIVE_FILTER_COPY_MUST_KEEP_ACCOUNTING_SCOPE: {v}");
    assert!(v["state"] == "unknown" && !v["summary"].as_str().unwrap().contains("Nothing lost"), "LIVE_UNKNOWN_MUST_NOT_CLAIM_CLEAN: {v}");
}
#[test]
fn live_source_loss_reaches_terminal_publication() {
    let sh = run_script("source-loss", true, false);
    let v = lock(&sh.ledger).json(true);
    assert!(v["state"] == "lossy" && v["live_accounting"]["health"]["source_lost"].as_u64().unwrap_or(0) > 0, "LIVE_SOURCE_LOSS_MUST_FAIL: {v}");
}
#[test]
fn live_decoder_anomalies_are_explicitly_display_scoped() {
    let sh = run_script("display", false, false);
    let v = lock(&sh.ledger).json(true);
    assert!(v["display_decoder"]["scope"] == "display" && ["before_base","holes","reserved","out_of_range","time_breaks"].iter().all(|k|v["display_decoder"][k].as_u64().unwrap_or(0)>0) && v["source_lost"] == 0, "LIVE_DISPLAY_DIAGNOSTICS_MUST_KEEP_SCOPE: {v}");
}
#[test]
fn live_terminal_unknown_survives_source_shutdown() {
    let sh = run_script("terminal", false, true);
    sh.set_source(|s| s.state = "camera_lost".into());
    let v = lock(&sh.ledger).json(true);
    assert!(v["state"] == "unknown" && v["live_accounting"]["terminal"] == true && v["live_accounting"]["health"]["tail"].as_str().unwrap_or("").contains("Uncertain"), "LIVE_TERMINAL_UNKNOWN_MUST_SURVIVE: {v}");
}


fn sdk_accounts(source: &Script) -> unievent_backend_genx320::Accounts {
    unievent_backend_genx320::Accounts { decoder: unievent_evt::Evt21Decoder::new(), acct: source.acquisition.clone() }
}
fn sdk_loss_accounts(source: &Script) -> unievent_backend_genx320::Accounts {
    let mut a = sdk_accounts(source);
    a.acct.injected_frames = 1;
    a.acct.injected_events = 7;
    a
}
#[test]
fn live_authoritative_sdk_loss_and_clean_prefix_are_published() {
    for (name, snapshot, expected) in [
        ("sdk-loss", sdk_loss_accounts as fn(&Script)->_, "lossy"),
        ("sdk-clean", sdk_accounts as fn(&Script)->_, "clean"),
        ("sdk-declared",sdk_declared_accounts as fn(&Script)->_,"unknown"),
    ] {
        let sh = Shared::new(crate::test_root().join(format!("studio-accounting-{name}-{}",std::process::id())), true);
        sh.set_source(|s| {s.kind="live".into(); s.state="starting".into();});
        let clips = Clips::new(sh.clone());
        let trig = Arc::new(Mutex::new(crate::trigger::Trigger::new(crate::trigger::TrigCfg::default())));
        once_accounted_backend(&sh,&clips,&trig,&mut Renderer::new(320,320),&mut noise::Bufs::default(),Script::new(false,false),0,false,Some(snapshot)).unwrap();
        let v=lock(&sh.ledger).json(true);
        assert!(!v.to_string().contains("recordings keep every event the sensor sent") && !v.to_string().contains("every event the camera sent was received"), "LIVE_SOURCE_VERDICT_COPY_MUST_KEEP_ACCOUNTING_SCOPE: {v}");
        assert_eq!(v["state"], expected, "LIVE_SDK_VERDICT_MUST_BE_AUTHORITATIVE: {v}");
        assert!(v["live_accounting"]["source_available"] == true && v["live_accounting"]["source_ledger"].is_object() && v["live_accounting"]["source_acquisition"].as_u64().is_some(), "LIVE_SDK_LEDGER_MUST_REACH_PUBLICATION: {v}");
        assert!(v["live_accounting"]["terminal"] == true && v["live_accounting"]["coverage_valid"] == true && v["live_accounting"]["record_clean"] == true, "LIVE_CLEAN_REQUIRES_SOURCE_AND_RECORD_COVERAGE: {v}");
        if expected == "lossy" { assert_eq!(v["events_lost"],7,"LIVE_SDK_EVENT_BOUND_MUST_BE_PRESERVED: {v}"); }
        else if expected=="clean" { assert_eq!(v["events_lost_hi"],0,"LIVE_EXACT_ZERO_MUST_REQUIRE_SDK_PROOF: {v}"); }
        else { assert!(v["events_lost_hi"]==0 && v["live_accounting"]["source_clean"]==false && v["live_accounting"]["clean_except_declared"]==true && v["live_accounting"]["declared"]==true && v["live_accounting"]["source_declarations"].as_array().is_some_and(|a|a.len()==1),"LIVE_DECLARED_UNKNOWN_MUST_KEEP_SCOPED_PROOF: {v}"); }
    }
}

#[test]
fn live_record_failure_reaches_the_same_authoritative_publisher() {
    use unievent_session::{Builder, Config, Item, Recorder, Reason};
    struct FailedRecorder;
    impl Recorder for FailedRecorder {
        fn packet(&mut self,_seq:u64,_wire:&[u8],_arrived:Instant)->io::Result<()> {Err(io::Error::other("injected record write failure"))}
        fn lost(&mut self,_first:u64,_last:u64,_by:unievent_session::LostBy)->io::Result<()> {Ok(())}
        fn uncertain(&mut self,_after:u64)->io::Result<()> {Ok(())}
        fn close(&mut self,_why:&Reason)->io::Result<()> {Ok(())}
    }
    let sh=Shared::new(crate::test_root().join(format!("studio-accounting-record-fail-{}",std::process::id())),true);
    sh.begin_camera_generation(1);
    sh.set_source(|s|{s.kind="live".into();s.state="streaming".into();});
    let source=Arc::new(Mutex::new(None));
    let b=AccountingBackend {usb:None,inner:Script::new(false,false),snapshot:Some(sdk_accounts),latest:source.clone(),sh:sh.clone(),generation:1,next:Instant::now(),last_seq:0,end:None,withheld:Default::default(),unnoted:0,acquired:0,net:None};
    let mut builder=Builder::new(Config {slots:SLOTS,slot_bytes:1<<16,max_bytes:1<<16,..Config::default()}).unwrap();
    let view=builder.subscribe("view",VIEW_LANE).unwrap();
    builder.record("record",RECORD_LANE,Box::new(FailedRecorder)).unwrap();
    let session=builder.start(b);
    loop {if matches!(view.recv(Duration::from_secs(2)).unwrap(),Item::Ended(_)){break;}}
    let h=session.finish(Duration::from_secs(3)).unwrap();
    publish_accounting(&sh,1,&source,&h,true,None);
    let v=lock(&sh.ledger).json(true);
    assert!(v["state"] == "lossy" && v["rec_unwritten"].as_u64().unwrap_or(0)>0 && v["live_accounting"]["health"]["branches"][0]["failed"]=="injected record write failure", "LIVE_RECORD_FAILURE_MUST_FAIL: {v}");
}

#[test]
fn live_generation_history_preserves_unknown_and_ignores_old_progress() {
    let sh=run_script("generation",false,true);
    sh.begin_camera_generation(2);
    sh.note_camera_packets(1, 1);
    sh.note_camera_events(1,99);
    publish_accounting(&sh,1,&Arc::new(Mutex::new(None)),&unievent_session::Health::default(),true,None);
    let v=lock(&sh.ledger).json(true);
    assert!(v["live_accounting"].is_null() && v["live_history"][0]["generation"]==1 && v["live_history"][0]["terminal"]==true && v["live_history"][0]["state"]=="unknown" && v["live_unverified_generations"]==1, "LIVE_GENERATION_HISTORY_MUST_KEEP_UNKNOWN: {v}");
    assert!(sh.camera_packets.load(Relaxed)==0 && sh.camera_events.load(Relaxed)==0 && sh.camera_last_packet_mono_us.load(Relaxed)==0 && sh.camera_last_event_mono_us.load(Relaxed)==0, "LIVE_OLD_GENERATION_MUST_NOT_ADVANCE_READINESS");
    sh.note_camera_packets(2, 1);
    sh.note_camera_events(2,0);
    assert!(sh.camera_packets.load(Relaxed)==1 && sh.camera_events.load(Relaxed)==0 && sh.camera_last_event_mono_us.load(Relaxed)==0, "LIVE_PACKETS_ALONE_MUST_NOT_COUNT_AS_EVENTS");
}

#[test]
fn live_history_is_bounded_without_erasing_older_verdicts() {
    let sh=Shared::new(crate::test_root().join(format!("studio-accounting-history-{}",std::process::id())),true);
    sh.begin_camera_generation(1);
    for gen in 1..70 {
        lock(&sh.ledger).live_accounting=Some(serde_json::json!({"generation":gen,"terminal":true,"state":if gen%2==0 {"unknown"}else{"lossy"}}));
        sh.begin_camera_generation(gen+1);
    }
    let l=lock(&sh.ledger);
    assert!(l.live_history.len()==64 && l.live_history_dropped==5 && l.live_unverified_generations==34 && l.live_lossy_generations==35, "LIVE_HISTORY_RETENTION_MUST_PRESERVE_VERDICTS");
}


#[test]
fn live_finish_timeout_preserves_snapshot_error_and_unknown() {
    let sh=Shared::new(crate::test_root().join(format!("studio-accounting-finish-timeout-{}",std::process::id())),true);
    sh.set_source(|s|{s.kind="live".into();s.state="starting".into();});
    let clips=Clips::new(sh.clone());
    let trig=Arc::new(Mutex::new(crate::trigger::Trigger::new(crate::trigger::TrigCfg::default())));
    let barrier=Arc::new((Mutex::new(false),std::sync::Condvar::new()));
    let mut backend=Script::new(false,false);
    backend.block=Some(barrier.clone());
    let stopper=sh.clone();
    let stop=std::thread::spawn(move||{
        let until=Instant::now()+Duration::from_secs(2);
        while stopper.camera_packets.load(Relaxed)==0 && Instant::now()<until {std::thread::sleep(Duration::from_millis(1));}
        stopper.camera_stop.store(true,std::sync::atomic::Ordering::Release);
    });
    once_accounted_backend(&sh,&clips,&trig,&mut Renderer::new(320,320),&mut noise::Bufs::default(),backend,0,false,Some(sdk_accounts)).unwrap();
    stop.join().unwrap();
    {let(released,wake)=&*barrier;*lock(released)=true;wake.notify_all();}
    let v=lock(&sh.ledger).json(true);
    assert!(v["state"]=="unknown" && v["live_accounting"]["terminal"]==true && v["live_accounting"]["source_available"]==true && v["events_lost_hi"].is_null() && v["live_accounting"]["finish_error"].as_str().unwrap_or("").contains("did not finish"), "LIVE_FINISH_ERROR_MUST_RETAIN_SDK_AND_UNCERTAINTY: {v}");
}

#[test]
#[ignore = "requires Node; run with the Studio browser suites"]
fn live_browser_preserves_scoped_accounting_publication() {
    let sh=run_script("browser",false,false);
    let v=lock(&sh.ledger).json(true);
    let path=sh.data_dir.join("browser-publication.json");
    std::fs::write(&path,serde_json::to_vec(&v).unwrap()).unwrap();
    let web=std::process::Command::new("node").arg(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/accounting_web.js")).arg(path).output().expect("live publication browser test needs Node");
    assert!(web.status.success(), "LIVE_BROWSER_MUST_KEEP_LEDGER_SCOPE: {}{}",String::from_utf8_lossy(&web.stdout),String::from_utf8_lossy(&web.stderr));
}


#[test]
fn live_clean_guards_require_complete_source_and_record_evidence() {
    use unievent_session::{Builder,Config,Item,Tail};
    let sh=Shared::new(crate::test_root().join(format!("studio-accounting-guards-{}",std::process::id())),true);
    sh.begin_camera_generation(1);
    sh.set_source(|s|{s.kind="live".into();s.state="streaming".into();});
    let source=Arc::new(Mutex::new(None));
    let backend=AccountingBackend {usb:None,inner:Script::new(false,false),snapshot:Some(sdk_accounts),latest:source.clone(),sh:sh.clone(),generation:1,next:Instant::now(),last_seq:0,end:None,withheld:Default::default(),unnoted:0,acquired:0,net:None};
    let mut b=Builder::new(Config {slots:SLOTS,slot_bytes:1<<16,max_bytes:1<<16,..Config::default()}).unwrap();
    let view=b.subscribe("view",VIEW_LANE).unwrap();
    b.record("record",RECORD_LANE,Box::new(crate::ring::RingRecorder {ring:sh.ring.clone(),gen:1,t0:sh.t0})).unwrap();
    let session=b.start(backend);
    loop {if matches!(view.recv(Duration::from_secs(2)).unwrap(),Item::Ended(_)){break;}}
    let baseline=session.finish(Duration::from_secs(3)).unwrap();
    publish_accounting(&sh,1,&source,&baseline,true,None);
    assert_eq!(lock(&sh.ledger).json(true)["state"],"clean","real complete acquisition is the positive control");
    for case in ["source_lost","starved","oversize","bytes_missing","overlaps","source_tail","stored_tail","record_unwritten","record_failed","record_lost","record_tail","record_pending","record_missing","lane_missing","finish_error","snapshot_not_final","snapshot_empty","snapshot_future"] {
        let mut h=baseline.clone();
        let mut error=None;
        match case {
            "source_lost"=>h.source_lost=1,"starved"=>h.starved=1,"oversize"=>h.oversize=1,
            "bytes_missing"=>h.bytes_missing=1,"overlaps"=>h.overlaps=1,
            "source_tail"=>h.tail=Tail::Uncertain {last_committed:2},
            "stored_tail"=>h.stored=Tail::Uncertain {last_committed:2},
            "record_unwritten"=>h.branches[0].unwritten=1,
            "record_failed"=>h.branches[0].failed=Some("failure".into()),
            "record_lost"=>h.lanes.iter_mut().find(|l|l.name=="record").unwrap().lost=1,
            "record_tail"=>h.lanes.iter_mut().find(|l|l.name=="record").unwrap().tail=Tail::Uncertain {last_committed:2},
            "record_pending"=>h.branches[0].written=0,
            "record_missing"=>h.branches.clear(),"lane_missing"=>h.lanes.retain(|l|l.name!="record"),
            "finish_error"=>error=Some("finish failed".into()),
            _=>{}
        }
        {let mut a=lock(&source);let a=a.as_mut().unwrap();a.last_seq=if case=="snapshot_empty" {0}else if case=="snapshot_future"{h.last_seq+1}else{baseline.last_seq};a.final_snapshot=case!="snapshot_not_final";}
        publish_accounting(&sh,1,&source,&h,true,error);
        let v=lock(&sh.ledger).json(true);
        let known_loss=matches!(case,"source_lost"|"starved"|"oversize"|"bytes_missing"|"overlaps"|"record_unwritten"|"record_failed"|"record_lost");
        let record_case=case.starts_with("record_") || case=="lane_missing";
        let coverage_case=!record_case;
        assert!(v["state"]==if known_loss {"lossy"}else{"unknown"} && v["events_lost_hi"].is_null() && (!record_case || v["live_accounting"]["record_clean"]==false) && (!coverage_case || v["live_accounting"]["coverage_valid"]==false),"LIVE_CLEAN_GUARDS_REQUIRED: {case}: {v}");
    }
}


#[test]
fn live_genx320_snapshot_contains_actual_capture_and_decoder_ledger() {
    use unievent_backend_genx320::{Genx320,Options};
    use unievent_backend_genx320::fake::{FakeDevice,FakeFaults};
    let frames:Vec<_>=(0..12u32).map(|k| {
        let mut bytes=Vec::new();
        for w in [0x8000_0000_0000_0000u64|((k as u64)<<32),1,0x2000_0000_0000_0000,0xe000_0019_0000_0000,0,0] {bytes.extend_from_slice(&w.to_le_bytes());}
        let meta=unievent_capture::FrameMeta {sequence:k,timestamp_us:k as i64*64,error:false,bytesused:bytes.len() as u32};
        (bytes,meta)
    }).collect();
    let device=FakeDevice::new(frames.into(),FakeFaults {lose:Some(1),..FakeFaults::default()});
    let backend=Genx320::new(device,Options::default()).unwrap();
    let acquisition=backend.snapshot_accounts().acct.acquisition.get();
    let sh=Shared::new(crate::test_root().join(format!("studio-accounting-sdk-real-{}",std::process::id())),true);
    sh.set_source(|s|{s.kind="live".into();s.state="starting".into();});
    let clips=Clips::new(sh.clone());
    let trig=Arc::new(Mutex::new(crate::trigger::Trigger::new(crate::trigger::TrigCfg::default())));
    once_accounted_backend(&sh,&clips,&trig,&mut Renderer::new(320,320),&mut noise::Bufs::default(),backend,0,false,Some(Genx320::snapshot_accounts)).unwrap();
    let v=lock(&sh.ledger).json(true);
    let records=v["live_accounting"]["source_ledger"]["records"].as_array().map(Vec::as_slice).unwrap_or(&[]);
    assert!(v["state"]=="lossy" && v["live_accounting"]["source_acquisition"]==acquisition && records.iter().any(|r|r["cause"]=="SequenceGap" && r["frames"]==1) && records.iter().any(|r|r["cause"]=="ReservedWord"),"LIVE_REAL_SDK_CAPTURE_AND_DECODER_MUST_REACH_PUBLICATION: {v}");
}

fn sdk_declared_accounts(source:&Script)->unievent_backend_genx320::Accounts {
    let mut a=sdk_accounts(source);
    a.acct.declare_startup_gap=true;
    for k in 0..12u32 {a.acct.on_frame(&unievent_capture::FrameMeta {sequence:k,timestamp_us:k as i64*64,..Default::default()},0);}
    a
}


#[test]
fn camera_unavailable_worker_obeys_the_real_shutdown_flag() {
    for already_stopping in [true,false] {
        let sh=Shared::new(crate::test_root().join(format!("studio-accounting-unavailable-{}-{already_stopping}",std::process::id())),true);
        sh.camera_stop.store(already_stopping,std::sync::atomic::Ordering::Release);
        let worker=sh.clone();
        let (done,receive)=std::sync::mpsc::channel();
        let join=std::thread::spawn(move||{wait_without_camera(&worker);let _=done.send(());});
        if !already_stopping {std::thread::sleep(Duration::from_millis(20));sh.camera_stop.store(true,std::sync::atomic::Ordering::Release);}
        assert!(receive.recv_timeout(Duration::from_millis(500)).is_ok(),"CAMERA_UNAVAILABLE_WORKER_MUST_JOIN_ON_STOP: already_stopping={already_stopping}");
        join.join().unwrap();
    }
}

#[test]
fn live_restart_keeps_earlier_generation_loss() {
    let sh=run_script("restart",true,false);
    let first=lock(&sh.ledger).json(true);
    let (lost,written)=(first["source_lost"].as_u64().unwrap_or(0),first["rec_written"].as_u64().unwrap_or(0));
    assert!(first["state"]=="lossy" && lost>0 && written>0,"generation 1 loses packets: {first}");
    let clips=Clips::new(sh.clone());
    let trig=Arc::new(Mutex::new(crate::trigger::Trigger::new(crate::trigger::TrigCfg::default())));
    once_accounted_backend(&sh,&clips,&trig,&mut Renderer::new(320,320),&mut noise::Bufs::default(),Script::new(false,false),1,false,Some(sdk_accounts)).unwrap();
    let v=lock(&sh.ledger).json(true);
    assert!(v["live_accounting"]["generation"]==2 && v["live_accounting"]["state"]=="clean","generation 2 streams cleanly: {v}");
    assert!(v["state"]=="lossy" && v["source_lost"]==lost && v["rec_written"].as_u64().unwrap_or(0)>written && v["events_lost_hi"].is_null(),"LIVE_RESTART_MUST_KEEP_EARLIER_LOSS: {v}");
}

#[test]
fn live_stop_during_retry_never_reopens_the_camera() {
    let sh=Shared::new(crate::test_root().join(format!("studio-accounting-retry-stop-{}",std::process::id())),true);
    let (worker,clips)=(sh.clone(),Clips::new(sh.clone()));
    let trig=Arc::new(Mutex::new(crate::trigger::Trigger::new(crate::trigger::TrigCfg::default())));
    let (done,finished)=std::sync::mpsc::channel();
    std::thread::spawn(move||{run(worker,clips,trig,"replay:/nonexistent/studio-retry-stop.raw".into(),4);let _=done.send(());});
    let until=Instant::now()+Duration::from_secs(5);
    while lock(&sh.source).state!="camera_missing" && Instant::now()<until {std::thread::sleep(Duration::from_millis(5));}
    assert_eq!(lock(&sh.source).state,"camera_missing","the first open fails and Studio waits to retry");
    sh.camera_stop.store(true,std::sync::atomic::Ordering::Release);
    let stopped=Instant::now();
    assert!(finished.recv_timeout(Duration::from_secs(4)).is_ok(),"live thread did not end");
    assert!(stopped.elapsed()<Duration::from_millis(500) && sh.camera_generation.load(Relaxed)==1,"LIVE_STOP_DURING_RETRY_MUST_NOT_REOPEN: generation {} after {:?}",sh.camera_generation.load(Relaxed),stopped.elapsed());
}

struct StopAfter<B> { inner: B, packets: u64, at: u64 }
impl<B: Backend<'static>> Backend<'static> for StopAfter<B> {
    fn contract(&self) -> BackendContract<'static> { self.inner.contract() }
    fn control(&self) -> Arc<dyn Control> { self.inner.control() }
    fn stop(&mut self) { self.inner.stop() }
    fn restart(&mut self) -> io::Result<()> { self.inner.restart() }
    fn finished(&self) -> bool { self.inner.finished() }
    fn poll(&mut self, deadline: Instant) -> io::Result<Poll<'_>> {
        if self.packets == self.at { self.inner.stop(); }
        let r = self.inner.poll(deadline);
        if let Ok(Poll::Packet(p)) = &r { if matches!(p.record, Record::RawPacket(_)) { self.packets += 1; } }
        r
    }
}

fn stopped_genx320(unproven: bool) -> serde_json::Value {
    use unievent_backend_genx320::{Genx320,Options};
    use unievent_backend_genx320::fake::{FakeDevice,FakeFaults};
    use unievent_session::{Builder,Config,Item};
    type Stopped = StopAfter<Genx320<FakeDevice>>;
    let frames:Vec<_>=(0..32u32).map(|k| {
        let words=[0x8000_0000_0000_0000u64|((k as u64+1)<<32),0x0000_0001_0000_0001,0xE7C0_0019_0000_0000,0,0,0];
        let bytes:Vec<u8>=words.iter().take(if k%3==0 {6} else {4}).flat_map(|w| w.to_le_bytes()).collect();
        (bytes.clone(),unievent_capture::FrameMeta {sequence:k,timestamp_us:1000+k as i64*240,error:false,bytesused:bytes.len() as u32})
    }).collect();
    let queued=frames.len() as u64;
    let device=FakeDevice::new(frames.into(),FakeFaults::default()).clearing().declaring(unievent_capture::SourceGuarantees {startup_continuous:false,unwritten_zero:true});
    let inner=StopAfter {inner:Genx320::new(device,Options::default()).unwrap(),packets:0,at:queued/2};
    let snapshot:fn(&Stopped)->unievent_backend_genx320::Accounts=if unproven {|b| {let mut a=b.inner.snapshot_accounts(); a.acct.unproven_withheld_bytes=Some(8); a}} else {|b| b.inner.snapshot_accounts()};
    let sh=Shared::new(crate::test_root().join(format!("studio-accounting-stop-{unproven}-{}",std::process::id())),true);
    sh.begin_camera_generation(1);
    sh.set_source(|s|{s.kind="live".into();s.state="streaming".into();});
    let source=Arc::new(Mutex::new(None));
    let backend=AccountingBackend {usb:None,inner,snapshot:Some(snapshot),latest:source.clone(),sh:sh.clone(),generation:1,next:Instant::now(),last_seq:0,end:None,withheld:Default::default(),unnoted:0,acquired:0,net:None};
    let mut b=Builder::new(Config {slots:SLOTS,slot_bytes:1<<16,max_bytes:1<<16,..Config::default()}).unwrap();
    let view=b.subscribe("view",VIEW_LANE).unwrap();
    b.record("record",RECORD_LANE,Box::new(crate::ring::RingRecorder {ring:sh.ring.clone(),gen:1,t0:sh.t0})).unwrap();
    let session=b.start(backend);
    loop {if matches!(view.recv(Duration::from_secs(5)).unwrap(),Item::Ended(_)){break;}}
    let h=session.finish(Duration::from_secs(5)).unwrap();
    assert!(h.admitted < 2*queued, "STOP_MUST_LEAVE_QUEUED_FRAMES: the source ran out before the stop: {h:?}");
    publish_accounting(&sh,1,&source,&h,true,None);
    let v=lock(&sh.ledger).json(true);
    v["live_accounting"].clone()
}

#[test]
fn live_declared_stop_with_queued_frames_ends_proven() {
    let a=stopped_genx320(false);
    let records=a["source_ledger"]["records"].as_array().cloned().unwrap_or_default();
    assert!(a["terminal"]==true && a["stopping_tail_proven"]==true && a["coverage_valid"]==true && a["record_clean"]==true && a["declared"]==true
        && records.iter().any(|r| r["cause"]=="VerifiedEmptyTail" && r["events"]==0) && !records.iter().any(|r| r["cause"]=="MarkerUnresolved")
        && records.iter().all(|r| matches!(r["cause"].as_str(),Some("VerifiedEmptyTail"|"DeclaredStartupGap"))),
        "STOP_TAIL_PROVEN_EVERY_EVENT_COUNTED: {a}");
    let a=stopped_genx320(true);
    assert!(a["stopping_tail_proven"]==false && a["coverage_valid"]==false && a["record_clean"]==false && a["clean_except_declared"]==false, "STOP_TAIL_UNPROVEN_NEVER_CLEAN: {a}");
}

struct Receiver { start: Instant, arrived: u64, seq: u32, filled: std::collections::VecDeque<(u64, u32, i64)>, held: Option<(Vec<u8>, unievent_capture::FrameMeta)>, drop: std::ops::Range<u64> }
const PERIOD_US: u64 = 4_000;
const RECEIVER_BUFFERS: usize = 32;
impl Receiver {
    fn new(drop: std::ops::Range<u64>) -> Self { Self { start: Instant::now(), arrived: 0, seq: 0, filled: Default::default(), held: None, drop } }
    fn frame(k: u64) -> Vec<u8> {
        let mut out: Vec<u64> = Vec::new();
        for (i, u) in ((k * PERIOD_US).div_ceil(64)..((k + 1) * PERIOD_US).div_ceil(64)).enumerate() {
            out.push(0x8000_0000_0000_0000 | (u << 32));
            if i == 0 { out.push(0x0000_0001_0000_0001); }
        }
        out.push(0xE7C0_0019_0000_0000);
        out.into_iter().flat_map(u64::to_le_bytes).collect()
    }
}
impl unievent_backend::harness::Stimulus for Receiver {
    type Meta = unievent_capture::FrameMeta;
    fn advance(&mut self, deadline: Instant) -> io::Result<unievent_backend::harness::Delivered> {
        use unievent_backend::harness::Delivered;
        self.held = None;
        loop {
            let due = self.start.elapsed().as_micros() as u64 / PERIOD_US;
            while self.arrived <= due {
                let k = self.arrived;
                self.arrived += 1;
                if !self.drop.contains(&k) && self.filled.len() < RECEIVER_BUFFERS - 1 {
                    self.filled.push_back((k, self.seq, (k * PERIOD_US) as i64));
                    self.seq += 1;
                }
            }
            if let Some((k, sequence, timestamp_us)) = self.filled.pop_front() {
                let bytes = Self::frame(k);
                let meta = unievent_capture::FrameMeta { sequence, timestamp_us, error: false, bytesused: bytes.len() as u32 };
                self.held = Some((bytes, meta));
                return Ok(Delivered::Unit);
            }
            let next = self.start + Duration::from_micros(self.arrived * PERIOD_US);
            if next >= deadline {
                std::thread::sleep(deadline.saturating_duration_since(Instant::now()));
                return Ok(Delivered::Pending);
            }
            std::thread::sleep(next.saturating_duration_since(Instant::now()));
        }
    }
    fn held(&self) -> Option<(&[u8], unievent_capture::FrameMeta)> { self.held.as_ref().map(|(b, m)| (&b[..], *m)) }
}
impl unievent_backend_genx320::device::Ops for Receiver {
    fn restart(&mut self) -> io::Result<()> { *self = Self::new(self.drop.clone()); Ok(()) }
    fn halt(&mut self) {}
    fn now_us(&mut self) -> i64 { self.start.elapsed().as_micros() as i64 }
    fn read(&mut self, _reg: u16) -> io::Result<u32> { Ok(0) }
    fn write(&mut self, _reg: u16, _value: u32) -> io::Result<()> { Ok(()) }
}

fn receiver_run(name: &str, drop: std::ops::Range<u64>, hold: impl FnOnce(&Shared) + Send + 'static) -> serde_json::Value {
    use unievent_backend_genx320::{Genx320, Options};
    let sh = Shared::new(crate::test_root().join(format!("studio-accounting-receiver-{name}-{}", std::process::id())), true);
    sh.set_source(|s| { s.kind = "live".into(); s.state = "starting".into(); });
    let clips = Clips::new(sh.clone());
    let trig = Arc::new(Mutex::new(crate::trigger::Trigger::new(crate::trigger::TrigCfg::default())));
    let backend = Genx320::new(Receiver::new(drop), Options::default()).unwrap();
    let stopper = sh.clone();
    let stop = std::thread::spawn(move || {
        let until = Instant::now() + Duration::from_secs(5);
        while stopper.camera_packets.load(Relaxed) < 50 && Instant::now() < until { std::thread::sleep(Duration::from_millis(5)); }
        hold(&stopper);
        std::thread::sleep(Duration::from_millis(500));
        stopper.camera_stop.store(true, std::sync::atomic::Ordering::Release);
    });
    once_accounted_backend(&sh, &clips, &trig, &mut Renderer::new(320, 320), &mut noise::Bufs::default(), backend, 0, false, Some(Genx320::snapshot_accounts)).unwrap();
    stop.join().unwrap();
    let v = lock(&sh.ledger).json(true);
    v
}

fn ledger_frames(v: &serde_json::Value, cause: &str) -> u64 {
    v["live_accounting"]["source_ledger"]["records"].as_array().map_or(0, |r| r.iter().filter(|r| r["cause"] == cause).map(|r| r["frames"].as_u64().unwrap_or(0)).sum())
}

#[test]
fn live_capture_returns_buffers_while_a_shared_lock_holder_stalls() {
    let mut failed = Vec::new();
    for stall in [Duration::from_millis(500), Duration::from_secs(5), Duration::from_secs(20)] {
        let v = receiver_run(&format!("stall-{}", stall.as_millis()), 0..0, move |sh| {
            let held = lock(&sh.source);
            std::thread::sleep(stall);
            drop(held);
        });
        let (frame_gap, sequence_gap, coverage) = (ledger_frames(&v, "FrameGap"), ledger_frames(&v, "SequenceGap"), ledger_frames(&v, "CoverageGap"));
        let (packets, lanes) = (v["live_accounting"]["last_seq"].as_u64().unwrap_or(0), &v["live_accounting"]["health"]["lanes"]);
        let line = format!("stall {stall:?}: FrameGap {frame_gap} frames, SequenceGap {sequence_gap} frames, CoverageGap {coverage} boundaries, {packets} packets, lanes {lanes}");
        eprintln!("{line}");
        if !(frame_gap == 0 && sequence_gap == 0 && coverage == 0 && packets as u128 > stall.as_millis() * 1000 / PERIOD_US as u128 / 2) {
            failed.push(line);
        }
    }
    assert!(failed.is_empty(), "STORAGE_STALL_MUST_NOT_DROP_CAMERA_FRAMES: {failed:#?}");
}

#[test]
fn live_capture_never_waits_for_the_accounting_reader() {
    let sh = Shared::new(crate::test_root().join(format!("studio-accounting-reader-{}", std::process::id())), true);
    sh.begin_camera_generation(1);
    let source: Arc<Mutex<Option<SourceSnapshot>>> = Arc::new(Mutex::new(None));
    let mut b = AccountingBackend {usb:None, inner: Script::new(false, false), snapshot: Some(sdk_accounts), latest: source.clone(), sh: sh.clone(), generation: 1, next: Instant::now(), last_seq: 0, end: None, withheld: Default::default(), unnoted: 0, acquired: 0, net: None };
    let (reader, held) = (source.clone(), Arc::new(std::sync::Barrier::new(2)));
    let h = held.clone();
    let t = std::thread::spawn(move || { let g = lock(&reader); h.wait(); std::thread::sleep(Duration::from_secs(2)); drop(g); });
    held.wait();
    let at = Instant::now();
    let _ = b.poll(Instant::now() + Duration::from_millis(5));
    let waited = at.elapsed();
    t.join().unwrap();
    assert!(waited < Duration::from_millis(500), "CAPTURE_MUST_NOT_WAIT_FOR_THE_ACCOUNTING_READER: poll waited {waited:?}");
}

#[test]
fn live_meters_count_every_ledger_loss_record() {
    let v = receiver_run("meters", 300..310, |_| std::thread::sleep(Duration::from_millis(1500)));
    let (frame_gap, sequence_gap, coverage) = (ledger_frames(&v, "FrameGap"), ledger_frames(&v, "SequenceGap"), ledger_frames(&v, "CoverageGap"));
    assert!(frame_gap == 10, "the planted drop is in the ledger: {}", v["live_accounting"]["source_ledger"]);
    assert!(v["lost_frames"].as_u64() == Some(frame_gap + sequence_gap) && v["coverage_gaps"].as_u64() == Some(coverage) && v["last_loss_utc"].is_string() && v["state"] == "lossy",
        "LIVE_METERS_MUST_COUNT_EVERY_LEDGER_LOSS: lost_frames {} coverage_gaps {} last_loss_utc {} for FrameGap {frame_gap} SequenceGap {sequence_gap} CoverageGap {coverage}", v["lost_frames"], v["coverage_gaps"], v["last_loss_utc"]);
}

#[test]
fn network_source_ends_normally_and_its_gaps_reach_the_source_ledger() {
    use unievent_backend_net::send::{send, Block, SendOptions};
    let port = std::net::UdpSocket::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
    let dir = crate::test_root().join(format!("studio-net-ledger-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let sh = Shared::new(dir, true);
    let clips = Clips::new(sh.clone());
    let trig = Arc::new(Mutex::new(crate::trigger::Trigger::new(crate::trigger::TrigCfg::default())));
    let dev = format!("udp://127.0.0.1:{port}");
    let worker = {
        let (sh, clips, trig, dev) = (sh.clone(), clips.clone(), trig.clone(), dev.clone());
        std::thread::spawn(move || run(sh, clips, trig, dev, 4))
    };
    std::thread::sleep(Duration::from_millis(500));
    let block = Block::synthetic(400_000, 4096 * 16, 5).unwrap();
    let to = format!("127.0.0.1:{port}").parse().unwrap();
    let sent = send(&block, &SendOptions { to, transport: unievent_backend_net::Transport::Udp, rate: 20_000_000.0, secs: 60.0, looped: false, queue: 1 << 16, drop_seqs: (2, 5) }).unwrap();
    let until = Instant::now() + Duration::from_secs(20);
    let mut ended = None;
    while Instant::now() < until && ended.is_none() {
        if lock(&sh.source).state == "ended" {
            ended = Some((lock(&sh.ledger).json(true), sh.source_events.load(Relaxed)));
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    let state = lock(&sh.source).state.clone();
    sh.camera_stop.store(true, std::sync::atomic::Ordering::Release);
    worker.join().unwrap();
    assert!(ended.is_some(), "STUDIO_NETWORK_END_IS_NORMAL: state {state}");
    let (v, acquired) = ended.unwrap();
    let rec = &v["live_accounting"]["source_ledger"]["records"][0];
    assert!(rec["cause"] == "SequenceGap" && rec["events"] == sent.dropped_events && rec["events_kind"] == "exact" && rec["packets"] == 3, "STUDIO_NETWORK_SOURCE_LEDGER: {v}");
    assert_eq!(v["state"], "lossy", "{v}");
    assert_eq!(v["lost_frames"], 3, "STUDIO_NETWORK_GAPS_REACH_THE_METERS: {v}");
    assert_eq!(acquired + sent.dropped_events, sent.events, "STUDIO_ACQUIRED_EVENTS");
    let scope = &v["live_accounting"]["network_scope"];
    assert!(scope["witness"].as_str().is_some_and(|w| w.contains("numbering")) && scope["not_observed"].as_array().is_some_and(|a| a.iter().any(|s| s == "losses before the sender framed the events"))
        && scope["ledger"]["records"][0]["cause"] == "Unknown" && scope["declared"] == true && scope["ledger_state"] == "lossy, declared", "STUDIO_NETWORK_SCOPE_IS_NAMED: {v}");
}

#[test]
fn network_accounting_never_waits_for_the_accounting_reader() {
    let sh = Shared::new(crate::test_root().join(format!("studio-net-held-{}", std::process::id())), true);
    let latest = Arc::new(Mutex::new(None));
    let mut b = AccountingBackend {usb:None, inner: Script::new(false, false), snapshot: None, latest: latest.clone(), sh: sh.clone(), generation: 1, next: Instant::now(), last_seq: 0, end: None, withheld: Default::default(), unnoted: 0, acquired: 0, net: Some(NetAccounts::default()) };
    let held = Arc::new(std::sync::Barrier::new(2));
    let (reader, h) = (latest.clone(), held.clone());
    let t = std::thread::spawn(move || { let g = lock(&reader); h.wait(); std::thread::sleep(Duration::from_secs(2)); drop(g); });
    held.wait();
    let start = Instant::now();
    let mut worst = Duration::ZERO;
    while start.elapsed() < Duration::from_millis(1200) {
        let at = Instant::now();
        let _ = unievent_backend::Backend::poll(&mut b, Instant::now() + Duration::from_millis(5));
        b.next = Instant::now();
        worst = worst.max(at.elapsed());
    }
    t.join().unwrap();
    assert!(worst < Duration::from_millis(200), "STUDIO_NETWORK_ACCOUNTING_NEVER_BLOCKS: a poll waited {worst:?}");
}

#[test]
fn network_capture_acquires_while_the_source_and_lane_locks_are_held() {
    use unievent_backend_net::send::{send, Block, SendOptions};
    let port = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
    let sh = Shared::new(crate::test_root().join(format!("studio-net-held-source-{}", std::process::id())), true);
    let clips = Clips::new(sh.clone());
    let trig = Arc::new(Mutex::new(crate::trigger::Trigger::new(crate::trigger::TrigCfg::default())));
    let worker = {
        let (sh, clips, trig, dev) = (sh.clone(), clips.clone(), trig.clone(), format!("tcp://127.0.0.1:{port}"));
        std::thread::spawn(move || run(sh, clips, trig, dev, 4))
    };
    std::thread::sleep(Duration::from_millis(500));
    let sender = std::thread::spawn(move || {
        let block = Block::synthetic(400_000, 4096 * 16, 5).unwrap();
        let to = format!("127.0.0.1:{port}").parse().unwrap();
        send(&block, &SendOptions { to, transport: unievent_backend_net::Transport::Tcp, rate: 20_000_000.0, secs: 4.0, looped: true, queue: 1 << 16, drop_seqs: (0, 0) }).unwrap()
    });
    let until = Instant::now() + Duration::from_secs(5);
    while sh.source_events.load(Relaxed) == 0 && Instant::now() < until { std::thread::sleep(Duration::from_millis(5)); }
    let (before, during) = {
        let _source = lock(&sh.source);
        let _lane = lock(&sh.lane);
        std::thread::sleep(Duration::from_millis(300));
        let before = sh.source_events.load(Relaxed);
        std::thread::sleep(Duration::from_millis(1700));
        (before, sh.source_events.load(Relaxed))
    };
    let sent = sender.join().unwrap();
    let until = Instant::now() + Duration::from_secs(20);
    let mut acquired = None;
    while Instant::now() < until && acquired.is_none() {
        if lock(&sh.source).state != "streaming" && sh.camera_events.load(Relaxed) > 0 {
            acquired = Some(sh.source_events.load(Relaxed));
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    sh.camera_stop.store(true, std::sync::atomic::Ordering::Release);
    worker.join().unwrap();
    assert!(during > before, "STUDIO_NETWORK_CAPTURE_NEVER_WAITS_ON_THE_SOURCE_LOCK: {before} -> {during} events while the lock was held");
    assert_eq!(acquired.map(|a| a + sent.dropped_events), Some(sent.events), "STUDIO_SOURCE_EVENTS_ARE_ACQUISITION_SIDE");
}

#[test]
fn network_gaps_after_contradicted_headers_are_not_exact() {
    let mut n = NetAccounts { gaps: 1, gap_packets: 2, gap_events: 0, ..Default::default() };
    n.seen[unievent_backend_net::source::INCONSISTENT as usize] = 1;
    let v: serde_json::Value = serde_json::from_str(&n.ledger(false).to_json()).unwrap();
    let gap = v["records"].as_array().unwrap().iter().find(|r| r["cause"] == "SequenceGap").cloned().unwrap_or_default();
    assert!(gap["events_kind"] == "at_least" && gap["events_hi"].is_null(), "STUDIO_CONTRADICTED_GAP_IS_NOT_EXACT: {v}");
}

fn polls_while_held(hold: impl FnOnce(Arc<std::sync::Barrier>, Arc<std::sync::atomic::AtomicBool>) + Send + 'static, b: &mut AccountingBackend<Script>) -> (u64, Duration) {
    let (held, release) = (Arc::new(std::sync::Barrier::new(2)), Arc::new(std::sync::atomic::AtomicBool::new(false)));
    let t = { let (h, r) = (held.clone(), release.clone()); std::thread::spawn(move || hold(h, r)) };
    held.wait();
    let (at, mut polls) = (Instant::now(), 0);
    while at.elapsed() < Duration::from_millis(300) {
        let _ = b.poll(Instant::now() + Duration::from_millis(1));
        polls += 1;
    }
    let waited = at.elapsed();
    release.store(true, std::sync::atomic::Ordering::Release);
    t.join().unwrap();
    (polls, waited)
}

fn hold_until_released<T: Send + 'static>(m: Arc<Mutex<T>>) -> impl FnOnce(Arc<std::sync::Barrier>, Arc<std::sync::atomic::AtomicBool>) + Send + 'static {
    move |held, release| {
        let g = lock(&m);
        held.wait();
        let until = Instant::now() + Duration::from_secs(3);
        while !release.load(std::sync::atomic::Ordering::Acquire) && Instant::now() < until { std::thread::sleep(Duration::from_millis(1)); }
        drop(g);
    }
}

#[test]
fn live_capture_keeps_polling_while_another_thread_holds_its_locks() {
    let sh = Shared::new(crate::test_root().join(format!("studio-accounting-held-{}", std::process::id())), true);
    sh.begin_camera_generation(1);
    let source: Arc<Mutex<Option<SourceSnapshot>>> = Arc::new(Mutex::new(None));
    let mut b = AccountingBackend {usb:None, inner: Script::new(false, false), snapshot: Some(sdk_accounts), latest: source.clone(), sh: sh.clone(), generation: 1, next: Instant::now(), last_seq: 0, end: None, withheld: Default::default(), unnoted: 0, acquired: 0, net: None };
    let snapshot_held = polls_while_held(hold_until_released(source.clone()), &mut b);
    let _ = b.poll(Instant::now() + Duration::from_millis(1));
    let retried = lock(&source).as_ref().is_some_and(|s| !s.final_snapshot);
    let sh_source = sh.clone();
    let source_held = polls_while_held(move |held, release| {
        let g = lock(&sh_source.source);
        held.wait();
        let until = Instant::now() + Duration::from_secs(3);
        while !release.load(std::sync::atomic::Ordering::Acquire) && Instant::now() < until { std::thread::sleep(Duration::from_millis(1)); }
        drop(g);
    }, &mut b);
    let _ = b.poll(Instant::now() + Duration::from_millis(1));
    let counted = sh.camera_packets.load(std::sync::atomic::Ordering::Acquire);
    drop(b);
    let last = lock(&source).as_ref().is_some_and(|s| s.final_snapshot);
    assert!(snapshot_held.0 >= 10 && snapshot_held.1 < Duration::from_millis(500) && retried, "CAPTURE_MUST_KEEP_POLLING_WHILE_ITS_LOCKS_ARE_HELD: {snapshot_held:?}, missed snapshot retried {retried}");
    assert!(source_held.0 >= 10 && source_held.1 < Duration::from_millis(500), "CAPTURE_MUST_NOT_WAIT_FOR_SHARED_SOURCE: {source_held:?}");
    assert!(last && counted == 1, "the final snapshot is published and every packet is counted: final {last}, packets {counted}");
}

#[test]
fn live_shutdown_counts_packets_that_missed_the_source_lock() {
    let sh = Shared::new(crate::test_root().join(format!("studio-accounting-deferred-{}", std::process::id())), true);
    sh.begin_camera_generation(1);
    let mut b = AccountingBackend {usb:None, inner: Script::new(false, false), snapshot: Some(sdk_accounts), latest: Arc::new(Mutex::new(None)), sh: sh.clone(), generation: 1, next: Instant::now(), last_seq: 0, end: None, withheld: Default::default(), unnoted: 0, acquired: 0, net: None };
    let (held, release) = (Arc::new(std::sync::Barrier::new(2)), Arc::new(std::sync::atomic::AtomicBool::new(false)));
    let holder = { let (sh, held, release) = (sh.clone(), held.clone(), release.clone()); std::thread::spawn(move || {
        let g = lock(&sh.source);
        held.wait();
        let until = Instant::now() + Duration::from_secs(3);
        while !release.load(std::sync::atomic::Ordering::Acquire) && Instant::now() < until { std::thread::sleep(Duration::from_millis(1)); }
        drop(g);
    }) };
    held.wait();
    for _ in 0..3 { let _ = b.poll(Instant::now() + Duration::from_millis(1)); }
    let deferred = sh.camera_packets.load(std::sync::atomic::Ordering::Acquire);
    let releaser = { let release = release.clone(); std::thread::spawn(move || { std::thread::sleep(Duration::from_millis(50)); release.store(true, std::sync::atomic::Ordering::Release); }) };
    drop(b);
    releaser.join().unwrap();
    holder.join().unwrap();
    let counted = sh.camera_packets.load(std::sync::atomic::Ordering::Acquire);
    assert_eq!((deferred, counted), (0, 1), "SHUTDOWN_MUST_COUNT_DEFERRED_PACKETS");
}

#[test]
fn a_network_source_that_cannot_observe_loss_publishes_its_scope_with_no_witness() {
    let blind = NetAccounts { observable: false, not_observed: &["every loss: the sender numbers nothing"], ..Default::default() };
    let scope = serde_json::to_value(blind.scope()).unwrap();
    assert!(scope["witness"] == "none" && scope["clean_except_declared"] == false && scope["ledger"]["records"][0]["cause"] == "Unknown"
        && scope["not_observed"][0] == "every loss: the sender numbers nothing", "STUDIO_UNOBSERVABLE_NETWORK_SCOPE_MUST_BE_PUBLISHED: {scope}");
}

#[test]
fn a_network_gap_after_contradictory_headers_claims_no_lower_bound_from_them() {
    let mut contradicted = NetAccounts { observable: true, gaps: 2, gap_packets: 2, gap_events: 4096, ..Default::default() };
    contradicted.seen[unievent_backend_net::source::INCONSISTENT as usize] = 1;
    let l = contradicted.ledger(false);
    let gap = l.records().iter().find(|r| r.cause == unievent_evidence::Cause::SequenceGap).map(|r| (r.events.lo(), r.events.hi()));
    assert_eq!(gap, Some((0, None)), "STUDIO_GAP_AFTER_CONTRADICTION_MUST_NOT_BOUND_FROM_IT");
}

#[test]
fn live_usb_mask_is_a_declared_loss_in_the_source_ledger() {
    let sh=Shared::new(crate::test_root().join(format!("studio-accounting-usb-mask-{}",std::process::id())),true);
    sh.begin_camera_generation(1);
    let snap=SourceSnapshot{accounts:None,net:None,last_seq:0,observed_mono_us:0,final_snapshot:false,end:None,announced:None,usb:Some(UsbAccounts{overrun_bytes:0,mask_pixels:9})};
    publish_accounting(&sh,1,&Arc::new(Mutex::new(Some(snap))),&unievent_session::Health::default(),true,None);
    let v=lock(&sh.ledger).json(true);
    assert!(v["live_accounting"]["ledger_state"]=="lossy, declared" && v["live_accounting"]["source_clean"]==false, "STUDIO_USB_MASK_MUST_BE_DECLARED: {v}");
}
