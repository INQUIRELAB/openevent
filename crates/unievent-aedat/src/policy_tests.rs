// These guards run in their own copy of this libtest binary so init-entry barriers cannot
// mix with the existing rows/direct identity guards' shared pools.
mod policy_wire { include!("policy_wire.rs"); }

fn policy_bytes(compression:i32,packets:usize,events:usize)->Arc<Vec<u8>> {
    let packets:Vec<_>=(0..packets).map(|k|(0,(0..events).map(|i|(k*events+i) as i64).collect())).collect();
    Arc::new(policy_wire::file(&packets,false,compression))
}

fn policy_read(bytes:Arc<Vec<u8>>,workers:usize,trace:Option<Arc<Trace>>,wrong_count:bool)->(Vec<(u16,u16,u8,i64)>,AedatCounters,String,usize){
    let mut rd=Aedat4Reader::new(std::io::Cursor::new(bytes.as_slice())).unwrap().with_workers(workers)
        .with_acquisition(AcquisitionId::durable(777).unwrap()).unwrap();
    if wrong_count {rd.packets[8].elements=rd.packets[8].elements.map(|n|n+1);}
    let stream=rd.event_stream(None).unwrap().clone();let policy=rd.workers_for(&stream);
    TRACE.with(|t|*t.borrow_mut()=trace);
    let mut batch=EventBatch::new(Geometry::new(100,100));rd.decode_all(None,&mut SoaSink::new(&mut batch)).unwrap();
    TRACE.with(|t|*t.borrow_mut()=None);
    let out=(0..batch.len()).map(|i|(batch.x()[i],batch.y()[i],batch.p()[i],batch.t()[i])).collect();
    (out,rd.counters,rd.ledger().to_json(),policy)
}

fn policy_child() -> bool {
    if let Ok(mode) = std::env::var("EVENT_VISION_SDK_AEDAT_POLICY_CHILD") {
        policy_child_body(mode == "none");
        true
    } else {
        false
    }
}

fn policy_child_body(none:bool){
    let bytes=if none{policy_bytes(0,64,8190)}else{policy_bytes(3,32,4096)};
    let expected=Arc::new(policy_read(bytes.clone(),1,None,false));
    let workers=if none{1}else{parallel::available().min(4)};
    if !none&&workers==1{eprintln!("SKIP_ZSTD_WORKER_IDENTITIES: one admitted CPU; real reads and accounting still run");}
    let mut warm=None;
    for _ in 0..3 {
        let bytes=bytes.clone();let expected=expected.clone();
        let ids=std::thread::spawn(move||{
            let trace=Arc::new(Trace{phase:"rows",entry:(!none&&workers>1).then(||Barrier::new(workers)),ids:Mutex::new(HashSet::new())});
            let actual=policy_read(bytes,0,Some(trace.clone()),false);
            assert_eq!(actual.0,expected.0,"default policy event rows differ from caller-only");
            assert_eq!(actual.1,expected.1,"default policy counters differ from caller-only");
            assert_eq!(actual.2,expected.2,"default policy ledger differs from caller-only");
            let ids=trace.ids.lock().unwrap().clone();
            // These assertions follow actual decode_all traversal; old policy must fail on identities.
            if none {assert!(ids.is_empty(),"default NONE created worker identities: {ids:?}");}
            else if workers>1 {assert_eq!(ids.len(),workers,"default ZSTD did not execute on configured worker identities");}
            assert_eq!(actual.3,workers,"default work estimate chose unexpected worker count");
            ids
        }).join().unwrap();
        if let Some(warm)=&warm{assert_eq!(&ids,warm,"default ZSTD workers were recreated after caller exit");}else{warm=Some(ids);}
    }
    // A plausible table-count mismatch is still a decoder/accounting check, not validated by policy.
    let wrong=policy_read(bytes.clone(),0,None,true);let serial=policy_read(bytes.clone(),1,None,true);
    assert_eq!((wrong.0,wrong.1,wrong.2),(serial.0,serial.1,serial.2),"default policy changed plausible-count-mismatch accounting");
    policy_boundaries(none,bytes);
}

fn old_policy<R:Read+Seek>(rd:&Aedat4Reader<R>,stream:&StreamInfo)->usize{
    let (n,bytes)=rd.packets.iter().filter(|p|p.stream==stream.id).fold((0,0u64),|(n,b),p|(n+1,b+p.size as u64));
    if n<16||bytes<1<<20{1}else{parallel::available().min((bytes>>20)as usize)}
}

fn policy_boundaries(none:bool,bytes:Arc<Vec<u8>>){
    for fault in 0..5{
        let mut rd=Aedat4Reader::new(std::io::Cursor::new(bytes.as_slice())).unwrap();let stream=rd.event_stream(None).unwrap().clone();
        match fault{0=>rd.packets[8].elements=None,1=>rd.packets[8].elements=Some(-1),2=>rd.packets[8].elements=Some(rd.packets[8].size as i64+1),3=>rd.packets[8].offset=u64::MAX,4=>rd.packets[8].size=(MAX_PACKET+1)as u32,_=>unreachable!()}
        assert_eq!(rd.workers_for(&stream),old_policy(&rd,&stream),"invalid/unknown work metadata did not retain old policy");
    }
    for requested in [1,2,4,usize::MAX]{
        let rd=Aedat4Reader::new(std::io::Cursor::new(bytes.as_slice())).unwrap().with_workers(requested);let stream=rd.event_stream(None).unwrap().clone();
        let stored:u64=rd.packets.iter().map(|p|p.size as u64).sum();let expected=if stored<1<<20{1}else{requested.min(parallel::MAX_WORKERS)};
        assert_eq!(rd.workers_for(&stream),expected,"explicit worker request policy changed");
    }
    if none{
        let larger=policy_bytes(0,64,8191);let rd=Aedat4Reader::new(std::io::Cursor::new(larger.as_slice())).unwrap();let stream=rd.event_stream(None).unwrap().clone();
        assert_eq!(rd.workers_for(&stream),old_policy(&rd,&stream),"NONE above sampled work range must retain old policy");
    }else{
        let more=policy_bytes(3,16,8750);let mut rd=Aedat4Reader::new(std::io::Cursor::new(more.as_slice())).unwrap();let stream=rd.event_stream(None).unwrap().clone();
        assert_eq!(rd.workers_for(&stream),parallel::available().min(4),"ZSTD16-packet work gate changed");
        rd.packets.truncate(15);assert_eq!(rd.workers_for(&stream),1,"ZSTD15-packet gate changed");
        let mut rd=Aedat4Reader::new(std::io::Cursor::new(bytes.as_slice())).unwrap();let stream=rd.event_stream(None).unwrap().clone();rd.packets[8].elements=rd.packets[8].elements.map(|n|n-1);
        assert_eq!(rd.workers_for(&stream),old_policy(&rd,&stream),"ZSTD below work threshold must retain old policy");
    }
}

fn run_policy_child(none:bool){
    use std::io::Read as _;
    use std::process::{Command,Stdio};
    let mut child=Command::new(std::env::current_exe().unwrap()).args(["--exact","persistent_tests::contract_child","--nocapture"])
        .env("EVENT_VISION_SDK_AEDAT_POLICY_CHILD",if none{"none"}else{"zstd"}).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
    let mut stdout=child.stdout.take().unwrap();let mut stderr=child.stderr.take().unwrap();
    let output=std::thread::spawn(move||{let mut b=Vec::new();stdout.read_to_end(&mut b).unwrap();b});
    let errors=std::thread::spawn(move||{let mut b=Vec::new();stderr.read_to_end(&mut b).unwrap();b});
    let deadline=std::time::Instant::now()+std::time::Duration::from_secs(25);
    let status=loop{if let Some(s)=child.try_wait().unwrap(){break s;}if std::time::Instant::now()>=deadline{child.kill().unwrap();break child.wait().unwrap();}std::thread::sleep(std::time::Duration::from_millis(10));};
    let output=output.join().unwrap();let errors=errors.join().unwrap();
    for line in String::from_utf8_lossy(&output).lines().chain(String::from_utf8_lossy(&errors).lines()){eprintln!("policy child: {line}");}
    if none{assert!(status.success(),"AEDAT_DEFAULT_NONE_POLICY: caller-only identity child failed or timed out");}
    else{assert!(status.success(),"AEDAT_DEFAULT_ZSTD_POLICY: persistent-worker identity child failed or timed out");}
}
#[test]
fn today_aedat_default_none_policy(){run_policy_child(true);}
#[test]
fn today_aedat_default_zstd_policy(){run_policy_child(false);}

#[test]
fn today_aedat_byte_gated_serial_skips_availability() {
    for compression in [0, 1, 3] {
        let bytes = policy_bytes(compression, 32, 64);
        let expected = policy_read(bytes.clone(), 1, None, false);
        parallel::take_available_queries();
        let actual = policy_read(bytes.clone(), 0, None, false);
        assert_eq!(parallel::take_available_queries(), 0,
            "AEDAT_SERIAL_POLICY_AVAILABILITY: byte-gated automatic decode queried availability");
        assert_eq!(actual, expected, "byte-gated automatic decode differs from explicit caller");
        let mut reader = Aedat4Reader::new(std::io::Cursor::new(bytes.as_slice())).unwrap();
        let (batch, _) = reader.read_all(None).unwrap();
        assert_eq!(batch.len(), expected.0.len());
        assert_eq!(parallel::take_available_queries(), 0,
            "AEDAT_SERIAL_POLICY_AVAILABILITY: byte-gated automatic read_all queried availability");
    }
}
