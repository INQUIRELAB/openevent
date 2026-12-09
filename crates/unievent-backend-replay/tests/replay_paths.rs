use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use unievent_backend_replay::{raw_payload, Mode, Options, Replay};
use unievent_core::{BootId, StreamId};
thread_local! {
    static TRACK: Cell<bool> = const { Cell::new(false) };
    static BYTES: Cell<usize> = const { Cell::new(0) };
}
struct Alloc;
unsafe impl GlobalAlloc for Alloc {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        TRACK.with(|t| if t.get() { BYTES.with(|n| n.set(n.get() + l.size())); });
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) { unsafe { System.dealloc(p, l) } }
}
#[global_allocator] static ALLOC: Alloc = Alloc;
fn opts() -> Options<'static> {
    Options { stream: StreamId(4), boot: BootId(40), sensor: "test", window: 64, max_packet: 4096, mode: Mode::Freewheel }
}
#[test]
fn opening_memory_does_not_scale_with_time_high_count() {
    let bytes: Vec<_> = (0..131072u64).flat_map(|i| (0x8000000000000000 | i).to_le_bytes()).collect();
    BYTES.with(|n| n.set(0));
    TRACK.with(|t| t.set(true));
    let r = Replay::open(&bytes, opts()).unwrap();
    TRACK.with(|t| t.set(false));
    let allocated = BYTES.with(Cell::get);
    assert!(allocated <= 32768, "replay open allocated {allocated} bytes for TIME_HIGH index");
    drop(r);
}
#[test]
fn raw_evt2_payload_is_supported() {
    let file = b"% format EVT2;width=320;height=320\n% end\n\x00\x00\x00\x80";
    assert_eq!(raw_payload(file), Ok(&file[file.len()-4..]), "EVT2 RAW refused");
}
#[test]
fn raw_evt3_payload_is_supported() {
    let file = b"% format EVT3;width=320;height=320\n% end\n\x00\x80";
    assert_eq!(raw_payload(file), Ok(&file[file.len()-2..]), "EVT3 RAW refused");
}
#[test]
fn mcap_cannot_be_mislabeled_as_evt21_payload() {
    let archive = b"\x89MCAP0\r\n";
    assert!(Replay::open(archive, opts()).is_err(), "MCAP container was published as EVT21 sensor words");
}


// Memory writes still run and produce the archive bytes; their charged duration is an input to this fixture.
struct ArchiveBytes(Vec<u8>);
impl std::ops::Deref for ArchiveBytes { type Target = [u8]; fn deref(&self) -> &[u8] { &self.0 } }
impl std::ops::DerefMut for ArchiveBytes { fn deref_mut(&mut self) -> &mut [u8] { &mut self.0 } }
impl unievent_record::Storage for ArchiveBytes {
    fn write_all(&mut self, bytes: &[u8]) -> std::io::Result<()> { self.0.extend_from_slice(bytes); Ok(()) }
    fn sync_data(&mut self) -> std::io::Result<()> { Ok(()) }
    fn write_elapsed(&self, _: std::time::Instant) -> std::time::Duration { std::time::Duration::ZERO }
    fn sync_elapsed(&self, _: std::time::Instant) -> std::time::Duration { std::time::Duration::ZERO }
}
struct NullProbe;
impl unievent_record::Probe for NullProbe {
    fn elapsed(&self, _: std::time::Instant) -> std::time::Duration { std::time::Duration::from_nanos(1) }
    fn write_all(&mut self, _: &[u8]) -> std::io::Result<()> { Ok(()) }
    fn sync_data(&mut self) -> std::io::Result<()> { Ok(()) }
}
fn archive_fixture() -> (ArchiveBytes, Vec<Vec<u8>>) {
    use unievent_backend::{Backend, Poll};
    use unievent_record::{CloseReason, Level, Recorder, Settings, StorageDecl};
    let mut words = Vec::new();
    for h in 0..128u64 {
        words.extend_from_slice(&(0x8000000000000000 | h).to_le_bytes());
        for _ in 0..32 { words.extend_from_slice(&0x0000000100000001u64.to_le_bytes()); }
    }
    words.extend_from_slice(&[1, 2, 3]);
    let mut replay = Replay::open(&words, opts()).unwrap();
    let decl = replay.contract();
    let settings = Settings { chunk_raw_bytes: 2048, level: Level::Close, storage: StorageDecl { probe_bytes: 4096, frame_ceiling: 1, byte_ceiling: 1, evidence_ceiling: 0, ..StorageDecl::default() }, ..Settings::default() };
    let mut rec = Recorder::open(ArchiveBytes(Vec::new()), settings, &mut NullProbe, [9;16], 1, 1).unwrap();
    rec.source(&decl, 1).unwrap();
    let mut wires = Vec::new();
    while let Poll::Packet(p) = replay.poll(std::time::Instant::now()).unwrap() {
        let mut wire = vec![0; opts().max_packet as usize];
        let n = p.encode(&mut wire).unwrap(); wire.truncate(n);
        rec.packet(&wire, wires.len() as u64 + 10).unwrap();
        wires.push(wire);
    }
    (rec.close(CloseReason::SourceEnd, 10000).unwrap().0, wires)
}
#[test]
fn mcap_xdc1_recorded_delivery_preserves_packets_and_evidence() {
    use unievent_backend_replay::{RecordedReplay, ReplayLimits};
    use unievent_record::{Body, Mode as RecoveryMode};
    let (archive, wires) = archive_fixture();
    let mut at=8;
    let mut xdc=false;
    while let Some((op,body,end))=unievent_record::mcap::record_at(&archive,at) {
        at=end;
        if op==unievent_record::mcap::CHUNK {
            let mut c=unievent_record::mcap::Cur::new(body);
            c.u64(); c.u64(); c.u64(); c.u32();
            assert_eq!(c.str(),Some("")); c.u64();
            let records=c.rest(); let mut pos=0;
            while let Some((op,b,next))=unievent_record::mcap::record_at(records,pos) {
                pos=next;
                if op==unievent_record::mcap::MESSAGE && b.get(23)==Some(&1) { xdc=true; }
            }
        }
    }
    assert!(xdc, "fixture must exercise XDC1");
    let got: Vec<_> = RecordedReplay::open(&archive, ReplayLimits::default()).unwrap().collect::<Result<_,_>>().unwrap();
    let expected = unievent_record::recover(&archive, RecoveryMode::Strict, &[], &[]).unwrap().records;
    let returned: Vec<_> = got.iter().filter_map(|r| match &r.body { Body::Packet { bytes, .. } => Some(bytes.clone()), _ => None }).collect();
    assert_eq!(returned, wires, "recorded packet bytes changed");
    assert_eq!(got.len(), expected.len(), "archive delivery records were omitted");
    for (a,b) in got.iter().zip(&expected) {
        assert_eq!((a.ord,a.arrival_ns,&a.topic,&a.body), (b.ord,b.arrival_ns,&b.topic,&b.body), "recorded delivery changed");
    }
}
#[test]
fn recorded_delivery_rejects_damage_cuts_and_budget_excess() {
    use unievent_backend_replay::{RecordedReplay, ReplayLimits};
    use unievent_record::mcap;
    let (mut archive, _) = archive_fixture();
    let mut at = 8;
    let (chunk,end) = loop {
        let (op,_,end) = mcap::record_at(&archive,at).unwrap();
        if op == mcap::CHUNK { break (at,end); }
        at=end;
    };
    let cut: Vec<_> = RecordedReplay::open(&archive[..end-1], ReplayLimits::default()).unwrap().collect();
    assert!(cut.last().unwrap().as_ref().is_err_and(|e| e.kind()==std::io::ErrorKind::UnexpectedEof), "cut chunk claimed completion");
    archive[end-5] ^= 1;
    let damaged: Vec<_> = RecordedReplay::open(&archive, ReplayLimits::default()).unwrap().collect();
    assert!(damaged.last().unwrap().is_err(), "damaged archive chunk published");
    assert!(damaged.iter().all(|r| !matches!(r, Ok(unievent_record::Rec { body: unievent_record::Body::Packet { .. }, .. }))), "damaged first chunk exposed packets");
    let limits = ReplayLimits { record_bytes: chunk.min(512), ..ReplayLimits::default() };
    let bounded: Vec<_> = RecordedReplay::open(&archive, limits).unwrap().collect();
    assert!(bounded.last().unwrap().is_err(), "record budget was ignored");
}
#[test]
fn evt2_and_evt3_raw_are_byte_exact_and_format_aware() {
    use unievent_backend::{Backend, Poll};
    use unievent_core::Geometry;
    use unievent_evt::{AnyDecoder, Decoder, EvtFormat, Sink, TimeBase, WordOrder};
    use unievent_stream::EventBatch;
    use unievent_contract::Record;
    struct Events(Vec<(u16,u16,u8,i64)>);
    impl Sink for Events {
        fn cd_vector(&mut self,x:u16,y:u16,p:u8,t:i64,mask:u32) { for b in 0..32 { if mask & (1<<b) !=0 { self.0.push((x+b,y,p,t)); } } }
        fn trigger(&mut self,_:i64,_:u8,_:bool) {}
        fn others(&mut self,_:i64,_:u16,_:u32) {}
        fn clock_epoch(&mut self,_:unievent_core::ClockEpoch,_:i64) {}
        fn flush(&mut self) {}
    }
    let batch = EventBatch::from_columns(vec![1,2,3,4],vec![2,3,4,5],vec![4096,4161,8193,12291],vec![0,1,0,1],Geometry::new(320,320)).unwrap();
    for format in [EvtFormat::Evt2,EvtFormat::Evt3] {
        let payload = match format {
            EvtFormat::Evt2 => unievent_evt::encode::encode_evt2(&batch.as_slice()).unwrap(),
            _ => unievent_evt::encode::encode_evt3(&batch.as_slice()).unwrap(),
        };
        let mut file = format!("% format {};width=320;height=320\n% end\n",format.header_name()).into_bytes();
        file.extend_from_slice(&payload);
        let mut replay = Replay::open_raw(&file, Options { max_packet: 124, ..opts() }).unwrap();
        assert_eq!(replay.contract().acquisition.format,format.header_name(),"RAW format lost");
        let mut reconstructed=Vec::new();
        let mut decoder=AnyDecoder::new(format,Some(Geometry::new(320,320)),WordOrder::Native,TimeBase::Absolute);
        let mut events=Events(Vec::new());
        while let Poll::Packet(p) = replay.poll(std::time::Instant::now()).unwrap() {
            p.validate().unwrap();
            if let Record::RawPacket(b) = p.record { reconstructed.extend_from_slice(b); decoder.decode(b,&mut events); }
        }
        assert_eq!(reconstructed,payload,"RAW bytes changed");
        assert_eq!(events.0.len(),4,"RAW decode lost events");
        assert_eq!(events.0.iter().map(|e|e.3).collect::<Vec<_>>(),batch.as_slice().t,"RAW ticks changed");
    }
}

#[test]
fn recorded_delivery_keeps_gap_epoch_and_refused_records_across_chunks() {
    use unievent_backend::Backend;
    use unievent_backend_replay::{RecordedReplay, ReplayLimits};
    use unievent_contract::{Admission, Coverage, Extensions, Packet, Record, Tail, Verdict};
    use unievent_core::{ClockEpochId, ConfigEpochId, ConfigRef};
    use unievent_record::{Body, CloseReason, Gap, Level, Mode as RecoveryMode, Recorder, Settings, StorageDecl};
    let replay=Replay::open(&[],opts()).unwrap();
    let d=replay.contract();
    let mut a=Admission::new(&d);
    let settings=Settings { chunk_raw_bytes: 200, level:Level::Close, storage:StorageDecl { probe_bytes:4096,frame_ceiling:1,byte_ceiling:1,evidence_ceiling:0,..StorageDecl::default() }, ..Settings::default() };
    let mut recorder=Recorder::open(ArchiveBytes(Vec::new()),settings,&mut NullProbe,[4;16],1,1).unwrap();
    recorder.source(&d,1).unwrap();
    let raw=0x8000000000000000u64.to_le_bytes();
    for seq in 1..=6 {
        let epoch=if seq<4 {1} else {2};
        let record=match seq { 1|4=>Record::Clock { wrap_bits: 34, reason: unievent_contract::ClockReason::Declared },6=>Record::End {last_committed_seq:5,tail:Tail::Complete},_=>Record::RawPacket(&raw) };
        let p=Packet { stream:d.identity.stream,boot:d.identity.boot,contract:d.digest(),seq,clock_epoch:ClockEpochId(epoch),tick_hz:1_000_000,ticks:None,
            config:ConfigRef::Transition(ConfigEpochId(0)),coverage:Coverage::Packet,evidence:(&[][..]).into(),extensions:Extensions::NONE,record };
        let mut wire=vec![0;4096];let n=p.encode(&mut wire).unwrap();wire.truncate(n);
        assert!(!matches!(a.admit(&p),Verdict::Refused(_)),"gap fixture admission failed");
        if seq==3 {
            recorder.gap(&Gap {stream:4,boot:40,records:1,bytes:wire.len() as u64,witnesses:vec![],admission:a.state()},seq+10).unwrap();
            recorder.refused(4,0x0301,b"bad frame",seq+11).unwrap();
        } else { recorder.packet(&wire,seq+10).unwrap(); }
    }
    let archive=recorder.close(CloseReason::SourceEnd,100).unwrap().0;
    let expected=unievent_record::recover(&archive,RecoveryMode::Strict,&[],&[]).unwrap();
    let got=RecordedReplay::open(&archive,ReplayLimits::default()).unwrap().collect::<Result<Vec<_>,_>>().unwrap();
    assert!(got.iter().any(|r| matches!(&r.body,Body::Json {t,..} if t=="recorder_gap")),"gap evidence dropped");
    assert!(got.iter().any(|r| matches!(&r.body,Body::Refused {frame,..} if frame==b"bad frame")),"refused frame dropped");
    let epochs:Vec<_>=got.iter().filter_map(|r|if let Body::Packet {bytes,..}=&r.body {let p=Packet::decode(bytes).unwrap();matches!(p.record,Record::Clock {..}).then_some(p.clock_epoch.0)} else {None}).collect();
    assert_eq!(epochs,vec![1,2],"recorded epochs changed");
    assert_eq!(got.len(),expected.records.len(),"multi-chunk records dropped");
    for (a,b) in got.iter().zip(&expected.records) { assert_eq!((a.ord,a.arrival_ns,&a.topic,&a.body),(b.ord,b.arrival_ns,&b.topic,&b.body),"multi-chunk gap replay changed"); }
}

#[test]
fn long_preamble_origins_have_actual_sequences_and_resume_exactly() {
    use unievent_backend::{Backend,Poll};
    use unievent_contract::{Admission,Verdict};
    let mut words=vec![0;8192];
    for h in 0..128u64 { words.extend_from_slice(&(0x8000000000000000 | (h<<32)).to_le_bytes());words.extend_from_slice(&0x0000000100000001u64.to_le_bytes()); }
    let mut replay=Replay::open(&words,Options {max_packet:256,..opts()}).unwrap();
    let d=replay.contract();let mut admission=Admission::new(&d);
    let mut packets=Vec::new();
    while let Poll::Packet(p)=replay.poll(std::time::Instant::now()).unwrap() {
        assert!(!matches!(admission.admit(&p),Verdict::Refused(_)),"preamble packet violates replay declaration");
        packets.push((p.seq,format!("{p:?}")));
    }
    for origin in replay.origins_iter().collect::<Vec<_>>() {
        let expected=packets.iter().position(|(seq,_)| *seq==origin.seq).unwrap();
        replay.resume(&origin).unwrap();let mut resumed=Vec::new();
        while let Poll::Packet(p)=replay.poll(std::time::Instant::now()).unwrap() { resumed.push((p.seq,format!("{p:?}"))); }
        assert_eq!(resumed,packets[expected..],"long preamble origin sequence/state changed");
    }
}

#[test]
fn recorded_delivery_rejects_cross_chunk_admission_regression() {
    use unievent_backend::{Backend,Poll};
    use unievent_backend_replay::{RecordedReplay,ReplayLimits};
    use unievent_record::{CloseReason,Level,Recorder,Settings,StorageDecl};
    let mut replay=Replay::open(&[],opts()).unwrap();let d=replay.contract();
    let Poll::Packet(clock)=replay.poll(std::time::Instant::now()).unwrap() else {panic!("fixture Clock")};
    let mut wire=vec![0;4096];let n=clock.encode(&mut wire).unwrap();wire.truncate(n);
    let settings=Settings {chunk_raw_bytes:1,level:Level::Close,storage:StorageDecl {probe_bytes:4096,frame_ceiling:1,byte_ceiling:1,evidence_ceiling:0,..StorageDecl::default()},..Settings::default()};
    let mut recorder=Recorder::open(ArchiveBytes(Vec::new()),settings,&mut NullProbe,[6;16],1,1).unwrap();recorder.source(&d,1).unwrap();
    recorder.packet(&wire,10).unwrap();recorder.packet(&wire,11).unwrap();
    let archive=recorder.close(CloseReason::Stop,20).unwrap().0;
    let records:Vec<_>=RecordedReplay::open(&archive,ReplayLimits::default()).unwrap().collect();
    assert!(records.last().unwrap().as_ref().is_err_and(|e|e.kind()==std::io::ErrorKind::InvalidData),"cross-chunk duplicate sequence/Clock was accepted");
    let count=records.iter().filter(|r|matches!(r,Ok(unievent_record::Rec {body:unievent_record::Body::Packet {..},..}))).count();
    assert_eq!(count,1,"invalid second Clock escaped admission");
}

#[test]
fn recorded_uncertainty_keeps_uncertain_end_and_missing_end() {
    use unievent_backend::{Backend,Poll};
    use unievent_backend_replay::{RecordedReplay,ReplayLimits};
    use unievent_contract::{Record,Tail};
    use unievent_core::count::{Count,Unit};
    use unievent_record::{CloseReason,Recorder,Settings,StorageDecl};
    for with_end in [false,true] {
        let mut replay=Replay::open(&[],opts()).unwrap();let d=replay.contract();
        let settings=Settings {storage:StorageDecl {probe_bytes:4096,frame_ceiling:1,byte_ceiling:1,evidence_ceiling:0,..StorageDecl::default()},..Settings::default()};
        let mut recorder=Recorder::open(ArchiveBytes(Vec::new()),settings,&mut NullProbe,[8;16],1,1).unwrap();recorder.source(&d,1).unwrap();
        let Poll::Packet(mut packet)=replay.poll(std::time::Instant::now()).unwrap() else {panic!("fixture Clock")};
        let mut wire=vec![0;4096];let n=packet.encode(&mut wire).unwrap();recorder.packet(&wire[..n],10).unwrap();
        if with_end {
            packet.seq=2;packet.record=Record::End {last_committed_seq:1,tail:Tail::Uncertain(Count::at_least(Unit::Bytes,0))};
            let n=packet.encode(&mut wire).unwrap();recorder.packet(&wire[..n],11).unwrap();
        }
        let archive=recorder.close(CloseReason::Stop,20).unwrap().0;
        let mut reader=RecordedReplay::open(&archive,ReplayLimits::default()).unwrap();
        let records=reader.by_ref().collect::<Result<Vec<_>,_>>().unwrap();
        assert_eq!(reader.uncertain(4,40),Some(true),"uncertain or missing End was certified complete: with_end={with_end}");
        if with_end { assert!(records.iter().any(|r|matches!(&r.body,unievent_record::Body::Packet {bytes,..} if matches!(unievent_contract::Packet::decode(bytes).unwrap().record,Record::End {tail:Tail::Uncertain(_),..}))),"uncertain End changed"); }
    }
}

#[test]
fn today_cut_archive_marks_known_sources_uncertain() {
    use unievent_backend_replay::{RecordedReplay, ReplayLimits};
    use unievent_record::mcap;
    let (archive, _) = archive_fixture();
    let mut at = 8;
    let cut = loop {
        let (op, _, end) = mcap::record_at(&archive, at).unwrap();
        if op == mcap::DATA_END { break at; }
        at = end;
    };
    let mut reader = RecordedReplay::open(&archive[..cut], ReplayLimits::default()).unwrap();
    let result = reader.by_ref().collect::<Result<Vec<_>, _>>();
    assert!(result.is_err_and(|e| e.kind() == std::io::ErrorKind::UnexpectedEof));
    assert_eq!(reader.uncertain(4, 40), Some(true), "cut archive left a known source certain");
    assert!(reader.next().is_none());
}
