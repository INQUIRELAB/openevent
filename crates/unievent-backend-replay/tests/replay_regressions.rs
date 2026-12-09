
use std::{io,sync::{Arc,Mutex},time::{Duration,Instant}};
use unievent_contract::*;
use unievent_core::{BootId,ClockEpochId,ConfigEpochId,ConfigRef,StreamId};
use unievent_record::{Recorder,Settings,Probe,Storage,SessionRecorder,Mode};
use unievent_session::{Recorder as SessionSink,LostBy,Reason};
use unievent_backend_replay::{RecordedReplay,ReplayLimits};
struct Fast; impl Probe for Fast {
    fn elapsed(&self, _: std::time::Instant) -> std::time::Duration { std::time::Duration::from_nanos(1) }fn write_all(&mut self,_:&[u8])->io::Result<()>{Ok(())}fn sync_data(&mut self)->io::Result<()>{Ok(())}}
#[derive(Clone)]struct Shared(Arc<Mutex<Vec<u8>>>);
impl Storage for Shared {fn write_elapsed(&self,_:Instant)->Duration{Duration::ZERO} fn sync_elapsed(&self,_:Instant)->Duration{Duration::ZERO} fn write_all(&mut self,b:&[u8])->io::Result<()>{self.0.lock().unwrap().extend_from_slice(b);Ok(())}fn sync_data(&mut self)->io::Result<()>{Ok(())}}
fn decl()->BackendContract<'static>{
 BackendContract{
 identity:Identity{stream:StreamId(1),boot:BootId(1),sensor:"test",serial:None,versions:&[]},
 acquisition:Acquisition{boundary:Boundary::SensorWords,format:"EVT21",preservation:Preservation::ByteExact,aux:&[]},
 observation:Observation{counters:&[],blind_spots:&[]},clock:ClockContract{tick_hz:0,epochs:&[],lateness:None,host_stamps:None},
 configuration:&[],resources:Resources{max_rate:None,scratch:&[],bus:"test",memory:"owned",max_packet:4096},
 integrity:Integrity{raw:Coverage::Packet,decoded:Coverage::Packet}}}
fn wire(seq:u64,record:Record<'_>)->Vec<u8>{let d=decl();let p=Packet{stream:d.identity.stream,boot:d.identity.boot,contract:d.digest(),seq,clock_epoch:ClockEpochId(0),tick_hz:0,ticks:None,config:ConfigRef::Transition(ConfigEpochId(0)),coverage:Coverage::Packet,evidence:(&[][..]).into(),extensions:Extensions::NONE,record};let mut b=vec![0;4096];let n=p.encode(&mut b).unwrap();b.truncate(n);b}
fn archive(scenario:u8)->Vec<u8>{
 let _runtime=unievent_record::seam::deterministic();
 let now=Instant::now();
 let shared=Shared(Arc::new(Mutex::new(Vec::new())));
 let mut s=Settings::default();s.storage.probe_bytes=4096;s.storage.frame_ceiling=1;s.storage.byte_ceiling=1;s.storage.evidence_ceiling=0;s.level=unievent_record::Level::Close;s.chunk_raw_bytes=1;s.sync_stall=Duration::from_secs(2);
 let mut r=Recorder::open(shared.clone(),s,&mut Fast,[1;16],0,0).unwrap();r.source(&decl(),0).unwrap();
 // Use the public writer's unmarked observer for this negative fixture. The native worker marks legitimate
 // uncertainty between supervised boots after End, which is a different input.
 if scenario==2 {
  r.packet(&wire(1,Record::RawPacket(b"first")),1).unwrap();
  r.packet(&wire(2,Record::End{last_committed_seq:1,tail:Tail::Complete}),2).unwrap();
  r.termination(1,1,2,"session",3).unwrap();r.close(unievent_record::CloseReason::Stop,4).unwrap();
  let out=shared.0.lock().unwrap().clone();return out;
 }
 let mut r=SessionRecorder::new(r).unwrap();
 r.packet(1,&wire(1,Record::RawPacket(b"first")),now).unwrap();
 match scenario{
 0=>{r.lost(2,5,LostBy::Lane).unwrap();r.packet(3,&wire(3,Record::RawPacket(b"contradicts gap")),now).unwrap();}
 1=>{r.packet(2,&wire(2,Record::End{last_committed_seq:1,tail:Tail::Complete}),now).unwrap();r.lost(3,4,LostBy::Lane).unwrap();}
 _=>unreachable!()
 }
 r.close(&Reason::Stopped).unwrap();
 let out=shared.0.lock().unwrap().clone();out
}
#[test]fn review_gap_overlap_rejected_by_strict(){
 let bytes=archive(0);
 let r=unievent_record::recover(&bytes,Mode::Strict,&[],&[]);
 assert!(r.is_err(),"Strict accepted packet seq3 inside explicit lost seq2..5: {r:?}");
}
#[test]fn review_gap_overlap_rejected_by_stream(){
 let bytes=archive(0);let r=RecordedReplay::open(&bytes,ReplayLimits::default()).unwrap().collect::<Result<Vec<_>,_>>();
 assert!(r.is_err(),"streaming replay accepted packet seq3 inside explicit lost seq2..5");
}
#[test]fn review_gap_after_end_rejected_by_stream(){
 let bytes=archive(1);
 assert!(unievent_record::recover(&bytes,Mode::Strict,&[],&[]).is_err(),"oracle strict should reject gap after End");
 let r=RecordedReplay::open(&bytes,ReplayLimits::default()).unwrap().collect::<Result<Vec<_>,_>>();
 assert!(r.is_err(),"streaming replay accepted session gap after End");
}
#[test]fn review_termination_after_end_rejected_by_stream(){
 let bytes=archive(2);
 let decoded=unievent_record::recover(&bytes,Mode::PointInTime,&[],&[]).unwrap();
 assert!(decoded.records.iter().any(|r| matches!(&r.body,unievent_record::Body::Json{t,value} if t=="termination" && value.get("between_boots").is_none())),"negative fixture must contain an unmarked public termination");
 assert!(unievent_record::recover(&bytes,Mode::Strict,&[],&[]).is_err(),"oracle strict should reject termination after End");
 let r=RecordedReplay::open(&bytes,ReplayLimits::default()).unwrap().collect::<Result<Vec<_>,_>>();
 assert!(r.is_err(),"streaming replay accepted termination after End");
}

#[test]fn review_evt2_delayed_others_respects_watermark(){
 use unievent_backend::{Backend,Poll};
 use unievent_backend_replay::{Replay,Options,Mode};
 use unievent_raw::FormatSpec;
 use unievent_evt::{AnyDecoder,Decoder,EvtFormat,TimeBase,WordOrder};
 use unievent_core::Sink;
 struct Seen(Vec<i64>);impl Sink for Seen{
 fn cd_vector(&mut self,_:u16,_:u16,_:u8,t:i64,_:u32){self.0.push(t);}
 fn trigger(&mut self,t:i64,_:u8,_:bool){self.0.push(t);}
 fn others(&mut self,t:i64,_:u16,_:u32){self.0.push(t);}
 fn clock_epoch(&mut self,_:unievent_core::ClockEpoch,_:i64){}
 fn flush(&mut self){}
 }
 // Packet 1 ends in OTHERS, which the decoder carries until the next word.
 let words=[0x80000064u32,(63<<22)|1,0xe0000001,0x800000c8,1];
 let bytes:Vec<_>=words.into_iter().flat_map(u32::to_le_bytes).collect();
 let mut replay=Replay::open_format(&bytes,FormatSpec{format:EvtFormat::Evt2,geometry:None,word_order:WordOrder::Native},
 Options{stream:StreamId(9),boot:BootId(9),sensor:"test",window:64,max_packet:112,mode:Mode::Freewheel}).unwrap();
 let mut decoder=AnyDecoder::new(EvtFormat::Evt2,None,WordOrder::Native,TimeBase::Absolute);
 let mut wm=0u64;let mut bad=vec![];let mut spans=vec![];
 let bound=replay.contract().clock.lateness;
 assert!(replay.origins_iter().next().is_none(),"EVT2 exposed an origin without carried OTHERS state");
 while let Poll::Packet(p)=replay.poll(Instant::now()).unwrap(){
  match p.record{
   Record::RawPacket(raw)=>{let mut seen=Seen(vec![]);decoder.decode(raw,&mut seen);for t in seen.0{if (t as u64)<wm{bad.push((p.seq,t,wm,p.ticks));} if !p.ticks.is_some_and(|(lo,hi)|lo<=t as u64 && t as u64<=hi){spans.push((p.seq,t,p.ticks));}}},
   Record::Progress(Progress::Watermark{tick,..})=>wm=tick,
   _=>()
  }
 }
 assert!(bad.is_empty() && spans.is_empty() && bound==Some(63),"EVT2 delayed groups escaped span/watermark: bad={bad:?}, spans={spans:?}, bound={bound:?}");
}

fn frontier_archive(seq:u64,bare:bool)->Vec<u8>{
 let _runtime=unievent_record::seam::deterministic();
 let now=Instant::now();
 let shared=Shared(Arc::new(Mutex::new(Vec::new())));
 let mut s=Settings::default();s.storage.probe_bytes=4096;s.storage.frame_ceiling=1;s.storage.byte_ceiling=1;s.storage.evidence_ceiling=0;s.level=unievent_record::Level::Close;s.chunk_raw_bytes=1;s.sync_stall=Duration::from_secs(2);
 let mut r=Recorder::open(shared.clone(),s,&mut Fast,[2;16],0,0).unwrap();r.source(&decl(),0).unwrap();let mut r=SessionRecorder::new(r).unwrap();
 r.packet(1,&wire(1,Record::RawPacket(b"first")),now).unwrap();r.lost(2,5,LostBy::Lane).unwrap();
 let record=if bare {Record::Progress(Progress::Heartbeat)} else {Record::RawPacket(b"next")};
 r.packet(seq,&wire(seq,record),now).unwrap();
 if bare && seq==5 { r.packet(6,&wire(6,Record::RawPacket(b"past frontier")),now).unwrap(); }
 r.close(&Reason::Stopped).unwrap();let out=shared.0.lock().unwrap().clone();out
}
#[test]fn review_explicit_loss_frontier_preserves_bare_heartbeat_boundary(){
 for (seq,bare,valid) in [(5,true,true),(3,true,false),(5,false,false),(6,false,true)]{
  let bytes=frontier_archive(seq,bare);
  let strict=unievent_record::recover(&bytes,Mode::Strict,&[],&[]);
  let mut reader=RecordedReplay::open(&bytes,ReplayLimits::default()).unwrap();
  let stream=reader.by_ref().collect::<Result<Vec<_>,_>>();
  assert_eq!(strict.is_ok(),valid,"strict explicit frontier boundary: seq={seq}, bare={bare}, strict={strict:?}");
  assert_eq!(stream.is_ok(),valid,"stream explicit frontier boundary: seq={seq}, bare={bare}, stream={stream:?}");
  assert!(reader.next().is_none(),"frontier failure was not terminal");
 }
}
