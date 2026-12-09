//! Observe the temporal work at the actual public opened-file rows seam.
use super::*;
use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::{Arc,Mutex};
use std::thread::ThreadId;
pub(crate) struct Trace { pub(crate) counts: Mutex<HashMap<ThreadId,usize>> }
thread_local! { static ACTIVE: RefCell<Option<Arc<Trace>>> = const { RefCell::new(None) }; }
pub(crate) fn active()->Option<Arc<Trace>> {ACTIVE.with(|x|x.borrow().clone())}
pub(crate) fn record(trace:&Trace,n:usize) {*trace.counts.lock().unwrap().entry(std::thread::current().id()).or_default()+=n;}
pub(crate) fn caller_scan(n:usize) {if let Some(t)=active(){record(&t,n);}}
mod wire {include!("persistent_wire.rs");}
fn read(path:&std::path::Path,n:usize,trace:Option<Arc<Trace>>)->(Vec<(u16,u16,u8,i64)>,AedatCounters,String) {
 let mut r=Aedat4Reader::open(path).unwrap().with_workers(n).with_acquisition(AcquisitionId::durable(7779).unwrap()).unwrap();
 let stream=r.event_stream(None).unwrap().clone();assert_eq!(r.workers_for(&stream),n);
 let mut b=EventBatch::new(Geometry::new(100,100));ACTIVE.with(|x|*x.borrow_mut()=trace);
 r.decode_all(None,&mut SoaSink::new(&mut b)).unwrap();ACTIVE.with(|x|*x.borrow_mut()=None);
 ((0..b.len()).map(|i|(b.x()[i],b.y()[i],b.p()[i],b.t()[i])).collect(),r.counters,r.ledger().to_json())
}
#[test]
fn today_aedat_rows_timestamp_work_runs_on_workers() {
 let packets:Vec<_>=(0..40).map(|k| (0,(0..4096).map(|i|{let t=k*4096+i;if i==2 && k%7==0 {t-10} else if k==15 && i==0 {0} else {t}}).collect())).collect();
 let bytes=wire::file(&packets,false);
 let path=std::env::temp_dir().join(format!("event_vision_sdk_timestamp_rows_{}_{:?}.aedat4",std::process::id(),std::thread::current().id()));
 struct Remove(std::path::PathBuf);impl Drop for Remove {fn drop(&mut self){let _=std::fs::remove_file(&self.0);}}
 let _remove=Remove(path.clone());let mut f=std::fs::OpenOptions::new().write(true).create_new(true).open(&path).unwrap();std::io::Write::write_all(&mut f,&bytes).unwrap();drop(f);
 let expected=read(&path,1,None);let trace=Arc::new(Trace{counts:Mutex::new(HashMap::new())});let caller=std::thread::current().id();
 let actual=read(&path,3,Some(trace.clone()));assert_eq!(actual,expected,"temporal summary changed public events, counters or ledger");
 let counts=trace.counts.lock().unwrap();let caller_rows=*counts.get(&caller).unwrap_or(&0);let worker_rows:usize=counts.iter().filter(|(id,_)|**id!=caller).map(|(_,n)|*n).sum();
 assert_eq!(caller_rows,4096,"AEDAT_TIMESTAMPS_MUST_BE_OBSERVED_ON_ROW_WORKERS: caller scanned rows after startup");
 assert_eq!(worker_rows,39*4096,"AEDAT_TIMESTAMPS_MUST_BE_OBSERVED_ON_ROW_WORKERS: worker temporal observations missing");
}
fn read_records(path:&std::path::Path,n:usize,trace:Option<Arc<Trace>>)->(Vec<(u16,u16,i16,i64)>,AedatCounters,String) {
 let mut r=Aedat4Reader::open(path).unwrap().with_workers(n).with_acquisition(AcquisitionId::durable(7779).unwrap()).unwrap();
 let stream=r.event_stream(None).unwrap().clone();assert_eq!(r.workers_for(&stream),n);
 let mut rows=Vec::new();ACTIVE.with(|x|*x.borrow_mut()=trace);
 r.decode_all(None,&mut unievent_core::sink::AosBatch::new(|ev:&[EventCD]|rows.extend(ev.iter().map(|e|(e.x,e.y,e.p,e.t))))).unwrap();ACTIVE.with(|x|*x.borrow_mut()=None);
 (rows,r.counters,r.ledger().to_json())
}
#[test]
fn today_aedat_direct_timestamp_work_runs_on_workers() {
 let packets:Vec<_>=(0..40).map(|k| (0,(0..4096).map(|i|{let t=k*4096+i;if i==2 && k%7==0 {t-10} else if k==15 && i==0 {0} else {t}}).collect())).collect();
 let bytes=wire::file(&packets,false);
 let path=std::env::temp_dir().join(format!("event_vision_sdk_timestamp_direct_{}_{:?}.aedat4",std::process::id(),std::thread::current().id()));
 struct Remove(std::path::PathBuf);impl Drop for Remove {fn drop(&mut self){let _=std::fs::remove_file(&self.0);}}
 let _remove=Remove(path.clone());let mut f=std::fs::OpenOptions::new().write(true).create_new(true).open(&path).unwrap();std::io::Write::write_all(&mut f,&bytes).unwrap();drop(f);
 let expected=read_records(&path,1,None);let trace=Arc::new(Trace{counts:Mutex::new(HashMap::new())});let caller=std::thread::current().id();
 let actual=read_records(&path,3,Some(trace.clone()));assert_eq!(actual,expected,"direct worker conversion changed public events, counters or ledger");
 let counts=trace.counts.lock().unwrap();let caller_rows=*counts.get(&caller).unwrap_or(&0);let worker_rows:usize=counts.iter().filter(|(id,_)|**id!=caller).map(|(_,n)|*n).sum();
 assert_eq!(caller_rows,4096,"AEDAT_DIRECT_TIMESTAMPS_MUST_BE_OBSERVED_ON_WORKERS: caller scanned records after startup");
 assert_eq!(worker_rows,39*4096,"AEDAT_DIRECT_TIMESTAMPS_MUST_BE_OBSERVED_ON_WORKERS: worker temporal observations missing");
}
