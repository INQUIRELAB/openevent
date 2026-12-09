//! Public-read guard for packet-payload allocations, including a proven coalesced NONE window.
use std::alloc::{GlobalAlloc,Layout,System};
use std::{cell::Cell,io::{Read,Seek,SeekFrom},rc::Rc};
use std::sync::atomic::{AtomicBool,AtomicUsize,Ordering};
use unievent_aedat::Aedat4Reader;
use unievent_evidence::AcquisitionId;

struct CountPayload;
static ACTIVE:AtomicBool=AtomicBool::new(false);
static PAYLOAD_SIZE:AtomicUsize=AtomicUsize::new(0);
static ALLOCATIONS:AtomicUsize=AtomicUsize::new(0);
fn observed(layout:Layout){
    if ACTIVE.load(Ordering::Relaxed)&&layout.size()==PAYLOAD_SIZE.load(Ordering::Relaxed){
        ALLOCATIONS.fetch_add(1,Ordering::Relaxed);
    }
}
unsafe impl GlobalAlloc for CountPayload{
    unsafe fn alloc(&self,layout:Layout)->*mut u8{observed(layout);unsafe{System.alloc(layout)}}
    unsafe fn alloc_zeroed(&self,layout:Layout)->*mut u8{observed(layout);unsafe{System.alloc_zeroed(layout)}}
    unsafe fn dealloc(&self,p:*mut u8,layout:Layout){unsafe{System.dealloc(p,layout)}}
    unsafe fn realloc(&self,p:*mut u8,old:Layout,new_size:usize)->*mut u8{
        if let Ok(layout)=Layout::from_size_align(new_size,old.align()){observed(layout);}
        unsafe{System.realloc(p,old,new_size)}
    }
}
#[global_allocator]static ALLOCATOR:CountPayload=CountPayload;
mod wire{include!("../src/persistent_wire.rs");}
struct Reads<R>{inner:R,maximum:Rc<Cell<usize>>}
impl<R:Read> Read for Reads<R>{
    fn read(&mut self,out:&mut[u8])->std::io::Result<usize>{self.maximum.set(self.maximum.get().max(out.len()));self.inner.read(out)}
}
impl<R:Seek> Seek for Reads<R>{
    fn seek(&mut self,to:SeekFrom)->std::io::Result<u64>{self.inner.seek(to)}
}

#[test]
fn today_aedat_public_read_avoids_packet_payload_allocations(){
    // Two 32,040-byte packets and their headers fit inside64KiB;40packets exceed the parallel cutoff.
    check(2000,true);
    // Keep the original >64KiB payload case too. Leading packet headers can still make it a subrange.
    check(4096,false);
}
fn check(per_packet:usize,coalesced:bool){
    let packets:Vec<_>=(0..40).map(|k|(0,(0..per_packet).map(|i|(k*per_packet+i)as i64).collect())).collect();
    let bytes=wire::file(&packets,false);
    let maximum=Rc::new(Cell::new(0));
    let source=Reads{inner:std::io::Cursor::new(bytes),maximum:maximum.clone()};
    let mut reader=Aedat4Reader::new(source).unwrap().with_workers(4)
        .with_acquisition(AcquisitionId::durable(777).unwrap()).unwrap();
    let stream=reader.event_stream(None).unwrap().clone();
    assert_eq!(reader.workers_for(&stream),4,"fixture must enter whole parallel path");
    let sizes:Vec<_>=reader.packets.iter().filter(|p|p.stream==stream.id).map(|p|p.size as usize).collect();
    assert_eq!(sizes.len(),40);
    assert!(sizes.iter().all(|&n|n==sizes[0]));
    assert!(sizes.iter().sum::<usize>()>1<<20,"production worker policy requires at least1MiB");
    maximum.set(0);
    PAYLOAD_SIZE.store(sizes[0],Ordering::SeqCst);
    ALLOCATIONS.store(0,Ordering::SeqCst);
    ACTIVE.store(true,Ordering::SeqCst);
    let result=reader.read_all(None);
    ACTIVE.store(false,Ordering::SeqCst);
    let allocations=ALLOCATIONS.load(Ordering::SeqCst);
    let(batch,_)=result.unwrap();
    assert_eq!(batch.len(),40*per_packet);
    assert_eq!(reader.counters.packets,40);
    assert_eq!(batch.t()[0],0);
    assert_eq!(batch.t()[batch.len()-1],(40*per_packet-1)as i64);
    if coalesced{assert!(maximum.get()>=2*sizes[0],"fixture did not coalesce two packet payloads: max read={} payload={}",maximum.get(),sizes[0]);}
    println!("public input guard: per_packet={per_packet} payload={} maximum_read={} allocations={allocations}",sizes[0],maximum.get());
    assert_eq!(allocations,0,"whole traversal allocated per-job packet payload buffers: size={} allocations={}",sizes[0],allocations);
}
