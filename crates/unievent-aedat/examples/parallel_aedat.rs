
//! Matched whole-file SoA retention / materialized AoS chunk benchmark.
use std::time::Instant;
use std::hint::black_box;
use std::io::Write;
use unievent_core::{AosBatch,EventCD};
fn main() {
    let args:Vec<_>=std::env::args().collect();
    let (file,mode)=(&args[1],&args[2]);
    let reps:usize=args[3].parse().unwrap();
    let mut last=None;
    let (mut events,mut tsum)=(0usize,0i64);
    let start=Instant::now();
    for _ in 0..reps {
        drop(last.take());
        let mut rd=unievent_aedat::Aedat4Reader::open(file).unwrap();
        if mode=="whole" {
            last=Some(rd.read_all(None).unwrap().0);
        } else {
            events=0; tsum=0;
            let mut sink=AosBatch::new(|batch:&[EventCD]| {
                events+=batch.len();
                tsum=tsum.wrapping_add(batch.iter().fold(0i64,|s,e|s.wrapping_add(e.t)));
                black_box(batch);
            });
            rd.decode_all(None,&mut sink).unwrap();
        }
        black_box(&rd.counters);
    }
    let seconds=start.elapsed().as_secs_f64();
    if let Some(batch)=last.as_ref() {
        events=batch.len(); tsum=batch.t().iter().fold(0i64,|s,&t|s.wrapping_add(t));
    }
    println!("{{\"events\":{events},\"tsum\":{tsum},\"reps\":{reps},\"seconds\":{seconds:.9}}}");
    if let Some(path)=args.get(4) {
        let mut output=std::fs::File::create(path).unwrap();
        if let Some(batch)=last { for i in 0..batch.len() { output.write_all(&EventCD{x:batch.x()[i],y:batch.y()[i],p:batch.p()[i] as i16,t:batch.t()[i]}.to_le_bytes()).unwrap(); } }
        else {
            let mut rd=unievent_aedat::Aedat4Reader::open(file).unwrap();
            let mut sink=AosBatch::new(|batch:&[EventCD]| { for e in batch { output.write_all(&e.to_le_bytes()).unwrap(); } });
            rd.decode_all(None,&mut sink).unwrap();
        }
    }
}
