//! Whole-file exactness/timing driver: writes canonical EventCD bytes outside the timed interval.
use std::io::Write;
fn main()->Result<(),Box<dyn std::error::Error>> {
    let args:Vec<_>=std::env::args().collect();
    let path=args.get(1).ok_or("path required")?;
    let options:unievent_datasets::Options=serde_json::from_str(args.get(2).ok_or("JSON options required")?)?;
    let mut times=Vec::new();let mut last=None;
    for _ in 0..5 {
        let now=std::time::Instant::now();
        let r=unievent_datasets::open(path,options.clone())?;
        times.push(now.elapsed().as_secs_f64());last=Some(r);
    }
    let r=last.unwrap();
    if let Some(p)=args.get(3) {
        let mut f=std::io::BufWriter::new(std::fs::File::create(p)?);
        for i in 0..r.events.len(){let e=unievent_core::EventCD{x:r.events.x()[i],y:r.events.y()[i],p:r.events.p()[i] as i16,t:r.events.t()[i]};f.write_all(&e.to_le_bytes())?;}
        f.flush()?;
    }
    let mut sorted=times.clone();sorted.sort_by(f64::total_cmp);
    println!("{}",serde_json::json!({"events":r.events.len(),"format":r.format,"seconds":times,"median_seconds":sorted[2],"ledger":r.ledger.to_json()}));
    Ok(())
}
