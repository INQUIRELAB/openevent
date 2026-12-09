use std::io::Write;
use std::time::Instant;

use unievent_core::EventCD;
use unievent_filter_k::{Baf, Config, Filter, Neighbourhood, Roi, Window};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 9 {
        eprintln!("usage: baf_file events.bin width height dt min_support cross|block reps keep.out [mask.bin]");
        std::process::exit(2);
    }
    let bytes = std::fs::read(&a[1]).expect("events file");
    let width: u16 = a[2].parse().expect("width");
    let height: u16 = a[3].parse().expect("height");
    let dt: u32 = a[4].parse().expect("dt");
    let min_support: u8 = a[5].parse().expect("min_support");
    let neighbourhood = if a[6] == "cross" { Neighbourhood::Cross } else { Neighbourhood::Block };
    let reps: usize = a[7].parse().expect("reps");
    let mask: Option<Vec<u32>> = a.get(9).map(|p| {
        std::fs::read(p).expect("mask file").chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
    });
    let n = bytes.len() / 16;
    let mut ev = vec![EventCD::default(); n];
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), ev.as_mut_ptr() as *mut u8, n * 16) };
    let roi = Roi { x: 0, y: 0, width, height };
    let baf = Baf { neighbourhood, min_support, window: Window::Fixed { dt } };
    let mut keep = vec![false; n];
    let mut times = Vec::new();
    let mut counts = None;
    for _ in 0..reps.max(1) {
        let mut state = vec![0u64; Filter::<u64>::state_len(roi).expect("state")];
        let mut f = Filter::new(Config { roi, mask: mask.as_deref(), baf: Some(baf) }, &mut state).expect("config");
        let s = Instant::now();
        f.run(&ev, &mut keep).expect("run");
        times.push(s.elapsed().as_secs_f64());
        counts = Some(f.counts());
    }
    let out: Vec<u8> = keep.iter().map(|k| *k as u8).collect();
    std::fs::File::create(&a[8]).expect("keep out").write_all(&out).expect("write");
    let kept = out.iter().filter(|k| **k != 0).count();
    let c = counts.unwrap();
    let ts: Vec<String> = times.iter().map(|t| format!("{t:.6}")).collect();
    println!(
        "{{\"events\":{n},\"kept\":{kept},\"masked\":{},\"unsupported\":{},\"unsupported_uncertain\":{},\"undeclared_resets\":{},\"times_s\":[{}]}}",
        c.masked,
        c.unsupported,
        c.unsupported_uncertain,
        c.undeclared_resets,
        ts.join(",")
    );
}
