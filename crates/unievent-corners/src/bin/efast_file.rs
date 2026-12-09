use std::path::PathBuf;
use std::time::Instant;

use unievent_corners::stream::{efast_col_dir_to_file, efast_davis_txt_to_file, efast_raw_to_file};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 5 {
        eprintln!("usage: efast_file <source> <width> <height> <flags_out>");
        std::process::exit(2);
    }
    let src = PathBuf::from(&args[1]);
    let w: usize = args[2].parse().expect("width");
    let h: usize = args[3].parse().expect("height");
    let out = PathBuf::from(&args[4]);
    let t0 = Instant::now();
    let (events, corners) = if src.is_dir() {
        efast_col_dir_to_file(&src, w, h, &out).expect("col_dir")
    } else if src.extension().and_then(|s| s.to_str()) == Some("raw") {
        let (n, c, _, _) = efast_raw_to_file(&src, &out).expect("raw");
        (n, c)
    } else {
        efast_davis_txt_to_file(&src, w, h, &out).expect("txt")
    };
    let s = t0.elapsed().as_secs_f64();
    println!(
        "{{\"events\":{},\"corners\":{},\"W\":{},\"H\":{},\"seconds\":{:.6},\"mev_s\":{:.5}}}",
        events,
        corners,
        w,
        h,
        s,
        events as f64 / s / 1e6
    );
}
