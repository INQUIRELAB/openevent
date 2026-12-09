use unievent_backend_video::{capture, Options};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args().nth(1).unwrap_or_else(|| {
        eprintln!("usage: simulate_1 <video file or image folder>");
        std::process::exit(1);
    });
    let options = Options::parse("preset=davis346,seed=1")?;
    let out = std::env::temp_dir().join(format!("event-vision-sdk-simulate-1-{}.raw", std::process::id()));
    let c = capture::capture(std::path::Path::new(&path), options, Some(&out), None, 64)?;
    std::fs::remove_file(&out)?;
    println!("geometry:       {}x{}", c.width, c.height);
    println!("events:         {} (ON {}, OFF {})", c.events, c.on, c.off);
    println!("time range:     {} .. {} us", c.first_t.unwrap_or(0), c.last_t.unwrap_or(0));
    println!("backward steps: {}", c.backward_steps);
    println!("lane lost:      {}", c.lost);
    println!("ledger clean:   {}", c.clean);
    Ok(())
}
