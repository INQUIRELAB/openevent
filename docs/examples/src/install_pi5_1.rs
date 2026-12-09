//! Checks what `event-vision-sdk capture` needs on this machine, without streaming. It takes the same options as the CLI's
//! live commands. Each device node is opened as the CLI opens it and closed again; nothing is configured and no
//! `sudo` is started.
//!
//! usage: install_pi5_1 [--dev PATH] [--profile FILE] [--i2c PATH|none] [--csi2-regs PATH|none]

/// Opens `path` (read-write when `rw`) and prints one line; true when it opened.
fn check(name: &str, path: &str, rw: bool, needed: &str) -> bool {
    match std::fs::OpenOptions::new().read(true).write(rw).open(path) {
        Ok(_) => {
            println!("{name:<9} ok       {path}");
            true
        }
        Err(e) => {
            println!("{name:<9} MISSING  {path}: {e} ({needed})");
            false
        }
    }
}

/// The entries of a directory, sorted, or `None` when it cannot be listed.
fn list(dir: &str) -> Option<Vec<String>> {
    let mut v: Vec<String> = std::fs::read_dir(dir).ok()?.flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect();
    v.sort();
    Some(v)
}

/// The CLI's default register bus (`v4l2::I2C_BUS`, the Pi 5 camera connector's).
#[cfg(target_os = "linux")]
const I2C_BUS: &str = unievent_backend_genx320::v4l2::I2C_BUS;
#[cfg(not(target_os = "linux"))]
const I2C_BUS: &str = "/dev/i2c-10";

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let opt = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    let dev = opt("--dev").unwrap_or_else(|| "/dev/video0".into());
    println!("os        {} {}", std::env::consts::OS, std::env::consts::ARCH);

    // Discovery: the V4L2 devices and their driver names, and the DMA-BUF heaps.
    match list("/sys/class/video4linux") {
        Some(v) if !v.is_empty() => {
            for d in v {
                let name = std::fs::read_to_string(format!("/sys/class/video4linux/{d}/name")).unwrap_or_default();
                println!("found     /dev/{d}: {}", name.trim());
            }
        }
        _ => println!("found     no V4L2 device (/sys/class/video4linux)"),
    }
    match list("/dev/dma_heap") {
        Some(v) if !v.is_empty() => println!("found     heaps in /dev/dma_heap: {}", v.join(", ")),
        _ => println!("found     no DMA-BUF heap (/dev/dma_heap)"),
    }

    // The capture heap, as the CLI picks it: a profile's transport.v4l2_heap, else the GenX320 default.
    let table = unievent_profile::genx320();
    let resolved = match opt("--profile") {
        Some(p) => unievent_profile::resolve(&std::fs::read_to_string(&p)?, &table),
        None => unievent_profile::Resolved::defaults(&table),
    };
    let resolved = resolved.map_err(|e| format!("profile: {e:?}"))?;
    let heap = unievent_backend_genx320::heap_path(resolved.v4l2_heap());

    let mut missing = 0;
    missing += !check("video", &dev, true, "required: the V4L2 capture device, --dev") as u32;
    missing += !check("heap", &heap, false, "required: the DMA-BUF heap, a profile's transport.v4l2_heap") as u32;
    // The sensor's registers: optional, because event-vision-sdk capture requests no configuration.
    match opt("--i2c").unwrap_or_else(|| I2C_BUS.into()).as_str() {
        "none" => println!("i2c       off      --i2c none: configuration requests are refused"),
        p => _ = check("i2c", p, true, "optional: without it, configuration requests are refused"),
    }
    // The receiver's discard counters: optional, but without them the ledger cannot rule out receiver drops.
    match opt("--csi2-regs") {
        Some(p) if p == "none" => println!("receiver  off      --csi2-regs none: receiver drops are recorded as Capture / Unknown"),
        p => {
            let regs = p.map_or_else(unievent_capture::csi2::find_regs, std::path::PathBuf::from);
            let path = regs.display().to_string();
            _ = check("receiver", &path, false, "optional: pass --receiver-helper to permit sudo -n, or --csi2-regs none");
        }
    }
    if missing > 0 {
        println!("result    {missing} required item(s) missing: live capture cannot start");
        std::process::exit(1);
    }
    println!("result    the required device nodes open");
    Ok(())
}
