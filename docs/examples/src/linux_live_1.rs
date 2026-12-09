//! Asks the SDK's own live openers what they can reach on this machine and prints what each one answers. It opens the
//! V4L2 device the way `event-vision-sdk capture` does, so on a machine with a camera it starts streaming for a moment and
//! stops again. It never starts the `sudo` helper for the receiver counters: it only looks for their file.
//!
//! usage: linux_live_1 [--dev PATH]...   (default /dev/video0; repeat --dev to try several)

#[cfg(not(target_os = "linux"))]
fn main() {
    println!("the V4L2 capture path is built on Linux only: unievent_backend_genx320::v4l2 is absent here");
}

#[cfg(target_os = "linux")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use unievent_backend_genx320::heap_path;
    use unievent_backend_genx320::v4l2::{I2c, V4l2Device, I2C_BUS};
    use unievent_capture::csi2;

    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut devs: Vec<String> = args.windows(2).filter(|w| w[0] == "--dev").map(|w| w[1].clone()).collect();
    if devs.is_empty() {
        devs.push("/dev/video0".into());
    }

    // The DMA-BUF heap comes from the profile: its transport.v4l2_heap, a name under /dev/dma_heap or a path.
    let table = unievent_profile::genx320();
    let default = unievent_profile::Resolved::defaults(&table).map_err(|e| format!("{e:?}"))?;
    let heap = heap_path(default.v4l2_heap());
    println!("heap, default profile:      {heap} (exists: {})", std::path::Path::new(&heap).exists());
    let text = "schema_version = 1\n[device]\nbackend = \"genx320\"\n[transport]\nv4l2_heap = \"system\"\n";
    match unievent_profile::resolve(text, &table) {
        Ok(r) => println!("heap, v4l2_heap = \"system\": {}", heap_path(r.v4l2_heap())),
        Err(e) => println!("heap, v4l2_heap = \"system\": refused, {e:?}"),
    }

    // The capture device, opened as the CLI opens it: 4 buffers here instead of the CLI's 32.
    for dev in &devs {
        match V4l2Device::open(dev, 4, &heap, None) {
            Ok(d) => {
                let s = d.stream().expect("an opened device streams");
                println!("video {dev}: streaming, {} buffers of {} bytes", s.buffer_count(), s.buffer_bytes);
                match s.identity() {
                    Ok(id) => println!("  identity: {:?}", id.versions),
                    Err(e) => println!("  identity: unreadable, {e}"),
                }
            }
            Err(e) => println!("video {dev}: {e} [{:?}]", e.kind()),
        }
    }

    // The sensor's registers: optional. Without them every configuration request is refused.
    match I2c::open(I2C_BUS) {
        Ok(_) => println!("i2c {I2C_BUS}: open"),
        Err(e) => println!("i2c {I2C_BUS}: {e} [{:?}]", e.kind()),
    }

    // The receiver's discard counters: rp1-cfe's debugfs file. Only its path is looked up here.
    let regs = csi2::find_regs();
    let found = regs.exists();
    println!("receiver counters: {} (exists: {found})", regs.display());
    if !found {
        println!("  without it the CLI starts `sudo -n` to read it; pass --csi2-regs none to skip the counters");
    }
    Ok(())
}
