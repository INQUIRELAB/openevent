//! How the SDK turns two readings of the rp1-cfe receiver's discard registers into a count of new discards. The
//! register text below is written into the program to show the rules; it was not read from a device.
//!
//! usage: linux_live_2

use unievent_capture::csi2::{Snapshot, NAMES};

/// The four registers as debugfs prints them: bits 23..0 count, 29..24 data type, 31..30 virtual channel.
fn regs(overflow: u32, inactive: u32, unmatched: u32, len_limit: u32) -> String {
    format!(
        "CSI2_DISCARDS_OVERFLOW 0x{overflow:08x}\nCSI2_DISCARDS_INACTIVE 0x{inactive:08x}\nCSI2_DISCARDS_UNMATCHED 0x{unmatched:08x}\nCSI2_DISCARDS_LEN_LIMIT 0x{len_limit:08x}\n"
    )
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cases = [
        ("count rose by 3", regs(10, 0, 0, 0), regs(13, 0, 0, 0)),
        ("count wrapped past 2^24", regs(0x00ff_fff0, 0, 0, 0), regs(0x0000_0005, 0, 0, 0)),
        ("count unchanged, data type changed", regs(0, 0, 0x2a00_0007, 0), regs(0, 0, 0x1e00_0007, 0)),
        ("count stuck at 0xFFFFFF", regs(0x00ff_fff0, 0, 0, 0), regs(0x00ff_ffff, 0, 0, 0)),
    ];
    for (what, before, after) in &cases {
        let (a, b) = (Snapshot::parse(before)?, Snapshot::parse(after)?);
        println!("{what}:");
        for (i, name) in NAMES.iter().enumerate() {
            let d = a.delta(&b, i);
            if d.new > 0 || d.saturated {
                println!("  {name:<9} new {:<3} count_delta {:<3} dt_vc_changed {:<5} saturated {:<5} at_least {}", d.new, d.count_delta, d.dt_vc_changed, d.saturated, d.at_least);
            }
        }
    }
    let missing = "CSI2_DISCARDS_OVERFLOW 0x0\nCSI2_DISCARDS_INACTIVE 0x0\nCSI2_DISCARDS_UNMATCHED 0x0\n";
    println!("a reading without LEN_LIMIT: {:?}", Snapshot::parse(missing));
    Ok(())
}
