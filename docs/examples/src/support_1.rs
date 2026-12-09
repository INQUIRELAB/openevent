//! What this build of the SDK holds on this machine: the target it was built for, the event layout it shares with
//! OpenEB, whether the live V4L2 path is compiled in, and one file read to show that file support works here.
//!
//! usage: support_1 <file.raw>   (for example crates/unievent-backend-genx320/fixtures/hand_wave2_slice.raw)

use unievent_core::EventCD;
use unievent_raw::RawReader;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args().nth(1).ok_or("usage: support_1 <file.raw>")?;
    let endian = if cfg!(target_endian = "little") { "little" } else { "big" };
    println!("target:     {} {}, {}-bit pointers, {endian}-endian", std::env::consts::OS, std::env::consts::ARCH, usize::BITS);
    println!("EventCD:    {} bytes, alignment {}", std::mem::size_of::<EventCD>(), std::mem::align_of::<EventCD>());
    println!("live V4L2:  {}", if cfg!(target_os = "linux") { "compiled in (unievent_backend_genx320::v4l2)" } else { "not compiled: Linux only" });

    let mut reader = RawReader::open(&path)?;
    let format = reader.spec.format;
    let (batch, ledger) = reader.read_all()?;
    println!("file read:  {format:?}, {} events, lost {:?}", batch.len(), ledger.events_lost());
    Ok(())
}
