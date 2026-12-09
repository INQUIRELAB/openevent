//! Packet-level failures: what `Packet::decode` refuses (`WireError`), what admission refuses against the
//! declaration and the packets before it (`Violation`), what it reports as a loss instead (a seq gap), and what
//! `Admission::resume` refuses (`Unreachable`). Each refusal also has the archive's numeric code. Synthetic backend.

use std::time::Instant;
use unievent_backend::{Backend, Poll};
use unievent_backend_synthetic::{Options, Synthetic};
use unievent_contract::{Admission, Packet, Record, Verdict};
use unievent_core::BootId;
use unievent_record::{violation_code, wire_code};

fn kind(p: &Packet) -> &'static str {
    match p.record {
        Record::RawPacket(_) => "RawPacket",
        Record::Decoded(_) => "Decoded",
        Record::Trigger(_) => "Trigger",
        Record::Aux { .. } => "Aux",
        Record::Config(_) => "Config",
        Record::Clock { .. } => "Clock",
        Record::Progress(_) => "Progress",
        Record::End { .. } => "End",
    }
}

fn verdict(v: Verdict) -> String {
    match v {
        Verdict::Refused(x) => format!("Refused({x:?}), code {:#06x}", violation_code(&x)),
        ok => format!("{ok:?}"),
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Every packet of a short synthetic run, encoded as wire bytes.
    let mut s = Synthetic::new(Options { windows: 2, reset_at: None, ..Options::default() })?;
    let decl = s.contract();
    let mut wire: Vec<Vec<u8>> = Vec::new();
    loop {
        match s.poll(Instant::now())? {
            Poll::Packet(p) => {
                let mut b = vec![0; p.wire_len().map_err(|e| format!("{e:?}"))?];
                p.encode(&mut b).map_err(|e| format!("{e:?}"))?;
                wire.push(b);
            }
            Poll::Pending => {}
            Poll::Ended => break,
        }
    }
    let packets: Vec<Packet> = wire.iter().map(|b| Packet::decode(b)).collect::<Result<_, _>>().map_err(|e| format!("{e:?}"))?;
    println!("{} packets: {}", packets.len(), packets.iter().map(|p| format!("{}:{}", p.seq, kind(p))).collect::<Vec<_>>().join(" "));

    println!("1. Packet::decode on damaged bytes (WireError):");
    let d = wire.iter().zip(&packets).find(|(_, p)| kind(p) == "Decoded").map(|(b, _)| b.clone()).ok_or("no Decoded packet")?;
    let show = |what: &str, b: &[u8]| match Packet::decode(b) {
        Ok(p) => println!("  {what:<28} Ok(seq {})", p.seq),
        Err(e) => println!("  {what:<28} {e:?}, code {:#06x}", wire_code(&e)),
    };
    show("first 40 bytes only", &d[..40]);
    let mut b = d.clone();
    b[0] ^= 0xFF;
    show("magic byte changed", &b);
    let mut b = d.clone();
    b[4] = 9;
    show("version 9", &b);
    let mut b = d.clone();
    let n = b.len();
    b[n - 6] ^= 1;
    show("payload byte changed", &b);
    show("undamaged", &d);

    println!("2. Admission against the declaration and the packets before it:");
    let mut a = Admission::new(&decl);
    for p in &packets[..3] {
        println!("  seq {} {:<10} {}", p.seq, kind(p), verdict(a.admit(p)));
    }
    let again = packets[2];
    println!("  seq {} again          {}", again.seq, verdict(a.admit(&again)));
    let other_boot = Packet { boot: BootId(7), ..packets[3] };
    println!("  seq {} from boot 7    {}", other_boot.seq, verdict(a.admit(&other_boot)));
    let other_decl = Packet { contract: 0x1234, ..packets[3] };
    println!("  seq {} other digest   {}", other_decl.seq, verdict(a.admit(&other_decl)));
    let skip = packets[6];
    println!("  seq {} (seqs {}..={} never arrive) {}", skip.seq, packets[3].seq, skip.seq - 1, verdict(a.admit(&skip)));

    println!("3. Admission::resume from a stored state (Unreachable):");
    let now = a.state();
    let back = unievent_contract::AdmissionState { seq: now.seq - 1, ..now };
    println!("  seq goes back:                       {:?}", a.resume(back, 1, 0, 0).err());
    let ahead = unievent_contract::AdmissionState { seq: now.seq + 3, ..now };
    println!("  3 seqs passed, 0 records shed:       {:?}", a.resume(ahead, 0, 0, 0).err());
    println!("  3 seqs passed, 3 records shed:       {:?}", a.resume(ahead, 3, 0, 0).map(|r| r.state().seq));
    Ok(())
}
