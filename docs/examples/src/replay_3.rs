use unievent_backend_replay::{RecordedReplay, ReplayLimits};
use unievent_contract::Packet;
use unievent_record::Body;

/// Streams the deliveries an archive holds, as they were recorded; prints one line per record when `each`.
fn deliveries(bytes: &[u8], each: bool) {
    let mut replay = match RecordedReplay::open(bytes, ReplayLimits::default()) {
        Ok(r) => r,
        Err(e) => return println!("  refused: {e}"),
    };
    let (mut boots, mut n, mut last) = (Vec::new(), 0u64, 0u64);
    for item in &mut replay {
        let rec = match item {
            Ok(rec) => rec,
            Err(e) => {
                println!("  stopped: {:?}: {e}", e.kind());
                break;
            }
        };
        let what = match &rec.body {
            Body::Packet { stream, boot, seq, bytes, .. } => {
                if !boots.contains(&(*stream, *boot)) {
                    boots.push((*stream, *boot));
                }
                let record = Packet::decode(bytes).map(|p| record_name(&p)).unwrap_or("undecodable");
                format!("packet {stream}/{boot} seq {seq}: {record}, {} bytes", bytes.len())
            }
            Body::Refused { code, frame, .. } => format!("refused frame, code {code:#06x}, {} bytes", frame.len()),
            Body::Json { t, .. } => format!("evidence {t}"),
            Body::Meta { name, .. } => format!("metadata {name}"),
        };
        let flag = if rec.unverified { " (unverified)" } else { "" };
        (n, last) = (n + 1, rec.ord);
        if each {
            println!("  {:>3}. {what}{flag}", rec.ord);
        }
    }
    println!("  {n} records, the last one ord {last}");
    for (stream, boot) in boots {
        println!("  boot {stream}/{boot}: uncertain {:?}", replay.uncertain(stream, boot));
    }
}

fn record_name(p: &Packet) -> &'static str {
    use unievent_contract::Record::*;
    match p.record {
        RawPacket(_) => "RawPacket",
        Decoded(_) => "Decoded",
        Trigger(_) => "Trigger",
        Aux { .. } => "Aux",
        Config(_) => "Config",
        Clock { .. } => "Clock",
        Progress(_) => "Progress",
        End { .. } => "End",
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args().nth(1).unwrap_or_else(|| {
        eprintln!("usage: replay_3 <archive.mcap>");
        std::process::exit(1);
    });
    let bytes = std::fs::read(&path)?;
    println!("whole archive ({} bytes):", bytes.len());
    deliveries(&bytes, true);
    let cut = bytes.len() * 2 / 3;
    println!("the first {cut} bytes only:");
    deliveries(&bytes[..cut], false);
    Ok(())
}
