use std::io::Write;
use std::time::{SystemTime, UNIX_EPOCH};

use unievent_ros2::{Geometry, PacketFill, Subscriber};

fn now_ns() -> i64 {
    SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos() as i64
}

fn digest(t: &[u32]) -> (u64, u64) {
    let (mut s, mut h) = (0u64, 0u64);
    for (i, &v) in t.iter().enumerate() {
        if v != 0 {
            let mut z = (i as u64).wrapping_mul(0x9E3779B97F4A7C15).wrapping_add(0x632BE59BD9B4E019);
            z = (z ^ (z >> 31)).wrapping_mul(0xBF58476D1CE4E5B9);
            z ^= z >> 29;
            s = s.wrapping_add(u64::from(v));
            h = h.wrapping_add(z.wrapping_mul(u64::from(v)));
        }
    }
    (s, h)
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let out = a.get(1).cloned().unwrap_or_else(|| "rust.csv".into());
    let check = a.get(2).is_some_and(|s| s != "0");
    let domain: u16 = std::env::var("ROS_DOMAIN_ID").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
    let mut f = PacketFill::new(0, Geometry { width: 1280, height: 720, bins: 10, window_us: 50_000 }, 64 << 20).unwrap_or_else(|e| panic!("PacketFill: {e}"));
    let live: u32 = std::env::var("PF_LIVE").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
    f.set_live(live);
    let sub = Subscriber::new(domain, "events", 20000).unwrap_or_else(|e| panic!("Subscriber: {e}"));
    let mut host = if check { vec![0u32; f.tensor_len()] } else { Vec::new() };
    let mut recs = Vec::with_capacity(1 << 20);
    let mut digs = Vec::new();
    loop {
        let Some(m) = sub.take().unwrap_or_else(|e| panic!("{e}")) else { continue };
        let recv = now_ns();
        if m.encoding == "end" {
            break;
        }
        let pubt = i64::from(m.header.stamp.sec) * 1_000_000_000 + i64::from(m.header.stamp.nanosec);
        let e0 = f.events() + f.dropped();
        let closed = f.push(&m.events).unwrap_or_else(|e| panic!("push: {e}"));
        let ready = now_ns();
        if check {
            for &k in &closed {
                f.read(k, &mut host).unwrap_or_else(|e| panic!("read: {e}"));
                let (s, h) = digest(&host);
                digs.push((k, s, h));
            }
        }
        recs.push((m.seq, m.events.len(), f.events() + f.dropped() - e0, pubt, recv, ready, closed.len()));
    }
    f.stop().unwrap_or_else(|e| panic!("stop: {e}"));
    let mut o = std::io::BufWriter::new(std::fs::File::create(&out).unwrap());
    writeln!(o, "seq,bytes,events,pub_ns,recv_ns,ready_ns,closed").unwrap();
    for r in &recs {
        writeln!(o, "{},{},{},{},{},{},{}", r.0, r.1, r.2, r.3, r.4, r.5, r.6).unwrap();
    }
    if check {
        let mut d = std::io::BufWriter::new(std::fs::File::create(format!("{out}.dig")).unwrap());
        writeln!(d, "k,sum,hash").unwrap();
        for x in &digs {
            writeln!(d, "{},{},{}", x.0, x.1, x.2).unwrap();
        }
    }
    eprintln!("mode {} packets {} events {} drops {} windows {}", if live > 0 { "rlive" } else { "rust" }, recs.len(), f.events(), f.dropped(), digs.len());
}
