use unievent_gpu::host::{Geometry, GpuRecording, Histogram};
use unievent_gpu::Format;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let raw = std::fs::read(&a[1]).unwrap();
    let mut at = 0usize;
    while at < raw.len() && raw[at] == b'%' {
        at += raw[at..].iter().position(|&b| b == b'\n').unwrap() + 1;
    }
    let body = &raw[at..at + (raw.len() - at) / 2 * 2];
    let w0: Vec<u16> = body.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
    let (wd, ht): (u32, u32) = (a[2].parse().unwrap(), a[3].parse().unwrap());
    let mut mid = w0.len() / 2;
    while !(w0[mid] >> 12 == 8 && w0[mid + 1] >> 12 == 6) {
        mid += 1;
    }
    let hprev = (0..mid).rev().find(|&i| w0[i] >> 12 == 8).map(|i| (w0[i] & 0xFFF) as u32).unwrap();
    let a0 = ((w0[mid] & 0xFFF) as u32 + 4096 - hprev) % 4096;
    for m in [0u32, 1, 2047, 2048, 2049, 3000, 4095, 4096, 6000] {
        let mut w = w0.clone();
        for v in w[mid..].iter_mut() {
            if *v >> 12 == 8 {
                *v = 0x8000 | (((*v & 0xFFF) as u32 + m) & 0xFFF) as u16;
            }
        }
        let bytes: Vec<u8> = w.iter().flat_map(|v| v.to_le_bytes()).collect();
        let g = Geometry { sensor_height: ht, sensor_width: wd, height: ht, width: wd, downsample: 1 };
        let h = Histogram { bins: 10, cutoff: 10, closed: false, window_us: 50_000 };
        let r = GpuRecording::open(0, &[], &bytes, Format::Evt3, &g, &h).unwrap();
        match r {
            Ok(rec) => println!("{{\"shift_ticks\":{},\"true_adv_ticks\":{},\"gpu\":\"windows\",\"windows\":{},\"events\":{},\"pause_hypothesis_holds\":{},\"ptx\":{}}}", m, a0 + m, rec.windows(), rec.events(), rec.pause_hypothesis_holds(), unievent_gpu::used_ptx()),
            Err(f) => println!("{{\"shift_ticks\":{},\"true_adv_ticks\":{},\"gpu\":\"fallback\",\"reason\":\"{}\"}}", m, a0 + m, f.as_str()),
        }
    }
}
