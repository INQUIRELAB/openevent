use crate::registry::{EventSlice, FormatWriter};
use crate::OpenError;
use std::io::Write;

const PER_MESSAGE: usize = 8192;
const ARRAY_MD5: &str = "5e8beee5a6c107e504c2e78903c224b8";
const ROS1_DEFINITION: &str = "Header header\nuint32 height\nuint32 width\nEvent[] events\n\n================================================================================\nMSG: std_msgs/Header\nuint32 seq\ntime stamp\nstring frame_id\n\n================================================================================\nMSG: dvs_msgs/Event\nuint16 x\nuint16 y\ntime ts\nbool polarity\n";
const ROS2_DEFINITION: &str = "std_msgs/Header header\nuint32 height\nuint32 width\ndvs_msgs/Event[] events\n================================================================================\nMSG: std_msgs/Header\nbuiltin_interfaces/Time stamp\nstring frame_id\n================================================================================\nMSG: builtin_interfaces/Time\nint32 sec\nuint32 nanosec\n================================================================================\nMSG: dvs_msgs/Event\nuint16 x\nuint16 y\nbuiltin_interfaces/Time ts\nbool polarity\n";
const TOPIC: &str = "/dvs/events";

fn stamp(t: i64) -> (u32, u32) { ((t / 1_000_000) as u32, (t % 1_000_000 * 1000) as u32) }

fn check(ev: &EventSlice<'_>, what: &str) -> Result<(), OpenError> {
    match (0..ev.len()).find(|&i| !(0..(u32::MAX as i64 + 1) * 1_000_000).contains(&ev.t[i])) {
        Some(i) => Err(format!("event {i}: {what} times are unsigned seconds and nanoseconds from 0; t {} does not fit", ev.t[i]).into()),
        None => Ok(()),
    }
}

fn chunks(n: usize) -> Vec<(usize, usize)> {
    if n == 0 { return vec![(0, 0)]; }
    (0..n).step_by(PER_MESSAGE).map(|s| (s, (s + PER_MESSAGE).min(n))).collect()
}

fn field(k: &str, v: &[u8]) -> Vec<u8> {
    let mut b = ((k.len() + 1 + v.len()) as u32).to_le_bytes().to_vec();
    b.extend_from_slice(k.as_bytes());
    b.push(b'=');
    b.extend_from_slice(v);
    b
}

fn record(header: &[Vec<u8>], data: &[u8]) -> Vec<u8> {
    let h: Vec<u8> = header.concat();
    let mut b = (h.len() as u32).to_le_bytes().to_vec();
    b.extend_from_slice(&h);
    b.extend_from_slice(&(data.len() as u32).to_le_bytes());
    b.extend_from_slice(data);
    b
}

fn time8(t: i64) -> Vec<u8> { let (s, n) = stamp(t); [s.to_le_bytes(), n.to_le_bytes()].concat() }

pub(crate) struct Bag(pub u64);

impl FormatWriter for Bag {
    fn write(&self, path: &str, ev: &EventSlice<'_>, header: &[(String, String)]) -> Result<u64, OpenError> {
        check(ev, "ROS")?;
        let mut conn_data = vec![field("topic", TOPIC.as_bytes()), field("type", b"dvs_msgs/EventArray"), field("md5sum", ARRAY_MD5.as_bytes()), field("message_definition", ROS1_DEFINITION.as_bytes())];
        if !header.is_empty() {
            conn_data.push(field("event_vision_sdk_header", &serde_json::to_vec(&header.iter().map(|(k, v)| [k.as_str(), v.as_str()]).collect::<Vec<_>>())?));
        }
        let conn = record(&[field("op", &[7]), field("conn", &0u32.to_le_bytes()), field("topic", TOPIC.as_bytes())], &conn_data.concat());
        let mut chunk = conn.clone();
        let mut index = Vec::new();
        let mut bytes = 0u64;
        let parts = chunks(ev.len());
        let mut times = Vec::with_capacity(parts.len());
        for (k, &(s, e)) in parts.iter().enumerate() {
            let at = if e > s { ev.t[s].max(times.last().copied().unwrap_or(0)) } else { 0 };
            times.push(at);
            let mut m = Vec::with_capacity(28 + 13 * (e - s));
            m.extend_from_slice(&(k as u32).to_le_bytes());
            m.extend_from_slice(&time8(at));
            m.extend_from_slice(&0u32.to_le_bytes());
            m.extend_from_slice(&(ev.geometry.height as u32).to_le_bytes());
            m.extend_from_slice(&(ev.geometry.width as u32).to_le_bytes());
            m.extend_from_slice(&((e - s) as u32).to_le_bytes());
            for i in s..e {
                m.extend_from_slice(&ev.x[i].to_le_bytes());
                m.extend_from_slice(&ev.y[i].to_le_bytes());
                m.extend_from_slice(&time8(ev.t[i]));
                m.push(ev.p[i]);
            }
            bytes += m.len() as u64;
            index.extend_from_slice(&time8(at));
            index.extend_from_slice(&(chunk.len() as u32).to_le_bytes());
            let rec = record(&[field("op", &[2]), field("conn", &0u32.to_le_bytes()), field("time", &time8(at))], &m);
            if (chunk.len() + rec.len()) as u64 > self.0 {
                return Err(format!("a ROS1 bag chunk holds at most {} bytes; event {s} would pass it (the writer keeps one chunk)", self.0).into());
            }
            chunk.extend(rec);
        }
        let (t0, t1) = (times[0], times[times.len() - 1]);
        let chunk_rec = record(&[field("op", &[5]), field("compression", b"none"), field("size", &(chunk.len() as u32).to_le_bytes())], &chunk);
        let index_rec = record(&[field("op", &[4]), field("ver", &1u32.to_le_bytes()), field("conn", &0u32.to_le_bytes()), field("count", &(parts.len() as u32).to_le_bytes())], &index);
        let head_len = 13 + 4096;
        let chunk_pos = head_len as u64;
        let index_pos = chunk_pos + chunk_rec.len() as u64 + index_rec.len() as u64;
        let info = record(&[field("op", &[6]), field("ver", &1u32.to_le_bytes()), field("chunk_pos", &chunk_pos.to_le_bytes()), field("start_time", &time8(t0)), field("end_time", &time8(t1)), field("count", &1u32.to_le_bytes())],
            &[0u32.to_le_bytes(), (parts.len() as u32).to_le_bytes()].concat());
        let fields = [field("op", &[3]), field("index_pos", &index_pos.to_le_bytes()), field("conn_count", &1u32.to_le_bytes()), field("chunk_count", &1u32.to_le_bytes())];
        let flen: usize = fields.iter().map(Vec::len).sum();
        let bag_head = record(&fields, &vec![b' '; 4096 - 8 - flen]);
        let mut w = std::io::BufWriter::new(std::fs::File::create(path)?);
        w.write_all(b"#ROSBAG V2.0\n")?;
        w.write_all(&bag_head)?;
        w.write_all(&chunk_rec)?;
        w.write_all(&index_rec)?;
        w.write_all(&conn)?;
        w.write_all(&info)?;
        w.into_inner().map_err(|e| e.into_error())?.sync_all()?;
        Ok(bytes)
    }
}

fn s(v: &str) -> Vec<u8> { [(v.len() as u32).to_le_bytes().to_vec(), v.as_bytes().to_vec()].concat() }

fn mrec(op: u8, body: &[u8]) -> Vec<u8> { [vec![op], (body.len() as u64).to_le_bytes().to_vec(), body.to_vec()].concat() }

fn cdr_pad(b: &mut Vec<u8>, align: usize) { while (b.len() - 4) % align != 0 { b.push(0); } }

pub(crate) struct Mcap;

impl FormatWriter for Mcap {
    fn write(&self, path: &str, ev: &EventSlice<'_>, header: &[(String, String)]) -> Result<u64, OpenError> {
        check(ev, "ROS")?;
        if (0..ev.len()).any(|i| ev.t[i] / 1_000_000 > i32::MAX as i64) { return Err("ROS2 Time seconds are int32".into()); }
        let mut out = b"\x89MCAP0\r\n".to_vec();
        out.extend(mrec(1, &[s("ros2"), s("event-vision-sdk")].concat()));
        out.extend(mrec(3, &[1u16.to_le_bytes().to_vec(), s("dvs_msgs/msg/EventArray"), s("ros2msg"), s(ROS2_DEFINITION)].concat()));
        out.extend(mrec(4, &[1u16.to_le_bytes().to_vec(), 1u16.to_le_bytes().to_vec(), s(TOPIC), s("cdr"), 0u32.to_le_bytes().to_vec()].concat()));
        let mut bytes = 0u64;
        let mut high = 0;
        for (k, (st, e)) in chunks(ev.len()).into_iter().enumerate() {
            let at = if e > st { ev.t[st].max(high) } else { 0 };
            high = at;
            let mut c = vec![0u8, 1, 0, 0];
            let (sec, nsec) = stamp(at);
            c.extend_from_slice(&(sec as i32).to_le_bytes());
            c.extend_from_slice(&nsec.to_le_bytes());
            c.extend_from_slice(&1u32.to_le_bytes());
            c.push(0);
            cdr_pad(&mut c, 4);
            c.extend_from_slice(&(ev.geometry.height as u32).to_le_bytes());
            c.extend_from_slice(&(ev.geometry.width as u32).to_le_bytes());
            c.extend_from_slice(&((e - st) as u32).to_le_bytes());
            for i in st..e {
                cdr_pad(&mut c, 2);
                c.extend_from_slice(&ev.x[i].to_le_bytes());
                c.extend_from_slice(&ev.y[i].to_le_bytes());
                cdr_pad(&mut c, 4);
                let (sec, nsec) = stamp(ev.t[i]);
                c.extend_from_slice(&(sec as i32).to_le_bytes());
                c.extend_from_slice(&nsec.to_le_bytes());
                c.push(ev.p[i]);
            }
            bytes += c.len() as u64;
            let ns = (at as u64) * 1000;
            out.extend(mrec(5, &[1u16.to_le_bytes().to_vec(), (k as u32).to_le_bytes().to_vec(), ns.to_le_bytes().to_vec(), ns.to_le_bytes().to_vec(), c].concat()));
        }
        if !header.is_empty() {
            let entries: Vec<u8> = header.iter().flat_map(|(k, v)| [s(k), s(v)].concat()).collect();
            out.extend(mrec(12, &[s("event-vision-sdk"), (entries.len() as u32).to_le_bytes().to_vec(), entries].concat()));
        }
        out.extend(mrec(15, &0u32.to_le_bytes()));
        out.extend(mrec(2, &[0u8; 20]));
        out.extend_from_slice(b"\x89MCAP0\r\n");
        let mut file = std::fs::File::create(path)?;
        std::io::Write::write_all(&mut file, &out)?;
        file.sync_all()?;
        Ok(bytes)
    }
}
