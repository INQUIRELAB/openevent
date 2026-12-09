use std::io::Cursor;
use unievent_aedat::{AedatError, Aedat4Reader};

// --- Inline AEDAT 4 builder (the SDK's test builders are pub(crate)) ---

fn ev(t: i64, x: i16, y: i16, p: u8) -> [u8; 16] {
    let mut e = [0u8; 16];
    e[..8].copy_from_slice(&t.to_le_bytes());
    e[8..10].copy_from_slice(&x.to_le_bytes());
    e[10..12].copy_from_slice(&y.to_le_bytes());
    e[12] = p;
    e
}

struct Fb(Vec<u8>);
impl Fb {
    fn new(ident: &[u8; 4]) -> Self {
        let mut b = vec![0u8; 4];
        b.extend_from_slice(ident);
        Fb(b)
    }
    fn pad4(&mut self) {
        while self.0.len() % 4 != 0 {
            self.0.push(0);
        }
    }
    fn table(&mut self, fields: &[Vec<u8>]) -> (usize, Vec<usize>) {
        self.pad4();
        let vt = self.0.len();
        let mut off = 4u16;
        let mut offs = Vec::new();
        for f in fields {
            offs.push(off);
            off += f.len() as u16;
        }
        self.0
            .extend_from_slice(&(4 + 2 * fields.len() as u16).to_le_bytes());
        self.0.extend_from_slice(&off.to_le_bytes());
        for o in &offs {
            self.0.extend_from_slice(&o.to_le_bytes());
        }
        self.pad4();
        let t = self.0.len();
        self.0
            .extend_from_slice(&((t - vt) as i32).to_le_bytes());
        let mut pos = Vec::new();
        for f in fields {
            pos.push(self.0.len());
            self.0.extend_from_slice(f);
        }
        (t, pos)
    }
    fn here(&mut self, at: usize) {
        self.pad4();
        let rel = (self.0.len() - at) as u32;
        self.0[at..at + 4].copy_from_slice(&rel.to_le_bytes());
    }
    fn root(&mut self, t: usize) {
        self.0[..4].copy_from_slice(&(t as u32).to_le_bytes());
    }
    fn sized(self) -> Vec<u8> {
        let mut b = (self.0.len() as u32).to_le_bytes().to_vec();
        b.extend(self.0);
        b
    }
}

fn body(ident: &[u8; 4], elems: &[[u8; 16]]) -> Vec<u8> {
    let mut f = Fb::new(ident);
    let (t, pos) = f.table(&[vec![0; 4]]);
    f.root(t);
    f.here(pos[0]);
    f.0.extend_from_slice(&(elems.len() as u32).to_le_bytes());
    for e in elems {
        f.0.extend_from_slice(e);
    }
    f.sized()
}

fn io_header(compression: i32, dtp: i64, xml: &str) -> Vec<u8> {
    let mut f = Fb::new(b"IOHE");
    let (t, pos) = f.table(&[
        compression.to_le_bytes().to_vec(),
        dtp.to_le_bytes().to_vec(),
        vec![0; 4],
    ]);
    f.root(t);
    f.here(pos[2]);
    f.0.extend_from_slice(&(xml.len() as u32).to_le_bytes());
    f.0.extend_from_slice(xml.as_bytes());
    f.0.push(0);
    f.0
}

fn info(streams: &[(i32, &str, &str)]) -> String {
    let mut s =
        String::from("<dv version=\"2.0\"><node name=\"outInfo\" path=\"/outInfo/\">");
    for (id, name, ty) in streams {
        s += &format!(
            "<node name=\"{id}\" path=\"/outInfo/{id}/\">\
             <attr key=\"originalOutputName\" type=\"string\">{name}</attr>\
             <attr key=\"typeIdentifier\" type=\"string\">{ty}</attr>\
             <node name=\"info\" path=\"/outInfo/{id}/info/\">\
             <attr key=\"sizeX\" type=\"int\">64</attr>\
             <attr key=\"sizeY\" type=\"int\">48</attr>\
             <attr key=\"source\" type=\"string\">test</attr>\
             </node></node>"
        );
    }
    s + "</node></dv>"
}

struct Pkt {
    stream: i32,
    body: Vec<u8>,
    elements: i64,
    ts_start: i64,
}

fn aedat4(xml: &str, pkts: &[Pkt], table: bool) -> Vec<u8> {
    let hlen = io_header(0, 0, xml).len();
    let first = 14 + 4 + hlen;
    let mut at = first;
    let mut offsets = Vec::new();
    for p in pkts {
        offsets.push(at + 8);
        at += 8 + p.body.len();
    }
    let mut out = b"#!AER-DAT4.0\r\n".to_vec();
    let h = io_header(0, if table { at as i64 } else { -1 }, xml);
    out.extend_from_slice(&(h.len() as u32).to_le_bytes());
    out.extend(h);
    for p in pkts {
        out.extend_from_slice(&p.stream.to_le_bytes());
        out.extend_from_slice(&(p.body.len() as i32).to_le_bytes());
        out.extend_from_slice(&p.body);
    }
    if table {
        let mut f = Fb::new(b"FTAB");
        let (t, pos) = f.table(&[vec![0; 4]]);
        f.root(t);
        f.here(pos[0]);
        let v = f.0.len();
        f.0.extend_from_slice(&(pkts.len() as u32).to_le_bytes());
        f.0.extend(std::iter::repeat(0).take(4 * pkts.len()));
        for (k, p) in pkts.iter().enumerate() {
            let mut pinfo = p.stream.to_le_bytes().to_vec();
            pinfo.extend_from_slice(&(p.body.len() as i32).to_le_bytes());
            let fields = [
                (offsets[k] as i64).to_le_bytes().to_vec(),
                pinfo,
                p.elements.to_le_bytes().to_vec(),
                p.ts_start.to_le_bytes().to_vec(),
                p.ts_start.max(0).to_le_bytes().to_vec(),
            ];
            let (e, _) = f.table(&fields);
            let ep = v + 4 + 4 * k;
            f.0[ep..ep + 4].copy_from_slice(&((e - ep) as u32).to_le_bytes());
        }
        out.extend(f.sized());
    }
    out
}

// --- End builder ---

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 1. Ambiguous event stream: two EVTS streams, no name given.
    println!("=== Ambiguous event stream ===");
    let xml = info(&[(0, "left", "EVTS"), (1, "right", "EVTS")]);
    let bytes = aedat4(
        &xml,
        &[
            Pkt {
                stream: 0,
                body: body(b"EVTS", &[ev(100, 10, 20, 1)]),
                elements: 1,
                ts_start: 100,
            },
            Pkt {
                stream: 1,
                body: body(b"EVTS", &[ev(200, 30, 40, 0)]),
                elements: 1,
                ts_start: 200,
            },
        ],
        true,
    );
    match Aedat4Reader::new(Cursor::new(bytes)) {
        Ok(mut reader) => match reader.read_all(None) {
            Err(AedatError::AmbiguousEventStream(names)) => {
                println!("AmbiguousEventStream: {names:?}");
                println!("selecting \"left\":");
                // Re-open (Cursor consumed) and select by name.
            }
            other => println!("unexpected: {other:?}"),
        },
        Err(e) => println!("open error: {e}"),
    }
    let xml2 = info(&[(0, "left", "EVTS"), (1, "right", "EVTS")]);
    let bytes2 = aedat4(
        &xml2,
        &[
            Pkt {
                stream: 0,
                body: body(b"EVTS", &[ev(100, 10, 20, 1)]),
                elements: 1,
                ts_start: 100,
            },
            Pkt {
                stream: 1,
                body: body(b"EVTS", &[ev(200, 30, 40, 0)]),
                elements: 1,
                ts_start: 200,
            },
        ],
        true,
    );
    let mut reader = Aedat4Reader::new(Cursor::new(bytes2))?;
    let (batch, ledger) = reader.read_all(Some("left"))?;
    println!("events (left): {}", batch.len());
    println!("lost:          {:?}", ledger.events_lost());

    // 2. Damaged packet: one good packet and one with a corrupted body.
    println!("\n=== Damaged packet ===");
    let xml = info(&[(0, "events", "EVTS")]);
    let good = body(b"EVTS", &[ev(100, 10, 20, 1), ev(200, 11, 21, 0)]);
    let bad = vec![0xFF; 40]; // garbage bytes
    let bytes = aedat4(
        &xml,
        &[
            Pkt {
                stream: 0,
                body: good,
                elements: 2,
                ts_start: 100,
            },
            Pkt {
                stream: 0,
                body: bad,
                elements: 3,
                ts_start: 300,
            },
        ],
        true,
    );
    let mut reader = Aedat4Reader::new(Cursor::new(bytes))?;
    let (batch, ledger) = reader.read_all(None)?;
    println!("events:     {}", batch.len());
    println!("lost:       {:?}", ledger.events_lost());
    println!("{:?}", reader.counters);
    for r in ledger.records() {
        println!("  {:?} / {:?}: {:?}", r.stage, r.cause, r.events);
    }

    // 3. Missing data table: the file was not closed (dataTablePosition = -1).
    println!("\n=== Missing data table ===");
    let xml = info(&[(0, "events", "EVTS")]);
    let bytes = aedat4(
        &xml,
        &[
            Pkt {
                stream: 0,
                body: body(b"EVTS", &[ev(100, 5, 6, 1)]),
                elements: 1,
                ts_start: 100,
            },
            Pkt {
                stream: 0,
                body: body(b"EVTS", &[ev(200, 7, 8, 0)]),
                elements: 1,
                ts_start: 200,
            },
        ],
        false, // no data table
    );
    let mut reader = Aedat4Reader::new(Cursor::new(bytes))?;
    let (batch, ledger) = reader.read_all(None)?;
    println!("events:     {}", batch.len());
    println!("lost:       {:?}", ledger.events_lost());
    println!("{:?}", reader.counters);
    for r in ledger.records() {
        println!("  {:?} / {:?}: {:?}", r.stage, r.cause, r.events);
    }

    // 4. Open errors: a stream name the file does not hold, and an unknown compression type.
    println!("\n=== Open errors ===");
    let xml = info(&[(0, "events", "EVTS")]);
    let pkt = Pkt { stream: 0, body: body(b"EVTS", &[ev(100, 5, 6, 1)]), elements: 1, ts_start: 100 };
    let mut reader = Aedat4Reader::new(Cursor::new(aedat4(&xml, &[pkt], true)))?;
    match reader.read_all(Some("middle")) {
        Err(e) => println!("stream \"middle\":   {e:?}"),
        Ok(_) => println!("stream \"middle\":   unexpected: read"),
    }
    let h = io_header(9, -1, &xml);
    let mut bytes = b"#!AER-DAT4.0\r\n".to_vec();
    bytes.extend_from_slice(&(h.len() as u32).to_le_bytes());
    bytes.extend(h);
    match Aedat4Reader::new(Cursor::new(bytes)) {
        Err(e) => println!("compression 9:     {e:?}"),
        Ok(_) => println!("compression 9:     unexpected: opened"),
    }

    Ok(())
}
