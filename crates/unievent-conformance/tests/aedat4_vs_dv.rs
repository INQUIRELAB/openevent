//! AEDAT4: the event-vision-sdk reader must reproduce dv-processing's `MonoCameraRecording` event for event.
//! References: `scripts/dv_extract.py` (dv-processing 2.0.4 wheel) on (a) iniVation's own sample files from the
//! official dv-processing repo (LZ4 and LZ4_HIGH packets), (b) files written by dv-processing's own writer from
//! the Prophesee samples in all five compression modes, (c) never-closed, truncated recordings (no data table).
//! Reference outputs live in the folder named by EVENT_VISION_SDK_OPENEB_REF; missing files skip.
//! Falsifies: "unievent-aedat output is byte-identical to dv-processing's reader".

use std::path::PathBuf;
use unievent_aedat::{Aedat4Reader, Compression};
use unievent_core::Each;

fn refdir() -> PathBuf {
    PathBuf::from(std::env::var("EVENT_VISION_SDK_OPENEB_REF").unwrap_or_default())
}

fn evcd(rd: &mut Aedat4Reader) -> Vec<u8> {
    let mut out = Vec::new();
    rd.decode_all(Some("events"), &mut Each(|x: u16, y: u16, p: u8, t: i64| out.extend_from_slice(&unievent_core::EventCD { x, y, p: p as i16, t }.to_le_bytes()))).unwrap();
    out
}

fn check(file: &str, reference: &str, compression: Compression) -> Option<usize> {
    let d = refdir();
    let (f, r) = (d.join("data_extra/aedat4").join(file), d.join(reference));
    if !f.exists() || !r.exists() {
        eprintln!("SKIP: {} not present", f.display());
        return None;
    }
    let mut rd = Aedat4Reader::open(&f).unwrap();
    assert_eq!(rd.compression, compression, "{file}");
    let got = evcd(&mut rd);
    let exp = std::fs::read(&r).unwrap();
    assert!(got == exp, "{file}: {} bytes vs reference {}", got.len(), exp.len());
    eprintln!("{file}: {} events identical ({:?}, table at {})", got.len() / 16, rd.compression, rd.data_table_position);
    Some(got.len() / 16)
}

#[test]
fn official_inivation_samples_match_dv_processing() {
    assert!(check("sample_data.aedat4", "out_extra/aedat4/sample_data.dv.evcd", Compression::Lz4).map_or(true, |n| n == 9193));
    assert!(check("test-minimal.aedat4", "out_extra/aedat4/test-minimal.dv.evcd", Compression::Lz4High).map_or(true, |n| n == 255_283));
    check("py_sample_data.aedat4", "out_extra/aedat4/py_sample_data.dv.evcd", Compression::Lz4);
}

#[test]
fn dv_written_files_in_every_compression_match_source_events() {
    // dv-processing's reader on these files equals the OpenEB-decoded source (checked with cmp when generated).
    for (c, comp) in [("NONE", Compression::None), ("LZ4", Compression::Lz4), ("LZ4_HIGH", Compression::Lz4High), ("ZSTD", Compression::Zstd), ("ZSTD_HIGH", Compression::ZstdHigh)] {
        assert_eq!(check(&format!("sparklers_{c}.aedat4"), "out/sparklers.evcd", comp).map_or(521_252, |n| n), 521_252);
    }
    for (c, comp) in [("LZ4", Compression::Lz4), ("ZSTD", Compression::Zstd)] {
        assert_eq!(check(&format!("80_balls_{c}.aedat4"), "out/80_balls.evcd", comp).map_or(4_588_809, |n| n), 4_588_809);
    }
}

#[test]
fn unclosed_truncated_recordings_match_dv_processing() {
    for (c, comp) in [("LZ4", Compression::Lz4), ("ZSTD", Compression::Zstd)] {
        let n = check(&format!("sparklers_{c}_unclosed.aedat4"), &format!("out_extra/aedat4/sparklers_{c}_unclosed.dv.evcd"), comp);
        assert!(n.map_or(true, |n| n == 520_000));
        let d = refdir().join(format!("data_extra/aedat4/sparklers_{c}_unclosed.aedat4"));
        if d.exists() {
            let rd = Aedat4Reader::open(&d).unwrap();
            assert_eq!(rd.data_table_position, -1);
            assert!(rd.counters.truncated_bytes > 0);
            assert!(!rd.ledger().is_clean(), "truncation must be in the ledger");
        }
    }
}

/// Hostile input: single-byte mutations and every truncation length of a real file never panic, hang or allocate
/// without bound; they give an error or a ledger entry.
#[test]
fn mutated_and_truncated_files_never_panic() {
    let f = refdir().join("data_extra/aedat4/py_sample_data.aedat4");
    let Ok(orig) = std::fs::read(&f) else {
        eprintln!("SKIP: {} not present", f.display());
        return;
    };
    let run = |bytes: Vec<u8>| {
        if let Ok(mut rd) = Aedat4Reader::new(std::io::Cursor::new(bytes)) {
            let _ = rd.read_all(None);
            let _ = rd.ledger().to_json();
        }
    };
    for cut in (0..orig.len()).step_by(97).chain(orig.len() - 64..orig.len()) {
        run(orig[..cut].to_vec());
    }
    let mut s = 12345u64;
    for _ in 0..4000 {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let mut b = orig.clone();
        let i = (s >> 33) as usize % b.len();
        b[i] ^= 1 << ((s >> 20) & 7);
        // bias a share of the mutations toward the header and the file tail (data table)
        if s & 3 == 0 {
            let j = ((s >> 40) as usize % 4096).min(b.len() - 1);
            b[j] = (s >> 8) as u8;
        }
        run(b);
    }
}


// Source-order signatures include every successful packet's flush (even an empty packet).
#[derive(Default, Debug, PartialEq, Eq)]
struct PacketTrace { events: Vec<(u16,u16,u8,i64)>, boundaries: Vec<usize> }
impl unievent_core::Sink for PacketTrace {
    fn cd_vector(&mut self,x:u16,y:u16,p:u8,t:i64,mut mask:u32) {
        while mask != 0 { self.events.push((x.wrapping_add(mask.trailing_zeros() as u16),y,p,t)); mask &= mask-1; }
    }
    fn cd(&mut self,x:u16,y:u16,p:u8,t:i64) { self.events.push((x,y,p,t)); }
    fn trigger(&mut self,_:i64,_:u8,_:bool) {}
    fn others(&mut self,_:i64,_:u16,_:u32) {}
    fn clock_epoch(&mut self,_:unievent_core::ClockEpoch,_:i64) {}
    fn flush(&mut self) { self.boundaries.push(self.events.len()); }
}
fn packet_diff(bytes: &[u8], alter: bool) -> bool {
    use std::io::Cursor;
    let probe=Aedat4Reader::new(Cursor::new(bytes)).unwrap();
    for stream in probe.streams.iter().filter(|s|s.type_id=="EVTS") {
        let mut serial=Aedat4Reader::new(Cursor::new(bytes)).unwrap().with_workers(1);
        let mut parallel=Aedat4Reader::new(Cursor::new(bytes)).unwrap();
        if alter {
            // False counts, selected-stream filtering, non-monotonic table order and out-of-file read errors.
            for rd in [&mut serial,&mut parallel] {
                if rd.packets.len() > 4 {
                    rd.packets[0].elements=Some(99999999);
                    rd.packets[2].offset=rd.file_size+1;
                    rd.packets[3].elements=None;
                    rd.packets.swap(0,1);
                    let mut foreign=rd.packets[0]; foreign.stream=-123;
                    rd.packets.insert(1,foreign);
                }
            }
        }
        let (mut a,mut b)=(PacketTrace::default(),PacketTrace::default());
        serial.decode_stream(stream,&mut a).unwrap();
        parallel.decode_stream_parallel(stream,&mut b,4).unwrap();
        if a != b || serial.counters != parallel.counters || ledger_signature(serial.ledger())!=ledger_signature(parallel.ledger()) { return false; }
        // The selected public whole-file API must agree too.
        if !alter {
            let mut whole=Aedat4Reader::new(Cursor::new(bytes)).unwrap();
            let (all,ledger)=whole.read_all(Some(&stream.name)).unwrap();
            if all.len()!=a.events.len() || ledger_signature(ledger)!=ledger_signature(serial.ledger()) { return false; }
            for (i,e) in a.events.iter().enumerate() { if *e!=(all.x()[i],all.y()[i],all.p()[i],all.t()[i]) { return false; } }
        }
    }
    true
}

#[test]
fn today_aedat_source_order_and_ledger() {
    let folder=refdir().join("data_extra/aedat4");
    let Ok(files)=std::fs::read_dir(folder) else { return; };
    for f in files {
        let f=f.unwrap().path();
        if f.extension().map_or(true, |s|s!="aedat4") { continue; }
        let bytes=std::fs::read(&f).unwrap();
        assert!(packet_diff(&bytes,false) && packet_diff(&bytes,true), "packet order, boundaries, selection or full ledger differs: {}",f.display());
        // Break the first selected packet, leaving the following packet intact on the same worker lane.
        let rd=Aedat4Reader::new(std::io::Cursor::new(&bytes)).unwrap();
        if let Some(p)=rd.packets.iter().find(|p|rd.streams.iter().any(|s|s.id==p.stream && s.type_id=="EVTS")) {
            let mut bad=bytes.clone();
            if p.size > 20 { bad[p.offset as usize+12..p.offset as usize+20].fill(255); }
            assert!(packet_diff(&bad,false), "corruption changed packet order or ledger: {}",f.display());
        }
    }
}

#[test]
fn today_codec_resets_after_error() {
    use unievent_aedat::codec::Codecs;
    let mut codec=Codecs::default();
    for (name,comp) in [("sparklers_LZ4.aedat4",Compression::Lz4),("sparklers_ZSTD.aedat4",Compression::Zstd)] {
        let Ok(bytes)=std::fs::read(refdir().join("data_extra/aedat4").join(name)) else { continue; };
        let rd=Aedat4Reader::new(std::io::Cursor::new(&bytes)).unwrap();
        let p=rd.packets.iter().find(|p|rd.streams.iter().any(|s|s.id==p.stream && s.type_id=="EVTS")).unwrap();
        let raw=bytes[p.offset as usize..p.offset as usize+p.size as usize].to_vec();
        let mut expected=Vec::new();
        Codecs::default().expand(comp,&mut raw.clone(),&mut expected,1<<30).unwrap();
        let mut got=Vec::new();
        // Force an error after some decoded output, then immediately read the valid frame on the same context.
        let error=codec.expand(comp,&mut raw.clone(),&mut got,100).is_err();
        let valid=codec.expand(comp,&mut raw.clone(),&mut got,1<<30).is_ok();
        assert!(error && valid && got==expected, "codec retained stale frame state after error: {comp:?}");
    }
}

#[test]
fn today_codec_output_bound() {
    use unievent_aedat::codec::Codecs;
    let data=vec![7u8;100000];
    let mut out=Vec::with_capacity(200000);
    let mut codec=Codecs::default();
    let mut raw=zstd::stream::encode_all(data.as_slice(),3).unwrap();
    let bounded=codec.expand(Compression::Zstd,&mut raw,&mut out,1000).is_err();
    assert!(bounded && out.len()<=1001, "bounded streaming accepted an oversized frame");
    let mut known=zstd::bulk::compress(&data,3).unwrap();
    let bounded=codec.expand(Compression::Zstd,&mut known,&mut out,1000).is_err();
    assert!(bounded && out.len()<=1000, "known size exceeded the output limit before allocation");
    if let Ok(bytes)=std::fs::read(refdir().join("data_extra/aedat4/sparklers_LZ4.aedat4")) {
        let rd=Aedat4Reader::new(std::io::Cursor::new(&bytes)).unwrap();
        let packet=rd.packets.iter().find(|p|rd.streams.iter().any(|s|s.id==p.stream && s.type_id=="EVTS")).unwrap();
        let mut lz4=bytes[packet.offset as usize..packet.offset as usize+packet.size as usize].to_vec();
        let bounded=codec.expand(Compression::Lz4,&mut lz4,&mut out,1000).is_err();
        assert!(bounded && out.len()<=1001, "LZ4 streaming exceeded bounded output storage");
    }
    let mut concat=raw.clone(); concat.extend_from_slice(&raw);
    assert!(codec.expand(Compression::Zstd,&mut concat,&mut out,200000).is_ok() && out==[data.as_slice(),data.as_slice()].concat(), "concatenated frames changed");
    assert!(codec.expand(Compression::Zstd,&mut raw,&mut out,100000).is_ok() && out==data, "exact limit refused");
}

#[test]
fn today_sequential_packet_io() {
    use std::{io::{Read,Seek,SeekFrom,Cursor},rc::Rc,cell::Cell};
    struct Reads { bytes:Cursor<Vec<u8>>, seeks:Rc<Cell<usize>> }
    impl Read for Reads { fn read(&mut self,b:&mut [u8])->std::io::Result<usize> { self.bytes.read(b) } }
    impl Seek for Reads { fn seek(&mut self,s:SeekFrom)->std::io::Result<u64> { self.seeks.set(self.seeks.get()+1); self.bytes.seek(s) } }
    let Ok(bytes)=std::fs::read(refdir().join("data_extra/aedat4/sparklers_NONE.aedat4")) else { return; };
    let seeks=Rc::new(Cell::new(0));
    let mut reader=Aedat4Reader::new(Reads { bytes:Cursor::new(bytes),seeks:seeks.clone() }).unwrap();
    let s=reader.event_stream(None).unwrap().clone();
    let count=reader.packets.iter().filter(|p|p.stream==s.id).count();
    seeks.set(0);
    reader.decode_stream(&s,&mut unievent_core::CountSink::default()).unwrap();
    assert!(count>10 && seeks.get()<=1, "sequential packets performed redundant seeks: {}",seeks.get());
}

// Independent reads mint distinct acquisition identities; retain every other JSON field, including overlap order.
fn ledger_signature(ledger:unievent_evidence::LossLedger)->String {
    // Independent stream readers mint acquisition ids. Normalize only that prefix in overlap ids;
    // counts, causes, branch ids and incident ids remain part of the differential comparison.
    let prefix = format!("{}/", ledger.acquisition());
    let mut value: unievent_record::JsonValue = ledger.to_json().parse().unwrap();
    for overlap in value["overlaps"].as_array_mut().unwrap() {
        for id in overlap.as_array_mut().unwrap() {
            let rest = id.as_str().unwrap().strip_prefix(&prefix).unwrap();
            *id = format!("acquisition/{rest}").into();
        }
    }
    value.to_string()
}

#[test]
fn ledger_signature_preserves_incidents_across_reader_ids() {
    let signature = |bytes| {
        use unievent_evidence::{Cause, LossLedger, Stage};
        use unievent_core::count::{Count, Unit};
        let mut ledger = LossLedger::new();
        ledger.record(Stage::Io, Cause::TruncatedStream, 0, bytes, Count::at_least(Unit::Events, 0), None);
        ledger.record(Stage::Io, Cause::Unknown, 0, 0, Count::at_least(Unit::Events, 0), None);
        ledger_signature(ledger)
    };
    let first = signature(7);
    assert_eq!(first, signature(7), "independent reader ids are the only normalized field");
    assert_ne!(first, signature(8), "loss counts must remain part of the comparison");
    assert!(first.contains("acquisition/branch:0/incident:1"), "branch and incident ids remain visible");
}
