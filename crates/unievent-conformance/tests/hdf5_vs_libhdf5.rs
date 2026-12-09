//! Prophesee HDF5 (ECF): the pure-Rust reader must reproduce libhdf5 + Prophesee's ECF plugin event for event.
//! References (`scripts/h5_extract.py`, HDF5 1.14.6 + hdf5_ecf b982d90 built in user space) on (a) Prophesee's published
//! sample .hdf5 files (whose events equal the OpenEB decode of the matching RAW files) and (b) synthetic files written
//! by the real ECF encoder that reach every coding variant. Missing files skip. Corrupt input must never panic.
//! Falsifies: "unievent-hdf5 output is byte-identical to libhdf5 + the ECF plugin".

use std::path::PathBuf;
use unievent_core::Each;
use unievent_hdf5::Hdf5Reader;

fn refdir() -> PathBuf {
    PathBuf::from(std::env::var("EVENT_VISION_SDK_OPENEB_REF").unwrap_or_default())
}

fn evcd(rd: &mut Hdf5Reader) -> Vec<u8> {
    let mut out = Vec::new();
    rd.decode_all(&mut Each(|x: u16, y: u16, p: u8, t: i64| out.extend_from_slice(&unievent_core::EventCD { x, y, p: p as i16, t }.to_le_bytes()))).unwrap();
    out
}

#[test]
fn official_sample_hdf5_files_match_openeb_decode() {
    let d = refdir();
    for (b, n) in [("sparklers", 521_252usize), ("200_jets_at_200hz", 407_365), ("80_balls", 4_588_809), ("hand_spinner", 11_965_597)] {
        let (f, r) = (d.join(format!("data_extra/hdf5/{b}.hdf5")), d.join(format!("out/{b}.evcd")));
        if !f.exists() || !r.exists() {
            eprintln!("SKIP: {} not present", f.display());
            continue;
        }
        let mut rd = Hdf5Reader::open(&f).unwrap();
        let got = evcd(&mut rd);
        assert!(got == std::fs::read(&r).unwrap(), "{b}: events differ from the OpenEB decode of the RAW sample");
        assert_eq!(got.len() / 16, n);
        assert!(rd.ledger().is_clean(), "{}", rd.ledger().to_json());
        eprintln!("{b}: {n} events identical to libhdf5+ECF plugin and to OpenEB's RAW decode");
    }
}

#[test]
fn synthetic_ecf_files_cover_every_variant_and_match_libhdf5() {
    let d = refdir().join("data_extra/hdf5_synth");
    let mut variants = [0usize; 4]; // [masked-x, xs+ps packed, ys+xs+ps packed, other]
    let mut ran = 0;
    for b in ["random_100k", "rows_70k", "gaps_50k", "same_40k", "tiny_1", "tiny_3", "tiny_5", "exact_chunk", "chunk_plus_1"] {
        let (f, r) = (d.join(format!("{b}.hdf5")), d.join(format!("{b}.ref.evcd")));
        if !f.exists() || !r.exists() {
            eprintln!("SKIP: {} not present", f.display());
            continue;
        }
        let mut rd = Hdf5Reader::open(&f).unwrap();
        for i in 0..rd.dataset.chunks.len() {
            let h = u32::from_le_bytes(rd.raw_chunk(i).unwrap()[0..4].try_into().unwrap());
            variants[match h & 3 { 0 => 0, 1 => 1, 2 | 3 => 2, _ => 3 }] += 1;
        }
        let got = evcd(&mut rd);
        let exp = std::fs::read(&r).unwrap();
        assert!(got == exp, "{b}: {} vs {} bytes", got.len(), exp.len());
        assert_eq!(got, std::fs::read(d.join(format!("{b}.src.evcd"))).unwrap(), "{b}: differs from the source events");
        assert!(rd.ledger().is_clean());
        ran += 1;
    }
    if ran > 0 {
        eprintln!("chunks per variant [masked-x, xs+ps, ys+xs+ps]: {variants:?}");
        assert!(variants[0] > 0 && variants[1] > 0 && variants[2] > 0, "synthetic set must reach all three variants: {variants:?}");
    }
}

#[test]
fn corrupt_and_truncated_files_never_panic() {
    // Keep corruption work independent of an external recording's size and always run it in a fresh checkout.
    let orig = include_bytes!("../../unievent-hdf5/fixtures/tiny_1.hdf5").to_vec();
    let run = |b: Vec<u8>| {
        if let Ok(mut rd) = Hdf5Reader::new(std::io::Cursor::new(b)) {
            let _ = rd.read_all();
            let _ = rd.ledger().to_json();
        }
    };
    for cut in (0..orig.len()).step_by(1013).chain(orig.len() - 64..orig.len()) {
        run(orig[..cut].to_vec());
    }
    let mut s = 99u64;
    for k in 0..2000 {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let mut b = orig.clone();
        // half the mutations hit the metadata at the file start/end (superblock, headers, B-trees), half the data
        let i = if k % 2 == 0 { (s >> 33) as usize % 8192 } else { (s >> 33) as usize % b.len() };
        let i = i.min(b.len() - 1);
        b[i] ^= 1 << ((s >> 20) & 7);
        if s & 3 == 0 {
            b[i] = (s >> 8) as u8;
        }
        run(b);
    }
}


#[derive(Default,Debug,PartialEq,Eq)]
struct ChunkTrace { events:Vec<(u16,u16,u8,i64)>, boundaries:Vec<usize> }
impl unievent_core::Sink for ChunkTrace {
    fn cd_vector(&mut self,x:u16,y:u16,p:u8,t:i64,mut m:u32) { while m!=0 { self.events.push((x.wrapping_add(m.trailing_zeros() as u16),y,p,t)); m &= m-1; } }
    fn cd(&mut self,x:u16,y:u16,p:u8,t:i64) { self.events.push((x,y,p,t)); }
    fn trigger(&mut self,_:i64,_:u8,_:bool) {}
    fn others(&mut self,_:i64,_:u16,_:u32) {}
    fn clock_epoch(&mut self,_:unievent_core::ClockEpoch,_:i64) {}
    fn flush(&mut self) { self.boundaries.push(self.events.len()); }
}
fn chunk_diff(bytes:&[u8],alter:bool)->bool {
    let mut a=Hdf5Reader::new(std::io::Cursor::new(bytes)).unwrap();
    let mut b=Hdf5Reader::new(std::io::Cursor::new(bytes)).unwrap();
    if alter {
        for rd in [&mut a,&mut b] {
            if rd.dataset.chunks.len()>3 {
                rd.dataset.chunks[0].size=2; // truncated ECF; valid chunk immediately follows
                let mut duplicate=rd.dataset.chunks[1]; rd.dataset.chunks.insert(2,duplicate);
                duplicate.start=rd.dataset.len+rd.dataset.chunk_elems; rd.dataset.chunks.push(duplicate);
            }
        }
    }
    let (mut x,mut y)=(ChunkTrace::default(),ChunkTrace::default());
    a.decode_all(&mut x).unwrap(); b.decode_all_parallel(&mut y,4).unwrap();
    if x!=y || a.counters!=b.counters || ledger_signature(a.ledger())!=ledger_signature(b.ledger()) { return false; }
    if !alter {
        let mut rd=Hdf5Reader::new(std::io::Cursor::new(bytes)).unwrap();
        let (batch,ledger)=rd.read_all().unwrap();
        if batch.len()!=x.events.len() || ledger_signature(ledger)!=ledger_signature(a.ledger()) { return false; }
        for (i,e) in x.events.iter().enumerate() { if *e!=(batch.x()[i],batch.y()[i],batch.p()[i],batch.t()[i]) { return false; } }
    }
    true
}
#[test]
fn today_hdf5_source_order_and_ledger() {
    assert!(raw_edge_diff(), "raw skipped-filter polarity or padded extent differs");
    for directory in ["data_extra/hdf5","data_extra/hdf5_synth"] {
        let Ok(files)=std::fs::read_dir(refdir().join(directory)) else { continue; };
        for f in files {
            let f=f.unwrap().path(); if f.extension().map_or(true,|s|s!="hdf5") { continue; }
            let bytes=std::fs::read(&f).unwrap();
            assert!(chunk_diff(&bytes,false) && chunk_diff(&bytes,true), "chunk order, edge extent, boundaries or full ledger differs: {}",f.display());
        }
    }
}
#[test]
fn today_ecf_transactional_destinations() {
    use unievent_hdf5::ecf::{Scratch,decode_chunk};
    for name in ["random_100k","rows_70k","gaps_50k","same_40k","tiny_1","tiny_3","tiny_5","exact_chunk","chunk_plus_1"] {
        let Ok(bytes)=std::fs::read(refdir().join(format!("data_extra/hdf5_synth/{name}.hdf5"))) else { continue; };
        let mut rd=Hdf5Reader::new(std::io::Cursor::new(bytes)).unwrap();
        let mut scratch=Scratch::default();
        for i in 0..rd.dataset.chunks.len() {
            let raw=rd.raw_chunk(i).unwrap();
            let mut aos=Vec::new(); decode_chunk(&raw,&mut aos).unwrap();
            scratch.decode(&raw).unwrap();
            let mut direct=Vec::new(); scratch.append_aos(&mut direct);
            let mut soa=unievent_stream::EventBatch::new(rd.geometry()); scratch.append_soa(&mut soa);
            assert!(direct==aos && soa.len()==aos.len() && aos.iter().enumerate().all(|(i,e)|(e.x,e.y,e.p as u8,e.t)==(soa.x()[i],soa.y()[i],soa.p()[i],soa.t()[i])), "direct AoS and SoA differ");
            let bad=scratch.decode(&raw[..raw.len()-1]).is_err();
            let mut rejected=Vec::new(); scratch.append_aos(&mut rejected);
            assert!(bad && rejected.is_empty(), "bad ECF chunk published partial output");
        }
    }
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


fn raw_edge_diff()->bool {
    use unievent_hdf5::h5::ChunkRef;
    let Ok(mut bytes)=std::fs::read(refdir().join("data_extra/hdf5_synth/tiny_1.hdf5")) else { return true; };
    let offset=bytes.len() as u64;
    for i in 0..32i64 {
        bytes.extend_from_slice(&(i as u16).to_le_bytes());
        bytes.extend_from_slice(&2u16.to_le_bytes());
        bytes.extend_from_slice(&[0i16,1,-1,256,-256,257][i as usize%6].to_le_bytes());
        bytes.extend_from_slice(&[0;2]); bytes.extend_from_slice(&i.to_le_bytes());
    }
    for corrupt in [false,true] {
        let mut a=Hdf5Reader::new(std::io::Cursor::new(&bytes)).unwrap();
        let mut b=Hdf5Reader::new(std::io::Cursor::new(&bytes)).unwrap();
        for rd in [&mut a,&mut b] {
            rd.dataset.len=20;rd.dataset.chunk_elems=16;
            rd.dataset.chunks=vec![ChunkRef{start:0,addr:offset,size:if corrupt { 16 } else {256},filter_mask:1},ChunkRef{start:16,addr:offset+256,size:256,filter_mask:1}];
        }
        let (mut x,mut y)=(ChunkTrace::default(),ChunkTrace::default());
        a.decode_all(&mut x).unwrap(); b.decode_all_parallel(&mut y,4).unwrap();
        if x!=y || x.events.len()!=if corrupt {4} else {20} || a.counters!=b.counters || ledger_signature(a.ledger())!=ledger_signature(b.ledger()) { return false; }
        if !corrupt && a.counters.polarity_not_binary!=12 { return false; }
    }
    true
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
