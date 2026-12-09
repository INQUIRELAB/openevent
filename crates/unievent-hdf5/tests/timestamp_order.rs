//! Timestamp evidence follows emitted CD order, including HDF5 chunk seams.
use std::io::Cursor;
use unievent_core::{ClockEpoch, Sink};
use unievent_core::count::{Count, Unit};
use unievent_evidence::{Cause, Stage};
use unievent_hdf5::Hdf5Reader;

#[derive(Default, Debug)]
struct Trace { events: Vec<(u16, u16, u8, i64)>, epochs: Vec<(ClockEpoch, i64)>, flushes: Vec<usize> }
impl Sink for Trace {
    fn cd(&mut self, x:u16,y:u16,p:u8,t:i64) { self.events.push((x,y,p,t)); }
    fn cd_vector(&mut self,x:u16,y:u16,p:u8,t:i64,mut mask:u32) {
        while mask != 0 { self.cd(x + mask.trailing_zeros() as u16,y,p,t); mask &= mask-1; }
    }
    fn trigger(&mut self,_:i64,_:u8,_:bool) {}
    fn others(&mut self,_:i64,_:u16,_:u32) {}
    fn clock_epoch(&mut self,e:ClockEpoch,t:i64) { self.epochs.push((e,t)); }
    fn flush(&mut self) { self.flushes.push(self.events.len()); }
}

// Reuse only the committed file's classic metadata/schema. Replace the dataset extent, chunk shape and B-tree
// with a new leaf and independently encoded raw/ECF payloads. The result is a complete file read by the real API.
fn recording(chunks: &[&[i64]], raw: bool, len: usize) -> Vec<u8> {
    let mut b = include_bytes!("../fixtures/tiny_1.hdf5").to_vec();
    assert_eq!(&b[6168..6176], &[1,1,1,0,0,0,0,0]);
    assert_eq!(&b[6536..6539], &[3,2,2]);
    let ce = chunks[0].len();
    assert!(chunks.iter().all(|c| c.len() == ce));
    b[6176..6184].copy_from_slice(&(len as u64).to_le_bytes());
    b[6547..6551].copy_from_slice(&(ce as u32).to_le_bytes());
    let tree = b.len();
    b[6539..6547].copy_from_slice(&(tree as u64).to_le_bytes());
    b.extend_from_slice(b"TREE\x01\x00");
    b.extend_from_slice(&(chunks.len() as u16).to_le_bytes());
    b.extend_from_slice(&[255;16]);
    b.resize(b.len() + chunks.len()*32 + 24, 0);
    for (i,ts) in chunks.iter().enumerate() {
        let mut payload = Vec::new();
        if raw {
            for &t in *ts { payload.extend_from_slice(&[1,0,2,0,1,0,0,0]); payload.extend_from_slice(&t.to_le_bytes()); }
        } else {
            // ECF variant 0: timestamp deltas, y runs, unmasked x words, polarity runs.
            payload.extend_from_slice(&((ts.len() as u32)<<2).to_le_bytes());
            payload.extend_from_slice(&ts[0].to_le_bytes());
            let mut previous = ts[0];
            for &t in *ts {
                let mut delta = t.wrapping_sub(previous) as u64;
                while delta != 0 { payload.push(0xf0 | (delta & 15) as u8); delta >>= 4; }
                payload.push(1);
                previous=t;
            }
            payload.extend_from_slice(&((2u16<<5)|ts.len() as u16).to_le_bytes());
            for _ in *ts { payload.extend_from_slice(&(1u16<<5).to_le_bytes()); }
            payload.push(128 | ts.len() as u8);
        }
        let key = tree+24+i*32;
        let addr = b.len() as u64;
        b[key..key+4].copy_from_slice(&(payload.len() as u32).to_le_bytes());
        b[key+4..key+8].copy_from_slice(&(raw as u32).to_le_bytes());
        b[key+8..key+16].copy_from_slice(&((i*ce) as u64).to_le_bytes());
        b[key+24..key+32].copy_from_slice(&addr.to_le_bytes());
        b.extend_from_slice(&payload);
    }
    b
}

fn assert_evidence(rd: &Hdf5Reader<Cursor<Vec<u8>>>, expected: u64) {
    assert_eq!(rd.counters.cd_time_regressions, expected, "exact adjacent CD descent count");
    let ledger = rd.ledger();
    let records=ledger.records();
    assert_eq!(records.len(), usize::from(expected > 0), "{}",ledger.to_json());
    if expected > 0 {
        let r=records[0];
        assert_eq!((r.stage,r.cause,r.frames,r.packets,r.words,r.bytes,r.first_offset), (Stage::Decode,Cause::TimestampRegression,0,0,0,0,None));
        assert_eq!(r.events,Count::at_least(Unit::Events,0));
        assert_eq!(ledger.events_lost(),Count::at_least(Unit::Events,0));
    } else { assert!(ledger.is_clean(),"{}",ledger.to_json()); }
    assert!(ledger.anomalies().is_empty(), "EVT3 timestamp evidence is a record, with no invented anomaly");
    assert_eq!((rd.counters.events,rd.counters.lost_events,rd.counters.bad_chunks), (rd.dataset.len,0,0));
}

#[test]
fn today_hdf5_timestamp_regressions_are_reported_without_changing_events() {
    for (name, chunks, expected) in [
        ("backward_clock",vec![vec![10,20,15,16],vec![16,17,18,19]],1),
        ("duplicate_chunk",vec![vec![10,20,30,40],vec![10,20,30,40]],1),
        ("stale_buffer_tail",vec![vec![10,20,30,40],vec![35,36,36,37]],1),
    ] {
        for raw in [false,true] {
            let chunks:Vec<&[i64]>=chunks.iter().map(Vec::as_slice).collect();
            let bytes=recording(&chunks,raw,8);
            for parallel in [false,true] {
                let mut rd=Hdf5Reader::new(Cursor::new(bytes.clone())).unwrap();
                let mut out=Trace::default();
                if parallel { rd.decode_all_parallel(&mut out,4).unwrap(); } else { rd.decode_all(&mut out).unwrap(); }
                let record=rd.ledger().records().into_iter().find(|r|r.cause==Cause::TimestampRegression);
                assert!(record.is_some(), "HDF5_TIME_REGRESSION_MUST_REACH_LEDGER: {name}, raw={raw}, parallel={parallel}: {}",rd.ledger().to_json());
                assert_eq!(out.events,chunks.iter().flat_map(|ts|ts.iter().map(|&t|(1,2,1,t))).collect::<Vec<_>>());
                assert_eq!(out.epochs.len(),1,"regressions must not invent an epoch reset");
                assert_eq!(out.flushes,vec![4,8]);
                assert_evidence(&rd,expected);
            }
        }
    }
}

#[test]
fn timestamp_order_signed_equal_repeated_and_whole_read() {
    for raw in [false,true] {
        let chunks:[&[i64];2]=[&[i64::MIN,-10,-10,-5],&[-5,-1,0,i64::MAX]];
        let bytes=recording(&chunks,raw,8);
        for parallel in [false,true] {
            let mut rd=Hdf5Reader::new(Cursor::new(bytes.clone())).unwrap();
            for traversal in 1..=2 {
                let mut out=Trace::default();
                if parallel { rd.decode_all_parallel(&mut out,4).unwrap(); } else { rd.decode_all(&mut out).unwrap(); }
                assert_eq!(out.events.iter().map(|e|e.3).collect::<Vec<_>>(),chunks.concat());
                assert_eq!(out.epochs.len(),1);
                // Other reader counters are cumulative; starting another traversal must not compare to its end.
                assert_eq!(rd.counters.events,8*traversal);
                assert_eq!(rd.counters.cd_time_regressions,0);
                assert!(rd.ledger().is_clean(),"{}",rd.ledger().to_json());
            }
        }
        let mut rd=Hdf5Reader::new(Cursor::new(bytes)).unwrap();
        let (batch,ledger)=rd.read_all().unwrap();
        assert_eq!(batch.t(),chunks.concat());
        assert!(ledger.is_clean());
    }
}

#[test]
fn timestamp_order_padded_edge_is_not_emitted_or_observed() {
    for raw in [false,true] {
        let bytes=recording(&[&[10,20,-100,-200]],raw,2);
        for parallel in [false,true] {
            let mut rd=Hdf5Reader::new(Cursor::new(bytes.clone())).unwrap();
            let mut out=Trace::default();
            if parallel { rd.decode_all_parallel(&mut out,4).unwrap(); } else { rd.decode_all(&mut out).unwrap(); }
            assert_eq!(out.events,vec![(1,2,1,10),(1,2,1,20)]);
            assert_evidence(&rd,0);
        }
    }
}

#[test]
fn timestamp_order_preserves_last_emitted_predecessor_after_skips() {
    let bytes=recording(&[&[10,20],&[1000,2000],&[15,25]],false,6);
    for parallel in [false,true] {
        let mut rd=Hdf5Reader::new(Cursor::new(bytes.clone())).unwrap();
        rd.dataset.chunks[1].size=2; // corrupt chunk must never become the predecessor
        let duplicate=rd.dataset.chunks[0];
        rd.dataset.chunks.insert(1,duplicate); // skipped reference must not reset it
        let mut out=Trace::default();
        if parallel { rd.decode_all_parallel(&mut out,4).unwrap(); } else { rd.decode_all(&mut out).unwrap(); }
        assert_eq!(out.events,vec![(1,2,1,10),(1,2,1,20),(1,2,1,15),(1,2,1,25)]);
        assert_eq!((rd.counters.bad_chunks,rd.counters.lost_events,rd.counters.bad_chunk_refs),(1,2,1));
        assert_eq!(rd.counters.cd_time_regressions,1);
        assert!(rd.ledger().records().iter().any(|r|r.cause==Cause::TimestampRegression));
    }
}

#[test]
fn timestamp_order_repeated_fault_traversal_counts_only_its_own_descents() {
    let bytes=recording(&[&[10,20],&[15,25]],true,4);
    for parallel in [false,true] {
        let mut rd=Hdf5Reader::new(Cursor::new(bytes.clone())).unwrap();
        for traversal in 1..=3 {
            let mut out=Trace::default();
            if parallel { rd.decode_all_parallel(&mut out,4).unwrap(); } else { rd.decode_all(&mut out).unwrap(); }
            assert_eq!(rd.counters.cd_time_regressions,traversal);
            assert_eq!(out.epochs.len(),1);
        }
    }
}
