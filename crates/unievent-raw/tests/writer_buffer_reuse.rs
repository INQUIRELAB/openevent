use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
use unievent_core::Geometry;
use unievent_evt::{AnyDecoder, Decoder, EvtFormat, TimeBase, WordOrder};
use unievent_raw::{write_raw, FormatSpec, RawHeader};
use unievent_stream::{EventBatch, SoaSink};

static TAKEN: AtomicUsize = AtomicUsize::new(0);
struct Counting;
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        TAKEN.fetch_add(l.size(), SeqCst);
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) { unsafe { System.dealloc(p, l) } }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        TAKEN.fetch_add(n.saturating_sub(l.size()), SeqCst);
        unsafe { System.realloc(p, l, n) }
    }
}
#[global_allocator]
static A: Counting = Counting;

fn events(n: usize) -> EventBatch {
    let mut b = EventBatch::with_capacity(Geometry::new(640, 480), n);
    for i in 0..n {
        b.push((i * 7 % 640) as u16, (i * 13 % 480) as u16, (i % 2) as u8, (i / 3) as i64);
    }
    b
}

fn read_back(path: &std::path::Path, format: EvtFormat, order: WordOrder) -> EventBatch {
    let file = std::fs::read(path).unwrap();
    let mut rd: &[u8] = &file;
    let h = RawHeader::read(&mut rd).unwrap();
    let mut back = EventBatch::new(Geometry::new(640, 480));
    let mut d = AnyDecoder::new(format, Some(Geometry::new(640, 480)), order, TimeBase::Absolute);
    let mut s = SoaSink::new(&mut back);
    d.decode(&file[h.header_bytes as usize..], &mut s);
    d.finish(&mut s);
    drop(s);
    back
}

#[test]
fn today_write_raw_reuses_its_payload_buffer() {
    let dir = tempfile::tempdir().unwrap();
    let ev = events(1 << 20);
    for (format, order) in [(EvtFormat::Evt2, WordOrder::Native), (EvtFormat::Evt21, WordOrder::Legacy), (EvtFormat::Evt3, WordOrder::Native)] {
        let spec = FormatSpec { format, geometry: Some(Geometry::new(640, 480)), word_order: order };
        let path = dir.path().join("out.raw");
        let mut taken = Vec::new();
        for _ in 0..3 {
            let before = TAKEN.load(SeqCst);
            let bytes = write_raw(&path, &spec, &ev.as_slice(), &[]).unwrap();
            taken.push((TAKEN.load(SeqCst) - before, bytes));
            let back = read_back(&path, format, order);
            assert!(back.x() == ev.x() && back.y() == ev.y() && back.p() == ev.p() && back.t() == ev.t(), "WRITE_RAW_READS_BACK_EXACT {format:?}");
        }
        assert!(taken[1].0 < (1 << 20) && taken[2].0 < (1 << 20), "WRITE_RAW_REUSES_ITS_PAYLOAD_BUFFER {format:?}: {taken:?}");
    }
}
