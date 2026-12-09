//! A table position leaving more than the documented 256 MiB cap must be rejected before reading that suffix.
use std::io::{Cursor, Read, Seek, SeekFrom};
use unievent_aedat::{Aedat4Reader, AedatError};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicIsize, Ordering::SeqCst};

static LIVE: AtomicIsize = AtomicIsize::new(0);
static PEAK: AtomicIsize = AtomicIsize::new(0);
struct Counting;
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(l) };
        if !p.is_null() {
            let n = LIVE.fetch_add(l.size() as isize, SeqCst) + l.size() as isize;
            PEAK.fetch_max(n, SeqCst);
        }
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) };
        LIVE.fetch_sub(l.size() as isize, SeqCst);
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        let q = unsafe { System.realloc(p, l, n) };
        if !q.is_null() {
            let live = LIVE.fetch_add(n as isize - l.size() as isize, SeqCst) + n as isize - l.size() as isize;
            PEAK.fetch_max(live, SeqCst);
        }
        q
    }
}
#[global_allocator]
static A: Counting = Counting;
/// The real bytes followed by `extra` virtual zero bytes.
struct Tail {
    real: Cursor<Vec<u8>>,
    extra: u64,
    pos: u64,
}
impl Read for Tail {
    fn read(&mut self, b: &mut [u8]) -> std::io::Result<usize> {
        let n = self.real.get_ref().len() as u64;
        if self.pos < n {
            self.real.set_position(self.pos);
            let k = self.real.read(b)?;
            self.pos += k as u64;
            return Ok(k);
        }
        let left = (n + self.extra).saturating_sub(self.pos);
        let k = (b.len() as u64).min(left) as usize;
        b[..k].fill(0);
        self.pos += k as u64;
        Ok(k)
    }
}
impl Seek for Tail {
    fn seek(&mut self, s: SeekFrom) -> std::io::Result<u64> {
        let end = self.real.get_ref().len() as u64 + self.extra;
        self.pos = match s {
            SeekFrom::Start(p) => p,
            SeekFrom::End(d) => (end as i64 + d) as u64,
            SeekFrom::Current(d) => (self.pos as i64 + d) as u64,
        };
        Ok(self.pos)
    }
}


#[test]
fn today_early_table_position_in_a_huge_file_is_refused_before_allocating() {
    const TABLE_CAP: isize = 1 << 28;
    let mut b = include_bytes!("../fixtures/sample_small.aedat4").to_vec();
    let dtp = Aedat4Reader::new(Cursor::new(b.clone())).unwrap().data_table_position;
    let hsize = u32::from_le_bytes(b[14..18].try_into().unwrap()) as usize;
    let first_packet = 18 + hsize;
    let at = b[14..first_packet].windows(8).position(|w| w == dtp.to_le_bytes()).expect("dataTablePosition in the header") + 14;
    b[at..at + 8].copy_from_slice(&(first_packet as i64).to_le_bytes());
    let src = Tail { real: Cursor::new(b), extra: 2 << 30, pos: 0 };
    let base = LIVE.load(SeqCst);
    PEAK.store(base, SeqCst);
    let result = Aedat4Reader::new(src);
    let peak = PEAK.load(SeqCst) - base;
    assert!(matches!(result, Err(AedatError::Corrupt(ref s)) if s.starts_with("FileDataTable at ") && s.ends_with("(limit 268435456)")), "expected the AEDAT table-cap error");
    assert!(peak <= 2 * TABLE_CAP, "AEDAT table peak {peak} exceeds twice the 256 MiB cap");
}
