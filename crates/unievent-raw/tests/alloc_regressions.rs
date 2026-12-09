//! An unterminated RAW header must stop at the 1 MiB cap, with peak live reader memory below twice that cap.
use std::io::{BufReader, Read};
use unievent_raw::{RawHeader, MAX_HEADER_BYTES};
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
/// '%' followed by `n` bytes of 'a' and no newline, generated on the fly.
struct Endless {
    left: u64,
    first: bool,
}
impl Read for Endless {
    fn read(&mut self, b: &mut [u8]) -> std::io::Result<usize> {
        if self.left == 0 || b.is_empty() {
            return Ok(0);
        }
        let k = (b.len() as u64).min(self.left) as usize;
        b[..k].fill(b'a');
        if self.first {
            b[0] = b'%';
            b[1] = b' ';
            self.first = false;
        }
        self.left -= k as u64;
        Ok(k)
    }
}


#[test]
fn today_unterminated_header_line_is_refused_at_the_cap() {
    let mut r = BufReader::new(Endless { left: 1 << 30, first: true });
    let base = LIVE.load(SeqCst);
    PEAK.store(base, SeqCst);
    let error = RawHeader::read(&mut r).expect_err("a 1 GiB header line was accepted");
    let peak = (PEAK.load(SeqCst) - base) as u64;
    assert_eq!(error.kind(), std::io::ErrorKind::InvalidData, "RAW header cap error kind");
    assert_eq!(error.to_string(), "RAW header longer than 1048576 bytes", "RAW header cap diagnostic");
    assert!(peak <= 2 * MAX_HEADER_BYTES + 16_384, "RAW header peak {peak} exceeds twice the 1 MiB cap");
}
