//! A crafted version-1 B-tree whose level-1 node lists itself as every child must be refused with an error, in
//! bounded memory, by both B-tree walkers (chunk index and group symbol table).
//! Falsifies: "File::chunked_dataset and File::child never allocate without bound on a B-tree cycle".
//! The allocator of this test binary refuses any allocation that would take live heap past CAP, so a walker that
//! keeps pushing the node's 65,535 self-references aborts the binary ("memory allocation ... failed") instead of
//! returning; the fixed walkers return `Corrupt` after reading the node once.

use std::alloc::{GlobalAlloc, Layout, System};
use std::io::Cursor;
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
use unievent_hdf5::h5::{File, H5Error, Msg, MSG_DATASPACE, MSG_DATATYPE, MSG_LAYOUT, MSG_SYMTAB};

const CAP: usize = 256 << 20;
static LIVE: AtomicUsize = AtomicUsize::new(0);

struct Capped;
unsafe impl GlobalAlloc for Capped {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        if LIVE.fetch_add(l.size(), SeqCst) + l.size() > CAP {
            LIVE.fetch_sub(l.size(), SeqCst);
            return std::ptr::null_mut();
        }
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) };
        LIVE.fetch_sub(l.size(), SeqCst);
    }
}
#[global_allocator]
static A: Capped = Capped;

const NODE: u64 = 128;
const USED: u16 = 65535;

/// Superblock version 0 (offsets and lengths 8 bytes, base address 0), padded to `NODE`.
fn superblock() -> Vec<u8> {
    let mut f = vec![0u8; NODE as usize];
    f[..8].copy_from_slice(b"\x89HDF\r\n\x1a\n");
    f[13] = 8;
    f[14] = 8;
    f[16] = 4;
    f
}

/// TREE node header: type, level, entries in use, no siblings.
fn tree_header(f: &mut Vec<u8>, typ: u8, level: u8, used: u16) {
    f.extend_from_slice(b"TREE");
    f.extend_from_slice(&[typ, level]);
    f.extend_from_slice(&used.to_le_bytes());
    f.extend_from_slice(&u64::MAX.to_le_bytes());
    f.extend_from_slice(&u64::MAX.to_le_bytes());
}

fn assert_corrupt<T>(r: Result<T, H5Error>, what: &str) {
    match r {
        Err(H5Error::Corrupt(s)) => eprintln!("{what}: refused: {s}"),
        Err(e) => panic!("{what}: expected Corrupt, got {e}"),
        Ok(_) => panic!("{what}: a malformed B-tree (cycle or level mismatch) was accepted"),
    }
}

#[test]
fn chunk_btree_self_cycle_is_refused_in_bounded_memory() {
    // rank-1 dataset: chunk keys are size(4) + filter mask(4) + 2 offsets(8 each) = 24 bytes, then a child address.
    let mut f = superblock();
    tree_header(&mut f, 1, 1, USED);
    for _ in 0..USED {
        f.extend_from_slice(&[0u8; 24]);
        f.extend_from_slice(&NODE.to_le_bytes());
    }
    f.extend_from_slice(&[0u8; 24]);
    assert_corrupt(File::open(Cursor::new(f)).expect("superblock").chunked_dataset(&dataset_msgs()), "chunk B-tree");
}

/// Messages of a rank-1 chunked dataset whose chunk B-tree root is `NODE`.
fn dataset_msgs() -> [Msg; 3] {
    let mut ly = vec![3u8, 2, 2];
    ly.extend_from_slice(&NODE.to_le_bytes());
    ly.extend_from_slice(&1024u32.to_le_bytes());
    ly.extend_from_slice(&16u32.to_le_bytes());
    [
        Msg { typ: MSG_DATASPACE, data: [&[1u8, 1, 0, 0, 0, 0, 0, 0][..], &1_000_000u64.to_le_bytes()].concat() },
        Msg { typ: MSG_DATATYPE, data: vec![0x16, 0, 0, 0, 16, 0, 0, 0] },
        Msg { typ: MSG_LAYOUT, data: ly },
    ]
}

/// A level-1 node whose one child is another level-1 node (no cycle): the child must sit at level 0.
#[test]
fn chunk_btree_child_level_must_be_parent_minus_one() {
    let mut f = superblock();
    let child = NODE + 24 + 32 + 24;
    tree_header(&mut f, 1, 1, 1);
    f.extend_from_slice(&[0u8; 24]);
    f.extend_from_slice(&child.to_le_bytes());
    f.extend_from_slice(&[0u8; 24]);
    tree_header(&mut f, 1, 1, 0);
    f.extend_from_slice(&[0u8; 24]);
    assert_corrupt(File::open(Cursor::new(f)).expect("superblock").chunked_dataset(&dataset_msgs()), "chunk B-tree level");
}

#[test]
fn group_btree_self_cycle_is_refused_in_bounded_memory() {
    // group node entries: key = local-heap offset (8), then a child address (8); the body starts with key 0.
    let mut f = superblock();
    tree_header(&mut f, 0, 1, USED);
    f.extend_from_slice(&[0u8; 8]);
    for _ in 0..USED {
        f.extend_from_slice(&NODE.to_le_bytes());
        f.extend_from_slice(&[0u8; 8]);
    }
    let heap = f.len() as u64;
    f.extend_from_slice(b"HEAP\0\0\0\0");
    f.extend_from_slice(&16u64.to_le_bytes());
    f.extend_from_slice(&u64::MAX.to_le_bytes());
    f.extend_from_slice(&(heap + 32).to_le_bytes());
    f.extend_from_slice(&[0u8; 16]);
    let mut h = File::open(Cursor::new(f)).expect("superblock");
    let group = [Msg { typ: MSG_SYMTAB, data: [NODE.to_le_bytes(), heap.to_le_bytes()].concat() }];
    assert_corrupt(h.child(&group, "events"), "group B-tree");
}
