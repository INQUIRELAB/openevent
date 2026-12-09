//! Huge pages for large columns. A fresh column's first write to each 4 KiB page faults it in: for a whole recording
//! decoded into columns that is one fault per 4 KiB written, more time than the decoding itself. Where the kernel
//! hands out huge pages only to memory that asks (`madvise` mode, the common default), fresh columns holding at least
//! [`MIN_PAGES`] whole huge pages between them ask for them, as numpy does for its arrays: one fault then maps 2 MiB
//! (on x86-64). A kernel short of free huge blocks would stall those faults in compaction, so the columns ask for no
//! more huge pages than the nodes they run on have free blocks; the rest keeps small pages. Moving huge pages to grow a column copies them, so a
//! sink told how many rows are coming takes half again as much room there ([`roomy`]); room never written costs no
//! memory. The rules are pure functions here; [`advise`] and [`roomy`] read the kernel's state (Linux, `std`).
#![cfg_attr(not(all(feature = "std", target_os = "linux")), allow(dead_code))]

/// Fewest whole huge pages, over the columns that grew together, worth asking for.
pub(crate) const MIN_PAGES: usize = 1;

const SMALLEST_HUGE_PAGE: usize = 1 << 20;

/// The huge page size and its order in small pages, when `enabled` (the contents of
/// `/sys/kernel/mm/transparent_hugepage/enabled`) selects `madvise` and `pmd_size` (of `hpage_pmd_size`) is a power of
/// two above the small page size `page`. `None` in every other mode: `never` gives none, `always` gives them without
/// asking.
pub(crate) fn thp_mode(enabled: &str, pmd_size: &str, page: usize) -> Option<(usize, u32)> {
    if !enabled.split_whitespace().any(|w| w == "[madvise]") {
        return None;
    }
    let pmd: usize = pmd_size.trim().parse().ok()?;
    if !page.is_power_of_two() || !pmd.is_power_of_two() || pmd <= page {
        return None;
    }
    Some((pmd, (pmd / page).trailing_zeros()))
}

/// The whole huge pages of `pmd` bytes inside `[p, p + bytes)`: their start and length, `None` when there is none.
pub(crate) fn huge_range(p: usize, bytes: usize, pmd: usize) -> Option<(usize, usize)> {
    let a = p.checked_add(pmd - 1)? & !(pmd - 1);
    let e = p.checked_add(bytes)? & !(pmd - 1);
    if e > a {
        Some((a, e - a))
    } else {
        None
    }
}

/// Free blocks of `order` small pages, counting each larger free block as the blocks it splits into, over every node
/// of `buddyinfo` (the contents of `/proc/buddyinfo`: `Node 0, zone Normal` then one count per order from 0) and every
/// zone but `DMA` and `DMA32`, whose blocks the kernel keeps back from user memory: counting them asks for huge pages
/// that fault into direct compaction.
pub(crate) fn free_blocks(buddyinfo: &str, order: u32) -> usize {
    let order = order as usize;
    let line = |l: &str| -> usize {
        l.split_whitespace().skip(4).enumerate().filter(|&(o, _)| o >= order).map(|(o, c)| c.parse::<usize>().unwrap_or(0).checked_shl((o - order) as u32).unwrap_or(0)).sum()
    };
    let user = |l: &str| !matches!(l.split_whitespace().nth(3), Some("DMA" | "DMA32"));
    buddyinfo.lines().filter(|l| user(l)).map(line).sum()
}

pub(crate) fn local_free_blocks(buddyinfo: &str, order: u32, nodes: u64) -> usize {
    let node = |l: &str| l.split_whitespace().nth(1).and_then(|n| n.trim_end_matches(',').parse::<u32>().ok());
    buddyinfo.lines().filter(|l| node(l).is_some_and(|n| n < 64 && nodes >> n & 1 == 1)).map(|l| free_blocks(l, order)).sum()
}

pub(crate) fn runs_on(cpulist: &str, cpus: &[u64]) -> bool {
    let set = |c: usize| cpus.get(c / 64).is_some_and(|w| w >> (c % 64) & 1 == 1);
    cpulist.trim().split(',').filter_map(|r| {
        let (a, b) = r.split_once('-').unwrap_or((r, r));
        Some((a.parse::<usize>().ok()?, b.parse::<usize>().ok()?))
    }).any(|(a, b)| (a..=b.min(cpus.len() * 64)).any(set))
}

/// Whether `len` bytes of huge pages of `pmd` bytes are worth asking for: at least [`MIN_PAGES`] of them.
pub(crate) fn worth(len: usize, pmd: usize) -> bool {
    len >= MIN_PAGES * pmd
}

/// The bytes of `len` bytes of huge pages of `pmd` bytes asked for while `free` blocks are free: one huge page per free
/// block at most, and none when that is not worth asking for.
pub(crate) fn ask(free: usize, len: usize, pmd: usize) -> usize {
    let n = (len / pmd).min(free) * pmd;
    if worth(n, pmd) { n } else { 0 }
}

/// The text of the file at `path` read into `buf`, without allocating; `None` when it cannot be read or does not fit.
#[cfg(all(feature = "std", target_os = "linux"))]
fn read_into<'b>(path: &str, buf: &'b mut [u8]) -> Option<&'b str> {
    use std::io::Read;
    let mut f = std::fs::File::open(path).ok()?;
    let mut n = 0;
    while n < buf.len() {
        match f.read(&mut buf[n..]) {
            Ok(0) => return core::str::from_utf8(&buf[..n]).ok(),
            Ok(k) => n += k,
            Err(_) => return None,
        }
    }
    None
}

/// The kernel's huge-page mode ([`thp_mode`]), read once.
#[cfg(all(feature = "std", target_os = "linux"))]
fn mode() -> Option<(usize, u32)> {
    use core::ffi::{c_int, c_long};
    use std::sync::OnceLock;
    extern "C" {
        fn sysconf(name: c_int) -> c_long;
    }
    const SC_PAGESIZE: c_int = 30;
    static MODE: OnceLock<Option<(usize, u32)>> = OnceLock::new();
    *MODE.get_or_init(|| {
        let (mut a, mut b) = ([0u8; 256], [0u8; 64]);
        let enabled = read_into("/sys/kernel/mm/transparent_hugepage/enabled", &mut a)?;
        let pmd = read_into("/sys/kernel/mm/transparent_hugepage/hpage_pmd_size", &mut b)?;
        // SAFETY: sysconf reads a constant of the system; _SC_PAGESIZE is 30 in glibc and musl on Linux.
        let page = unsafe { sysconf(SC_PAGESIZE) };
        thp_mode(enabled, pmd, usize::try_from(page).ok()?)
    })
}

#[cfg(all(feature = "std", target_os = "linux"))]
fn local_nodes() -> Option<u64> {
    use core::ffi::{c_int, c_void};
    use std::sync::OnceLock;
    extern "C" {
        fn sched_getaffinity(pid: c_int, size: usize, mask: *mut c_void) -> c_int;
    }
    static LISTS: OnceLock<std::vec::Vec<(u32, std::string::String)>> = OnceLock::new();
    let lists = LISTS.get_or_init(|| {
        let Ok(dir) = std::fs::read_dir("/sys/devices/system/node") else { return std::vec::Vec::new() };
        dir.filter_map(|e| {
            let e = e.ok()?;
            let n = e.file_name().to_str()?.strip_prefix("node")?.parse::<u32>().ok()?;
            Some((n, std::fs::read_to_string(e.path().join("cpulist")).ok()?))
        }).collect()
    });
    let mut cpus = [0u64; 16];
    // SAFETY: the mask is 1024 bits of writable memory owned here; the call writes at most `size` bytes of it.
    if unsafe { sched_getaffinity(0, core::mem::size_of_val(&cpus), cpus.as_mut_ptr().cast()) } != 0 {
        return None;
    }
    let nodes = lists.iter().filter(|(n, l)| *n < 64 && runs_on(l, &cpus)).fold(0u64, |m, (n, _)| m | 1 << n);
    (nodes != 0).then_some(nodes)
}

/// Asks for huge pages over the whole huge pages inside each `(address, bytes)` of `cols`, the fresh storage of
/// columns that grew together, by the rules above (an entry of 0 bytes is skipped).
#[cfg(all(feature = "std", target_os = "linux"))]
pub(crate) fn advise(cols: &[(usize, usize)]) {
    use core::ffi::{c_int, c_void};
    extern "C" {
        fn madvise(addr: *mut c_void, len: usize, advice: c_int) -> c_int;
    }
    const MADV_HUGEPAGE: c_int = 14;
    if cols.iter().map(|&(_, b)| b).sum::<usize>() < MIN_PAGES * SMALLEST_HUGE_PAGE {
        return;
    }
    let Some((pmd, order)) = mode() else { return };
    let ranges = cols.iter().filter_map(|&(p, bytes)| huge_range(p, bytes, pmd));
    let len: usize = ranges.clone().map(|(_, l)| l).sum();
    if !worth(len, pmd) {
        return;
    }
    let mut buf = [0u8; 16 << 10];
    let Some(info) = read_into("/proc/buddyinfo", &mut buf) else { return };
    let free = local_nodes().map_or_else(|| free_blocks(info, order), |nodes| local_free_blocks(info, order, nodes));
    let mut left = ask(free, len, pmd);
    for (a, l) in ranges {
        let l = l.min(left);
        if l == 0 {
            break;
        }
        left -= l;
        // SAFETY: the range lies inside a column's allocation, which its batch owns; MADV_HUGEPAGE changes no
        // content, only how the range's later faults map pages. A refusal leaves small pages, as before.
        unsafe { madvise(a as *mut c_void, l, MADV_HUGEPAGE) };
    }
}

/// Whether columns of `bytes` in all would ask for huge pages: then a sink told how many rows are coming takes half
/// again as much room.
#[cfg(all(feature = "std", target_os = "linux"))]
pub(crate) fn roomy(bytes: usize) -> bool {
    bytes >= MIN_PAGES * SMALLEST_HUGE_PAGE && mode().is_some_and(|(pmd, _)| worth(bytes, pmd))
}

#[cfg(all(feature = "std", target_os = "linux"))]
pub(crate) fn size() -> Option<usize> {
    mode().map(|(pmd, _)| pmd)
}

#[cfg(not(all(feature = "std", target_os = "linux")))]
pub(crate) fn size() -> Option<usize> {
    None
}

#[cfg(not(all(feature = "std", target_os = "linux")))]
pub(crate) fn advise(_: &[(usize, usize)]) {}

#[cfg(not(all(feature = "std", target_os = "linux")))]
pub(crate) fn roomy(_: usize) -> bool {
    false
}
