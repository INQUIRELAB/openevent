//! Event Vision SDK stream types.
//!
//! - [`EventSlice`]: borrowed CD columns (no allocation; decoders' encoders and representations take it).
//! - [`EventBatch`] (feature `alloc`): owned CD columns that map 1:1 onto Arrow primitive arrays (`x: u16`,
//!   `y: u16`, `t: i64` microseconds, `p: u8`), with every other word class a decoder emits (triggers, OTHERS words,
//!   clock epochs) kept as [`Mark`]s in stream order; [`SoaSink`] fills one and drops nothing.
//!
//! `no_std`.
#![no_std]
#![forbid(unsafe_op_in_unsafe_fn)]

#[cfg(feature = "alloc")]
extern crate alloc;
#[cfg(feature = "std")]
extern crate std;

mod batch;
mod huge;

pub use batch::{BatchError, EventSlice};

/// Asks for huge pages over fresh storage `(address, bytes)` that grew together, by the rules columns follow.
pub fn advise_huge_pages(storage: &[(usize, usize)]) {
    huge::advise(storage)
}

pub fn huge_page_size() -> Option<usize> {
    huge::size()
}
#[cfg(feature = "alloc")]
pub use batch::{EventBatch, Mark, Placed, SoaSink};

#[cfg(test)]
mod tests {
    use crate::huge::{ask, free_blocks, huge_range, local_free_blocks, runs_on, thp_mode};

    /// Columns ask for huge pages only where the kernel gives them on asking (`madvise` mode),
    /// only over the whole huge pages inside their storage, at least 4 between the columns that grew together, and no
    /// more than the kernel has free blocks.
    /// Falsifies: "a column asks for huge pages the kernel would not give, or over memory it does not own".
    #[test]
    fn today_s2_huge_pages_asked_only_where_they_fit() {
        const M2: usize = 2 << 20;
        assert_eq!(thp_mode("always [madvise] never\n", "2097152\n", 4096), Some((M2, 9)), "x86-64 madvise mode");
        assert_eq!(thp_mode("always [madvise] never\n", "33554432\n", 16384), Some((32 << 20, 11)), "16 KiB pages, 32 MiB huge pages");
        let none = [("[always] madvise never", "2097152", 4096), ("always madvise [never]", "2097152", 4096), ("always [madvise] never", "", 4096), ("always [madvise] never", "3000000", 4096), ("always [madvise] never", "4096", 4096), ("always [madvise] never", "2097152", 0)];
        for (enabled, pmd, page) in none {
            assert_eq!(thp_mode(enabled, pmd, page), None, "mode {enabled:?}, huge page {pmd:?}, page {page}: no advice");
        }
        assert_eq!(huge_range(M2 + 4096, 6 * M2, M2), Some((2 * M2, 5 * M2)), "the whole huge pages inside an unaligned column");
        assert_eq!(huge_range(4 * M2, 3 * M2, M2), Some((4 * M2, 3 * M2)), "an aligned column");
        assert_eq!(huge_range(M2 + 1, 2 * M2 - 2, M2), None, "no whole huge page");
        assert_eq!(huge_range(M2 + 1, 100, M2), None, "a column inside one huge page");
        assert_eq!(huge_range(usize::MAX - M2, 2 * M2, M2), None, "past the address space");
        let info = "Node 0, zone      DMA      1      0      0      0      0      0      0      0      1      1      2 \n\
                    Node 0, zone    DMA32    372    736    459    643    224     86     66     57     46     13     80 \n\
                    Node 0, zone   Normal  44522  40358  29830  22088  14099      2      2      1      0      0      0 \n\
                    Node 1, zone   Normal  53146  23167  10016   5937    816      4      1      2      1      3      5 \n";
        assert_eq!(free_blocks(info, 9), 3 + 2 * 5, "free 2 MiB blocks of user zones: order 9, each of order 10 counting twice, DMA and DMA32 left out");
        assert_eq!(free_blocks(info, 10), 5, "free blocks of order 10");
        assert!(ask(100, M2, M2) == M2 && ask(100, M2 - 1, M2) == 0, "one whole huge page is worth asking for");
    }

    #[test]
    fn today_huge_pages_asked_for_as_many_as_free_blocks() {
        const M2: usize = 2 << 20;
        assert_eq!(ask(9, 5 * M2, M2), 5 * M2, "HUGE_PAGES_ASKED_WHILE_A_FREE_BLOCK_EACH");
        assert_eq!(ask(6, 10 * M2, M2), 6 * M2, "HUGE_PAGES_ASKED_UP_TO_THE_FREE_BLOCKS");
        assert_eq!(ask(0, 10 * M2, M2), 0, "HUGE_PAGES_NOT_ASKED_WITHOUT_A_FREE_BLOCK");
    }

    #[test]
    fn today_huge_pages_asked_from_the_nodes_the_columns_fault_on() {
        let info = "Node 0, zone    DMA32    239    366    376    475    329    184    121     61     56     43    339 \n\
                    Node 0, zone   Normal  45185  49333   5051   4054    749  17927  18146   9493   7491   9395   1782 \n\
                    Node 1, zone   Normal  66786  99813 109585 248834 213890  96090  35525   2652    261      0      0 \n";
        assert_eq!(local_free_blocks(info, 9, 1 << 1), 0, "NODE_WITHOUT_FREE_BLOCKS_GIVES_NONE");
        assert_eq!(local_free_blocks(info, 9, 1 << 0), 9395 + 2 * 1782, "NODE_ZERO_ALONE_WITHOUT_DMA32");
        assert_eq!(local_free_blocks(info, 9, 0b11), free_blocks(info, 9), "BOTH_NODES_ARE_ALL_NODES");
        let cpus = |list: &[usize]| {
            let mut m = [0u64; 2];
            list.iter().for_each(|&c| m[c / 64] |= 1 << (c % 64));
            m
        };
        assert!(runs_on("32-63\n", &cpus(&[36, 51])) && !runs_on("0-31\n", &cpus(&[36, 51])), "AFFINITY_36_TO_51_IS_NODE_ONE");
        assert!(runs_on("0-3,8,10-11\n", &cpus(&[8])) && !runs_on("0-3,8,10-11\n", &cpus(&[9])) && runs_on("64-127", &cpus(&[100])), "CPULIST_RANGES_AND_SINGLES");
    }
}
