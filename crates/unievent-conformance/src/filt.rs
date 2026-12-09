//! Event streams with records between them, for the filter-k tests, and one runner that feeds them in any cut.

use crate::gen::Rng;
use unievent_core::EventCD;
use unievent_filter_k::{Closed, Config, Counts, Filter, Tick};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Item {
    Ev(EventCD),
    Gap,
    Reset,
    /// Switch to configuration `n` of the runner's list.
    Config(u8),
}

/// Events over `w` x `h` pixels from `t0`, second `s` holding `rates[s]` noise events at random pixels and times and
/// `rates[s] / 6` bursts of 6 events within 2 ms and one pixel (what the background-activity filter keeps). Sorted by
/// time.
pub fn events(r: &mut Rng, w: u16, h: u16, t0: i64, rates: &[u64]) -> Vec<EventCD> {
    let mut v = Vec::new();
    let px = |r: &mut Rng, n: u16| r.below(n as u64) as u16;
    for (s, &n) in rates.iter().enumerate() {
        let base = t0 + s as i64 * 1_000_000;
        for _ in 0..n {
            v.push(EventCD { x: px(r, w), y: px(r, h), p: r.below(2) as i16, t: base + r.below(1_000_000) as i64 });
        }
        for _ in 0..n / 6 {
            let (x, y, t) = (px(r, w), px(r, h), base + r.below(998_000) as i64);
            for _ in 0..6 {
                let (dx, dy) = (r.below(2) as u16, r.below(2) as u16);
                v.push(EventCD { x: (x + dx).min(w - 1), y: (y + dy).min(h - 1), p: 1, t: t + r.below(2000) as i64 });
            }
        }
    }
    v.sort_by_key(|e| e.t);
    v
}

/// 16 bytes per item: an event's `EventCD::to_le_bytes`, or a record: `x = 0xFFFF`, its kind in `y`.
pub fn encode(items: &[Item]) -> Vec<u8> {
    let rec = |y: u16| EventCD { x: 0xFFFF, y, p: 0, t: 0 }.to_le_bytes();
    items
        .iter()
        .flat_map(|i| match *i {
            Item::Ev(e) => e.to_le_bytes(),
            Item::Gap => rec(0),
            Item::Reset => rec(1),
            Item::Config(n) => rec(2 + n as u16),
        })
        .collect()
}

fn decode(b: &[u8]) -> Vec<Item> {
    b.chunks_exact(16)
        .map(|c| {
            let u = |i: usize| u16::from_le_bytes([c[i], c[i + 1]]);
            match (u(0), u(2)) {
                (0xFFFF, 0) => Item::Gap,
                (0xFFFF, 1) => Item::Reset,
                (0xFFFF, n) => Item::Config((n - 2) as u8),
                (x, y) => Item::Ev(EventCD { x, y, p: u(4) as i16, t: i64::from_le_bytes(c[8..16].try_into().unwrap()) }),
            }
        })
        .collect()
}

/// What a filter delivered over a run: keep flags, counts, the windows it kept, the window it ended on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Out {
    pub keep: Vec<bool>,
    pub counts: Counts,
    pub history: Vec<Closed>,
    pub dt: u32,
}

/// Feeds `parts` (whole 16-byte items, as [`encode`] writes them) to one filter starting on `cfgs[0]`: the events of
/// each part between two records in one call, each record applied where it stands.
pub fn run<T: Tick + Default + Clone>(parts: &[&[u8]], cfgs: &[Config], state_len: usize) -> Out {
    let mut state = vec![T::default(); state_len];
    let mut f = Filter::<T>::new(cfgs[0], &mut state).expect("configuration");
    let mut keep = Vec::new();
    let mut flush = |f: &mut Filter<T>, evs: &mut Vec<EventCD>| {
        let mut k = vec![false; evs.len()];
        f.run(evs, &mut k).expect("keep buffer");
        keep.extend(k);
        evs.clear();
    };
    for p in parts {
        let mut evs = Vec::new();
        for it in decode(p) {
            match it {
                Item::Ev(e) => evs.push(e),
                rec => {
                    flush(&mut f, &mut evs);
                    match rec {
                        Item::Gap => f.gap(),
                        Item::Reset => f.reset(),
                        Item::Config(n) => f.configure(cfgs[n as usize]).expect("configuration"),
                        Item::Ev(_) => unreachable!(),
                    }
                }
            }
        }
        flush(&mut f, &mut evs);
    }
    Out { keep, counts: f.counts(), history: f.history().to_vec(), dt: f.dt() }
}
