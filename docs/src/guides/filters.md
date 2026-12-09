# Filtering events

The `unievent-filter-k` crate provides allocation-free, `no_std` event
filtering with three stages applied in order: region of interest (ROI),
optional pixel mask, and optional background activity filter (BAF).

## Setup

The filter borrows caller-owned state with no heap allocation:

```rust,ignore
use unievent_filter_k::{Baf, Config, Filter, Neighbourhood, Roi, Window};

let roi = Roi { x: 100, y: 50, width: 200, height: 100 };
let state_len = Filter::<u32>::state_len(roi).unwrap();
let mut state = vec![0u32; state_len];

let cfg = Config {
    roi,
    mask: None,
    baf: Some(Baf {
        neighbourhood: Neighbourhood::Cross,
        min_support: 1,
        window: Window::Fixed { dt: 1000 },
    }),
};

let mut filter = Filter::new(cfg, &mut state).unwrap();
```

`state_len` returns an `Option<usize>` and `Filter::new` returns a `Result`,
so the setup unwraps both. A filter with a BAF needs a state buffer of at
least `state_len` entries. A filter without a BAF needs none, and `state` can
be empty.

The type parameter (`u32` above) is the tick storage type, chosen via the
`Tick` trait. Options: `u16`, `u32`, `u64`. Larger types hold longer time
windows but use more state memory.

## Tick trait

The tick type sets two separate limits. Both are in timestamp ticks, which are
microseconds for events from the SDK's readers.

- **Window limit.** `Tick::LIMIT = 2^(BITS-2) - 1` is the largest window the
  tick type can represent. A window threshold is stored as a `u32`, so the
  largest threshold you can set is `min(Tick::LIMIT, u32::MAX)`. A larger
  `Window::Fixed { dt }`, or an `Adaptive` `dt_max`, is refused with
  `Error::WindowTooWide`. For `u64`, `LIMIT` is far above `u32::MAX`, so every
  `u32` threshold is accepted.
- **Backward tolerance.** `Tick::BACK = 2^(BITS-3) - 1` is how far behind the
  highest timestamp an event may arrive before the filter treats it as a reset.
  `REWIND = 1_000_000` caps it.

| Type | `LIMIT` | Largest window threshold, `min(LIMIT, u32::MAX)` | `BACK` | Effective backward tolerance, `min(REWIND, BACK)` |
|---|---|---|---|---|
| `u16` | 16,383 | 16,383 | 8,191 | 8,191 |
| `u32` | 1,073,741,823 | 1,073,741,823 | 536,870,911 | 1,000,000 |
| `u64` | 4,611,686,018,427,387,903 | 4,294,967,295 | 2,305,843,009,213,693,951 | 1,000,000 |

With a BAF enabled, an event more than the effective backward tolerance behind
the highest timestamp seen counts as an undeclared reset
(`undeclared_resets`). An event exactly that far behind does not. The filter
treats that event as the first of a new clock epoch and clears the pixel
state. The event still gets one ordinary outcome. If it reaches the BAF, it has
no supporting neighbors left, so it is excluded as `unsupported_uncertain` (as
`unsupported` when the current threshold is 0). Without a BAF, timestamps are
not checked.

## Three filter stages

### 1. ROI

`Roi { x, y, width, height }` defines a rectangular admission region. The
upper edges are excluded. Events outside are counted as `outside_roi`.
Membership is tested with wrapping subtraction from the ROI origin. Width and
height must be at least 1, or `Filter::new` returns `Error::EmptyRoi`.

### 2. Pixel mask

An optional bit array, one bit per ROI pixel, row-major from the ROI origin.
It is passed as `mask: Some(&words)`, where `words` is a `&[u32]`: pixel `i`
uses bit `i % 32` of word `i / 32`. `Filter::mask_len(roi)` gives the number
of words. A set bit **excludes** that pixel. Events on masked pixels are
counted as `masked`.

### 3. Background activity filter (BAF)

Keeps events that have recent neighbors:

- **Neighbourhood:** `Cross` (4 neighbors) or `Block` (8 neighbors).
- **min_support:** minimum number of recent neighbors required, from 1 to 4
  for `Cross` or 1 to 8 for `Block`.
- **Window:** how "recent" is defined.

The BAF ignores polarity. An event the BAF rejects still updates the time of
its own pixel, so later events nearby can count it as a neighbor.

Window modes:

| Mode | Behavior |
|---|---|
| `Window::Fixed { dt }` | A neighbor counts if its signed age is at most `dt` ticks (`age <= dt`). |
| `Window::Adaptive(Adaptive { period, history, k, dt_min, dt_max })` | The threshold comes from the quietest of up to `history` closed windows of `period` ticks each (`history` is 1 to `MAX_HISTORY`, which is 16). The quietest window has the fewest events per active pixel. The threshold is `k * active / events` (integer division), clamped to `dt_min..=dt_max`. It is `dt_max` when no window has closed or the quietest window holds no events. |

## Running the filter

```rust,ignore
use unievent_core::EventCD;

let events: &[EventCD] = /* ... */;
let mut keep = vec![false; events.len()];
filter.run(events, &mut keep)?;
```

`run()` writes one `bool` per event into `keep`. It does not allocate. If
`keep` is shorter than `events`, it returns `Error::KeepBuffer` before it
processes any event.

## Counts

```rust,ignore
let counts = filter.counts();
println!("admitted: {}, kept: {}", counts.admitted, counts.kept);
println!("outside_roi: {}", counts.outside_roi);
println!("masked: {}", counts.masked);
println!("unsupported: {}", counts.unsupported);
```

| Field | Meaning |
|---|---|
| `admitted` | Every input event processed, including those outside the ROI or masked |
| `kept` | Events retained after every enabled stage |
| `outside_roi` | Events outside the ROI |
| `masked` | In-ROI events on masked pixels |
| `unsupported` | Events with insufficient neighborhood support, whose support window does not cross the uncertainty boundary |
| `unsupported_uncertain` | Events with insufficient support whose support window crosses the uncertainty boundary (after construction, a gap, a reset or a pixel-state clear), so missing supporters are possible |
| `undeclared_resets` | Events far enough behind the clock to be handled as a reset that no `reset()` call declared; supplementary, not an exclusion |

`excluded()` is `outside_roi + masked + unsupported + unsupported_uncertain`.
`counts.closes()` returns `true` when `admitted == kept + excluded()`, a
consistency check. `undeclared_resets` is not part of that sum.

## Stream transitions

- `gap()`: declare lost input between the last event and the next. Pixel
  ticks, validity, the clock, closed adaptive history, the threshold and
  counts are kept. The state is marked uncertain, so later `unsupported`
  outcomes whose window reaches back before the next event land in
  `unsupported_uncertain`.
- `reset()`: start a new clock epoch after a timestamp restart. The clock
  and open adaptive window are forgotten and pixel validity is cleared when
  the next event arrives (with a BAF enabled). Closed adaptive history, the
  threshold, the configuration and counts survive. It does not increment
  `undeclared_resets`.
- `configure(new_cfg)`: change the configuration mid-stream.

The state contract: ROI membership does not depend on history, so ROI
changes take effect immediately. A `configure()` call that changes the ROI,
or that turns a BAF on from a configuration without one, forgets the clock and
clears pixel validity when the next event arrives. This is not the same as
`reset()`: it does not start a new adaptive clock epoch, and closed adaptive
history survives when both the old and new windows are adaptive with the same
period. Other changes (mask, support, neighbourhood, window) keep ticks and
clock. Counts always survive.

## Example: transitions

Source: `docs/examples/src/filter_transitions_1.rs`. It processes events in
four phases, calling `gap`, `reset` and `configure` between them, and prints
the cumulative counts after each:

```rust,ignore
{{#include ../../examples/src/filter_transitions_1.rs}}
```

```bash
cargo run --manifest-path docs/examples/Cargo.toml --release --bin filter_transitions_1
```

```text
phase 1:     admitted 4, kept 2, unsupported 1
after gap:   admitted 6, kept 3, unsupported_uncertain 2
after reset: admitted 8, kept 4, unsupported_uncertain 3, undeclared_resets 0
after configure: admitted 11, kept 5, outside_roi 1
closes: true
```

Phase 1: of four events, two have a recent cross-neighbor and are kept. The
first event has no prior state; its support window reaches back before the
filter's start, so it counts as `unsupported_uncertain`. The last one is far
from the others and counts as `unsupported`. After `gap`, the first post-gap
event has no support and its window reaches back before the gap, so it counts
as `unsupported_uncertain`. The second is kept, because the first one, 10 µs
earlier, supports it. After `reset`, pixel validity clears and the clock is
forgotten, and the same pair gives the same result: one
`unsupported_uncertain`, one kept.
`undeclared_resets` stays 0 because `reset()` was called explicitly. After
`configure` with a smaller ROI, one event falls outside and counts as
`outside_roi`. `closes()` confirms that the counts are consistent.

## Full example

Source: `docs/examples/src/filter_events.rs`

```rust,ignore
{{#include ../../examples/src/filter_events.rs}}
```

Run it from the repository root. It needs no recording; it filters four
events that the program creates:

```bash
cargo run --manifest-path docs/examples/Cargo.toml --release --bin filter_events
```

**Output** (synthetic events):

```text
admitted: 4
kept:     2
closes:   true
  event 0: rejected
  event 1: kept
  event 2: kept
  event 3: rejected
```
