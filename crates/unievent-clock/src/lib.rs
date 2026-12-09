//! Sensor time (invariant I4). Ticks are kept raw with wraps counted in; a clock epoch is a stretch of them with one
//! tick unit and no discontinuity. [`Epochs`] issues epoch ids, never one twice, each with its [`Opening`] and unit.
//! Host time is a [`HostMapping`] per epoch: offset, skew, uncertainty, the samples it rests on and the ticks over
//! which it holds. A mapping fitted without bracket evidence has no finite uncertainty, since transport delay is
//! unbounded without it. Sensor time is never wall time; only a mapping relates the two.
//!
//! `no_std`, no allocation.
#![no_std]

/// A stretch of sensor time with one tick unit and no discontinuity; a reset or restart opens a new one (I4).
/// Ids count from 1 per stream and boot; 0: no epoch opened yet.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ClockEpochId(pub u64);

/// Why an epoch opened. A wrap opens none: it is counted inside its epoch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Opening {
    /// The first epoch of a stream and boot.
    Start,
    /// The sensor clock fell back without a wrap.
    Reset,
    /// The source restarted (a new decoder or driver) within the stream and boot.
    Restart,
    /// A condition the backend declares in `ClockContract::epochs`, named as there.
    Declared(&'static str),
}

/// One clock epoch: its id, its tick unit and why it opened.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ClockEpoch {
    pub id: ClockEpochId,
    /// Ticks per second in this epoch.
    pub tick_hz: u32,
    pub opening: Opening,
}

/// Issues the epochs of one stream and boot in increasing order. A restarted source continues the allocator of the
/// one it replaces, so no id is issued twice.
#[derive(Clone, Debug, Default)]
pub struct Epochs {
    last: u64,
}

impl Epochs {
    pub fn new() -> Self {
        Self::default()
    }
    /// The last epoch issued; 0 before any.
    pub fn last(&self) -> ClockEpochId {
        ClockEpochId(self.last)
    }
    /// Opens the next epoch with its own tick unit. `None` once ids are exhausted: the source starts a new boot.
    pub fn open(&mut self, tick_hz: u32, opening: Opening) -> Option<ClockEpoch> {
        self.last = self.last.checked_add(1)?;
        Some(ClockEpoch { id: ClockEpochId(self.last), tick_hz, opening })
    }
}

/// One observation relating a tick to host time. `after_ns` is a host time no earlier than the tick (the arrival
/// stamp); `before_ns`, when known, one no later than it (a request sent before the sensor latched the tick). Both
/// together bracket the tick's host time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sample {
    pub tick: u64,
    pub after_ns: i64,
    pub before_ns: Option<i64>,
}

impl Sample {
    fn bracket(&self) -> Option<(i128, i128)> {
        self.before_ns.filter(|&b| b <= self.after_ns).map(|b| (b as i128, self.after_ns as i128))
    }
}

/// What kind of samples a mapping rests on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Basis {
    /// Brackets only; arrival-only samples are left out.
    Bracketed,
    /// Arrival stamps only: the offset is their lower envelope, the skew 0, and the uncertainty unbounded.
    ArrivalOnly,
}

/// The samples a mapping rests on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Provenance {
    pub basis: Basis,
    pub samples: u32,
}

/// Host time of a tick in one epoch: `offset_ns + ns(tick) * (1 + skew_ppb / 1e9)`, within `uncertainty_ns`
/// (`None`: unbounded), for ticks inside `valid` (inclusive).
/// No SDK component consumes this mapping yet; callers may fit and apply one explicitly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct HostMapping {
    pub epoch: ClockEpochId,
    pub tick_hz: u32,
    pub offset_ns: i64,
    pub skew_ppb: i64,
    pub uncertainty_ns: Option<u64>,
    pub provenance: Provenance,
    pub valid: (u64, u64),
}

const NS: i128 = 1_000_000_000;

impl HostMapping {
    /// Fits bracketed evidence at the nominal rate when its offset intervals intersect. Otherwise the slope
    /// through the first and last bracket midpoints is constrained by every pair of brackets, with a nonnegative
    /// clock rate. The uncertainty encloses every bracket, rather than claiming their midpoint is the truth.
    /// Arrival-only evidence uses the lower envelope with unbounded uncertainty. Valid only over samples used.
    /// `None` without samples, a tick unit, a feasible affine bracket fit, or representable result fields.
    pub fn fit(epoch: &ClockEpoch, samples: &[Sample]) -> Option<Self> {
        if epoch.tick_hz == 0 {
            return None;
        }
        let ns = |tick: u64| tick as i128 * NS / epoch.tick_hz as i128;
        let bracketed = samples.iter().any(|s| s.bracket().is_some());
        let used = || samples.iter().filter(move |s| !bracketed || s.bracket().is_some());
        let first = used().min_by_key(|s| s.tick)?;
        let last = used().max_by_key(|s| s.tick)?;
        let n = used().count() as u32;
        let (offset, skew, uncertainty) = if bracketed {
            let nominal_lo = used().map(|s| s.bracket().unwrap().0 - ns(s.tick)).max()?;
            let nominal_hi = used().map(|s| s.bracket().unwrap().1 - ns(s.tick)).min()?;
            let skew = if nominal_lo <= nominal_hi {
                0 // Uneven bracket widths are uncertainty, not evidence of skew.
            } else {
                let (mut low, mut high) = (-NS, i64::MAX as i128);
                for a in used() {
                    for b in used().filter(|b| b.tick >= a.tick) {
                        let dt = ns(b.tick) - ns(a.tick);
                        let (ab, aa) = a.bracket()?;
                        let (bb, ba) = b.bracket()?;
                        if dt == 0 {
                            if ab > ba || bb > aa { return None; }
                        } else {
                            // A common offset exists exactly when every lower interval endpoint is at most
                            // every upper one. Keep signed division outward, including negative slopes.
                            let ceil = |v: i128| -(-v).div_euclid(dt);
                            low = low.max(ceil((bb - aa - dt) * NS));
                            high = high.min(((ba - ab - dt) * NS).div_euclid(dt));
                        }
                    }
                }
                if low > high { return None; }
                let span = ns(last.tick) - ns(first.tick);
                let mid = |s: &Sample| { let (b, a) = s.bracket().unwrap(); a + b };
                let midpoint = if span > 0 { (mid(last) - mid(first) - 2 * span) * NS / (2 * span) } else { 0 };
                midpoint.clamp(low, high)
            };
            let scaled = |tick| { let n = ns(tick); n.checked_add(n.checked_mul(skew)? / NS) };
            let (mut lo, mut hi) = (i128::MIN, i128::MAX);
            for s in used() {
                let (b, a) = s.bracket()?;
                let at = scaled(s.tick)?;
                lo = lo.max(b - at);
                hi = hi.min(a - at);
            }
            let offset = (lo + hi) / 2;
            let mut worst = 0;
            for s in used() {
                let at = offset + scaled(s.tick)?;
                let (b, a) = s.bracket()?;
                worst = worst.max((at - b).abs()).max((at - a).abs());
            }
            (offset, skew, Some(u64::try_from(worst).ok()?))
        } else {
            (used().map(|s| s.after_ns as i128 - ns(s.tick)).min()?, 0, None)
        };
        Some(Self {
            epoch: epoch.id,
            tick_hz: epoch.tick_hz,
            offset_ns: i64::try_from(offset).ok()?,
            skew_ppb: i64::try_from(skew).ok()?,
            uncertainty_ns: uncertainty,
            provenance: Provenance { basis: if bracketed { Basis::Bracketed } else { Basis::ArrivalOnly }, samples: n },
            valid: (first.tick, last.tick),
        })
    }

    /// Host time of `tick`; `None` outside the validity interval or with a zero tick rate.
    pub fn host_ns(&self, tick: u64) -> Option<i64> {
        if self.tick_hz == 0 || tick < self.valid.0 || tick > self.valid.1 {
            return None;
        }
        let ns = tick as i128 * NS / self.tick_hz as i128;
        let value = (self.offset_ns as i128).checked_add(ns)?.checked_add(ns.checked_mul(self.skew_ppb as i128)? / NS)?;
        i64::try_from(value).ok()
    }
}
