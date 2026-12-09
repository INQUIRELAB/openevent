//! Counts with a unit and an interval (invariant I1). A count is the interval `[lo, hi]` that holds the true value;
//! `hi = None` means no upper bound is known, so "unknown" is `[0, None]` and never zero. A count keeps its unit:
//! no conversion between units is made without a declared mapping.

/// What a count counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Unit {
    Events,
    Words,
    Bytes,
    Frames,
    Packets,
}

/// How well a value is known.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Certainty {
    Exact,
    /// Within finite bounds, or inferred by a declared method.
    Bounded,
    Unknown,
}

/// The interval `[lo, hi]` of a true value, in one unit. Fields are private so `lo <= hi` always holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Count {
    unit: Unit,
    lo: u64,
    hi: Option<u64>,
}

impl Count {
    pub const fn exact(unit: Unit, n: u64) -> Self {
        Self { unit, lo: n, hi: Some(n) }
    }
    /// At least `lo`, no upper bound. `at_least(unit, 0)` is "unknown".
    pub const fn at_least(unit: Unit, lo: u64) -> Self {
        Self { unit, lo, hi: None }
    }
    /// `None` when `hi < lo`.
    pub const fn between(unit: Unit, lo: u64, hi: u64) -> Option<Self> {
        if hi < lo {
            None
        } else {
            Some(Self { unit, lo, hi: Some(hi) })
        }
    }
    pub const fn unit(&self) -> Unit {
        self.unit
    }
    pub const fn lo(&self) -> u64 {
        self.lo
    }
    pub const fn hi(&self) -> Option<u64> {
        self.hi
    }
    /// `Exact` when `lo == hi`, `Bounded` when `hi` is finite, `Unknown` when it is not.
    pub const fn certainty(&self) -> Certainty {
        match self.hi {
            Some(h) if h == self.lo => Certainty::Exact,
            Some(_) => Certainty::Bounded,
            None => Certainty::Unknown,
        }
    }
    /// Whether `n` lies in the interval: the check every accounting test makes against the true count.
    pub const fn contains(&self, n: u64) -> bool {
        n >= self.lo
            && match self.hi {
                Some(h) => n <= h,
                None => true,
            }
    }
}
