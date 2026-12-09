//! Identifiers shared by session records and backend declarations. Sequence numbers and epochs are u64, scoped by
//! stream and boot, counted from 1 and never reused or wrapped: a source that would pass `u64::MAX` starts a new boot.

/// One stream of packets from a source. Sequence numbers count per stream and boot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct StreamId(pub u32);

/// One start of a source. A restart takes a new id, so sequence numbers of two boots never collide.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BootId(pub u64);

pub use unievent_clock::ClockEpochId;

/// A configuration transaction, numbered from 1 per stream and boot. A transaction that confirms the
/// configuration opens the epoch of the same number (I5). 0: no transaction yet.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ConfigEpochId(pub u64);

/// The configuration data was acquired under (I5).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ConfigRef {
    /// Transaction `t` confirmed the configuration in effect, and no later transaction had started. Never 0.
    Confirmed(ConfigEpochId),
    /// Not confirmed: transaction `t` is under way, or it left the device unconfirmed (partially applied or
    /// effective unknown). `Transition(ConfigEpochId(0))`: no configuration confirmed yet in this boot.
    Transition(ConfigEpochId),
}
