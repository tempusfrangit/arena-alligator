//! Elastic rings: dynamic multi-ring expansion and contraction.

pub(crate) mod buddy;
mod controller;
pub(crate) mod fixed;
mod policy;
mod provider;
mod slot;

#[cfg(all(test, feature = "async-alloc", not(loom)))]
mod async_tests;
#[cfg(test)]
mod buddy_tests;
#[cfg(test)]
mod fixed_tests;
#[cfg(test)]
mod tests;

#[cfg(all(test, loom))]
mod loom_tests;

#[cfg(feature = "hazmat-raw-access")]
pub use buddy::RawElasticBuddyArena;
pub use buddy::{ElasticBuddyArena, ElasticBuddyArenaBuilder, ElasticBuddyMetrics};
#[allow(unused_imports)]
pub use controller::ElasticRingMetrics;
#[cfg(feature = "hazmat-raw-access")]
pub use fixed::RawElasticFixedArena;
pub use fixed::{
    DEFAULT_EXPANSION_COEFFICIENT, ElasticFixedArena, ElasticFixedArenaBuilder, ElasticFixedMetrics,
};
pub use policy::{
    DEFAULT_BURST_OVERRIDE_BPS, DEFAULT_EXPAND_BACKOFF_OPS, DEFAULT_EXPAND_THRESHOLD_BPS,
    DEFAULT_MIN_RING_HOLD_OPS, DEFAULT_QUIESCE_THRESHOLD_BPS, ElasticPolicy, PlacementPolicy,
};
pub use provider::{RingRegion, RingSpec};
#[allow(unused_imports)]
pub use slot::RingState;

pub(crate) use controller::ManagedRing;
#[cfg(test)]
pub(crate) use controller::{
    ElasticRing, ExpandOutcome, ExpandReason, RingController, RingLiveCounter,
};
