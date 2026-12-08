//! Elastic rings: dynamic multi-ring expansion and contraction state machine.

// Wired into ElasticFixedArena and ElasticBuddyArena in follow-up PRs.
#![allow(dead_code, unused_imports)]

mod controller;
mod policy;
mod slot;

#[cfg(test)]
mod tests;

#[cfg(all(test, loom))]
mod loom_tests;

pub use controller::ElasticRingMetrics;
pub use policy::{
    DEFAULT_BURST_OVERRIDE_BPS, DEFAULT_EXPAND_BACKOFF_OPS, DEFAULT_EXPAND_THRESHOLD_BPS,
    DEFAULT_MIN_RING_HOLD_OPS, DEFAULT_QUIESCE_THRESHOLD_BPS, ElasticPolicy, PlacementPolicy,
};
pub use slot::RingState;

pub(crate) use controller::{
    ElasticRing, ExpandOutcome, ExpandReason, ManagedRing, RingController, RingLiveCounter,
};
