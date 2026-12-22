//! Utilization thresholds, hysteresis, and anti-thrash backoff policy for
//! elastic rings.
//!
//! All comparisons use integer cross-multiplication in `u128` so hot paths
//! remain `#![no_std]`-compatible, overflow-free on both 32-bit and 64-bit
//! targets, and free of floating-point operations.

use crate::error::BuildError;

/// Basis points denominator (`10_000` = 100%).
pub(crate) const BPS_SCALE: u16 = 10_000;

/// Default expansion threshold: 80% (`8000` bps).
pub const DEFAULT_EXPAND_THRESHOLD_BPS: u16 = 8_000;

/// Default quiesce threshold: 75% (`7500` bps, 5% hysteresis below expand).
pub const DEFAULT_QUIESCE_THRESHOLD_BPS: u16 = 7_500;

/// Default burst override threshold: 90% (`9000` bps).
pub const DEFAULT_BURST_OVERRIDE_BPS: u16 = 9_000;

/// Default post-drop expansion backoff window, in allocation attempts.
pub const DEFAULT_EXPAND_BACKOFF_OPS: usize = 256;

/// Default minimum hold window for a newly opened ring before it may quiesce,
/// in free operations.
pub const DEFAULT_MIN_RING_HOLD_OPS: usize = 64;

/// How allocations choose among open (`Allocating`) rings.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum PlacementPolicy {
    /// Distribute allocations across all open rings via a round-robin cursor
    /// (default). Minimizes bitmap contention under concurrent load.
    #[default]
    RoundRobin,
    /// Probe open rings in ascending order starting from base ring `0`.
    ///
    /// Keeps expansion rings colder so they drain and contract sooner, or
    /// prioritizes a caller-supplied base region (such as static or NUMA-local
    /// memory).
    ///
    /// # Performance
    ///
    /// Concentrating traffic onto ring `0` increases bitmap contention and
    /// can/will reduce multi-threaded throughput compared to
    /// [`PlacementPolicy::RoundRobin`].
    FirstFit,
}

/// Tunable thresholds and anti-thrash windows governing elastic ring expansion
/// and contraction.
///
/// Thresholds are expressed in basis points (`0..=10_000`, where `10_000` is
/// 100%). Backoff and hold windows are expressed in operation counts so the
/// policy requires no wall clock and stays `#![no_std]` and deterministic.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ElasticPolicy {
    expand_threshold_bps: u16,
    quiesce_threshold_bps: u16,
    burst_override_bps: u16,
    expand_backoff_ops: usize,
    min_ring_hold_ops: usize,
    placement: PlacementPolicy,
}

impl Default for ElasticPolicy {
    fn default() -> Self {
        Self::new()
    }
}

impl ElasticPolicy {
    /// Create a policy with the default tunables:
    /// - expand at 80% (`8000` bps)
    /// - quiesce at 75% (`7500` bps)
    /// - burst override at 90% (`9000` bps)
    /// - post-drop backoff of 256 allocations
    /// - minimum ring hold of 64 frees
    /// - [`PlacementPolicy::RoundRobin`] placement
    pub const fn new() -> Self {
        Self {
            expand_threshold_bps: DEFAULT_EXPAND_THRESHOLD_BPS,
            quiesce_threshold_bps: DEFAULT_QUIESCE_THRESHOLD_BPS,
            burst_override_bps: DEFAULT_BURST_OVERRIDE_BPS,
            expand_backoff_ops: DEFAULT_EXPAND_BACKOFF_OPS,
            min_ring_hold_ops: DEFAULT_MIN_RING_HOLD_OPS,
            placement: PlacementPolicy::RoundRobin,
        }
    }

    /// Set the preemptive expansion threshold in basis points (`1..=10_000`).
    pub const fn expand_threshold_bps(mut self, bps: u16) -> Self {
        self.expand_threshold_bps = bps;
        self
    }

    /// Set the quiesce threshold in basis points (`0..=expand_threshold_bps`).
    ///
    /// A value of `0` disables automatic quiescing (rings expand up to
    /// `max_rings` and remain `Allocating` for the lifetime of the arena).
    pub const fn quiesce_threshold_bps(mut self, bps: u16) -> Self {
        self.quiesce_threshold_bps = bps;
        self
    }

    /// Set the burst override threshold in basis points
    /// (`expand_threshold_bps..=10_000`).
    ///
    /// When utilization meets or exceeds this threshold, expansion bypasses
    /// any active post-drop backoff window.
    pub const fn burst_override_bps(mut self, bps: u16) -> Self {
        self.burst_override_bps = bps;
        self
    }

    /// Set the post-drop and post-failure expansion backoff window in
    /// allocation attempts.
    ///
    /// After a ring drops (`Quiescing -> Empty`), preemptive expansion at
    /// `expand_threshold_bps` is suppressed for this many allocations unless
    /// utilization reaches `burst_override_bps` or active rings are full.
    /// After a ring provisioning failure, repeated provider calls against an
    /// `Empty` slot are also suppressed for this many allocations while live
    /// allocations remain (bypassed on `FullAt` once the arena is empty).
    /// `0` disables both drop backoff and provider-failure backoff.
    pub const fn expand_backoff_ops(mut self, ops: usize) -> Self {
        self.expand_backoff_ops = ops;
        self
    }

    /// Set the minimum hold window for a newly opened ring, in free operations.
    ///
    /// Prevents a freshly opened ring from quiescing immediately on its first
    /// frees (e.g., single-allocation fragmentation bursts). `0` disables the
    /// hold window.
    pub const fn min_ring_hold_ops(mut self, ops: usize) -> Self {
        self.min_ring_hold_ops = ops;
        self
    }

    /// Set how allocations select among open rings.
    ///
    /// Defaults to [`PlacementPolicy::RoundRobin`]. Choosing
    /// [`PlacementPolicy::FirstFit`] concentrates traffic onto lower rings and
    /// can/will reduce multi-threaded throughput.
    pub const fn placement(mut self, placement: PlacementPolicy) -> Self {
        self.placement = placement;
        self
    }

    /// Configured expansion threshold in basis points.
    pub const fn get_expand_threshold_bps(&self) -> u16 {
        self.expand_threshold_bps
    }

    /// Configured quiesce threshold in basis points.
    pub const fn get_quiesce_threshold_bps(&self) -> u16 {
        self.quiesce_threshold_bps
    }

    /// Configured burst override threshold in basis points.
    pub const fn get_burst_override_bps(&self) -> u16 {
        self.burst_override_bps
    }

    /// Configured post-drop expansion backoff window in allocations.
    pub const fn get_expand_backoff_ops(&self) -> usize {
        self.expand_backoff_ops
    }

    /// Configured minimum ring hold window in frees.
    pub const fn get_min_ring_hold_ops(&self) -> usize {
        self.min_ring_hold_ops
    }

    /// Configured ring placement policy.
    pub const fn get_placement(&self) -> PlacementPolicy {
        self.placement
    }

    /// Validate that all thresholds are in range and ordered:
    /// `0 <= quiesce_threshold_bps <= expand_threshold_bps <= burst_override_bps <= 10_000`,
    /// with `expand_threshold_bps >= 1`.
    pub const fn validate(&self) -> Result<(), BuildError> {
        if self.expand_threshold_bps == 0
            || self.expand_threshold_bps > BPS_SCALE
            || self.quiesce_threshold_bps > self.expand_threshold_bps
            || self.burst_override_bps < self.expand_threshold_bps
            || self.burst_override_bps > BPS_SCALE
        {
            return Err(BuildError::InvalidElasticPolicy);
        }
        Ok(())
    }

    /// Returns `true` if `total_live` against `active_capacity` warrants
    /// preemptive expansion.
    ///
    /// While `in_backoff` is `true`, only utilization at or above
    /// `burst_override_bps` triggers preemptive expansion.
    #[inline]
    pub(crate) fn should_expand(
        &self,
        total_live: usize,
        active_capacity: usize,
        in_backoff: bool,
    ) -> bool {
        if active_capacity == 0 {
            return false;
        }
        let threshold = if in_backoff {
            self.burst_override_bps
        } else {
            self.expand_threshold_bps
        };
        meets_threshold(total_live, active_capacity, threshold)
    }

    /// Returns `true` if `total_live` fits within `lower_capacity` (the
    /// capacity of rings `0..alloc_top`) strictly below `quiesce_threshold_bps`.
    #[inline]
    pub(crate) fn should_quiesce(&self, total_live: usize, lower_capacity: usize) -> bool {
        if lower_capacity == 0 {
            return false;
        }
        !meets_threshold(total_live, lower_capacity, self.quiesce_threshold_bps)
    }
}

/// Evaluates `live / cap >= threshold_bps / 10_000` using overflow-free integer
/// cross-multiplication.
#[inline]
fn meets_threshold(live: usize, cap: usize, threshold_bps: u16) -> bool {
    let lhs = (live as u128) * u128::from(BPS_SCALE);
    let rhs = (cap as u128) * u128::from(threshold_bps);
    lhs >= rhs
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_policy_is_valid() {
        let policy = ElasticPolicy::default();
        assert_eq!(policy, ElasticPolicy::new());
        assert_eq!(policy.validate(), Ok(()));
        assert_eq!(policy.get_expand_threshold_bps(), 8_000);
        assert_eq!(policy.get_quiesce_threshold_bps(), 7_500);
        assert_eq!(policy.get_burst_override_bps(), 9_000);
        assert_eq!(policy.get_expand_backoff_ops(), 256);
        assert_eq!(policy.get_min_ring_hold_ops(), 64);
        assert_eq!(policy.get_placement(), PlacementPolicy::RoundRobin);
        assert_eq!(PlacementPolicy::default(), PlacementPolicy::RoundRobin);
    }

    #[test]
    fn policy_validation_rejects_invalid_thresholds() {
        assert_eq!(
            ElasticPolicy::new().expand_threshold_bps(0).validate(),
            Err(BuildError::InvalidElasticPolicy)
        );
        assert_eq!(
            ElasticPolicy::new().expand_threshold_bps(10_001).validate(),
            Err(BuildError::InvalidElasticPolicy)
        );
        assert_eq!(
            ElasticPolicy::new()
                .expand_threshold_bps(8_000)
                .quiesce_threshold_bps(8_001)
                .validate(),
            Err(BuildError::InvalidElasticPolicy)
        );
        assert_eq!(
            ElasticPolicy::new()
                .expand_threshold_bps(8_000)
                .burst_override_bps(7_999)
                .validate(),
            Err(BuildError::InvalidElasticPolicy)
        );
        assert_eq!(
            ElasticPolicy::new().burst_override_bps(10_001).validate(),
            Err(BuildError::InvalidElasticPolicy)
        );
    }

    #[test]
    fn zero_hysteresis_policy_is_valid() {
        let policy = ElasticPolicy::new()
            .expand_threshold_bps(8_000)
            .quiesce_threshold_bps(8_000)
            .burst_override_bps(8_000);
        assert_eq!(policy.validate(), Ok(()));
    }

    #[test]
    fn expand_and_quiesce_boundary_math() {
        let policy = ElasticPolicy::default();

        // 79 / 100 = 79% < 80% -> no expand
        assert!(!policy.should_expand(79, 100, false));
        // 80 / 100 = 80% >= 80% -> expand when not in backoff
        assert!(policy.should_expand(80, 100, false));
        // During backoff, 80% and 89% are suppressed; 90% overrides
        assert!(!policy.should_expand(80, 100, true));
        assert!(!policy.should_expand(89, 100, true));
        assert!(policy.should_expand(90, 100, true));

        // Quiesce is strictly below 75%
        assert!(!policy.should_quiesce(75, 100));
        assert!(policy.should_quiesce(74, 100));
        assert!(policy.should_quiesce(0, 100));
    }

    #[test]
    fn threshold_math_handles_extreme_usize_without_overflow() {
        let policy = ElasticPolicy::default();
        assert!(policy.should_expand(usize::MAX, usize::MAX, false));
        assert!(policy.should_expand(usize::MAX, usize::MAX, true));
        assert!(!policy.should_quiesce(usize::MAX, usize::MAX));
        assert!(!policy.should_expand(10, 0, false));
        assert!(!policy.should_quiesce(0, 0));
    }
}
