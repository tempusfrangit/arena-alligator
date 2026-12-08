use core::num::NonZeroUsize;

use crate::error::BuildError;

/// How to slice caller-provided memory into fixed-size slots.
///
/// [`Count`](Self::Count) preserves a target slot count and derives slot
/// capacity from the backing region. [`Size`](Self::Size) preserves a target
/// slot capacity and derives the number of slots that fit.
pub enum SlotSpec {
    /// Slice into exactly this many equal-sized slots.
    ///
    /// Slot capacity is derived from `block_len / count`, then aligned down.
    /// Any tail bytes that do not fit a whole aligned slot are left unused.
    Count(NonZeroUsize),
    /// Slice into slots of this size.
    ///
    /// Slot count is derived from `block_len / size`. If alignment forces the
    /// capacity down, the arena uses the aligned-down slot size and leaves any
    /// remainder unused.
    Size(NonZeroUsize),
}

impl SlotSpec {
    /// Resolve into (slot_count, slot_capacity) given the backing block
    /// length and alignment.
    pub(crate) fn resolve(
        &self,
        block_len: usize,
        alignment: usize,
    ) -> Result<(usize, usize), BuildError> {
        match *self {
            SlotSpec::Count(count) => {
                let raw_size = block_len / count;
                let aligned_size = align_down(raw_size, alignment);
                if aligned_size == 0 {
                    return Err(BuildError::ZeroUsableSlots);
                }
                Ok((count.get(), aligned_size))
            }
            SlotSpec::Size(size) => {
                let aligned_size = align_down(size.get(), alignment);
                if aligned_size == 0 {
                    return Err(BuildError::ZeroUsableSlots);
                }
                if aligned_size > block_len {
                    return Err(BuildError::SlotSizeExceedsBacking);
                }
                let count = block_len / aligned_size;
                if count == 0 {
                    return Err(BuildError::ZeroUsableSlots);
                }
                Ok((count, aligned_size))
            }
        }
    }
}

fn align_down(val: usize, align: usize) -> usize {
    val & !(align - 1)
}

/// Hint for deriving buddy geometry from caller-provided memory.
pub enum BuddyHint {
    /// Target minimum allocation size.
    ///
    /// The arena rounds this to a power of two and derives the largest
    /// matching buddy geometry that fits within the backing region.
    MinAlloc(NonZeroUsize),
}

impl BuddyHint {
    /// Create a hint specifying the minimum allocation size.
    pub fn min_alloc(size: NonZeroUsize) -> Self {
        Self::MinAlloc(size)
    }

    /// Derive (min_block_size, max_order) from the hint and block length.
    pub(crate) fn resolve(&self, block_len: usize) -> Result<(usize, usize), BuildError> {
        match *self {
            BuddyHint::MinAlloc(min) => {
                let min_block = match min.get().checked_next_power_of_two() {
                    Some(up) if up <= block_len => up,
                    _ => {
                        let down = prev_power_of_two(min.get());
                        if down == 0 || down > block_len {
                            return Err(BuildError::ZeroUsableSlots);
                        }
                        down
                    }
                };

                let mut max_order = 0;
                let mut total_usable = min_block;
                while let Some(next) = total_usable.checked_mul(2) {
                    if next > block_len {
                        break;
                    }
                    total_usable = next;
                    max_order += 1;
                }

                Ok((min_block, max_order))
            }
        }
    }
}

fn prev_power_of_two(n: usize) -> usize {
    if n == 0 {
        return 0;
    }
    1usize << (usize::BITS - 1 - n.leading_zeros())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slot_spec_count_derives_size() {
        let spec = SlotSpec::Count(NonZeroUsize::new(8).unwrap());
        let (count, size) = spec.resolve(1024, 1).unwrap();
        assert_eq!(count, 8);
        assert_eq!(size, 128);
    }

    #[test]
    fn slot_spec_size_derives_count() {
        let spec = SlotSpec::Size(NonZeroUsize::new(256).unwrap());
        let (count, size) = spec.resolve(1024, 1).unwrap();
        assert_eq!(count, 4);
        assert_eq!(size, 256);
    }

    #[test]
    fn slot_spec_size_truncates_tail() {
        let spec = SlotSpec::Size(NonZeroUsize::new(300).unwrap());
        let (count, size) = spec.resolve(1024, 1).unwrap();
        assert_eq!(count, 3);
        assert_eq!(size, 300);
    }

    #[test]
    fn slot_spec_size_exceeds_block() {
        let spec = SlotSpec::Size(NonZeroUsize::new(5000).unwrap());
        let result = spec.resolve(4096, 1);
        assert_eq!(result, Err(BuildError::SlotSizeExceedsBacking));
    }

    #[test]
    fn slot_spec_count_with_alignment() {
        let spec = SlotSpec::Count(NonZeroUsize::new(4).unwrap());
        let (count, size) = spec.resolve(4096, 64).unwrap();
        assert_eq!(count, 4);
        assert_eq!(size, 1024);
        assert_eq!(size % 64, 0);
    }

    #[test]
    fn slot_spec_zero_usable() {
        let spec = SlotSpec::Size(NonZeroUsize::new(100).unwrap());
        let result = spec.resolve(50, 1);
        assert_eq!(result, Err(BuildError::SlotSizeExceedsBacking));
    }

    #[test]
    fn buddy_hint_basic() {
        let hint = BuddyHint::min_alloc(NonZeroUsize::new(512).unwrap());
        let (min_block, max_order) = hint.resolve(4096).unwrap();
        assert_eq!(min_block, 512);
        assert_eq!(max_order, 3); // 512 * 2^3 = 4096
    }

    #[test]
    fn buddy_hint_snaps_up() {
        let hint = BuddyHint::min_alloc(NonZeroUsize::new(500).unwrap());
        let (min_block, _) = hint.resolve(4096).unwrap();
        assert_eq!(min_block, 512); // snapped up to power of two
    }

    #[test]
    fn buddy_hint_too_large() {
        let hint = BuddyHint::min_alloc(NonZeroUsize::new(8192).unwrap());
        let result = hint.resolve(4096);
        assert_eq!(result, Err(BuildError::ZeroUsableSlots));
    }

    #[test]
    fn buddy_hint_exact_fit() {
        let hint = BuddyHint::min_alloc(NonZeroUsize::new(4096).unwrap());
        let (min_block, max_order) = hint.resolve(4096).unwrap();
        assert_eq!(min_block, 4096);
        assert_eq!(max_order, 0); // only one block
    }

    #[test]
    fn buddy_hint_next_pow2_overflow_returns_err() {
        for raw in [(usize::MAX >> 1) + 2, usize::MAX] {
            let hint = BuddyHint::min_alloc(NonZeroUsize::new(raw).unwrap());
            assert_eq!(hint.resolve(4096), Err(BuildError::ZeroUsableSlots));
            assert_eq!(hint.resolve(0), Err(BuildError::ZeroUsableSlots));
        }
    }

    #[test]
    fn buddy_hint_high_bit_block_len_does_not_overflow() {
        let top_pow2 = 1usize << (usize::BITS - 1);

        let hint = BuddyHint::min_alloc(NonZeroUsize::MIN);
        assert_eq!(hint.resolve(usize::MAX), Ok((1, usize::BITS as usize - 1)));

        for raw in [top_pow2, (usize::MAX >> 1) + 2, usize::MAX] {
            let hint = BuddyHint::min_alloc(NonZeroUsize::new(raw).unwrap());
            assert_eq!(hint.resolve(top_pow2), Ok((top_pow2, 0)));
            assert_eq!(hint.resolve(usize::MAX), Ok((top_pow2, 0)));
        }
    }

    #[test]
    fn align_down_basic() {
        assert_eq!(align_down(1023, 64), 960);
        assert_eq!(align_down(1024, 64), 1024);
        assert_eq!(align_down(63, 64), 0);
    }

    #[test]
    fn prev_power_of_two_values() {
        assert_eq!(prev_power_of_two(0), 0);
        assert_eq!(prev_power_of_two(1), 1);
        assert_eq!(prev_power_of_two(500), 256);
        assert_eq!(prev_power_of_two(512), 512);
        assert_eq!(prev_power_of_two(1023), 512);
    }
}
