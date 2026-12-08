use core::fmt;

use bytes::buf::UninitSlice;
use bytes::{BufMut, Bytes, BytesMut};

use crate::allocation::Allocation;
use crate::error::BufferFullError;
use crate::handle::BufferHandle;

/// A writable buffer backed by arena memory.
///
/// Created by [`FixedArena::allocate()`](crate::FixedArena::allocate). Write data via `BufMut` trait methods,
/// then call [`freeze()`](Buffer::freeze) to produce immutable `Bytes`.
///
/// For a fixed-capacity buffer, use [`Buffer::try_put_slice`] to report an
/// oversized write as an error. The [`BufMut::put_slice`] trait method panics
/// when the input exceeds the remaining capacity. [`BufMut::advance_mut`] panics
/// if the count exceeds the space in the current writable chunk.
///
/// Dropping without freezing returns the slot to the arena.
pub struct Buffer {
    allocation: Option<Allocation>,
    pub(crate) ptr: *mut u8,
    pub(crate) auto_spill: bool,
    pub(crate) offset: usize,
    pub(crate) capacity: usize,
    pub(crate) len: usize,
    pub(crate) spilled: Option<BytesMut>,
}

// SAFETY: Buffer has exclusive access to its allocation while writable.
// The raw pointer is anchored by the owning arena ref and only used within
// the allocation bounds described by offset/capacity.
unsafe impl Send for Buffer {}

impl Buffer {
    pub(crate) fn new(
        allocation: Allocation,
        ptr: *mut u8,
        auto_spill: bool,
        offset: usize,
        capacity: usize,
    ) -> Self {
        Self {
            allocation: Some(allocation),
            ptr,
            auto_spill,
            offset,
            capacity,
            len: 0,
            spilled: None,
        }
    }

    /// Capacity of this buffer in bytes.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Bytes written so far.
    pub fn len(&self) -> usize {
        if let Some(buf) = &self.spilled {
            buf.len()
        } else {
            self.len
        }
    }

    /// Whether no bytes have been written.
    pub fn is_empty(&self) -> bool {
        if let Some(buf) = &self.spilled {
            buf.is_empty()
        } else {
            self.len == 0
        }
    }

    /// Whether this buffer has spilled to the heap.
    pub fn is_spilled(&self) -> bool {
        self.spilled.is_some()
    }

    /// Borrow per-ring metadata attached by a custom elastic ring provider, if
    /// this buffer is backed by an elastic ring with metadata of type `M`.
    ///
    /// Returns `None` for non-elastic arenas, default-provisioned elastic
    /// rings, buffers that have spilled to the heap, or if `M` does not match
    /// the stored metadata type.
    #[inline]
    pub fn ring_meta<M: 'static>(&self) -> Option<&M> {
        self.allocation.as_ref()?.ring_meta()
    }

    /// Try to append `data`. Returns `Err` with remaining/requested sizes if it won't fit.
    pub fn try_put_slice(&mut self, data: &[u8]) -> Result<(), BufferFullError> {
        let remaining = self.remaining_mut();
        if remaining < data.len() {
            return Err(BufferFullError {
                remaining,
                requested: data.len(),
            });
        }
        self.put_slice(data);
        Ok(())
    }

    /// Check if `len` bytes will fit without overflow.
    pub fn will_fit(&self, len: usize) -> bool {
        self.remaining_mut() >= len
    }

    /// Freeze buffer into immutable `Bytes`.
    ///
    /// Consumes the buffer. The returned `Bytes` keeps the arena memory
    /// alive via `Arc`. When the last `Bytes` clone/slice drops, the
    /// slot is freed back to the arena.
    ///
    /// If the buffer has spilled to the heap, returns heap-backed `Bytes`
    /// (the arena slot was already freed during spill).
    ///
    /// ```
    /// use core::num::NonZeroUsize;
    /// use arena_alligator::FixedArena;
    /// use bytes::BufMut;
    ///
    /// let arena = FixedArena::with_slot_capacity(
    ///     NonZeroUsize::new(1).unwrap(),
    ///     NonZeroUsize::new(64).unwrap(),
    /// ).build().unwrap();
    ///
    /// let mut buf = arena.allocate().unwrap();
    /// buf.put_slice(b"hello");
    /// let bytes = buf.freeze();
    /// assert_eq!(&bytes[..], b"hello");
    ///
    /// // Slot is pinned until bytes is dropped
    /// assert!(arena.allocate().is_err());
    /// drop(bytes);
    /// assert!(arena.allocate().is_ok());
    /// ```
    pub fn freeze(mut self) -> Bytes {
        if let Some(spilled) = self.spilled.take() {
            return spilled.freeze();
        }

        let Some(allocation) = self.allocation.take() else {
            return Bytes::new();
        };
        allocation.record_frozen();
        if self.len == 0 {
            // Release the slot immediately rather than pinning arena capacity
            // behind an empty Bytes handle.
            allocation.release();
            return Bytes::new();
        }

        let ptr = self.ptr;
        let offset = self.offset;
        let len = self.len;

        let handle = BufferHandle::new(allocation, ptr, offset, len);
        Bytes::from_owner(handle)
    }

    /// Explicitly abandon this buffer without freezing.
    ///
    /// Equivalent to `drop(buf)`. Exists for readability.
    pub fn abandon(self) {
        drop(self);
    }

    fn do_spill(&mut self) {
        tracing::debug!(capacity = self.capacity, "arena buffer spilled to heap");

        let mut buffer = BytesMut::with_capacity(self.len.saturating_mul(2));
        // SAFETY: ptr + offset is valid for self.len bytes (written data).
        let src = unsafe { core::slice::from_raw_parts(self.ptr.add(self.offset), self.len) };
        buffer.extend_from_slice(src);

        // Commit the heap-backed state and take `allocation` BEFORE releasing
        // so: (a) a custom waiter unwinding during `release()` never leaves
        // `Buffer` pointing at freed arena memory, and (b) dropping
        // `allocation` immediately releases any quiescing elastic ring.
        self.spilled = Some(buffer);
        if let Some(allocation) = self.allocation.take() {
            allocation.record_spill();
            allocation.release();
        }
    }
}

impl fmt::Debug for Buffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Buffer")
            .field("allocation", &self.allocation)
            .field("offset", &self.offset)
            .field("capacity", &self.capacity)
            .field("len", &self.len)
            .finish()
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        if let Some(allocation) = self.allocation.take() {
            allocation.release();
        }
    }
}

// SAFETY: BufMut's contract is upheld: advance_mut is called only after
// writing to chunk_mut, and len tracking stays correct.
unsafe impl BufMut for Buffer {
    fn remaining_mut(&self) -> usize {
        if let Some(buf) = &self.spilled {
            return buf.remaining_mut();
        }
        if self.auto_spill {
            usize::MAX
        } else {
            self.capacity - self.len
        }
    }

    unsafe fn advance_mut(&mut self, cnt: usize) {
        if let Some(buf) = &mut self.spilled {
            // SAFETY: the caller guarantees cnt bytes of the chunk are initialized.
            unsafe { buf.advance_mut(cnt) };
            return;
        }
        assert!(
            cnt <= self.capacity - self.len,
            "arena buffer overflow: {} + {} > {}",
            self.len,
            cnt,
            self.capacity,
        );
        self.len += cnt;
    }

    fn chunk_mut(&mut self) -> &mut UninitSlice {
        if self.spilled.is_none() && self.auto_spill && self.len >= self.capacity {
            self.do_spill();
        }
        if let Some(buf) = &mut self.spilled {
            return buf.chunk_mut();
        }
        // SAFETY: ptr + offset + len is within the slot's allocated region.
        let ptr = unsafe { self.ptr.add(self.offset + self.len) };
        let remaining = self.capacity - self.len;
        // SAFETY: ptr is valid for remaining bytes, exclusively accessed by this Buffer.
        unsafe { UninitSlice::from_raw_parts_mut(ptr, remaining) }
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec;
    use core::num::NonZeroUsize;

    use crate::{BuddyArena, BuddyGeometry, FixedArena};

    #[test]
    fn buffer_reports_capacity_and_empty() {
        let arena = FixedArena::with_slot_capacity(
            NonZeroUsize::new(1).unwrap(),
            NonZeroUsize::new(64).unwrap(),
        )
        .build()
        .unwrap();
        let buf = arena.allocate().unwrap();
        assert_eq!(buf.capacity(), 64);
        assert_eq!(buf.len(), 0);
        assert!(buf.is_empty());
    }

    use bytes::BufMut;

    #[test]
    fn put_slice_and_len() {
        let arena = FixedArena::with_slot_capacity(
            NonZeroUsize::new(1).unwrap(),
            NonZeroUsize::new(64).unwrap(),
        )
        .build()
        .unwrap();
        let mut buf = arena.allocate().unwrap();
        buf.put_slice(b"hello");
        assert_eq!(buf.len(), 5);
        assert!(!buf.is_empty());
        assert_eq!(buf.remaining_mut(), 59);
    }

    #[test]
    fn advance_initialized_chunks_across_a_spill() {
        let arena = FixedArena::with_slot_capacity(NonZeroUsize::MIN, NonZeroUsize::MIN)
            .auto_spill()
            .build()
            .unwrap();
        let mut buf = arena.allocate().unwrap();
        for byte in [1, 2] {
            buf.chunk_mut()[..1].copy_from_slice(&[byte]);
            // SAFETY: the first byte of this chunk has been initialized.
            unsafe { buf.advance_mut(1) };
            // SAFETY: advancing by zero requires no initialized bytes.
            unsafe { buf.advance_mut(0) };
        }
        assert!(buf.is_spilled());
        assert_eq!(buf.freeze().as_ref(), &[1, 2]);
    }

    #[test]
    #[should_panic(expected = "arena buffer overflow")]
    fn advance_mut_overflow_panics() {
        let arena = FixedArena::with_slot_capacity(
            NonZeroUsize::new(1).unwrap(),
            NonZeroUsize::new(4).unwrap(),
        )
        .build()
        .unwrap();
        let mut buf = arena.allocate().unwrap();
        buf.put_slice(b"ab");
        // SAFETY: overflow assertion fires before length is updated or read.
        unsafe { buf.advance_mut(3) };
    }

    #[test]
    #[should_panic(expected = "arena buffer overflow")]
    fn advance_mut_wraparound_overflow_panics() {
        let arena = FixedArena::with_slot_capacity(
            NonZeroUsize::new(1).unwrap(),
            NonZeroUsize::new(4).unwrap(),
        )
        .build()
        .unwrap();
        let mut buf = arena.allocate().unwrap();
        buf.put_slice(b"a");
        // SAFETY: overflow assertion fires before length is updated or read.
        unsafe { buf.advance_mut(usize::MAX) };
    }

    #[test]
    #[should_panic(expected = "advance out of bounds")]
    fn spilled_advance_mut_overflow_panics() {
        let arena = FixedArena::with_slot_capacity(NonZeroUsize::MIN, NonZeroUsize::MIN)
            .auto_spill()
            .build()
            .unwrap();
        let mut buf = arena.allocate().unwrap();
        buf.put_slice(b"ab");
        assert!(buf.is_spilled());
        // SAFETY: BytesMut::advance_mut asserts bounds before updating length.
        unsafe { buf.advance_mut(usize::MAX) };
    }

    #[test]
    fn put_slice_fills_exactly() {
        let arena = FixedArena::with_slot_capacity(
            NonZeroUsize::new(1).unwrap(),
            NonZeroUsize::new(8).unwrap(),
        )
        .build()
        .unwrap();
        let mut buf = arena.allocate().unwrap();
        buf.put_slice(b"12345678");
        assert_eq!(buf.len(), 8);
        assert_eq!(buf.remaining_mut(), 0);
    }

    #[test]
    #[should_panic(expected = "advance out of bounds")]
    fn put_slice_overflow_panics() {
        let arena = FixedArena::with_slot_capacity(
            NonZeroUsize::new(1).unwrap(),
            NonZeroUsize::new(4).unwrap(),
        )
        .build()
        .unwrap();
        let mut buf = arena.allocate().unwrap();
        buf.put_slice(b"12345");
    }

    #[test]
    fn try_put_slice_ok() {
        let arena = FixedArena::with_slot_capacity(
            NonZeroUsize::new(1).unwrap(),
            NonZeroUsize::new(64).unwrap(),
        )
        .build()
        .unwrap();
        let mut buf = arena.allocate().unwrap();
        assert!(buf.try_put_slice(b"hello").is_ok());
        assert_eq!(buf.len(), 5);
    }

    #[test]
    fn try_put_slice_full() {
        let arena = FixedArena::with_slot_capacity(
            NonZeroUsize::new(1).unwrap(),
            NonZeroUsize::new(4).unwrap(),
        )
        .build()
        .unwrap();
        let mut buf = arena.allocate().unwrap();
        let err = buf.try_put_slice(b"12345").unwrap_err();
        assert_eq!(err.remaining, 4);
        assert_eq!(err.requested, 5);
        assert_eq!(buf.len(), 0);
    }

    #[test]
    fn will_fit() {
        let arena = FixedArena::with_slot_capacity(
            NonZeroUsize::new(1).unwrap(),
            NonZeroUsize::new(10).unwrap(),
        )
        .build()
        .unwrap();
        let mut buf = arena.allocate().unwrap();
        assert!(buf.will_fit(10));
        assert!(!buf.will_fit(11));
        buf.put_slice(b"12345");
        assert!(buf.will_fit(5));
        assert!(!buf.will_fit(6));
    }

    #[test]
    fn multiple_writes_accumulate() {
        let arena = FixedArena::with_slot_capacity(
            NonZeroUsize::new(1).unwrap(),
            NonZeroUsize::new(64).unwrap(),
        )
        .build()
        .unwrap();
        let mut buf = arena.allocate().unwrap();
        buf.put_slice(b"hello ");
        buf.put_slice(b"world");
        assert_eq!(buf.len(), 11);
    }

    #[test]
    fn auto_spill_on_overflow() {
        let arena = FixedArena::with_slot_capacity(
            NonZeroUsize::new(1).unwrap(),
            NonZeroUsize::new(8).unwrap(),
        )
        .auto_spill()
        .build()
        .unwrap();
        let mut buf = arena.allocate().unwrap();
        buf.put_slice(b"12345678");
        assert!(!buf.is_spilled());
        buf.put_slice(b"overflow!");
        assert!(buf.is_spilled());
        assert_eq!(buf.len(), 17);
    }

    #[test]
    fn auto_spill_remaining_mut_is_usize_max() {
        let arena = FixedArena::with_slot_capacity(
            NonZeroUsize::new(1).unwrap(),
            NonZeroUsize::new(8).unwrap(),
        )
        .auto_spill()
        .build()
        .unwrap();
        let buf = arena.allocate().unwrap();
        assert_eq!(buf.remaining_mut(), usize::MAX);
    }

    #[test]
    fn buddy_auto_spill_on_overflow() {
        let arena = BuddyArena::builder(
            BuddyGeometry::exact(
                NonZeroUsize::new(4096).unwrap(),
                NonZeroUsize::new(512).unwrap(),
            )
            .unwrap(),
        )
        .auto_spill()
        .build()
        .unwrap();
        let mut buf = arena.allocate(NonZeroUsize::new(700).unwrap()).unwrap();
        buf.put_slice(&vec![b'a'; 1024]);
        assert!(!buf.is_spilled());
        buf.put_slice(b"overflow");
        assert!(buf.is_spilled());
        assert_eq!(buf.len(), 1032);
    }

    #[test]
    fn buddy_auto_spill_remaining_mut_is_usize_max() {
        let arena = BuddyArena::builder(
            BuddyGeometry::exact(
                NonZeroUsize::new(4096).unwrap(),
                NonZeroUsize::new(512).unwrap(),
            )
            .unwrap(),
        )
        .auto_spill()
        .build()
        .unwrap();
        let buf = arena.allocate(NonZeroUsize::new(700).unwrap()).unwrap();
        assert_eq!(buf.remaining_mut(), usize::MAX);
    }

    #[test]
    fn spill_metrics_increment_once_and_release_capacity() {
        let arena = FixedArena::with_slot_capacity(
            NonZeroUsize::new(1).unwrap(),
            NonZeroUsize::new(8).unwrap(),
        )
        .auto_spill()
        .build()
        .unwrap();
        let mut buf = arena.allocate().unwrap();
        buf.put_slice(b"12345678");
        assert_eq!(arena.metrics().bytes_live, 8);

        buf.put_slice(b"9");
        let spilled = arena.metrics();
        assert_eq!(spilled.spills, 1);
        assert_eq!(spilled.frees, 1);
        assert_eq!(spilled.bytes_live, 0);

        let _bytes = buf.freeze();
        let after_freeze = arena.metrics();
        assert_eq!(after_freeze.spills, 1);
        assert_eq!(after_freeze.frozen, 0);
        assert_eq!(after_freeze.frees, 1);
        assert_eq!(after_freeze.bytes_live, 0);
    }
}
