use alloc::boxed::Box;
use core::alloc::Layout;
use core::mem::ManuallyDrop;
use core::ptr::NonNull;

/// Strategy for deallocating arena backing memory.
///
/// # Safety
///
/// Implementations must correctly free the memory region at `ptr` with
/// length `len`. The pointer and length will match what was originally
/// provided to `from_raw` or allocated internally.
pub unsafe trait Dealloc: Send + Sync + 'static {
    /// Free the backing memory.
    ///
    /// # Safety
    ///
    /// `ptr` must be the same pointer originally provided to the arena,
    /// and `len` must match the original length.
    unsafe fn dealloc(self, ptr: *mut u8, len: usize);
}

/// Frees memory via [`alloc::alloc::dealloc`] with the stored [`Layout`].
///
/// This is the default dealloc strategy for arenas that allocate their
/// own backing memory.
pub struct HeapDealloc {
    layout: Layout,
}

impl HeapDealloc {
    /// Wrap a [`Layout`] for deallocation via [`alloc::alloc::dealloc`].
    ///
    /// The layout must match the one used to allocate the memory.
    pub fn new(layout: Layout) -> Self {
        Self { layout }
    }
}

// SAFETY: dealloc matches the alloc::alloc::alloc that produced the memory.
unsafe impl Dealloc for HeapDealloc {
    unsafe fn dealloc(self, ptr: *mut u8, _len: usize) {
        // SAFETY: caller guarantees ptr was allocated with this layout.
        unsafe { alloc::alloc::dealloc(ptr, self.layout) }
    }
}

/// No-op deallocator for caller-managed memory.
///
/// Use when the caller retains responsibility for freeing the backing
/// memory after the arena drops (e.g. static buffers, linker-placed
/// memory in embedded/no_std).
pub struct NoDealloc;

// SAFETY: no-op is always safe.
unsafe impl Dealloc for NoDealloc {
    unsafe fn dealloc(self, _ptr: *mut u8, _len: usize) {}
}

/// Type-erased deallocator stored in arena inner structs.
///
/// Erases `D: Dealloc` once at arena construction time. The arena's
/// `Drop` impl calls `drop_fn` exactly once.
pub(crate) struct ErasedDealloc {
    data: NonNull<()>,
    drop_fn: unsafe fn(NonNull<()>, *mut u8, usize),
    free_fn: unsafe fn(NonNull<()>),
}

// SAFETY: The contained D: Dealloc is Send + Sync + 'static,
// and we only access it through the type-matched drop_fn.
unsafe impl Send for ErasedDealloc {}
unsafe impl Sync for ErasedDealloc {}

/// Fallibly allocate a `Box<T>` on stable Rust without aborting on OOM.
///
/// Returns `Err(value)` if the global allocator returns null so callers can
/// run cleanup (such as releasing an already-acquired backing region).
pub(crate) fn try_box<T>(value: T) -> Result<Box<T>, T> {
    let layout = Layout::new::<T>();
    if layout.size() == 0 {
        // Zero-sized `Box::new` does not invoke the global allocator.
        return Ok(Box::new(value));
    }
    // SAFETY: `layout.size() > 0` and `Layout::new::<T>()` has valid alignment.
    let raw = unsafe { alloc::alloc::alloc(layout) } as *mut T;
    if raw.is_null() {
        return Err(value);
    }
    // SAFETY: `raw` is non-null, aligned for `T`, and uniquely owned via the
    // global allocator with `Layout::new::<T>()`, matching `Box::from_raw`.
    unsafe {
        raw.write(value);
        Ok(Box::from_raw(raw))
    }
}

impl ErasedDealloc {
    /// Erase a concrete `D: Dealloc` into a function pointer + data pair.
    ///
    /// Always boxes `D`. For zero-sized types like `NoDealloc` the
    /// box is a no-op allocation; for sized types like `HeapDealloc`
    /// it stores the `Layout` on the heap once at construction time.
    #[cfg(test)]
    pub(crate) fn new<D: Dealloc>(dealloc: D) -> Self {
        match Self::try_new(dealloc) {
            Ok(erased) => erased,
            Err(_) => alloc::alloc::handle_alloc_error(Layout::new::<D>()),
        }
    }

    /// Fallibly erase a concrete `D: Dealloc`, returning `Err(dealloc)` on OOM
    /// so callers still own `dealloc` to release an already-acquired backing
    /// region.
    pub(crate) fn try_new<D: Dealloc>(dealloc: D) -> Result<Self, D> {
        unsafe fn drop_fn<D: Dealloc>(data: NonNull<()>, ptr: *mut u8, len: usize) {
            // SAFETY: try_new pairs this pointer with the functions for the boxed D.
            let dealloc = unsafe { *Box::from_raw(data.cast::<D>().as_ptr()) };
            unsafe { dealloc.dealloc(ptr, len) };
        }

        unsafe fn free_fn<D>(data: NonNull<()>) {
            // SAFETY: Drop owns the boxed D until dealloc consumes it.
            unsafe { drop(Box::from_raw(data.cast::<D>().as_ptr())) };
        }

        let boxed = try_box(dealloc)?;
        let data = NonNull::from(Box::leak(boxed)).cast();
        Ok(Self {
            data,
            drop_fn: drop_fn::<D>,
            free_fn: free_fn::<D>,
        })
    }

    /// A no-op sentinel used as a replacement value in Drop impls
    /// after the real deallocator has been taken.
    pub(crate) fn noop() -> Self {
        unsafe fn noop_drop(_data: NonNull<()>, _ptr: *mut u8, _len: usize) {}
        unsafe fn noop_free(_data: NonNull<()>) {}
        Self {
            data: NonNull::dangling(),
            drop_fn: noop_drop,
            free_fn: noop_free,
        }
    }

    /// Call the erased deallocator. Consumes the payload.
    ///
    /// # Safety
    ///
    /// Must be called exactly once. `ptr` and `len` must match the
    /// original arena backing memory.
    pub(crate) unsafe fn dealloc(self, ptr: *mut u8, len: usize) {
        // drop_fn takes ownership of the box, including if D::dealloc unwinds.
        let owner = ManuallyDrop::new(self);
        unsafe { (owner.drop_fn)(owner.data, ptr, len) };
    }
}

impl Drop for ErasedDealloc {
    fn drop(&mut self) {
        // Free the boxed D without calling D::dealloc on the backing memory.
        // This runs when the noop sentinel is dropped after replacement in
        // ArenaInner::drop, or if an ErasedDealloc is dropped without being
        // consumed (e.g. build failure).
        unsafe { (self.free_fn)(self.data) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn heap_dealloc_frees_memory() {
        let layout = Layout::from_size_align(4096, 8).unwrap();
        let ptr = unsafe { alloc::alloc::alloc(layout) };
        assert!(!ptr.is_null());
        let dealloc = HeapDealloc::new(layout);
        unsafe { dealloc.dealloc(ptr, 4096) };
    }

    #[test]
    fn no_dealloc_is_noop() {
        let ptr = core::ptr::NonNull::<u8>::dangling().as_ptr();
        unsafe { NoDealloc.dealloc(ptr, 0) };
    }

    #[test]
    fn erased_dealloc_heap() {
        let layout = Layout::from_size_align(4096, 8).unwrap();
        let ptr = unsafe { alloc::alloc::alloc(layout) };
        assert!(!ptr.is_null());
        let erased = ErasedDealloc::new(HeapDealloc::new(layout));
        unsafe { erased.dealloc(ptr, 4096) };
    }

    #[test]
    fn erased_dealloc_noop() {
        let ptr = core::ptr::NonNull::<u8>::dangling().as_ptr();
        let erased = ErasedDealloc::new(NoDealloc);
        unsafe { erased.dealloc(ptr, 0) };
    }
}
