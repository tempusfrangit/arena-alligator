#[cfg(not(loom))]
pub(crate) use alloc::sync::Arc;
#[cfg(loom)]
pub(crate) use loom::sync::Arc;

#[cfg(all(loom, feature = "async-alloc"))]
pub(crate) use loom::sync::Mutex;
#[cfg(all(not(loom), feature = "async-alloc"))]
pub(crate) use std::sync::Mutex;

#[cfg(loom)]
pub(crate) mod atomic {
    pub(crate) use loom::sync::atomic::{AtomicBool, AtomicUsize, Ordering, fence};
    #[cfg(feature = "async-alloc")]
    pub(crate) use loom::sync::atomic::{AtomicU8, AtomicU64};
}

#[cfg(not(loom))]
pub(crate) mod atomic {
    pub(crate) use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering, fence};
    #[cfg(feature = "async-alloc")]
    pub(crate) use core::sync::atomic::{AtomicU8, AtomicU64};
}

#[cfg(loom)]
pub(crate) mod hint {
    #[inline(always)]
    pub(crate) fn spin_loop() {
        loom::thread::yield_now();
    }
}

#[cfg(not(loom))]
pub(crate) mod hint {
    #[inline(always)]
    pub(crate) fn spin_loop() {
        core::hint::spin_loop();
    }
}

#[cfg(loom)]
pub(crate) mod cell {
    pub(crate) use loom::cell::UnsafeCell;
}

#[cfg(not(loom))]
pub(crate) mod cell {
    /// `core::cell::UnsafeCell` behind the closure-based API of loom, so the
    /// same code compiles against the checked cell of loom under `cfg(loom)`.
    pub(crate) struct UnsafeCell<T>(core::cell::UnsafeCell<T>);

    impl<T> UnsafeCell<T> {
        pub(crate) const fn new(data: T) -> Self {
            Self(core::cell::UnsafeCell::new(data))
        }

        #[inline(always)]
        pub(crate) fn with<R>(&self, f: impl FnOnce(*const T) -> R) -> R {
            f(self.0.get() as *const T)
        }

        #[inline(always)]
        pub(crate) fn with_mut<R>(&self, f: impl FnOnce(*mut T) -> R) -> R {
            f(self.0.get())
        }
    }
}

/// Strong/weak atomic reference-counted smart pointer pair for elastic rings.
///
/// Non-loom builds use a minimal custom implementation instead of
/// `alloc::sync::{Arc, Weak}` so runtime ring expansion can call
/// [`RingArc::try_new`] fallibly on stable Rust (where `Arc::try_new` is
/// unstable) without aborting on metadata OOM.
///
/// Loom 0.7's `loom::sync::Arc` does not provide `Weak`/`downgrade`/`upgrade`,
/// so `cfg(loom)` provides a Loom-checked equivalent that explores
/// `Weak::upgrade()` vs. final-drop races exhaustively.
#[cfg(not(loom))]
pub(crate) mod ring_ref {
    use core::cell::UnsafeCell;
    use core::marker::PhantomData;
    use core::mem::MaybeUninit;
    use core::ops::Deref;
    use core::ptr::{NonNull, addr_of};
    use core::sync::atomic::{AtomicUsize, Ordering, fence};

    use alloc::alloc::{Layout, alloc, dealloc, handle_alloc_error};

    const MAX_REFCOUNT: usize = isize::MAX as usize;

    #[repr(C)]
    struct RingArcInner<T> {
        strong: AtomicUsize,
        /// Counts all `RingWeak` handles plus one implicit weak count owned
        /// collectively by all `RingArc` handles while `strong > 0`.
        weak: AtomicUsize,
        data: UnsafeCell<MaybeUninit<T>>,
    }

    pub(crate) struct RingArc<T> {
        ptr: NonNull<RingArcInner<T>>,
        _marker: PhantomData<T>,
    }

    pub(crate) struct RingWeak<T> {
        ptr: NonNull<RingArcInner<T>>,
        _marker: PhantomData<T>,
    }

    // SAFETY: Mirrors `alloc::sync::Arc`: `T` may be accessed concurrently via
    // `&T` and dropped on whichever thread drops the final `RingArc`.
    unsafe impl<T: Send + Sync> Send for RingArc<T> {}
    unsafe impl<T: Send + Sync> Sync for RingArc<T> {}
    unsafe impl<T: Send + Sync> Send for RingWeak<T> {}
    unsafe impl<T: Send + Sync> Sync for RingWeak<T> {}

    /// Release one weak count (either from `RingWeak::drop` or the implicit
    /// weak count dropped by the last `RingArc`), deallocating the control
    /// block when `weak` reaches 0.
    ///
    /// Accesses only the `weak` field via raw pointer projection so this never
    /// creates a `&RingArcInner<T>` overlapping `data` while `T::drop` holds
    /// exclusive access to `data`.
    unsafe fn release_weak<T>(ptr: NonNull<RingArcInner<T>>) {
        // SAFETY: Caller owns one weak count, so `ptr` is valid until `weak`
        // transitions 1 -> 0.
        let prev = unsafe { (*addr_of!((*ptr.as_ptr()).weak)).fetch_sub(1, Ordering::Release) };
        if prev == 1 {
            fence(Ordering::Acquire);
            // SAFETY: Both `strong` and `weak` counts are 0 and `ptr` was
            // allocated with `Layout::new::<RingArcInner<T>>()`.
            unsafe {
                dealloc(ptr.as_ptr().cast::<u8>(), Layout::new::<RingArcInner<T>>());
            }
        }
    }

    impl<T> RingArc<T> {
        pub(crate) fn new(value: T) -> Self {
            match Self::try_new(value) {
                Ok(arc) => arc,
                Err(_) => handle_alloc_error(Layout::new::<RingArcInner<T>>()),
            }
        }

        /// Fallibly allocate a new `RingArc<T>`, returning `Err(value)` if the
        /// global allocator returns null.
        pub(crate) fn try_new(value: T) -> Result<Self, T> {
            let layout = Layout::new::<RingArcInner<T>>();
            // `RingArcInner<T>` contains two `AtomicUsize` fields, so its
            // layout size is always strictly positive.
            debug_assert!(layout.size() > 0);
            // SAFETY: `layout.size() > 0` and alignment comes from `Layout::new`.
            let raw = unsafe { alloc(layout) } as *mut RingArcInner<T>;
            let Some(ptr) = NonNull::new(raw) else {
                return Err(value);
            };
            // SAFETY: `ptr` is uniquely owned and aligned for `RingArcInner<T>`.
            unsafe {
                ptr.as_ptr().write(RingArcInner {
                    strong: AtomicUsize::new(1),
                    weak: AtomicUsize::new(1),
                    data: UnsafeCell::new(MaybeUninit::new(value)),
                });
            }
            Ok(Self {
                ptr,
                _marker: PhantomData,
            })
        }
    }

    impl<T> Clone for RingArc<T> {
        #[inline]
        fn clone(&self) -> Self {
            // SAFETY: `self` holds a strong count >= 1, keeping `self.ptr` valid.
            let strong = unsafe { &*addr_of!((*self.ptr.as_ptr()).strong) };
            let prev = strong.fetch_add(1, Ordering::Relaxed);
            if prev > MAX_REFCOUNT {
                strong.fetch_sub(1, Ordering::Relaxed);
                panic!("RingArc strong refcount overflow");
            }
            Self {
                ptr: self.ptr,
                _marker: PhantomData,
            }
        }
    }

    impl<T> Deref for RingArc<T> {
        type Target = T;

        #[inline]
        fn deref(&self) -> &T {
            // SAFETY: `self` holds strong count >= 1, so `data` is initialized
            // and immutable for the lifetime of `&self`.
            unsafe { (*(*self.ptr.as_ptr()).data.get()).assume_init_ref() }
        }
    }

    impl<T> Drop for RingArc<T> {
        fn drop(&mut self) {
            // SAFETY: `self` holds a strong count >= 1.
            let prev =
                unsafe { (*addr_of!((*self.ptr.as_ptr()).strong)).fetch_sub(1, Ordering::Release) };
            if prev != 1 {
                return;
            }
            fence(Ordering::Acquire);

            // Ensure the implicit weak count is released even if `T::drop` panics.
            struct WeakGuard<T>(NonNull<RingArcInner<T>>);
            impl<T> Drop for WeakGuard<T> {
                fn drop(&mut self) {
                    // SAFETY: We own the implicit weak count held by the last `RingArc`.
                    unsafe { release_weak(self.0) };
                }
            }
            let _weak_guard = WeakGuard(self.ptr);

            // SAFETY: `strong == 0` and no `RingWeak::upgrade()` can succeed
            // from 0, so we have exclusive access to `data`.
            unsafe {
                let data_ptr = (*self.ptr.as_ptr()).data.get();
                (*data_ptr).assume_init_drop();
            }
        }
    }

    impl<T> Clone for RingWeak<T> {
        #[inline]
        fn clone(&self) -> Self {
            // SAFETY: `self` holds a weak count >= 1, keeping `self.ptr` valid.
            let weak = unsafe { &*addr_of!((*self.ptr.as_ptr()).weak) };
            let prev = weak.fetch_add(1, Ordering::Relaxed);
            if prev > MAX_REFCOUNT {
                weak.fetch_sub(1, Ordering::Relaxed);
                panic!("RingWeak refcount overflow");
            }
            Self {
                ptr: self.ptr,
                _marker: PhantomData,
            }
        }
    }

    impl<T> Drop for RingWeak<T> {
        #[inline]
        fn drop(&mut self) {
            // SAFETY: `self` owns one weak count.
            unsafe { release_weak(self.ptr) };
        }
    }

    impl<T> RingWeak<T> {
        #[inline]
        pub(crate) fn upgrade(&self) -> Option<RingArc<T>> {
            // SAFETY: `self` holds a weak count >= 1, keeping `strong` valid
            // without touching `data` provenance.
            let strong = unsafe { &*addr_of!((*self.ptr.as_ptr()).strong) };
            let mut cur = strong.load(Ordering::Relaxed);
            loop {
                if cur == 0 {
                    return None;
                }
                assert!(cur <= MAX_REFCOUNT, "RingArc strong refcount overflow");
                match strong.compare_exchange_weak(
                    cur,
                    cur + 1,
                    Ordering::Acquire,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => {
                        return Some(RingArc {
                            ptr: self.ptr,
                            _marker: PhantomData,
                        });
                    }
                    Err(actual) => cur = actual,
                }
            }
        }
    }

    #[inline]
    pub(crate) fn downgrade<T>(arc: &RingArc<T>) -> RingWeak<T> {
        // SAFETY: `arc` holds a strong count >= 1 (so implicit weak >= 1).
        let weak = unsafe { &*addr_of!((*arc.ptr.as_ptr()).weak) };
        let prev = weak.fetch_add(1, Ordering::Relaxed);
        if prev > MAX_REFCOUNT {
            weak.fetch_sub(1, Ordering::Relaxed);
            panic!("RingWeak refcount overflow");
        }
        RingWeak {
            ptr: arc.ptr,
            _marker: PhantomData,
        }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn new_cyclic<T>(data_fn: impl FnOnce(&RingWeak<T>) -> T) -> RingArc<T> {
        let layout = Layout::new::<RingArcInner<T>>();
        // SAFETY: `layout.size() > 0` and alignment comes from `Layout::new`.
        let raw = unsafe { alloc(layout) } as *mut RingArcInner<T>;
        let Some(ptr) = NonNull::new(raw) else {
            handle_alloc_error(layout);
        };
        // Start with `strong = 0` (so `weak.upgrade()` returns `None` during
        // `data_fn`) and `weak = 2` (one for `weak`, one for the returned
        // `RingArc`'s implicit weak count).
        // SAFETY: `ptr` is uniquely owned and aligned for `RingArcInner<T>`.
        unsafe {
            ptr.as_ptr().write(RingArcInner {
                strong: AtomicUsize::new(0),
                weak: AtomicUsize::new(2),
                data: UnsafeCell::new(MaybeUninit::uninit()),
            });
        }

        // Release the implicit weak count if `data_fn` panics before `data` is
        // initialized. Because `strong == 0`, `T::drop` is never invoked.
        struct CyclicGuard<T>(NonNull<RingArcInner<T>>);
        impl<T> Drop for CyclicGuard<T> {
            fn drop(&mut self) {
                // SAFETY: Owns the reserved implicit weak count until `forget`.
                unsafe { release_weak(self.0) };
            }
        }
        let cyclic_guard = CyclicGuard(ptr);
        let weak = RingWeak {
            ptr,
            _marker: PhantomData,
        };

        let value = data_fn(&weak);

        // SAFETY: `strong == 0` so no `RingArc` exists and no concurrent reader
        // can access `data`.
        unsafe {
            let data_ptr = (*ptr.as_ptr()).data.get();
            (*data_ptr).write(value);
            // Release pairs with `RingWeak::upgrade()`'s Acquire CAS.
            (*addr_of!((*ptr.as_ptr()).strong)).store(1, Ordering::Release);
        }

        core::mem::forget(cyclic_guard);
        drop(weak);

        RingArc {
            ptr,
            _marker: PhantomData,
        }
    }

    #[cfg(test)]
    mod tests {
        #[cfg(feature = "std")]
        use core::sync::atomic::AtomicBool;
        use core::sync::atomic::{AtomicUsize, Ordering};

        use alloc::sync::Arc;

        use super::*;

        struct DropCounter {
            value: usize,
            drops: Arc<AtomicUsize>,
        }

        impl Drop for DropCounter {
            fn drop(&mut self) {
                self.drops.fetch_add(1, Ordering::SeqCst);
            }
        }

        #[test]
        fn ring_arc_try_new_clone_downgrade_upgrade_and_drop() {
            let drops = Arc::new(AtomicUsize::new(0));
            let a = RingArc::try_new(DropCounter {
                value: 42,
                drops: Arc::clone(&drops),
            })
            .ok()
            .expect("try_new succeeded");
            assert_eq!(a.value, 42);

            let b = a.clone();
            let w1 = downgrade(&a);
            let w2 = w1.clone();
            let c = w1.upgrade().expect("strong > 0");
            assert_eq!(c.value, 42);

            drop(a);
            drop(b);
            assert_eq!(drops.load(Ordering::SeqCst), 0);
            drop(c);
            assert_eq!(drops.load(Ordering::SeqCst), 1);
            assert!(w1.upgrade().is_none());
            assert!(w2.upgrade().is_none());
            drop(w1);
            drop(w2);
        }

        #[test]
        fn ring_arc_new_cyclic_and_self_weak() {
            struct Cyclic {
                self_ref: RingWeak<Cyclic>,
                id: usize,
                drops: Arc<AtomicUsize>,
            }
            impl Drop for Cyclic {
                fn drop(&mut self) {
                    assert!(self.self_ref.upgrade().is_none());
                    self.drops.fetch_add(1, Ordering::SeqCst);
                }
            }

            let drops = Arc::new(AtomicUsize::new(0));
            let arc = new_cyclic(|weak| {
                assert!(weak.upgrade().is_none());
                Cyclic {
                    self_ref: weak.clone(),
                    id: 7,
                    drops: Arc::clone(&drops),
                }
            });
            assert_eq!(arc.id, 7);
            let upgraded = arc.self_ref.upgrade().expect("cyclic strong == 1");
            assert_eq!(upgraded.id, 7);
            drop(upgraded);
            drop(arc);
            assert_eq!(drops.load(Ordering::SeqCst), 1);
        }

        #[cfg(feature = "std")]
        #[test]
        fn ring_arc_new_cyclic_panic_does_not_drop_uninit_or_leak() {
            let dropped = Arc::new(AtomicBool::new(false));
            struct NeverDropped(Arc<AtomicBool>);
            impl Drop for NeverDropped {
                fn drop(&mut self) {
                    self.0.store(true, Ordering::SeqCst);
                }
            }

            let dropped_cb = Arc::clone(&dropped);
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _: RingArc<NeverDropped> = new_cyclic(|weak| {
                    let _extra = weak.clone();
                    assert!(weak.upgrade().is_none());
                    if dropped_cb.load(Ordering::SeqCst) {
                        return NeverDropped(dropped_cb);
                    }
                    panic!("simulated cyclic constructor panic");
                });
            }));
            assert!(res.is_err());
            assert!(!dropped.load(Ordering::SeqCst));
        }

        #[cfg(feature = "std")]
        #[test]
        fn ring_arc_drop_panic_still_releases_control_block() {
            struct PanicDrop;
            impl Drop for PanicDrop {
                fn drop(&mut self) {
                    panic!("simulated drop panic");
                }
            }

            let arc = RingArc::try_new(PanicDrop).ok().unwrap();
            let weak = downgrade(&arc);
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
                drop(arc);
            }));
            assert!(res.is_err());
            assert!(weak.upgrade().is_none());
            drop(weak);
        }

        #[cfg(feature = "std")]
        #[test]
        fn ring_arc_concurrent_upgrade_vs_drop() {
            for _ in 0..8 {
                let drops = Arc::new(AtomicUsize::new(0));
                let arc = RingArc::try_new(DropCounter {
                    value: 99,
                    drops: Arc::clone(&drops),
                })
                .ok()
                .unwrap();
                let weak = downgrade(&arc);
                let t = std::thread::spawn(move || {
                    if let Some(a) = weak.upgrade() {
                        assert_eq!(a.value, 99);
                    }
                });
                drop(arc);
                t.join().unwrap();
                assert_eq!(drops.load(Ordering::SeqCst), 1);
            }
        }

        #[cfg(feature = "std")]
        #[test]
        fn ring_arc_overflow_panic_leaves_refcounts_unchanged() {
            let arc = RingArc::try_new(123usize).ok().unwrap();
            let weak = downgrade(&arc);

            let strong_ref = unsafe { &*addr_of!((*arc.ptr.as_ptr()).strong) };
            let weak_ref = unsafe { &*addr_of!((*arc.ptr.as_ptr()).weak) };

            // Strong overflow on `RingArc::clone`.
            strong_ref.store(MAX_REFCOUNT + 1, Ordering::Relaxed);
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = arc.clone();
            }));
            assert!(res.is_err());
            assert_eq!(strong_ref.load(Ordering::Relaxed), MAX_REFCOUNT + 1);
            strong_ref.store(1, Ordering::Relaxed);

            // Weak overflow on `RingWeak::clone` and `downgrade`.
            weak_ref.store(MAX_REFCOUNT + 1, Ordering::Relaxed);
            let res1 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = weak.clone();
            }));
            let res2 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = downgrade(&arc);
            }));
            assert!(res1.is_err());
            assert!(res2.is_err());
            assert_eq!(weak_ref.load(Ordering::Relaxed), MAX_REFCOUNT + 1);
            weak_ref.store(2, Ordering::Relaxed);

            drop(weak);
            drop(arc);
        }
    }
}

#[cfg(loom)]
pub(crate) mod ring_ref {
    use core::marker::PhantomData;
    use core::mem::MaybeUninit;
    use core::ops::Deref;
    use core::ptr::{NonNull, addr_of};

    use alloc::boxed::Box;
    use loom::cell::UnsafeCell;
    use loom::sync::atomic::{AtomicUsize, Ordering, fence};

    #[repr(C)]
    struct RingArcInner<T> {
        strong: AtomicUsize,
        /// Mirrors production `RingArc`: counts all `RingWeak` handles plus
        /// one implicit weak count owned collectively by all `RingArc` handles.
        weak: AtomicUsize,
        data: UnsafeCell<MaybeUninit<T>>,
        #[cfg(test)]
        control_block_drops: Option<loom::sync::Arc<AtomicUsize>>,
    }

    #[cfg(test)]
    impl<T> Drop for RingArcInner<T> {
        fn drop(&mut self) {
            if let Some(counter) = &self.control_block_drops {
                counter.fetch_add(1, Ordering::SeqCst);
            }
        }
    }

    pub(crate) struct RingArc<T> {
        ptr: NonNull<RingArcInner<T>>,
        _marker: PhantomData<T>,
    }

    pub(crate) struct RingWeak<T> {
        ptr: NonNull<RingArcInner<T>>,
        _marker: PhantomData<T>,
    }

    // SAFETY: Mirrors production `RingArc`: `T` may be accessed concurrently
    // via `&T` and dropped on whichever thread drops the final `RingArc`.
    unsafe impl<T: Send + Sync> Send for RingArc<T> {}
    unsafe impl<T: Send + Sync> Sync for RingArc<T> {}
    unsafe impl<T: Send + Sync> Send for RingWeak<T> {}
    unsafe impl<T: Send + Sync> Sync for RingWeak<T> {}

    /// Mirrors production `release_weak`: decrements `weak` with Release and
    /// pairs with an Acquire fence before freeing the control block when the
    /// last weak count reaches 0.
    unsafe fn release_weak<T>(ptr: NonNull<RingArcInner<T>>) {
        // SAFETY: Caller owns one weak count, keeping `ptr` live until `weak`
        // transitions 1 -> 0.
        let prev = unsafe { (*addr_of!((*ptr.as_ptr()).weak)).fetch_sub(1, Ordering::Release) };
        if prev == 1 {
            fence(Ordering::Acquire);
            // SAFETY: Both `strong` and `weak` counts are 0 and `ptr` was
            // allocated via `Box::into_raw`.
            unsafe {
                drop(Box::from_raw(ptr.as_ptr()));
            }
        }
    }

    impl<T> RingArc<T> {
        pub(crate) fn new(value: T) -> Self {
            let ptr = NonNull::from(Box::leak(Box::new(RingArcInner {
                strong: AtomicUsize::new(1),
                weak: AtomicUsize::new(1),
                data: UnsafeCell::new(MaybeUninit::new(value)),
                #[cfg(test)]
                control_block_drops: None,
            })));
            Self {
                ptr,
                _marker: PhantomData,
            }
        }

        #[cfg(test)]
        fn new_tracked(value: T, block_drops: loom::sync::Arc<AtomicUsize>) -> Self {
            let ptr = NonNull::from(Box::leak(Box::new(RingArcInner {
                strong: AtomicUsize::new(1),
                weak: AtomicUsize::new(1),
                data: UnsafeCell::new(MaybeUninit::new(value)),
                control_block_drops: Some(block_drops),
            })));
            Self {
                ptr,
                _marker: PhantomData,
            }
        }

        pub(crate) fn try_new(value: T) -> Result<Self, T> {
            Ok(Self::new(value))
        }
    }

    impl<T> Clone for RingArc<T> {
        fn clone(&self) -> Self {
            // SAFETY: `self` holds a strong count >= 1, keeping `self.ptr` live.
            let prev =
                unsafe { (*addr_of!((*self.ptr.as_ptr()).strong)).fetch_add(1, Ordering::Relaxed) };
            debug_assert!(prev > 0);
            Self {
                ptr: self.ptr,
                _marker: PhantomData,
            }
        }
    }

    impl<T> Deref for RingArc<T> {
        type Target = T;

        fn deref(&self) -> &T {
            // SAFETY: `self` holds strong count >= 1, so `data` is initialized
            // and immutable for the lifetime of `&self`.
            unsafe { (*addr_of!((*self.ptr.as_ptr()).data)).with(|ptr| (*ptr).assume_init_ref()) }
        }
    }

    impl<T> Drop for RingArc<T> {
        fn drop(&mut self) {
            // SAFETY: `self` holds a strong count >= 1.
            let prev =
                unsafe { (*addr_of!((*self.ptr.as_ptr()).strong)).fetch_sub(1, Ordering::Release) };
            if prev != 1 {
                return;
            }
            fence(Ordering::Acquire);

            struct WeakGuard<T>(NonNull<RingArcInner<T>>);
            impl<T> Drop for WeakGuard<T> {
                fn drop(&mut self) {
                    // SAFETY: Owns the implicit weak count held by the last `RingArc`.
                    unsafe { release_weak(self.0) };
                }
            }
            let _weak_guard = WeakGuard(self.ptr);

            // SAFETY: Strong count reached 0; no `RingArc` exists and no
            // `RingWeak::upgrade()` can succeed from 0.
            unsafe {
                (*addr_of!((*self.ptr.as_ptr()).data)).with_mut(|ptr| {
                    (*ptr).assume_init_drop();
                });
            }
        }
    }

    impl<T> Clone for RingWeak<T> {
        fn clone(&self) -> Self {
            // SAFETY: `self` holds a weak count >= 1, keeping `self.ptr` live.
            let prev =
                unsafe { (*addr_of!((*self.ptr.as_ptr()).weak)).fetch_add(1, Ordering::Relaxed) };
            debug_assert!(prev > 0);
            Self {
                ptr: self.ptr,
                _marker: PhantomData,
            }
        }
    }

    impl<T> Drop for RingWeak<T> {
        fn drop(&mut self) {
            // SAFETY: `self` owns one weak count.
            unsafe { release_weak(self.ptr) };
        }
    }

    impl<T> RingWeak<T> {
        pub(crate) fn upgrade(&self) -> Option<RingArc<T>> {
            // SAFETY: `self` holds a weak count >= 1, keeping `strong` live.
            let strong = unsafe { &*addr_of!((*self.ptr.as_ptr()).strong) };
            let mut cur = strong.load(Ordering::Relaxed);
            loop {
                if cur == 0 {
                    return None;
                }
                match strong.compare_exchange_weak(
                    cur,
                    cur + 1,
                    Ordering::Acquire,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => {
                        return Some(RingArc {
                            ptr: self.ptr,
                            _marker: PhantomData,
                        });
                    }
                    Err(actual) => cur = actual,
                }
            }
        }
    }

    pub(crate) fn downgrade<T>(arc: &RingArc<T>) -> RingWeak<T> {
        // SAFETY: `arc` holds a strong count >= 1 (so implicit weak >= 1).
        let prev = unsafe { (*addr_of!((*arc.ptr.as_ptr()).weak)).fetch_add(1, Ordering::Relaxed) };
        debug_assert!(prev > 0);
        RingWeak {
            ptr: arc.ptr,
            _marker: PhantomData,
        }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn new_cyclic<T>(data_fn: impl FnOnce(&RingWeak<T>) -> T) -> RingArc<T> {
        let ptr = NonNull::from(Box::leak(Box::new(RingArcInner {
            strong: AtomicUsize::new(0),
            weak: AtomicUsize::new(2),
            data: UnsafeCell::new(MaybeUninit::uninit()),
            #[cfg(test)]
            control_block_drops: None,
        })));

        struct CyclicGuard<T>(NonNull<RingArcInner<T>>);
        impl<T> Drop for CyclicGuard<T> {
            fn drop(&mut self) {
                // SAFETY: Owns the reserved implicit weak count until `forget`.
                unsafe { release_weak(self.0) };
            }
        }
        let cyclic_guard = CyclicGuard(ptr);
        let weak = RingWeak {
            ptr,
            _marker: PhantomData,
        };

        let value = data_fn(&weak);

        // SAFETY: `strong == 0` so no `RingArc` exists and `weak.upgrade()`
        // cannot succeed during construction.
        unsafe {
            (*addr_of!((*ptr.as_ptr()).data)).with_mut(|data_ptr| {
                (*data_ptr).write(value);
            });
            (*addr_of!((*ptr.as_ptr()).strong)).store(1, Ordering::Release);
        }

        core::mem::forget(cyclic_guard);
        drop(weak);

        RingArc {
            ptr,
            _marker: PhantomData,
        }
    }

    #[cfg(test)]
    mod tests {
        use loom::sync::Arc;
        use loom::sync::atomic::{AtomicUsize, Ordering};
        use loom::thread;

        use super::*;

        struct DropProbe {
            val: usize,
            drops: Arc<AtomicUsize>,
        }

        impl Drop for DropProbe {
            fn drop(&mut self) {
                self.drops.fetch_add(1, Ordering::SeqCst);
            }
        }

        /// Exhaustively explores concurrent final `RingArc::drop` (releasing
        /// both `T` and the implicit weak count) against `RingWeak::upgrade`
        /// and `RingWeak::clone` / `RingWeak::drop` reclamation.
        #[test]
        fn loom_ring_arc_weak_count_and_last_owner_reclamation() {
            loom::model(|| {
                let drops = Arc::new(AtomicUsize::new(0));
                let block_drops = Arc::new(AtomicUsize::new(0));
                let arc = RingArc::new_tracked(
                    DropProbe {
                        val: 77,
                        drops: Arc::clone(&drops),
                    },
                    Arc::clone(&block_drops),
                );
                let w1 = downgrade(&arc);
                let w2 = w1.clone();

                let t1 = thread::spawn(move || {
                    if let Some(upgraded) = w1.upgrade() {
                        assert_eq!(upgraded.val, 77);
                    }
                    drop(w1);
                });

                let t2 = thread::spawn(move || {
                    let w3 = w2.clone();
                    drop(w2);
                    if let Some(upgraded) = w3.upgrade() {
                        assert_eq!(upgraded.val, 77);
                    }
                    drop(w3);
                });

                drop(arc);
                t1.join().unwrap();
                t2.join().unwrap();
                assert_eq!(drops.load(Ordering::SeqCst), 1);
                assert_eq!(
                    block_drops.load(Ordering::SeqCst),
                    1,
                    "RingArcInner control block was leaked"
                );
            });
        }
    }
}
