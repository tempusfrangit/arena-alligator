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

/// Loom 0.7's `loom::sync::Arc` does not provide `Weak`/`downgrade`/`upgrade`.
/// Provide a minimal Loom-checked strong/weak smart pointer pair under
/// `cfg(loom)` so elastic ring `Weak::upgrade()` vs. final-drop races are
/// exhaustively explored by Loom, while non-loom builds use `alloc::sync::{Arc, Weak}`
/// directly with zero overhead.
#[cfg(not(loom))]
pub(crate) mod ring_ref {
    pub(crate) use alloc::sync::{Arc as RingArc, Weak as RingWeak};

    #[inline(always)]
    pub(crate) fn downgrade<T>(arc: &RingArc<T>) -> RingWeak<T> {
        RingArc::downgrade(arc)
    }
}

#[cfg(loom)]
pub(crate) mod ring_ref {
    use core::ops::Deref;

    use loom::cell::UnsafeCell;
    use loom::sync::Arc;
    use loom::sync::atomic::{AtomicUsize, Ordering, fence};

    struct Inner<T> {
        strong: AtomicUsize,
        value: UnsafeCell<Option<T>>,
    }

    // SAFETY: Mirrors `alloc::sync::Arc`: `T` is dropped once when `strong`
    // transitions 1 -> 0 with Release/Acquire synchronization.
    unsafe impl<T: Send + Sync> Send for Inner<T> {}
    unsafe impl<T: Send + Sync> Sync for Inner<T> {}

    pub(crate) struct RingArc<T> {
        inner: Arc<Inner<T>>,
    }

    pub(crate) struct RingWeak<T> {
        inner: Arc<Inner<T>>,
    }

    impl<T> RingArc<T> {
        pub(crate) fn new(value: T) -> Self {
            Self {
                inner: Arc::new(Inner {
                    strong: AtomicUsize::new(1),
                    value: UnsafeCell::new(Some(value)),
                }),
            }
        }
    }

    impl<T> Clone for RingArc<T> {
        fn clone(&self) -> Self {
            let prev = self.inner.strong.fetch_add(1, Ordering::Relaxed);
            debug_assert!(prev > 0);
            Self {
                inner: Arc::clone(&self.inner),
            }
        }
    }

    impl<T> Deref for RingArc<T> {
        type Target = T;

        fn deref(&self) -> &T {
            // SAFETY: `self` holds strong count >= 1, so `value` is `Some(T)`
            // and immutable for the lifetime of `&self`.
            self.inner
                .value
                .with(|ptr| unsafe { (*ptr).as_ref().expect("RingArc value present") })
        }
    }

    impl<T> Drop for RingArc<T> {
        fn drop(&mut self) {
            if self.inner.strong.fetch_sub(1, Ordering::Release) == 1 {
                fence(Ordering::Acquire);
                // SAFETY: Strong count reached 0; no `RingArc` exists and no
                // `RingWeak::upgrade()` can succeed from 0.
                self.inner.value.with_mut(|ptr| unsafe {
                    (*ptr).take();
                });
            }
        }
    }

    impl<T> Clone for RingWeak<T> {
        fn clone(&self) -> Self {
            Self {
                inner: Arc::clone(&self.inner),
            }
        }
    }

    impl<T> RingWeak<T> {
        pub(crate) fn upgrade(&self) -> Option<RingArc<T>> {
            let mut cur = self.inner.strong.load(Ordering::Relaxed);
            loop {
                if cur == 0 {
                    // Match `alloc::sync::Weak::upgrade()`, which returns
                    // `None` on a Relaxed load of 0 without an Acquire fence.
                    return None;
                }
                match self.inner.strong.compare_exchange_weak(
                    cur,
                    cur + 1,
                    Ordering::Acquire,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => {
                        return Some(RingArc {
                            inner: Arc::clone(&self.inner),
                        });
                    }
                    Err(actual) => cur = actual,
                }
            }
        }
    }

    pub(crate) fn downgrade<T>(arc: &RingArc<T>) -> RingWeak<T> {
        RingWeak {
            inner: Arc::clone(&arc.inner),
        }
    }
}
